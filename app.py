"""Gradio web UI for the long-term-memory chatbot.

Run:  .venv/bin/python app.py [--user NAME] [--port 7860]
"""
import argparse
import html
from datetime import datetime

import gradio as gr

from chatbot.agent import ChatbotAgent
from chatbot.config import Config
from chatbot.llm import LLM
from chatbot.pruning import prune
from chatbot.retriever import Retriever

parser = argparse.ArgumentParser()
parser.add_argument("--user", default="default", help="profile name; each has its own memory")
parser.add_argument("--port", type=int, default=7860)
parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
args = parser.parse_args()

cfg = Config()
print("Loading Llama 3.1 8B and Contriever...")
agent = ChatbotAgent(cfg, LLM(cfg), Retriever(cfg), cfg.state_dir / args.user)


def bank_rows():
    return [[e["id"], "📌" if e["pinned"] else "", e["summary"], f'{e["cited"]}/{e["seen"]}',
             ", ".join(e["dates"])] for e in agent.bank.entries]


def archive_rows():
    return [[e["id"], e["summary"], e["archived_reason"],
             datetime.fromtimestamp(e["archived_at"]).strftime("%Y-%m-%d %H:%M")]
            for e in agent.bank.archived()]


def pruned_md(pruned):
    if not pruned:
        return "Automatic pruning: nothing to prune."
    lines = [f"Automatic pruning archived {len(pruned)} memories (restore them below):"]
    lines += [f"- `{p['id']}` {html.escape(p['summary'], quote=False)} — *{p['reason']}*" for p in pruned]
    return "\n".join(lines)


def stats_md():
    s = agent.rr.stats
    return (f"**User:** `{args.user}` &nbsp;·&nbsp; **Memories:** {len(agent.bank)} &nbsp;·&nbsp; "
            f"**Reranker updates:** {s['updates']} &nbsp;·&nbsp; "
            f"**Usefulness (cited / shown):** {agent.rr.usefulness:.0%} over {s['samples']} replies")


def retrieved_md(result):
    if not result["memories"]:
        return "_No memories retrieved (the memory bank is empty or nothing matched)._"
    lines = [f"Retriever returned {result['candidates']} candidates; reranker picked {len(result['memories'])}.\n"]
    for i, m in enumerate(result["memories"]):
        if i in result["cited"]:
            mark = "✅ cited (+1)"
        elif i in result["llm_cited"]:
            mark = "⚠️ cited, but the reply doesn't use it (−1)"
        else:
            mark = "➖ not cited (−1)"
        lines.append(f"- **[{i}]** {html.escape(m['summary'], quote=False)} — {mark}")
    return "\n".join(lines)


def send(message, history):
    message = (message or "").strip()
    if not message:
        yield "", history, gr.update(), gr.update(), gr.update()
        return
    pending = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": "_thinking… (CPU, ~20–60 s)_"}]
    yield "", pending, gr.update(), gr.update(), gr.update()
    result = agent.respond(message)
    yield "", list(agent.session), retrieved_md(result), stats_md(), bank_rows()


def end_session():
    if not agent.session:
        return [], "_No messages in this session to save._", stats_md(), bank_rows(), archive_rows()
    actions, pruned = agent.end_session()
    if actions:
        lines = ["**Session saved.** Prospective Reflection extracted:"]
        lines += [f"- *{a['action']}*: {html.escape(a['summary'], quote=False)}" for a in actions]
    else:
        lines = ["**Session saved.** No personal information worth remembering was found."]
    lines += ["", pruned_md(pruned)]
    return [], "\n".join(lines), stats_md(), bank_rows(), archive_rows()


def _act(fn, mem_id):
    mem_id = (mem_id or "").strip()
    try:
        if mem_id:
            fn(mem_id)
    except (IndexError, KeyError, ValueError):
        gr.Warning(f"No memory with ID {mem_id!r}")
    return stats_md(), bank_rows(), archive_rows()


def toggle_pin(mem_id):
    return _act(lambda i: agent.bank.set_pinned(i, not agent.bank.get(i)["pinned"]), mem_id)


def delete_memory(mem_id):
    return _act(agent.bank.delete, mem_id)


def restore_memory(mem_id):
    return _act(agent.bank.restore, mem_id)


def page_state():
    return list(agent.session), stats_md(), bank_rows(), archive_rows()


def prune_now():
    pruned = prune(agent.bank, cfg)
    return (pruned_md(pruned),) + _act(lambda i: None, "")


with gr.Blocks(title="Memory Chatbot") as demo:
    gr.Markdown("# Long-term memory chatbot\nRuns locally on Llama 3.1 8B. Chat, then press "
                "**End session** so it remembers.")
    stats = gr.Markdown(stats_md())
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(value=list(agent.session), height=520, label="Chat")
            msg = gr.Textbox(placeholder="Type a message and press Enter", show_label=False)
            with gr.Row():
                send_btn = gr.Button("Send", variant="primary")
                end_btn = gr.Button("End session & save memories")
        with gr.Column(scale=2):
            with gr.Accordion("Memories used for the last reply", open=True):
                retrieved = gr.Markdown("_Send a message to see retrieval._")
            with gr.Accordion("Memory bank (ChromaDB)", open=True):
                bank = gr.Dataframe(value=bank_rows(), headers=["id", "pin", "summary", "used/shown", "dates"],
                                    wrap=True, interactive=False)
                mem_id = gr.Textbox(label="Memory ID", placeholder="e.g. 3f9a12bc")
                with gr.Row():
                    pin_btn = gr.Button("Pin / unpin")
                    del_btn = gr.Button("Delete permanently", variant="stop")
                    prune_btn = gr.Button("Run pruning now")
            with gr.Accordion("Archive (pruned memories)", open=False):
                archive = gr.Dataframe(value=archive_rows(), headers=["id", "summary", "reason", "archived"],
                                       wrap=True, interactive=False)
                restore_btn = gr.Button("Restore memory ID above")

    outputs = [msg, chat, retrieved, stats, bank]
    msg.submit(send, [msg, chat], outputs)
    send_btn.click(send, [msg, chat], outputs)
    end_btn.click(end_session, None, [chat, retrieved, stats, bank, archive])
    managed = [stats, bank, archive]
    pin_btn.click(toggle_pin, mem_id, managed)
    del_btn.click(delete_memory, mem_id, managed)
    restore_btn.click(restore_memory, mem_id, managed)
    prune_btn.click(prune_now, None, [retrieved, *managed])

    # Component values above are computed once, when the server starts. Without this, every page
    # open or reload (including the automatic reload a browser does when a backgrounded tab loses
    # its connection) showed that start-up snapshot: an empty bank and chat, although the memories
    # and the unfinished session were safely on disk. Re-read the live state on every page load.
    demo.load(page_state, None, [chat, stats, bank, archive])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(server_port=args.port, share=args.share)
