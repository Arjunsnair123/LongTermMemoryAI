"""LongMemEval benchmark for our chatbot's memory vs. baselines, sized for a CPU.

For each sampled question, every method starts with an empty memory, reads the question's
history sessions, then answers the question. The reranker is shared across questions so it keeps
learning online, as it would in real use.

Methods:
  chatbot  our memory: session-end topic memories + Contriever Top-K=20 + RL reranker
           Top-M=5 + citation verification
  rag      Contriever over raw turns, Top-5 (RMM's RAG baseline, turn granularity)
  none     no history

Metrics: Recall@5 (any retrieved memory contains an evidence turn) and Accuracy judged by
the LLM with RMM's D.3 judge prompt. Results are appended to a JSONL file, so an
interrupted run resumes where it stopped.

Run:  .venv/bin/python bench_longmemeval.py --n 30 --methods chatbot,rag,none
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from chatbot import prompts
from chatbot.agent import ChatbotAgent, parse_citations
from chatbot.config import ROOT, Config
from chatbot.llm import LLM
from chatbot.prospective import to_turns
from chatbot.reranker import RetrospectiveReflection
from chatbot.retriever import Retriever


def sample_questions(data, n, seed):
    """Stratified sample: about n/6 questions from each question type."""
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for q in data:
        by_type[q["question_type"]].append(q)
    types = sorted(by_type)
    picked = []
    for i, t in enumerate(types):
        k = n // len(types) + (1 if i < n % len(types) else 0)
        picked += rng.sample(by_type[t], min(k, len(by_type[t])))
    return picked


def sessions_in_order(q):
    items = sorted(zip(q["haystack_dates"], q["haystack_sessions"]), key=lambda x: x[0])
    return [(date, [{"role": t["role"], "content": t["content"],
                     "has_answer": bool(t.get("has_answer"))} for t in sess])
            for date, sess in items]


def has_evidence(memories):
    return any(t.get("has_answer") for m in memories for t in m["turns"])


def answer(llm, cfg, question, memories, now):
    msgs = [{"role": "system", "content": prompts.RESPOND_SYSTEM},
            {"role": "user", "content": prompts.respond_user_prompt(
                question, prompts.format_memories(memories, cfg.max_turn_chars), now)}]
    return parse_citations(llm.chat(msgs, max_tokens=300), len(memories))


def judge(llm, q, response):
    out = llm.chat([{"role": "system", "content": prompts.JUDGE_SYSTEM},
                    {"role": "user", "content": prompts.judge_user_prompt(q["question"], q["answer"], response)}],
                   max_tokens=5)
    return out.strip().lower().startswith("yes")


def run_chatbot(q, cfg, llm, retriever, rr):
    agent = ChatbotAgent(cfg, llm, retriever)
    agent.rr = rr  # shared, keeps learning across questions
    for date, msgs in sessions_in_order(q):
        agent.ingest_session(msgs, date)
    evidence_stored = any(has_evidence([e]) for e in agent.bank.entries)
    r = agent.respond(q["question"], now=q["question_date"], remember=False, learn=True)
    n_memories = len(agent.bank)
    agent.bank.close()  # drop this question's in-memory Chroma collections
    return {"response": r["reply"], "recall@5": has_evidence(r["memories"]),
            "evidence_stored": evidence_stored, "n_memories": n_memories,
            "cited": r["cited"], "retrieved": [m["summary"] for m in r["memories"]]}


def run_rag(q, cfg, llm, retriever):
    units = []
    for date, msgs in sessions_in_order(q):
        for turn in to_turns(msgs):
            units.append({"summary": "(raw dialogue turn)", "turns": turn, "dates": [date]})
    texts = [" ".join(f"{t['role']}: {t['content']}" for t in u["turns"]) for u in units]
    emb = retriever.embed(texts)
    top = retriever.top_k(retriever.embed(q["question"])[0], emb, 5)
    memories = [units[i] for i in top]
    reply, _ = answer(llm, cfg, q["question"], memories, q["question_date"])
    return {"response": reply, "recall@5": has_evidence(memories), "n_memories": len(units)}


def run_none(q, cfg, llm):
    reply, _ = answer(llm, cfg, q["question"], [], q["question_date"])
    return {"response": reply}


def summarize(path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    by_m = defaultdict(list)
    for r in rows:
        by_m[r["method"]].append(r)
    types = sorted({r["question_type"] for r in rows})
    head = f"{'method':<6} {'n':>3} {'acc':>6} {'recall@5':>9} {'min/q':>6}  " + "  ".join(t[:14] for t in types)
    print("\n" + head + "\n" + "-" * len(head))
    for m, rs in by_m.items():
        acc = sum(r["correct"] for r in rs) / len(rs)
        rec = [r["recall@5"] for r in rs if "recall@5" in r]
        rec_s = f"{sum(rec) / len(rec):.1%}" if rec else "-"
        mins = sum(r["seconds"] for r in rs) / len(rs) / 60
        per = []
        for t in types:
            tr = [r for r in rs if r["question_type"] == t]
            per.append(f"{sum(r['correct'] for r in tr)}/{len(tr)}".ljust(14) if tr else "-".ljust(14))
        print(f"{m:<6} {len(rs):>3} {acc:>6.1%} {rec_s:>9} {mins:>6.1f}  " + "  ".join(per))
    ours = by_m.get("chatbot")
    if ours:
        stored = sum(r["evidence_stored"] for r in ours) / len(ours)
        print(f"\nChatbot: evidence turns present in the memory bank for {stored:.0%} of questions.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "longmemeval_oracle.json"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="chatbot,rag,none")
    ap.add_argument("--out", default=str(ROOT / "results" / "longmemeval_oracle.jsonl"))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    if a.summary_only:
        return summarize(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["question_id"], r["method"]) for r in map(json.loads, out.read_text().splitlines()) if r}

    cfg = Config()
    llm, retriever = LLM(cfg), Retriever(cfg)
    rr = RetrospectiveReflection(retriever.dim, cfg.top_m, cfg.gumbel_tau, cfg.baseline, cfg.lr, cfg.rl_batch_size)
    rr_dir = out.parent / (out.stem + "_reranker")
    rr.load(rr_dir)

    questions = sample_questions(json.load(open(a.data)), a.n, a.seed)
    methods = a.methods.split(",")
    for qi, q in enumerate(questions, 1):
        for m in methods:
            if (q["question_id"], m) in done:
                continue
            t = time.time()
            if m == "chatbot":
                res = run_chatbot(q, cfg, llm, retriever, rr)
                rr.save(rr_dir)
            elif m == "rag":
                res = run_rag(q, cfg, llm, retriever)
            else:
                res = run_none(q, cfg, llm)
            res.update(question_id=q["question_id"], question_type=q["question_type"], method=m,
                       question=q["question"], answer=q["answer"], correct=judge(llm, q, res["response"]),
                       seconds=round(time.time() - t, 1))
            with out.open("a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"[{qi}/{len(questions)}] {m:<4} {'✓' if res['correct'] else '✗'} "
                  f"recall={res.get('recall@5', '-')} {res['seconds']:.0f}s  {q['question'][:60]}", flush=True)
    if "chatbot" in methods:
        print(f"Reranker usefulness (cited/shown): {rr.usefulness:.1%} over {rr.stats['samples']} queries")
    summarize(out)


if __name__ == "__main__":
    main()
