"""The dialogue agent. The per-turn loop follows RMM's Algorithm 1 (Tan et al., 2025), extended
with citation verification and automatic pruning."""
import json
import re
from datetime import datetime
from pathlib import Path

from . import prompts
from .config import Config
from .llm import LLM
from .memory import MemoryBank
from .prospective import ProspectiveReflection
from .pruning import prune
from .reranker import RetrospectiveReflection
from .retriever import Retriever

CITE_RE = re.compile(r"\[\s*(NO_CITE|\d+(?:\s*,\s*\d+)*)\s*\]")
LABEL_RE = re.compile(r"^[ \t]*(citations?|cited memories|sources?|references?)[ \t]*:?[ \t]*$",
                      re.IGNORECASE | re.MULTILINE)


def parse_citations(text: str, n_memories: int) -> tuple[str, list[int]]:
    """Strip citation markers from the reply and return the cited memory positions."""
    cited = set()
    for group in CITE_RE.findall(text):
        if group != "NO_CITE":
            cited.update(int(x) for x in group.split(",") if int(x) < n_memories)
    clean = CITE_RE.sub("", text)
    clean = LABEL_RE.sub("", clean)  # e.g. a dangling "Citation:" line
    clean = re.sub(r"^\s*Reply:\s*", "", clean)
    clean = re.sub(r"[ \t]+([.,!?])", r"\1", clean)
    return re.sub(r"[ \t]{2,}", " ", clean).strip(), sorted(cited)


def verify_citations(llm: LLM, query: str, reply: str, memories: list[dict], cited: list[int]) -> list[int]:
    """Keep only the cited memories the reply really used, judged by a second LLM call.
    Llama 8B tends to cite every memory it is shown, which would reward irrelevant retrievals."""
    if not cited:
        return []
    out = llm.chat_json(
        [{"role": "system", "content": prompts.VERIFY_SYSTEM},
         {"role": "user", "content": prompts.verify_user_prompt(query, reply, [(i, memories[i]) for i in cited])}],
        prompts.VERIFY_SCHEMA, max_tokens=40,
    )
    if out is None:  # unparseable: fall back to the generator's own citations, as RMM does
        return cited
    return sorted(set(cited) & {i for i in out.get("used", []) if isinstance(i, int)})


def now_str() -> str:
    return datetime.now().strftime("%Y/%m/%d (%a) %H:%M")


class ChatbotAgent:
    def __init__(self, cfg: Config, llm: LLM, retriever: Retriever, user_dir: Path | None = None):
        self.cfg, self.llm, self.retriever = cfg, llm, retriever
        self.user_dir = user_dir
        self.prospective = ProspectiveReflection(cfg, llm, retriever)
        self.rr = RetrospectiveReflection(retriever.dim, cfg.top_m, cfg.gumbel_tau,
                                          cfg.baseline, cfg.lr, cfg.rl_batch_size)
        self.bank = MemoryBank(user_dir / "chroma" if user_dir else None, retriever.dim)
        self.session: list[dict] = []
        self.session_date: str | None = None
        if user_dir:
            self.bank.import_legacy(user_dir)
            self.rr.load(user_dir)
            sess = user_dir / "session.json"
            if sess.exists():
                saved = json.loads(sess.read_text())
                self.session, self.session_date = saved["messages"], saved["date"]

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, query: str, sample: bool = True):
        """Retriever Top-K from Chroma, then reranker Top-M.
        Returns (q_vec, candidate entries, candidate embeddings, chosen positions)."""
        q_vec = self.retriever.embed(query)[0]
        cand, cand_emb = self.bank.search(q_vec, self.cfg.top_k)
        chosen = self.rr.select(q_vec, cand_emb, sample=sample) if cand else []
        return q_vec, cand, cand_emb, chosen

    # ------------------------------------------------------------------ one turn
    def respond(self, query: str, now: str | None = None, learn: bool = True,
                remember: bool = True, sample: bool = True) -> dict:
        now = now or now_str()
        if not self.session:
            self.session_date = now
        q_vec, cand, cand_emb, chosen = self.retrieve(query, sample=sample)
        memories = [cand[p] for p in chosen]

        # Stable prefix (system + this session's history) first so llama.cpp can reuse its
        # KV cache across turns; the per-turn memories go in the last message.
        history = self.session[-self.cfg.max_session_history_turns:]
        messages = [{"role": "system", "content": prompts.RESPOND_SYSTEM}, *history,
                    {"role": "user", "content": prompts.respond_user_prompt(
                        query, prompts.format_memories(memories, self.cfg.max_turn_chars), now)}]
        raw = self.llm.chat(messages, max_tokens=400)
        reply, llm_cited = parse_citations(raw, len(memories))
        cited = verify_citations(self.llm, query, reply, memories, llm_cited)

        if learn and chosen:  # Retrospective Reflection: cited -> +1, not cited -> -1
            # `cited` indexes into `memories`; feedback() expects candidate positions like `chosen`
            self.rr.feedback(q_vec, cand_emb, chosen, [chosen[i] for i in cited])
        if memories:  # usage statistics for pruning
            self.bank.record_usage([m["id"] for m in memories], [memories[i]["id"] for i in cited],
                                   selected=len(cand) > self.cfg.top_m)
        if remember:
            self.session += [{"role": "user", "content": query},
                             {"role": "assistant", "content": reply}]
            self._save_session()
        return {"reply": reply, "raw": raw, "memories": memories, "cited": cited,
                "llm_cited": llm_cited, "candidates": len(cand)}

    # ------------------------------------------------------------------ session end
    def end_session(self) -> tuple[list[dict], list[dict]]:
        """Prospective Reflection over the finished session, then automatic pruning.
        Returns (add/merge actions, pruned memories)."""
        actions, pruned = [], []
        if self.session:
            actions = self.prospective.reflect(self.bank, self.session, self.session_date or now_str())
        if self.cfg.prune_enabled:
            pruned = prune(self.bank, self.cfg)
        self.session, self.session_date = [], None
        self.save()
        return actions, pruned

    def ingest_session(self, messages: list[dict], date: str) -> list[dict]:
        """Store an already-finished session (used by the benchmark)."""
        return self.prospective.reflect(self.bank, messages, date)

    # ------------------------------------------------------------------ persistence
    def _save_session(self):
        if self.user_dir:
            self.user_dir.mkdir(parents=True, exist_ok=True)
            (self.user_dir / "session.json").write_text(
                json.dumps({"date": self.session_date, "messages": self.session}, indent=1))

    def save(self):
        if self.user_dir:
            self.rr.update()  # flush a partial RL batch; the Chroma bank persists by itself
            self.rr.save(self.user_dir)
            self._save_session()
