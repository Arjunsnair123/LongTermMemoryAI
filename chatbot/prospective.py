"""Prospective Memory Reflection: extract topic memories from finished sessions and
consolidate them into the ChromaDB memory store (Add or Merge).

Builds on Prospective Reflection from RMM (Tan et al., ACL 2025), adapted for local Llama.
"""
import html
from typing import Any

from . import prompts
from .config import Config
from .llm import LLM
from .memory import MemoryBank
from .retriever import Retriever


def to_turns(messages: list[dict]) -> list[list[dict]]:
    """Group a list of dialogue messages into conversational turns.
    Each turn is typically a (user, assistant) pair or consecutive message sequence.
    Preserves all message metadata (e.g. 'has_answer' flags).
    """
    turns: list[list[dict]] = []
    current: list[dict] = []
    for m in messages:
        if m.get("role") == "user" and current:
            turns.append(current)
            current = []
        current.append(m)
    if current:
        turns.append(current)
    return turns


class ProspectiveReflection:
    """Session-end memory extraction and Add/Merge consolidation."""

    def __init__(self, cfg: Config, llm: LLM, retriever: Retriever):
        self.cfg = cfg
        self.llm = llm
        self.retriever = retriever

    def extract_topics(self, session: list[dict], date: str) -> list[str]:
        """Extract topic-based declarative memory statements from a session."""
        if not session:
            return []
        lines = []
        for m in session:
            role = m.get("role", "speaker").capitalize()
            content = m.get("content", "").strip()
            lines.append(f"{role}: {content}")
        session_text = "\n".join(lines).strip()
        if not session_text:
            return []

        messages = [
            {"role": "system", "content": prompts.EXTRACT_SYSTEM},
            {"role": "user", "content": prompts.extract_user_prompt(session_text, date)},
        ]
        out = self.llm.chat_json(messages, prompts.EXTRACT_SCHEMA, max_tokens=384)
        if not out or not isinstance(out.get("memories"), list):
            return []

        summaries = []
        for item in out["memories"]:
            if isinstance(item, dict) and "summary" in item:
                s = item["summary"].strip()
                if s:
                    summaries.append(s)
            elif isinstance(item, str) and item.strip():
                summaries.append(item.strip())
        return summaries

    def reflect(self, bank: MemoryBank, session: list[dict], date: str) -> list[dict]:
        """Run Prospective Reflection over a finished session.
        Extracts salient topic memories and performs Add/Merge into the memory bank.
        Returns a list of action dicts: [{'action': 'Add'|'Merge', 'summary': ...}, ...].
        """
        if not session:
            return []

        topic_summaries = self.extract_topics(session, date)
        if not topic_summaries:
            return []

        actions: list[dict] = []
        for summary in topic_summaries:
            vec = self.retriever.embed(summary)[0]

            # If bank is empty, unconditionally add
            if len(bank) == 0:
                bank.add(summary, session, date, vec)
                actions.append({"action": "Add", "summary": summary})
                continue

            # Retrieve similar existing memories for Add/Merge consideration
            cand, _ = bank.search(vec, self.cfg.update_top_k)
            if not cand:
                bank.add(summary, session, date, vec)
                actions.append({"action": "Add", "summary": summary})
                continue

            # Ask LLM whether this fact is new or merges into an existing entry
            messages = [
                {"role": "system", "content": prompts.ADD_MERGE_SYSTEM},
                {"role": "user", "content": prompts.add_merge_user_prompt(summary, cand)},
            ]
            decision = self.llm.chat_json(messages, prompts.ADD_MERGE_SCHEMA, max_tokens=128)

            target_id = decision.get("target_id") if decision else None
            valid_ids = {c["id"] for c in cand}

            if decision and decision.get("action") == "Merge" and target_id in valid_ids:
                new_summary = decision.get("new_summary") or summary
                new_vec = self.retriever.embed(new_summary)[0]
                bank.merge(target_id, new_summary, session, date, new_vec)
                actions.append({"action": "Merge", "summary": new_summary})
            else:
                bank.add(summary, session, date, vec)
                actions.append({"action": "Add", "summary": summary})

        return actions
