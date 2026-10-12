"""Automatic memory pruning (our addition; RMM's memory only grows). Runs after
Prospective Reflection at the end of each session. Pruned memories are archived, not
deleted, and pinned memories are never touched.

Rules, applied in order:
  1. Near-duplicates: cosine similarity >= threshold. The less-used one is folded into the
     other (its raw turns and dates are kept) and archived.
  2. Noise: selected by the reranker many times but never used in a reply, and old enough
     to have had a fair chance. This reuses Retrospective Reflection's usefulness signal.
  3. Capacity: above the size limit, archive the memories with the lowest retention score,
     a forgetting curve in the spirit of MemoryBank (Zhong et al., 2024):
        retention = (cited + 1) / (shown + 2) * exp(-idle_days / (halflife * (1 + cited)))
     i.e. smoothed usefulness, decaying with time since the memory was last useful; every
     use slows the decay.
"""
import math
import time

import numpy as np

from .config import Config
from .memory import MemoryBank

DAY = 86400.0


def retention(e: dict, now: float, halflife_days: float) -> float:
    usefulness = (e["cited"] + 1) / (e["shown"] + 2)
    idle_days = (now - (e["last_cited"] or e["created"])) / DAY
    return usefulness * math.exp(-idle_days / (halflife_days * (1 + e["cited"])))


def prune(bank: MemoryBank, cfg: Config, now: float | None = None) -> list[dict]:
    now = now or time.time()
    log = []

    def archive(e, reason):
        bank.archive(e["id"], reason)
        log.append({"id": e["id"], "summary": e["summary"], "reason": reason})

    # 1. near-duplicates
    entries, emb = bank.all_with_embeddings()
    if len(entries) > 1:
        unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        sim = unit @ unit.T
        gone = set()
        for i, j in zip(*np.where(np.triu(sim, k=1) >= cfg.prune_dup_threshold)):
            if i in gone or j in gone:
                continue
            a, b = entries[i], entries[j]
            if a["pinned"] and b["pinned"]:
                continue
            # keep the pinned one, else the more-used one, else the newer one
            rank = lambda e: (e["pinned"], e["cited"], e["created"])
            keep, drop = (a, b) if rank(a) >= rank(b) else (b, a)
            bank.merge(keep["id"], keep["summary"], drop["turns"], drop["dates"])
            archive(drop, f"near-duplicate of {keep['id']} (similarity {sim[i, j]:.2f})")
            gone.add(j if drop is b else i)

    # 2. noise
    for e in bank.entries:
        if (not e["pinned"] and e["cited"] == 0 and e["shown"] >= cfg.prune_noise_min_shown
                and (now - e["created"]) / DAY >= cfg.prune_noise_min_age_days):
            archive(e, f"selected {e['shown']} times, never used")

    # 3. capacity
    excess = len(bank) - cfg.prune_max_memories
    if excess > 0:
        candidates = sorted((e for e in bank.entries if not e["pinned"]),
                            key=lambda e: retention(e, now, cfg.prune_halflife_days))
        for e in candidates[:excess]:
            archive(e, f"over capacity; low retention {retention(e, now, cfg.prune_halflife_days):.3f}")
    return log
