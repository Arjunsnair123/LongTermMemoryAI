"""Memory bank on ChromaDB: (topic summary, raw dialogue) pairs. The summary embedding is the
retrieval key. Pruned memories move to an archive collection and can be restored."""
import json
import time
import uuid
from pathlib import Path

import chromadb
import numpy as np

_SETTINGS = chromadb.Settings(anonymized_telemetry=False)
_EPHEMERAL = None  # one in-process client shared by all throw-away banks (benchmark)


def _to_meta(e: dict) -> dict:
    return {"turns": json.dumps(e["turns"]), "dates": json.dumps(e["dates"]),
            "created": e["created"], "last_used": e["last_used"], "last_cited": e["last_cited"],
            "shown": e["shown"], "seen": e["seen"], "cited": e["cited"], "pinned": e["pinned"],
            "archived_reason": e.get("archived_reason", ""), "archived_at": e.get("archived_at", 0.0)}


def _from_chroma(id_: str, doc: str, meta: dict) -> dict:
    return {"id": id_, "summary": doc, "turns": json.loads(meta["turns"]),
            "dates": json.loads(meta["dates"]), "created": meta["created"],
            "last_used": meta["last_used"], "last_cited": meta["last_cited"],
            "shown": meta["shown"], "seen": meta.get("seen", meta["shown"]), "cited": meta["cited"],
            "pinned": meta["pinned"],
            "archived_reason": meta.get("archived_reason", ""), "archived_at": meta.get("archived_at", 0.0)}


class MemoryBank:
    def __init__(self, path: Path | None = None, dim: int = 768):
        """path=None gives an in-memory bank (used by the benchmark, one per question)."""
        global _EPHEMERAL
        self.dim, self.path = dim, path
        if path is None:
            _EPHEMERAL = _EPHEMERAL or chromadb.EphemeralClient(settings=_SETTINGS)
            client, suffix = _EPHEMERAL, "-" + uuid.uuid4().hex[:8]
        else:
            path.mkdir(parents=True, exist_ok=True)
            client, suffix = chromadb.PersistentClient(path=str(path), settings=_SETTINGS), ""
        self.client = client
        # Contriever is trained for dot-product similarity, so use inner-product space.
        kw = dict(configuration={"hnsw": {"space": "ip"}}, embedding_function=None)
        self.col = client.get_or_create_collection("memories" + suffix, **kw)
        self.archive_col = client.get_or_create_collection("archive" + suffix, **kw)

    def __len__(self):
        return self.col.count()

    # ------------------------------------------------------------------ reads
    def _get(self, col, ids=None, embeddings=False):
        inc = ["documents", "metadatas"] + (["embeddings"] if embeddings else [])
        r = col.get(ids=ids, include=inc)
        entries = [_from_chroma(i, d, m) for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]
        emb = np.asarray(r["embeddings"], dtype=np.float32).reshape(-1, self.dim) if embeddings else None
        return entries, emb

    @property
    def entries(self) -> list[dict]:
        """All active memories, oldest first."""
        return sorted(self._get(self.col)[0], key=lambda e: e["created"])

    def all_with_embeddings(self):
        return self._get(self.col, embeddings=True)

    def get(self, id_: str) -> dict:
        return self._get(self.col, ids=[id_])[0][0]

    def archived(self) -> list[dict]:
        return sorted(self._get(self.archive_col)[0], key=lambda e: -e["archived_at"])

    def search(self, vec: np.ndarray, k: int):
        """Top-k memories by inner product, best first. Returns (entries, their embeddings)."""
        n = min(k, len(self))
        if n == 0:
            return [], np.zeros((0, self.dim), dtype=np.float32)
        r = self.col.query(query_embeddings=[vec.tolist()], n_results=n,
                           include=["documents", "metadatas", "embeddings"])
        entries = [_from_chroma(i, d, m) for i, d, m in zip(r["ids"][0], r["documents"][0], r["metadatas"][0])]
        return entries, np.asarray(r["embeddings"][0], dtype=np.float32)

    # ------------------------------------------------------------------ writes
    def add(self, summary: str, turns: list[dict], date: str, vec: np.ndarray) -> dict:
        now = time.time()
        e = {"id": uuid.uuid4().hex[:8], "summary": summary, "turns": turns,
             "dates": [date] if date else [], "created": now, "last_used": 0.0,
             "last_cited": 0.0, "shown": 0, "seen": 0, "cited": 0, "pinned": False}
        self.col.add(ids=[e["id"]], embeddings=[vec.tolist()], documents=[summary], metadatas=[_to_meta(e)])
        return e

    def merge(self, id_: str, summary: str, turns: list[dict], date: str, vec: np.ndarray | None = None):
        """Fold new information into an existing memory. With vec=None the summary and
        embedding are kept (used when absorbing a near-duplicate)."""
        e = self.get(id_)
        seen = {(t["role"], t["content"]) for t in e["turns"]}
        e["turns"] += [t for t in turns if (t["role"], t["content"]) not in seen]
        for d in [date] if isinstance(date, str) else date:
            if d and d not in e["dates"]:
                e["dates"].append(d)
        kw = {}
        if vec is not None:
            e["summary"] = summary
            kw = {"embeddings": [vec.tolist()], "documents": [summary]}
        self.col.update(ids=[id_], metadatas=[_to_meta(e)], **kw)

    def record_usage(self, shown_ids: list[str], cited_ids: list[str], selected: bool):
        """Track how often each memory is shown to the LLM and actually used. `selected` is
        False when the bank was so small that every memory was shown anyway; such showings
        say nothing about relevance, so they don't count towards pruning."""
        now = time.time()
        for id_ in shown_ids:
            e = self.get(id_)
            e["last_used"] = now
            e["seen"] += 1  # every showing, for display
            if selected:  # only competitive showings count towards pruning
                e["shown"] += 1
            if id_ in cited_ids:
                e["cited"] += 1
                e["last_cited"] = now
            self.col.update(ids=[id_], metadatas=[_to_meta(e)])

    def set_pinned(self, id_: str, pinned: bool):
        e = self.get(id_)
        e["pinned"] = pinned
        self.col.update(ids=[id_], metadatas=[_to_meta(e)])

    def archive(self, id_: str, reason: str):
        entries, emb = self._get(self.col, ids=[id_], embeddings=True)
        e = entries[0]
        e["archived_reason"], e["archived_at"] = reason, time.time()
        self.archive_col.add(ids=[id_], embeddings=[emb[0].tolist()], documents=[e["summary"]], metadatas=[_to_meta(e)])
        self.col.delete(ids=[id_])

    def restore(self, id_: str):
        entries, emb = self._get(self.archive_col, ids=[id_], embeddings=True)
        e = entries[0]
        e["archived_reason"], e["archived_at"] = "", 0.0
        e["shown"] = e["seen"] = e["cited"] = 0  # fresh start, or noise pruning would fire again at once
        self.col.add(ids=[id_], embeddings=[emb[0].tolist()], documents=[e["summary"]], metadatas=[_to_meta(e)])
        self.archive_col.delete(ids=[id_])

    def delete(self, id_: str):
        """Permanent removal (user request), from either collection."""
        self.col.delete(ids=[id_])
        self.archive_col.delete(ids=[id_])

    def close(self):
        """Drop an in-memory bank's collections."""
        if self.path is None:
            self.client.delete_collection(self.col.name)
            self.client.delete_collection(self.archive_col.name)

    # ------------------------------------------------------------------ migration
    def import_legacy(self, folder: Path):
        """Import memories.json + embeddings.npy written by the earlier NumPy-based bank."""
        src = folder / "memories.json"
        if not src.exists() or len(self):
            return 0
        old = json.loads(src.read_text())
        emb = np.load(folder / "embeddings.npy")
        now = time.time()
        for e, v in zip(old, emb):
            new = {"id": e["id"], "summary": e["summary"], "turns": e["turns"], "dates": e["dates"],
                   "created": now, "last_used": 0.0, "last_cited": 0.0, "shown": 0, "seen": 0, "cited": 0,
                   "pinned": False}
            self.col.add(ids=[new["id"]], embeddings=[v.tolist()], documents=[new["summary"]], metadatas=[_to_meta(new)])
        src.rename(folder / "memories.json.migrated")
        (folder / "embeddings.npy").rename(folder / "embeddings.npy.migrated")
        return len(old)
