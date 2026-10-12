"""Frozen dense retriever: facebook/contriever with mean pooling (RMM's default retriever)."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .config import Config


class Retriever:
    dim = 768

    def __init__(self, cfg: Config):
        self.tok = AutoTokenizer.from_pretrained(cfg.retriever_path)
        self.model = AutoModel.from_pretrained(cfg.retriever_path).eval()

    @torch.no_grad()
    def embed(self, texts, batch_size=16) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tok(texts[i : i + batch_size], padding=True, truncation=True,
                             max_length=512, return_tensors="pt")
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            out.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)

    @staticmethod
    def top_k(query_vec: np.ndarray, matrix: np.ndarray, k: int):
        """Indices of the k highest dot-product scores, best first."""
        if len(matrix) == 0:
            return []
        scores = matrix @ query_vec
        k = min(k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        return idx[np.argsort(-scores[idx])].tolist()
