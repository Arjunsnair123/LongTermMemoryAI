"""Retrospective Reflection: learned neural reranker trained online via REINFORCE
with verified citation rewards (+1 / -1).

Architecture follows RMM (Tan et al., ACL 2025):
  q' = q + W_q q
  m' = m + W_m m
  score(q, m) = <q', m'>
with Gumbel Top-M sampling, tau=0.5, b=0.5, Adam optimizer with lr=1e-3, batch=4.
W_q and W_m are zero-initialized so the reranker starts identical to the dense retriever.
"""
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class RetrospectiveReflection(nn.Module):
    """Learned neural reranker updated online from citation rewards."""

    def __init__(
        self,
        dim: int = 768,
        top_m: int = 5,
        tau: float = 0.5,
        baseline: float = 0.5,
        lr: float = 1e-3,
        batch_size: int = 4,
    ):
        super().__init__()
        self.dim = dim
        self.top_m = top_m
        self.tau = tau
        self.baseline = baseline
        self.lr = lr
        self.batch_size = batch_size

        # Linear transformations for query and memory vectors (zero-initialized)
        self.W_q = nn.Parameter(torch.zeros(dim, dim, dtype=torch.float32))
        self.W_m = nn.Parameter(torch.zeros(dim, dim, dtype=torch.float32))

        self.optimizer = optim.Adam(self.parameters(), lr=lr)

        # Batch accumulator and training statistics
        self.batch_losses: list[torch.Tensor] = []
        self.updates: int = 0
        self.samples: int = 0
        self.total_shown: int = 0
        self.total_cited: int = 0

    def compute_scores(self, q_t: torch.Tensor, m_t: torch.Tensor) -> torch.Tensor:
        """Compute inner-product scores between transformed query and memory vectors.
        q_t: shape (1, dim) or (dim,)
        m_t: shape (K, dim)
        returns: shape (K,)
        """
        if q_t.dim() == 1:
            q_t = q_t.unsqueeze(0)
        # q' = q + q W_q^T, m' = m + m W_m^T
        q_proj = q_t + torch.matmul(q_t, self.W_q.t())
        m_proj = m_t + torch.matmul(m_t, self.W_m.t())
        scores = torch.matmul(m_proj, q_proj.t()).squeeze(-1)
        return scores

    def select(self, q_vec: np.ndarray, cand_emb: np.ndarray, sample: bool = True) -> list[int]:
        """Rerank candidates and select Top-M indices.
        If sample=True, uses Gumbel-Softmax Top-M perturbation for online exploration.
        If sample=False, performs greedy argmax ranking.
        """
        n_cands = len(cand_emb)
        if n_cands == 0:
            return []
        if n_cands <= self.top_m:
            return list(range(n_cands))

        with torch.no_grad():
            q_t = torch.from_numpy(q_vec).float()
            m_t = torch.from_numpy(cand_emb).float()
            scores = self.compute_scores(q_t, m_t).cpu().numpy()

        if not sample:
            # Deterministic top-M
            return np.argsort(-scores)[: self.top_m].tolist()

        # Gumbel Top-M sampling: add standard Gumbel noise to scaled logits
        u = np.random.uniform(1e-10, 1.0 - 1e-10, size=scores.shape)
        gumbel_noise = -np.log(-np.log(u))
        perturbed = (scores / self.tau) + gumbel_noise
        return np.argsort(-perturbed)[: self.top_m].tolist()

    def feedback(
        self,
        q_vec: np.ndarray,
        cand_emb: np.ndarray,
        chosen: list[int],
        cited: list[int],
    ):
        """Record citation feedback and compute REINFORCE policy loss.
        Reward = +1 for cited memories, -1 for uncited memories.
        Baseline b is subtracted: advantage = reward - baseline.
        """
        if not chosen or len(cand_emb) == 0:
            return

        self.samples += 1
        self.total_shown += len(chosen)
        self.total_cited += len(cited)

        q_t = torch.from_numpy(q_vec).float()
        m_t = torch.from_numpy(cand_emb).float()
        scores = self.compute_scores(q_t, m_t)  # shape: (K,)

        # Softmax log probabilities under policy
        scaled_logits = scores / self.tau
        log_probs = torch.log_softmax(scaled_logits, dim=0)

        # REINFORCE loss: - sum_i (R_i - baseline) * log p(i)
        loss = torch.tensor(0.0, device=q_t.device)
        cited_set = set(cited)
        for idx in chosen:
            reward = 1.0 if idx in cited_set else -1.0
            advantage = reward - self.baseline
            loss = loss - advantage * log_probs[idx]

        self.batch_losses.append(loss)
        if len(self.batch_losses) >= self.batch_size:
            self.update()

    def update(self):
        """Execute one Adam optimizer step over the accumulated batch."""
        if not self.batch_losses:
            return
        total_loss = torch.stack(self.batch_losses).mean()
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        self.batch_losses.clear()
        self.updates += 1

    @property
    def stats(self) -> dict:
        """Reranker training diagnostics for the web UI and benchmark."""
        return {"updates": self.updates, "samples": self.samples}

    @property
    def usefulness(self) -> float:
        """Empirical precision of retrievals: total cited / total shown."""
        if self.total_shown == 0:
            return 0.0
        return self.total_cited / self.total_shown

    def save(self, folder: Path | None):
        """Persist reranker parameters and training statistics to disk."""
        if folder is None:
            return
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "W_q": self.W_q.data.cpu(),
            "W_m": self.W_m.data.cpu(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "samples": self.samples,
            "total_shown": self.total_shown,
            "total_cited": self.total_cited,
        }
        torch.save(checkpoint, folder / "reranker.pt")

    def load(self, folder: Path | None):
        """Load reranker parameters from disk if a saved checkpoint exists."""
        if folder is None:
            return
        path = Path(folder) / "reranker.pt"
        if not path.exists():
            return
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.W_q.data.copy_(checkpoint["W_q"])
        self.W_m.data.copy_(checkpoint["W_m"])
        if "optimizer" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            except Exception:
                pass
        self.updates = checkpoint.get("updates", 0)
        self.samples = checkpoint.get("samples", 0)
        self.total_shown = checkpoint.get("total_shown", 0)
        self.total_cited = checkpoint.get("total_cited", 0)
