"""Paths and hyper-parameters. Retrieval and RL defaults follow RMM (Tan et al., 2025, App. A.1)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # Models
    llm_path: Path = ROOT / "models" / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    retriever_path: Path = ROOT / "models" / "contriever"
    n_ctx: int = 8192
    n_threads: int = 6  # physical cores; measured fastest on this machine
    temperature: float = 0.0
    # Layers offloaded to the GPU (needs a CUDA build of llama-cpp-python; ignored on CPU builds).
    # 4 GB VRAM fits ~17 of 32 layers at n_ctx=8192 (18 is the max; 19+ fails); set LLM_GPU_LAYERS=0 for CPU only, -1 for all.
    n_gpu_layers: int = int(os.environ.get("LLM_GPU_LAYERS", 17))

    # Retrieval (paper: Top-K = 20, Top-M = 5)
    top_k: int = 20
    top_m: int = 5
    update_top_k: int = 5  # similar memories shown to the LLM when deciding Add/Merge

    # Retrospective Reflection / REINFORCE (paper: tau=0.5, b=0.5, lr=1e-3, batch=4)
    gumbel_tau: float = 0.5
    baseline: float = 0.5
    lr: float = 1e-3
    rl_batch_size: int = 4

    # Prompt budgeting for a CPU-sized context window
    max_turn_chars: int = 600  # per message, when showing raw turns of a memory
    max_session_history_turns: int = 12  # current-session messages kept in the prompt

    # Automatic pruning, run at the end of each session (chatbot/pruning.py)
    prune_enabled: bool = True
    prune_dup_threshold: float = 0.90  # cosine; calibrated on Contriever (rewordings ≥0.91, updates ~0.84)
    prune_noise_min_shown: int = 10  # selected this many times by the reranker...
    prune_noise_min_age_days: float = 7  # ...never used, and at least this old
    prune_max_memories: int = 300  # above this, archive the lowest-retention memories
    prune_halflife_days: float = 30  # forgetting-curve time scale; grows with each use

    # Where a chatbot user's state lives
    state_dir: Path = ROOT / "state"
