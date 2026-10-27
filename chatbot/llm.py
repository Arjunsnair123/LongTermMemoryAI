"""Thin wrapper around llama.cpp running Llama 3.1 8B Instruct (CPU, optionally offloading layers to a CUDA GPU)."""
import ctypes
import json
import threading
from pathlib import Path


def _preload_cuda_libs():
    """Load pip-installed CUDA libs (nvidia-cuda-runtime-cu12, nvidia-cublas-cu12) so the CUDA
    llama-cpp-python wheel finds them without LD_LIBRARY_PATH. No-op if they aren't installed."""
    try:
        import nvidia
    except ImportError:
        return
    for root in map(Path, nvidia.__path__):
        for sub, pattern in (("cuda_runtime", "libcudart.so.12*"), ("cublas", "libcublasLt.so.12*"), ("cublas", "libcublas.so.12*")):
            for lib in sorted((root / sub / "lib").glob(pattern)):
                try:
                    ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                    break
                except OSError:
                    continue


_preload_cuda_libs()

from llama_cpp import Llama  # noqa: E402  (must come after the CUDA preload)

from .config import Config  # noqa: E402


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = Llama(
            str(cfg.llm_path),
            n_ctx=cfg.n_ctx,
            n_threads=cfg.n_threads,
            n_threads_batch=cfg.n_threads,
            n_gpu_layers=cfg.n_gpu_layers,
            verbose=False,
        )
        # llama.cpp is not re-entrant; Gradio may call from several threads.
        self._lock = threading.Lock()

    def chat(self, messages, max_tokens=512, schema=None) -> str:
        kwargs = {}
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": schema}
        with self._lock:
            out = self.model.create_chat_completion(
                messages,
                max_tokens=max_tokens,
                temperature=self.cfg.temperature,
                **kwargs,
            )
        return out["choices"][0]["message"]["content"].strip()

    def chat_json(self, messages, schema, max_tokens=768):
        text = self.chat(messages, max_tokens=max_tokens, schema=schema)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenize(text.encode("utf-8"), add_bos=False))
