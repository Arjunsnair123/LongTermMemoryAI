"""Thin wrapper around llama.cpp running Llama 3.1 8B Instruct on the CPU."""
import json
import threading

from llama_cpp import Llama

from .config import Config


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model = Llama(
            str(cfg.llm_path),
            n_ctx=cfg.n_ctx,
            n_threads=cfg.n_threads,
            n_threads_batch=cfg.n_threads,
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
