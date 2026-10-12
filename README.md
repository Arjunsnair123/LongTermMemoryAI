# Long-term memory chatbot

A personal chatbot that remembers its user across conversations and runs fully on a local
machine (Llama 3.1 8B Instruct on CPU; no cloud API, so personal data never leaves the device).

Its memory architecture builds on Reflective Memory Management (RMM; Tan et al., ACL 2025):
topic-based memories written at the end of each session, and a retrieval reranker that learns
online from the LLM's citations. We extend that base with verified citation rewards, a ChromaDB
memory store, automatic memory pruning with pinning and an archive, and a web interface, and we
adapt the whole pipeline to a small local model.

## Architecture

| Component | Origin | File |
|---|---|---|
| Memory store: (topic summary, raw dialogue) pairs in **ChromaDB** (inner-product HNSW index), plus an archive collection | ours (memory format from RMM) | `chatbot/memory.py` |
| Session-end memory writing: extract topic memories, then Add/Merge into the store | RMM, prompts adapted for Llama | `chatbot/prospective.py` |
| Retriever: Contriever, Top-K = 20 | RMM default | `chatbot/retriever.py` |
| Learned reranker: `q' = q + W_q q`, `m' = m + W_m m`, Gumbel Top-M = 5 sampling, REINFORCE with citation rewards (+1 / −1, b = 0.5, τ = 0.5, lr = 1e-3, batch 4) | RMM | `chatbot/reranker.py` |
| **Citation verification** before rewards | **ours** | `chatbot/agent.py`, `chatbot/prompts.py` |
| **Automatic pruning**: near-duplicates, never-used noise, capacity limit with a forgetting curve; pinning; archive and restore | **ours** | `chatbot/pruning.py` |
| Response generation with citations, per-turn loop | RMM, extended | `chatbot/agent.py` |
| **Web UI**: chat, live retrieval/citation panel, memory management | **ours** | `app.py` |
| Settings | | `chatbot/config.py` |

## Setup

```bash
./setup.sh
```

This needs about 9 GB of free disk, Python 3.11+ and gcc/g++. It creates `.venv/` (PyTorch CPU,
transformers, llama-cpp-python, ChromaDB, Gradio) and downloads Llama 3.1 8B Instruct
(4-bit GGUF, 4.9 GB), Contriever and the LongMemEval oracle split. Exact versions are pinned in
`requirements.txt`. Models, data and personal memory (`state/`) are not in git.

## Chat (web UI)

```bash
.venv/bin/python app.py              # open http://127.0.0.1:7860
.venv/bin/python app.py --user alice # separate memory per profile
```

Chat normally, then press **End session & save memories**. That runs Prospective
Reflection: the bot only remembers a session after it ends. Unfinished sessions are kept on
disk and resumed on restart. Each profile's memory lives in `state/<user>/` (Chroma database in
`state/<user>/chroma/`).

In the memory bank panel: **Pin / unpin** a memory so pruning never touches it (do this for
safety facts such as allergies), **Delete permanently**, or **Run pruning now**. Pruned
memories appear under **Archive** and can be restored.

On this CPU a reply takes roughly 15–60 s and ending a session about a minute.

## Automatic pruning (our addition)

Runs at the end of every session, after Prospective Reflection. Settings are in `chatbot/config.py`.

1. **Near-duplicates:** cosine similarity ≥ 0.90 between summary embeddings. The less-used memory
   is folded into the other (raw turns and dates kept) and archived. The threshold was calibrated
   on Contriever: rewordings scored 0.91–0.97, while a genuine update ("exams Nov 20" vs
   "postponed to Dec 5") scored 0.84 and is left alone.
2. **Noise:** picked by the reranker ≥ 10 times, never used in a reply, and ≥ 7 days old.
   Showings only count when the bank had more memories than Top-M, since a tiny bank shows
   everything regardless of relevance.
3. **Capacity:** above 300 memories, archive the lowest
   `retention = (used+1)/(picked+2) · exp(−idle_days / (30 · (1+used)))`, a forgetting curve in
   the spirit of MemoryBank (Zhong et al., 2024).

Pruned memories go to an archive collection, not the bin. Pinned memories are never pruned.
Usefulness comes from the same verified citations that train the reranker, so the two
mechanisms share one signal.

## Benchmark (LongMemEval, oracle split)

```bash
.venv/bin/python bench_longmemeval.py --n 30 --methods chatbot,rag,none
.venv/bin/python bench_longmemeval.py --summary-only   # print the table again
```

Results go to `results/longmemeval_oracle.jsonl`. Re-running the same command resumes.

## Our changes relative to the RMM base


- **Storage:** ChromaDB (RMM does not specify a store). This changes storage, not
  retrieval quality: Chroma uses the same Contriever embeddings and dot-product scoring.
- **Pruning:** added; RMM's memory only grows.
- **LLM:** local Llama 3.1 8B (4-bit, llama.cpp) instead of the cloud Gemini 1.5 Flash used for RMM, and the judge is the
  same Llama model instead of Gemini 1.5 Pro.
- **Retriever:** Contriever only (GTE-Qwen2-7B / Stella are too large for this machine).
- **Prompts:** shortened few-shot examples, USER/ASSISTANT speakers, JSON-constrained
  Add/Merge output, and a stricter merge rule because Llama tended to merge unrelated facts.
- **Citation verification:** Llama 8B often cites every memory it is shown, which would
  reward irrelevant retrievals. After each reply, a second short Llama call checks which cited
  memories the reply actually used (`verify_citations()` in `chatbot/agent.py`). Only those
  earn +1, and the rest get −1. This adds about 3–10 s per reply that cites anything. RMM
  trusts the generator's citations directly; its authors validated them only offline, with Gemini Pro. The response prompt also has an extra example where only some memories are cited.
- **Reranker:** Adam optimizer and zero-initialised `W_q`, `W_m` (so it starts out identical to the
  retriever); RMM does not specify these.
- **Benchmark:** a stratified sample of the *oracle* split (only evidence sessions), because
  the full split is about 25k long LLM calls. Retrieval is easy in this setting, so the numbers
  are a sanity check and not comparable to the numbers published for RMM.
