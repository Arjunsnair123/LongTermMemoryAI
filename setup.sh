#!/usr/bin/env bash
# One-time setup: Python environment, Llama 3.1 8B (4.9 GB), Contriever, LongMemEval oracle split.
# Needs ~9 GB free disk, Python 3.11+, gcc/g++.
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install cmake ninja
PATH="$PWD/.venv/bin:$PATH" CMAKE_ARGS="-DGGML_NATIVE=ON" .venv/bin/pip install -r requirements.txt

mkdir -p models data results
if [ ! -f models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf ]; then
  curl -L --fail --retry 10 --retry-all-errors -C - -o models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
    "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
fi
.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("facebook/contriever", local_dir="models/contriever",
                  allow_patterns=["*.json", "*.txt", "pytorch_model.bin", "*.safetensors"])
hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_oracle.json",
                repo_type="dataset", local_dir="data")
PY
echo "Done. Start the chatbot with: .venv/bin/python app.py"
