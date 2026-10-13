# PowerShell one-time setup for Windows
# Needs ~9 GB free disk, Python 3.11+, and C++ build tools (Visual Studio Build Tools or MinGW)
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

Write-Host "=== Setting up Long-Term Memory Chatbot Environment ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment (.venv)..."
    py -m venv .venv
}

$pip = ".venv\Scripts\pip.exe"
$python = ".venv\Scripts\python.exe"

Write-Host "Upgrading pip..."
& $pip install --upgrade pip

Write-Host "Installing PyTorch (CPU)..."
& $pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

Write-Host "Installing build helpers (cmake, ninja)..."
& $pip install cmake ninja

Write-Host "Installing requirements (using prebuilt wheels)..."
$env:CMAKE_ARGS = "-DGGML_NATIVE=ON"
& $pip install -r requirements.txt --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

New-Item -ItemType Directory -Force -Path models, data, results | Out-Null

$llamaPath = "models\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
if (-not (Test-Path $llamaPath)) {
    Write-Host "Downloading Llama 3.1 8B Instruct GGUF (~4.9 GB)..." -ForegroundColor Yellow
    curl.exe -L --fail --retry 10 -C - -o $llamaPath `
      "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
} else {
    Write-Host "Found Llama 3.1 GGUF model in models/." -ForegroundColor Green
}

Write-Host "Downloading Contriever & LongMemEval benchmark dataset..." -ForegroundColor Cyan
& $python -c "from huggingface_hub import hf_hub_download, snapshot_download; snapshot_download('facebook/contriever', local_dir='models/contriever', allow_patterns=['*.json', '*.txt', 'pytorch_model.bin', '*.safetensors']); hf_hub_download('xiaowu0162/longmemeval-cleaned', 'longmemeval_oracle.json', repo_type='dataset', local_dir='data')"

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Start the chatbot with:" -ForegroundColor White
Write-Host "  .venv\Scripts\python app.py" -ForegroundColor Cyan
Write-Host "Or with a specific user profile:" -ForegroundColor White
Write-Host "  .venv\Scripts\python app.py --user alice" -ForegroundColor Cyan
