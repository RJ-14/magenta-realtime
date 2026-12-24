# Windows Phase A+ Setup Script for Magenta RealTime (Quadro P4000 / Pascal sm_61+)
# Run from the repository root in a Developer PowerShell for VS 2022 (so nvcc + cl.exe are on PATH):
#   powershell -ExecutionPolicy Bypass -File examples\windows\install_windows.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== 1. Creating Python venv (3.12/3.13 required for Pascal sm_61 PyTorch) ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv 2>$null
        if ($LASTEXITCODE -ne 0) {
            py -3.13 -m venv .venv 2>$null
        }
        if ($LASTEXITCODE -ne 0) {
            python -m venv .venv
        }
    } else {
        python -m venv .venv
    }
}
& .venv\Scripts\Activate.ps1
python --version

Write-Host "=== 2. Installing PyTorch 2.6.0 + CUDA 12.4 (last release with Pascal sm_61 / Quadro P4000 support) ===" -ForegroundColor Cyan
pip install --upgrade pip wheel setuptools ninja
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to install torch==2.6.0+cu124. Make sure Python is 64-bit 3.12 or 3.13 (not 3.14, since PyTorch 2.8+ dropped Pascal sm_61)."
    exit 1
}

Write-Host "=== 3. Installing runtime dependencies (audio, MIDI, web UI server) ===" -ForegroundColor Cyan
pip install numpy scipy safetensors einops soundfile sounddevice python-rtmidi fastapi uvicorn websockets sentencepiece huggingface_hub click tensorflow librosa resampy

Write-Host "=== 4. Compiling Pascal W4A32/W8A32 CUDA GEMV kernel (core/cuda) ===" -ForegroundColor Cyan
$env:TORCH_CUDA_ARCH_LIST = "6.1+PTX"
pip install --no-build-isolation --force-reinstall --no-deps ./core/cuda

Write-Host "=== 5. Building the official MRT2 React UI (optional, requires Node.js) ===" -ForegroundColor Cyan
if (Get-Command npm -ErrorAction SilentlyContinue) {
    Push-Location examples
    npm install
    npm --prefix mrt2/ui run build
    Pop-Location
} else {
    Write-Host "Node.js not found - skipping React UI build (server will use built-in fallback UI)." -ForegroundColor Yellow
}

Write-Host "=== Setup Complete! ===" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Benchmark your P4000:"
Write-Host "       python examples\windows\bench_cuda.py --model mrt2_small --bits 4 --steps 100"
Write-Host "       python examples\windows\bench_cuda.py --model mrt2_base  --bits 4 --group-size 64 --steps 100"
Write-Host "  2. Launch the real-time app:"
Write-Host "       python examples\windows\server.py --model mrt2_small --checkpoint path\to\mrt2_small.safetensors --bits 4"
