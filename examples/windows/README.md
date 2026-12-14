# Magenta RealTime — Windows CUDA Implementation (Phase A+)

Real-time streaming Magenta RealTime 2 (MRT2) for Windows workstations with NVIDIA GPUs, specifically engineered for **Pascal (`sm_61`, Quadro P4000 8 GB)** + multi-core Xeon CPUs.

## Architecture (Phase A+ → Phase B Ready)

- **`core/cuda/`**: Standalone Pascal-friendly **W4A32 / W8A32** warp-cooperative CUDA GEMV kernels (`w4a32_gemv.cuh`, `w4a32_gemv.cu`). Avoids FP16 Tensor Core instructions (which run at 1/64 speed on Pascal) and accumulates in full-speed FP32 while cutting VRAM bandwidth by 4×–8×. Reusable directly in C++ for Phase B.
- **`magenta_rt/torch/`**: Pure PyTorch + CUDA streaming Depthformer + SpectroStream decoder + direct JAX `.safetensors` checkpoint loader + **`torch.cuda.CUDAGraph`** 1-frame capture/replay (< 0.2 ms CPU launch overhead per 40 ms frame).
- **`examples/windows/server.py`**: FastAPI + WebSocket host that serves the **exact macOS MRT2 React UI** (`examples/mrt2/ui/`) via an injected `window.webkit.messageHandlers.auHost` WebSocket shim, driving live WASAPI/ASIO audio (`sounddevice`), MIDI, and MusicCoCa prompt blending.

## Prerequisites on Windows

1. **NVIDIA Driver** + **CUDA Toolkit 12.1** (Pascal `sm_61` is supported through CUDA 12.x).
2. **Visual Studio 2022 Build Tools** (Desktop development with C++, for `cl.exe`).
3. **Python 3.12** and **Node.js 20+** (for building the MRT2 React UI).

## Quick Start

Open **Developer PowerShell for VS 2022** in the repo root and run:

```powershell
powershell -ExecutionPolicy Bypass -File examples\windows\install_windows.ps1
```

### 1. Benchmark Your Quadro P4000 (no checkpoint download needed)

```powershell
.venv\Scripts\Activate.ps1

# Guaranteed real-time target (230M params):
python examples\windows\bench_cuda.py --model mrt2_small --bits 4 --steps 100

# Stretch target (2.4B params at W4A32):
python examples\windows\bench_cuda.py --model mrt2_base --bits 4 --group-size 64 --steps 100
```

Target budget is **40.0 ms / frame** (25 Hz, `RTF < 1.0`).

### 2. Download Checkpoints & MusicCoCa Resources

Download `mrt2_small.safetensors` (or `mrt2_base.safetensors`) and the `musiccoca/` TFLite assets from Hugging Face (`google/magenta-realtime-2`), or run:

```powershell
mrt checkpoints download mrt2_small
mrt models init
```

### 3. Run the Live Real-Time App

```powershell
python examples\windows\server.py `
    --model mrt2_small `
    --checkpoint "$env:USERPROFILE\Documents\Magenta\magenta-rt-v3\checkpoints\mrt2_small.safetensors" `
    --resources "$env:USERPROFILE\Documents\Magenta\magenta-rt-v3\resources" `
    --bits 4
```

Then open **http://127.0.0.1:8765** in Edge/Chrome (or wrap it in a WebView2 window for Phase B).
