# Magenta RealTime — Windows CUDA Implementation (Phase A+)

Real-time streaming Magenta RealTime 2 (MRT2) for Windows workstations with NVIDIA GPUs, specifically engineered for **Pascal (`sm_61`, Quadro P4000 8 GB)** + multi-core Xeon CPUs.

## Architecture (Phase A+ → Phase B Ready)

- **`core/cuda/`**: Standalone Pascal-friendly **W4A32 / W8A32** warp-cooperative CUDA GEMV kernels (`w4a32_gemv.cuh`, `w4a32_gemv.cu`). Avoids FP16 Tensor Core instructions (which run at 1/64 speed on Pascal) and accumulates in full-speed FP32 while cutting VRAM bandwidth by 4×–8×. Reusable directly in C++ for Phase B.
- **`magenta_rt/torch/`**: Pure PyTorch + CUDA streaming Depthformer + SpectroStream decoder + direct JAX `.safetensors` checkpoint loader + **`torch.cuda.CUDAGraph`** 1-frame capture/replay (< 0.2 ms CPU launch overhead per 40 ms frame).
- **`examples/windows/server.py`**: FastAPI + WebSocket host that serves the **exact macOS MRT2 React UI** (`examples/mrt2/ui/`) via an injected `window.webkit.messageHandlers.auHost` WebSocket shim, driving live WASAPI/ASIO audio (`sounddevice`), MIDI, and MusicCoCa prompt blending.

## Prerequisites on Windows

1. **NVIDIA Driver** + **CUDA Toolkit 12.4.1** (Pascal `sm_61` is supported through CUDA 12.4 + PyTorch `2.6.0+cu124`).
2. **Visual Studio 2022 Build Tools** (Desktop development with C++, run builds from **x64 Native Tools Command Prompt for VS 2022**).
3. **Python 3.12** and **Node.js 20+** (for building the MRT2 React UI).

## Verified Quadro P4000 (8 GB, Pascal `sm_61`) Benchmarks

Budget is **40.0 ms / frame** (25 Hz, `RTF < 1.0`):

| Model | Mode | Mean | P50 | P95 | VRAM | Status |
|---|---|---|---|---|---|---|
| `mrt2_small` (230M, W4A32, 12 RVQs) | Python CUDA Graph | **16.94 ms** | 17.32 ms | 18.50 ms | 439 MB | **REAL-TIME (0.42×)** |
| `mrt2_base` (2.4B, W4A32 g=64, 8 RVQs) | Python CUDA Graph | **28.96 ms** | 28.74 ms | 30.44 ms | 1.80 GB | **REAL-TIME (0.72×)** |
| `mrt2_base` (2.4B, W4A32 g=64, 8 RVQs) | **Phase B Native C++ (`MagentaRTWindows.exe`)** | **29.01 ms** | 28.27 ms | 31.22 ms | 1.80 GB | **REAL-TIME (0.73×)** |

These numbers predate the fused kernels in `core/cuda` 0.2.0. With them:

| Pipeline (Python CUDA Graph) | Mean before | Mean after | P95 after | Change |
|---|---|---|---|---|
| `mrt2_small` (W4A32) | 14.0 ms | **10.8 ms** | 11.2 to 14.5 ms | 23 % less |
| `mrt2_base` (W4A32 g=64, 8 RVQs) | 33.7 ms | **29.1 ms** | 30.0 to 34.9 ms | about 14 % less |
| `mrt3_base` audio-to-audio | 49.5 ms | **32.5 ms** | 34.3 to 39.7 ms | about 34 % less |

Average of two alternating 200-frame runs per version, untrained weights, silent input. The card heated from 66 to 82 °C and lowered its clock (1708 to 1202-1544 MHz) during the later runs, so the `mrt2_base` and `mrt3_base` changes are approximate, and "before" is slower here than in the older table. One `mrt3_base` run after the change had a P99 of 42.6 ms, so a hot card can still miss single frames.

## Updating

After pulling changes to `core/cuda`, rebuild it from the **x64 Native Tools Command Prompt for VS 2022**:

```bat
.venv\Scripts\activate.bat
set DISTUTILS_USE_SDK=1
set TORCH_CUDA_ARCH_LIST=6.1+PTX
pip install --no-build-isolation --force-reinstall --no-deps ./core/cuda
```

`bench_cuda.py` prints whether the fused kernels are in use. Without them everything still runs, only slower.

## Quick Start

Open **x64 Native Tools Command Prompt for VS 2022** in the repo root and run:

```bat
powershell -ExecutionPolicy Bypass -File examples\windows\install_windows.ps1
```

### 1. Benchmark Your Quadro P4000 (no checkpoint download needed)

```bat
.venv\Scripts\activate.bat

REM MRT2 Small (230M):
python examples\windows\bench_cuda.py --model mrt2_small --bits 8 --steps 100

REM MRT2 Base (2.4B, W4A32 g=64, 8 RVQs):
python examples\windows\bench_cuda.py --model mrt2_base --bits 4 --group-size 64 --active-codebooks 8 --steps 100

REM MRT3 Base End-to-End (SpectroStream Encoder + MRT3 Base + Decoder):
python examples\windows\a2a_live_windows.py --bench 100
```

### 2. Run MRT2 Live Real-Time App (Phase A+ Web Server or Phase B Native C++ App)

**Once (recommended): calibrate the 4-bit weights of `mrt2_base`.** Plain 4-bit rounding makes it follow the prompt less well than the full-precision model. Calibration (GPTQ) lets the model play 16 styles, records what every layer sees, and picks 4-bit weights with far less error for those inputs. Format and speed stay the same. On a P4000 it took 18 minutes for `mrt2_base` and used up to 31 GB of RAM. Stop the app first.
```bat
python -m magenta_rt.torch.gptq mrt2_base
```
The result goes into `checkpoints\calibrated\` and is used automatically by the app, the benchmark and new `.pt` exports with the same group size. Delete the file to go back to plain rounding.

**Phase A+ (FastAPI + WebSocket + Official MRT2 React UI):**
```bat
python examples\windows\server.py ^
    --model mrt2_base ^
    --checkpoint "%USERPROFILE%\Documents\Magenta\magenta-rt-v3\checkpoints\mrt2_base.safetensors" ^
    --resources "%USERPROFILE%\Documents\Magenta\magenta-rt-v3\resources"
```
The weight format is chosen per model: 8-bit for `mrt2_small`, 4-bit for `mrt2_base`. Use `--bits` and `--group-size` to override it.
Then open **http://127.0.0.1:8765** in Edge/Chrome.

The full interface needs one build (Node.js required); without it the server shows a simple page with the prompt, prompt strength, temperature and top-k:
```bat
cd examples
npm install
npm --prefix mrt2/ui run build
```
If another checkout already has it, add `--ui-dir path\to\examples\mrt2\ui\dist` instead.

**Phase B (Native Windows C++20 Standalone App — WASAPI + WinMM MIDI + WebView2):**
See [examples/windows/native/README.md](native/README.md).

### 3. Run MRT3 Live Audio-to-Audio Accompaniment

**In the same page:** start the server as above and pick `mrt3_base` in the model menu (or start with `--model mrt3_base`; add `--auto-download` to fetch the model first). A "Live input" bar appears at the top:

- **Input** and **Channel:** your microphone or audio interface. For a mono instrument on one jack, choose "Left only" or "Right only".
- **Input level:** gain before the model hears you. Keep the meter high but out of the red.
- **It plays:** the part the model adds, such as bass or drums.

Press play and make music. Use headphones, otherwise the model hears itself through the microphone. Switching between MRT2 and MRT3 reloads the model, because an 8 GB card can't hold both. Temperature, top-k and prompt strength are remembered separately for each family. MIDI notes and "No Drums" don't steer MRT3.

**As a separate script:** download `mrt3_base.safetensors`, `spectrostream/encoder.safetensors`, and `musiccoca/` from Hugging Face (`google/magenta-realtime-3`), then jam live (use headphones):

```bat
python examples\windows\a2a_live_windows.py ^
    --checkpoint "%USERPROFILE%\Documents\Magenta\magenta-rt-v3\checkpoints\mrt3_base.safetensors" ^
    --encoder-checkpoint "%USERPROFILE%\Documents\Magenta\magenta-rt-v3\resources\spectrostream\encoder.safetensors" ^
    --resources "%USERPROFILE%\Documents\Magenta\magenta-rt-v3\resources" ^
    --prompt "warm jazz bass" --role bass
```
