# Magenta RealTime — Native Windows Standalone App (Phase B)

C++20 / CUDA standalone executable (`MagentaRTWindows.exe`) combining:
- **Pascal (`sm_61`) W4A32/W8A32 + fused RMSNorm/KV-update CUDA kernels** (`core/cuda/`)
- **LibTorch C++ CUDA Graph** 1-frame streaming execution (auto-discovered from `.venv` — no separate LibTorch download!)
- **Native Windows WASAPI** 48 kHz stereo float32 audio (`wasapi_audio.h`, MMCSS Pro Audio priority, lock-free `StereoRing`)
- **Native Windows WinMM MIDI** input (`winmm_midi.h`, onset-latching `MidiNoteTracker`)
- **Microsoft Edge WebView2** native desktop window hosting the official macOS MRT2 React UI (`examples/mrt2/ui/dist`)

Generation runs entirely in C++. Text prompts and model downloads start a Python helper from the repo's `.venv`; without it the app still plays, but prompts keep the current style.

## 1. Export a Quantized `.pt` Model (One-Time, from `.venv`)

First rebuild `core/cuda` so the `TORCH_LIBRARY(magentart)` ops are compiled in:

```bat
pip install --no-build-isolation --force-reinstall --no-deps ./core/cuda
```

Then export `mrt2_small` or `mrt2_base`:

```bat
python magenta_rt\torch\export_libtorch.py ^
    --model mrt2_small ^
    --checkpoint downloads\checkpoints\mrt2_small.safetensors ^
    --bits 8 --group-size 64 ^
    --output exports\mrt2_small_w8a32_q12.pt

python magenta_rt\torch\export_libtorch.py ^
    --model mrt2_base ^
    --checkpoint downloads\checkpoints\mrt2_base.safetensors ^
    --bits 4 --group-size 64 --active-codebooks 12 ^
    --output exports\mrt2_base_w4a32_q12.pt
```

Export MRT2 models again if your files don't end in `_q12.pt`: older exports contain an attention bug that makes them ignore the prompt.

*(You can omit `--checkpoint` if you just want to test build + C++ benchmark speed first.)*

## 2. Build `MagentaRTWindows.exe`

Open **`x64 Native Tools Command Prompt for VS 2022`** in the repo root:

```bat
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4
cmake -S examples/windows/native -B build_win -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_win
```

## 3. Run & Benchmark

Make sure `.venv\Lib\site-packages\torch\lib` is on `PATH` (for `torch_cuda.dll` / `c10_cuda.dll`):

```bat
set PATH=%CD%\.venv\Lib\site-packages\torch\lib;%PATH%

:: Pure C++ CUDA Graph benchmark:
build_win\MagentaRTWindows.exe exports\mrt2_base_w4a32_q12.pt --bench 100

:: Launch native desktop app (WebView2 UI + WASAPI + WinMM MIDI):
build_win\MagentaRTWindows.exe exports\mrt2_small_w8a32_q12.pt
```
