# Project Handoff — Magenta RealTime Windows CUDA Port

## 1. Repository & Current State
- **Repo:** `RJ-14/magenta-realtime`
- **Branch:** `windows-cuda` (pushed to `origin/windows-cuda`, base commit `88817e8`)
- **Goal:** Run Google's Magenta RealTime (MRT2 & MRT3) in real time (**< 40.0 ms/frame @ 25 Hz**, 1920 stereo samples @ 48 kHz) on Windows, matching the macOS Pro standalone app.
- **Target Hardware (User's Windows PC):** 16-core Xeon, 64 GB RAM, **NVIDIA Quadro P4000 (8 GB Pascal `sm_61`, no Tensor Cores, 243 GB/s bandwidth, FP16 is 1/64th FP32 speed)**.
- **Constraint:** Do not modify existing JAX/MLX model code (other than the safe Windows TFLite fallback already in `magenta_rt/musiccoca.py`). Always commit and push changes to `origin/windows-cuda` so the user can `git pull` and run on their Windows PC.

## 2. What Is Built & Verified

### Architecture & Key Files
- **PyTorch / CUDA model backend (`magenta_rt/torch/`):**
  - `transformer.py`, `depthformer.py` — Streaming Depthformer (`mrt2_tiny`, `mrt2_small`, `mrt2_base`, `mrt3_base`) with circular KV caches, RoPE, attention sinks, distance-aware dropout, and Gumbel top-k sampling.
  - `spectrostream.py` — Streaming `SpectroStreamDecoder` (causal Conv2D / overlap-add Conv2DTranspose / stereo `BatchedParallelChannels` / causal overlap-add iSTFT) and `SpectroStreamEncoder` (for MRT3 A2A).
  - `load_weights.py` — Direct `safetensors.numpy` loader for official JAX `.safetensors` checkpoints (zero JAX dependency on Windows).
  - `quantize.py` — Pascal-friendly group-wise affine **W4A32 / W8A32** weight-only quantization (FP32 activations & accumulation, skips `to_logits` and `mulan_adapter` at 4-bit).
  - `cuda_graph_runner.py` — `CUDAGraphFrameRunner` (MRT2) and fused `CUDAGraphA2AFrameRunner` (MRT3 Encoder + Depthformer + Decoder in a single CUDA Graph), plus `prefill_silence()` with state snapshotting.
  - `system.py` — `MagentaRTTorchSampler`, `MagentaRTTorchSystem`, `MagentaRTA2ATorchSystem`, `MidiNoteTracker`, `StereoRingBuffer`, `WindowsMusicCoCaWrapper`, and `TorchRealtimeEngine`.
  - `download.py` — In-app/CLI Hugging Face downloader for `mrt2_small`, `mrt2_base`, `mrt3_base`, `encoder.safetensors`, and `musiccoca` resources into `~/Documents/Magenta/magenta-rt-v3/`.
  - `export_libtorch.py` — Exports quantized stateful TorchScript `.pt` models (`StatefulExportWrapper` / `StatefulA2AExportWrapper`) with 100-frame silent prefill baked into `state_*` buffers.
- **Custom Pascal CUDA Extension (`core/cuda/`):**
  - `w4a32_gemv.cu`, `torch_ops.cpp`, `torch_library_ops.cpp`, `setup.py` — 4-row-per-warp coalesced W4A32/W8A32 GEMV kernels, fused RMSNorm, and in-place circular `kv_cache_update` (registered as both pybind11 `magenta_rt_cuda` and `torch.ops.magentart::*` for LibTorch).
- **Phase A+ Python Real-Time Host + Official React UI (`examples/windows/`):**
  - `server.py` — FastAPI + WebSocket bridge serving the built `examples/mrt2/ui/dist` React UI (`window.webkit.messageHandlers.auHost` shim), WASAPI audio via `sounddevice`, MIDI, MusicCoCa text prompts, and model downloader.
  - `a2a_live_windows.py` — Live MRT3 audio-to-audio accompaniment script.
  - `bench_cuda.py` — Frame latency & stage profiler.
- **Phase B Native C++20 Host (`core/windows/` & `examples/windows/native/`):**
  - `cuda_realtime_runner.{h,cpp}`, `wasapi_audio.{h,cpp}` (output + input for MRT3), `winmm_midi.{h,cpp}`, `main.cpp` — Builds `build_win\MagentaRTWindows.exe` using LibTorch CUDA Graphs + WASAPI + WinMM MIDI + WebView2.
- **Windows MusicCoCa (`magenta_rt/musiccoca.py`):**
  - Added `tensorflow.lite.python.interpreter.Interpreter` fallback (since `ai_edge_litert` has no Windows wheel). Works natively on Windows with XNNPACK.
- **Tests:** `tests/test_torch_backend.py` (run with `PYTHONPATH=. .venv/bin/pytest tests/test_torch_backend.py -k "not jax" -q`; 8/8 passing).

### Verified Real-Time Benchmarks on User's Quadro P4000
| Pipeline | Mode | Mean | P50 | P95 | Status |
|---|---|---|---|---|---|
| `mrt2_small` (230M, W4A32, 12 RVQs) | Python CUDA Graph | **16.94 ms** | 17.32 ms | 18.50 ms | REAL-TIME (0.42×) |
| `mrt2_base` (2.4B, W4A32 g=64, 8 RVQs) | Python CUDA Graph | **28.96 ms** | 28.74 ms | 30.44 ms | REAL-TIME (0.72×) |
| `mrt2_base` (2.4B, W4A32 g=64, 8 RVQs) | C++ `MagentaRTWindows.exe` | **29.01 ms** | 28.27 ms | 31.22 ms | REAL-TIME (0.73×) |
| `mrt3_base` (2.4B + Enc + Dec, 8 RVQs) | Fused Python CUDA Graph | **38.26 ms** | 38.01 ms | 39.77 ms | REAL-TIME (0.96×) |

### Verified Numerical Parity
- `w4a32_linear`: `max_diff = 4.39e-5`, `w8a32_linear`: `max_diff = 4.58e-5`, `rmsnorm`: `0.0`, `kv_cache_update`: `0.0`.
- `mrt2_base.safetensors` parameter audit: `2,459,163,592 / 2,459,163,592` loaded (`diff = 0`).
- Full JAX-vs-PyTorch `MagentaRTSampler` parity (randomized weights, wrapping KV cache): `wav max_diff = 0.0000`.
- `SpectroStreamDecoder` on real `mrt2_base.safetensors` with `SILENT_SPECTROSTREAM_TOKENS`: `peak = 1.54e-7` (perfect digital silence).
- 35-frame `CUDAGraphFrameRunner` vs eager parity (crossing 26-frame KV-cache wrap): `tok_diff = 0`, `wav_diff = 1.13e-5`.

## 2b. Performance & Robustness Pass (Claude, 2026-12-24)

Before and after on the P4000 (2026-12-24):

| Pipeline (Python CUDA Graph) | Mean before | Mean after | P95 after | Change |
|---|---|---|---|---|
| `mrt2_small` (W4A32) | 14.0 ms | **10.8 ms** | 11.2 to 14.5 ms | 23 % less |
| `mrt2_base` (W4A32 g=64, 8 RVQs) | 33.7 ms | **29.1 ms** | 30.0 to 34.9 ms | about 14 % less |
| `mrt3_base` audio-to-audio | 49.5 ms | **32.5 ms** | 34.3 to 39.7 ms | about 34 % less |

Average of two alternating 200-frame runs per version, untrained weights, silent input. The card heated from 66 to 82 °C and lowered its clock (1708 to 1202-1544 MHz) during the later runs, so the `mrt2_base` and `mrt3_base` changes are approximate, and "before" is slower here than in the older table. One `mrt3_base` run after the change had a P99 of 42.6 ms, so a hot card can still miss single frames.

- **Kernels (`core/cuda/`, extension version 0.2.0, needs a rebuild):** shorter inner loops in the W4/W8 GEMV, plus fused ops `quantized_linear_gelu`, `rmsnorm_add`, `attention_step` and `sample_topk` (`fused_ops.cu`). The four original ops keep their schemas, so existing `.pt` exports still load, but only a re-export uses the fused ops.
- **Model (`magenta_rt/torch/`):** `MagentaRTTorchSampler.prepare_for_inference()` quantizes layer by layer (no full FP32 model on the 8 GB card), merges the QKV projections and picks the fused path. `cuda_ops.py` falls back to plain PyTorch when the extension is missing or old. 4-bit quantization now uses a least-squares fit.
- **Python engine/server:** the inference thread owns the model (reset and model switch no longer race with it), prompts are encoded on their own thread, and the UI gets state once and then only changes.
- **Native app:** text prompts work through `python -m magenta_rt.torch.prompt_server` (a helper process that needs the `.venv`); a failed model switch keeps the old model; one interleaved ring keeps left and right in step; stop drops queued audio; MIDI source selection and WASAPI device loss are handled.
- **MRT3** style tokens now keep only the 6 coarsest MusicCoCa levels, like the MLX default. MRT2 still uses all 12 (commit 651a9a1), while the Mac app masks 6. Compare by ear.
- **Tests without a GPU:** `tests/test_cuda_kernels.py` runs the real `.cu` sources on a CPU simulator against PyTorch, and `tests/test_windows_runner.py` runs the native runner under the address, undefined-behavior and thread sanitizers.
- **Checked on the PC:** whole models match on the GPU, and the native app builds and links with MSVC 19.44, CUDA 12.4 and WebView2.
- **Not checked yet:** launching the native app, live audio, sound quality, a long run with real weights on a warm card, and native timings after this pass.

## 2c. MRT2 Prompt Fix (Claude, 2026-12-24)

- **Root cause of "soundscape" output that ignored the prompt:** the attention sink logits used the scaled query. `sequence_layers` applies the query scale to cached keys only, never to sinks. This affected every self- and cross-attention layer of all MRT2 models. MRT3 uses sink scalars and was not affected.
- With real `mrt2_small` weights, logit correlation with the MLX model went from about 0.7 to 0.9999. `test_depthformer_logits_match_jax` now compares logits for MRT2 and MRT3. The older JAX test forced every token and compared only audio, so it could not see this.
- `mrt2_base` now uses all 12 codebooks by default. Skipping 4 feeds index-0 tokens back into the model and weakens prompt following. All 12 averaged 32.7 ms on the P4000 (1,500 frames, slowest 39.8 ms, card at 82 to 86 °C).
- MusicCoCa similarity between prompt and audio (`mrt2_base`, bfloat16 weights, two 20 s clips each): "piano arpeggios" 0.39 to 0.77, "funk bass groove" 0.33 to 0.83.
- **Re-export every MRT2 `.pt` file.** The bug is baked into old exports, so new ones have a new name (`mrt2_base_w4a32_q12.pt`) and the old ones are not picked up automatically. `core/cuda` does not need a rebuild for this fix.

## 2d. Calibrated 4-bit Weights (Claude, 2026-12-24)

- **Why:** the user heard the fixed `mrt2_base` as "a bit muddy and wandering". The live engine had 0 dropouts in 3 minutes on the P4000 (mean 31.8 ms, slowest 38.4 ms), so stutter is not the cause. Plain W4A32 (g=64) lowers the MusicCoCa prompt match against bfloat16 weights in all 8 combinations of 2 prompts and 4 slider presets (3 clips each): 0.77 to 0.67 on average for piano, 0.84 to 0.79 for funk. Group size 32 costs about 3 ms more and did not clearly help.
- **What:** `python -m magenta_rt.torch.gptq mrt2_base` ports GPTQ to PyTorch. It records layer inputs while the plain 4-bit model plays 16 fixed styles, then fits each layer and saves `checkpoints/calibrated/mrt2_base_w4_g64.safetensors`. `prepare_for_inference(checkpoint=...)` loads it when bits, group size and checkpoint size match. The packed format and the kernels are unchanged, so speed is too.
- **Result (cloud CPU, same 24 seeds):** mean prompt match with plain, calibrated and bfloat16 weights was 0.67, 0.77 and 0.77 for "piano arpeggios", and 0.79, 0.85 and 0.84 for "funk bass groove". Calibrated weights beat plain rounding in all 8 combinations.
- **Settings:** `cfg_musiccoca` 4.4 with temperature 1.1 gave the best prompt match with all three kinds of weights (calibrated: 0.81 piano, 0.88 funk). The defaults are unchanged until the user has compared them by ear.
- On the P4000, calibrating `mrt2_base` took 17.5 minutes, 31 GB of RAM and 4 GB of VRAM.
- **P4000 check (6 seeds each):** plain to calibrated 0.71 to 0.81 for piano and 0.81 to 0.83 for funk (the funk gain is within noise); 0.82 and 0.86 with `cfg_musiccoca` 4.4 and temperature 1.1. Calibration does not change the speed: 25.4 ms mean on a cooler card (1690 MHz), about 31 ms once it throttles to 1202 MHz.
- MRT3 is not supported yet: its calibration needs input audio.

## 2e. Format per Model (Claude, 2026-12-24)

- **`mrt2_small` now runs in 8-bit.** The user heard it as "soundscapey" in 4-bit. Mean prompt match over 6 clips each (cloud CPU; 4-bit g=64, 8-bit, FP32): piano 0.70, 0.75, 0.75; funk 0.78, 0.85, 0.84. `quantize.model_format()` picks the format per model, also when switching models in the UI, which used to keep the first model's group size. The native export is now `mrt2_small_w8a32_q12.pt`.
- **P4000 check:** 6 clips each, 4-bit to 8-bit: piano 0.62 to 0.71, funk 0.73 to 0.80 (FP32: 0.70 and 0.83). 8-bit takes 12.0 ms per frame (4-bit 9.9, FP32 16.2), about 15 ms on a hot card.
- `a2a_live_windows.py --bench 100` with the real MRT3 weights: mean 29.3 ms, slowest 33.1 ms, silent input. Live MRT3 audio is still untested.
- Removing all prompts keeps the last style, like the Mac app. It used to switch to a built-in piano style.

## 2f. MRT3 in the Server Page (Claude, 2026-12-27)

- `TorchRealtimeEngine` runs MRT3 with live input (`magenta_rt/torch/live_input.py`). `server.py` injects a "Live input" bar into both the simple page and the prebuilt React page, so no UI rebuild is needed.
- **Pacing:** the input stream sets the pace. The output starts behind a cushion of 10, 20 or 40 ms (the buffer setting), rebuilds it after a dropout, and both rings are trimmed so delay can't build up.
- **Switching:** the old model is freed before the new one loads. If the new one fails, the old one is loaded again and the page shows the error. MRT2 and MRT3 keep their own temperature, top-k and prompt strength.
- **P4000 check with a real microphone (output muted, sound not judged):** MRT3 for 60 s: mean 24.0 ms, slowest 31.2 ms, no dropouts. Changing input, channel and role while playing caused 2 dropouts in 61 s. Switching takes 85 to 110 s, and GPU memory didn't grow over four switches.

## 3. Most Recent Fix & Immediate Next Steps
- **Root cause of earlier echoey / non-musical output:** `mrt2_base` has a 20-second (500-frame) receptive field and sounded echoey/slurred when started from a cold zero KV cache. Adding **100-frame silent prefill** (matching the Mac app's `prefill_silence` using `SILENT_SPECTROSTREAM_TOKENS` via `forced_output`) fixed the offline WAV quality ("pretty good now actually").
- **Commit `88817e8` (just pushed, NOT YET live-tested by user):** Wired 100-frame silent prefill into `CUDAGraphFrameRunner`, `TorchRealtimeEngine` (startup + `select_model_async`), `export_libtorch.py` (baked into `.pt` `state_*` buffers), and `CudaRealtimeRunner` (snapshots initial buffers on load so `reset_buffers()` restores prefilled state).

### What to do next with the user:
1. **Verify live real-time audio quality** after `git pull`:
   - Quick test (no C++ rebuild): `python examples\windows\server.py --model mrt2_base --bits 4 --group-size 64` -> open `http://127.0.0.1:8765`, enter a prompt, press Play.
   - Native C++ test: re-export `python -m magenta_rt.torch.download mrt2_base --export`, rebuild `cmake --build build_win --config Release`, and launch `build_win\MagentaRTWindows.exe exports\mrt2_base_w4a32_q12.pt`.
2. **If `mrt2_base` W4A32 sounds noticeably noisier live than the W8A32 offline WAV:**
   - Either compare against lossless 8-bit `mrt2_small` (`--model mrt2_small --bits 8`, ~22 ms real-time on P4000), or port calibrated 4-bit GPTQ quantization from `magenta_rt/mlx/gptq.py` into `magenta_rt/torch/quantize.py`.
3. **Verify full interactive features:** on-screen keyboard / MIDI notes, MusicCoCa text prompt blending, Open Folder, `selectModel` hot-swapping, and MRT3 live audio-to-audio accompaniment (`examples/windows/a2a_live_windows.py` and `MagentaRTWindows.exe`).

## 4. User's Windows Environment & Notes
- Repo path on Windows: `C:\Users\Administrator\dev\mr` with Python 3.12 `.venv` (`torch==2.6.0+cu124`, `magenta_rt_cuda`, `tensorflow`, `sentencepiece`, `huggingface_hub`, `librosa`, `resampy`, `soundfile`, `sounddevice`).
- Downloaded checkpoints/resources live in `~/Documents/Magenta/magenta-rt-v3/` (`mrt2_base.safetensors` and `resources/musiccoca/` are already downloaded).
- CUDA Toolkit 12.4 + VS 2022 Build Tools installed (`x64 Native Tools Command Prompt for VS 2022`; set `DISTUTILS_USE_SDK=1` if rebuilding `core/cuda`).
- React UI (`examples/mrt2/ui/dist`) is already built.
- User prefers concise responses and exact Windows commands; avoid multiline `python -c` commands (PowerShell breaks on them).
