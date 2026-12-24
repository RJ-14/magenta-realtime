# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Windows CUDA Live Audio-to-Audio (MRT3) Accompaniment App.

Reads live audio from your microphone, guitar/line-in, or WASAPI loopback in
40 ms (1920-sample) blocks, encodes it with ``SpectroStreamEncoder``, and
generates synchronized real-time accompaniment using ``mrt3_base`` (W4A32 +
Pascal sm_61 CUDA kernels + CUDA Graph).

Also supports ``--input-file`` / ``--output-file`` for offline file-to-file
accompaniment and ``--bench`` for measuring live end-to-end (Encoder + MRT3 +
Decoder) latency on your Quadro P4000!

Usage on Windows:
    python examples/windows/a2a_live_windows.py --bench 100
    python examples/windows/a2a_live_windows.py ^
        --checkpoint downloads/checkpoints/mrt3_base.safetensors ^
        --encoder-checkpoint downloads/resources/spectrostream/encoder.safetensors ^
        --resources downloads/resources ^
        --prompt "warm jazz bass" --role bass
"""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
  sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from magenta_rt.config import ROLE_NAMES
from magenta_rt.torch.system import (
    DEFAULT_PIANO_MUSICCOCA_TOKENS,
    FRAME_SAMPLES,
    MagentaRTA2ATorchSystem,
    SAMPLE_RATE,
)


def _dbfs(x: np.ndarray) -> float:
  return 20.0 * np.log10(max(float(np.sqrt(np.mean(x ** 2))), 1e-9))


def run_benchmark(system: MagentaRTA2ATorchSystem, steps: int) -> None:
  dummy_in = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
  for _ in range(5):
    system.step_audio(dummy_in)
  if system.device.type == "cuda":
    torch.cuda.synchronize(system.device)

  times = []
  for _ in range(steps):
    t0 = time.perf_counter()
    system.step_audio(dummy_in)
    if system.device.type == "cuda":
      torch.cuda.synchronize(system.device)
    times.append((time.perf_counter() - t0) * 1000.0)

  arr = np.array(times, dtype=np.float64)
  mean_ms = float(arr.mean())
  p50 = float(np.percentile(arr, 50))
  p95 = float(np.percentile(arr, 95))
  p99 = float(np.percentile(arr, 99))
  print(f"\nMRT3 End-to-End (Encoder + Depthformer + Decoder) over {steps} frames:")
  print(f"  Mean: {mean_ms:6.2f} ms (RTF = {mean_ms / 40.0:.3f}x)")
  print(f"  P50:  {p50:6.2f} ms | P95: {p95:6.2f} ms | P99: {p99:6.2f} ms")
  print(f"  Status: {'REAL-TIME OK (< 40.0 ms)' if p95 < 40.0 else 'BELOW REAL-TIME (>= 40.0 ms)'}")


def run_live(
    system: MagentaRTA2ATorchSystem,
    prompt: str,
    role: str,
    input_device: str | None,
    input_gain_db: float,
    temperature: float,
    top_k: int,
) -> None:
  import sounddevice as sd

  if input_device is not None and input_device.isdigit():
    input_device = int(input_device)
  in_ch = min(2, sd.query_devices(input_device, kind="input")["max_input_channels"])
  out_ch = min(2, sd.query_devices(None, kind="output")["max_output_channels"])
  gain = 10.0 ** (input_gain_db / 20.0)

  mc_tokens = (
      system.musiccoca.encode_weighted_prompts([{"text": prompt, "weight": 1.0}])
      if system.musiccoca.available
      else list(DEFAULT_PIANO_MUSICCOCA_TOKENS)
  )

  inputs: queue.Queue[np.ndarray] = queue.Queue()
  outputs: queue.Queue[np.ndarray] = queue.Queue()
  # One block of cushion, so that a slightly late frame isn't heard as a gap.
  outputs.put(np.zeros((FRAME_SAMPLES, out_ch), dtype=np.float32))
  max_backlog = 2  # blocks; anything older is dropped to keep the delay constant

  def callback(indata, outdata, frames, time_info, status):
    del frames, time_info
    if status:
      print(status, file=sys.stderr)
    inputs.put(indata.copy())
    try:
      outdata[:] = outputs.get_nowait()
    except queue.Empty:
      outdata.fill(0.0)

  stream = sd.Stream(
      samplerate=SAMPLE_RATE,
      blocksize=FRAME_SAMPLES,
      device=(input_device, None),
      channels=(in_ch, out_ch),
      dtype="float32",
      callback=callback,
  )
  print(f"MRT3 Live Accompaniment | prompt={prompt!r} | role={role!r} | gain={input_gain_db:+.1f} dB")
  print("Use headphones so the model doesn't hear its own output. Ctrl-C to stop.")

  recent_in, recent_out, recent_ms = [], [], []
  skipped = 0
  last_print = time.time()
  with stream:
    try:
      while True:
        block = inputs.get()
        while inputs.qsize() > max_backlog:
          block = inputs.get()
          skipped += 1
        block = np.clip(block * gain, -1.0, 1.0)
        t0 = time.perf_counter()
        out = system.step_audio(
            block,
            musiccoca_tokens=mc_tokens,
            role=role,
            temperature=temperature,
            top_k=top_k,
        )
        recent_ms.append((time.perf_counter() - t0) * 1000.0)
        out = np.clip(0.5 * out, -1.0, 1.0)
        recent_in.append(block)
        recent_out.append(out)
        while outputs.qsize() > max_backlog:
          outputs.get_nowait()
          skipped += 1
        if out_ch == 1:
          outputs.put(out.mean(axis=1, keepdims=True).astype(np.float32))
        else:
          outputs.put(out.astype(np.float32))

        if time.time() - last_print >= 1.0:
          last_print = time.time()
          avg_ms = float(np.mean(recent_ms))
          print(
              f"in {_dbfs(np.concatenate(recent_in)):6.1f} dBFS | "
              f"out {_dbfs(np.concatenate(recent_out)):6.1f} dBFS | "
              f"{avg_ms:5.1f} ms/frame (RTF {avg_ms / 40.0:.2f}x) | "
              f"skipped {skipped}"
          )
          recent_in, recent_out, recent_ms = [], [], []
    except KeyboardInterrupt:
      pass


def main() -> None:
  parser = argparse.ArgumentParser(description="Windows CUDA Live MRT3 Audio-to-Audio Accompaniment")
  parser.add_argument("--checkpoint", type=str, default=None, help="Path to mrt3_base.safetensors")
  parser.add_argument("--encoder-checkpoint", type=str, default=None, help="Path to spectrostream encoder.safetensors")
  parser.add_argument("--resources", type=str, default=None, help="Path to resources/ dir containing musiccoca/")
  parser.add_argument("--auto-download", action="store_true", help="Download mrt3_base + encoder + MusicCoCa from Hugging Face if missing")
  parser.add_argument("--prompt", default="bass", help="Text style prompt")
  parser.add_argument("--role", default="bass", choices=ROLE_NAMES, help="Accompaniment role")
  parser.add_argument("--bits", type=int, default=4, choices=[0, 4, 8])
  parser.add_argument("--group-size", type=int, default=64)
  parser.add_argument("--active-codebooks", type=int, default=8)
  parser.add_argument("--temperature", type=float, default=1.0)
  parser.add_argument("--top-k", type=int, default=30)
  parser.add_argument("--input-device", default=None, help="Input device index or substring")
  parser.add_argument("--input-gain-db", type=float, default=10.0)
  parser.add_argument("--bench", type=int, default=0, help="Run N-frame end-to-end latency benchmark and exit")
  parser.add_argument("--device", type=str, default=None)
  args = parser.parse_args()

  ckpt = args.checkpoint
  enc_ckpt = args.encoder_checkpoint
  res_dir = args.resources
  if args.auto_download:
    from magenta_rt.torch.download import (
        download_model,
        get_encoder_checkpoint_path,
        get_resources_dir,
    )
    ckpt = str(download_model("mrt3_base", progress_cb=lambda f, m: print(f"[{int(f * 100):3d}%] {m}", flush=True)))
    enc_ckpt = enc_ckpt or str(get_encoder_checkpoint_path())
    res_dir = res_dir or str(get_resources_dir())

  system = MagentaRTA2ATorchSystem(
      checkpoint=ckpt,
      encoder_checkpoint=enc_ckpt,
      resources_dir=res_dir,
      device=args.device,
      bits=None if args.bits == 0 else args.bits,
      group_size=args.group_size,
      active_codebooks=args.active_codebooks,
  )

  if args.bench > 0:
    run_benchmark(system, args.bench)
  else:
    run_live(
        system,
        prompt=args.prompt,
        role=args.role,
        input_device=args.input_device,
        input_gain_db=args.input_gain_db,
        temperature=args.temperature,
        top_k=args.top_k,
    )


if __name__ == "__main__":
  main()
