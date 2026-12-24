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

"""Latency benchmark for Magenta RealTime on Windows / NVIDIA CUDA GPUs.

Measures exact per-frame latency (ms/frame) and Real-Time Factor (RTF = ms / 40.0)
for ``mrt2_small``, ``mrt2_base``, and ``mrt3_base`` across FP32, W8A32, and W4A32
with and without CUDA Graphs.

Usage:
    python examples/windows/bench_cuda.py --model mrt2_small --bits 4 --steps 100
    python examples/windows/bench_cuda.py --model mrt2_base --bits 4 --group-size 64 --steps 100
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
  sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from magenta_rt.torch.cuda_graph_runner import CUDAGraphFrameRunner
from magenta_rt.torch.cuda_ops import has_fused_ops
from magenta_rt.torch.load_weights import load_checkpoint_weights
from magenta_rt.torch.quantize import has_cuda_extension
from magenta_rt.torch.system import (
    DEFAULT_PIANO_MUSICCOCA_TOKENS,
    MagentaRTTorchSampler,
    build_mrt2_conditioning_frame,
)


def run_benchmark(
    model_name: str,
    bits: int | None,
    group_size: int | None,
    steps: int,
    warmup: int,
    use_cuda_graph: bool,
    device_str: str | None,
    active_codebooks: int | None = None,
    profile_stages: bool = False,
    checkpoint: str | None = None,
) -> None:
  device = torch.device(
      device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
  )
  print(f"=== Magenta RealTime CUDA Benchmark ===")
  print(f"  Model:          {model_name}")
  print(f"  Device:         {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
  print(f"  Quantization:   {'FP32' if bits is None else f'W{bits}A32 (group_size={group_size or (32 if bits == 4 else 64)})'}")
  print(f"  Active RVQs:    {active_codebooks or 'all'}")
  print(f"  CUDA Extension: {'INSTALLED (fast sm_61 kernel)' if has_cuda_extension() else 'NOT BUILT (PyTorch fallback)'}")
  print(f"  Fused kernels:  {'yes' if has_fused_ops() else 'NO (rebuild core/cuda)'}")
  print(f"  CUDA Graph:     {use_cuda_graph and device.type == 'cuda'}")

  sampler = MagentaRTTorchSampler(model_name, num_active_codebooks=active_codebooks).eval()
  if checkpoint is not None:
    load_checkpoint_weights(sampler.depthformer, sampler.spectrostream, checkpoint)
  if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)
  sampler.prepare_for_inference(
      device, bits=bits, group_size=group_size, checkpoint=checkpoint
  )

  if device.type == "cuda":
    vram_mb = torch.cuda.memory_allocated(device) / (1024 * 1024)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    print(f"  Allocated VRAM: {vram_mb:.1f} MB (peak while loading: {peak_mb:.1f} MB)")

  runner = CUDAGraphFrameRunner(
      sampler.depthformer,
      sampler.spectrostream,
      batch_size=1,
      device=device,
      use_cuda_graph=use_cuda_graph,
      warmup_steps=warmup,
  )

  cond = build_mrt2_conditioning_frame(
      sampler.config.input_configs,
      musiccoca_tokens=list(DEFAULT_PIANO_MUSICCOCA_TOKENS),
  )
  cond_t = torch.from_numpy(cond.reshape(1, 1, -1))

  # Extra warmup before timed loop
  for _ in range(warmup):
    runner.step(cond_t)
  if device.type == "cuda":
    torch.cuda.synchronize(device)

  times_ms = []
  for _ in range(steps):
    t0 = time.perf_counter()
    runner.step(cond_t)
    if device.type == "cuda":
      torch.cuda.synchronize(device)
    times_ms.append((time.perf_counter() - t0) * 1000.0)

  arr = np.array(times_ms, dtype=np.float64)
  mean_ms = float(arr.mean())
  p50_ms = float(np.percentile(arr, 50))
  p95_ms = float(np.percentile(arr, 95))
  p99_ms = float(np.percentile(arr, 99))
  rtf = mean_ms / 40.0
  status = "REAL-TIME OK (< 40.0 ms)" if p95_ms < 40.0 else "BELOW REAL-TIME (>= 40.0 ms)"

  print(f"\nResults over {steps} frames (budget = 40.0 ms/frame @ 25 Hz):")
  print(f"  Mean: {mean_ms:6.2f} ms  (RTF = {rtf:.3f}x)")
  print(f"  P50:  {p50_ms:6.2f} ms")
  print(f"  P95:  {p95_ms:6.2f} ms")
  print(f"  P99:  {p99_ms:6.2f} ms")
  print(f"  Status: {status}")

  if profile_stages:
    num_active = active_codebooks or sampler.config.num_codebooks
    def _sync():
      if device.type == "cuda":
        torch.cuda.synchronize(device)
    df_st = sampler.depthformer.init_state(1, device)
    ss_st = sampler.spectrostream.init_state(1, device)
    c_dev = cond_t.to(device=device, dtype=torch.int32)
    with torch.inference_mode():
      # Warmup
      tok, df_st = sampler.depthformer.step(c_dev, df_st)
      codes = torch.remainder(tok - 6, 1024)[:, :, :num_active]
      _, ss_st = sampler.spectrostream.step(codes, ss_st)
      _sync()
      n_p = 10
      t_df, t_ss = 0.0, 0.0
      for _ in range(n_p):
        t0 = time.perf_counter()
        tok, df_st = sampler.depthformer.step(c_dev, df_st)
        _sync()
        t1 = time.perf_counter()
        codes = torch.remainder(tok - 6, 1024)[:, :, :num_active]
        _, ss_st = sampler.spectrostream.step(codes, ss_st)
        _sync()
        t2 = time.perf_counter()
        t_df += (t1 - t0) * 1000.0
        t_ss += (t2 - t1) * 1000.0
    print(f"\nEager Stage Breakdown (avg over {n_p} frames):")
    print(f"  Depthformer:   {t_df / n_p:6.2f} ms")
    print(f"  SpectroStream: {t_ss / n_p:6.2f} ms")


def main() -> None:
  parser = argparse.ArgumentParser(description="Benchmark Magenta RealTime PyTorch/CUDA latency")
  parser.add_argument("--model", default="mrt2_small", choices=["mrt2_tiny", "mrt2_small", "mrt2_base", "mrt3_base"])
  parser.add_argument("--checkpoint", type=str, default=None, help="Benchmark real weights (default: untrained weights, same speed).")
  parser.add_argument("--bits", type=int, default=4, choices=[0, 4, 8])
  parser.add_argument("--group-size", type=int, default=None)
  parser.add_argument("--active-codebooks", type=int, default=None, help="Active RVQ codebooks (1..12, e.g., 8 skips 4 fine depth steps).")
  parser.add_argument("--steps", type=int, default=50)
  parser.add_argument("--warmup", type=int, default=5)
  parser.add_argument("--no-cuda-graph", action="store_true")
  parser.add_argument("--profile", action="store_true", help="Print eager Depthformer vs SpectroStream breakdown.")
  parser.add_argument("--device", type=str, default=None)
  args = parser.parse_args()

  run_benchmark(
      model_name=args.model,
      bits=None if args.bits == 0 else args.bits,
      group_size=args.group_size,
      steps=args.steps,
      warmup=args.warmup,
      use_cuda_graph=not args.no_cuda_graph,
      device_str=args.device,
      active_codebooks=args.active_codebooks,
      profile_stages=args.profile,
      checkpoint=args.checkpoint,
  )


if __name__ == "__main__":
  main()
