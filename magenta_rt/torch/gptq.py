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

"""GPTQ calibration for the PyTorch backend's 4-bit weights.

Plain 4-bit rounding picks each weight's nearest value on its own. GPTQ (Frantar
et al., 2022) instead minimizes the error of every layer's *output* on real
activations: after rounding a column, it adjusts the columns that are still in
floating point to cancel the error. The result has the same format, size and
speed as plain rounding.

Calibration runs once per model and needs no data: the model generates music for
a fixed set of styles while the inputs of each layer are recorded. The result is
saved next to the checkpoint and picked up automatically from then on::

    python -m magenta_rt.torch.gptq mrt2_base
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantize import (
    QuantizedLinear,
    calibrated_path,
    fit_affine_groups,
    is_skipped,
    pack_quantized,
    quantize_model,
)

logger = logging.getLogger(__name__)

# MusicCoCa tokens of the styles used for calibration. Fixed, so that calibration
# needs no text encoder and gives the same result everywhere.
CALIBRATION_STYLES: dict[str, tuple[int, ...]] = {
    "solo classical piano": (
        1002, 473, 502, 61, 583, 639, 750, 684, 79, 575, 770, 493
    ),
    "jazz trio with upright bass": (
        555, 817, 817, 468, 519, 768, 195, 198, 935, 870, 462, 76
    ),
    "string quartet": (
        508, 65, 727, 581, 573, 140, 24, 273, 674, 317, 371, 827
    ),
    "acoustic guitar fingerpicking": (
        722, 394, 793, 567, 148, 571, 156, 29, 834, 35, 590, 44
    ),
    "heavy metal guitar riff": (
        270, 797, 578, 144, 653, 254, 942, 760, 89, 390, 437, 303
    ),
    "deep house with four on the floor drums": (
        669, 1013, 511, 880, 425, 853, 1014, 771, 662, 985, 238, 851
    ),
    "hip hop beat with warm keys": (
        467, 113, 548, 468, 598, 44, 455, 703, 662, 1001, 516, 892
    ),
    "ambient synth pads": (
        83, 50, 55, 87, 843, 328, 377, 684, 666, 108, 225, 718
    ),
    "orchestral film score": (
        908, 801, 864, 70, 873, 51, 518, 290, 571, 721, 770, 1010
    ),
    "drum and bass": (
        498, 788, 578, 287, 958, 196, 836, 199, 51, 223, 141, 2
    ),
    "reggae with offbeat guitar": (
        738, 409, 703, 636, 663, 610, 752, 712, 376, 702, 976, 83
    ),
    "church organ": (
        419, 397, 969, 593, 727, 964, 119, 948, 359, 974, 272, 490
    ),
    "flamenco guitar and handclaps": (
        430, 3, 493, 632, 1005, 546, 1016, 901, 421, 1003, 256, 212
    ),
    "electric bass and drums": (
        114, 253, 217, 390, 255, 836, 409, 240, 966, 628, 30, 972
    ),
    "80s synthwave arpeggio": (
        289, 808, 318, 153, 619, 751, 388, 644, 248, 132, 358, 554
    ),
    "choir singing in a cathedral": (
        780, 774, 64, 70, 323, 434, 673, 974, 808, 69, 185, 840
    ),
}
_SAMPLING = {"temperature": 1.1, "top_k": 50}
_DEPTH_PREFIX = "depth_transformer."
# The depth transformer runs once per codebook. Recording every 13th call still
# visits all 12 codebooks, and yields about as many rows as the other layers get.
_DEPTH_STRIDE = 13


def gptq_quantize(
    weight: torch.Tensor,
    inputs: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
    damping: float = 0.01,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Quantizes ``weight [N, K]`` for the layer inputs ``inputs [samples, K]``.

  Returns ``(qweight, scales, zeros)`` in the format of ``pack_affine_weights``.
  """
  device = weight.device
  w = weight.detach().to(torch.float32).clone()
  rows, cols = w.shape
  qmax = float((1 << bits) - 1)

  hessian = torch.zeros((cols, cols), device=device, dtype=torch.float32)
  for chunk in inputs.split(2048):
    x = chunk.to(device=device, dtype=torch.float32)
    hessian.addmm_(x.T, x, alpha=1.0 / inputs.shape[0])
  diag = hessian.diagonal()
  mean_diag = diag.mean().clamp(min=1e-12)
  for attempt in range(6):
    damped = hessian.clone()
    damped.diagonal().add_(damping * 10.0**attempt * mean_diag)
    chol, info = torch.linalg.cholesky_ex(damped)
    if info.item() == 0:
      inverse = torch.cholesky_inverse(chol)
      upper, info = torch.linalg.cholesky_ex(inverse, upper=True)
      if info.item() == 0:
        break
  else:
    raise RuntimeError("GPTQ: the layer inputs give no usable Hessian")
  del hessian, damped, chol, inverse

  q = torch.zeros((rows, cols), device=device, dtype=torch.int32)
  scales = torch.empty((rows, cols // group_size), device=device)
  zeros = torch.empty_like(scales)
  for start in range(0, cols, block_size):
    end = min(start + block_size, cols)
    errors = torch.empty((rows, end - start), device=device)
    block = w[:, start:end]
    block_upper = upper[start:end, start:end]
    for i in range(end - start):
      col = start + i
      if col % group_size == 0:
        # A group may span blocks, but its later columns are only final once the
        # earlier blocks are done, so groups must not be larger than a block.
        scale, zero = fit_affine_groups(w[:, None, col : col + group_size], qmax, True)
        scale, zero = scale[:, 0, 0], zero[:, 0, 0]
        scales[:, col // group_size] = scale
        zeros[:, col // group_size] = zero
      value = block[:, i]
      code = torch.clamp(torch.round((value - zero) / scale), 0.0, qmax)
      q[:, col] = code.to(torch.int32)
      error = (value - (code * scale + zero)) / block_upper[i, i]
      errors[:, i] = error
      if i + 1 < end - start:
        block[:, i + 1 :].addr_(error, block_upper[i, i + 1 :], alpha=-1.0)
    if end < cols:
      w[:, end:].addmm_(errors, upper[start:end, end:], alpha=-1.0)
  return pack_quantized(q, bits), scales.contiguous(), zeros.contiguous()


class InputRecorder:
  """Records the inputs of linear layers while a model runs.

  Layers that read the same tensor (the Q, K and V projections) share one record.
  """

  def __init__(self, layers: dict[str, nn.Module], max_rows: int):
    self.layers = layers
    self.max_rows = max_rows
    self.enabled = False
    # One buffer per layer: collecting small chunks fragments the heap, which then
    # keeps gigabytes of freed memory.
    self.rows: dict[str, torch.Tensor] = {}
    self.shared: dict[str, str] = {}
    self._counts = dict.fromkeys(layers, 0)
    self._calls = dict.fromkeys(layers, 0)
    self._last: tuple[torch.Tensor, str] | None = None

  def __enter__(self) -> "InputRecorder":
    for name, layer in self.layers.items():
      # Instance attributes, so that both ways to run a layer are recorded.
      layer.forward = self._wrap(name, layer.forward)
      if isinstance(layer, QuantizedLinear):
        layer.forward_gelu = lambda x, f=layer.forward: F.gelu(f(x), approximate="tanh")
    return self

  def __exit__(self, *_: Any) -> None:
    for layer in self.layers.values():
      layer.__dict__.pop("forward", None)
      layer.__dict__.pop("forward_gelu", None)
    self._last = None

  def _wrap(
      self, name: str, forward: Callable[[torch.Tensor], torch.Tensor]
  ) -> Callable[[torch.Tensor], torch.Tensor]:
    stride = _DEPTH_STRIDE if name.startswith(_DEPTH_PREFIX) else 1

    def recorded(x: torch.Tensor) -> torch.Tensor:
      if self.enabled:
        self._record(name, x, stride)
      return forward(x)

    return recorded

  def _record(self, name: str, x: torch.Tensor, stride: int) -> None:
    call = self._calls[name]
    self._calls[name] += 1
    last, self._last = self._last, (x, name)
    if last is not None and last[0] is x:
      self.shared[name] = self.shared.get(last[1], last[1])
      return
    if call % stride or self._counts[name] >= self.max_rows:
      return
    rows = x.detach().reshape(-1, x.shape[-1])
    if name not in self.rows:
      self.rows[name] = torch.empty((self.max_rows, rows.shape[1]), dtype=torch.bfloat16)
    start = self._counts[name]
    rows = rows[: self.max_rows - start]
    self.rows[name][start : start + rows.shape[0]] = rows.to(torch.bfloat16)
    self._counts[name] += rows.shape[0]

  def pop_groups(self) -> Iterator[tuple[list[str], torch.Tensor]]:
    """Yields ``(layer names, inputs)``, freeing each record once it is used."""
    members: dict[str, list[str]] = {}
    for name in self.layers:
      members.setdefault(self.shared.get(name, name), []).append(name)
    for owner, names in members.items():
      rows = self.rows.pop(owner, None)
      if rows is not None:
        yield names, rows[: self._counts[owner]]
      del rows


def calibration_conditioning(input_configs: Sequence[Any]) -> torch.Tensor:
  """One conditioning frame ``[styles, 1, channels]`` per calibration style."""
  import numpy as np

  from .system import build_mrt2_conditioning_frame

  return torch.from_numpy(np.stack([
      build_mrt2_conditioning_frame(input_configs, list(tokens))
      for tokens in CALIBRATION_STYLES.values()
  ]))[:, None]


@torch.inference_mode()
def record_generation(
    depthformer: nn.Module,
    recorder: InputRecorder,
    frames: int,
    device: torch.device,
    silent_frames: int = 100,
    progress: Callable[[float], None] | None = None,
) -> None:
  """Generates ``frames`` frames for every calibration style, recording inputs."""
  from ..config import SILENT_SPECTROSTREAM_TOKENS

  config = depthformer.config
  cond = calibration_conditioning(config.input_configs).to(device)
  batch = cond.shape[0]
  offsets = torch.arange(config.num_codebooks) * config.codebook_size
  silence = torch.tensor(SILENT_SPECTROSTREAM_TOKENS[: config.num_codebooks])
  silence = (silence + offsets + config.num_reserved_tokens).to(device, torch.int32)
  silence = silence[None].expand(batch, -1)

  state = depthformer.init_state(batch, device)
  for i in range(silent_frames + frames):
    recorder.enabled = i >= silent_frames
    _, state = depthformer.step(
        cond, state, forced_output=silence if i < silent_frames else None, **_SAMPLING
    )
    if progress is not None and i % 10 == 0:
      progress(i / (silent_frames + frames))
  recorder.enabled = False


def calibrate(
    depthformer: nn.Module,
    device: torch.device | str,
    bits: int = 4,
    group_size: int = 64,
    frames: int = 512,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, torch.Tensor]:
  """Returns GPTQ weights for ``quantize_model``'s ``tuned`` argument.

  ``depthformer`` must be loaded in full precision on the CPU. It is quantized in
  place: activations are recorded from the plain 4-bit model, because the full
  model doesn't fit on an 8 GB card.
  """
  device = torch.device(device)
  report = progress or (lambda fraction, text: None)
  weights = {
      name: module.weight.detach()
      for name, module in depthformer.named_modules()
      if isinstance(module, nn.Linear)
      and module.in_features % group_size == 0
      and not is_skipped(name, bits)
  }
  quantize_model(depthformer, bits=bits, group_size=group_size, device=device)
  modules = dict(depthformer.named_modules())
  layers = {name: modules[name] for name in weights}

  torch.manual_seed(0)
  with InputRecorder(layers, max_rows=frames * len(CALIBRATION_STYLES)) as recorder:
    record_generation(
        depthformer, recorder, frames, device,
        progress=lambda f: report(0.4 * f, "Recording layer inputs"),
    )

  tuned: dict[str, torch.Tensor] = {}
  done = 0
  for names, inputs in recorder.pop_groups():
    stacked = torch.cat([weights.pop(name) for name in names]).to(device)
    sizes = [layers[name].out_features for name in names]
    parts = gptq_quantize(stacked, inputs, bits=bits, group_size=group_size)
    for key, value in zip(("qweight", "scales", "zeros"), parts):
      for name, piece in zip(names, value.cpu().split(sizes)):
        tuned[f"{name}.{key}"] = piece.contiguous()
    done += len(names)
    report(0.4 + 0.6 * done / len(layers), f"Fitted {names[0]}")
  return tuned


def calibrate_checkpoint(
    model_name: str,
    checkpoint: str | Path,
    device: str | None = None,
    bits: int = 4,
    group_size: int = 64,
    frames: int = 512,
    progress: Callable[[float, str], None] | None = None,
) -> Path:
  """Calibrates a checkpoint and saves the result where the app looks for it."""
  import os

  from safetensors.torch import save_file

  from .load_weights import load_checkpoint_weights
  from .system import MagentaRTTorchSampler

  device = device or ("cuda" if torch.cuda.is_available() else "cpu")
  sampler = MagentaRTTorchSampler(model_name).eval()
  load_checkpoint_weights(sampler.depthformer, sampler.spectrostream, checkpoint)
  tuned = calibrate(
      sampler.depthformer, device, bits=bits, group_size=group_size, frames=frames,
      progress=progress,
  )
  path = calibrated_path(checkpoint, bits, group_size)
  path.parent.mkdir(parents=True, exist_ok=True)
  # Written under another name first, so an interrupted run leaves no broken file.
  partial = path.with_suffix(".partial")
  save_file(tuned, str(partial), metadata={
      "checkpoint_bytes": str(Path(checkpoint).stat().st_size),
      "frames": str(frames),
  })
  os.replace(partial, path)
  return path


def main() -> None:
  from .download import get_checkpoint_path

  parser = argparse.ArgumentParser(
      description="Calibrate 4-bit MRT2 weights: better sound at the same speed. Run once per model."
  )
  parser.add_argument("model", choices=["mrt2_small", "mrt2_base"])
  parser.add_argument("--checkpoint", default=None, help="Default: the downloaded checkpoint.")
  parser.add_argument("--group-size", type=int, default=None, help="Default: 64 for mrt2_base, 32 for mrt2_small, like the app.")
  parser.add_argument("--frames", type=int, default=512, help="Frames to generate for each of the 16 styles.")
  parser.add_argument("--device", default=None, help="cuda or cpu (default: auto).")
  args = parser.parse_args()

  last = -1

  def _print(fraction: float, text: str) -> None:
    nonlocal last
    percent = int(100 * fraction)
    if percent != last:
      last = percent
      print(f"[{percent:3d}%] {text}", flush=True)

  path = calibrate_checkpoint(
      args.model,
      args.checkpoint or get_checkpoint_path(args.model),
      device=args.device,
      group_size=args.group_size or (64 if args.model == "mrt2_base" else 32),
      frames=args.frames,
      progress=_print,
  )
  print(f"Saved {path}. Restart the app to use it; export .pt files again.")


if __name__ == "__main__":
  main()
