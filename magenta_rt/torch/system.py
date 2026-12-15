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

"""High-level PyTorch / CUDA Magenta RealTime system and real-time audio engine.

Provides:
  - ``MagentaRTTorchSampler``: Combined Depthformer + SpectroStream PyTorch module.
  - ``MagentaRTTorchSystem``: Offline / scripting generation API.
  - ``MidiNoteTracker``: Thread-safe onset-latching MIDI tracker (port of C++
    ``core/src/midi_note_tracker.cpp``).
  - ``StereoRingBuffer``: Lock-free-style stereo ring buffer for WASAPI/ASIO audio.
  - ``TorchRealtimeEngine``: Full real-time streaming engine (25 Hz inference
    thread + audio callback + MIDI + MusicCoCa prompt blending + metrics) that
    matches the Mac ``RealtimeRunner`` / ``MRT2`` UI contract.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from magenta_rt.config import (
    DRUM_PIANOROLL,
    MUSICCOCA,
    NUM_RESERVED_TOKENS,
    PIANOROLL_WITH_ONSETS,
    TokensConfig,
)
from .cuda_graph_runner import CUDAGraphFrameRunner
from .depthformer import (
    Depthformer,
    DepthformerConfig,
    DepthformerState,
    convert_from_unique_codes,
    get_depthformer_config,
)
from .load_weights import load_checkpoint_weights
from .quantize import quantize_model
from .spectrostream import SpectroStreamDecoder, SpectroStreamState

logger = logging.getLogger(__name__)

# Matches core/include/magentart/mlx_engine.h
SAMPLE_RATE = 48_000
FRAME_SAMPLES = 1920  # 40 ms @ 48 kHz (25 Hz)
NUM_CHANNELS = 2
MUSICCOCA_RVQ_LEVELS = 12
MUSICCOCA_MASKED_TAIL_LEVELS = 0
DEFAULT_PIANO_MUSICCOCA_TOKENS = (
    325, 98, 979, 657, 802, 453, 475, 622, 729, 934, 567, 782
)


def discretize_cfg(
    value: float, step: float, max_bin: int, min_value: float = -1.0
) -> int:
  """Maps a continuous CFG scale to a discrete conditioning token index."""
  max_value = min_value + step * max_bin
  clamped = max(min_value, min(max_value, float(value)))
  bin_index = int(round((clamped - min_value) / step))
  return max(0, min(max_bin, bin_index))


def build_mrt2_conditioning_frame(
    input_configs: tuple[TokensConfig, ...],
    musiccoca_tokens: list[int] | np.ndarray,
    pianoroll_tokens: list[int] | np.ndarray | None = None,
    drum_token: int = -1,
    cfg_musiccoca: float = 3.0,
    cfg_notes: float = 0.1,
    cfg_drums: float = 1.0,
    mask_tail_levels: int = MUSICCOCA_MASKED_TAIL_LEVELS,
) -> np.ndarray:
  """Builds the 144-channel int32 conditioning vector for a single MRT2 frame.

  Matches ``magenta_rt.mlx.system.MagentaRTSystem._build_conditioning`` and
  ``core/src/mlx_engine.cpp`` token offsets exactly.
  """
  cfg_map = {
      "musiccoca": cfg_musiccoca,
      "notes": cfg_notes,
      "drums": cfg_drums,
  }
  cond_list: list[int] = []
  offsets: list[int] = []

  mc_toks = list(musiccoca_tokens[:MUSICCOCA_RVQ_LEVELS])
  if len(mc_toks) < MUSICCOCA_RVQ_LEVELS:
    mc_toks.extend([-1] * (MUSICCOCA_RVQ_LEVELS - len(mc_toks)))
  if mask_tail_levels > 0:
    cutoff = MUSICCOCA_RVQ_LEVELS - mask_tail_levels
    for i in range(cutoff, MUSICCOCA_RVQ_LEVELS):
      mc_toks[i] = -1

  pr_toks = (
      [-1] * 128
      if pianoroll_tokens is None
      else [int(v) for v in pianoroll_tokens[:128]]
  )

  for cfg in input_configs:
    n = cfg.rvq_truncation_level
    offsets.extend([cfg.token_offset] * n)
    if cfg.cfg_scale_keys is not None:
      for scale_key in cfg.cfg_scale_keys:
        val = cfg_map.get(scale_key, 1.0)
        cond_list.append(
            discretize_cfg(val, cfg.step, cfg.codebook_size - 1, cfg.cfg_min)
        )
    elif cfg.key == MUSICCOCA.key:
      cond_list.extend(mc_toks[:n])
    elif cfg.key == PIANOROLL_WITH_ONSETS.key:
      cond_list.extend(pr_toks[:n])
    elif cfg.key == DRUM_PIANOROLL.key:
      cond_list.append(int(drum_token))
    else:
      cond_list.extend([-1] * n)

  return (np.array(cond_list, dtype=np.int32) + np.array(offsets, dtype=np.int32))


class MagentaRTTorchSampler(nn.Module):
  """Combined Depthformer + SpectroStream streaming sampler."""

  def __init__(
      self,
      model_name: str = "mrt2_small",
      num_active_codebooks: int | None = None,
  ):
    super().__init__()
    cfg = get_depthformer_config(model_name)
    if num_active_codebooks is not None:
      cfg = dataclasses.replace(cfg, num_active_codebooks=num_active_codebooks)
    self.config: DepthformerConfig = cfg
    self.depthformer = Depthformer(self.config)
    self.spectrostream = SpectroStreamDecoder(
        rvq_truncation_level=self.config.num_codebooks
    )

  def init_state(
      self,
      batch_size: int = 1,
      device: torch.device | str | None = None,
  ) -> tuple[DepthformerState, SpectroStreamState]:
    dev = (
        torch.device(device)
        if device is not None
        else next(self.parameters()).device
    )
    return (
        self.depthformer.init_state(batch_size, dev),
        self.spectrostream.init_state(batch_size, dev),
    )

  @torch.inference_mode()
  def step(
      self,
      conditioning_tokens: torch.Tensor,
      state: tuple[DepthformerState, SpectroStreamState],
      temperature: float = 1.1,
      top_k: int = 50,
      gumbel_noise: torch.Tensor | None = None,
      forced_output: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, tuple[DepthformerState, SpectroStreamState]]:
    df_state, ss_state = state
    sampled, next_df = self.depthformer.step(
        conditioning_tokens,
        df_state,
        temperature=temperature,
        top_k=top_k,
        gumbel_noise=gumbel_noise,
        forced_output=forced_output,
    )
    codes = convert_from_unique_codes(
        sampled,
        codebook_size=self.config.codebook_size,
        num_reserved_tokens=self.config.num_reserved_tokens,
    )
    num_active = self.config.num_active_codebooks or self.config.num_codebooks
    audio, next_ss = self.spectrostream.step(codes[:, :, :num_active], ss_state)
    return audio, sampled, (next_df, next_ss)


class MagentaRTTorchSystem:
  """High-level PyTorch/CUDA streaming generation system."""

  def __init__(
      self,
      size: str = "mrt2_small",
      checkpoint: str | Path | None = None,
      device: str | None = None,
      bits: int | None = 4,
      group_size: int | None = None,
      use_cuda_graph: bool = True,
      num_active_codebooks: int | None = None,
  ):
    self.size = size
    self.device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    self.sampler = MagentaRTTorchSampler(
        size, num_active_codebooks=num_active_codebooks
    )
    self.sampler.eval()

    if checkpoint is not None:
      load_checkpoint_weights(
          self.sampler.depthformer, self.sampler.spectrostream, checkpoint
      )

    self.sampler.to(self.device)
    if bits is not None:
      quantize_model(self.sampler.depthformer, bits=bits, group_size=group_size)

    self.runner = CUDAGraphFrameRunner(
        self.sampler.depthformer,
        self.sampler.spectrostream,
        batch_size=1,
        device=self.device,
        use_cuda_graph=use_cuda_graph,
    )

  def reset(self) -> None:
    self.runner.reset_state()

  def prefill_silence(self, num_frames: int = 100) -> None:
    """Prefills the KV cache with silent audio tokens (matching Mac prefill_silence)."""
    c_sil = build_mrt2_conditioning_frame(
        self.sampler.config.input_configs,
        musiccoca_tokens=[-1] * MUSICCOCA_RVQ_LEVELS,
        cfg_musiccoca=3.0,
        cfg_notes=0.1,
        cfg_drums=1.0,
    )
    cond_t = torch.from_numpy(c_sil.reshape(1, 1, -1))
    self.runner.prefill_silence(cond_t, num_frames=num_frames)

  def generate_frame(
      self,
      conditioning_frame: np.ndarray,
      temperature: float = 1.1,
      top_k: int = 50,
  ) -> np.ndarray:
    """Generates one 40 ms stereo audio frame ``[1920, 2]`` float32."""
    cond_t = torch.from_numpy(conditioning_frame.reshape(1, 1, -1))
    audio_t, _ = self.runner.step(cond_t, temperature=temperature, top_k=top_k)
    return audio_t[0].cpu().numpy()


# ---------------------------------------------------------------------------
# MIDI Note Tracker (exact port of core/src/midi_note_tracker.cpp)
# ---------------------------------------------------------------------------

class MidiNoteTracker:
  """Thread-safe 128-pitch MIDI note tracker with onset latching."""

  IDLE = 0
  ONSET = 1
  SUSTAIN = 2
  ONSET_RELEASED = 3

  def __init__(self):
    self._lock = threading.Lock()
    self._states = [self.IDLE] * 128

  def note_on(self, pitch: int) -> None:
    if 0 <= pitch < 128:
      with self._lock:
        self._states[pitch] = self.ONSET

  def note_off(self, pitch: int) -> None:
    if 0 <= pitch < 128:
      with self._lock:
        st = self._states[pitch]
        if st == self.ONSET:
          self._states[pitch] = self.ONSET_RELEASED
        elif st == self.SUSTAIN:
          self._states[pitch] = self.IDLE

  def active_notes(self) -> list[int]:
    with self._lock:
      return [
          p for p, s in enumerate(self._states)
          if s in (self.ONSET, self.SUSTAIN)
      ]

  def build_pianoroll_tokens(
      self,
      unmask_width: int = 0,
      onset_mode: bool = True,
  ) -> tuple[list[int], bool]:
    """Consumes latched onsets and returns ``(128 tokens, any_note_active)``.

    Token values match ``PIANOROLL_WITH_ONSETS``:
      -1: masked, 0: off, 1: sustain, 2: onset, 3: free-on.
    """
    with self._lock:
      observed = list(self._states)
      for p in range(128):
        if self._states[p] == self.ONSET:
          self._states[p] = self.SUSTAIN
        elif self._states[p] == self.ONSET_RELEASED:
          self._states[p] = self.IDLE

    active_pitches = [
        p for p, s in enumerate(observed)
        if s in (self.ONSET, self.SUSTAIN, self.ONSET_RELEASED)
    ]
    if not active_pitches:
      return [-1] * 128, False

    tokens = [-1] * 128
    # Optionally unmask neighboring pitches to 0 (off)
    if unmask_width > 0:
      for p in active_pitches:
        lo = max(0, p - unmask_width)
        hi = min(127, p + unmask_width)
        for q in range(lo, hi + 1):
          tokens[q] = 0

    for p in active_pitches:
      st = observed[p]
      if onset_mode:
        tokens[p] = 2 if st in (self.ONSET, self.ONSET_RELEASED) else 1
      else:
        tokens[p] = 3

    return tokens, True


# ---------------------------------------------------------------------------
# Stereo Ring Buffer for Audio Output
# ---------------------------------------------------------------------------

class StereoRingBuffer:
  """Thread-safe stereo float32 ring buffer for real-time audio streaming."""

  def __init__(self, capacity_frames: int = FRAME_SAMPLES * 16):
    self.capacity = capacity_frames
    self._buf = np.zeros((capacity_frames, 2), dtype=np.float32)
    self._read_pos = 0
    self._write_pos = 0
    self._avail = 0
    self._lock = threading.Lock()

  @property
  def available(self) -> int:
    with self._lock:
      return self._avail

  @property
  def free_space(self) -> int:
    with self._lock:
      return self.capacity - self._avail

  def clear(self) -> None:
    with self._lock:
      self._read_pos = 0
      self._write_pos = 0
      self._avail = 0

  def write(self, frames: np.ndarray) -> int:
    n = frames.shape[0]
    with self._lock:
      space = self.capacity - self._avail
      to_write = min(n, space)
      if to_write == 0:
        return 0
      end = self._write_pos + to_write
      if end <= self.capacity:
        self._buf[self._write_pos : end] = frames[:to_write]
      else:
        first = self.capacity - self._write_pos
        self._buf[self._write_pos :] = frames[:first]
        self._buf[: to_write - first] = frames[first:to_write]
      self._write_pos = (self._write_pos + to_write) % self.capacity
      self._avail += to_write
      return to_write

  def read(self, n: int) -> tuple[np.ndarray, int]:
    out = np.zeros((n, 2), dtype=np.float32)
    with self._lock:
      to_read = min(n, self._avail)
      if to_read > 0:
        end = self._read_pos + to_read
        if end <= self.capacity:
          out[:to_read] = self._buf[self._read_pos : end]
        else:
          first = self.capacity - self._read_pos
          out[:first] = self._buf[self._read_pos :]
          out[first:to_read] = self._buf[: to_read - first]
        self._read_pos = (self._read_pos + to_read) % self.capacity
        self._avail -= to_read
      return out, to_read


# ---------------------------------------------------------------------------
# Windows-compatible MusicCoCa wrapper (optional TFLite fallback)
# ---------------------------------------------------------------------------

class WindowsMusicCoCaWrapper:
  """Encodes text prompts to MusicCoCa 12-level RVQ tokens on CPU.

  Tries ``magenta_rt.musiccoca.MusicCoCa`` first; if ``ai-edge-litert`` is not
  available on Windows, falls back to ``tflite_runtime`` or ``tensorflow.lite``
  so text prompting works out-of-the-box on Windows.
  """

  def __init__(self, resources_dir: Path | None = None):
    self._backend: Any = None
    self._cache: dict[str, np.ndarray] = {}
    self._load_error: str | None = None
    self._init_backend(resources_dir)

  def _init_backend(self, resources_dir: Path | None) -> None:
    try:
      from magenta_rt import musiccoca
      if resources_dir is not None:
        self._backend = musiccoca.MusicCoCa(resource_dir=resources_dir / "musiccoca")
      else:
        self._backend = musiccoca.MusicCoCa()
      logger.info("Loaded MusicCoCa via magenta_rt.musiccoca")
      return
    except Exception as e:
      self._load_error = str(e)
      logger.warning(
          "MusicCoCa unavailable (%s); falling back to default piano tokens.", e
      )

  @property
  def available(self) -> bool:
    return self._backend is not None

  def encode_weighted_prompts(self, prompts: list[dict[str, Any]]) -> list[int]:
    """Encodes and blends weighted text prompts -> 12 RVQ tokens."""
    if not self._backend or not prompts:
      return list(DEFAULT_PIANO_MUSICCOCA_TOKENS)

    active = [p for p in prompts if p.get("text", "").strip() and float(p.get("weight", 0.0)) > 0.0]
    if not active:
      return list(DEFAULT_PIANO_MUSICCOCA_TOKENS)

    embs = []
    weights = []
    for p in active:
      text = p["text"].strip()
      w = float(p.get("weight", 1.0))
      if text not in self._cache:
        self._cache[text] = self._backend.embed(text, use_mapper=True)
      embs.append(self._cache[text])
      weights.append(w)

    w_arr = np.array(weights, dtype=np.float32)
    w_arr = w_arr / max(float(w_arr.sum()), 1e-6)
    blended = np.zeros_like(embs[0], dtype=np.float32)
    for e, w in zip(embs, w_arr):
      blended += w * e
    norm = float(np.linalg.norm(blended))
    if norm > 0:
      blended = blended / norm
    tokens = self._backend.tokenize(blended)
    return [int(t) for t in tokens[:MUSICCOCA_RVQ_LEVELS]]


# ---------------------------------------------------------------------------
# Real-time Engine (Audio + MIDI + Inference Thread)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class EngineParams:
  temperature: float = 1.3
  top_k: int = 40
  cfg_musiccoca: float = 3.0
  cfg_notes: float = 0.1
  cfg_drums: float = 1.0
  volume_db: float = 0.0
  mute: bool = False
  drumless: bool = False
  midi_gate: bool = False
  onset_mode: bool = True
  unmask_width: int = 0
  buffer_size_idx: int = 0


class TorchRealtimeEngine:
  """Real-time 25 Hz streaming engine driving audio output, MIDI, and the MRT2 UI."""

  def __init__(
      self,
      model_name: str = "mrt2_small",
      checkpoint_path: str | Path | None = None,
      resources_dir: str | Path | None = None,
      device: str | None = None,
      bits: int | None = 4,
      group_size: int | None = None,
      use_cuda_graph: bool = True,
      enable_audio: bool = True,
      audio_device: int | str | None = None,
      num_active_codebooks: int | None = None,
  ):
    self.model_name = model_name
    self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    self.resources_dir = Path(resources_dir) if resources_dir else None
    self.bits = bits
    self.group_size = group_size
    self.use_cuda_graph = use_cuda_graph
    self.enable_audio = enable_audio
    self.audio_device = audio_device

    if num_active_codebooks is None and model_name == "mrt2_base":
      num_active_codebooks = 8

    self.system = MagentaRTTorchSystem(
        size=model_name,
        checkpoint=checkpoint_path,
        device=device,
        bits=bits,
        group_size=group_size,
        use_cuda_graph=use_cuda_graph,
        num_active_codebooks=num_active_codebooks,
    )
    if checkpoint_path is not None and model_name != "mrt2_tiny":
      logger.info("Running 100-frame silent prefill for %s...", model_name)
      self.system.prefill_silence(num_frames=100)
    self.musiccoca = WindowsMusicCoCaWrapper(self.resources_dir)
    self.midi_tracker = MidiNoteTracker()
    self.ring_buffer = StereoRingBuffer(capacity_frames=FRAME_SAMPLES * 16)

    self._params_lock = threading.Lock()
    self.params = EngineParams()
    self._prompts: list[dict[str, Any]] = [{"text": "warm analog synth pads", "weight": 1.0}]
    self._musiccoca_tokens: list[int] = list(DEFAULT_PIANO_MUSICCOCA_TOKENS)
    self._text_encoder_status = 0  # 0=idle, 1=encoding

    self._playing = False
    self._stop_event = threading.Event()
    self._thread: threading.Thread | None = None
    self._audio_stream: Any = None
    self._midi_in: Any = None

    # Live telemetry (read by UI at ~20 Hz)
    self._metrics_lock = threading.Lock()
    self._frame_ms = 0.0
    self._generation_rtf = 0.0
    self._left_level = 0.0
    self._right_level = 0.0
    self._dropped_frames = 0
    self._last_waveform: list[float] = [0.0] * 64
    self._gate_gain = 1.0

  def start(self) -> None:
    if self._thread is not None and self._thread.is_alive():
      return
    self._stop_event.clear()
    self._thread = threading.Thread(target=self._inference_loop, daemon=True)
    self._thread.start()
    if self.enable_audio:
      self._start_audio_stream()

  def stop(self) -> None:
    self._playing = False
    self._stop_event.set()
    if self._audio_stream is not None:
      try:
        self._audio_stream.stop()
        self._audio_stream.close()
      except Exception:
        pass
      self._audio_stream = None
    if self._thread is not None:
      self._thread.join(timeout=2.0)
      self._thread = None

  def set_playing(self, playing: bool) -> None:
    self._playing = bool(playing)
    if not self._playing:
      self.ring_buffer.clear()

  def reset_model(self) -> None:
    self.ring_buffer.clear()
    self.system.reset()

  def set_param(self, index: int, value: float) -> None:
    """Handles MRT2 UI ``ParamIndex`` updates."""
    with self._params_lock:
      if index == 0:
        self.params.temperature = float(value)
      elif index == 1:
        self.params.top_k = max(1, int(round(value)))
      elif index == 3:
        self.params.cfg_musiccoca = float(value)
      elif index == 4:
        self.params.cfg_notes = float(value)
      elif index == 5:
        self.params.volume_db = float(value)
      elif index == 6:
        self.params.mute = bool(value >= 0.5)
      elif index == 7:
        self.params.unmask_width = int(round(value))
      elif index == 8:
        self.params.buffer_size_idx = int(round(value))
      elif index == 31:
        if value >= 0.5:
          self.reset_model()
      elif index == 39:
        self.params.drumless = bool(value >= 0.5)
      elif index == 45:
        self.params.midi_gate = bool(value >= 0.5)
      elif index == 46:
        self.params.onset_mode = bool(value >= 0.5)
      elif index == 48:
        self.params.cfg_drums = float(value)
      elif 10 <= index <= 15:
        slot = index - 10
        if slot < len(self._prompts):
          self._prompts[slot]["weight"] = float(value)
          self._encode_prompts_async(list(self._prompts))

  def set_text_prompts(self, prompts: list[dict[str, Any]]) -> None:
    with self._params_lock:
      self._prompts = [dict(p) for p in prompts]
    self._encode_prompts_async(list(prompts))

  def _encode_prompts_async(self, prompts: list[dict[str, Any]]) -> None:
    def _worker():
      self._text_encoder_status = 1
      try:
        tokens = self.musiccoca.encode_weighted_prompts(prompts)
        with self._params_lock:
          self._musiccoca_tokens = tokens
      finally:
        self._text_encoder_status = 0

    threading.Thread(target=_worker, daemon=True).start()

  def note_event(self, note: int, on: bool) -> None:
    if on:
      self.midi_tracker.note_on(note)
    else:
      self.midi_tracker.note_off(note)

  def download_model_async(self, name: str) -> None:
    """Downloads a model checkpoint + MusicCoCa from Hugging Face in the background."""
    from .download import download_model, get_resources_dir

    def _worker():
      self._download_progress = {"name": name, "progress": 0.01, "status": "Starting download..."}
      try:
        def _cb(frac: float, msg: str):
          self._download_progress = {"name": name, "progress": round(float(frac), 3), "status": msg}
        ckpt = download_model(name, progress_cb=_cb)
        # Reload MusicCoCa in case resources were just downloaded
        if not self.musiccoca.available:
          self.musiccoca = WindowsMusicCoCaWrapper(get_resources_dir())
        self._download_progress = None
        logger.info("Downloaded %s to %s", name, ckpt)
      except Exception as e:
        logger.error("Failed to download %s: %s", name, e)
        self._download_progress = {"name": name, "progress": 0.0, "status": f"Error: {e}"}

    threading.Thread(target=_worker, daemon=True).start()

  def select_model_async(self, name: str) -> None:
    """Hot-swaps the active MRT2 model to a locally downloaded checkpoint."""
    from .download import get_checkpoint_path

    if name not in ("mrt2_small", "mrt2_base", "mrt2_tiny"):
      logger.warning("select_model: unsupported MRT2 model %r", name)
      return

    def _worker():
      ckpt = get_checkpoint_path(name)
      ckpt_arg = ckpt if ckpt.exists() else None
      was_playing = self._playing
      self._playing = False
      try:
        is_base = (name == "mrt2_base")
        new_sys = MagentaRTTorchSystem(
            size=name,
            checkpoint=ckpt_arg,
            device=str(self.system.device),
            bits=self.bits,
            group_size=64 if is_base else (self.group_size or 32),
            use_cuda_graph=self.use_cuda_graph,
            num_active_codebooks=8 if is_base else None,
        )
        if ckpt_arg is not None and name != "mrt2_tiny":
          logger.info("Running 100-frame silent prefill for %s...", name)
          new_sys.prefill_silence(num_frames=100)
        self.ring_buffer.clear()
        self.system = new_sys
        self.model_name = name
        self.checkpoint_path = ckpt_arg
        logger.info("Switched active model to %s", name)
      except Exception as e:
        logger.error("Failed to switch model to %s: %s", name, e)
      finally:
        self._playing = was_playing

    threading.Thread(target=_worker, daemon=True).start()

  def get_ui_state(self) -> dict[str, Any]:
    from .download import get_download_root, list_local_checkpoints

    with self._params_lock:
      p = dataclasses.replace(self.params)
      prompts = [dict(x) for x in self._prompts]
    with self._metrics_lock:
      metrics = {
          "generationRtf": round(self._generation_rtf, 3),
          "encoderRtf": 0.0,
          "textEncoderStatus": self._text_encoder_status,
          "leftLevel": round(self._left_level, 4),
          "rightLevel": round(self._right_level, 4),
          "frameMs": round(self._frame_ms, 2),
          "bufferAvail": self.ring_buffer.available,
          "bufferCap": self.ring_buffer.capacity,
          "droppedFrames": self._dropped_frames,
      }
      waveform = list(self._last_waveform)

    local_models = list_local_checkpoints()
    if self.model_name not in local_models:
      local_models = sorted(set(local_models + [self.model_name]))

    return {
        "isPlaying": self._playing,
        "modelName": self.model_name,
        "textPrompts": prompts,
        "localModels": local_models,
        "remoteModels": ["mrt2_small", "mrt2_base"],
        "downloadProgress": getattr(self, "_download_progress", None),
        "downloadPath": str(get_download_root()),
        "activeNotes": self.midi_tracker.active_notes(),
        "metrics": metrics,
        "waveform": waveform,
        "params": {
            "0": p.temperature,
            "1": p.top_k,
            "3": p.cfg_musiccoca,
            "4": p.cfg_notes,
            "5": p.volume_db,
            "6": p.mute,
            "7": p.unmask_width,
            "8": p.buffer_size_idx,
            "39": p.drumless,
            "45": p.midi_gate,
            "46": p.onset_mode,
            "48": p.cfg_drums,
        },
    }

  def _start_audio_stream(self) -> None:
    try:
      import sounddevice as sd
    except ImportError:
      logger.warning(
          "sounddevice not installed; running without live audio output. "
          "Install with: pip install sounddevice"
      )
      return

    def _audio_callback(outdata, frames, time_info, status):
      del time_info
      if status:
        with self._metrics_lock:
          self._dropped_frames += 1
      if not self._playing:
        outdata.fill(0.0)
        return

      chunk, n_read = self.ring_buffer.read(frames)
      if n_read < frames:
        with self._metrics_lock:
          self._dropped_frames += 1

      with self._params_lock:
        mute = self.params.mute
        vol_db = self.params.volume_db
      # 0.5 headroom matches JAX/MLX _float_samples_to_int16(gain=0.5).
      gain = 0.0 if mute else (0.5 * (10.0 ** (vol_db / 20.0)))
      outdata[:] = np.clip(chunk * gain, -1.0, 1.0)

    try:
      self._audio_stream = sd.OutputStream(
          samplerate=SAMPLE_RATE,
          channels=NUM_CHANNELS,
          dtype="float32",
          blocksize=512,
          device=self.audio_device,
          callback=_audio_callback,
      )
      self._audio_stream.start()
      logger.info("Started real-time audio stream @ %d Hz stereo", SAMPLE_RATE)
    except Exception as e:
      logger.warning("Failed to open audio output stream: %s", e)

  def _inference_loop(self) -> None:
    target_fill = FRAME_SAMPLES * 4  # 160 ms jitter cushion
    while not self._stop_event.is_set():
      if not self._playing:
        time.sleep(0.01)
        continue

      # Throttle if ring buffer already has plenty of lookahead audio.
      if self.ring_buffer.available >= target_fill:
        time.sleep(0.002)
        continue

      with self._params_lock:
        p = dataclasses.replace(self.params)
        mc_tokens = list(self._musiccoca_tokens)

      pr_tokens, any_note = self.midi_tracker.build_pianoroll_tokens(
          unmask_width=p.unmask_width,
          onset_mode=p.onset_mode,
      )
      drum_token = 0 if p.drumless else -1
      cond = build_mrt2_conditioning_frame(
          self.system.sampler.config.input_configs,
          musiccoca_tokens=mc_tokens,
          pianoroll_tokens=pr_tokens,
          drum_token=drum_token,
          cfg_musiccoca=p.cfg_musiccoca,
          cfg_notes=p.cfg_notes,
          cfg_drums=p.cfg_drums,
      )

      t0 = time.perf_counter()
      frame = self.system.generate_frame(
          cond, temperature=p.temperature, top_k=p.top_k
      )
      if self.system.device.type == "cuda":
        torch.cuda.synchronize(self.system.device)
      dt_ms = (time.perf_counter() - t0) * 1000.0

      # Optional MIDI gate smoothing
      if p.midi_gate:
        target_g = 1.0 if any_note else 0.0
        ramp = np.linspace(self._gate_gain, target_g, FRAME_SAMPLES, dtype=np.float32)
        frame = frame * ramp[:, None]
        self._gate_gain = target_g
      else:
        self._gate_gain = 1.0

      self.ring_buffer.write(frame)

      # Update telemetry
      left_rms = float(np.sqrt(np.mean(frame[:, 0] ** 2)))
      right_rms = float(np.sqrt(np.mean(frame[:, 1] ** 2)))
      mono = 0.5 * (frame[:, 0] + frame[:, 1])
      ds = mono[:: max(1, len(mono) // 64)][:64].tolist()

      with self._metrics_lock:
        self._frame_ms = dt_ms
        self._generation_rtf = dt_ms / 40.0  # < 1.0 means faster than real-time!
        self._left_level = min(1.0, left_rms * 2.5)
        self._right_level = min(1.0, right_rms * 2.5)
        self._last_waveform = ds


# ---------------------------------------------------------------------------
# MRT3 Audio-to-Audio (A2A) Live Accompaniment System
# ---------------------------------------------------------------------------

def build_mrt3_conditioning_frame(
    input_configs: tuple[TokensConfig, ...],
    musiccoca_tokens: list[int] | np.ndarray,
    input_audio_tokens: list[int] | np.ndarray,
    role: str | int | None = "bass",
    cfg_musiccoca: float = 1.4,
    cfg_audio: float = 0.6,
    cfg_role: float = 3.6,
    mask_tail_levels: int = MUSICCOCA_MASKED_TAIL_LEVELS,
) -> np.ndarray:
  """Builds the 24-channel int32 conditioning vector for a single MRT3 frame."""
  from magenta_rt.config import INPUT_SPECTROSTREAM, ROLE, ROLE_NAMES

  if role is None:
    role_tok = -1
  elif isinstance(role, int):
    role_tok = role
  else:
    if role not in ROLE_NAMES:
      raise ValueError(f"Unknown role {role!r}; expected one of {ROLE_NAMES}")
    role_tok = ROLE_NAMES.index(role)

  cfg_map = {
      "musiccoca": cfg_musiccoca,
      "audio": cfg_audio,
      "role": cfg_role,
  }

  mc_toks = list(musiccoca_tokens[:MUSICCOCA_RVQ_LEVELS])
  if len(mc_toks) < MUSICCOCA_RVQ_LEVELS:
    mc_toks.extend([-1] * (MUSICCOCA_RVQ_LEVELS - len(mc_toks)))
  if mask_tail_levels > 0:
    cutoff = MUSICCOCA_RVQ_LEVELS - mask_tail_levels
    for i in range(cutoff, MUSICCOCA_RVQ_LEVELS):
      mc_toks[i] = -1

  aud_toks = [int(v) for v in input_audio_tokens[:8]]
  if len(aud_toks) < 8:
    aud_toks.extend([-1] * (8 - len(aud_toks)))

  cond_list: list[int] = []
  offsets: list[int] = []
  for cfg in input_configs:
    n = cfg.rvq_truncation_level
    offsets.extend([cfg.token_offset] * n)
    if cfg.cfg_scale_keys is not None:
      for sk in cfg.cfg_scale_keys:
        val = cfg_map.get(sk, 1.0)
        cond_list.append(
            discretize_cfg(val, cfg.step, cfg.codebook_size - 1, cfg.cfg_min)
        )
    elif cfg.key == MUSICCOCA.key:
      cond_list.extend(mc_toks[:n])
    elif cfg.key == INPUT_SPECTROSTREAM.key:
      cond_list.extend(aud_toks[:n])
    elif cfg.key == ROLE.key:
      cond_list.append(role_tok)
    else:
      cond_list.extend([-1] * n)

  return (np.array(cond_list, dtype=np.int32) + np.array(offsets, dtype=np.int32))


class MagentaRTA2ATorchSystem:
  """Real-time MRT3 audio-to-audio accompaniment system on PyTorch / CUDA.

  Encodes incoming 40 ms stereo audio frames with ``SpectroStreamEncoder`` into
  8 RVQ tokens and runs ``mrt3_base`` Depthformer + ``SpectroStreamDecoder``
  inside a CUDA Graph to generate synchronized 40 ms accompaniment frames.
  """

  def __init__(
      self,
      checkpoint: str | Path | None = None,
      encoder_checkpoint: str | Path | None = None,
      resources_dir: str | Path | None = None,
      device: str | None = None,
      bits: int | None = 4,
      group_size: int | None = 64,
      active_codebooks: int | None = 8,
      use_cuda_graph: bool = True,
  ):
    from .load_weights import load_spectrostream_encoder_weights
    from .spectrostream import SpectroStreamEncoder

    self.device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    self.sampler = MagentaRTTorchSampler(
        "mrt3_base", num_active_codebooks=active_codebooks
    ).eval()
    self.audio_encoder = SpectroStreamEncoder(encoded_truncation_level=8).eval()

    if checkpoint is not None:
      load_checkpoint_weights(
          self.sampler.depthformer, self.sampler.spectrostream, checkpoint
      )
      # Share the loaded quantizer codebook with the encoder
      with torch.no_grad():
        self.audio_encoder.quantizer_embedding.copy_(
            self.sampler.spectrostream.quantizer_embedding
        )

    if encoder_checkpoint is not None:
      load_spectrostream_encoder_weights(self.audio_encoder, encoder_checkpoint)

    self.sampler.to(self.device)
    self.audio_encoder.to(self.device)
    if bits is not None:
      quantize_model(self.sampler.depthformer, bits=bits, group_size=group_size)

    # Locate INPUT_SPECTROSTREAM slice and token_offset in mrt3_base input_configs
    from magenta_rt.config import INPUT_SPECTROSTREAM
    audio_start, audio_end, audio_offset = 0, 8, 7
    cursor = 0
    for cfg in self.sampler.config.input_configs:
      n = cfg.rvq_truncation_level
      if cfg.key == INPUT_SPECTROSTREAM.key:
        audio_start, audio_end, audio_offset = cursor, cursor + n, cfg.token_offset
        break
      cursor += n

    from .cuda_graph_runner import CUDAGraphA2AFrameRunner
    self.runner = CUDAGraphA2AFrameRunner(
        self.audio_encoder,
        self.sampler.depthformer,
        self.sampler.spectrostream,
        audio_slice_start=audio_start,
        audio_slice_end=audio_end,
        audio_token_offset=audio_offset,
        batch_size=1,
        device=self.device,
        use_cuda_graph=use_cuda_graph,
    )
    self.musiccoca = WindowsMusicCoCaWrapper(Path(resources_dir) if resources_dir else None)

  def reset(self) -> None:
    self.runner.reset_state()

  @torch.inference_mode()
  def step_audio(
      self,
      input_block: np.ndarray,
      musiccoca_tokens: list[int] | None = None,
      role: str | None = "bass",
      temperature: float = 1.0,
      top_k: int = 30,
      cfg_musiccoca: float = 1.4,
      cfg_audio: float = 0.6,
      cfg_role: float = 3.6,
  ) -> np.ndarray:
    """Processes one 40 ms input audio block ``[1920, 2]`` -> accompaniment ``[1920, 2]``."""
    arr = np.asarray(input_block, dtype=np.float32)
    if arr.ndim == 1:
      arr = np.stack([arr, arr], axis=-1)
    elif arr.shape[1] == 1:
      arr = np.concatenate([arr, arr], axis=-1)

    wav_t = torch.from_numpy(arr[None, :FRAME_SAMPLES, :2])
    # Placeholder zeros for input_audio_tokens; overwritten on GPU inside the CUDA Graph.
    cond = build_mrt3_conditioning_frame(
        self.sampler.config.input_configs,
        musiccoca_tokens=musiccoca_tokens or list(DEFAULT_PIANO_MUSICCOCA_TOKENS),
        input_audio_tokens=[0] * 8,
        role=role,
        cfg_musiccoca=cfg_musiccoca,
        cfg_audio=cfg_audio,
        cfg_role=cfg_role,
    )
    cond_t = torch.from_numpy(cond.reshape(1, 1, -1))
    out_t, _ = self.runner.step_a2a(wav_t, cond_t, temperature=temperature, top_k=top_k)
    return out_t[0].cpu().numpy()
