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
  - ``StereoRingBuffer``: Thread-safe stereo ring buffer for WASAPI/ASIO audio.
  - ``TorchRealtimeEngine``: Full real-time streaming engine (25 Hz inference
    thread + audio callback + MIDI + MusicCoCa prompt blending + metrics) that
    matches the Mac ``RealtimeRunner`` / ``MRT2`` UI contract.
"""

from __future__ import annotations

import dataclasses
import gc
import logging
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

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
from .quantize import default_group_size, load_calibrated, model_format, quantize_model
from .spectrostream import SpectroStreamDecoder, SpectroStreamState

logger = logging.getLogger(__name__)

# Matches core/include/magentart/mlx_engine.h
SAMPLE_RATE = 48_000
FRAME_SAMPLES = 1920  # 40 ms @ 48 kHz (25 Hz)
NUM_CHANNELS = 2
MRT2_MODELS = ("mrt2_small", "mrt2_base", "mrt2_tiny")
MRT3_MODEL = "mrt3_base"  # plays along with live audio input
MUSICCOCA_RVQ_LEVELS = 12
MUSICCOCA_MASKED_TAIL_LEVELS = 0
# MRT3 is steered by the 6 coarsest style levels (style_rvq_levels=6 in mlx/system.py).
MRT3_MUSICCOCA_MASKED_TAIL_LEVELS = 6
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

  def prepare_for_inference(
      self,
      device: torch.device | str,
      bits: int | None = 4,
      group_size: int | None = None,
      checkpoint: str | Path | None = None,
  ) -> "MagentaRTTorchSampler":
    """Quantizes, moves to ``device`` and finalizes the loaded weights.

    Quantized layers reach the device one at a time, so the FP32 model never
    needs to fit in VRAM (``mrt2_base`` FP32 is larger than an 8 GB card).

    ``checkpoint`` is the file the weights came from. If ``magenta_rt.torch.gptq``
    has calibrated it for this format, the calibrated weights are used.
    """
    if bits is not None:
      group_size = group_size or default_group_size(bits)
      tuned = load_calibrated(checkpoint, bits, group_size) if checkpoint else None
      quantize_model(
          self.depthformer, bits=bits, group_size=group_size, device=device, tuned=tuned
      )
    self.to(device)
    self.depthformer.finalize_for_inference()
    return self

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

    self.sampler.prepare_for_inference(
        self.device, bits=bits, group_size=group_size, checkpoint=checkpoint
    )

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
    audio_t, _ = self.runner.step(
        cond_t, temperature=temperature, top_k=top_k, copy_outputs=False
    )
    return audio_t[0].cpu().numpy().copy()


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

  def any_active(self) -> bool:
    with self._lock:
      return any(s in (self.ONSET, self.SUSTAIN) for s in self._states)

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
    self._epoch = 0
    self._lock = threading.Lock()

  @property
  def epoch(self) -> int:
    """Changes on every ``clear()``; see ``write``."""
    with self._lock:
      return self._epoch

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
      self._epoch += 1

  def write(self, frames: np.ndarray, epoch: int | None = None) -> int:
    """Appends ``frames``; discards them if ``epoch`` predates the last ``clear()``."""
    n = frames.shape[0]
    with self._lock:
      if epoch is not None and epoch != self._epoch:
        return 0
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

  def skip(self, n: int) -> None:
    """Drops the ``n`` oldest samples."""
    with self._lock:
      n = max(0, min(n, self._avail))
      self._read_pos = (self._read_pos + n) % self.capacity
      self._avail -= n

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

  def encode_weighted_prompts(self, prompts: list[dict[str, Any]]) -> list[int] | None:
    """Encodes and blends weighted text prompts -> 12 RVQ tokens.

    Returns ``None`` when there is no text to encode.
    """
    if not self._backend:
      return list(DEFAULT_PIANO_MUSICCOCA_TOKENS)

    # Audio prompts carry a file name as text; there is no audio encoder here yet.
    active = [
        p for p in prompts
        if not p.get("isAudio")
        and (p.get("text") or "").strip()
        and float(p.get("weight") or 0.0) > 0.0
    ]
    if not active:
      return None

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
  bypass: bool = False
  drumless: bool = False
  midi_gate: bool = False
  onset_mode: bool = True
  unmask_width: int = 0
  buffer_size_idx: int = 1


# UI ``ParamIndex`` -> (EngineParams field, key the React UI uses in ``state.params``).
_UI_PARAMS: dict[int, tuple[str, str]] = {
    0: ("temperature", "temperature"),
    1: ("top_k", "topk"),
    3: ("cfg_musiccoca", "cfgmusiccoca"),
    4: ("cfg_notes", "cfgnotes"),
    5: ("volume_db", "volume"),
    6: ("mute", "mute"),
    7: ("unmask_width", "unmaskwidth"),
    8: ("buffer_size_idx", "buffersize"),
    32: ("bypass", "bypass"),
    39: ("drumless", "drumless"),
    45: ("midi_gate", "midigate"),
    46: ("onset_mode", "onsetmode"),
    48: ("cfg_drums", "cfgdrums"),
}
_RESET_PARAM = 31
_FIRST_WEIGHT_PARAM = 10
MAX_PROMPTS = 6

# Buffered audio (in samples) below which the next frame is generated, for each
# ``buffersize`` setting. Same steps as the Mac app: ~43 / 85 / 171 ms.
_BUFFER_TARGETS = (2048, 4096, 8192)
# MRT3 answers live playing, so it buffers as little as possible: this much audio
# (10 / 20 / 40 ms) absorbs frames that finish late.
_LIVE_CUSHIONS = (480, 960, 1920)
# Sampling settings that differ between MRT2 (False) and MRT3 (True).
_SAMPLING_DEFAULTS = {
    False: {"temperature": 1.3, "top_k": 40, "cfg_musiccoca": 3.0},
    True: {"temperature": 1.0, "top_k": 30, "cfg_musiccoca": 1.4},
}


def _raise_thread_priority() -> None:
  """Keeps the inference thread ahead of UI and background work on Windows."""
  if sys.platform != "win32":
    return
  import ctypes

  kernel32 = ctypes.windll.kernel32
  kernel32.GetCurrentThread.restype = ctypes.c_void_p
  thread_priority_highest = 2
  kernel32.SetThreadPriority(
      ctypes.c_void_p(kernel32.GetCurrentThread()), thread_priority_highest
  )


class MidiInput:
  """Hardware MIDI input through python-rtmidi (inactive if it isn't installed)."""

  def __init__(self, on_note: Callable[[int, bool], None]):
    self._on_note = on_note
    self._port: Any = None
    self._endpoint: int | None = None

  @staticmethod
  def list_ports() -> list[str]:
    try:
      import rtmidi

      return list(rtmidi.MidiIn().get_ports())
    except Exception as e:
      logger.debug("MIDI input unavailable: %s", e)
      return []

  def sources(self) -> list[dict[str, Any]]:
    return [
        {"name": name, "endpoint": i, "connected": i == self._endpoint}
        for i, name in enumerate(self.list_ports())
    ]

  def open(self, endpoint: int) -> bool:
    self.close()
    try:
      import rtmidi

      port = rtmidi.MidiIn()
      port.open_port(endpoint)
      port.set_callback(self._handle)
    except Exception as e:
      logger.warning("Could not open MIDI input %d: %s", endpoint, e)
      return False
    self._port, self._endpoint = port, endpoint
    return True

  def close(self) -> None:
    if self._port is not None:
      self._port.cancel_callback()
      self._port.close_port()
    self._port = self._endpoint = None

  def _handle(self, event: tuple[list[int], float], _data: Any = None) -> None:
    message, _ = event
    if len(message) < 3:
      return
    status, pitch, velocity = message[0] & 0xF0, message[1], message[2]
    if status == 0x90:
      self._on_note(pitch, velocity > 0)
    elif status == 0x80:
      self._on_note(pitch, False)


class TorchRealtimeEngine:
  """Real-time 25 Hz streaming engine driving audio output, MIDI, and the MRT2 UI.

  Threads:
    - The inference thread is the only one that touches the model. Resets and
      model switches are requested by other threads and carried out there, because
      changing streaming state while a CUDA Graph replays corrupts it.
    - The prompt thread encodes the newest prompts, skipping outdated ones.
    - The audio callback only reads the ring buffer.
  """

  def __init__(
      self,
      model_name: str = "mrt2_small",
      checkpoint_path: str | Path | None = None,
      resources_dir: str | Path | None = None,
      device: str | None = None,
      bits: int | None = None,
      group_size: int | None = None,
      use_cuda_graph: bool = True,
      enable_audio: bool = True,
      audio_device: int | str | None = None,
      num_active_codebooks: int | None = None,
  ):
    self.model_name = model_name
    self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    self.resources_dir = Path(resources_dir) if resources_dir else None
    self.use_cuda_graph = use_cuda_graph
    self.enable_audio = enable_audio
    self.audio_device = audio_device
    self.device = device

    self.system: MagentaRTTorchSystem | MagentaRTA2ATorchSystem = self._build_system(
        model_name, self.checkpoint_path, device, bits, group_size, num_active_codebooks
    )
    self.musiccoca = WindowsMusicCoCaWrapper(self.resources_dir)
    self.midi_tracker = MidiNoteTracker()
    self.midi_input = MidiInput(self.note_event)
    self.ring_buffer = StereoRingBuffer(capacity_frames=FRAME_SAMPLES * 16)

    self._params_lock = threading.Lock()
    self.params = EngineParams(**_SAMPLING_DEFAULTS[self.is_live_model])
    # Settings of the other model family, restored when switching back to it.
    self._other_sampling = dict(_SAMPLING_DEFAULTS[not self.is_live_model])
    self._params_revision = 0  # counts changes that didn't come from the UI
    from .live_input import LiveInput  # imports this module

    self.role = "bass"
    self.live_input = LiveInput()
    self._input_devices: list[dict[str, Any]] = []
    self._loading_model: str | None = None
    self._model_error: str | None = None
    self._prompts: list[dict[str, Any]] = [{"text": "warm analog synth pads", "weight": 1.0}]
    self._user_set_prompts = False
    self._musiccoca_tokens: list[int] = list(DEFAULT_PIANO_MUSICCOCA_TOKENS)

    # Newest prompts waiting for the prompt thread, plus everyone to notify.
    self._prompt_cond = threading.Condition()
    self._pending_prompts: list[dict[str, Any]] | None = None
    self._prompt_callbacks: list[Callable[[], None]] = []
    self._prompt_thread: threading.Thread | None = None
    self._text_encoder_status = 0  # 0=idle, 1=encoding

    self._playing = False
    self._primed = False
    self._stop_event = threading.Event()
    self._reset_requested = threading.Event()
    self._pending_model: str | None = None
    self._thread: threading.Thread | None = None
    self._audio_stream: Any = None
    self._download_progress: dict[str, Any] | None = None
    self._local_models: list[str] = []
    self._local_models_time = float("-inf")

    # Live telemetry (read by UI at ~20 Hz)
    self._metrics_lock = threading.Lock()
    self._frame_ms = 0.0
    self._generation_rtf = 0.0
    self._left_level = 0.0
    self._right_level = 0.0
    self._dropped_frames = 0
    self._last_waveform: list[float] = [0.0] * 64
    self._output_gain = 0.0

  def _build_system(
      self,
      name: str,
      checkpoint: Path | None,
      device: str | None,
      bits: int | None = None,
      group_size: int | None = None,
      num_active_codebooks: int | None = None,
  ) -> MagentaRTTorchSystem | MagentaRTA2ATorchSystem:
    """``bits`` None picks the best format for the model; 0 means FP32."""
    if bits is None:
      bits, best_group_size = model_format(name)
      group_size = group_size or best_group_size
    if name == MRT3_MODEL:
      from .download import get_encoder_checkpoint_path

      # The encoder sits in the same download folder as the model.
      root = checkpoint.parent.parent if checkpoint is not None else None
      encoder = get_encoder_checkpoint_path(root)
      if checkpoint is not None and not encoder.exists():
        raise FileNotFoundError(f"MRT3 also needs {encoder}; download the model again")
      return MagentaRTA2ATorchSystem(
          checkpoint=checkpoint,
          encoder_checkpoint=encoder if checkpoint is not None else None,
          device=device,
          bits=bits or None,
          group_size=group_size,
          active_codebooks=num_active_codebooks or 8,
          use_cuda_graph=self.use_cuda_graph,
          load_musiccoca=False,  # the engine has its own
      )
    system = MagentaRTTorchSystem(
        size=name,
        checkpoint=checkpoint,
        device=device,
        bits=bits or None,
        group_size=group_size,
        use_cuda_graph=self.use_cuda_graph,
        num_active_codebooks=num_active_codebooks,
    )
    if checkpoint is not None and name != "mrt2_tiny":
      logger.info("Running 100-frame silent prefill for %s...", name)
      system.prefill_silence(num_frames=100)
    return system

  @property
  def is_live_model(self) -> bool:
    return self.model_name == MRT3_MODEL

  @property
  def is_playing(self) -> bool:
    return self._playing

  def start(self) -> None:
    if self._thread is not None and self._thread.is_alive():
      return
    self._stop_event.clear()
    self._thread = threading.Thread(target=self._inference_loop, name="mrt-inference", daemon=True)
    self._thread.start()
    self._prompt_thread = threading.Thread(target=self._prompt_loop, name="mrt-prompts", daemon=True)
    self._prompt_thread.start()
    if self.enable_audio:
      self._start_audio_stream()
      self._input_devices = self.live_input.list_devices()
      if self.is_live_model:
        self.live_input.open()
      if self.midi_input.list_ports():
        self.midi_input.open(0)

  def stop(self) -> None:
    self.set_playing(False)
    self._stop_event.set()
    self.midi_input.close()
    self.live_input.close()
    with self._prompt_cond:
      self._prompt_cond.notify_all()
    if self._audio_stream is not None:
      try:
        self._audio_stream.stop()
        self._audio_stream.close()
      except Exception as e:
        logger.warning("Failed to close the audio stream: %s", e)
      self._audio_stream = None
    if self._thread is not None:
      self._thread.join(timeout=5.0)
      self._thread = None
    if self._prompt_thread is not None:
      self._prompt_thread.join(timeout=2.0)
      self._prompt_thread = None

  def set_playing(self, playing: bool) -> None:
    playing = bool(playing)
    if playing == self._playing:
      return
    self._primed = False
    self.live_input.capturing = playing
    self.live_input.ring.clear()
    self._playing = playing
    self.ring_buffer.clear()

  def reset_model(self) -> None:
    """Asks the inference thread to restore the initial streaming state."""
    self._reset_requested.set()

  def set_param(self, index: int, value: float) -> None:
    """Handles MRT2 UI ``ParamIndex`` updates."""
    value = float(value)
    if not math.isfinite(value):
      return
    if index == _RESET_PARAM:
      if value >= 0.5:
        self.reset_model()
      return
    slot = index - _FIRST_WEIGHT_PARAM
    if 0 <= slot < MAX_PROMPTS:
      with self._params_lock:
        if slot >= len(self._prompts):
          return
        self._prompts[slot]["weight"] = value
        prompts = [dict(p) for p in self._prompts]
      self._request_encode(prompts)
      return
    if index not in _UI_PARAMS:
      return
    field = _UI_PARAMS[index][0]
    with self._params_lock:
      current = getattr(self.params, field)
      if isinstance(current, bool):
        new: Any = value >= 0.5
      elif isinstance(current, int):
        new = max(1 if field == "top_k" else 0, int(round(value)))
      else:
        new = value
      if field == "buffer_size_idx":
        new = min(new, len(_BUFFER_TARGETS) - 1)
      setattr(self.params, field, new)

  def reset_params(self) -> None:
    with self._params_lock:
      self.params = EngineParams(**_SAMPLING_DEFAULTS[self.is_live_model])

  def set_live_input(self, settings: dict[str, Any]) -> None:
    """Applies the MRT3 settings in ``settings``: device, channel, gainDb, role."""
    from magenta_rt.config import ROLE_NAMES
    from .live_input import CHANNEL_MODES, MAX_GAIN_DB, NO_INPUT

    live = self.live_input
    if settings.get("role") in ROLE_NAMES:
      self.role = settings["role"]
    if settings.get("channel") in CHANNEL_MODES:
      live.channel = settings["channel"]
    if "gainDb" in settings:
      gain_db = float(settings["gainDb"])
      if math.isfinite(gain_db):
        live.gain_db = max(-MAX_GAIN_DB, min(MAX_GAIN_DB, gain_db))
    if "device" in settings:
      device = settings["device"]
      if device is not None and device != NO_INPUT:
        device = int(device)
      live.device = device
      if self.is_live_model and self.enable_audio:
        live.open()

  def set_text_prompts(
      self,
      prompts: list[dict[str, Any]],
      on_applied: Callable[[], None] | None = None,
  ) -> None:
    """Applies new prompts; ``on_applied`` runs once they (or newer ones) are in use."""
    prompts = [dict(p) for p in prompts[:MAX_PROMPTS]]
    with self._params_lock:
      self._prompts = prompts
      self._user_set_prompts = True
    self._request_encode([dict(p) for p in prompts], on_applied)

  def _request_encode(
      self, prompts: list[dict[str, Any]], on_applied: Callable[[], None] | None = None
  ) -> None:
    with self._prompt_cond:
      self._pending_prompts = prompts
      if on_applied is not None:
        self._prompt_callbacks.append(on_applied)
      self._prompt_cond.notify()

  def _prompt_loop(self) -> None:
    while True:
      with self._prompt_cond:
        while self._pending_prompts is None and not self._stop_event.is_set():
          self._prompt_cond.wait()
        if self._stop_event.is_set():
          return
        prompts, self._pending_prompts = self._pending_prompts, None
        callbacks, self._prompt_callbacks = self._prompt_callbacks, []
      self._text_encoder_status = 1
      try:
        tokens = self.musiccoca.encode_weighted_prompts(prompts)
        if tokens is not None:  # like the Mac app, no prompt keeps the last style
          with self._params_lock:
            self._musiccoca_tokens = tokens
      except Exception:
        logger.exception("Encoding the prompts failed; keeping the previous style")
      finally:
        self._text_encoder_status = 0
      for callback in callbacks:
        try:
          callback()
        except Exception as e:
          logger.debug("Prompt callback failed: %s", e)

  def note_event(self, note: int, on: bool) -> None:
    if on:
      self.midi_tracker.note_on(note)
    else:
      self.midi_tracker.note_off(note)

  def download_model_async(self, name: str) -> None:
    """Downloads a model checkpoint + MusicCoCa from Hugging Face in the background."""
    from .download import download_model, get_resources_dir

    def _progress(status: str, percent: float, text: str) -> None:
      self._download_progress = {
          "status": status, "percent": round(percent, 3), "text": text, "modelName": name,
      }

    if self._download_progress and self._download_progress["status"] == "downloading":
      logger.warning("A download is already running; ignoring %s", name)
      return
    _progress("downloading", 0.0, "Starting download...")

    def _worker():
      try:
        ckpt = download_model(
            name, progress_cb=lambda frac, msg: _progress("downloading", float(frac), msg)
        )
        # Reload MusicCoCa in case resources were just downloaded
        if not self.musiccoca.available:
          self.musiccoca = WindowsMusicCoCaWrapper(get_resources_dir())
          with self._params_lock:
            prompts = [dict(p) for p in self._prompts]
          self._request_encode(prompts)
        self._local_models_time = float("-inf")
        _progress("success", 1.0, f"Downloaded {name}")
        logger.info("Downloaded %s to %s", name, ckpt)
      except Exception as e:
        logger.error("Failed to download %s: %s", name, e)
        _progress("error", 0.0, f"Error: {e}")

    threading.Thread(target=_worker, daemon=True).start()

  def select_model_async(self, name: str) -> None:
    """Hot-swaps the active model to a locally downloaded checkpoint."""
    if name not in (*MRT2_MODELS, MRT3_MODEL):
      logger.warning("Unknown model %r", name)
      return
    if name == self.model_name and self._loading_model is None and self.system is not None:
      return
    self._loading_model = name
    self._model_error = None
    self._pending_model = name

  def _switch_model(self, name: str) -> None:
    """Runs on the inference thread, so nothing else is using the GPU."""
    try:
      self._replace_system(name)
    except Exception as e:
      logger.exception("Failed to switch model to %s", name)
      self._model_error = f"Could not load {name}: {e}"
    finally:
      if self._pending_model is None:
        self._loading_model = None
      gc.collect()
      gc.freeze()

  def _replace_system(self, name: str) -> None:
    from .download import get_checkpoint_path

    checkpoint: Path | None = get_checkpoint_path(name)
    if not checkpoint.exists():
      if name != "mrt2_tiny":
        raise FileNotFoundError(f"{checkpoint} does not exist")
      checkpoint = None

    self._primed = False
    self.ring_buffer.clear()
    self.live_input.close()
    # An 8 GB card has no room for two models, so the old one goes first.
    self.system = None
    self._free_memory()
    error = None
    try:
      # Formats given at startup were meant for the first model, not for this one.
      system = self._build_system(name, checkpoint, self.device)
    except Exception as e:
      logger.exception("Building %s failed; going back to %s", name, self.model_name)
      error = str(e)
    if error is not None:  # outside "except", whose traceback keeps memory alive
      self._free_memory()
      self.system = self._build_system(self.model_name, self.checkpoint_path, self.device)
      if self.is_live_model and self.enable_audio:
        self.live_input.open()
      raise RuntimeError(error)
    was_live = self.is_live_model
    self.system = system
    self.model_name = name
    self.checkpoint_path = checkpoint
    self._reset_requested.clear()
    with self._metrics_lock:
      self._dropped_frames = 0
    if was_live != self.is_live_model:
      with self._params_lock:
        mine = {key: getattr(self.params, key) for key in self._other_sampling}
        for key, value in self._other_sampling.items():
          setattr(self.params, key, value)
        self._other_sampling = mine
      self._params_revision += 1
    if self.is_live_model and self.enable_audio:
      self.live_input.open()
    else:  # a device picked while the model was loading may have opened it
      self.live_input.close()
    logger.info("Switched active model to %s", name)

  @staticmethod
  def _free_memory() -> None:
    gc.unfreeze()
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  def _list_local_models(self) -> list[str]:
    from .download import list_local_checkpoints

    now = time.monotonic()
    if now - self._local_models_time > 2.0:  # the UI asks 20 times a second
      known = (*MRT2_MODELS, MRT3_MODEL)
      self._local_models = [m for m in list_local_checkpoints() if m in known]
      self._local_models_time = now
    return sorted({*self._local_models, self.model_name})

  def get_ui_telemetry(self) -> dict[str, Any]:
    """State that changes on its own; the parts that didn't change need no resend."""
    status = self._text_encoder_status
    target = self._buffer_target()
    with self._metrics_lock:
      metrics = {
          "generationRtf": round(self._generation_rtf, 3),
          "encoderRtf": 0.0,
          "textEncoderStatus": status,
          "textEncoderStatusColors": [status] * MAX_PROMPTS,
          "leftLevel": round(self._left_level, 4),
          "rightLevel": round(self._right_level, 4),
          "frameMs": round(self._frame_ms, 2),
          "bufferAvail": self.ring_buffer.available,
          "bufferCap": target + FRAME_SAMPLES,
          "droppedFrames": self._dropped_frames,
          "inputLevel": round(self.live_input.level, 3),
      }
      waveform = list(self._last_waveform)
    return {
        "isPlaying": self._playing,
        "modelName": self.model_name,
        "localModels": self._list_local_models(),
        "downloadProgress": self._download_progress,
        "resourcesProgress": self._download_progress,
        "resourcesMissing": self._resources_missing(),
        "activeNotes": self.midi_tracker.active_notes(),
        "metrics": metrics,
        "waveform": waveform,
        "paramsRevision": self._params_revision,
        "loadingModel": self._loading_model,
        "modelError": self._model_error,
        "liveInput": self._live_input_state(),
    }

  def _live_input_state(self) -> dict[str, Any]:
    from magenta_rt.config import ROLE_NAMES

    live = self.live_input
    return {
        "active": self.is_live_model,
        "devices": self._input_devices,
        "device": live.device,
        "channel": live.channel,
        "gainDb": live.gain_db,
        "role": self.role,
        "roles": list(ROLE_NAMES),
        "error": live.error,
    }

  def ui_params(self) -> dict[str, Any]:
    with self._params_lock:
      return {key: getattr(self.params, field) for field, key in _UI_PARAMS.values()}

  def _resources_missing(self) -> bool:
    return not self.musiccoca.available and self.model_name != "mrt2_tiny"

  def get_ui_state(self) -> dict[str, Any]:
    """Complete state for a UI that just connected."""
    from .download import get_download_root

    with self._params_lock:
      prompts = [dict(x) for x in self._prompts]
    state = self.get_ui_telemetry()
    state.update(
        remoteModels=["mrt2_small", "mrt2_base", MRT3_MODEL],
        downloadPath=str(get_download_root()),
        midiSources=self.midi_input.sources(),
        params=self.ui_params(),
    )
    # Until a user has chosen prompts the UI owns them: it sends its own defaults.
    if self._user_set_prompts:
      state["textPrompts"] = prompts
    return state

  def _buffer_target(self) -> int:
    return _BUFFER_TARGETS[self.params.buffer_size_idx]

  def render_audio(self, frames: int) -> np.ndarray:
    """Returns the next ``[frames, 2]`` output block (called by the audio callback)."""
    if not self._playing:
      self._output_gain = 0.0
      return np.zeros((frames, NUM_CHANNELS), dtype=np.float32)
    # Start only once the buffer is full, otherwise playback opens with dropouts.
    if not self._primed:
      if self.is_live_model:  # primed by the inference thread
        return np.zeros((frames, NUM_CHANNELS), dtype=np.float32)
      if self.ring_buffer.available < self._buffer_target():
        return np.zeros((frames, NUM_CHANNELS), dtype=np.float32)
      self._primed = True

    chunk, n_read = self.ring_buffer.read(frames)
    if n_read < frames:
      with self._metrics_lock:
        self._dropped_frames += 1
      if self.is_live_model:
        self._primed = False  # rebuild the cushion, or every frame would be late

    p = self.params
    silent = p.mute or p.bypass or (p.midi_gate and not self.midi_tracker.any_active())
    # 0.5 headroom matches JAX/MLX _float_samples_to_int16(gain=0.5).
    target = 0.0 if silent else 0.5 * 10.0 ** (p.volume_db / 20.0)
    if target != self._output_gain:
      # Glide across the block: a gain step is an audible click.
      ramp = np.linspace(self._output_gain, target, frames, dtype=np.float32)
      self._output_gain = target
      chunk *= ramp[:, None]
    else:
      chunk *= target
    return np.clip(chunk, -1.0, 1.0, out=chunk)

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
      outdata[:] = self.render_audio(frames)

    for device, extra_settings in self._output_candidates(sd):
      try:
        stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=NUM_CHANNELS,
            dtype="float32",
            blocksize=480,
            latency="low",
            device=device,
            extra_settings=extra_settings,
            callback=_audio_callback,
        )
        stream.start()
      except Exception as e:
        logger.warning("Failed to open audio output %r: %s", device, e)
        continue
      self._audio_stream = stream
      logger.info(
          "Started audio on %s (%.0f ms output latency)",
          sd.query_devices(stream.device)["name"], stream.latency * 1000.0,
      )
      return
    logger.error("No audio output could be opened")

  def _output_candidates(self, sd: Any) -> list[tuple[Any, Any]]:
    """Prefers WASAPI: PortAudio's Windows default is MME, which adds ~100 ms."""
    if self.audio_device is not None:
      return [(self.audio_device, None)]
    candidates: list[tuple[Any, Any]] = []
    for api in sd.query_hostapis():
      if api["name"] == "Windows WASAPI" and api["default_output_device"] >= 0:
        try:
          settings = sd.WasapiSettings(auto_convert=True)
        except TypeError:  # sounddevice without sample-rate conversion support
          settings = None
        candidates.append((api["default_output_device"], settings))
    candidates.append((None, None))
    return candidates

  def _inference_loop(self) -> None:
    _raise_thread_priority()
    # The model's objects live as long as the engine; don't rescan them mid-stream.
    gc.collect()
    gc.freeze()
    while not self._stop_event.is_set():
      if self._pending_model is not None:
        name, self._pending_model = self._pending_model, None
        self._switch_model(name)
        continue
      if self.system is None:  # neither the new nor the old model could be loaded
        self._playing = False
        time.sleep(0.02)
        continue
      if self._reset_requested.is_set():
        self._reset_requested.clear()
        self.system.reset()
        self._primed = False
        self.ring_buffer.clear()
      if not self._playing:
        time.sleep(0.005)
        continue
      if self.is_live_model:
        self._run_guarded(self._play_along)
        continue
      excess = self.ring_buffer.available - self._buffer_target()
      if excess >= 0:
        time.sleep(min(0.005, max(0.001, excess / SAMPLE_RATE)))
        continue
      self._run_guarded(self._generate_next_frame)

  def _run_guarded(self, step: Callable[[], None]) -> None:
    try:
      step()
    except Exception:
      logger.exception("Generating a frame failed; stopping playback")
      self.set_playing(False)
      self._reset_requested.set()

  def _play_along(self) -> None:
    """Turns the next 40 ms of live input into 40 ms of accompaniment."""
    epoch = self.ring_buffer.epoch
    cushion = _LIVE_CUSHIONS[self.params.buffer_size_idx]
    if self.live_input.is_live:
      block = self.live_input.next_block()  # the input sets the pace
    elif self.ring_buffer.available < cushion + FRAME_SAMPLES // 2:
      block = np.zeros((FRAME_SAMPLES, NUM_CHANNELS), dtype=np.float32)
    else:
      block = None
    if block is None:
      time.sleep(0.001)
      return
    with self._params_lock:
      p = dataclasses.replace(self.params)
      mc_tokens = list(self._musiccoca_tokens)

    t0 = time.perf_counter()
    frame = self.system.step_audio(
        block,
        musiccoca_tokens=mc_tokens,
        role=self.role,
        temperature=p.temperature,
        top_k=p.top_k,
        cfg_musiccoca=p.cfg_musiccoca,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0

    late = self.ring_buffer.available - (cushion + 2 * FRAME_SAMPLES)
    if late > 0:  # the input runs faster than the output: don't build up delay
      self.ring_buffer.skip(late + FRAME_SAMPLES)
    if not self._primed:
      self.ring_buffer.write(np.zeros((cushion, NUM_CHANNELS), np.float32), epoch=epoch)
    if self.ring_buffer.write(frame, epoch=epoch):
      self._primed = True
    self._update_meters(frame, dt_ms)

  def _generate_next_frame(self) -> None:
    epoch = self.ring_buffer.epoch
    with self._params_lock:
      p = dataclasses.replace(self.params)
      mc_tokens = list(self._musiccoca_tokens)

    pr_tokens, _ = self.midi_tracker.build_pianoroll_tokens(
        unmask_width=p.unmask_width,
        onset_mode=p.onset_mode,
    )
    cond = build_mrt2_conditioning_frame(
        self.system.sampler.config.input_configs,
        musiccoca_tokens=mc_tokens,
        pianoroll_tokens=pr_tokens,
        drum_token=0 if p.drumless else -1,
        cfg_musiccoca=p.cfg_musiccoca,
        cfg_notes=p.cfg_notes,
        cfg_drums=p.cfg_drums,
    )

    t0 = time.perf_counter()
    # Returns once the audio has been copied to the CPU, so this is the full latency.
    frame = self.system.generate_frame(cond, temperature=p.temperature, top_k=p.top_k)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Dropped if playback stopped or the model was reset while it was generated.
    self.ring_buffer.write(frame, epoch=epoch)
    self._update_meters(frame, dt_ms)

  def _update_meters(self, frame: np.ndarray, dt_ms: float) -> None:
    left_rms, right_rms = np.sqrt(np.mean(frame**2, axis=0)).tolist()
    mono = frame.mean(axis=1)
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
    mask_tail_levels: int = MRT3_MUSICCOCA_MASKED_TAIL_LEVELS,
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
      load_musiccoca: bool = True,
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

    self.sampler.prepare_for_inference(
        self.device, bits=bits, group_size=group_size, checkpoint=checkpoint
    )
    self.audio_encoder.to(self.device)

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
    if load_musiccoca:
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
    out_t, _ = self.runner.step_a2a(
        wav_t, cond_t, temperature=temperature, top_k=top_k, copy_outputs=False
    )
    return out_t[0].cpu().numpy().copy()
