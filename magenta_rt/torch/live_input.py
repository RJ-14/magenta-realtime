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

"""Live audio input for MRT3, which plays along with what it hears."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any

import numpy as np

from .system import FRAME_SAMPLES, SAMPLE_RATE, StereoRingBuffer

logger = logging.getLogger(__name__)

CHANNEL_MODES = ("stereo", "left", "right")
NO_INPUT = "none"
MAX_GAIN_DB = 40.0


def _init_com() -> None:
  """WASAPI streams can only be opened on threads that have initialized COM."""
  if sys.platform == "win32":
    import ctypes

    ctypes.windll.ole32.CoInitializeEx(None, 0)


class LiveInput:
  """One audio input whose device, channel and gain can change while it runs."""

  def __init__(self) -> None:
    self.ring = StereoRingBuffer(capacity_frames=FRAME_SAMPLES * 8)
    # Set while the engine consumes the input; otherwise only the level is measured.
    self.capturing = False
    self.level = 0.0
    self.device: int | str | None = None  # None: the system's default input
    self.channel = "stereo"
    self.gain_db = 10.0
    self._error: str | None = None
    self._stream: Any = None
    self._lock = threading.Lock()

  @staticmethod
  def list_devices() -> list[dict[str, Any]]:
    """Inputs as ``{"id", "name"}``. Windows lists each device once per audio API;
    only the low-latency WASAPI entries are returned."""
    try:
      import sounddevice as sd

      apis = sd.query_hostapis()
      wasapi = [i for i, api in enumerate(apis) if api["name"] == "Windows WASAPI"]
      return [
          {"id": i, "name": device["name"]}
          for i, device in enumerate(sd.query_devices())
          if device["max_input_channels"] > 0
          and (not wasapi or device["hostapi"] in wasapi)
      ]
    except Exception as e:
      logger.warning("Could not list audio inputs: %s", e)
      return []

  @property
  def is_live(self) -> bool:
    stream = self._stream
    return stream is not None and bool(stream.active)

  @property
  def error(self) -> str | None:
    if self._error is None and self._stream is not None and not self.is_live:
      return "The input stopped. Is it still connected?"
    return self._error

  def open(self) -> None:
    """(Re)opens the selected device. Problems end up in ``error``."""
    with self._lock:
      self._close()
      self._error = None
      if self.device == NO_INPUT:
        return
      try:
        _init_com()
        self._stream = self._open_stream()
      except Exception as e:
        self._error = f"Could not open the input: {e}"
        logger.warning("%s", self._error)

  def close(self) -> None:
    with self._lock:
      self._close()

  def _open_stream(self) -> Any:
    import sounddevice as sd

    device = self.device
    if device is None:
      for api in sd.query_hostapis():
        if api["name"] == "Windows WASAPI" and api["default_input_device"] >= 0:
          device = api["default_input_device"]
    info = sd.query_devices(device, kind="input")
    settings = None
    if sd.query_hostapis(info["hostapi"])["name"] == "Windows WASAPI":
      settings = sd.WasapiSettings(auto_convert=True)
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=min(2, info["max_input_channels"]),
        dtype="float32",
        blocksize=480,
        latency="low",
        device=device,
        extra_settings=settings,
        callback=lambda data, frames, time_info, status: self.feed(data),
    )
    try:
      stream.start()
    except Exception:
      stream.close()
      raise
    logger.info("Listening to %s", info["name"])
    return stream

  def _close(self) -> None:
    stream, self._stream = self._stream, None
    if stream is not None:
      try:
        stream.stop()
        stream.close()
      except Exception as e:
        logger.warning("Failed to close the audio input: %s", e)
    self.level = 0.0
    self.ring.clear()

  def feed(self, data: np.ndarray) -> None:
    """Takes one block ``[frames, 1 or 2]`` from the audio callback."""
    if data.shape[1] == 1:
      stereo = np.repeat(data, 2, axis=1)
    elif self.channel == "left":
      stereo = np.repeat(data[:, :1], 2, axis=1)
    elif self.channel == "right":
      stereo = np.repeat(data[:, 1:2], 2, axis=1)
    else:
      stereo = data
    block = np.clip(stereo * 10.0 ** (self.gain_db / 20.0), -1.0, 1.0)
    # Peak meter that falls off by half in about 0.1 s.
    self.level = max(float(np.abs(block).max(initial=0.0)), self.level * 0.93)
    if self.capturing:
      self.ring.write(block)

  def next_block(self) -> np.ndarray | None:
    """The next 40 ms of input, or ``None`` if they haven't arrived yet."""
    if self.ring.available > 3 * FRAME_SAMPLES:  # after a stall: catch up, don't lag
      self.ring.skip(self.ring.available - FRAME_SAMPLES)
    if self.ring.available < FRAME_SAMPLES:
      return None
    return self.ring.read(FRAME_SAMPLES)[0]
