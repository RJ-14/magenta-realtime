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

"""Streaming SpectroStream decoder + causal InverseSTFT in PyTorch / CUDA.

Implements ``stft_spectrostream_40ms_generic_48khz_stereo_config``:
  - 12 RVQ codebooks (1024 entries x 256 dims) -> 256-dim embedding per 25 Hz frame
  - ResNet 2D decoder with causal Conv2D, causal overlap-add Conv2DTranspose,
    ``BatchedParallelChannels`` (stereo L/R shared weights), and causal lookahead
  - Causal overlap-add InverseSTFT (frame_length=960, frame_step=480, fft_length=960,
    Griffin-Lim periodic Hann window) producing ``[B, 1920, 2]`` float32 stereo audio
    per 25 Hz frame (40 ms @ 48 kHz).

All streaming state buffers have fixed shapes for full ``torch.cuda.CUDAGraph``
compatibility.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_inverse_stft_hann_window(frame_length: int, frame_step: int) -> torch.Tensor:
  """Exact port of ``sequence_layers.jax.signal.inverse_stft_window_fn(frame_step, hann_window)``."""
  n = np.arange(frame_length, dtype=np.float64)
  # Periodic Hann window: 0.5 - 0.5 * cos(2 * pi * n / N)
  fwd = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / frame_length)).astype(np.float32)
  denom = fwd ** 2
  overlaps = -(-frame_length // frame_step)
  pad_len = overlaps * frame_step - frame_length
  if pad_len > 0:
    denom = np.pad(denom, (0, pad_len))
  denom = denom.reshape(overlaps, frame_step).sum(axis=0, keepdims=True)
  denom = np.tile(denom, (overlaps, 1)).reshape(overlaps * frame_step)[:frame_length]
  win = np.where(denom == 0.0, 0.0, fwd / denom).astype(np.float32)
  return torch.from_numpy(win)


class StreamingCausalConv2d(nn.Module):
  """Causal-in-time, centered-in-frequency 2D convolution (NCHW internal layout).

  Input/output tensor shape: ``[B, C, T, F]``.
  State buffer shape (when ``kT > 1``): ``[B, C, kT - 1, F]``.
  """

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      kernel_size: tuple[int, int],
      strides: tuple[int, int] = (1, 1),
      dilation: tuple[int, int] = (1, 1),
      bias: bool = True,
  ):
    super().__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = kernel_size
    self.strides = strides
    self.dilation = dilation

    kT, kF = kernel_size
    dT, dF = dilation
    self.eff_kT = (kT - 1) * dT + 1
    # Matches sequence_layers.Conv2D(time_padding='semicausal'): pad_left = eff_kT - sT.
    self.buf_T = max(self.eff_kT - strides[0], 0)

    # Matches spectrostream/modeling.py:
    # pad_freq = max((kF - 1) * dF + 1 - sF, 0)
    # spatial_padding = (pad_freq // 2, pad_freq - pad_freq // 2)
    pad_freq = max((kF - 1) * dF + 1 - strides[1], 0)
    self.pad_f_left = pad_freq // 2
    self.pad_f_right = pad_freq - self.pad_f_left

    self.weight = nn.Parameter(
        torch.zeros(out_channels, in_channels, kT, kF, dtype=torch.float32)
    )
    if bias:
      self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.float32))
    else:
      self.bias = None

  def init_state(
      self,
      batch_size: int,
      freq_bins: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> torch.Tensor | None:
    if self.buf_T <= 0:
      return None
    return torch.zeros(
        batch_size, self.in_channels, self.buf_T, freq_bins,
        device=device, dtype=dtype,
    )

  def step(
      self,
      x: torch.Tensor,
      state: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    if self.buf_T > 0:
      assert state is not None
      x_cat = torch.cat([state, x], dim=2)
      next_state = x_cat[:, :, -self.buf_T :, :]
    else:
      x_cat = x
      next_state = None

    if self.pad_f_left > 0 or self.pad_f_right > 0:
      x_cat = F.pad(x_cat, (self.pad_f_left, self.pad_f_right, 0, 0))

    y = F.conv2d(
        x_cat,
        self.weight,
        self.bias,
        stride=self.strides,
        padding=0,
        dilation=self.dilation,
    )
    return y, next_state


class StreamingCausalConv2dTranspose(nn.Module):
  """Causal-in-time overlap-add Conv2DTranspose matching ``sequence_layers.Conv2DTranspose``.

  Input/output tensor shape: ``[B, C, T, F]``.
  State buffer shape (when ``kT > sT``): ``[B, C_out, kT - sT, F_out]``.
  """

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      kernel_size: tuple[int, int],
      strides: tuple[int, int],
      bias: bool = True,
  ):
    super().__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = kernel_size
    self.strides = strides
    kT, kF = kernel_size
    sT, sF = strides

    self.buffer_width = max(kT - sT, 0)
    # For spatial_padding='same', output_freq = F_in * sF.
    # Valid conv_transpose2d produces (F_in - 1) * sF + kF = F_in * sF + (kF - sF).
    # Trim (kF - sF) total across left/right matching sequence_layers.
    trim_f = kF - sF
    self.trim_f_left = trim_f // 2
    self.trim_f_right = trim_f - self.trim_f_left

    # PyTorch conv_transpose2d weight layout: [in_channels, out_channels, kT, kF]
    self.weight = nn.Parameter(
        torch.zeros(in_channels, out_channels, kT, kF, dtype=torch.float32)
    )
    if bias:
      self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.float32))
    else:
      self.bias = None

  def init_state(
      self,
      batch_size: int,
      out_freq_bins: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> torch.Tensor | None:
    if self.buffer_width <= 0:
      return None
    return torch.zeros(
        batch_size, self.out_channels, self.buffer_width, out_freq_bins,
        device=device, dtype=dtype,
    )

  def step(
      self,
      x: torch.Tensor,
      state: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    T_in = x.shape[2]
    # Run valid conv_transpose2d WITHOUT bias (bias added after overlap-add).
    y = F.conv_transpose2d(
        x,
        self.weight,
        bias=None,
        stride=self.strides,
        padding=0,
    )

    # Trim spatial (frequency) axis to 'same' output size: F_in * sF.
    if self.trim_f_left > 0 or self.trim_f_right > 0:
      f_end = y.shape[3] - self.trim_f_right if self.trim_f_right > 0 else y.shape[3]
      y = y[:, :, :, self.trim_f_left : f_end]

    if self.buffer_width > 0:
      assert state is not None
      pad_t = y.shape[2] - self.buffer_width
      if pad_t > 0:
        state_padded = F.pad(state, (0, 0, 0, pad_t))
      else:
        state_padded = state
      y = y + state_padded
      out_t = self.strides[0] * T_in
      next_state = y[:, :, out_t:, :]
      y = y[:, :, :out_t, :]
    else:
      next_state = None

    if self.bias is not None:
      y = y + self.bias.view(1, -1, 1, 1)

    return y, next_state


class DecoderInputLayer(nn.Module):
  """SpectroStream decoder ``input_layer`` residual 1x1 block."""

  def __init__(self, in_channels: int, proj_filters: int):
    super().__init__()
    self.conv1x1_first = StreamingCausalConv2d(in_channels, proj_filters, (1, 1))
    self.conv1x1_b1 = StreamingCausalConv2d(in_channels, proj_filters, (1, 1))
    self.conv1x1_b2 = StreamingCausalConv2d(proj_filters, proj_filters, (1, 1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: [B, 256, T, 1]
    body, _ = self.conv1x1_first.step(x, None)
    sc, _ = self.conv1x1_b1.step(x, None)
    sc = F.elu(sc)
    sc, _ = self.conv1x1_b2.step(sc, None)
    return body + sc


class DecoderResidualUnit(nn.Module):
  """Pre-activated residual decoder block (Conv2D or Conv2DTranspose + Conv2D + shortcut)."""

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      strides: tuple[int, int],
      dilation: tuple[int, int] = (1, 1),
  ):
    super().__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.strides = strides
    self.is_upsample = strides != (1, 1)

    if self.is_upsample:
      k = (max(3, 2 * strides[0]), max(3, 2 * strides[1]))
      self.conv_first: nn.Module = StreamingCausalConv2dTranspose(
          in_channels, out_channels, kernel_size=k, strides=strides
      )
    else:
      self.conv_first = StreamingCausalConv2d(
          in_channels, out_channels, kernel_size=(3, 3), strides=(1, 1)
      )

    self.conv_second = StreamingCausalConv2d(
        out_channels, out_channels, kernel_size=(3, 3), strides=(1, 1), dilation=dilation
    )

    if in_channels != out_channels:
      self.shortcut_conv: StreamingCausalConv2d | None = StreamingCausalConv2d(
          in_channels, out_channels, kernel_size=(1, 1), strides=(1, 1)
      )
    else:
      self.shortcut_conv = None

  def init_state(
      self,
      batch_size: int,
      in_freq_bins: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    out_freq = in_freq_bins * self.strides[1]
    if self.is_upsample:
      s1 = self.conv_first.init_state(batch_size, out_freq, device, dtype)
    else:
      s1 = self.conv_first.init_state(batch_size, in_freq_bins, device, dtype)
    s2 = self.conv_second.init_state(batch_size, out_freq, device, dtype)
    return (s1, s2)

  def step(
      self,
      x: torch.Tensor,
      state: tuple[torch.Tensor | None, torch.Tensor | None],
  ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
    s1, s2 = state
    h = F.elu(x)
    h, s1_next = self.conv_first.step(h, s1)
    h = F.elu(h)
    h, s2_next = self.conv_second.step(h, s2)

    sc = x
    if self.shortcut_conv is not None:
      sc, _ = self.shortcut_conv.step(sc, None)
    if self.is_upsample:
      if self.strides[0] > 1:
        sc = sc.repeat_interleave(self.strides[0], dim=2)
      if self.strides[1] > 1:
        sc = sc.repeat_interleave(self.strides[1], dim=3)

    return h + sc, (s1_next, s2_next)


@dataclasses.dataclass
class SpectroStreamState:
  """Complete streaming state for ``SpectroStreamDecoder``."""

  input_ru_state: tuple[torch.Tensor | None, torch.Tensor | None]
  dec0_state: tuple[torch.Tensor | None, torch.Tensor | None]
  parallel_block_states: list[tuple[torch.Tensor | None, torch.Tensor | None]]
  output_conv_state: torch.Tensor | None
  lookahead_countdown: torch.Tensor  # [1] int32 (drops first lookahead_codec_frames)
  istft_ola_buf: torch.Tensor        # [B, 480, 2]

  def clone(self) -> "SpectroStreamState":
    def _c(t):
      return None if t is None else t.clone()
    return SpectroStreamState(
        input_ru_state=(_c(self.input_ru_state[0]), _c(self.input_ru_state[1])),
        dec0_state=(_c(self.dec0_state[0]), _c(self.dec0_state[1])),
        parallel_block_states=[(_c(a), _c(b)) for a, b in self.parallel_block_states],
        output_conv_state=_c(self.output_conv_state),
        lookahead_countdown=self.lookahead_countdown.clone(),
        istft_ola_buf=self.istft_ola_buf.clone(),
    )

  def copy_(self, other: "SpectroStreamState") -> None:
    def _cp(dst, src):
      if dst is not None and src is not None:
        dst.copy_(src)
    _cp(self.input_ru_state[0], other.input_ru_state[0])
    _cp(self.input_ru_state[1], other.input_ru_state[1])
    _cp(self.dec0_state[0], other.dec0_state[0])
    _cp(self.dec0_state[1], other.dec0_state[1])
    for (da, db), (sa, sb) in zip(self.parallel_block_states, other.parallel_block_states):
      _cp(da, sa)
      _cp(db, sb)
    _cp(self.output_conv_state, other.output_conv_state)
    self.lookahead_countdown.copy_(other.lookahead_countdown)
    self.istft_ola_buf.copy_(other.istft_ola_buf)


class SpectroStreamDecoder(nn.Module):
  """Streaming 40 ms 48 kHz stereo STFT SpectroStream RVQ decoder + iSTFT.

  Exact PyTorch port of ``stft_spectrostream_40ms_generic_48khz_stereo_config``:
    - ``ratios = ((1, 2), (1, 2), (1, 3), (1, 2), (1, 2), (2, 2), (2, 1))``
      reversed for decoder:
        decoder_0: stride=(2, 1), 512 -> 1024 (ungrouped; split into 2x512 after!)
        decoder_1: stride=(2, 2), 512 -> 256  (parallel x2 stereo)
        decoder_2: stride=(1, 2), 256 -> 256
        decoder_3: stride=(1, 2), 256 -> 256
        decoder_4: stride=(1, 3), 256 -> 128
        decoder_5: stride=(1, 2), 128 -> 128
        decoder_6: stride=(1, 2), 128 -> 64
        output_layer: ELU -> Conv2D(64 -> 2, k=7x7)
    - Recombined stereo channels: 2 * 2 = 4 (L_real, L_imag, R_real, R_imag)
    - Lookahead: 4 STFT frames (1 codec frame * total_time_stride=4)
    - InverseSTFT: frame_length=960, frame_step=480, fft_length=960 -> 1920 samples/frame
  """

  def __init__(
      self,
      num_quantizers: int = 64,
      num_embeddings: int = 1024,
      embedding_dim: int = 256,
      rvq_truncation_level: int = 12,
  ):
    super().__init__()
    self.num_quantizers = num_quantizers
    self.num_embeddings = num_embeddings
    self.embedding_dim = embedding_dim
    self.rvq_truncation_level = rvq_truncation_level

    # RVQ codebook table: [64, 1024, 256]
    self.quantizer_embedding = nn.Parameter(
        torch.zeros(num_quantizers, num_embeddings, embedding_dim, dtype=torch.float32)
    )

    # input_bins = 480 // (2*2*3*2*2*2*1) = 480 // 96 = 5
    # base_conv_depth=64, prod(mults)=2*1*2*1*1*2*1=8 => output_channels=512
    # proj_filters = 5 * 512 = 2560
    self.input_bins = 5
    self.input_layer = DecoderInputLayer(embedding_dim, 5 * 512)
    self.input_layers_residual_unit = DecoderResidualUnit(512, 512, strides=(1, 1))

    # decoder_0 (ungrouped): stride=(2, 1), 512 -> 1024 (then split into 2 groups of 512)
    self.decoder_0 = DecoderResidualUnit(512, 1024, strides=(2, 1))

    # decoder_1 .. decoder_6 (shared weights across channel_splits=2 stereo groups)
    self.parallel_blocks = nn.ModuleList([
        DecoderResidualUnit(512, 256, strides=(2, 2)),  # decoder_1: F 5 -> 10, T 2 -> 4
        DecoderResidualUnit(256, 256, strides=(1, 2)),  # decoder_2: F 10 -> 20
        DecoderResidualUnit(256, 256, strides=(1, 2)),  # decoder_3: F 20 -> 40
        DecoderResidualUnit(256, 128, strides=(1, 3)),  # decoder_4: F 40 -> 120
        DecoderResidualUnit(128, 128, strides=(1, 2)),  # decoder_5: F 120 -> 240
        DecoderResidualUnit(128, 64, strides=(1, 2)),   # decoder_6: F 240 -> 480
    ])
    self.output_conv = StreamingCausalConv2d(64, 2, kernel_size=(7, 7), strides=(1, 1))

    # Lookahead: 1 codec frame * total_time_stride(4) = 4 STFT frames
    self.lookahead_frames = 4
    self.frame_length = 960
    self.frame_step = 480
    self.fft_length = 960
    self.register_buffer(
        "istft_window",
        _make_inverse_stft_hann_window(self.frame_length, self.frame_step),
    )

  def init_state(
      self,
      batch_size: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> SpectroStreamState:
    input_ru_state = self.input_layers_residual_unit.init_state(
        batch_size, self.input_bins, device, dtype
    )
    dec0_state = self.decoder_0.init_state(batch_size, self.input_bins, device, dtype)

    # Parallel blocks run on batch_size * 2 (stereo groups)
    pb = batch_size * 2
    freq = self.input_bins
    parallel_states = []
    for blk in self.parallel_blocks:
      parallel_states.append(blk.init_state(pb, freq, device, dtype))
      freq *= blk.strides[1]
    assert freq == 480

    out_conv_state = self.output_conv.init_state(pb, 480, device, dtype)
    # 1 codec frame of lookahead (4 STFT frames) is dropped at stream start,
    # matching sequence_layers.Lookahead(4).step().
    lookahead_countdown = torch.tensor(
        [1 if self.lookahead_frames > 0 else 0], device=device, dtype=torch.int32
    )
    istft_ola_buf = torch.zeros(
        batch_size, self.frame_length - self.frame_step, 2, device=device, dtype=torch.float32
    )
    return SpectroStreamState(
        input_ru_state=input_ru_state,
        dec0_state=dec0_state,
        parallel_block_states=parallel_states,
        output_conv_state=out_conv_state,
        lookahead_countdown=lookahead_countdown,
        istft_ola_buf=istft_ola_buf,
    )

  def codes_to_embeddings(self, codes: torch.Tensor) -> torch.Tensor:
    """Maps non-unique RVQ codes ``[B, T, Q]`` -> summed embeddings ``[B, T, 256]``."""
    Q = codes.shape[-1]
    table = self.quantizer_embedding[:Q].reshape(Q * self.num_embeddings, self.embedding_dim)
    offsets = torch.arange(Q, device=codes.device, dtype=torch.long) * self.num_embeddings
    gathered = F.embedding(codes.to(torch.long) + offsets.view(1, 1, Q), table)
    # Sum left-to-right matching MLX/JAX order.
    out = gathered[:, :, 0]
    for i in range(1, Q):
      out = out + gathered[:, :, i]
    return out

  def _inverse_stft_step(
      self,
      spec: torch.Tensor,
      ola_buf: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal overlap-add iSTFT on ``spec`` of shape ``[B, T_stft=4, 480, 4]``.

    Returns:
      ``(waveform [B, 1920, 2], next_ola_buf [B, 480, 2])`` in float32.
    """
    B, T_stft, F_bins, C = spec.shape
    assert F_bins == 480 and C == 4
    spec_f32 = spec.to(torch.float32)

    # Pad Nyquist bin (keep_dc=True -> pad [0, 1] on freq axis): [B, T_stft, 481, 4]
    spec_pad = F.pad(spec_f32, (0, 0, 0, 1))
    # Bitcast pairs of float32 -> complex64: [B, T_stft, 481, 2] (stereo L, R)
    spec_ri = spec_pad.reshape(B, T_stft, 481, 2, 2).contiguous()
    spec_complex = torch.view_as_complex(spec_ri)

    # irfft along freq axis (dim=2): [B, T_stft, 960, 2]
    frames = torch.fft.irfft(spec_complex, n=self.fft_length, dim=2)
    frames = frames * self.istft_window.view(1, 1, self.frame_length, 1)

    # Causal overlap-add with 50% overlap (frame_length=960, frame_step=480):
    # Each STFT frame contributes 480 new samples + 480 tail samples.
    step = self.frame_step
    chunks = []
    buf = ola_buf  # [B, 480, 2]
    for t in range(T_stft):
      f_t = frames[:, t]  # [B, 960, 2]
      chunks.append(buf + f_t[:, :step, :])
      buf = f_t[:, step:, :]
    waveform = torch.cat(chunks, dim=1)  # [B, T_stft * 480, 2] = [B, 1920, 2]
    return waveform, buf

  def step(
      self,
      codes: torch.Tensor,
      state: SpectroStreamState,
  ) -> tuple[torch.Tensor, SpectroStreamState]:
    """Decodes 1 frame of non-unique RVQ codes ``[B, 1, 12]`` -> stereo ``[B, 1920, 2]``."""
    B = codes.shape[0]
    # 1. RVQ lookup -> [B, 1, 256] -> NCHW [B, 256, 1, 1]
    emb = self.codes_to_embeddings(codes)
    x = emb.transpose(1, 2).unsqueeze(-1)  # [B, 256, 1, 1]

    # 2. Input 1x1 residual -> [B, 2560, 1, 1] -> reshape to [B, 512, 1, 5]
    # Note: sequence_layers stores [B, T, F, C] so Reshape([5, 512]) puts F outer, C inner!
    x = self.input_layer(x)  # [B, 5*512, 1, 1]
    x = x.squeeze(-1).transpose(1, 2)  # [B, 1, 5*512]
    x = x.reshape(B, 1, self.input_bins, 512).permute(0, 3, 1, 2).contiguous()  # [B, 512, 1, 5]

    # 3. input_layers_residual_unit & decoder_0
    x, next_ru_state = self.input_layers_residual_unit.step(x, state.input_ru_state)
    x, next_dec0_state = self.decoder_0.step(x, state.dec0_state)  # [B, 1024, 2, 5]

    # 4. Split channel axis into 2 stereo groups along batch axis (group-major,
    #    matching BatchedParallelChannels: [g0_b0..g0_bB, g1_b0..g1_bB])
    g0, g1 = x.chunk(2, dim=1)  # each [B, 512, 2, 5]
    x_par = torch.cat([g0, g1], dim=0)  # [2*B, 512, 2, 5]

    next_parallel_states = []
    for blk, st in zip(self.parallel_blocks, state.parallel_block_states):
      x_par, next_st = blk.step(x_par, st)
      next_parallel_states.append(next_st)

    # output_layer: ELU -> Conv2D(64 -> 2, 7x7)
    x_par = F.elu(x_par)
    x_par, next_out_conv_state = self.output_conv.step(x_par, state.output_conv_state)
    # x_par: [2*B, 2, 4, 480] -> recombine stereo groups on channel dim: [B, 4, 4, 480]
    y0, y1 = x_par[:B], x_par[B:]
    spec_nchw = torch.cat([y0, y1], dim=1)  # [B, 4, 4, 480]
    spec = spec_nchw.permute(0, 2, 3, 1).contiguous()  # [B, 4, 480, 4]

    # 5. Lookahead(4): drops the first codec frame (masks it to 0 for InverseSTFT)
    #    and passes all subsequent frames directly through. CUDA-Graph safe.
    is_valid = (state.lookahead_countdown <= 0).view(1, 1, 1, 1)
    emitted_spec = torch.where(is_valid, spec, torch.zeros_like(spec))
    next_countdown = torch.clamp(state.lookahead_countdown - 1, min=0)

    # 6. Causal InverseSTFT -> [B, 1920, 2]
    waveform, next_ola_buf = self._inverse_stft_step(emitted_spec, state.istft_ola_buf)

    next_state = SpectroStreamState(
        input_ru_state=next_ru_state,
        dec0_state=next_dec0_state,
        parallel_block_states=next_parallel_states,
        output_conv_state=next_out_conv_state,
        lookahead_countdown=next_countdown,
        istft_ola_buf=next_ola_buf,
    )
    return waveform, next_state


# ---------------------------------------------------------------------------
# Streaming SpectroStream Encoder (for MRT3 live audio-to-audio)
# ---------------------------------------------------------------------------

def _make_periodic_hann_window(frame_length: int) -> torch.Tensor:
  n = np.arange(frame_length, dtype=np.float64)
  win = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / frame_length)).astype(np.float32)
  return torch.from_numpy(win)


class EncoderResidualUnit(nn.Module):
  """Pre-activated causal encoder ResNet block (ELU->Conv3x3->ELU->ConvDownsample + AvgPool/Conv1x1)."""

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      strides: tuple[int, int],
      dilation: tuple[int, int] = (1, 1),
  ):
    super().__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.strides = strides
    k_down = (max(3, 2 * strides[0]), max(3, 2 * strides[1]))

    self.conv_3x3 = StreamingCausalConv2d(
        in_channels, in_channels, kernel_size=(3, 3), strides=(1, 1), dilation=dilation
    )
    self.conv_down = StreamingCausalConv2d(
        in_channels, out_channels, kernel_size=k_down, strides=strides
    )
    self.shortcut_conv: StreamingCausalConv2d | None = (
        StreamingCausalConv2d(in_channels, out_channels, kernel_size=(1, 1), strides=(1, 1))
        if in_channels != out_channels
        else None
    )

  def init_state(
      self,
      batch_size: int,
      in_freq_bins: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    s1 = self.conv_3x3.init_state(batch_size, in_freq_bins, device, dtype)
    s2 = self.conv_down.init_state(batch_size, in_freq_bins, device, dtype)
    return (s1, s2)

  def step(
      self,
      x: torch.Tensor,
      state: tuple[torch.Tensor | None, torch.Tensor | None],
  ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
    s1, s2 = state
    h = F.elu(x)
    h, s1_next = self.conv_3x3.step(h, s1)
    h = F.elu(h)
    h, s2_next = self.conv_down.step(h, s2)

    sc = x
    if self.strides != (1, 1):
      # AveragePooling2D with pool_size=strides, strides=strides (T is already multiple of sT)
      sc = F.avg_pool2d(sc, kernel_size=self.strides, stride=self.strides)
    if self.shortcut_conv is not None:
      sc, _ = self.shortcut_conv.step(sc, None)
    return h + sc, (s1_next, s2_next)


class EncoderOutputConvs(nn.Module):
  """SpectroStream encoder ``output_convs`` residual 1x1 projection."""

  def __init__(self, in_channels: int, out_features: int):
    super().__init__()
    self.conv1x1_last = StreamingCausalConv2d(in_channels, out_features, (1, 1))
    self.conv1x1_b1 = StreamingCausalConv2d(in_channels, in_channels, (1, 1))
    self.conv1x1_b2 = StreamingCausalConv2d(in_channels, out_features, (1, 1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    body, _ = self.conv1x1_last.step(x, None)
    sc = F.elu(x)
    sc, _ = self.conv1x1_b1.step(sc, None)
    sc = F.elu(sc)
    sc, _ = self.conv1x1_b2.step(sc, None)
    return body + sc


@dataclasses.dataclass
class SpectroStreamEncoderState:
  """Fixed-shape streaming state for ``SpectroStreamEncoder``."""

  stft_buf: torch.Tensor  # [B, 480, 2] previous tail samples for 50% overlap STFT
  base_conv_state: torch.Tensor | None
  parallel_states: list[tuple[torch.Tensor | None, torch.Tensor | None]]
  delay_enc5: torch.Tensor  # [2*B, 128, 1, 10] Delay(1) before encoder_5
  delay_enc6: torch.Tensor  # [B, 512, 1, 5] Delay(1) before encoder_6
  enc6_state: tuple[torch.Tensor | None, torch.Tensor | None]
  bottleneck_state: tuple[torch.Tensor | None, torch.Tensor | None]

  def copy_(self, other: "SpectroStreamEncoderState") -> None:
    def _cp(dst, src):
      if dst is not None and src is not None:
        dst.copy_(src)
    self.stft_buf.copy_(other.stft_buf)
    _cp(self.base_conv_state, other.base_conv_state)
    for (da, db), (sa, sb) in zip(self.parallel_states, other.parallel_states):
      _cp(da, sa)
      _cp(db, sb)
    self.delay_enc5.copy_(other.delay_enc5)
    self.delay_enc6.copy_(other.delay_enc6)
    _cp(self.enc6_state[0], other.enc6_state[0])
    _cp(self.enc6_state[1], other.enc6_state[1])
    _cp(self.bottleneck_state[0], other.bottleneck_state[0])
    _cp(self.bottleneck_state[1], other.bottleneck_state[1])


class SpectroStreamEncoder(nn.Module):
  """Streaming 40 ms 48 kHz stereo STFT SpectroStream encoder + RVQ (for MRT3)."""

  def __init__(
      self,
      num_quantizers: int = 64,
      num_embeddings: int = 1024,
      embedding_dim: int = 256,
      encoded_truncation_level: int = 8,
  ):
    super().__init__()
    self.num_quantizers = num_quantizers
    self.num_embeddings = num_embeddings
    self.embedding_dim = embedding_dim
    self.encoded_truncation_level = encoded_truncation_level

    self.frame_length = 960
    self.frame_step = 480
    self.fft_length = 960
    self.register_buffer("stft_window", _make_periodic_hann_window(self.frame_length))

    # Quantizer codebook [64, 1024, 256] (loaded from checkpoint soundstream/quantizer)
    self.quantizer_embedding = nn.Parameter(
        torch.zeros(num_quantizers, num_embeddings, embedding_dim, dtype=torch.float32)
    )

    # Parallel stereo blocks (channel_splits=2, channel_recombo_block=6)
    self.base_conv_first = StreamingCausalConv2d(2, 32, kernel_size=(7, 7), strides=(1, 1))
    self.parallel_blocks = nn.ModuleList([
        EncoderResidualUnit(32, 64, strides=(1, 2)),    # encoder_0: F 480->240
        EncoderResidualUnit(64, 64, strides=(1, 2)),    # encoder_1: F 240->120
        EncoderResidualUnit(64, 128, strides=(1, 3)),   # encoder_2: F 120->40
        EncoderResidualUnit(128, 128, strides=(1, 2)),  # encoder_3: F 40->20
        EncoderResidualUnit(128, 128, strides=(1, 2)),  # encoder_4: F 20->10
        EncoderResidualUnit(128, 256, strides=(2, 2)),  # encoder_5: T 4->2, F 10->5
    ])
    # Recombine 2 stereo groups: 256*2 = 512 -> encoder_6 (stride 2,1 -> 256)
    self.encoder_6 = EncoderResidualUnit(512, 256, strides=(2, 1))
    self.bottleneck = EncoderResidualUnit(256, 256, strides=(1, 1))
    # 5 freq bins * 256 channels = 1280 -> 256
    self.output_convs = EncoderOutputConvs(5 * 256, embedding_dim)

  def init_state(
      self,
      batch_size: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> SpectroStreamEncoderState:
    pb = batch_size * 2
    base_st = self.base_conv_first.init_state(pb, 480, device, dtype)
    freq = 480
    par_states = []
    for blk in self.parallel_blocks:
      par_states.append(blk.init_state(pb, freq, device, dtype))
      freq //= blk.strides[1]
    assert freq == 5
    enc6_st = self.encoder_6.init_state(batch_size, 5, device, dtype)
    bn_st = self.bottleneck.init_state(batch_size, 5, device, dtype)
    stft_buf = torch.zeros(batch_size, self.frame_length - self.frame_step, 2, device=device, dtype=torch.float32)
    delay_enc5 = torch.zeros(pb, 128, 1, 10, device=device, dtype=dtype)
    delay_enc6 = torch.zeros(batch_size, 512, 1, 5, device=device, dtype=dtype)
    return SpectroStreamEncoderState(
        stft_buf=stft_buf,
        base_conv_state=base_st,
        parallel_states=par_states,
        delay_enc5=delay_enc5,
        delay_enc6=delay_enc6,
        enc6_state=enc6_st,
        bottleneck_state=bn_st,
    )

  def _stft_step(
      self,
      waveform: torch.Tensor,
      stft_buf: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Streaming STFT on ``[B, 1920, 2]`` -> ``[B, 4, 480, 4]`` float32."""
    # Concatenate previous 480 samples + incoming 1920 samples = 2400 samples -> 4 frames of 960 (hop 480)
    wav_cat = torch.cat([stft_buf, waveform.to(torch.float32)], dim=1)  # [B, 2400, 2]
    next_buf = wav_cat[:, -self.frame_step :, :]
    frames = wav_cat.unfold(dimension=1, size=self.frame_length, step=self.frame_step)  # [B, 4, 2, 960]
    frames = frames * self.stft_window.view(1, 1, 1, self.frame_length)
    spec_c = torch.fft.rfft(frames, n=self.fft_length, dim=-1)  # [B, 4, 2, 481] complex64
    spec_c = spec_c[..., :-1]  # keep_dc=True -> drop Nyquist bin -> [B, 4, 2, 480]
    # View as real/imag pairs -> [B, 4, 2, 480, 2] -> [B, 4, 480, 4]
    spec_ri = torch.view_as_real(spec_c).permute(0, 1, 3, 2, 4).reshape(waveform.shape[0], 4, 480, 4)
    return spec_ri, next_buf

  def embeddings_to_codes(self, emb: torch.Tensor, num_quantizers: int | None = None) -> torch.Tensor:
    """Quantizes ``[B, 1, 256]`` -> ``[B, 1, Q]`` int32 RVQ codes."""
    Q = num_quantizers or self.encoded_truncation_level
    residual = emb.to(torch.float32)
    codes = []
    for i in range(Q):
      cb = self.quantizer_embedding[i]  # [1024, 256]
      cb_sq = (cb * cb).sum(dim=-1)     # [1024]
      # ||r||^2 is constant across codebook entries so argmin(||r - c||^2) == argmin(||c||^2 - 2 r.c).
      dist = cb_sq - 2.0 * torch.matmul(residual, cb.t())
      c_i = torch.argmin(dist, dim=-1)  # [B, 1]
      q_i = F.embedding(c_i, cb)
      residual = residual - q_i
      codes.append(c_i.to(torch.int32))
    return torch.stack(codes, dim=-1)

  def encode_spec(
      self,
      spec: torch.Tensor,
      state: SpectroStreamEncoderState,
  ) -> tuple[torch.Tensor, SpectroStreamEncoderState]:
    """Encodes ``spec`` ``[B, 4, 480, 4]`` -> embedding ``[B, 1, 256]``."""
    B = spec.shape[0]
    spec_nchw = spec.permute(0, 3, 1, 2).contiguous()  # [B, 4, 4, 480]
    g0, g1 = spec_nchw.chunk(2, dim=1)
    x = torch.cat([g0, g1], dim=0)  # [2*B, 2, 4, 480]

    x, next_base_st = self.base_conv_first.step(x, state.base_conv_state)
    next_par_states = []
    next_delay_enc5 = state.delay_enc5
    for idx, (blk, st) in enumerate(zip(self.parallel_blocks, state.parallel_states)):
      if idx == 5:
        # sl.Delay(length=1) right before encoder_5 (time_stride=2)
        x_cat = torch.cat([state.delay_enc5, x], dim=2)
        x = x_cat[:, :, :-1, :]
        next_delay_enc5 = x_cat[:, :, -1:, :]
      x, nst = blk.step(x, st)
      next_par_states.append(nst)

    # Recombine stereo groups: [2*B, 256, 2, 5] -> [B, 512, 2, 5]
    x = torch.cat([x[:B], x[B:]], dim=1)
    # sl.Delay(length=1) right before encoder_6 (time_stride=2)
    x_cat6 = torch.cat([state.delay_enc6, x], dim=2)
    x = x_cat6[:, :, :-1, :]
    next_delay_enc6 = x_cat6[:, :, -1:, :]

    x, next_enc6_st = self.encoder_6.step(x, state.enc6_state)      # [B, 256, 1, 5]
    x, next_bn_st = self.bottleneck.step(x, state.bottleneck_state)  # [B, 256, 1, 5]

    # Flatten (F, C) in sequence_layers [B, T, F, C] order -> [B, 1280, 1, 1]
    x_tfc = x.permute(0, 2, 3, 1).contiguous().reshape(B, 1, 5 * 256)
    x_in = x_tfc.transpose(1, 2).unsqueeze(-1)  # [B, 1280, 1, 1]
    emb_nchw = self.output_convs(x_in)          # [B, 256, 1, 1]
    emb = emb_nchw.squeeze(-1).transpose(1, 2)  # [B, 1, 256]

    next_state = SpectroStreamEncoderState(
        stft_buf=state.stft_buf,
        base_conv_state=next_base_st,
        parallel_states=next_par_states,
        delay_enc5=next_delay_enc5,
        delay_enc6=next_delay_enc6,
        enc6_state=next_enc6_st,
        bottleneck_state=next_bn_st,
    )
    return emb, next_state

  def step(
      self,
      waveform: torch.Tensor,
      state: SpectroStreamEncoderState,
  ) -> tuple[torch.Tensor, SpectroStreamEncoderState]:
    """Encodes 1 frame of stereo audio ``[B, 1920, 2]`` -> ``[B, 1, 8]`` int32 RVQ codes."""
    spec, next_stft_buf = self._stft_step(waveform, state.stft_buf)  # [B, 4, 480, 4]
    emb, next_state = self.encode_spec(spec, state)
    next_state.stft_buf = next_stft_buf
    codes = self.embeddings_to_codes(emb)  # [B, 1, 8]
    return codes, next_state
