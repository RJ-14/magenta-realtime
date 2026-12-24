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

"""CUDA Graph capture and replay for zero-overhead 25 Hz streaming frames.

Each Magenta RealTime frame executes ~100+ small GPU kernels (temporal layers,
12 autoregressive depth-decoder steps, and SpectroStream 2D conv/iSTFT).
Capturing the entire 1-frame step into a single ``torch.cuda.CUDAGraph`` reduces
CPU launch overhead from ~8–15 ms/frame down to < 0.2 ms/frame on Windows/WDDM.
"""

from __future__ import annotations

import logging
from typing import Callable

import torch

from .depthformer import Depthformer, DepthformerState, convert_from_unique_codes
from .spectrostream import SpectroStreamDecoder, SpectroStreamState

logger = logging.getLogger(__name__)


class CUDAGraphFrameRunner:
  """Captures and replays a 1-frame Depthformer + SpectroStream step in a CUDA Graph.

  All inputs (conditioning tokens, temperature, top_k, Gumbel noise) are copied
  into fixed static GPU buffers before ``graph.replay()``. Streaming state is
  updated in-place inside the graph so no allocations occur per frame.
  """

  def __init__(
      self,
      depthformer: Depthformer,
      spectrostream: SpectroStreamDecoder,
      batch_size: int = 1,
      device: torch.device | str = "cuda",
      use_cuda_graph: bool = True,
      warmup_steps: int = 3,
  ):
    self.depthformer = depthformer
    self.spectrostream = spectrostream
    self.batch_size = batch_size
    self.device = torch.device(device)
    self.use_cuda_graph = use_cuda_graph and self.device.type == "cuda"
    if self.device.type == "cuda":
      torch.backends.cudnn.benchmark = True

    # Static input buffers
    num_in_ch = depthformer.config.input_num_channels
    num_q = depthformer.config.num_codebooks
    cb_size = depthformer.config.codebook_size

    self._cond_buf = torch.zeros(
        (batch_size, 1, num_in_ch), device=self.device, dtype=torch.int32
    )
    self._temp_buf = torch.full(
        (batch_size,), 1.1, device=self.device, dtype=torch.float32
    )
    self._topk_buf = torch.full(
        (batch_size,), 50, device=self.device, dtype=torch.int32
    )
    self._gumbel_buf = torch.zeros(
        (num_q, batch_size, 1, cb_size), device=self.device, dtype=torch.float32
    )

    # Static state buffers (mutated in-place per replay)
    self._df_state = depthformer.init_state(batch_size, self.device)
    self._ss_state = spectrostream.init_state(batch_size, self.device)

    # Static output buffers
    self._audio_out = torch.zeros(
        (batch_size, 1920, 2), device=self.device, dtype=torch.float32
    )
    self._tokens_out = torch.zeros(
        (batch_size, 1, num_q), device=self.device, dtype=torch.int32
    )

    self._last_controls: tuple[float, int] | None = None

    # Optional post-prefill state snapshot (restored on reset_state())
    self._prefilled_df_state: DepthformerState | None = None
    self._prefilled_ss_state: SpectroStreamState | None = None

    self._graph: torch.cuda.CUDAGraph | None = None
    if self.use_cuda_graph:
      self._capture(warmup_steps=warmup_steps)

  def _run_body(self) -> None:
    sampled, next_df = self.depthformer.step(
        self._cond_buf,
        self._df_state,
        temperature=self._temp_buf,
        top_k=self._topk_buf,
        gumbel_noise=self._gumbel_buf,
    )
    codes = convert_from_unique_codes(
        sampled,
        codebook_size=self.depthformer.config.codebook_size,
        num_reserved_tokens=self.depthformer.config.num_reserved_tokens,
    )
    num_active = self.depthformer.config.num_active_codebooks or self.depthformer.config.num_codebooks
    audio, next_ss = self.spectrostream.step(codes[:, :, :num_active], self._ss_state)

    self._df_state.copy_(next_df)
    self._ss_state.copy_(next_ss)
    self._audio_out.copy_(audio)
    self._tokens_out.copy_(sampled)

  def _capture(self, warmup_steps: int = 3) -> None:
    logger.info("Warming up and capturing CUDA Graph (%d warmup steps)...", warmup_steps)
    s = torch.cuda.Stream(device=self.device)
    s.wait_stream(torch.cuda.current_stream(self.device))
    with torch.cuda.stream(s):
      with torch.inference_mode():
        for _ in range(warmup_steps):
          self._run_body()
    torch.cuda.current_stream(self.device).wait_stream(s)
    torch.cuda.synchronize(self.device)

    # Reset state to clean initial state before capturing.
    self.reset_state()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
      with torch.inference_mode():
        self._run_body()
    torch.cuda.synchronize(self.device)
    self._graph = graph

    # Reset again so the captured run doesn't pollute initial state.
    self.reset_state()
    # cuDNN's benchmark mode tries algorithms with multi-GB workspaces on the first
    # run; hand that memory back instead of keeping it cached on an 8 GB card.
    torch.cuda.empty_cache()
    logger.info("CUDA Graph captured successfully.")

  @torch.inference_mode()
  def prefill_silence(
      self,
      conditioning_frame: torch.Tensor,
      num_frames: int = 100,
      temperature: float = 1.3,
      top_k: int = 40,
  ) -> None:
    """Fills the temporal KV cache with silent audio tokens (matching Mac prefill_silence).

    Checkpoints the resulting post-prefill state so subsequent ``reset_state()``
    calls restore it instantaneously without re-running prefill.
    """
    from magenta_rt.config import SILENT_SPECTROSTREAM_TOKENS

    self._prefilled_df_state = None
    self._prefilled_ss_state = None
    self.reset_state()

    num_q = self.depthformer.config.num_codebooks
    cb_size = self.depthformer.config.codebook_size
    n_res = self.depthformer.config.num_reserved_tokens
    forced = torch.tensor(
        [SILENT_SPECTROSTREAM_TOKENS[q] + n_res + q * cb_size for q in range(num_q)],
        device=self.device,
        dtype=torch.int32,
    ).view(1, num_q).expand(self.batch_size, num_q).contiguous()

    cond_dev = conditioning_frame.to(device=self.device, dtype=torch.int32)
    num_active = self.depthformer.config.num_active_codebooks or num_q
    for _ in range(num_frames):
      sampled, next_df = self.depthformer.step(
          cond_dev,
          self._df_state,
          temperature=temperature,
          top_k=top_k,
          forced_output=forced,
      )
      codes = convert_from_unique_codes(
          sampled, codebook_size=cb_size, num_reserved_tokens=n_res
      )
      _, next_ss = self.spectrostream.step(codes[:, :, :num_active], self._ss_state)
      self._df_state.copy_(next_df)
      self._ss_state.copy_(next_ss)

    self._prefilled_df_state = self._df_state.clone()
    self._prefilled_ss_state = self._ss_state.clone()
    logger.info("Silent prefill complete (%d frames).", num_frames)

  def reset_state(self) -> None:
    """Resets Depthformer + SpectroStream streaming state in-place."""
    if self._prefilled_df_state is not None and self._prefilled_ss_state is not None:
      self._df_state.copy_(self._prefilled_df_state)
      self._ss_state.copy_(self._prefilled_ss_state)
    else:
      fresh_df = self.depthformer.init_state(self.batch_size, self.device)
      fresh_ss = self.spectrostream.init_state(self.batch_size, self.device)
      self._df_state.copy_(fresh_df)
      self._ss_state.copy_(fresh_ss)

  @torch.inference_mode()
  def step(
      self,
      conditioning_tokens: torch.Tensor,
      temperature: float = 1.1,
      top_k: int = 50,
      gumbel_noise: torch.Tensor | None = None,
      copy_outputs: bool = True,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Executes one 40 ms streaming frame.

    Returns:
      ``(audio [B, 1920, 2] float32, tokens [B, 1, Q] int32)``. Both are the
      runner's static output buffers when ``copy_outputs`` is False; read them
      before the next call.
    """
    # Tensor.copy_ converts device and dtype itself; a separate .to() would add a
    # staging tensor and an extra GPU copy.
    self._cond_buf.copy_(conditioning_tokens)
    controls = (float(temperature), int(top_k))
    if controls != self._last_controls:
      self._temp_buf.fill_(controls[0])
      self._topk_buf.fill_(controls[1])
      self._last_controls = controls

    if gumbel_noise is not None:
      self._gumbel_buf.copy_(gumbel_noise)
    else:
      # Generate Gumbel(0, 1) noise in-place on GPU without allocating new tensors.
      self._gumbel_buf.uniform_(1e-6, 1.0 - 1e-6)
      self._gumbel_buf.log_().neg_().log_().neg_()

    if self._graph is not None:
      self._graph.replay()
    else:
      self._run_body()

    if not copy_outputs:
      return self._audio_out, self._tokens_out
    return self._audio_out.clone(), self._tokens_out.clone()


class CUDAGraphA2AFrameRunner(CUDAGraphFrameRunner):
  """Fuses MRT3 SpectroStreamEncoder + Depthformer + SpectroStreamDecoder in ONE CUDA Graph.

  Eliminates both eager Python kernel launch overhead (~20 ms on WDDM) for the
  encoder and the GPU->CPU->GPU sync between encoder RVQ codes and Depthformer.
  """

  def __init__(
      self,
      audio_encoder,
      depthformer: Depthformer,
      spectrostream: SpectroStreamDecoder,
      audio_slice_start: int,
      audio_slice_end: int,
      audio_token_offset: int,
      batch_size: int = 1,
      device: torch.device | str = "cuda",
      use_cuda_graph: bool = True,
      warmup_steps: int = 3,
  ):
    self.audio_encoder = audio_encoder
    self._audio_slice_start = int(audio_slice_start)
    self._audio_slice_end = int(audio_slice_end)
    self._audio_token_offset = int(audio_token_offset)
    dev = torch.device(device)
    self._audio_in_buf = torch.zeros(
        (batch_size, 1920, 2), device=dev, dtype=torch.float32
    )
    self._enc_state = audio_encoder.init_state(batch_size, dev)
    super().__init__(
        depthformer=depthformer,
        spectrostream=spectrostream,
        batch_size=batch_size,
        device=device,
        use_cuda_graph=use_cuda_graph,
        warmup_steps=warmup_steps,
    )

  def _run_body(self) -> None:
    in_codes, next_enc = self.audio_encoder.step(self._audio_in_buf, self._enc_state)
    self._enc_state.copy_(next_enc)
    # Splice encoded audio tokens directly into conditioning buffer on GPU (zero CPU sync).
    self._cond_buf[
        :, :, self._audio_slice_start : self._audio_slice_end
    ].copy_(in_codes + self._audio_token_offset)
    super()._run_body()

  def reset_state(self) -> None:
    super().reset_state()
    fresh_enc = self.audio_encoder.init_state(self.batch_size, self.device)
    self._enc_state.copy_(fresh_enc)

  @torch.inference_mode()
  def step_a2a(
      self,
      input_waveform: torch.Tensor,
      conditioning_tokens: torch.Tensor,
      temperature: float = 1.0,
      top_k: int = 30,
      gumbel_noise: torch.Tensor | None = None,
      copy_outputs: bool = True,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Executes one fused 40 ms MRT3 frame (Encode + Depthformer + Decode)."""
    self._audio_in_buf.copy_(input_waveform)
    return self.step(
        conditioning_tokens,
        temperature=temperature,
        top_k=top_k,
        gumbel_noise=gumbel_noise,
        copy_outputs=copy_outputs,
    )
