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

"""Export a quantized Magenta RealTime PyTorch/CUDA model to TorchScript (.pt).

The exported `.pt` archive embeds all quantized W4A32/W8A32 weights, fused
`torch.ops.magentart.*` CUDA ops, and static streaming state buffers (`state_*`)
so `MagentaRTWindows.exe` (Phase B C++20/LibTorch) can load and replay it inside
a C++ CUDA Graph with zero Python runtime dependency.

Usage on Windows (after installing core/cuda):
    python magenta_rt/torch/export_libtorch.py ^
        --model mrt2_small ^
        --checkpoint downloads/checkpoints/mrt2_small.safetensors ^
        --bits 4 ^
        --output exports/mrt2_small_w4a32.pt

    python magenta_rt/torch/export_libtorch.py ^
        --model mrt2_base ^
        --checkpoint downloads/checkpoints/mrt2_base.safetensors ^
        --bits 4 --group-size 64 --active-codebooks 8 ^
        --output exports/mrt2_base_w4a32_q8.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
  sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn

from magenta_rt.torch.depthformer import (
    DepthformerState,
    convert_from_unique_codes,
)
from magenta_rt.torch.load_weights import load_checkpoint_weights
from magenta_rt.torch.quantize import quantize_model
from magenta_rt.torch.spectrostream import SpectroStreamState
from magenta_rt.torch.system import MagentaRTTorchSampler
from magenta_rt.torch.transformer import KVCache


class StatefulExportWrapper(nn.Module):
  """Wraps Depthformer + SpectroStream with registered ``state_*`` buffers.

  Signature of ``forward``:
    - ``cond_tokens``: ``[1, 1, C_in]`` int32
    - ``temperature``: ``[1]`` float32
    - ``top_k``:       ``[1]`` int32
    - ``gumbel_noise``: ``[Q, 1, 1, 1024]`` float32
  Returns:
    - ``audio``: ``[1, 1920, 2]`` float32 stereo @ 48 kHz
  """

  def __init__(self, sampler: MagentaRTTorchSampler, device: torch.device):
    super().__init__()
    self.depthformer = sampler.depthformer
    self.spectrostream = sampler.spectrostream
    self.codebook_size = sampler.config.codebook_size
    self.num_reserved_tokens = sampler.config.num_reserved_tokens

    df_st = self.depthformer.init_state(1, device)
    ss_st = self.spectrostream.init_state(1, device)

    # Register all Depthformer state tensors as named buffers (prefix "state_")
    self._enc_cache_names: list[tuple[str, str | None]] = []
    for i, (sa, ca) in enumerate(df_st.encoder_caches):
      self._register_kv(f"state_enc_{i}_sa", sa)
      ca_prefix = None
      if ca is not None:
        ca_prefix = f"state_enc_{i}_ca"
        self._register_kv(ca_prefix, ca)
      self._enc_cache_names.append((f"state_enc_{i}_sa", ca_prefix))

    self._temp_cache_names: list[tuple[str, str | None]] = []
    for i, (sa, ca) in enumerate(df_st.temporal_caches):
      self._register_kv(f"state_temp_{i}_sa", sa)
      ca_prefix = None
      if ca is not None:
        ca_prefix = f"state_temp_{i}_ca"
        self._register_kv(ca_prefix, ca)
      self._temp_cache_names.append((f"state_temp_{i}_sa", ca_prefix))

    self.register_buffer("state_df_prev_frame", df_st.previous_frame)
    self.register_buffer("state_df_step_index", df_st.step_index)

    # Register all SpectroStream state tensors as named buffers
    self._register_opt("state_ss_ru_0", ss_st.input_ru_state[0])
    self._register_opt("state_ss_ru_1", ss_st.input_ru_state[1])
    self._register_opt("state_ss_dec0_0", ss_st.dec0_state[0])
    self._register_opt("state_ss_dec0_1", ss_st.dec0_state[1])
    self._num_par_blocks = len(ss_st.parallel_block_states)
    for i, (s0, s1) in enumerate(ss_st.parallel_block_states):
      self._register_opt(f"state_ss_par_{i}_0", s0)
      self._register_opt(f"state_ss_par_{i}_1", s1)
    self._register_opt("state_ss_out_conv", ss_st.output_conv_state)
    self.register_buffer("state_ss_lookahead_countdown", ss_st.lookahead_countdown)
    self.register_buffer("state_ss_istft_ola", ss_st.istft_ola_buf)

  def _register_kv(self, prefix: str, kv: KVCache) -> None:
    self.register_buffer(f"{prefix}_k", kv.k)
    self.register_buffer(f"{prefix}_v", kv.v)
    self.register_buffer(f"{prefix}_mask", kv.mask)
    self.register_buffer(f"{prefix}_pos", kv.pos)

  def _get_kv(self, prefix: str) -> KVCache:
    return KVCache(
        k=getattr(self, f"{prefix}_k"),
        v=getattr(self, f"{prefix}_v"),
        mask=getattr(self, f"{prefix}_mask"),
        pos=getattr(self, f"{prefix}_pos"),
    )

  def _register_opt(self, name: str, t: torch.Tensor | None) -> None:
    if t is not None:
      self.register_buffer(name, t)
    else:
      setattr(self, name, None)

  def _copy_opt(self, name: str, t: torch.Tensor | None) -> None:
    dst = getattr(self, name)
    if dst is not None and t is not None:
      dst.copy_(t)

  def _build_states(self) -> tuple[DepthformerState, SpectroStreamState]:
    enc_caches = [
        (self._get_kv(sa), None if ca is None else self._get_kv(ca))
        for sa, ca in self._enc_cache_names
    ]
    temp_caches = [
        (self._get_kv(sa), None if ca is None else self._get_kv(ca))
        for sa, ca in self._temp_cache_names
    ]
    df_st = DepthformerState(
        encoder_caches=enc_caches,
        temporal_caches=temp_caches,
        previous_frame=self.state_df_prev_frame,
        step_index=self.state_df_step_index,
    )
    par_states = [
        (getattr(self, f"state_ss_par_{i}_0"), getattr(self, f"state_ss_par_{i}_1"))
        for i in range(self._num_par_blocks)
    ]
    ss_st = SpectroStreamState(
        input_ru_state=(self.state_ss_ru_0, self.state_ss_ru_1),
        dec0_state=(self.state_ss_dec0_0, self.state_ss_dec0_1),
        parallel_block_states=par_states,
        output_conv_state=self.state_ss_out_conv,
        lookahead_countdown=self.state_ss_lookahead_countdown,
        istft_ola_buf=self.state_ss_istft_ola,
    )
    return df_st, ss_st

  def forward(
      self,
      cond_tokens: torch.Tensor,
      temperature: torch.Tensor,
      top_k: torch.Tensor,
      gumbel_noise: torch.Tensor,
  ) -> torch.Tensor:
    df_st, ss_st = self._build_states()
    sampled, next_df = self.depthformer.step(
        cond_tokens,
        df_st,
        temperature=temperature,
        top_k=top_k,
        gumbel_noise=gumbel_noise,
    )
    codes = convert_from_unique_codes(
        sampled,
        codebook_size=self.codebook_size,
        num_reserved_tokens=self.num_reserved_tokens,
    )
    num_active = self.depthformer.config.num_active_codebooks or self.depthformer.config.num_codebooks
    audio, next_ss = self.spectrostream.step(codes[:, :, :num_active], ss_st)

    # Update non-KV buffers in-place (KV caches are already updated in-place).
    self.state_df_prev_frame.copy_(next_df.previous_frame)
    self.state_df_step_index.copy_(next_df.step_index)
    self._copy_opt("state_ss_ru_0", next_ss.input_ru_state[0])
    self._copy_opt("state_ss_ru_1", next_ss.input_ru_state[1])
    self._copy_opt("state_ss_dec0_0", next_ss.dec0_state[0])
    self._copy_opt("state_ss_dec0_1", next_ss.dec0_state[1])
    for i, (s0, s1) in enumerate(next_ss.parallel_block_states):
      self._copy_opt(f"state_ss_par_{i}_0", s0)
      self._copy_opt(f"state_ss_par_{i}_1", s1)
    self._copy_opt("state_ss_out_conv", next_ss.output_conv_state)
    self.state_ss_lookahead_countdown.copy_(next_ss.lookahead_countdown)
    self.state_ss_istft_ola.copy_(next_ss.istft_ola_buf)
    return audio


class StatefulA2AExportWrapper(StatefulExportWrapper):
  """Wraps MRT3 SpectroStreamEncoder + Depthformer + SpectroStreamDecoder in one TorchScript module.

  Signature of ``forward``:
    - ``input_waveform``: ``[1, 1920, 2]`` float32 stereo @ 48 kHz
    - ``cond_tokens``:    ``[1, 1, 24]`` int32 (audio slice [12:20] overwritten on GPU)
    - ``temperature``:    ``[1]`` float32
    - ``top_k``:          ``[1]`` int32
    - ``gumbel_noise``:   ``[Q, 1, 1, 1024]`` float32
  Returns:
    - ``audio``: ``[1, 1920, 2]`` float32 stereo @ 48 kHz
  """

  def __init__(
      self,
      sampler: MagentaRTTorchSampler,
      audio_encoder,
      device: torch.device,
  ):
    super().__init__(sampler, device)
    self.audio_encoder = audio_encoder

    from magenta_rt.config import INPUT_SPECTROSTREAM
    self._audio_start = 12
    self._audio_end = 20
    self._audio_offset = 7
    cursor = 0
    for cfg in sampler.config.input_configs:
      n = cfg.rvq_truncation_level
      if cfg.key == INPUT_SPECTROSTREAM.key:
        self._audio_start = cursor
        self._audio_end = cursor + n
        self._audio_offset = cfg.token_offset
        break
      cursor += n

    enc_st = self.audio_encoder.init_state(1, device)
    self.register_buffer("state_enc_stft_buf", enc_st.stft_buf)
    self._reg_opt("state_enc_base", enc_st.base_conv_state)
    self._num_enc_par = len(enc_st.parallel_states)
    for i, (s0, s1) in enumerate(enc_st.parallel_states):
      self._reg_opt(f"state_enc_par_{i}_0", s0)
      self._reg_opt(f"state_enc_par_{i}_1", s1)
    self.register_buffer("state_enc_delay5", enc_st.delay_enc5)
    self.register_buffer("state_enc_delay6", enc_st.delay_enc6)
    self._reg_opt("state_enc_6_0", enc_st.enc6_state[0])
    self._reg_opt("state_enc_6_1", enc_st.enc6_state[1])
    self._reg_opt("state_enc_bn_0", enc_st.bottleneck_state[0])
    self._reg_opt("state_enc_bn_1", enc_st.bottleneck_state[1])

  def _build_enc_state(self):
    from magenta_rt.torch.spectrostream import SpectroStreamEncoderState

    par = [
        (self._get_opt(f"state_enc_par_{i}_0"), self._get_opt(f"state_enc_par_{i}_1"))
        for i in range(self._num_enc_par)
    ]
    return SpectroStreamEncoderState(
        stft_buf=self.state_enc_stft_buf,
        base_conv_state=self._get_opt("state_enc_base"),
        parallel_states=par,
        delay_enc5=self.state_enc_delay5,
        delay_enc6=self.state_enc_delay6,
        enc6_state=(self._get_opt("state_enc_6_0"), self._get_opt("state_enc_6_1")),
        bottleneck_state=(self._get_opt("state_enc_bn_0"), self._get_opt("state_enc_bn_1")),
    )

  def forward(
      self,
      input_waveform: torch.Tensor,
      cond_tokens: torch.Tensor,
      temperature: torch.Tensor,
      top_k: torch.Tensor,
      gumbel_noise: torch.Tensor,
  ) -> torch.Tensor:
    enc_st = self._build_enc_state()
    in_codes, next_enc = self.audio_encoder.step(input_waveform, enc_st)

    self.state_enc_stft_buf.copy_(next_enc.stft_buf)
    self._copy_opt("state_enc_base", next_enc.base_conv_state)
    for i, (s0, s1) in enumerate(next_enc.parallel_states):
      self._copy_opt(f"state_enc_par_{i}_0", s0)
      self._copy_opt(f"state_enc_par_{i}_1", s1)
    self.state_enc_delay5.copy_(next_enc.delay_enc5)
    self.state_enc_delay6.copy_(next_enc.delay_enc6)
    self._copy_opt("state_enc_6_0", next_enc.enc6_state[0])
    self._copy_opt("state_enc_6_1", next_enc.enc6_state[1])
    self._copy_opt("state_enc_bn_0", next_enc.bottleneck_state[0])
    self._copy_opt("state_enc_bn_1", next_enc.bottleneck_state[1])

    in_tokens = in_codes + self._audio_offset
    full_cond = torch.cat(
        [
            cond_tokens[:, :, : self._audio_start],
            in_tokens,
            cond_tokens[:, :, self._audio_end :],
        ],
        dim=2,
    )
    return super().forward(full_cond, temperature, top_k, gumbel_noise)


def export_torchscript(
    model_name: str,
    output_path: str | Path,
    checkpoint_path: str | Path | None = None,
    encoder_checkpoint_path: str | Path | None = None,
    bits: int | None = 4,
    group_size: int | None = None,
    active_codebooks: int | None = None,
    device_str: str | None = None,
) -> Path:
  """Exports a quantized Magenta RealTime model (MRT2 or MRT3) to TorchScript ``.pt``."""
  device = torch.device(
      device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
  )
  sampler = MagentaRTTorchSampler(
      model_name, num_active_codebooks=active_codebooks
  ).eval()

  if checkpoint_path is not None:
    load_checkpoint_weights(sampler.depthformer, sampler.spectrostream, checkpoint_path)

  sampler.to(device)
  if bits is not None:
    quantize_model(sampler.depthformer, bits=bits, group_size=group_size)

  num_in_ch = sampler.config.input_num_channels
  num_q = sampler.config.num_codebooks
  cb_size = sampler.config.codebook_size

  example_cond = torch.zeros((1, 1, num_in_ch), device=device, dtype=torch.int32)
  example_temp = torch.tensor([1.1], device=device, dtype=torch.float32)
  example_topk = torch.tensor([50], device=device, dtype=torch.int32)
  example_gumbel = torch.zeros((num_q, 1, 1, cb_size), device=device, dtype=torch.float32)

  if model_name == "mrt3_base":
    from magenta_rt.torch.load_weights import load_spectrostream_encoder_weights
    from magenta_rt.torch.spectrostream import SpectroStreamEncoder

    audio_encoder = SpectroStreamEncoder(encoded_truncation_level=8).eval()
    with torch.no_grad():
      audio_encoder.quantizer_embedding.copy_(
          sampler.spectrostream.quantizer_embedding.detach().cpu()
      )
    if encoder_checkpoint_path is not None:
      load_spectrostream_encoder_weights(audio_encoder, encoder_checkpoint_path)
    audio_encoder.to(device)
    wrapper = StatefulA2AExportWrapper(sampler, audio_encoder, device).eval()
    example_wav = torch.zeros((1, 1920, 2), device=device, dtype=torch.float32)
    trace_inputs = (example_wav, example_cond, example_temp, example_topk, example_gumbel)
  else:
    wrapper = StatefulExportWrapper(sampler, device).eval()
    trace_inputs = (example_cond, example_temp, example_topk, example_gumbel)

  with torch.inference_mode():
    traced = torch.jit.trace(
        wrapper,
        trace_inputs,
        check_trace=False,
    )
    # Reset all state_* buffers back to clean initial state before saving.
    # (sos_id == 0 for Depthformer, so only state_ss_lookahead_countdown starts at 1.)
    for name, buf in traced.named_buffers():
      if name == "state_ss_lookahead_countdown":
        buf.fill_(1)
      elif name.startswith("state_"):
        buf.zero_()

    # Bake 100-frame silent prefill into the exported MRT2 state_* buffers when
    # exporting a real checkpoint so MagentaRTWindows.exe starts cleanly with
    # zero extra startup time (matching Mac's prefill_silence).
    if checkpoint_path is not None and model_name not in ("mrt2_tiny", "mrt3_base"):
      from magenta_rt.config import SILENT_SPECTROSTREAM_TOKENS
      from magenta_rt.torch.system import MUSICCOCA_RVQ_LEVELS, build_mrt2_conditioning_frame

      print(f"Baking 100-frame silent prefill into {output_path}...")
      c_sil = build_mrt2_conditioning_frame(
          sampler.config.input_configs,
          musiccoca_tokens=[-1] * MUSICCOCA_RVQ_LEVELS,
          cfg_musiccoca=3.0,
          cfg_notes=0.1,
          cfg_drums=1.0,
      )
      cond_sil = torch.from_numpy(c_sil.reshape(1, 1, -1)).to(device=device, dtype=torch.int32)
      n_res = sampler.config.num_reserved_tokens
      forced = torch.tensor(
          [SILENT_SPECTROSTREAM_TOKENS[q] + n_res + q * cb_size for q in range(num_q)],
          device=device,
          dtype=torch.int32,
      ).view(1, num_q)
      df_st, ss_st = sampler.init_state(1, device)
      for _ in range(100):
        _, _, (df_st, ss_st) = sampler.step(
            cond_sil,
            (df_st, ss_st),
            temperature=1.3,
            top_k=40,
            forced_output=forced,
        )

      prefill_map: dict[str, torch.Tensor] = {
          "state_df_prev_frame": df_st.previous_frame,
          "state_df_step_index": df_st.step_index,
          "state_ss_lookahead_countdown": ss_st.lookahead_countdown,
          "state_ss_istft_ola": ss_st.istft_ola_buf,
      }
      for i, (sa, ca) in enumerate(df_st.encoder_caches):
        prefill_map[f"state_enc_{i}_sa_k"] = sa.k
        prefill_map[f"state_enc_{i}_sa_v"] = sa.v
        prefill_map[f"state_enc_{i}_sa_mask"] = sa.mask
        prefill_map[f"state_enc_{i}_sa_pos"] = sa.pos
        if ca is not None:
          prefill_map[f"state_enc_{i}_ca_k"] = ca.k
          prefill_map[f"state_enc_{i}_ca_v"] = ca.v
          prefill_map[f"state_enc_{i}_ca_mask"] = ca.mask
          prefill_map[f"state_enc_{i}_ca_pos"] = ca.pos
      for i, (sa, ca) in enumerate(df_st.temporal_caches):
        prefill_map[f"state_temp_{i}_sa_k"] = sa.k
        prefill_map[f"state_temp_{i}_sa_v"] = sa.v
        prefill_map[f"state_temp_{i}_sa_mask"] = sa.mask
        prefill_map[f"state_temp_{i}_sa_pos"] = sa.pos
        if ca is not None:
          prefill_map[f"state_temp_{i}_ca_k"] = ca.k
          prefill_map[f"state_temp_{i}_ca_v"] = ca.v
          prefill_map[f"state_temp_{i}_ca_mask"] = ca.mask
          prefill_map[f"state_temp_{i}_ca_pos"] = ca.pos
      if ss_st.input_ru_state[0] is not None:
        prefill_map["state_ss_ru_0"] = ss_st.input_ru_state[0]
      if ss_st.input_ru_state[1] is not None:
        prefill_map["state_ss_ru_1"] = ss_st.input_ru_state[1]
      if ss_st.dec0_state[0] is not None:
        prefill_map["state_ss_dec0_0"] = ss_st.dec0_state[0]
      if ss_st.dec0_state[1] is not None:
        prefill_map["state_ss_dec0_1"] = ss_st.dec0_state[1]
      for i, (s0, s1) in enumerate(ss_st.parallel_block_states):
        if s0 is not None:
          prefill_map[f"state_ss_par_{i}_0"] = s0
        if s1 is not None:
          prefill_map[f"state_ss_par_{i}_1"] = s1
      if ss_st.output_conv_state is not None:
        prefill_map["state_ss_out_conv"] = ss_st.output_conv_state

      for name, buf in traced.named_buffers():
        if name in prefill_map:
          buf.copy_(prefill_map[name])

  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  traced.save(str(out))
  size_mb = out.stat().st_size / (1024 * 1024)
  print(f"Exported TorchScript model -> {out} ({size_mb:.1f} MB, device={device})")
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description="Export Magenta RealTime (MRT2/MRT3) to TorchScript (.pt) for Phase B C++ host")
  parser.add_argument("--model", default="mrt2_small", choices=["mrt2_tiny", "mrt2_small", "mrt2_base", "mrt3_base"])
  parser.add_argument("--checkpoint", type=str, default=None)
  parser.add_argument("--encoder-checkpoint", type=str, default=None, help="Path to spectrostream encoder.safetensors (for mrt3_base)")
  parser.add_argument("--bits", type=int, default=4, choices=[0, 4, 8])
  parser.add_argument("--group-size", type=int, default=None)
  parser.add_argument("--active-codebooks", type=int, default=None)
  parser.add_argument("--device", type=str, default=None)
  parser.add_argument("--output", type=str, required=True)
  args = parser.parse_args()

  export_torchscript(
      model_name=args.model,
      output_path=args.output,
      checkpoint_path=args.checkpoint,
      encoder_checkpoint_path=args.encoder_checkpoint,
      bits=None if args.bits == 0 else args.bits,
      group_size=args.group_size,
      active_codebooks=args.active_codebooks,
      device_str=args.device,
  )


if __name__ == "__main__":
  main()
