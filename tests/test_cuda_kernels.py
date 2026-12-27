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

"""Checks the CUDA kernels in core/cuda against the plain PyTorch code path.

The kernel sources are compiled for the CPU with a small CUDA simulator, so this
needs g++ but no GPU. On a machine with the compiled ``magenta_rt_cuda`` extension
the end-to-end comparison also runs on the real GPU.
"""

from __future__ import annotations

import ctypes
import dataclasses
import pathlib
import shutil
import subprocess

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from magenta_rt.torch import cuda_ops
from magenta_rt.torch.depthformer import Depthformer, get_depthformer_config
from magenta_rt.torch.quantize import QuantizedLinear, quantize_model
from magenta_rt.torch.transformer import RMSNorm, StreamingAttentionResidual

_CUDA_DIR = pathlib.Path(__file__).resolve().parents[1] / "core" / "cuda"


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
  if t is None:
    return ctypes.c_void_p(None)
  assert t.is_contiguous()
  return ctypes.c_void_p(t.data_ptr())


class SimulatedOps:
  """Same interface as ``torch.ops.magentart``, running on the simulator."""

  def __init__(self, lib: ctypes.CDLL):
    self.lib = lib
    self.calls: dict[str, int] = {}

  def _linear(self, bits, x, qw, sc, zr, bias, group_size, activation):
    x = x.contiguous()
    out = torch.full((*x.shape[:-1], qw.shape[0]), float("nan"))
    k = x.shape[-1]
    self.lib.sim_gemv(
        bits, _ptr(x), _ptr(qw), _ptr(sc), _ptr(zr), _ptr(bias), _ptr(out),
        x.numel() // k, qw.shape[0], k, group_size, activation,
    )
    return out

  def w4a32_linear(self, x, qw, sc, zr, bias, group_size):
    return self._linear(4, x, qw, sc, zr, bias, group_size, 0)

  def w8a32_linear(self, x, qw, sc, zr, bias, group_size):
    return self._linear(8, x, qw, sc, zr, bias, group_size, 0)

  def quantized_linear_gelu(self, x, qw, sc, zr, bias, group_size, bits):
    return self._linear(bits, x, qw, sc, zr, bias, group_size, 1)

  def rmsnorm(self, x, scale, eps):
    return self.rmsnorm_add(x, scale, None, eps)

  def rmsnorm_add(self, x, scale, residual, eps):
    x = x.contiguous()
    out = torch.full_like(x, float("nan"))
    d = x.shape[-1]
    self.lib.sim_rmsnorm(
        _ptr(x), _ptr(scale), _ptr(residual), _ptr(out), x.numel() // d, d, ctypes.c_float(eps)
    )
    return out

  def attention_step(
      self, q, k, v, k_cache, v_cache, mask, pos, q_scale, sink_k, sink_v,
      sink_scalars, inv_freq, dad_rate, dad_alpha, static_pos,
  ):
    self.calls["attention"] = self.calls.get("attention", 0) + 1
    b, h, c, d = k_cache.shape
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    ctx = torch.full((b, 1, h * d), float("nan"))
    self.lib.sim_attention(
        _ptr(q), _ptr(k), _ptr(v), _ptr(k_cache), _ptr(v_cache), _ptr(mask), _ptr(pos),
        _ptr(q_scale), _ptr(sink_k), _ptr(sink_v), _ptr(sink_scalars), _ptr(inv_freq), _ptr(ctx),
        b, h, c, d, 0 if sink_k is None else sink_k.shape[0],
        ctypes.c_float(dad_rate), ctypes.c_float(dad_alpha), static_pos,
    )
    return ctx

  def sample_topk(self, logits, gumbel, temperature, top_k, soft_cap, min_valid):
    self.calls["sample"] = self.calls.get("sample", 0) + 1
    b, v = logits.shape[0], logits.shape[-1]
    logits, gumbel = logits.contiguous(), gumbel.contiguous()
    temperature, top_k = temperature.contiguous(), top_k.contiguous()
    out = torch.full((b, 1), -1, dtype=torch.int32)
    self.lib.sim_sample(
        _ptr(logits), _ptr(gumbel), _ptr(temperature), _ptr(top_k), _ptr(out),
        b, v, ctypes.c_float(soft_cap), min_valid,
    )
    return out


@pytest.fixture(scope="module")
def sim_lib(tmp_path_factory) -> ctypes.CDLL:
  if shutil.which("g++") is None:
    pytest.skip("g++ is needed to build the CUDA kernel simulator")
  out = tmp_path_factory.mktemp("cuda_sim") / "sim.so"
  subprocess.run(
      ["g++", "-std=c++17", "-O2", "-fPIC", "-shared", "-DMAGENTART_HOST_SIM",
       "-U_FORTIFY_SOURCE", f"-I{_CUDA_DIR / 'tests'}", f"-I{_CUDA_DIR}",
       str(_CUDA_DIR / "tests" / "host_sim_ops.cpp"), "-o", str(out)],
      check=True,
  )
  return ctypes.CDLL(str(out))


@pytest.fixture
def sim(sim_lib) -> SimulatedOps:
  return SimulatedOps(sim_lib)


def _use(monkeypatch, ops):
  monkeypatch.setattr(cuda_ops, "fused_ops", lambda x: ops)
  monkeypatch.setattr(cuda_ops, "basic_ops", lambda x: ops)


@pytest.mark.parametrize(
    "bits,group_size", [(4, 8), (4, 32), (4, 64), (4, 256), (8, 4), (8, 32), (8, 64), (8, 128)]
)
@pytest.mark.parametrize("rows,batch,bias", [(1, 1, False), (37, 2, True), (130, 3, True)])
def test_quantized_linear_kernel(sim, monkeypatch, bits, group_size, rows, batch, bias):
  torch.manual_seed(rows)
  linear = nn.Linear(768, rows, bias=bias)
  layer = QuantizedLinear.from_linear(linear, bits=bits, group_size=group_size)
  x = torch.randn(batch, 1, 768)
  _use(monkeypatch, None)
  ref, ref_gelu = layer(x), layer.forward_gelu(x)
  _use(monkeypatch, sim)
  torch.testing.assert_close(layer(x), ref, atol=2e-5, rtol=1e-5)
  torch.testing.assert_close(layer.forward_gelu(x), ref_gelu, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("dim", [8, 100, 768, 3072])
def test_rmsnorm_kernel(sim, monkeypatch, dim):
  torch.manual_seed(dim)
  norm = RMSNorm(dim)
  norm.scale.data = torch.randn(dim)
  x, residual = torch.randn(2, 1, dim) * 5, torch.randn(2, 1, dim)
  _use(monkeypatch, None)
  ref, ref_add = norm(x), norm.forward_add(x, residual)
  _use(monkeypatch, sim)
  torch.testing.assert_close(norm(x), ref, atol=1e-5, rtol=1e-5)
  torch.testing.assert_close(norm.forward_add(x, residual), ref_add, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(num_sink_embeddings=1),
        dict(num_sink_embeddings=3, per_dim_scale=False),
        dict(use_sink_scalars=True, use_rope=True),
        dict(use_sink_scalars=True, use_rope=True, distance_aware_dropout_rate=0.999,
             distance_aware_dropout_alpha=0.9),
        dict(is_cross_attention=True, kv_input_dim=48, num_sink_embeddings=1),
    ],
    ids=["plain", "sink", "sinks3", "scalar_rope", "scalar_rope_dropout", "cross"],
)
@torch.no_grad()
def test_attention_kernel_matches_pytorch(sim, monkeypatch, options):
  """Runs past the horizon twice so the ring buffer wraps."""
  torch.manual_seed(1)
  attn = StreamingAttentionResidual(
      model_dim=64, num_heads=3, dim_per_head=40, max_past_horizon=9, **options
  )
  for name, p in attn.named_parameters():
    if "sink" in name or "per_dim" in name:
      p.data = torch.randn_like(p)
  attn.finalize_for_inference()
  cpu = torch.device("cpu")
  ref_cache, sim_cache = attn.init_cache(2, cpu), attn.init_cache(2, cpu)
  for _ in range(24):
    x = torch.randn(2, 1, 64)
    source = torch.randn(2, 1, 48) if attn.is_cross_attention else None
    _use(monkeypatch, None)
    ref, _ = attn.step(x, ref_cache, source=source)
    _use(monkeypatch, sim)
    out, _ = attn.step(x, sim_cache, source=source)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=1e-4)
    for field in dataclasses.fields(ref_cache):
      torch.testing.assert_close(
          getattr(sim_cache, field.name), getattr(ref_cache, field.name), atol=1e-5, rtol=1e-4
      )
  assert sim.calls["attention"] == 24


@torch.no_grad()
def test_rope_stays_accurate_after_hours(sim, monkeypatch):
  attn = StreamingAttentionResidual(
      model_dim=32, num_heads=2, dim_per_head=16, max_past_horizon=4, use_rope=True
  )
  attn.finalize_for_inference()
  _use(monkeypatch, sim)
  cache = attn.init_cache(1, torch.device("cpu"))
  cache.pos.fill_(1_000_003)  # 11 hours at 25 Hz
  x = torch.randn(1, 1, 32)
  _, k, _ = attn._project(attn.pre_norm(x), attn.pre_norm(x))
  k = k.view(2, 16).double()
  attn.step(x, cache)
  angle = 1_000_003 * attn.rope_inv_freq
  expected = torch.cat(
      [k[:, :8] * angle.cos() - k[:, 8:] * angle.sin(),
       k[:, 8:] * angle.cos() + k[:, :8] * angle.sin()], dim=-1)
  torch.testing.assert_close(
      cache.k[0, :, 1_000_003 % 5].double(), expected, atol=1e-5, rtol=1e-5
  )


@pytest.mark.parametrize("vocab", [5, 256, 1000, 1024])
@pytest.mark.parametrize("cap", [None, 30.0])
@pytest.mark.parametrize("ties", [False, True])
def test_sampling_kernel_matches_sort(sim, monkeypatch, vocab, cap, ties):
  model = Depthformer(dataclasses.replace(get_depthformer_config("mrt2_tiny"), soft_cap_logits=cap))
  gen = torch.Generator().manual_seed(vocab)
  for k in (0, 1, 2, 50, vocab - 1, vocab, vocab + 10):
    logits = torch.randn(3, 1, vocab, generator=gen) * 20
    if ties:
      logits = logits.div(10).round()  # many equal values, including -0.0
    noise = -torch.log(-torch.log(torch.rand(3, 1, vocab, generator=gen).clamp(1e-6, 1 - 1e-6)))
    temp, top_k = torch.tensor([0.0, 1.1, 3.0]), torch.full((3,), k, dtype=torch.int32)
    _use(monkeypatch, None)
    ref = model._sample_window_logits(logits, 7, temp, top_k, noise)
    _use(monkeypatch, sim)
    out = model._sample_window_logits(logits, 7, temp, top_k, noise)
    # At temperature 0 with tied maxima any maximal index is right.
    picked = logits.gather(-1, (out - 7).long().unsqueeze(-1)).flatten()
    expect = logits.gather(-1, (ref - 7).long().unsqueeze(-1)).flatten()
    assert picked[0] == expect[0]
    torch.testing.assert_close(out[1:], ref[1:])


def _run_model(model, frames, device="cpu", seed=3):
  gen = torch.Generator().manual_seed(seed)
  cfg = model.config
  state = model.init_state(2, torch.device(device))
  tokens = []
  channels = model.encoder.regular_embedder.num_channels + model.encoder.mulan_channels \
      if model.encoder.use_branched else model.encoder.encoder_embedding.num_channels
  for _ in range(frames):
    cond = torch.randint(0, 2, (2, 1, channels), generator=gen, dtype=torch.int32).to(device)
    u = torch.rand(cfg.num_codebooks, 2, 1, cfg.codebook_size, generator=gen).clamp(1e-6, 1 - 1e-6)
    frame, state = model.step(cond, state, 1.1, 50, gumbel_noise=-torch.log(-torch.log(u)).to(device))
    tokens.append(frame.cpu())
  return torch.cat(tokens, dim=1)


def _tiny_model(name: str, bits: int) -> Depthformer:
  torch.manual_seed(5)
  config = get_depthformer_config(name)
  if name == "mrt3_base":  # same architecture options, toy sizes
    shrink = lambda s: dataclasses.replace(
        s, num_layers=1, model_dims=32, hidden_dims=64, num_heads=2, dim_per_head=16)
    config = dataclasses.replace(
        config, encoder_spec=shrink(config.encoder_spec),
        temporal_spec=shrink(config.temporal_spec), depth_spec=shrink(config.depth_spec))
  model = Depthformer(config).eval()
  for p in model.parameters():
    p.data = torch.randn_like(p) * 0.2
  quantize_model(model, bits=bits, group_size=8)
  return model


@pytest.mark.parametrize("name,bits", [("mrt2_tiny", 4), ("mrt3_base", 8)])
@torch.no_grad()
def test_whole_model_generates_the_same_tokens(sim, monkeypatch, name, bits):
  model = _tiny_model(name, bits)
  _use(monkeypatch, None)
  ref = _run_model(model, 12)
  model.finalize_for_inference()
  assert torch.equal(_run_model(model, 12), ref)  # merged projections, PyTorch ops
  _use(monkeypatch, sim)
  assert torch.equal(_run_model(model, 12), ref)  # fused kernels
  assert sim.calls["attention"] > 0 and sim.calls["sample"] > 0


@pytest.mark.skipif(
    not (torch.cuda.is_available() and cuda_ops.has_fused_ops()),
    reason="needs a CUDA GPU and the compiled magenta_rt_cuda extension",
)
@pytest.mark.parametrize("name", ["mrt2_tiny", "mrt3_base"])
@torch.no_grad()
def test_whole_model_on_gpu(name):
  model = _tiny_model(name, 4)
  ref = _run_model(model, 12)
  model.cuda().finalize_for_inference()
  assert torch.equal(_run_model(model, 12, device="cuda"), ref)
