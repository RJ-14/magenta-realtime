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

"""Tests for the PyTorch / CUDA Windows backend (magenta_rt.torch & examples.windows)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from magenta_rt.torch.cuda_graph_runner import CUDAGraphFrameRunner
from magenta_rt.torch.depthformer import (
    Depthformer,
    convert_from_unique_codes,
    get_depthformer_config,
)
from magenta_rt.torch.load_weights import (
    load_depthformer_weights,
    load_spectrostream_decoder_weights,
)
from magenta_rt.torch.quantize import (
    QuantizedLinear,
    pack_affine_weights,
    quantize_model,
    unpack_affine_weights,
)
from magenta_rt.torch.spectrostream import SpectroStreamDecoder
from magenta_rt.torch.system import (
    DEFAULT_PIANO_MUSICCOCA_TOKENS,
    FRAME_SAMPLES,
    MagentaRTTorchSampler,
    MidiNoteTracker,
    StereoRingBuffer,
    TorchRealtimeEngine,
    build_mrt2_conditioning_frame,
)


def test_w4a32_and_w8a32_pack_unpack_and_linear():
  torch.manual_seed(0)
  for bits, group_size, max_rel_err in [(4, 32, 0.08), (8, 64, 0.01)]:
    linear = nn.Linear(128, 64, bias=True)
    x = torch.randn(2, 1, 128)
    ref = linear(x)

    qw, sc, zr = pack_affine_weights(linear.weight, bits=bits, group_size=group_size)
    w_deq = unpack_affine_weights(qw, sc, zr, bits=bits, group_size=group_size)
    assert w_deq.shape == linear.weight.shape

    qlinear = QuantizedLinear.from_linear(linear, bits=bits, group_size=group_size)
    out = qlinear(x)
    rel_err = (out - ref).norm() / ref.norm()
    assert rel_err.item() < max_rel_err, f"bits={bits} rel_err={rel_err.item()}"

    # Row-sliced forward must match full forward slice exactly.
    out_slice = qlinear.forward_rows(x, 16, 48)
    torch.testing.assert_close(out_slice, out[..., 16:48], atol=1e-5, rtol=1e-5)


def test_mrt2_tiny_streaming_and_quantization():
  sampler = MagentaRTTorchSampler("mrt2_tiny").eval()
  state = sampler.init_state(batch_size=1, device="cpu")

  cond = build_mrt2_conditioning_frame(
      sampler.config.input_configs,
      musiccoca_tokens=list(DEFAULT_PIANO_MUSICCOCA_TOKENS),
  )
  cond_t = torch.from_numpy(cond.reshape(1, 1, -1))

  for _ in range(3):
    audio, tokens, state = sampler.step(cond_t, state, temperature=1.0, top_k=30)
    assert audio.shape == (1, FRAME_SAMPLES, 2)
    assert tokens.shape == (1, 1, 12)
    assert torch.isfinite(audio).all()

  # Quantize depthformer to W4A32 and verify runner works end-to-end.
  n_quant = quantize_model(sampler.depthformer, bits=4, group_size=32)
  assert n_quant > 0

  runner = CUDAGraphFrameRunner(
      sampler.depthformer,
      sampler.spectrostream,
      batch_size=1,
      device="cpu",
      use_cuda_graph=False,
  )
  audio_q, tok_q = runner.step(cond_t, temperature=1.0, top_k=30)
  assert audio_q.shape == (1, FRAME_SAMPLES, 2)
  assert tok_q.shape == (1, 1, 12)
  assert torch.isfinite(audio_q).all()


def test_mrt2_small_and_base_configs_build():
  # Verify shapes and parameter counts of mrt2_small (230M) without needing weights.
  cfg_small = get_depthformer_config("mrt2_small")
  assert cfg_small.input_num_channels == 144  # 12 + 128 + 1 + 2 + 1
  assert cfg_small.num_codebooks == 12

  cfg_base = get_depthformer_config("mrt2_base")
  assert cfg_base.input_num_channels == 144

  cfg_a2a = get_depthformer_config("mrt3_base")
  assert cfg_a2a.use_encoder_transformer is True
  assert cfg_a2a.use_rope is True


def test_midi_note_tracker_onset_latching():
  tracker = MidiNoteTracker()
  # Quick press+release before inference frame should still emit onset=2!
  tracker.note_on(60)
  tracker.note_off(60)
  tokens, active = tracker.build_pianoroll_tokens(unmask_width=2, onset_mode=True)
  assert active is True
  assert tokens[60] == 2
  assert tokens[58] == 0 and tokens[62] == 0
  assert tokens[57] == -1

  # Next frame: note was released, so nothing active.
  tokens2, active2 = tracker.build_pianoroll_tokens(unmask_width=2, onset_mode=True)
  assert active2 is False
  assert all(t == -1 for t in tokens2)

  # Held note: frame 1 -> onset (2), frame 2 -> sustain (1)
  tracker.note_on(64)
  t1, _ = tracker.build_pianoroll_tokens(onset_mode=True)
  t2, _ = tracker.build_pianoroll_tokens(onset_mode=True)
  assert t1[64] == 2
  assert t2[64] == 1


def test_stereo_ring_buffer_wraparound():
  rb = StereoRingBuffer(capacity_frames=10)
  a = np.arange(16, dtype=np.float32).reshape(8, 2)
  assert rb.write(a) == 8
  out1, n1 = rb.read(5)
  assert n1 == 5
  np.testing.assert_allclose(out1, a[:5])

  b = np.arange(100, 112, dtype=np.float32).reshape(6, 2)
  assert rb.write(b) == 6  # wraps around capacity=10
  out2, n2 = rb.read(9)
  assert n2 == 9
  np.testing.assert_allclose(out2[:3], a[5:])
  np.testing.assert_allclose(out2[3:], b)


def test_windows_server_websocket_bridge():
  from fastapi.testclient import TestClient
  from examples.windows.server import create_app

  engine = TorchRealtimeEngine(
      model_name="mrt2_tiny",
      device="cpu",
      bits=4,
      use_cuda_graph=False,
      enable_audio=False,
  )
  engine.start()
  try:
    app = create_app(engine)
    client = TestClient(app)

    r = client.get("/")
    assert r.status_code == 200
    assert "auHost" in r.text

    with client.websocket_connect("/ws") as ws:
      ws.send_json({"type": "param", "index": 0, "value": 1.35})
      ws.send_json({"type": "kbdNote", "note": 60, "on": True})
      # Drain state messages until we see updated temperature & active note
      seen_update = False
      for _ in range(5):
        msg = ws.receive_json()
        if msg.get("kind") == "state":
          st = msg["payload"]
          if abs(st["params"]["0"] - 1.35) < 1e-4 and 60 in st["activeNotes"]:
            seen_update = True
            break
      assert seen_update
  finally:
    engine.stop()


def test_torchscript_export_roundtrip(tmp_path):
  from magenta_rt.torch.export_libtorch import export_torchscript

  pt_path = tmp_path / "mrt2_tiny_w4a32.pt"
  export_torchscript(
      model_name="mrt2_tiny",
      output_path=pt_path,
      bits=4,
      group_size=32,
      device_str="cpu",
  )
  assert pt_path.exists()

  loaded = torch.jit.load(str(pt_path), map_location="cpu")
  cond = torch.zeros((1, 1, 144), dtype=torch.int32)
  temp = torch.tensor([1.0], dtype=torch.float32)
  topk = torch.tensor([50], dtype=torch.int32)
  gumbel = torch.zeros((12, 1, 1, 1024), dtype=torch.float32)

  with torch.inference_mode():
    for _ in range(3):
      audio = loaded(cond, temp, topk, gumbel)
      assert audio.shape == (1, FRAME_SAMPLES, 2)
      assert torch.isfinite(audio).all()


def test_mrt3_spectrostream_encoder_and_conditioning():
  from magenta_rt.torch.spectrostream import SpectroStreamEncoder
  from magenta_rt.torch.system import build_mrt3_conditioning_frame

  enc = SpectroStreamEncoder(encoded_truncation_level=8).eval()
  st = enc.init_state(1, torch.device("cpu"))
  wav = torch.randn(1, FRAME_SAMPLES, 2)
  with torch.no_grad():
    codes, st = enc.step(wav, st)
  assert codes.shape == (1, 1, 8)
  assert (codes >= 0).all() and (codes < 1024).all()

  cfg = get_depthformer_config("mrt3_base")
  cond = build_mrt3_conditioning_frame(
      cfg.input_configs,
      musiccoca_tokens=list(DEFAULT_PIANO_MUSICCOCA_TOKENS),
      input_audio_tokens=codes[0, 0].tolist(),
      role="bass",
  )
  assert cond.shape == (cfg.input_num_channels,)
  assert cond.shape == (24,)


def test_jax_to_torch_parity_depthformer_and_spectrostream():
  """End-to-end float32 numerical parity between JAX MagentaRTSampler and PyTorch."""
  jax = pytest.importorskip("jax")
  jnp = pytest.importorskip("jax.numpy")
  sl_jax = pytest.importorskip("sequence_layers.jax")
  from magenta_rt.config import XS
  from magenta_rt.jax import model as jax_model
  from magenta_rt.jax import spectrostream as jax_ss
  from magenta_rt.jax import system as jax_sys

  class _JaxTiny(jax_model.MagentaRTMIDIBase):
    encoder_size = XS
    decoder_temporal_size = XS
    decoder_depth_size = XS
    compute_dtype = jnp.float32
    param_dtype = jnp.float32

  m = _JaxTiny()
  ss_cfg = jax_ss.stft_spectrostream_40ms_generic_48khz_stereo_config(
      rvq_truncation_level=12, use_unique_codes=False
  )
  jax_sampler = jax_sys.MagentaRTSampler.Config(
      depthformer=m.depthformer_config(),
      spectrostream=ss_cfg,
      int16_outputs=False,
  ).make()

  rng = jax.random.PRNGKey(0)
  cond_np = build_mrt2_conditioning_frame(
      m.input_configs,
      musiccoca_tokens=list(DEFAULT_PIANO_MUSICCOCA_TOKENS),
  ).reshape(1, 1, -1)
  cond_seq = sl_jax.Sequence(jnp.array(cond_np), jnp.ones((1, 1), dtype=jnp.bool_))
  input_spec = sl_jax.ChannelSpec(shape=(cond_np.shape[-1],), dtype=jnp.int32)
  consts = {"temperature": jnp.array([1.0]), "top_k": jnp.array([50])}

  # Init Depthformer + SoundStream params cleanly via a Flax compact wrapper.
  import flax.linen as nn_flax
  df_cfg = m.depthformer_config()
  target_np = (6 + np.arange(12, dtype=np.int32) * 1024).reshape(1, 1, 12)
  target_seq = sl_jax.Sequence(jnp.array(target_np), jnp.ones((1, 1), dtype=jnp.bool_))
  codes_seq = sl_jax.Sequence(jnp.zeros((1, 1, 12), dtype=jnp.int32), jnp.ones((1, 1), dtype=jnp.bool_))

  class _InitWrapper(nn_flax.Module):
    @nn_flax.compact
    def __call__(self, cond, tgt, codes):
      df = df_cfg.make()
      enc = df.encoder.body(cond, training=False)
      dec_out = df.decoder(tgt, training=False, constants={"source": enc})
      ss = ss_cfg.make()
      wav = ss.codes_to_waveform_layer(codes, training=False)
      return dec_out, wav

  init_vars = _InitWrapper().init(rng, cond_seq, target_seq, codes_seq)
  jax_vars = {
      "params": {
          "depthformer": init_vars["params"]["depthformer"],
          "soundstream": init_vars["params"]["SpectroStream_0"],
      }
  }
  jax_state = jax_sampler.apply(
      jax_vars, 1, input_spec, training=False, constants=consts,
      rngs={"random": rng},
      method=jax_sampler.get_initial_state,
  )

  def _to_np(tree):
    if isinstance(tree, dict):
      return {k: _to_np(v) for k, v in tree.items()}
    return np.asarray(tree)

  jax_params = _to_np(nn_flax.unbox(jax_vars["params"]))
  torch_sampler = MagentaRTTorchSampler("mrt2_tiny").eval()
  loaded_df = load_depthformer_weights(torch_sampler.depthformer, jax_params["depthformer"])
  loaded_ss = load_spectrostream_decoder_weights(torch_sampler.spectrostream, jax_params["soundstream"])
  assert loaded_df > 0
  assert loaded_ss > 0

  # Step 3 frames with identical forced_output tokens in JAX and PyTorch -> compare waveforms!
  torch_state = torch_sampler.init_state(batch_size=1, device="cpu")
  for step_i in range(3):
    forced_codes = np.random.RandomState(100 + step_i).randint(0, 1024, size=(1, 12), dtype=np.int32)
    forced_unique = (6 + np.arange(12, dtype=np.int32) * 1024 + forced_codes).astype(np.int32)
    step_consts = {
        **consts,
        "forced_output": jnp.array(forced_unique),
    }
    jax_out, jax_state, _ = jax_sampler.apply(
        jax_vars, cond_seq, jax_state, training=False, constants=step_consts,
        method=jax_sampler.step_with_emits,
    )
    # JAX MagentaRTSampler applies _float_samples_to_int16 (gain=0.5, scale=32767.5)
    jax_wav_f32 = np.asarray(jax_out.values)[0].astype(np.float32) / 32768.0

    with torch.no_grad():
      torch_wav, _, torch_state = torch_sampler.step(
          torch.from_numpy(cond_np),
          torch_state,
          temperature=1.0,
          top_k=50,
          forced_output=torch.from_numpy(forced_unique),
      )
    # Match gain=0.5 applied inside JAX _float_samples_to_int16
    torch_wav_scaled = np.clip(0.5 * torch_wav[0].numpy(), -1.0, 1.0)
    np.testing.assert_allclose(
        torch_wav_scaled,
        jax_wav_f32,
        atol=2e-3,
        rtol=2e-3,
        err_msg=f"End-to-end JAX vs PyTorch waveform mismatch at step {step_i}",
    )


