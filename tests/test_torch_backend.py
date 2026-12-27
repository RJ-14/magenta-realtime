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

import dataclasses
import threading
import time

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
      ws.send_json({"type": "param", "index": "bogus", "value": None})  # must not disconnect
      ws.send_json({"type": "textPrompts", "value": [{"text": "jazz", "weight": 1.0}], "seq": 7})
      ws.send_json({"type": "uiReady"})
      events, full_states = [], []
      for _ in range(40):
        msg = ws.receive_json()
        if msg["kind"] == "event":
          events.append(msg["payload"])
        elif "params" in msg["payload"]:
          full_states.append(msg["payload"])
        else:
          # Periodic updates must not carry anything the user may be editing.
          assert "textPrompts" not in msg["payload"]
        if events and full_states:
          break
      assert events == [{"name": "promptsApplied", "value": 7}]
      (state,) = full_states
      assert state["params"]["temperature"] == pytest.approx(1.35)
      assert state["textPrompts"] == [{"text": "jazz", "weight": 1.0}]
      assert 60 in state["activeNotes"]
  finally:
    engine.stop()


@pytest.fixture
def tiny_engine():
  engine = TorchRealtimeEngine(
      model_name="mrt2_tiny", device="cpu", bits=4, use_cuda_graph=False, enable_audio=False
  )
  yield engine
  engine.stop()


def _wait_for(condition, timeout=20.0):
  deadline = time.monotonic() + timeout
  while not condition():
    assert time.monotonic() < deadline, "timed out"
    time.sleep(0.005)


def test_engine_primes_then_plays_and_stops_clean(tiny_engine):
  engine = tiny_engine
  engine.set_param(8, 0)  # smallest buffer
  engine.start()
  engine.set_playing(True)
  _wait_for(lambda: engine.ring_buffer.available >= 2048)
  assert engine.render_audio(480).shape == (480, 2)
  assert engine.get_ui_telemetry()["metrics"]["droppedFrames"] == 0
  engine.set_playing(False)
  time.sleep(0.3)  # a frame that was in flight must not reach the cleared buffer
  assert engine.ring_buffer.available == 0
  assert not engine.render_audio(480).any()


def test_engine_resets_only_on_the_inference_thread(tiny_engine):
  engine = tiny_engine
  threads = []
  original = engine.system.reset
  engine.system.reset = lambda: (threads.append(threading.current_thread().name), original())
  engine.start()
  engine.set_playing(True)
  engine.set_param(31, 1.0)
  _wait_for(lambda: threads)
  assert threads == ["mrt-inference"]


def test_engine_applies_only_the_newest_prompt(tiny_engine):
  engine = tiny_engine
  seen, applied = [], []
  gate = threading.Event()

  def slow_encode(prompts):
    seen.append(prompts[0]["text"])
    gate.wait(5.0)
    return [len(seen)] * 12

  engine.musiccoca.encode_weighted_prompts = slow_encode
  engine.start()
  engine.set_text_prompts([{"text": "a", "weight": 1.0}], lambda: applied.append("a"))
  _wait_for(lambda: seen == ["a"])
  for text in "bcd":
    engine.set_text_prompts([{"text": text, "weight": 1.0}], lambda t=text: applied.append(t))
  gate.set()
  _wait_for(lambda: applied == ["a", "b", "c", "d"])
  assert seen == ["a", "d"]
  assert engine._musiccoca_tokens == [2] * 12



def test_removing_all_prompts_keeps_the_style(tiny_engine):
  engine = tiny_engine
  engine.musiccoca._backend = object()  # would fail if anything were encoded
  engine._musiccoca_tokens = [7] * 12
  engine.start()
  for prompts in ([], [{"text": " ", "weight": 1.0}], [{"text": "a", "weight": 0.0}]):
    done = threading.Event()
    engine.set_text_prompts(prompts, done.set)
    assert done.wait(10.0)
    assert engine._musiccoca_tokens == [7] * 12


def test_model_list_and_format_per_model(tiny_engine, tmp_path, monkeypatch):
  from magenta_rt.torch import download, system

  names = ("mrt2_small", "mrt2_base", "mrt3_base")
  monkeypatch.setattr(download, "list_local_checkpoints", lambda: [*names, "something_else"])
  assert tiny_engine.get_ui_state()["localModels"] == sorted((*names, "mrt2_tiny"))
  tiny_engine.select_model_async("something_else")
  assert tiny_engine._pending_model is None

  # Startup options must not leak into the model that is switched to.
  checkpoint = tmp_path / "weights"
  checkpoint.touch()
  monkeypatch.setattr(download, "get_checkpoint_path", lambda name: checkpoint)
  built = {}

  class FakeSystem:
    device = torch.device("cpu")

    def __init__(self, size, bits, group_size, **_):
      built[size] = (bits, group_size)

    def prefill_silence(self, num_frames):
      pass

  monkeypatch.setattr(system, "MagentaRTTorchSystem", FakeSystem)
  tiny_engine._switch_model("mrt2_small")
  tiny_engine._switch_model("mrt2_base")
  assert built == {"mrt2_small": (8, 64), "mrt2_base": (4, 64)}
  tiny_engine._build_system("mrt2_small", None, "cpu", bits=0)
  assert built["mrt2_small"] == (None, None)  # 0 means FP32
  assert tiny_engine.model_name == "mrt2_base"

def test_output_gain_glides_and_midi_gate_follows_notes(tiny_engine):
  engine = tiny_engine
  engine._playing = engine._primed = True
  engine.ring_buffer.write(np.ones((4800, 2), dtype=np.float32))
  first = engine.render_audio(480)[:, 0]
  assert first[0] == 0.0 and first[-1] == pytest.approx(0.5)
  assert np.abs(np.diff(first)).max() < 0.01
  engine.set_param(45, 1.0)  # MIDI gate without notes held: fades to silence
  assert engine.render_audio(480)[-1, 0] == pytest.approx(0.0)
  engine.note_event(60, True)
  assert engine.render_audio(480)[-1, 0] == pytest.approx(0.5)


@torch.no_grad()
def test_refined_4bit_quantization_is_never_worse():
  torch.manual_seed(0)
  w = torch.randn(64, 256) ** 3
  w[3] = 0.25  # constant row
  def group_error(refine):
    packed = pack_affine_weights(w, bits=4, group_size=32, refine=refine)
    err = unpack_affine_weights(*packed, bits=4, group_size=32) - w
    return err.reshape(64, 8, 32).pow(2).sum(-1)
  plain, refined = group_error(False), group_error(True)
  assert (refined <= plain + 1e-6).all()
  assert refined.sum() < 0.95 * plain.sum()


@torch.no_grad()
def test_gptq_lowers_output_error_on_unseen_inputs():
  from magenta_rt.torch.gptq import gptq_quantize

  torch.manual_seed(0)
  weight = torch.randn(32, 256) * 0.02
  mix = torch.randn(40, 256)  # correlated inputs, like real activations
  inputs = torch.randn(3000, 40) @ mix + 0.3 * torch.randn(3000, 256)

  def output_error(packed):
    diff = unpack_affine_weights(*packed, bits=4, group_size=64) - weight
    return (inputs[2000:] @ diff.T).norm()

  plain = output_error(pack_affine_weights(weight, bits=4, group_size=64, refine=True))
  tuned = output_error(gptq_quantize(weight, inputs[:2000], bits=4, group_size=64))
  assert tuned < 0.6 * plain
  # A layer that never got a useful input must still give finite weights.
  assert all(t.isfinite().all() for t in gptq_quantize(weight, torch.zeros(4, 256))[1:])


def test_calibrated_weights_are_saved_and_used(tmp_path, monkeypatch):
  from magenta_rt.torch import gptq, load_weights
  from magenta_rt.torch.quantize import calibrated_path

  torch.manual_seed(0)
  source = MagentaRTTorchSampler("mrt2_tiny").eval()
  monkeypatch.setattr(
      load_weights,
      "load_checkpoint_weights",
      lambda df, ss, path: df.load_state_dict(source.depthformer.state_dict()),
  )
  checkpoint = tmp_path / "mrt2_tiny.safetensors"
  checkpoint.write_bytes(b"weights")
  path = gptq.calibrate_checkpoint(
      "mrt2_tiny", checkpoint, device="cpu", group_size=32, frames=4
  )
  assert path == calibrated_path(checkpoint, 4, 32)

  def prepared(ckpt):
    sampler = MagentaRTTorchSampler("mrt2_tiny").eval()
    sampler.depthformer.load_state_dict(source.depthformer.state_dict())
    sampler.prepare_for_inference("cpu", bits=4, group_size=32, checkpoint=ckpt)
    return {k: v for k, v in sampler.depthformer.state_dict().items() if k.endswith("qweight")}

  def layers_changed():
    a, b = prepared(None), prepared(checkpoint)
    return [not torch.equal(a[k], b[k]) for k in a]

  changed = layers_changed()
  assert changed and all(changed)  # every layer was recorded and calibrated
  checkpoint.write_bytes(b"other weights")
  assert not any(layers_changed())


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


@pytest.mark.parametrize("model_name,frames", [("mrt2_tiny", 32), ("mrt3_base", 56)])
def test_depthformer_logits_match_jax(model_name, frames):
  """Compares predictions, not waveforms: forced tokens give equal audio from any model.

  Every parameter is random (attention sinks and query scales start at zero, which
  hides errors in them), and the sequence is longer than the attention window.
  """
  jax = pytest.importorskip("jax")
  jnp = pytest.importorskip("jax.numpy")
  sl_jax = pytest.importorskip("sequence_layers.jax")
  import flax.linen as nn_flax
  from magenta_rt.config import XS
  from magenta_rt.jax import model as jax_model
  from magenta_rt.torch.depthformer import Depthformer, get_depthformer_config

  base = jax_model.MagentaRTA2A if model_name == "mrt3_base" else jax_model.MagentaRTMIDIBase
  tiny = type("Tiny", (base,), dict(
      encoder_size=XS, decoder_temporal_size=XS, decoder_depth_size=XS,
      compute_dtype=jnp.float32, param_dtype=jnp.float32,
  ))()
  config = dataclasses.replace(
      get_depthformer_config(model_name), encoder_spec=XS, temporal_spec=XS, depth_spec=XS
  )

  rng = np.random.RandomState(0)
  cond = np.concatenate([
      rng.randint(0, c.codebook_size, (1, frames, c.rvq_truncation_level)) + c.token_offset
      for c in config.input_configs
  ], axis=-1).astype(np.int32)
  targets = rng.randint(0, 1024, (1, frames, 12)).astype(np.int32) + 6 + np.arange(12, dtype=np.int32) * 1024
  mask = jnp.ones((1, frames), dtype=jnp.bool_)

  class _Logits(nn_flax.Module):
    @nn_flax.compact
    def __call__(self):
      df = tiny.depthformer_config().make()
      enc = df.encoder.body(sl_jax.Sequence(jnp.array(cond), mask), training=False)
      return df.decoder(
          sl_jax.Sequence(jnp.array(targets), mask), training=False, constants={"source": enc}
      ).values

  params = nn_flax.unbox(_Logits().init(jax.random.PRNGKey(0))["params"])
  params = jax.tree_util.tree_map(
      lambda a: np.asarray(a) + 0.3 * rng.randn(*a.shape).astype(np.float32) * (np.std(a) or 1.0),
      params,
  )
  expected = np.asarray(_Logits().apply({"params": params}))

  model = Depthformer(config).eval()
  load_depthformer_weights(model, params["depthformer"])
  model.finalize_for_inference()
  logits = []
  sample = model._sample_window_logits

  def capture(window, *args):
    cap = config.soft_cap_logits
    logits.append((torch.tanh(window / cap) * cap)[0, 0].numpy())
    return sample(window, *args)

  model._sample_window_logits = capture
  state = model.init_state(1, torch.device("cpu"))
  with torch.no_grad():
    for t in range(frames):
      _, state = model.step(
          torch.from_numpy(cond[:, t : t + 1]), state,
          forced_output=torch.from_numpy(targets[:, t]),
      )
  got = np.stack(logits).reshape(frames, 12, 1024)
  expected = expected.reshape(frames, 12, -1)
  expected = np.stack(
      [expected[:, q, 6 + q * 1024 : 6 + (q + 1) * 1024] for q in range(12)], axis=1
  )
  np.testing.assert_allclose(got, expected, atol=5e-3, rtol=1e-3)


class _FakeStream:
  """Stands in for ``sounddevice.InputStream``; tests push audio themselves."""

  opened: list["_FakeStream"] = []

  def __init__(self, device, channels, callback, **_):
    self.device, self.channels, self.callback = device, channels, callback
    self.active = False
    _FakeStream.opened.append(self)

  def start(self):
    if self.device == 13:
      raise OSError("device is busy")
    self.active = True

  def stop(self):
    self.active = False

  def close(self):
    pass

  def play(self, block):
    for start in range(0, len(block), 480):
      self.callback(block[start : start + 480], 480, None, None)


@pytest.fixture
def fake_sounddevice(monkeypatch):
  import sys
  import types

  apis = [
      {"name": "MME", "default_input_device": 0},
      {"name": "Windows WASAPI", "default_input_device": 2},
  ]
  devices = [
      {"name": "Mic (MME)", "hostapi": 0, "max_input_channels": 2},
      {"name": "Speakers", "hostapi": 1, "max_input_channels": 0},
      {"name": "Mic", "hostapi": 1, "max_input_channels": 1},
      {"name": "Guitar", "hostapi": 1, "max_input_channels": 8},
  ]
  devices += [devices[3]] * 10
  monkeypatch.setattr(_FakeStream, "opened", [])
  monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(
      query_hostapis=lambda i=None: apis if i is None else apis[i],
      query_devices=lambda i=None, kind=None: devices if i is None else devices[i],
      WasapiSettings=lambda **_: "wasapi",
      InputStream=_FakeStream,
  ))


def test_live_input_devices_channels_and_level(fake_sounddevice):
  from magenta_rt.torch.live_input import LiveInput

  live = LiveInput()
  assert live.list_devices()[:2] == [{"id": 2, "name": "Mic"}, {"id": 3, "name": "Guitar"}]
  live.gain_db = 0.0
  live.open()  # the WASAPI default, not the MME one
  assert (live.is_live, _FakeStream.opened[-1].device, _FakeStream.opened[-1].channels) == (True, 2, 1)
  live.device = 3
  live.open()
  stream = _FakeStream.opened[-1]
  assert not _FakeStream.opened[-2].active and stream.channels == 2
  left_right = np.tile(np.float32([[0.25, -0.5]]), (FRAME_SAMPLES, 1))
  stream.play(left_right)
  assert live.level == pytest.approx(0.5) and live.next_block() is None  # only measured
  live.capturing = True
  for channel, want in (("stereo", (0.25, -0.5)), ("left", (0.25, 0.25)), ("right", (-0.5, -0.5))):
    live.channel = channel
    stream.play(left_right)
    np.testing.assert_allclose(live.next_block()[[0, -1]], [want, want])
  for i in range(5):  # a stall must not add lasting delay
    stream.play(np.full((FRAME_SAMPLES, 2), i / 10, dtype=np.float32))
  assert live.next_block()[0, 0] == pytest.approx(0.4) and live.next_block() is None
  stream.active = False
  assert "stopped" in live.error
  live.device = 13
  live.open()
  assert "busy" in live.error and not live.is_live


class _FakeA2ASystem:
  """Answers with the input times two."""

  def __init__(self):
    self.calls = []

  def reset(self):
    pass

  def step_audio(self, block, **kwargs):
    self.calls.append(kwargs)
    return block * 2.0


@pytest.fixture
def switchable_engine(tiny_engine, tmp_path, monkeypatch, fake_sounddevice):
  """Knows a downloaded ``mrt3_base`` (fake) and rebuilds ``mrt2_tiny`` for real."""
  from magenta_rt.torch import download

  engine = tiny_engine
  checkpoint = tmp_path / "mrt3_base.safetensors"
  checkpoint.touch()
  monkeypatch.setattr(
      download, "get_checkpoint_path",
      lambda name: checkpoint if name == "mrt3_base" else tmp_path / "missing",
  )
  build = engine._build_system
  engine.fail = None

  def fake_build(name, *args, **kwargs):
    assert engine.system is None  # two models don't fit on the card
    if name != "mrt3_base":
      return build(name, *args, **kwargs)
    if engine.fail:
      raise RuntimeError(engine.fail)
    return _FakeA2ASystem()

  engine._build_system = fake_build
  engine.enable_audio = True
  engine._start_audio_stream = lambda: None
  engine.start()
  return engine


def _switch(engine, name):
  engine.select_model_async(name)
  _wait_for(lambda: engine.get_ui_telemetry()["loadingModel"] is None)


def test_mrt3_plays_along_with_the_live_input(switchable_engine):
  engine = switchable_engine
  engine.set_param(0, 0.7)
  revision = engine.get_ui_telemetry()["paramsRevision"]
  _switch(engine, "mrt3_base")
  state = engine.get_ui_state()
  assert state["modelName"] == "mrt3_base" and state["liveInput"]["active"]
  assert state["paramsRevision"] == revision + 1
  assert (state["params"]["temperature"], state["params"]["topk"]) == (1.0, 30)

  engine.set_live_input({"role": "drums", "gainDb": 0, "channel": "left", "device": 3})
  engine.set_live_input({"role": "tuba", "gainDb": float("nan"), "channel": "up"})  # ignored
  stream = _FakeStream.opened[-1]
  engine.set_playing(True)
  time.sleep(0.05)
  assert not engine.system.calls and engine.ring_buffer.available == 0  # waits for input
  stream.play(np.full((FRAME_SAMPLES, 2), 0.25, dtype=np.float32))
  _wait_for(lambda: engine.ring_buffer.available)
  assert engine.system.calls[0]["role"] == "drums"
  cushion = 960
  engine._output_gain = 0.5
  out = engine.render_audio(FRAME_SAMPLES + cushion)
  assert not out[:cushion].any()
  np.testing.assert_allclose(out[cushion:], 0.25)
  assert not engine.render_audio(480).any() and not engine._primed  # ran dry
  stream.play(np.full((FRAME_SAMPLES, 2), 0.25, dtype=np.float32))
  _wait_for(lambda: engine._primed)
  assert engine.ring_buffer.available == FRAME_SAMPLES + cushion  # cushion is back

  # Input that outpaces the output must not build up delay.
  for n in range(2, 12):
    stream.play(np.zeros((FRAME_SAMPLES, 2), dtype=np.float32))
    _wait_for(lambda: len(engine.system.calls) > n)
  assert engine.ring_buffer.available <= cushion + 3 * FRAME_SAMPLES

  assert engine.get_ui_telemetry()["metrics"]["droppedFrames"] > 0
  _switch(engine, "mrt2_tiny")
  assert engine.get_ui_telemetry()["metrics"]["droppedFrames"] == 0
  assert not stream.active and not engine.get_ui_state()["liveInput"]["active"]
  assert engine.params.temperature == 0.7 and engine.params.top_k == 40


def test_mrt3_without_input_and_failed_switch(switchable_engine):
  engine = switchable_engine
  engine.fail = "out of memory"
  _switch(engine, "mrt3_base")
  state = engine.get_ui_state()
  assert state["modelName"] == "mrt2_tiny" and "out of memory" in state["modelError"]
  engine.set_playing(True)
  _wait_for(lambda: engine.ring_buffer.available)  # the old model still plays
  engine.set_playing(False)

  build = engine._build_system
  engine._build_system = lambda *_: (_ for _ in ()).throw(RuntimeError("no memory left"))
  _switch(engine, "mrt3_base")  # the old model doesn't load again either
  engine.set_playing(True)
  engine.reset_model()
  _wait_for(lambda: not engine.is_playing)
  engine._build_system = build
  _switch(engine, "mrt2_tiny")  # another try is possible
  assert engine.system is not None and engine._thread.is_alive()

  engine.fail = None
  engine.set_live_input({"device": "none"})
  _switch(engine, "mrt3_base")
  assert engine.get_ui_state()["modelError"] is None
  engine.set_playing(True)
  _wait_for(lambda: engine._primed)
  time.sleep(0.05)
  assert len(engine.system.calls) == 1  # paced by the output, which nobody reads here
