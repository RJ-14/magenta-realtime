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

"""Load official JAX ``.safetensors`` checkpoints into PyTorch models.

Uses ``safetensors.numpy`` directly — zero JAX or Flax runtime dependency on
Windows.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import numpy as st_np
import torch
import torch.nn as nn

from .depthformer import Depthformer
from .spectrostream import (
    DecoderResidualUnit,
    SpectroStreamDecoder,
    StreamingCausalConv2d,
    StreamingCausalConv2dTranspose,
)
from .transformer import (
    Fp32LayerNorm,
    RMSNorm,
    StreamingAttentionResidual,
    TransformerBlock,
    TransformerFFNResidual,
    TransformerStack,
)

logger = logging.getLogger(__name__)


def load_jax_safetensors_dict(path: str | Path) -> dict[str, Any]:
  """Loads a slash-delimited JAX safetensors file into a nested dict of numpy arrays."""
  flat = st_np.load_file(str(path))
  root: dict[str, Any] = {}
  for k, v in flat.items():
    parts = k.split("/")
    cur = root
    for p in parts[:-1]:
      cur = cur.setdefault(p, {})
    cur[parts[-1]] = v
  return root


def _copy_tensor(param: torch.Tensor, arr: np.ndarray) -> int:
  t = torch.from_numpy(np.array(arr, copy=True, order="C")).to(
      device=param.device, dtype=param.dtype
  )
  if tuple(t.shape) != tuple(param.shape):
    raise ValueError(
        f"Shape mismatch while loading weight: expected {tuple(param.shape)}, "
        f"got {tuple(t.shape)}"
    )
  with torch.no_grad():
    param.copy_(t)
  return param.numel()


def _load_linear(mod: nn.Linear, jax_p: dict[str, Any]) -> int:
  """JAX Dense kernel ``[in, out]`` -> PyTorch ``nn.Linear.weight [out, in]``."""
  count = _copy_tensor(mod.weight, np.asarray(jax_p["kernel"]).T)
  if "bias" in jax_p and mod.bias is not None:
    count += _copy_tensor(mod.bias, np.asarray(jax_p["bias"]))
  return count


def _load_rms_norm(mod: RMSNorm, jax_p: dict[str, Any]) -> int:
  return _copy_tensor(mod.scale, np.asarray(jax_p["scale"]))


def _load_layer_norm(mod: Fp32LayerNorm, jax_p: dict[str, Any]) -> int:
  count = _copy_tensor(mod.scale, np.asarray(jax_p["scale"]))
  if "bias" in jax_p:
    count += _copy_tensor(mod.bias, np.asarray(jax_p["bias"]))
  return count


def _load_attention_residual(
    mod: StreamingAttentionResidual, jax_p: dict[str, Any]
) -> int:
  count = 0
  count += _load_rms_norm(mod.pre_norm, jax_p["pre_norm"])
  count += _load_rms_norm(mod.post_norm, jax_p["post_norm"])

  attn = jax_p["attention"]
  if "query_key_value_projection" in attn:
    # Combined QKV: [in, 3, H, D_h]
    qkv = np.asarray(attn["query_key_value_projection"]["kernel"])
    q_k = qkv[:, 0].reshape(qkv.shape[0], -1)
    k_k = qkv[:, 1].reshape(qkv.shape[0], -1)
    v_k = qkv[:, 2].reshape(qkv.shape[0], -1)
    count += _copy_tensor(mod.q_proj.weight, q_k.T)
    count += _copy_tensor(mod.k_proj.weight, k_k.T)
    count += _copy_tensor(mod.v_proj.weight, v_k.T)
  else:
    q_k = np.asarray(attn["query_projection"]["kernel"])
    count += _copy_tensor(mod.q_proj.weight, q_k.reshape(q_k.shape[0], -1).T)
    if "key_value_projection" in attn:
      kv = np.asarray(attn["key_value_projection"]["kernel"])
      k_k = kv[:, 0].reshape(kv.shape[0], -1)
      v_k = kv[:, 1].reshape(kv.shape[0], -1)
    else:
      k_k = np.asarray(attn["key_projection"]["kernel"])
      v_k = np.asarray(attn["value_projection"]["kernel"])
      k_k = k_k.reshape(k_k.shape[0], -1)
      v_k = v_k.reshape(v_k.shape[0], -1)
    count += _copy_tensor(mod.k_proj.weight, k_k.T)
    count += _copy_tensor(mod.v_proj.weight, v_k.T)

  if "per_dim_scale" in attn and mod.per_dim_scale is not None:
    count += _copy_tensor(mod.per_dim_scale, np.asarray(attn["per_dim_scale"]))
  if "sink_key_embeddings" in attn and mod.sink_key_embeddings is not None:
    count += _copy_tensor(
        mod.sink_key_embeddings, np.asarray(attn["sink_key_embeddings"])
    )
  if "sink_value_embeddings" in attn and mod.sink_value_embeddings is not None:
    count += _copy_tensor(
        mod.sink_value_embeddings, np.asarray(attn["sink_value_embeddings"])
    )
  if "sink_scalars" in attn and mod.sink_scalars is not None:
    count += _copy_tensor(mod.sink_scalars, np.asarray(attn["sink_scalars"]))

  # Output projection: JAX EinsumDense '...nh,dnh->...d' has kernel [D, H, D_h].
  # Reshaped to [D, H*D_h], this is already PyTorch nn.Linear [out, in]!
  out_k = np.asarray(jax_p["output_projection"]["kernel"])
  count += _copy_tensor(mod.out_proj.weight, out_k.reshape(out_k.shape[0], -1))
  if "bias" in jax_p["output_projection"] and mod.out_proj.bias is not None:
    count += _copy_tensor(
        mod.out_proj.bias, np.asarray(jax_p["output_projection"]["bias"])
    )
  return count


def _load_ffn_residual(mod: TransformerFFNResidual, jax_p: dict[str, Any]) -> int:
  count = 0
  count += _load_rms_norm(mod.pre_norm, jax_p["pre_norm"])
  count += _load_rms_norm(mod.post_norm, jax_p["post_norm"])
  count += _load_linear(mod.ffn_layer1, jax_p["ffn_layer1"])
  count += _load_linear(mod.ffn_layer2, jax_p["ffn_layer2"])
  return count


def _load_transformer_stack(mod: TransformerStack, jax_p: dict[str, Any]) -> int:
  count = 0
  for i, blk in enumerate(mod.layers):
    assert isinstance(blk, TransformerBlock)
    bp = jax_p[f"x_layers_{i}"]
    count += _load_attention_residual(blk.self_attention, bp["self_attention"])
    if blk.cross_attention is not None and "cross_attention" in bp:
      count += _load_attention_residual(blk.cross_attention, bp["cross_attention"])
    count += _load_ffn_residual(blk.ffn, bp["ffn"])
  return count


def load_depthformer_weights(
    depthformer: Depthformer,
    jax_df: dict[str, Any],
) -> int:
  """Loads JAX ``params['depthformer']`` dict into a PyTorch ``Depthformer``."""
  count = 0

  # 1. Encoder
  jax_enc = jax_df["encoder"]["body"]
  if "layers_1" in jax_enc:
    jb = jax_enc["layers_1"]
    j_mulan = jb["branched_mulan_embedder"]["mulan_embedder"]
    count += _copy_tensor(
        depthformer.encoder.mulan_dequantizer.weight,
        np.asarray(j_mulan["mulan_dequantizer"]["embedding"]),
    )
    count += _load_linear(
        depthformer.encoder.mulan_adapter, j_mulan["depth_input_adapter"]
    )
    j_reg = jb["branched_regular_embedder"]["regular_embedder"]
    count += _copy_tensor(
        depthformer.encoder.regular_embedder.embedding,
        np.asarray(j_reg["embedding"]),
    )
  elif "encoder_embedding" in jax_enc:
    count += _copy_tensor(
        depthformer.encoder.encoder_embedding.embedding,
        np.asarray(jax_enc["encoder_embedding"]["embedding"]),
    )
  else:
    raise KeyError(f"Unrecognized encoder keys: {list(jax_enc.keys())}")

  if "transformer" in jax_enc and depthformer.encoder.transformer is not None:
    count += _load_transformer_stack(
        depthformer.encoder.transformer, jax_enc["transformer"]
    )
  count += _load_layer_norm(depthformer.encoder.encoder_ln, jax_enc["encoder_ln"])

  # 2. Decoder
  jax_dec = jax_df["decoder"]
  count += _copy_tensor(
      depthformer.decoder_embedding.weight,
      np.asarray(jax_dec["decoder_embedding"]["embedding"]["embedding"]),
  )
  count += _load_transformer_stack(
      depthformer.temporal_transformer,
      jax_dec["temporal_body"]["transformer"],
  )

  jax_depth = jax_dec["depth_body"]
  if "depth_input_adapter" in jax_depth and isinstance(
      depthformer.depth_input_adapter, nn.Linear
  ):
    count += _load_linear(
        depthformer.depth_input_adapter, jax_depth["depth_input_adapter"]
    )
  count += _load_transformer_stack(
      depthformer.depth_transformer, jax_depth["transformer"]
  )
  count += _load_layer_norm(depthformer.final_ln, jax_depth["final_ln"])
  count += _load_linear(depthformer.to_logits, jax_depth["to_logits"])
  return count


def _get_conv_dict(block: dict[str, Any], key: str) -> dict[str, Any]:
  p = block[key]
  return p["conv"] if "conv" in p else p


def _load_conv2d(mod: StreamingCausalConv2d, jax_p: dict[str, Any]) -> int:
  # JAX Conv2D kernel: [kT, kF, Cin, Cout] -> PyTorch [Cout, Cin, kT, kF]
  k = np.asarray(jax_p["kernel"])
  count = _copy_tensor(mod.weight, np.transpose(k, (3, 2, 0, 1)))
  if "bias" in jax_p and mod.bias is not None:
    count += _copy_tensor(mod.bias, np.asarray(jax_p["bias"]))
  return count


def _load_conv2d_transpose(
    mod: StreamingCausalConv2dTranspose, jax_p: dict[str, Any]
) -> int:
  # JAX Conv2DTranspose kernel: [kT, kF, Cin, Cout].
  # JAX flips the kernel along spatial dims; PyTorch conv_transpose2d does NOT.
  # Flip along (kT, kF) and transpose to PyTorch [Cin, Cout, kT, kF].
  k = np.asarray(jax_p["kernel"])[::-1, ::-1, :, :]
  count = _copy_tensor(mod.weight, np.transpose(k, (2, 3, 0, 1)))
  if "bias" in jax_p and mod.bias is not None:
    count += _copy_tensor(mod.bias, np.asarray(jax_p["bias"]))
  return count


def _load_decoder_residual_unit(
    mod: DecoderResidualUnit, jax_blk: dict[str, Any]
) -> int:
  count = 0
  if mod.is_upsample:
    t_key = next(k for k in jax_blk if "conv2dtranspose" in k)
    c_key = next(k for k in jax_blk if "conv2d" in k and "transpose" not in k)
    count += _load_conv2d_transpose(mod.conv_first, _get_conv_dict(jax_blk, t_key))
    count += _load_conv2d(mod.conv_second, _get_conv_dict(jax_blk, c_key))
  else:
    count += _load_conv2d(mod.conv_first, _get_conv_dict(jax_blk, "conv2d_3x3_a"))
    count += _load_conv2d(mod.conv_second, _get_conv_dict(jax_blk, "conv2d_3x3"))

  sc_key = next((k for k in jax_blk if "shortcut" in k), None)
  if sc_key is not None and mod.shortcut_conv is not None:
    jax_sc = jax_blk[sc_key]
    sc_conv_key = next(k for k in jax_sc if "conv1x1" in k)
    count += _load_conv2d(mod.shortcut_conv, _get_conv_dict(jax_sc, sc_conv_key))
  return count


def load_spectrostream_decoder_weights(
    decoder: SpectroStreamDecoder,
    jax_ss: dict[str, Any],
) -> int:
  """Loads JAX ``params['soundstream']`` dict into ``SpectroStreamDecoder``."""
  count = 0
  count += _copy_tensor(
      decoder.quantizer_embedding, np.asarray(jax_ss["quantizer"]["embedding"])
  )

  jdec = jax_ss["decoder"]
  # input_layer
  jin = jdec["input_layer"]
  count += _load_conv2d(
      decoder.input_layer.conv1x1_first, _get_conv_dict(jin, "conv1x1_first")
  )
  count += _load_conv2d(
      decoder.input_layer.conv1x1_b1,
      _get_conv_dict(jin["shortcut_layer"], "conv1x1_b1"),
  )
  count += _load_conv2d(
      decoder.input_layer.conv1x1_b2,
      _get_conv_dict(jin["shortcut_layer"], "conv1x1_b2"),
  )

  # input_layers_residual_unit
  count += _load_decoder_residual_unit(
      decoder.input_layers_residual_unit, jdec["input_layers_residual_unit"]
  )

  # decoder_0
  count += _load_decoder_residual_unit(decoder.decoder_0, jdec["decoder_0"])

  # decoder_1 .. decoder_6
  for i, blk in enumerate(decoder.parallel_blocks):
    count += _load_decoder_residual_unit(blk, jdec[f"decoder_{i + 1}"])

  # output_layer
  count += _load_conv2d(
      decoder.output_conv, _get_conv_dict(jdec["output_layer"], "base_conv_last")
  )
  return count


def load_spectrostream_encoder_weights(
    encoder,
    encoder_checkpoint_path: str | Path,
    quantizer_embedding: np.ndarray | None = None,
) -> int:
  """Loads JAX ``encoder.safetensors`` into ``SpectroStreamEncoder``."""
  all_p = load_jax_safetensors_dict(encoder_checkpoint_path)
  jenc = all_p["params"]["encoder"] if "params" in all_p and "encoder" in all_p["params"] else all_p
  count = 0

  if quantizer_embedding is not None:
    count += _copy_tensor(encoder.quantizer_embedding, np.asarray(quantizer_embedding))

  count += _load_conv2d(encoder.base_conv_first, _get_conv_dict(jenc, "base_conv_first"))

  def _load_enc_block(blk, jb):
    c = 0
    c3 = next(k for k in jb if "conv2d_3x3" in k and "_a" not in k)
    ca = next(k for k in jb if "_a" in k)
    c += _load_conv2d(blk.conv_3x3, _get_conv_dict(jb, c3))
    c += _load_conv2d(blk.conv_down, _get_conv_dict(jb, ca))
    sc_key = next((k for k in jb if "shortcut" in k), None)
    if sc_key is not None and blk.shortcut_conv is not None:
      sc_conv_key = next(k for k in jb[sc_key] if "conv1x1" in k)
      c += _load_conv2d(blk.shortcut_conv, _get_conv_dict(jb[sc_key], sc_conv_key))
    return c

  for i, blk in enumerate(encoder.parallel_blocks):
    count += _load_enc_block(blk, jenc[f"encoder_{i}"])
  count += _load_enc_block(encoder.encoder_6, jenc["encoder_6"])
  count += _load_enc_block(encoder.bottleneck, jenc["bottleneck"])

  jout = jenc["output_convs"]
  count += _load_conv2d(encoder.output_convs.conv1x1_last, _get_conv_dict(jout, "conv1x1_last"))
  count += _load_conv2d(
      encoder.output_convs.conv1x1_b1, _get_conv_dict(jout["shortcut_layer"], "conv1x1_b1")
  )
  count += _load_conv2d(
      encoder.output_convs.conv1x1_b2, _get_conv_dict(jout["shortcut_layer"], "conv1x1_b2")
  )
  return count


def load_checkpoint_weights(
    depthformer: Depthformer,
    spectrostream: SpectroStreamDecoder,
    checkpoint_path: str | Path,
) -> tuple[int, int]:
  """Loads a full JAX ``.safetensors`` checkpoint into Depthformer + SpectroStream."""
  logger.info("Loading JAX safetensors checkpoint: %s", checkpoint_path)
  all_params = load_jax_safetensors_dict(checkpoint_path)
  params = all_params["params"]
  df_count = load_depthformer_weights(depthformer, params["depthformer"])
  ss_count = load_spectrostream_decoder_weights(spectrostream, params["soundstream"])
  logger.info(
      "Loaded %s Depthformer params + %s SpectroStream params",
      f"{df_count:,}",
      f"{ss_count:,}",
  )
  return df_count, ss_count
