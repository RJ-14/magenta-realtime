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

"""Model & resource downloader for the Windows CUDA Magenta RealTime apps.

Downloads official Hugging Face checkpoints (``mrt2_small``, ``mrt2_base``,
``mrt3_base``) and shared resources (``musiccoca``, ``spectrostream`` encoder)
into ``~/Documents/Magenta/magenta-rt-v3/`` (or ``MAGENTA_RT_HOME``) with
progress callbacks for both the Web UI and native C++ WebView2 UI.

CLI usage:
    python -m magenta_rt.torch.download mrt2_small
    python -m magenta_rt.torch.download mrt2_base --export
    python -m magenta_rt.torch.download mrt3_base --export
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Callable

from magenta_rt import paths

logger = logging.getLogger(__name__)

MRT2_HF_REPO = "google/magenta-realtime-2"
MRT2_HF_REVISION = "mrt2-2.1.0"
MRT3_HF_REPO = "google/magenta-realtime-3"
MRT3_HF_REVISION = "mrt3-3.0.0"

SUPPORTED_MODELS: dict[str, dict[str, str]] = {
    "mrt2_small": {
        "repo": MRT2_HF_REPO,
        "revision": MRT2_HF_REVISION,
        "remote": "checkpoints/mrt2_small.safetensors",
        "kind": "mrt2",
    },
    "mrt2_base": {
        "repo": MRT2_HF_REPO,
        "revision": MRT2_HF_REVISION,
        "remote": "checkpoints/mrt2_base.safetensors",
        "kind": "mrt2",
    },
    "mrt3_base": {
        "repo": MRT3_HF_REPO,
        "revision": MRT3_HF_REVISION,
        "remote": "checkpoints/mrt3_base.safetensors",
        "kind": "mrt3",
    },
}


def get_download_root(download_root: str | Path | None = None) -> Path:
  return Path(download_root) if download_root is not None else paths.magenta_home()


def get_checkpoint_path(model_name: str, download_root: str | Path | None = None) -> Path:
  return get_download_root(download_root) / "checkpoints" / f"{model_name}.safetensors"


def get_encoder_checkpoint_path(download_root: str | Path | None = None) -> Path:
  return get_download_root(download_root) / "resources" / "spectrostream" / "encoder.safetensors"


def get_resources_dir(download_root: str | Path | None = None) -> Path:
  return get_download_root(download_root) / "resources"


def list_local_checkpoints(download_root: str | Path | None = None) -> list[str]:
  """Returns names of locally downloaded safetensors checkpoints."""
  ckpt_dir = get_download_root(download_root) / "checkpoints"
  if not ckpt_dir.is_dir():
    return []
  return sorted(p.stem for p in ckpt_dir.glob("*.safetensors"))


def _download_hf_dir(
    repo_id: str,
    revision: str,
    repo_subdir: str,
    local_root: Path,
    progress_cb: Callable[[float, str], None] | None = None,
) -> None:
  import huggingface_hub

  token = os.environ.get("HF_TOKEN", None)
  fs = huggingface_hub.HfFileSystem(token=token)
  prefix = f"{repo_id}@{revision}/{repo_subdir}"
  entries = [e for e in fs.glob(f"{prefix}/**") if fs.isfile(e)]
  total = max(len(entries), 1)
  for idx, entry in enumerate(entries):
    # Strip "<repo>@<revision>/" prefix
    rel = entry.split(f"@{revision}/", 1)[-1]
    if progress_cb:
      progress_cb(idx / total, f"Downloading {rel}...")
    huggingface_hub.hf_hub_download(
        repo_id=repo_id,
        revision=revision,
        filename=rel,
        local_dir=str(local_root),
        token=token,
    )
  if progress_cb:
    progress_cb(1.0, f"Downloaded {repo_subdir}")


def download_resources(
    include_a2a_encoder: bool = False,
    download_root: str | Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
  """Downloads shared MusicCoCa (and optionally MRT3 SpectroStream encoder) resources."""
  root = get_download_root(download_root)
  root.mkdir(parents=True, exist_ok=True)

  mc_dir = root / "resources" / "musiccoca"
  if not (mc_dir.is_dir() and any(mc_dir.glob("*.tflite"))):
    _download_hf_dir(
        MRT2_HF_REPO, MRT2_HF_REVISION, "resources/musiccoca", root, progress_cb=progress_cb
    )

  if include_a2a_encoder:
    enc_path = get_encoder_checkpoint_path(root)
    if not enc_path.exists():
      _download_hf_dir(
          MRT3_HF_REPO, MRT3_HF_REVISION, "resources/spectrostream", root, progress_cb=progress_cb
      )

  return root / "resources"


def download_model(
    model_name: str,
    download_root: str | Path | None = None,
    include_resources: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
  """Downloads a model checkpoint (and MusicCoCa / encoder resources) from Hugging Face."""
  if model_name not in SUPPORTED_MODELS:
    raise ValueError(
        f"Unknown model {model_name!r}; expected one of {sorted(SUPPORTED_MODELS)}"
    )
  import huggingface_hub

  spec = SUPPORTED_MODELS[model_name]
  root = get_download_root(download_root)
  root.mkdir(parents=True, exist_ok=True)
  token = os.environ.get("HF_TOKEN", None)

  if include_resources:
    if progress_cb:
      progress_cb(0.05, "Checking MusicCoCa / encoder resources...")
    download_resources(
        include_a2a_encoder=(spec["kind"] == "mrt3"),
        download_root=root,
        progress_cb=lambda p, msg: progress_cb(0.05 + 0.25 * p, msg) if progress_cb else None,
    )

  ckpt_path = get_checkpoint_path(model_name, root)
  if not ckpt_path.exists():
    if progress_cb:
      progress_cb(0.35, f"Downloading {model_name}.safetensors from {spec['repo']}...")
    huggingface_hub.hf_hub_download(
        repo_id=spec["repo"],
        revision=spec["revision"],
        filename=spec["remote"],
        local_dir=str(root),
        token=token,
    )

  if progress_cb:
    progress_cb(1.0, f"Ready: {ckpt_path}")
  return ckpt_path


def main() -> None:
  parser = argparse.ArgumentParser(description="Download Magenta RealTime models for Windows CUDA")
  parser.add_argument("model", choices=sorted(SUPPORTED_MODELS.keys()), help="Model name to download")
  parser.add_argument("--download-dir", type=str, default=None, help="Target root directory")
  parser.add_argument("--export", action="store_true", help="Also export quantized .pt for MagentaRTWindows.exe")
  parser.add_argument("--export-dir", type=str, default="exports", help="Output directory for .pt export")
  args = parser.parse_args()

  def _log(frac: float, msg: str) -> None:
    print(f"[{int(frac * 100):3d}%] {msg}", flush=True)

  ckpt = download_model(args.model, download_root=args.download_dir, progress_cb=_log)
  print(f"Downloaded checkpoint: {ckpt}", flush=True)

  if args.export:
    from magenta_rt.torch.export_libtorch import export_torchscript
    from magenta_rt.torch.quantize import model_format

    bits, group_size = model_format(args.model)
    # mrt3_base needs the shortcut to run in real time; the MRT2 models don't.
    active_q = 8 if args.model == "mrt3_base" else None
    # Keep in sync with export_file_name() in core/windows/cuda_realtime_runner.h.
    suffix = f"_w{bits}a32_q{active_q or 12}.pt"
    out_pt = Path(args.export_dir) / f"{args.model}{suffix}"
    enc_ckpt = get_encoder_checkpoint_path(args.download_dir) if args.model == "mrt3_base" else None

    _log(0.95, f"Exporting quantized TorchScript -> {out_pt}...")
    export_torchscript(
        model_name=args.model,
        output_path=out_pt,
        checkpoint_path=ckpt,
        encoder_checkpoint_path=enc_ckpt,
        bits=bits,
        group_size=group_size,
        active_codebooks=active_q,
    )
    print(f"Exported native C++ model: {out_pt}", flush=True)


if __name__ == "__main__":
  main()
