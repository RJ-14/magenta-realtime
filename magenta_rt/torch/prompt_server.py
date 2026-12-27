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

"""Text prompt encoder process for the native Windows app.

Reads one JSON message per line on stdin, ``{"value": [{"text", "weight"}, ...]}``
(the UI's ``textPrompts`` message), and answers each with one line on stdout:
``tokens t0 t1 ... t11`` or ``error <reason>``.
"""

from __future__ import annotations

import io
import json
import os
import sys


def main() -> None:
  # Libraries print to stdout, which would corrupt the protocol. Keep the real
  # stdout for replies and send everything else to stderr.
  replies = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n", buffering=1)
  try:
    os.dup2(2, 1)
  except OSError:  # started without a stderr
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
  requests = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")

  from magenta_rt.torch.download import get_resources_dir
  from magenta_rt.torch.system import WindowsMusicCoCaWrapper

  resources = get_resources_dir()
  has_resources = (resources / "musiccoca").exists()
  encoder = WindowsMusicCoCaWrapper(resources if has_resources else None)

  for line in requests:
    try:
      if not encoder.available:
        raise RuntimeError("MusicCoCa is not installed; download a model first")
      tokens = encoder.encode_weighted_prompts(json.loads(line)["value"])
      if tokens is None:
        raise ValueError("the prompt is empty")  # the app keeps the previous style
      reply = "tokens " + " ".join(str(t) for t in tokens)
    except Exception as e:  # stay alive: the next prompt may be fine
      reply = "error " + " ".join(f"{type(e).__name__}: {e}".split())
    replies.write(reply + "\n")


if __name__ == "__main__":
  main()
