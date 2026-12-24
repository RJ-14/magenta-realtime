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

"""Tests the native Windows runner (core/windows) in dry-run mode on any OS with g++."""

import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]

_FAKE_PYTHON = """
import json, sys, time
module = sys.argv[2]
if module == "magenta_rt.torch.download":
  if sys.argv[3] == "hang":
    print("[ 10%] hanging", flush=True)
    time.sleep(60)
  print("no such model")
  sys.exit(3)
for line in sys.stdin:
  text = json.loads(line)["value"][0]["text"]
  if text == "crash":
    sys.exit(1)
  if text == "hang":
    time.sleep(60)
  print("tokens", *[len(text)] * 12, flush=True)
"""


@pytest.mark.skipif(shutil.which("g++") is None or os.name == "nt", reason="needs g++")
@pytest.mark.parametrize("sanitizer", ["address,undefined", "thread"])
def test_native_runner(tmp_path, sanitizer):
  binary = tmp_path / "runner_test"
  windows = _ROOT / "core" / "windows"
  subprocess.run(
      ["g++", "-std=c++20", "-O1", "-g", "-pthread", f"-fsanitize={sanitizer}",
       f"-I{windows}", f"-I{_ROOT / 'core' / 'src'}", f"-I{_ROOT / 'core' / 'include'}",
       str(windows / "tests" / "runner_test.cpp"), str(windows / "cuda_realtime_runner.cpp"),
       str(_ROOT / "core" / "src" / "midi_note_tracker.cpp"), "-o", str(binary)],
      check=True,
  )
  fake = tmp_path / "fake_python.py"
  fake.write_text(_FAKE_PYTHON)
  result = subprocess.run(
      [str(binary), sys.executable, str(fake)], capture_output=True, text=True, timeout=50
  )
  assert result.returncode == 0, result.stdout + result.stderr


def test_prompt_server_protocol(tmp_path):
  """Library output on stdout must not corrupt replies, and errors must not end it."""
  (tmp_path / "run.py").write_text(
      "import magenta_rt.torch.system as system\n"
      "class Fake:\n"
      "  available = True\n"
      "  def __init__(self, _): print('library noise')\n"
      "  def encode_weighted_prompts(self, prompts):\n"
      "    print('more noise')\n"
      "    return [len(prompts[0]['text'])] * 12\n"
      "system.WindowsMusicCoCaWrapper = Fake\n"
      "from magenta_rt.torch import prompt_server\n"
      "prompt_server.main()\n"
  )
  requests = [{"value": [{"text": "jazz é", "weight": 1}]}, {"value": []}, {"value": [{"text": "x"}]}]
  result = subprocess.run(
      [sys.executable, str(tmp_path / "run.py")],
      input="".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests),
      capture_output=True, text=True, encoding="utf-8", timeout=60,
      env={**os.environ, "PYTHONPATH": str(_ROOT)},
  )
  lines = result.stdout.splitlines()
  assert lines[0] == "tokens" + " 6" * 12
  assert lines[1].startswith("error IndexError")
  assert lines[2] == "tokens" + " 1" * 12
  assert len(lines) == 3
