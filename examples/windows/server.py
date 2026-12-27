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

"""Windows Real-Time Magenta RT2 Host Server (Phase A+).

Serves the official MRT2 React UI (``examples/mrt2/ui/dist``) with an injected
WebSocket shim for ``window.webkit.messageHandlers.auHost`` so the exact macOS
UI drives ``TorchRealtimeEngine`` over CUDA + WASAPI/ASIO + MIDI.

Usage:
    python examples/windows/server.py --model mrt2_small --bits 4
    python examples/windows/server.py --model mrt2_base --checkpoint path/to/mrt2_base.safetensors --bits 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
  sys.path.insert(0, _REPO_ROOT)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from magenta_rt.torch.system import TorchRealtimeEngine

logger = logging.getLogger(__name__)

# Injected into examples/mrt2/ui/dist/index.html so the Mac WKWebView bridge
# transparently talks over WebSocket to this Python host (Phase A+).
_WS_BRIDGE_SHIM = """
<script>
(function() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = proto + '//' + location.host + '/ws';
  let ws = null;
  let connectedBefore = false;
  const queue = [];

  function connect() {
    ws = new WebSocket(wsUrl);
    ws.onopen = () => {
      while (queue.length > 0) {
        ws.send(JSON.stringify(queue.shift()));
      }
      // The page announces itself on load; after a reconnect ask for a full resync.
      if (connectedBefore) ws.send(JSON.stringify({type: 'uiReady'}));
      connectedBefore = true;
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.kind === 'state') {
          window.dispatchEvent(new CustomEvent('mrt-state', {detail: msg.payload}));
          if (typeof window.updateState === 'function') window.updateState(msg.payload);
        } else if (msg.kind === 'event' && typeof window.handleNativeEvent === 'function') {
          window.handleNativeEvent(msg.payload);
        }
      } catch (err) {
        console.error('[MRT-Win] Bridge message error:', err);
      }
    };
    ws.onclose = () => setTimeout(connect, 1000);
  }

  window.webkit = window.webkit || {};
  window.webkit.messageHandlers = window.webkit.messageHandlers || {};
  window.webkit.messageHandlers.auHost = {
    postMessage: function(msg) {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(msg));
      } else {
        queue.push(msg);
      }
    }
  };
  connect();
})();
</script>
"""

_LIVE_INPUT_PANEL = """
<style>
  body:has(#mrtLive:not([hidden])) { display: flex; flex-direction: column; }
  body:has(#mrtLive:not([hidden])) > #root { flex: 1; min-height: 0; height: auto; }
  #mrtLive { order: -1; flex: none; display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center;
    padding: 10px 16px; background: #232428; border-bottom: 1px solid #3a3c42; color: #e8ecf2;
    font: 13px system-ui, sans-serif; }
  #mrtLive[hidden], #mrtLive [hidden] { display: none; }
  #mrtLive label { display: flex; gap: 8px; align-items: center; width: auto; font-size: 13px; color: #b9bec8; }
  #mrtLive select { background: #36373a; color: #fff; border: 1px solid #55585f; border-radius: 6px;
    padding: 5px 8px; font: inherit; max-width: 260px; }
  #mrtLive select:focus-visible, #mrtLive input:focus-visible { outline: 2px solid #72f5d5; outline-offset: 1px; }
  #mrtLive input[type=range] { flex: none; width: 110px; accent-color: #72f5d5; }
  #mrtLive output { min-width: 48px; font-variant-numeric: tabular-nums; }
  #mrtLive .meter { width: 90px; height: 8px; border-radius: 4px; background: #111214; overflow: hidden; }
  #mrtLive .meter div { height: 100%; width: 0; background: #72f5d5; }
  #mrtLive .meter div.hot { background: #ff6b6b; }
  #mrtLive .note { flex-basis: 100%; color: #b9bec8; }
  #mrtLive .error { color: #ff9b9b; }
</style>
<section id="mrtLive" aria-label="Live input" hidden>
  <strong id="mrtLiveTitle">Live input</strong>
  <label class="ctl">Input <select id="mrtDevice"></select></label>
  <label class="ctl">Channel <select id="mrtChannel">
    <option value="stereo">Both</option><option value="left">Left only</option><option value="right">Right only</option>
  </select></label>
  <label class="ctl">Input level <input id="mrtGain" type="range" min="-20" max="40" step="1"><output id="mrtGainVal"></output></label>
  <span class="ctl meter" role="img" aria-label="Input meter"><div id="mrtMeter"></div></span>
  <label class="ctl">It plays <select id="mrtRole"></select></label>
  <span class="note" id="mrtNote" role="status"></span>
</section>
<script>
(function() {
  const $ = (id) => document.getElementById(id);
  const panel = $('mrtLive');
  document.body.appendChild(panel);
  const send = (value) => window.webkit.messageHandlers.auHost.postMessage({type: 'liveInput', value});
  const roleNames = {other: 'melody / chords'};
  const label = (role) => role.split('+').map((r) => roleNames[r] || r).join(' + ');
  const fill = (select, items, current) => {
    const key = JSON.stringify(items);
    if (select.dataset.items !== key) {
      select.dataset.items = key;
      select.replaceChildren(...items.map(([value, text]) => new Option(text, value)));
    }
    if (document.activeElement !== select || select.value === '') select.value = current;
  };
  const showGain = () => { $('mrtGainVal').textContent = ($('mrtGain').value > 0 ? '+' : '') + $('mrtGain').value + ' dB'; };
  $('mrtDevice').onchange = (e) => {
    const v = e.target.value;
    send({device: v === 'default' ? null : v === 'none' ? 'none' : Number(v)});
  };
  $('mrtChannel').onchange = (e) => send({channel: e.target.value});
  $('mrtRole').onchange = (e) => send({role: e.target.value});
  $('mrtGain').oninput = (e) => { showGain(); send({gainDb: Number(e.target.value)}); };

  let live = {}, loading = null, error = null, level = 0;
  window.addEventListener('mrt-state', ({detail: s}) => {
    if ('liveInput' in s) live = s.liveInput;
    if ('loadingModel' in s) loading = s.loadingModel;
    if ('modelError' in s) error = s.modelError;
    if (s.metrics) level = s.metrics.inputLevel || 0;
    const active = !!live.active && !loading;
    panel.hidden = !(active || loading || error);
    if (panel.hidden) return;
    panel.querySelectorAll('.ctl').forEach((el) => { el.hidden = !active; });
    $('mrtLiveTitle').hidden = !active;
    const note = $('mrtNote');
    const problem = error || (active && live.error);
    note.className = 'note' + (problem && !loading ? ' error' : '');
    note.textContent = loading ? 'Loading ' + loading + '. This can take a minute or two.'
      : problem ? problem
      : 'Press play, then make music: the model plays along. Use headphones, so it doesn\\'t hear itself.';
    if (!active) return;
    fill($('mrtDevice'), [['default', 'Windows default'], ...live.devices.map((d) => [String(d.id), d.name]), ['none', 'No input']],
      live.device === null ? 'default' : String(live.device));
    fill($('mrtRole'), live.roles.map((r) => [r, label(r)]), live.role);
    if (document.activeElement !== $('mrtChannel')) $('mrtChannel').value = live.channel;
    if (document.activeElement !== $('mrtGain')) { $('mrtGain').value = live.gainDb; showGain(); }
    // -60 dB to 0 dB across the meter.
    const db = 20 * Math.log10(Math.max(level, 1e-6));
    $('mrtMeter').style.width = Math.max(0, Math.min(100, 100 + db / 0.6)) + '%';
    $('mrtMeter').className = level >= 0.99 ? 'hot' : '';
  });
})();
</script>
"""

_FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Magenta RealTime — Windows CUDA Host</title>
<style>
  body { font-family: system-ui, sans-serif; background: #111318; color: #e8ecf2; margin: 0; }
  .card { box-sizing: border-box; width: min(760px, calc(100% - 48px)); margin: 24px auto; background: #1a1e27; border: 1px solid #2b3242; border-radius: 12px; padding: 24px; }
  h1 { margin-top: 0; font-size: 20px; }
  .row { display: flex; gap: 12px; align-items: center; margin: 12px 0; }
  input[type=text] { flex: 1; padding: 10px; border-radius: 8px; border: 1px solid #394256; background: #0f1218; color: #fff; }
  button { padding: 10px 18px; border-radius: 8px; border: 0; background: #4f7cff; color: #fff; font-weight: 600; cursor: pointer; }
  button.stop { background: #d94b5c; }
  .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 16px; }
  .metric { background: #11141c; padding: 12px; border-radius: 8px; text-align: center; }
  .metric .val { font-size: 20px; font-weight: 700; color: #6ee7b7; }
  .metric .lbl { font-size: 12px; color: #94a3b8; }
  label { width: 180px; font-size: 14px; color: #cbd5e1; }
  input[type=range] { flex: 1; }
  #modelSelect { padding: 8px; border-radius: 8px; border: 1px solid #394256; background: #0f1218; color: #fff; }
</style>
</head>
<body>
<div class="card">
  <h1>Magenta RealTime — Windows CUDA Host (Phase A+)</h1>
  <p style="color:#94a3b8;font-size:13px;">This is the simple page. For the full interface, build it as described in <code>examples/windows/README.md</code>, or start the server with <code>--ui-dir</code> and a folder that already has it.</p>
  <div class="row">
    <button id="playBtn">Play</button>
    <button id="resetBtn" style="background:#334155;">Reset State</button>
    <label for="modelSelect" style="width:auto;">Model</label><select id="modelSelect"></select>
  </div>
  <div class="row">
    <input id="promptInput" type="text" value="warm analog synth pads" />
    <button id="applyPromptBtn">Apply Prompt</button>
  </div>
  <div class="row"><label for="cfgSlider">Prompt strength (<span id="cfgVal">3</span>)</label><input id="cfgSlider" type="range" min="0.0" max="5.0" step="0.1" value="3" /></div>
  <div class="row"><label for="tempSlider">Temperature (<span id="tempVal">1.3</span>)</label><input id="tempSlider" type="range" min="0.2" max="2.0" step="0.05" value="1.3" /></div>
  <div class="row"><label for="topkSlider">Top-K (<span id="topkVal">40</span>)</label><input id="topkSlider" type="range" min="1" max="200" step="1" value="40" /></div>
  <div class="metrics">
    <div class="metric"><div class="val" id="mFrameMs">0.0 ms</div><div class="lbl">Frame Time (&lt;40 ms)</div></div>
    <div class="metric"><div class="val" id="mRtf">0.00x</div><div class="lbl">RTF (&lt;1.0 = RT)</div></div>
    <div class="metric"><div class="val" id="mBuf">0%</div><div class="lbl">Audio Buffer</div></div>
    <div class="metric"><div class="val" id="mDrop">0</div><div class="lbl">Dropped</div></div>
  </div>
</div>
""" + _WS_BRIDGE_SHIM + """
<script>
  let playing = false;
  let modelName = '';
  const post = (m) => window.webkit.messageHandlers.auHost.postMessage(m);
  document.getElementById('playBtn').onclick = () => post({type: 'togglePlay', value: !playing});
  document.getElementById('modelSelect').onchange = (e) => post({type: 'selectModel', name: e.target.value});
  document.getElementById('resetBtn').onclick = () => post({type: 'resetModel'});
  document.getElementById('applyPromptBtn').onclick = () => {
    const text = document.getElementById('promptInput').value;
    post({type: 'textPrompts', value: [{text, weight: 1.0}]});
  };
  document.getElementById('tempSlider').oninput = (e) => {
    document.getElementById('tempVal').textContent = e.target.value;
    post({type: 'param', index: 0, value: parseFloat(e.target.value)});
  };
  document.getElementById('topkSlider').oninput = (e) => {
    document.getElementById('topkVal').textContent = e.target.value;
    post({type: 'param', index: 1, value: parseInt(e.target.value, 10)});
  };
  document.getElementById('cfgSlider').oninput = (e) => {
    document.getElementById('cfgVal').textContent = e.target.value;
    post({type: 'param', index: 3, value: parseFloat(e.target.value)});
  };
  const setSlider = (id, value) => {
    if (value === undefined) return;
    document.getElementById(id + 'Slider').value = value;
    document.getElementById(id + 'Val').textContent = value;
  };
  window.updateState = (s) => {
    if (s.params) {
      setSlider('temp', s.params.temperature);
      setSlider('topk', s.params.topk);
      setSlider('cfg', s.params.cfgmusiccoca);
    }
    if (s.isPlaying === undefined) s.isPlaying = playing;
    playing = !!s.isPlaying;
    const btn = document.getElementById('playBtn');
    btn.textContent = playing ? 'Stop' : 'Play';
    btn.className = playing ? 'stop' : '';
    const models = document.getElementById('modelSelect');
    if (s.localModels) models.replaceChildren(...s.localModels.map((m) => new Option(m, m)));
    if (s.modelName) modelName = s.modelName;
    if (s.loadingModel !== undefined) models.disabled = !!s.loadingModel;
    if (s.localModels || s.modelName || s.loadingModel === null) models.value = modelName;
    if (s.metrics) {
      document.getElementById('mFrameMs').textContent = (s.metrics.frameMs ?? 0).toFixed(1) + ' ms';
      document.getElementById('mRtf').textContent = (s.metrics.generationRtf ?? 0).toFixed(2) + 'x';
      const pct = s.metrics.bufferCap ? Math.round((s.metrics.bufferAvail / s.metrics.bufferCap) * 100) : 0;
      document.getElementById('mBuf').textContent = pct + '%';
      document.getElementById('mDrop').textContent = String(s.metrics.droppedFrames ?? 0);
    }
  };
  post({type: 'uiReady'});
</script>
</body>
</html>
"""


def _open_folder(path: Path) -> None:
  path.mkdir(parents=True, exist_ok=True)
  if sys.platform == "win32":
    os.startfile(str(path))
  else:
    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def _handle_ui_message(
    engine: TorchRealtimeEngine,
    msg: dict[str, Any],
    send_event: Callable[[str, Any], None],
) -> dict[str, Any] | None:
  """Dispatches one ``MRT2Message`` from the React UI.

  Returns state the UI asked for, or ``None``. ``send_event`` may be called later
  from another thread.
  """
  mtype = msg.get("type")
  if mtype == "uiReady":
    return engine.get_ui_state()
  if mtype == "togglePlay":
    val = msg.get("value")
    engine.set_playing(not engine.is_playing if val is None else bool(val))
  elif mtype == "param":
    engine.set_param(int(msg["index"]), float(msg["value"]))
  elif mtype == "liveInput":
    engine.set_live_input(msg["value"])
  elif mtype == "textPrompts":
    seq = msg.get("seq")
    on_applied = None if seq is None else (lambda: send_event("promptsApplied", seq))
    engine.set_text_prompts(msg.get("value") or [], on_applied)
  elif mtype == "kbdNote":
    engine.note_event(int(msg["note"]), bool(msg["on"]))
  elif mtype in ("resetModel", "silentPrefill"):
    engine.reset_model()  # restores the silence-prefilled state
  elif mtype == "resetToFactory":
    engine.reset_params()
    engine.reset_model()
    return engine.get_ui_state()
  elif mtype in ("downloadModel", "initResources"):
    name = msg.get("name") or msg.get("modelName") or msg.get("value")
    engine.download_model_async(str(name or "mrt2_small"))
  elif mtype == "selectModel":
    name = msg.get("name") or msg.get("value")
    if name:
      engine.select_model_async(str(name))
  elif mtype in ("listLocalModels", "listRemoteModels"):
    state = engine.get_ui_state()
    return {k: state[k] for k in ("localModels", "remoteModels")}
  elif mtype == "selectMidiSource":
    engine.midi_input.open(int(msg["endpoint"]))
    return {"midiSources": engine.midi_input.sources()}
  elif mtype == "selectDownloadFolder":
    from magenta_rt.torch.download import get_download_root

    _open_folder(get_download_root())
  elif mtype == "log":
    logger.info("[UI] %s", msg.get("value", ""))
  else:
    logger.debug("Ignoring unsupported UI message %r", mtype)
  return None


def create_app(
    engine: TorchRealtimeEngine,
    ui_dist_dir: Path | None = None,
) -> FastAPI:
  """Creates the FastAPI app serving the MRT2 UI + WebSocket engine bridge."""
  app = FastAPI(title="Magenta RealTime Windows Host")

  if ui_dist_dir is None:
    repo_root = Path(__file__).resolve().parents[2]
    ui_dist_dir = repo_root / "examples" / "mrt2" / "ui" / "dist"

  index_html_path = ui_dist_dir / "index.html"
  has_built_ui = index_html_path.exists()
  if not has_built_ui:
    logger.warning("No built UI in %s; showing the simple page instead", ui_dist_dir)

  @app.get("/", response_class=HTMLResponse)
  async def serve_index() -> HTMLResponse:
    if has_built_ui:
      html = index_html_path.read_text(encoding="utf-8")
      # At the very end: "</body>" may also occur inside the bundled scripts.
      head, end, tail = html.rpartition("</body>")
      html = head + _LIVE_INPUT_PANEL + end + tail if end else html + _LIVE_INPUT_PANEL
      if "</head>" in html:
        html = html.replace("</head>", _WS_BRIDGE_SHIM + "\n</head>", 1)
      else:
        html = _WS_BRIDGE_SHIM + html
      return HTMLResponse(html)
    return HTMLResponse(_FALLBACK_HTML.replace("</body>", _LIVE_INPUT_PANEL + "</body>"))

  @app.get("/api/state")
  async def api_state() -> dict[str, Any]:
    return engine.get_ui_state()

  @app.websocket("/ws")
  async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    # One sender task, so messages from different sources never interleave.
    outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def send_event(name: str, value: Any) -> None:
      event = {"kind": "event", "payload": {"name": name, "value": value}}
      loop.call_soon_threadsafe(outbox.put_nowait, event)

    async def sender() -> None:
      while True:
        await ws.send_json(await outbox.get())

    async def push_telemetry() -> None:
      # Only changes are sent. Resending everything would overwrite what the user
      # is typing or dragging, because the UI treats each update as authoritative.
      last: dict[str, Any] = {}
      while True:
        now = engine.get_ui_telemetry()
        changed = {k: v for k, v in now.items() if k not in last or last[k] != v}
        if last and "paramsRevision" in changed:  # switched between MRT2 and MRT3
          changed["params"] = engine.ui_params()
        if changed and outbox.qsize() < 8:  # don't pile up behind a slow client
          outbox.put_nowait({"kind": "state", "payload": changed})
          last = now
        await asyncio.sleep(0.05)  # 20 Hz UI telemetry

    tasks = [asyncio.create_task(sender()), asyncio.create_task(push_telemetry())]
    try:
      while True:
        raw = await ws.receive_text()
        try:
          reply = _handle_ui_message(engine, json.loads(raw), send_event)
        except (KeyError, TypeError, ValueError) as e:
          logger.warning("Ignoring malformed UI message %.200s: %s", raw, e)
          continue
        if reply is not None:
          outbox.put_nowait({"kind": "state", "payload": reply})
    except WebSocketDisconnect:
      pass
    finally:
      for task in tasks:
        task.cancel()
      await asyncio.gather(*tasks, return_exceptions=True)

  if has_built_ui:
    assets_dir = ui_dist_dir / "assets"
    if assets_dir.exists():
      app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

  return app


def main() -> None:
  parser = argparse.ArgumentParser(description="Magenta RealTime Windows CUDA Server")
  parser.add_argument(
      "--model",
      default="mrt2_small",
      choices=["mrt2_small", "mrt2_base", "mrt2_tiny", "mrt3_base"],
      help="Model to run (default: mrt2_small). mrt3_base plays along with live input.",
  )
  parser.add_argument("--checkpoint", type=str, default=None, help="Path to .safetensors checkpoint.")
  parser.add_argument("--resources", type=str, default=None, help="Path to resources/ dir containing musiccoca/.")
  parser.add_argument("--auto-download", action="store_true", help="Automatically download model + MusicCoCa from Hugging Face if missing.")
  parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: auto).")
  parser.add_argument("--bits", type=int, default=None, choices=[0, 4, 8], help="Weight quantization bits (default: best for the model; 0=FP32).")
  parser.add_argument("--group-size", type=int, default=None, help="Quantization group size (default: best for the model).")
  parser.add_argument("--active-codebooks", type=int, default=None, help="Active RVQ codebooks (default: all 12, or 8 for mrt3_base; fewer is faster but follows prompts less well).")
  parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture.")
  parser.add_argument("--no-audio", action="store_true", help="Disable local audio playback.")
  parser.add_argument("--ui-dir", type=Path, default=None, help="Folder with a built React UI (default: examples/mrt2/ui/dist).")
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8765)
  args = parser.parse_args()

  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

  ckpt = args.checkpoint
  res_dir = args.resources
  if args.auto_download and args.model != "mrt2_tiny":
    from magenta_rt.torch.download import download_model, get_resources_dir
    ckpt = str(download_model(args.model, progress_cb=lambda f, m: logger.info("[%d%%] %s", int(f * 100), m)))
    res_dir = res_dir or str(get_resources_dir())
  else:
    from magenta_rt.torch.download import get_checkpoint_path, get_resources_dir
    if ckpt is None and args.model != "mrt2_tiny":
      candidate = get_checkpoint_path(args.model)
      if candidate.exists():
        ckpt = str(candidate)
        logger.info("Auto-detected local checkpoint: %s", ckpt)
    if res_dir is None:
      rdir = get_resources_dir()
      if (rdir / "musiccoca").exists():
        res_dir = str(rdir)

  engine = TorchRealtimeEngine(
      model_name=args.model,
      checkpoint_path=ckpt,
      resources_dir=res_dir,
      device=args.device,
      bits=args.bits,
      group_size=args.group_size,
      use_cuda_graph=not args.no_cuda_graph,
      enable_audio=not args.no_audio,
      num_active_codebooks=args.active_codebooks,
  )
  engine.start()

  app = create_app(engine, ui_dist_dir=args.ui_dir)
  logger.info("Open http://%s:%d in your browser (or WebView2).", args.host, args.port)
  try:
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
  finally:
    engine.stop()


if __name__ == "__main__":
  main()
