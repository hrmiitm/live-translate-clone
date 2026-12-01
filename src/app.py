"""Live mic, optional translation and X-VC, and a Gradio control panel."""
import argparse
import atexit
from collections import deque
from contextlib import ExitStack
from html import escape
import os
from pathlib import Path
import signal
import sys
import threading
import time
from uuid import uuid4

import numpy as np

from audio_io import (FRAME, MIC_DESC, SR, Capture, FileSource, Output, Playout,
                      VirtualMic, decode_to_16k, default_input, list_inputs, save_wav)

ROOT = Path(__file__).resolve().parents[1]
VOICES = ROOT / "voices"
PROVIDERS = [("GPT (gpt-realtime-translate)", "openai"),
             ("Gemini (gemini-3.5-live-translate-preview)", "gemini")]
FRAME_MS = FRAME * 1000 // SR
CSS = """
.gradio-container .lt-shell { max-width: 1150px; width: 100%; margin-inline: auto; gap: 16px; }
#lt-header { display: grid; grid-template-columns: minmax(0, 1fr) repeat(3, auto); align-items: center; gap: 12px; }
#lt-header h1 { margin: 0; font-size: 1.25rem; font-weight: 650; }
#lt-body { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
#lt-body { align-items: start; }
.lt-shell .lt-controls, .lt-shell .lt-card { gap: 12px; }
.lt-shell .lt-card { background: var(--block-background-fill); border: 1px solid var(--border-color-primary);
                     border-radius: 8px; padding: 12px; }
.lt-card h2 { margin: 0; font-size: 0.95rem; font-weight: 650; }
#lt-mic { align-items: end; gap: 12px; }
.lt-shell .lt-button { min-height: 34px; padding-inline: 12px; }
.lt-status, .lt-route { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 0.82rem; }
.lt-badge, .lt-chip { padding: 3px 8px; border: 1px solid; border-radius: 6px; overflow-wrap: anywhere; }
.lt-badge { border-color: var(--lt-state); font-variant-numeric: tabular-nums; }
.lt-badge strong { color: color-mix(in srgb, var(--lt-state) 72%, var(--body-text-color)); }
.lt-chip { border-color: transparent; background: color-mix(in srgb, var(--primary-500) 14%, var(--block-background-fill)); }
.lt-chip.lt-bypassed { background: transparent; border-color: var(--border-color-primary); color: var(--body-text-color-subdued); }
.lt-alert { color: var(--error-icon-color); margin-top: 8px; overflow-wrap: anywhere; }
.lt-metrics { width: 100%; border-collapse: collapse; font-size: 0.85rem; font-variant-numeric: tabular-nums; }
.lt-metrics tr + tr { border-top: 1px solid var(--border-color-primary); }
.lt-metrics th, .lt-metrics td { text-align: left; vertical-align: top; padding-block: 7px; }
.lt-metrics th { width: 32%; padding-right: 12px; color: var(--body-text-color-subdued); font-weight: 550; }
.lt-pair { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.4fr); align-items: center; gap: 12px; }
@media (max-width: 760px) { #lt-body, .lt-pair { grid-template-columns: minmax(0, 1fr); } }
"""

def setup_project():
    os.chdir(ROOT)
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            key, value = key.strip(), value.strip()
            if not sep or not key or key.startswith("#"):
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            os.environ.setdefault(key, value)
    xvc_root = os.environ.get("XVC_ROOT") or str(ROOT / "third_party" / "X-VC")
    if xvc_root not in sys.path:
        sys.path.insert(0, xvc_root)

class Onsets:
    def __init__(self):
        self.quiet, self.pending, self.latencies = [0, 0], deque(maxlen=32), deque(maxlen=10)
    def block(self, channel, x, timestamp):
        if np.mean(x * x) <= 10 ** (-45 / 10):
            self.quiet[channel] += len(x)
            return
        onset = self.quiet[channel] >= SR * 0.4
        self.quiet[channel] = 0
        if onset and channel == 0:
            self.pending.append(timestamp)
        elif onset:
            while self.pending and timestamp - self.pending[0] > 10:
                self.pending.popleft()
            if self.pending and self.pending[0] <= timestamp:
                self.latencies.append((timestamp - self.pending.popleft()) * 1000)

class Pipeline:
    def __init__(self, args):
        from translator import Translator
        from voice_converter import VoiceConverter
        self.controls, self.cv = threading.RLock(), threading.Condition()
        self.running = self.muted = self.translate = self.xvc = self.monitor = self.closed = self.session = False
        self.provider, self.lang = getattr(args, "provider", "openai"), getattr(args, "lang", "hi")
        self.voice = self.loaded_voice = self.device = self.capture_at = None
        self.disconnect_reason = self.voice_error = self.error = None
        self.heartbeat_at, self.unload_at = time.monotonic(), None
        self.frames = deque(maxlen=1000 // FRAME_MS)
        self.capture_dropped = self.epoch = self.take = self.voice_revision = 0
        self.peaks = dict(capture=0, playout=0, xvc=0)
        self.onsets = Onsets()
        self.stream_stats, self.xvc_latency = {}, 0
        self.record_dir = getattr(args, "record", None)
        self.record_in, self.record_out = [], []
        self.on_block = getattr(args, "on_block", None)
        self.mic, self.vc, self.translator = VirtualMic(), VoiceConverter(), Translator()
        self.playout = Playout(prebuffer_ms=40, max_ms=300)
        self.output = Output(self.playout, self._output)
        self.file = getattr(args, "input_file", None)
        self.source = FileSource(self._input, str(self.file)) if self.file else Capture(self._input)
    def _input(self, x, timestamp):
        with self.cv:
            if not self.running:
                return
            self.capture_at = timestamp if self.capture_at is None else self.capture_at
            self.onsets.block(0, x, timestamp)
            if self.record_dir:
                self.record_in.append(x.copy())
            if len(self.frames) == self.frames.maxlen:
                self.capture_dropped += FRAME_MS
            self.frames.append(x.copy())
            self.peaks["capture"] = max(self.peaks["capture"], len(self.frames) * FRAME_MS)
            self.cv.notify_all()
    def _output(self, x, timestamp):
        with self.cv:
            if self.running:
                self.onsets.block(1, x, timestamp + self.output.latency_ms / 1000)
            if self.record_dir:
                self.record_out.append(x.copy())
        if self.on_block:
            self.on_block(x, timestamp)
    def _reset(self):
        self.epoch += 1
        self.frames.clear()
        self.playout.clear()
        self.translator.flush()
        self.onsets = Onsets()
        self.stream_stats, self.xvc_latency = {}, 0
        self.error = None
        self.cv.notify_all()
    def _process(self):
        epoch = take = -1
        stream = None
        was_connected = False
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.frames)
                if self.closed:
                    return
                x, muted = self.frames.popleft(), self.muted
                if muted:
                    x = np.zeros_like(x)
                connected = False
                if self.translate and self.session:
                    t = self.translator.status()
                    if t["provider"] == self.provider:
                        self.translator.push(x)
                        connected = t["state"] == "connected"
                if self.translate:
                    x = self.translator.pull() if connected else x[:0]
                changed = epoch != self.epoch or connected != was_connected
                if connected != was_connected:
                    self.playout.clear()
                    self.onsets.pending.clear()
                was_connected, epoch = connected, self.epoch
                new_take, take = take != self.take, self.take
                active = self.xvc and self.vc.ready and bool(self.loaded_voice)
            try:
                if stream is not None and changed:
                    stream.reset()
                stream = None if new_take else stream
                if active:
                    stream = stream if stream is not None else self.vc.stream()
                    if x.size:
                        x = stream.process(x)
                with self.cv:
                    if epoch != self.epoch or self.closed:
                        continue
                    if active:
                        self.stream_stats = dict(stream.stats)
                        self.xvc_latency = stream.latency_ms
                        self.peaks["xvc"] = max(self.peaks["xvc"], self.stream_stats.get("backlog_ms", 0))
                    if x.size:
                        self.playout.write(np.zeros_like(x) if muted else x)
                        self.peaks["playout"] = max(self.peaks["playout"], self.playout.buffered_ms)
                        self.error = None
            except Exception as exc:
                with self.cv:
                    if epoch == self.epoch:
                        self.error = str(exc)
    def _load_voice(self):
        self.vc.load()
        revision = 0
        while self.vc.ready:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.voice_revision != revision)
                if self.closed:
                    return
                revision, requested = self.voice_revision, self.voice
            if not requested:
                continue
            error = None
            try:
                self.vc.set_voice(requested)
                if not self.vc.voice or Path(self.vc.voice).resolve() != Path(requested).resolve():
                    raise ValueError(self.vc.error or "Could not prepare the selected voice")
            except Exception as exc:
                error = str(exc)
            with self.cv:
                if not self.closed and revision == self.voice_revision:
                    self.loaded_voice = requested if error is None else None
                    self.voice_error = error
                    if self.xvc:
                        self._reset()
    def connect(self):
        with self.controls, self.cv:
            self.translator.flush()
            self.translator.connect(self.provider, self.lang)
            self.session, self.disconnect_reason = True, None
    def disconnect(self, reason="user"):
        with self.controls, self.cv:
            self.session, self.disconnect_reason = False, reason
            self.translator.disconnect(reason)
            if self.translate or not self.running:
                self._reset()
            else:
                self.translator.flush()
    def configure(self, **changes):
        with self.controls, self.cv:
            changes = {name: value for name, value in changes.items() if getattr(self, name) != value}
            if not changes:
                return
            for name, value in changes.items():
                setattr(self, name, value)
            if "voice" in changes:
                self.loaded_voice = self.voice_error = None
                self.voice_revision += 1
            self._reset()
            if "translate" in changes or "xvc" in changes:
                # translation arrives in bursts; X-VC emits 320 ms blocks (150 ms prebuffer as in X-VC's live mic)
                self.playout.set_limits(*((200, 3000) if self.translate else (150, 900) if self.xvc else (40, 300)))
            state = self.translator.status().get("state")
            if ("provider" in changes and (self.session or self.running and self.translate)
                    or "translate" in changes and self.running and self.translate
                    and (not self.session or state in {"disconnected", "error"})):
                self.connect()
            elif "lang" in changes and self.session:
                self.translator.set_language(self.lang)
    def set_monitor(self, on):
        with self.controls:
            self.mic.set_monitor(on)
            self.monitor = self.mic.monitor
    def start(self, device=None, *, switch_only=False):
        with self.controls:
            if switch_only and (not self.running or self.file):
                return
            device = None if self.file else device or self.device or default_input()
            if self.running and self.source.running and device == self.device and not (self.file and self.source.done):
                return
            was_running = self.running
            if was_running:
                with self.cv:
                    self.running = False
                self.source.stop()
            with self.cv:
                self.device, self.running = device, True
                self.take, self.capture_at = self.take + 1, None
                self.peaks = dict.fromkeys(self.peaks, 0)
                self._reset()
                if not was_running and self.translate and not self.session:
                    self.connect()
            self.source.start(device)
    def stop(self):
        with self.controls:
            with self.cv:
                self.running = False
            self.disconnect()
            self.source.stop()
    def heartbeat(self, unloading=False):
        with self.cv:
            if unloading:
                self.unload_at = time.monotonic()
            else:
                self.heartbeat_at, self.unload_at = time.monotonic(), None
    def _watchdog(self):
        while True:
            with self.cv:
                if self.cv.wait_for(lambda: self.closed, timeout=0.5):
                    return
            with self.controls, self.cv:
                now = time.monotonic()
                unloaded = self.unload_at is not None and now - self.unload_at >= 3
                if (not self.closed and self.session and (unloaded or now - self.heartbeat_at >= 10)
                        and self.translator.status().get("state") == "connected"):
                    self.disconnect("dashboard closed")
    def metrics(self):
        with self.cv:
            buffered, latencies = self.playout.buffered_ms, self.onsets.latencies
            return dict(translator=self.translator.status(), running=self.running, muted=self.muted,
                translate=self.translate, provider=self.provider, lang=self.lang, xvc=self.xvc,
                loaded_voice=self.loaded_voice, disconnect_reason=self.disconnect_reason,
                e2e_ms=dict(last=latencies[-1] if latencies else None,
                            median=float(np.median(latencies)) if latencies else None, count=len(latencies)),
                algorithmic_ms=buffered + self.xvc_latency, xvc_stats=dict(self.stream_stats),
                capture_at=self.capture_at, capture_ms=len(self.frames) * FRAME_MS, playout_ms=buffered,
                max_backlog_ms=dict(self.peaks),
                capture_dropped_ms=self.capture_dropped, playout_dropped_ms=self.playout.dropped_ms,
                underruns=self.playout.underruns,
                errors=[err for err in (None if self.file else self.source.error, self.output.error,
                                        self.voice_error or self.vc.error, self.error) if err])
    def close(self):
        with self.controls:
            with self.cv:
                if self.closed:
                    return
                self.closed, self.running = True, False
                self.cv.notify_all()
            with ExitStack() as cleanup:
                cleanup.callback(self._save_recording)
                cleanup.callback(self.mic.remove)
                cleanup.callback(self.output.stop)
                cleanup.callback(self.translator.close)
                self.source.stop()
    def _save_recording(self):
        if not self.record_dir:
            return
        directory = Path(self.record_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for name, blocks in (("input", self.record_in), ("output", self.record_out)):
            save_wav(directory / f"{name}.wav", np.concatenate(blocks) if blocks else np.empty(0, np.float32))

def build_pipeline(args) -> Pipeline:
    setup_project()
    pipeline = Pipeline(args)
    atexit.register(pipeline.close)
    try:
        pipeline.mic.create()
        pipeline.output.start()
        targets = [pipeline._process, pipeline._watchdog]
        targets += [pipeline._load_voice] if getattr(args, "load_xvc", True) else []
        for target in targets:
            threading.Thread(target=target, daemon=True).start()
    except BaseException:
        pipeline.close()
        raise
    return pipeline

def voice_choices():
    return [(path.name, str(path)) for path in sorted(VOICES.glob("*"))
            if path.is_file() and not path.name.startswith(".")]

def dashboard(p):
    import gradio as gr
    import pynvml as nvml
    from translator import LANGS
    try:
        nvml.nvmlInit()
        atexit.register(nvml.nvmlShutdown)
        gpu = nvml.nvmlDeviceGetHandleByIndex(0)
    except nvml.NVMLError:
        gpu = None

    def view():
        p.heartbeat()
        m = p.metrics()
        t, e2e, stats = m["translator"], m["e2e_ms"], m["xvc_stats"]
        state = t.get("state", "disconnected")
        billing = " — billing" if state == "connected" else ""
        transport = t.get("transport") or "—"
        provider_name = "GPT" if m["provider"] == "openai" else "Gemini"
        voice_name = Path(m["loaded_voice"]).stem if m["loaded_voice"] else "waiting for voice"
        stages = [("File" if p.file else "Mic", True), (f"{provider_name} translate ({m['lang']})", m["translate"]),
                  (f"X-VC ({voice_name})", m["xvc"] and m["loaded_voice"]), (MIC_DESC, True)]
        route = '<span aria-hidden="true">→</span>'.join(
            f'<span class="lt-chip{"" if on else " lt-bypassed"}">{escape(name)}</span>' for name, on in stages)
        errors = m["errors"] + ([t["error"]] if t.get("error") else [])
        if m["running"] and m["translate"] and (state != "connected" or m["disconnect_reason"]):
            reason = m["disconnect_reason"] or state
            errors.append(f"Translation audio is silent ({reason})")
        alert = f'<div class="lt-alert" role="alert">{escape(" • ".join(errors))}</div>' if errors else ""
        vram = "—"
        if gpu is not None:
            try:
                mem = nvml.nvmlDeviceGetMemoryInfo(gpu)
                vram = f"{mem.used / 2**20:.0f}/{mem.total / 2**20:.0f} MiB"
            except nvml.NVMLError:
                pass
        ms = lambda value: "—" if value is None else f"{value:.0f} ms"
        run = "Muted" if m["running"] and m["muted"] else "Running" if m["running"] else "Stopped"
        rows = [
            ("State", run),
            ("Latency", f"{ms(e2e['last'])} last · {ms(e2e['median'])} median"),
            ("Buffered + X-VC", ms(m["algorithmic_ms"])),
            ("X-VC", f"{stats.get('rtf', 0):.2f} RTF · {ms(stats.get('avg_ms'))} avg · {ms(stats.get('p95_ms'))} p95"),
            ("VRAM", f"{vram} used/total · {p.vc.vram_mb():.0f} MiB reserved by torch"),
            ("Queues", f"{ms(m['capture_ms'])} capture · {ms(m['playout_ms'])} playout · "
                       f"{ms(t.get('in_queue_ms'))}/{ms(t.get('out_queue_ms'))} translator in/out"),
            ("Dropped audio", f"{ms(m['capture_dropped_ms'])} capture · {ms(m['playout_dropped_ms'])} playout"),
            ("Underruns / skips", f"{m['underruns']} underruns · {stats.get('skips', 0)} X-VC skips"),
            ("Reconnects", str(t.get("reconnects", 0))),
        ]
        if transport == "grpc-utterance":
            rows.append(("Translation mode", "Gemini via LLM Foundry: utterance mode, English only"))
        table = "".join(f'<tr><th scope="row">{label}</th><td>{escape(value)}</td></tr>' for label, value in rows)
        color = {"connected": "#15803d", "connecting": "#b45309", "reconnecting": "#b45309", "error": "#b91c1c"}.get(state, "#6b7280")
        badge = (f'<div class="lt-badge" style="--lt-state:{color}"><strong>Translation {escape(state)}{billing}</strong>'
                 f'{" · " + escape(transport) if transport != "—" else ""} · ${t.get("session_cost_usd", 0):.4f} session'
                 f' · ${t.get("total_cost_usd", 0):.4f} / ${t.get("budget_usd", 0):.2f} total / budget</div>')
        status = f'<div class="lt-status">{badge}<div class="lt-route" aria-label="Audio pipeline">{route}</div></div>{alert}'
        return status, f'<table class="lt-metrics">{table}</table>', t.get("in_transcript", ""), t.get("out_transcript", "")
    def inputs(selected=None):
        devices = [(label, name) for name, label in list_inputs()] if not p.file else []
        return dict(choices=devices, value=selected if selected in dict(devices).values()
                    else default_input() if devices else None)
    def upload(path, permission):
        if not permission:
            raise gr.Error("Confirm that you have permission to use this voice.")
        x = decode_to_16k(str(path), max_seconds=30.0)
        if not x.size:
            raise gr.Error("The uploaded file contains no audio")
        VOICES.mkdir(exist_ok=True)
        dest = VOICES / (Path(path).stem + ".wav")
        if dest.exists():
            dest = dest.with_stem(f"{dest.stem}-{uuid4().hex[:8]}")
        save_wav(dest, x)
        p.configure(voice=str(dest))
        return gr.update(choices=voice_choices(), value=str(dest))

    voices = voice_choices()
    p.configure(voice=voices[0][1] if voices else None)
    button = dict(size="sm", elem_classes="lt-button")
    with gr.Blocks(title="Live Translate", analytics_enabled=False) as demo, gr.Column(elem_classes="lt-shell"):
        with gr.Row(elem_id="lt-header"):
            gr.HTML("<h1>Live Translate</h1>", min_width=0, apply_default_css=False)
            start = gr.Button("Start", variant="primary", **button)
            stop = gr.Button("Stop", **button)
            mute = gr.Checkbox(label="Mute", container=False, min_width=0)
        status = gr.HTML(apply_default_css=False)
        with gr.Row(elem_id="lt-body"):
            with gr.Column(min_width=0, elem_classes="lt-controls"):
                with gr.Column(min_width=0, elem_classes="lt-card"):
                    gr.HTML("<h2>Input</h2>", apply_default_css=False)
                    with gr.Row(elem_id="lt-mic"):
                        mic = gr.Dropdown(**inputs(), label="Input mic", interactive=not p.file, container=False, min_width=0)
                        refresh = gr.Button("↻ Refresh", interactive=not p.file, scale=0, **button)
                    monitor = gr.Checkbox(label="Monitor (headphones)", info="Speakers can cause feedback.", container=False)
                with gr.Column(min_width=0, elem_classes="lt-card"):
                    gr.HTML("<h2>Translation</h2>", apply_default_css=False)
                    provider = gr.Radio(PROVIDERS, value=p.provider, label="Provider", container=False)
                    with gr.Row(elem_classes="lt-pair"):
                        translate = gr.Checkbox(label="Enable translation", container=False, min_width=0)
                        language = gr.Dropdown([(name, code) for code, name in LANGS.items()], value=p.lang,
                                               label="Target language", container=False, min_width=0)
                    disconnect = gr.Button("Disconnect translation", variant="stop", **button)
                with gr.Column(min_width=0, elem_classes="lt-card"):
                    gr.HTML("<h2>Voice (X-VC)</h2>", apply_default_css=False)
                    with gr.Row(elem_classes="lt-pair"):
                        xvc = gr.Checkbox(label="Enable X-VC", container=False, min_width=0)
                        voice = gr.Dropdown(voices, value=p.voice, label="Voice", container=False, min_width=0)
                    with gr.Row(elem_classes="lt-pair"):
                        permission = gr.Checkbox(label="I have permission to use this voice", container=False, min_width=0)
                        upload_button = gr.UploadButton("Upload voice", file_types=["audio", "video"], interactive=False,
                                                        **button)
            with gr.Column(min_width=0, elem_classes="lt-controls"):
                with gr.Column(min_width=0, elem_classes="lt-card"):
                    gr.HTML("<h2>Live metrics</h2>", apply_default_css=False)
                    metrics = gr.HTML(apply_default_css=False)
                with gr.Column(min_width=0, elem_classes="lt-card"):
                    gr.HTML("<h2>Transcripts</h2>", apply_default_css=False)
                    transcripts = [gr.Textbox(label=f"{name}", show_label=True, interactive=False, lines=2, max_lines=2,
                                              min_width=0)
                                   for name in ("Input", "Output")]
        refresh.click(lambda selected: gr.update(**inputs(selected)), mic, mic)
        mic.change(lambda device: p.start(device, switch_only=True), mic)
        start.click(p.start, mic)
        stop.click(p.stop)
        disconnect.click(p.disconnect)
        for control, name in [(translate, "translate"), (provider, "provider"), (language, "lang"),
                              (xvc, "xvc"), (voice, "voice"), (mute, "muted")]:
            control.input(lambda value, name=name: p.configure(**{name: value}), control)
        monitor.input(p.set_monitor, monitor)
        permission.input(lambda checked: gr.update(interactive=checked), permission, upload_button)
        upload_button.upload(upload, [upload_button, permission], voice)
        outputs = [status, metrics, *transcripts]
        demo.load(view, outputs=outputs, queue=False, show_progress="hidden")
        gr.Timer(1.0).tick(view, outputs=outputs, queue=False, show_progress="hidden")
        demo.unload(lambda: p.heartbeat(unloading=True))
    return demo

def exit_on_term(signum, _):
    raise SystemExit(128 + signum)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, exit_on_term)
    p = build_pipeline(args)
    try:
        from gradio.themes import Default

        dashboard(p).launch(server_name=args.host, server_port=args.port, share=False, footer_links=[], show_error=True,
                            css=CSS, theme=Default(primary_hue="blue", spacing_size="sm", radius_size="sm"))
    finally:
        p.close()
