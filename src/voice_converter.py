"""Lazy X-VC model wrapper and live streaming windows."""

import gc
import math
import os
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import lfilter, lfilter_zi

from audio_io import SR

# X-VC code: third_party/X-VC by default (see README), or any checkout via XVC_ROOT in .env.
XVC_ROOT = Path(os.environ.get("XVC_ROOT") or Path(__file__).resolve().parents[1] / "third_party" / "X-VC")
if not (XVC_ROOT / "bins" / "infer_utils.py").is_file():
    raise RuntimeError(f"X-VC code not found at {XVC_ROOT}: run scripts/setup.sh or set XVC_ROOT in .env")
sys.path.insert(0, str(XVC_ROOT))

# Live presets measured on an RTX 4050 (chunk/current/future/smooth in ms).
LIVE_PRESETS = {
    "low_latency": dict(chunk=2400, current=320, future=0, smooth=40),   # ~0.5 s delay
    "smooth": dict(chunk=2400, current=480, future=0, smooth=80),        # ~0.7 s delay, fewer seams
}


@dataclass
class LiveParams:
    chunk: int = 2400
    current: int = 320
    future: int = 0
    smooth: int = 40
    prebuffer: int = 150
    gate_db: float = -55.0

    def lengths(self):
        """History, current, smooth and future lengths in samples."""
        hist = self.chunk - self.current - self.smooth - self.future
        if hist < 0:
            raise ValueError("chunk must be >= current + smooth + future")
        return tuple(v * SR // 1000 for v in (hist, self.current, self.smooth, self.future))


class HighPass:
    """Stateful biquad high-pass (same coefficients as torchaudio's highpass_biquad)."""

    def __init__(self, sr, cutoff, q=0.707):
        w0 = 2 * math.pi * cutoff / sr
        alpha, cos = math.sin(w0) / (2 * q), math.cos(w0)
        b = np.array([(1 + cos) / 2, -(1 + cos), (1 + cos) / 2])
        a = np.array([1 + alpha, -2 * cos, 1 - alpha])
        self.b, self.a = b / a[0], a / a[0]
        self.zi = lfilter_zi(self.b, self.a) * 0.0

    def __call__(self, x):
        y, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        return y


class AutoGain:
    """Streaming loudness normalisation (target 0.2, gain 0.1-10), as X-VC's audio_volume_normalize."""

    def __init__(self, window_s=3.0, coeff=0.2):
        self.hist, self.win, self.coeff, self.gain = np.zeros(0, np.float32), int(window_s * SR), coeff, 1.0

    def __call__(self, x):
        self.hist = np.concatenate([self.hist, np.abs(x)])[-self.win:]
        sig = self.hist[self.hist > 0.01]
        if sig.size > 10:
            sig = np.sort(sig)
            lo = int(0.9 * sig.size)
            vol = float(np.mean(sig[lo: max(int(0.99 * sig.size), lo + 1)]))
            self.gain += 0.2 * (float(np.clip(self.coeff / max(vol, 1e-4), 0.1, 10.0)) - self.gain)
        return np.clip(x * self.gain, -1.0, 1.0)


class VoiceConverter:
    """Load X-VC once and share it across streaming windows."""

    def __init__(self, device: int = 0, threads: int = 2, ref_seconds: float = 30.0):
        self.device, self.threads, self.ref_seconds = device, threads, ref_seconds
        self.ready = self.loading = False
        self.error = self.voice = None
        self.gpu = threading.Lock()
        self._load_lock = threading.Lock()
        self._voice_lock = threading.Lock()
        self._conditions = None
        self._cache = OrderedDict()

    def load(self) -> None:
        with self._load_lock:
            if self.ready:
                return
            self.loading, self.error = True, None
            try:
                import torch
                from bins.infer_utils import load_xvc, precompute_conditions, run_stream_chunk_forward
                from models.codec.sac.utils import process_audio

                torch.set_num_threads(self.threads)
                self._cfg, self._model, self._dev = load_xvc(
                    str(XVC_ROOT / "configs" / "xvc.yaml"), "ckpts/xvc.pt", self.device, False,
                )
                self._torch = torch
                self._process_audio = process_audio
                self._precompute = precompute_conditions
                self._forward = run_stream_chunk_forward
                gc.collect()
                self.ready = True
            except Exception as exc:
                self.error = f"X-VC load failed: {type(exc).__name__}: {exc}"
            finally:
                self.loading = False

    def set_voice(self, wav_path: str) -> None:
        with self._voice_lock:
            if not self.ready:
                raise RuntimeError(self.error or "X-VC is not ready")
            try:
                path = Path(wav_path).resolve()
                key = (path, path.stat().st_mtime_ns)
                conditions = self._cache.get(key)
                if conditions is None:
                    wav = self._process_audio(str(path), self._cfg, 1280)
                    wav = wav[:int(self.ref_seconds * SR)]
                    if not len(wav):
                        raise ValueError("voice reference contains no audio")
                    with self.gpu:
                        target = self._torch.from_numpy(wav).float().view(1, 1, -1).to(self._dev)
                        conditions = self._precompute(self._model, target, target)
                    del target

                if self._conditions is None:
                    warmup = np.zeros(sum(LiveParams(**LIVE_PRESETS["low_latency"]).lengths()), np.float32)
                    for _ in range(3):
                        with self.gpu:
                            self._convert(warmup, conditions)

                self._cache[key] = conditions
                self._cache.move_to_end(key)
                if len(self._cache) > 4:
                    self._cache.popitem(last=False)
                with self.gpu:
                    self._conditions, self.voice = conditions, os.fspath(wav_path)
                self.error = None
            except Exception as exc:
                self.error = f"X-VC voice setup failed: {type(exc).__name__}: {exc}"
                raise RuntimeError(self.error) from exc

    def _convert(self, window, conditions):
        x = self._torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32))
        x = x.to(self._dev).view(1, 1, -1)
        with self._torch.inference_mode():
            y = self._forward(self._model, x, *conditions)
            return y[0, 0].float().cpu().numpy()

    def convert_window(self, window: np.ndarray) -> np.ndarray:
        with self.gpu:
            if self._conditions is None:
                raise RuntimeError("set an X-VC voice before converting audio")
            return self._convert(window, self._conditions)

    def stream(self, preset: str = "low_latency") -> "XVCStream":
        return XVCStream(self, LiveParams(**LIVE_PRESETS[preset]))

    def vram_mb(self) -> float:
        if not self.ready or self._dev.type != "cuda":
            return 0.0
        return self._torch.cuda.memory_reserved(self._dev) / 2**20


class XVCStream:
    """Assemble live windows and emit converted current blocks."""

    def __init__(self, vc: VoiceConverter, params: LiveParams, *,
                 highpass_hz: float = 40.0, auto_gain: bool = True):
        self._vc = vc
        self._hist, self._cur, self._smooth, self._future = params.lengths()
        if self._cur <= 0 or not 0 <= self._smooth <= self._cur or self._future < 0:
            raise ValueError("require current > 0, 0 <= smooth <= current, and future >= 0")
        self._win = self._hist + self._cur + self._smooth + self._future
        self.latency_ms = params.current + params.smooth + params.future
        self._current_ms = params.current
        self._gate = 10 ** (params.gate_db / 20)
        self._highpass_hz, self._auto_gain = highpass_hz, auto_gain
        if self._smooth:
            self._fade_in = (0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, self._smooth)))).astype(np.float32)
            self._fade_out = 1 - self._fade_in
        self._lock = threading.Lock()
        self._times = deque(maxlen=100)
        self._stats = dict(steps=0, avg_ms=0.0, p95_ms=0.0, rtf=0.0, skips=0, backlog_ms=0)
        self.reset()

    @property
    def stats(self) -> dict:
        return self._stats.copy()

    def reset(self) -> None:
        with self._lock:
            self._buf = np.zeros(self._hist, np.float32)
            self._tail = None
            self._hp = HighPass(SR, self._highpass_hz) if self._highpass_hz else None
            self._agc = AutoGain() if self._auto_gain else None
            self._stats = dict(self._stats, backlog_ms=0)

    def process(self, x: np.ndarray) -> np.ndarray:
        if not len(x):
            return np.empty(0, np.float32)
        with self._lock:
            if self._hp is not None:
                x = self._hp(x)
            if self._agc is not None:
                x = self._agc(x)
            self._buf = np.concatenate((self._buf, np.asarray(x, dtype=np.float32)))
            skips = self._stats["skips"]
            if len(self._buf) - self._win > SR:
                self._buf = self._buf[-self._win:].copy()
                skips += 1

            out = []
            end = self._hist + self._cur
            while len(self._buf) >= self._win:
                start = time.monotonic()
                window = self._buf[:self._win]
                if np.sqrt(np.mean(window[self._hist:end] ** 2)) < self._gate:
                    piece = np.zeros(self._cur, np.float32)
                    tail = np.zeros(self._smooth, np.float32) if self._smooth else None
                else:
                    y = self._vc.convert_window(window)
                    piece = y[self._hist:end].copy()
                    tail = y[end:end + self._smooth].copy() if self._smooth else None
                if self._tail is not None:
                    piece[:self._smooth] = self._tail * self._fade_out + piece[:self._smooth] * self._fade_in
                self._tail = tail
                out.append(np.clip(piece, -1, 1).astype(np.float32, copy=False))
                self._buf = self._buf[self._cur:]
                self._times.append((time.monotonic() - start) * 1000)

            if not out:
                return np.empty(0, np.float32)
            avg = float(np.mean(self._times))
            self._stats = dict(steps=self._stats["steps"] + len(out), avg_ms=avg,
                               p95_ms=float(np.percentile(self._times, 95)),
                               rtf=avg / self._current_ms, skips=skips,
                               backlog_ms=max(0, len(self._buf) - self._win) * 1000 // SR)
            return np.concatenate(out)
