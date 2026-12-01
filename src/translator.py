"""Streaming speech translation with a local cost ledger."""

import asyncio
import atexit
import base64
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from collections import deque
from contextlib import suppress
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote, quote_plus, urlencode, urlsplit, urlunsplit

import av
import httpx
import numpy as np
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from aiortc.exceptions import OperationError
from aiortc.mediastreams import MediaStreamError
from websockets.asyncio.client import connect as websocket_connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

LANGS = {
    "en": "English", "hi": "Hindi", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "ja": "Japanese", "ko": "Korean",
    "zh": "Chinese", "ar": "Arabic", "ru": "Russian", "bn": "Bengali", "ta": "Tamil",
    "te": "Telugu", "mr": "Marathi", "gu": "Gujarati", "ur": "Urdu",
}
PRICES = {
    "openai": {"connected_per_min": 0.034},
    "gemini": {"in_per_min": 0.0053, "out_per_min": 0.0315},
}

_SR = 16000
_MODELS = {"openai": "gpt-realtime-translate", "gemini": "gemini-3.5-live-translate-preview"}
_TRANSPORTS = {"openai": "webrtc", "gemini": "websocket"}
_GEMINI_PATH = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
_GEMINI_GRPC_PATH = "/gemini/google.ai.generativelanguage.v1beta.GenerativeService/BidiGenerateContent"
_GEMINI_LOG = logging.Logger(__name__ + ".gemini", level=logging.CRITICAL + 1)
_SECRET_PARAM = re.compile(r"(?i)(\b(?:key|access_token)\s*=)[^\s&\"'<>]+")
_BEARER = re.compile(r"(?i)(\bBearer\s+)[^\s,;\"'<>]+")


def _settings():
    values = {}
    path = Path(__file__).resolve().parents[1] / ".env"
    with suppress(FileNotFoundError):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip().removeprefix("export ")
            key, sep, value = line.partition("=")
            if not sep or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", key.strip()):
                continue
            value = value.strip()
            if value.startswith(('"', "'")):
                value = value[1:].split(value[0], 1)[0]
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0]
            values[key.strip()] = value
    values.update(os.environ)
    return values


def _pcm16(x):
    return np.clip(x * 32768, -32768, 32767).astype("<i2").tobytes()


def _from_pcm16(data):
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768


def _gemini_setup(lang, handle=None):
    setup = {
        "model": "models/" + _MODELS["gemini"],
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "translationConfig": {
                "targetLanguageCode": {"zh": "zh-Hans", "pt": "pt-BR"}.get(lang, lang),
                "echoTargetLanguage": False,
            },
        },
    }
    if handle:
        setup["sessionResumption"] = {"handle": handle}
    return {"setup": setup}


def _gemini_audio(x):
    return {"realtimeInput": {"audio": {
        "data": base64.b64encode(_pcm16(x)).decode("ascii"),
        "mimeType": "audio/pcm;rate=16000",
    }}}


def _varint(value):
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _pb(field, value):
    if isinstance(value, int):
        return _varint(field << 3) + _varint(value)
    return _varint(field << 3 | 2) + _varint(len(value)) + value


def _pb_fields(data):
    pos = 0

    def read_varint():
        nonlocal pos
        value = 0
        for shift in range(0, 70, 7):
            if pos == len(data):
                break
            byte = data[pos]
            pos += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ValueError("invalid protobuf varint")

    while pos < len(data):
        field, wire = divmod(read_varint(), 8)
        if wire == 0:
            yield field, read_varint()
            continue
        size = read_varint() if wire == 2 else {1: 8, 5: 4}.get(wire)
        if size is None or pos + size > len(data):
            raise ValueError("invalid protobuf field")
        if wire == 2:
            yield field, data[pos:pos + size]
        pos += size


def _grpc_setup():
    return _pb(1, _pb(1, ("models/" + _MODELS["gemini"]).encode()) +
               _pb(2, _pb(20, 3)) + _pb(10, b"") + _pb(11, b""))


def _grpc_content(raw):
    content = dict(_pb_fields(raw))
    audio = []
    for field, part in _pb_fields(content.get(1, b"")):
        if field == 1:
            inline = dict(_pb_fields(part)).get(3, b"")
            audio.append(dict(_pb_fields(inline)).get(2, b""))
    texts = [dict(_pb_fields(content.get(field, b""))).get(1, b"").decode("utf-8", "replace")
             for field in (6, 7)]
    return audio, texts, bool(content.get(2) or content.get(5))


class _UtteranceVAD:
    def __init__(self):
        self.preroll, self.frames = deque(maxlen=15), []
        self.silence = 0

    def feed(self, frame, now):
        if np.dot(frame, frame) > frame.size * 10 ** (-45 / 10):
            self.last_voice, self.silence = now, 0
            if not self.frames:
                self.frames.extend(self.preroll)
        elif not self.frames:
            self.preroll.append(frame)
            return
        else:
            self.silence += 1
        self.frames.append(frame)
        if self.silence == 25 or len(self.frames) == 500:
            frames, self.frames = self.frames, []
            self.preroll = deque(frames[len(frames) - self.silence:], maxlen=15)
            return np.concatenate(frames), self.last_voice


def _json_message(raw):
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


class _AudioBuffer:
    """A sample-bounded FIFO. Callers synchronize access."""

    def __init__(self, limit):
        self.limit = limit
        self.chunks = deque()
        self.size = 0

    def append(self, x):
        if x.size >= self.limit:
            self.clear()
            x = x[-self.limit:].copy()
        if x.size:
            self.chunks.append(x)
            self.size += x.size
            self._remove(max(0, self.size - self.limit))

    def _remove(self, n, out=None):
        self.size -= n
        offset = 0
        while n:
            chunk = self.chunks.popleft()
            take = min(n, chunk.size)
            if out is not None:
                out[offset:offset + take] = chunk[:take]
            if take < chunk.size:
                self.chunks.appendleft(chunk[take:])
            offset += take
            n -= take

    def take(self, n=None):
        if n is None:
            n = self.size
        out = np.zeros(n, dtype=np.float32)
        self._remove(min(n, self.size), out)
        return out

    def clear(self):
        self.chunks.clear()
        self.size = 0


class _CostLedger:
    """Meter one connected transport and retain completed sessions."""

    def __init__(self, total=0.0, sessions=None):
        self.total = total
        self.sessions = [] if sessions is None else sessions
        self.active = None
        self.in_seconds = None
        self.out_seconds = 0.0

    @classmethod
    def load(cls, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        total = float(data["total_usd"])
        sessions = data.get("sessions", [])
        if not math.isfinite(total) or total < 0 or not isinstance(sessions, list):
            raise ValueError("invalid cost ledger")
        return cls(total, sessions)

    def start(self, provider, lang, now, in_seconds=None):
        self.active = provider, lang, now, datetime.now(timezone.utc).isoformat()
        self.in_seconds = in_seconds
        self.out_seconds = 0.0

    def current(self, now):
        if self.active is None:
            return None
        provider, lang, start, started_at = self.active
        seconds = now - start
        prices = PRICES[provider]
        if provider == "openai":
            usd = prices["connected_per_min"] * seconds / 60
        else:
            in_seconds = seconds if self.in_seconds is None else self.in_seconds
            usd = (prices["in_per_min"] * in_seconds + prices["out_per_min"] * self.out_seconds) / 60
        return dict(provider=provider, lang=lang, started_at=started_at,
                    ended_at=datetime.now(timezone.utc).isoformat(), seconds=seconds, usd=usd)

    def finish(self, now):
        row = self.current(now)
        if row is not None:
            self.sessions.append(row)
            self.total += row["usd"]
            self.active = None
        return row

    def snapshot(self, now):
        current = self.current(now)
        sessions = self.sessions.copy()
        if current is not None:
            sessions.append(current)
        return {"total_usd": self.total + (current["usd"] if current else 0), "sessions": sessions}


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as f:
            temp_path = Path(f.name)
            json.dump(data, f, allow_nan=False)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


class _SessionLost(Exception):
    pass


class _ConfigurationError(Exception):
    pass


class _QueueAudioTrack(MediaStreamTrack):
    """Pace a 48 kHz mono audio frame every 20 ms."""

    kind = "audio"

    def __init__(self, take_input):
        super().__init__()
        from audio_io import StreamResampler

        self._take_input = take_input
        self._resampler_type = StreamResampler
        self._epoch = None
        self._resample = None
        self._pcm = b""
        self._pts = 0
        self._next_frame = None

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        now = time.monotonic()
        if self._next_frame is None or now - self._next_frame > 0.1:
            self._next_frame = now
        await asyncio.sleep(max(0, self._next_frame - now))
        self._next_frame += 0.02
        x, epoch = self._take_input(320)
        if epoch != self._epoch:
            self._epoch = epoch
            self._resample = self._resampler_type(_SR, 48000)
            self._pcm = b""
        self._pcm += _pcm16(self._resample(x))
        data = bytes(1920)
        if len(self._pcm) >= 1920:
            data, self._pcm = self._pcm[:1920], self._pcm[1920:]
        frame = av.AudioFrame(format="s16", layout="mono", samples=960)
        frame.planes[0].update(data)
        frame.sample_rate = 48000
        frame.pts = self._pts
        frame.time_base = Fraction(1, 48000)
        self._pts += 960
        return frame


class Translator:
    """Thread-safe control and audio queues for one translation session."""

    def __init__(self, ledger_path="state/cost.json", budget_usd=None):
        settings = _settings()
        self._budget = float(budget_usd if budget_usd is not None else
                             (settings.get("LT_BUDGET_USD") or 5.0))
        if not math.isfinite(self._budget) or self._budget < 0:
            raise ValueError("translation budget must be a finite nonnegative number")
        self._path = Path(ledger_path).resolve()
        self._ledger_error = None
        try:
            self._ledger = _CostLedger.load(self._path)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            self._ledger = _CostLedger()
            self._ledger_error = "could not read cost ledger"
        self._ledger_read_failed = self._ledger_error is not None
        self._saved_sessions = len(self._ledger.sessions)
        self._last_save = time.monotonic()
        self._token = settings.get("LLMFOUNDRY_TOKEN", "")
        self._base = settings.get("LLMFOUNDRY_BASE_URL", "").rstrip("/")
        self._gemini_key = settings.get("GEMINI_API_KEY", "")
        self._gemini_url = settings.get("GEMINI_WS_URL", "")
        self._ephemeral_key = None
        self._resume_handle = None
        self._lock = threading.Lock()
        self._in = _AudioBuffer(2 * _SR)
        self._out = _AudioBuffer(10 * _SR)
        self._audio_epoch = 0
        self._generation = 0
        self._wanted = False
        self._closed = False
        self._provider = self._lang = None
        self._state = "disconnected"
        self._error = "budget reached" if self._ledger.total >= self._budget else None
        self._reset_stats(time.monotonic())
        self._loop = asyncio.new_event_loop()
        self._wake = asyncio.Event()
        self._thread = threading.Thread(target=self._run_loop, name="translator", daemon=True)
        atexit.register(self._shutdown_at_exit)
        self._thread.start()

    def _reset_stats(self, now):
        self._requested_at = now
        self._connected_s = self._session_usd = 0.0
        self._reconnects = self._connections = 0
        self._utterances = self._dropped_utterances = 0
        self._utterance_latency_s = None
        self._last_audio = self._first_audio = None
        self._in_text = self._out_text = ""
        self._usage = None

    def _redact(self, message):
        message = _SECRET_PARAM.sub(r"\1[redacted]", message)
        message = _BEARER.sub(r"\1[redacted]", message)
        for secret in (self._token, self._gemini_key, self._ephemeral_key):
            if secret:
                for value in {secret, quote(secret, safe=""), quote_plus(secret)}:
                    message = message.replace(value, "[redacted]")
        return message

    def _flush_locked(self):
        self._in.clear()
        self._out.clear()
        self._audio_epoch += 1

    def _settle_locked(self, now):
        row = self._ledger.finish(now)
        if row is not None:
            self._connected_s += row["seconds"]
            self._session_usd += row["usd"]

    def _change_locked(self):
        self._generation += 1
        self._flush_locked()
        self._loop.call_soon_threadsafe(self._wake.set)

    def _stop_locked(self, error=None, now=None):
        self._settle_locked(time.monotonic() if now is None else now)
        self._wanted = False
        self._state = "disconnected"
        self._error = "budget reached" if self._ledger.total >= self._budget else error
        self._change_locked()

    def connect(self, provider: str, lang: str) -> None:
        if provider not in _MODELS:
            raise ValueError("unknown translation provider")
        if not lang:
            raise ValueError("target language is required")
        with self._lock:
            if self._closed:
                return
            now = time.monotonic()
            self._settle_locked(now)
            if self._ledger.total >= self._budget or self._ledger_error:
                self._stop_locked(self._ledger_error, now)
                return
            self._provider, self._lang = provider, lang
            self._wanted = True
            self._state, self._error = "connecting", None
            self._reset_stats(now)
            self._change_locked()

    def disconnect(self, reason: str = "user") -> None:
        with self._lock:
            if not self._closed:
                self._stop_locked(None if reason == "user" else self._redact(reason))

    def set_language(self, lang: str) -> None:
        if not lang:
            raise ValueError("target language is required")
        with self._lock:
            if self._closed or lang == self._lang:
                return
            self._lang = lang
            if self._wanted and self._provider == "gemini":
                self._settle_locked(time.monotonic())
                self._state, self._error = "reconnecting", None
                self._reconnects += 1
                self._change_locked()
            else:
                self._flush_locked()

    def push(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)[-2 * _SR:].copy()
        with self._lock:
            # Only live audio: anything captured while (re)connecting would become permanent extra delay.
            if self._wanted and self._state == "connected":
                self._in.append(x)

    def pull(self) -> np.ndarray:
        with self._lock:
            if self._state == "connected":
                return self._out.take()
        return np.empty(0, dtype=np.float32)

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def status(self) -> dict:
        with self._lock:
            now = time.monotonic()
            row = self._ledger.current(now)
            seconds, usd = (row["seconds"], row["usd"]) if row else (0.0, 0.0)
            transport = ("grpc-utterance" if self._provider == "gemini" and not self._gemini_key
                         else _TRANSPORTS.get(self._provider))
            return {
                "provider": self._provider, "model": _MODELS.get(self._provider), "lang": self._lang,
                "state": self._state, "transport": transport,
                "error": self._error or self._ledger_error, "connected_s": self._connected_s + seconds,
                "session_cost_usd": self._session_usd + usd, "total_cost_usd": self._ledger.total + usd,
                "budget_usd": self._budget, "reconnects": self._reconnects,
                "in_transcript": self._redact(self._in_text)[-300:],
                "out_transcript": self._redact(self._out_text)[-300:],
                "last_audio_age_s": now - self._last_audio if self._last_audio is not None else None,
                "first_audio_s": self._first_audio, "usage": deepcopy(self._usage),
                "utterances": self._utterances, "dropped_utterances": self._dropped_utterances,
                "utterance_latency_s": self._utterance_latency_s,
                "in_queue_ms": self._in.size * 1000 / _SR, "out_queue_ms": self._out.size * 1000 / _SR,
            }

    def close(self) -> None:
        """Shut down: close the session, write the ledger, and wait (max 5 s) for the worker to finish
        so the WebRTC close does not race with interpreter shutdown."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._stop_locked(self._error)
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=5)

    def _shutdown_at_exit(self):
        self.close()
        self._thread.join()

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._run())
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
        finally:
            self._loop.close()
            atexit.unregister(self._shutdown_at_exit)

    async def _run(self):
        meter = asyncio.create_task(self._meter())
        try:
            while True:
                self._wake.clear()
                with self._lock:
                    if self._closed:
                        break
                    generation, provider, wanted = self._generation, self._provider, self._wanted
                if not wanted:
                    self._save_ledger_if_settled()
                    await self._wake.wait()
                    continue
                worker = asyncio.create_task(self._connect_loop(generation, provider))
                changed = asyncio.create_task(self._wait_for_change(generation))
                try:
                    await asyncio.wait((worker, changed), return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not changed.done():
                        changed.cancel()
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, changed, return_exceptions=True)
                self._save_ledger_if_settled()
        finally:
            meter.cancel()
            await asyncio.gather(meter, return_exceptions=True)
            self._save_ledger()

    async def _wait_for_change(self, generation):
        while True:
            self._wake.clear()
            with self._lock:
                if generation != self._generation:
                    return
            await self._wake.wait()

    async def _meter(self):
        while True:
            await asyncio.sleep(0.1)
            now = time.monotonic()
            with self._lock:
                row = self._ledger.current(now)
                total = self._ledger.total + (row["usd"] if row else 0)
                if self._wanted and total >= self._budget:
                    self._stop_locked("budget reached", now)
                due = row is not None and now - self._last_save >= 5
            if due:
                self._save_ledger()
            else:
                self._save_ledger_if_settled()

    def _save_ledger_if_settled(self):
        with self._lock:
            dirty = self._saved_sessions != len(self._ledger.sessions)
            retry_due = not self._ledger_error or time.monotonic() - self._last_save >= 5
        if dirty and retry_due:
            self._save_ledger()

    def _save_ledger(self):
        with self._lock:
            if self._ledger_read_failed:
                return
            sessions = len(self._ledger.sessions)
            self._last_save = time.monotonic()
            data = self._ledger.snapshot(self._last_save)
        try:
            _write_json(self._path, data)
        except (OSError, ValueError):
            with self._lock:
                self._ledger_error = "could not write cost ledger"
                if self._wanted:
                    self._stop_locked(self._ledger_error)
        else:
            with self._lock:
                self._saved_sessions = sessions
                if self._error == self._ledger_error:
                    self._error = None
                self._ledger_error = None

    async def _connect_loop(self, generation, provider):
        self._resume_handle = None
        run = self._openai if provider == "openai" else self._gemini
        failures = 0
        backoff = 1
        while True:
            with self._lock:
                if generation != self._generation:
                    return
                if self._ledger.total >= self._budget:
                    self._stop_locked("budget reached")
                    return
                lang = self._lang
                connections = self._connections
            permanent = False
            try:
                await run(generation, lang)
                return
            except _ConfigurationError as exc:
                error, permanent = str(exc), True
            except _SessionLost as exc:
                error = str(exc)
            except asyncio.TimeoutError:
                error = f"{provider} connection timed out"
            except Exception as exc:
                error = f"{provider} connection failed ({type(exc).__name__})"
            with self._lock:
                if generation != self._generation:
                    return
                self._error = self._redact(error)
                if self._connections != connections:
                    failures, backoff = 0, 1
                else:
                    failures += 1
                if permanent or failures >= 5:
                    self._wanted = False
                    self._state = "error"
                    self._flush_locked()
                    return
                self._state = "reconnecting"
            await asyncio.sleep(backoff)
            backoff = min(8, backoff * 2)
            with self._lock:
                if generation == self._generation:
                    self._reconnects += 1

    def _connected(self, generation, lang, in_seconds=None):
        with self._lock:
            if generation != self._generation:
                return False
            now = time.monotonic()
            if self._ledger.total >= self._budget:
                self._stop_locked("budget reached", now)
                return False
            self._ledger.start(self._provider, lang, now, in_seconds)
            self._connections += 1
            self._state, self._error = "connected", None
            return True

    def _end_attempt(self, generation):
        with self._lock:
            if generation == self._generation and self._state == "connected":
                self._settle_locked(time.monotonic())
                self._state = "reconnecting"
                self._flush_locked()

    def _take_input(self, generation, n):
        with self._lock:
            epoch = self._audio_epoch
            if generation == self._generation and self._state == "connected":
                if self._in.size > 0.3 * _SR:  # sender fell behind: drop stale audio, keep the newest 100 ms
                    self._in._remove(self._in.size - _SR // 10)
                return self._in.take(n), epoch
        return np.zeros(n, dtype=np.float32), epoch

    def _receive_audio(self, generation, x, out_seconds=0.0, *, epoch=None, utterance_end=None):
        with self._lock:
            if generation != self._generation or self._state != "connected":
                return
            self._ledger.out_seconds += out_seconds
            if epoch is not None and epoch != self._audio_epoch:
                return
            if utterance_end is not None:
                self._utterance_latency_s = time.monotonic() - utterance_end
            if x.size:
                now = time.monotonic()
                self._last_audio = now
                if self._first_audio is None:
                    self._first_audio = now - self._requested_at
                self._out.append(np.clip(x, -1, 1))

    def _transcript(self, generation, incoming, delta, *, epoch=None):
        if not isinstance(delta, str):
            return
        with self._lock:
            if generation == self._generation and epoch in (None, self._audio_epoch):
                if incoming:
                    self._in_text = self._redact(self._in_text + delta)[-600:]
                else:
                    self._out_text = self._redact(self._out_text + delta)[-600:]

    async def _openai_answer(self, peer, lang):
        root = self._base + "/openai/v1/realtime/translations"
        auth = {"Authorization": f"Bearer {self._token}"}
        async with httpx.AsyncClient(timeout=10) as client:
            self._ephemeral_key = None
            try:
                secret = await client.post(root + "/client_secrets", headers=auth, json={"session": {
                    "model": _MODELS["openai"], "audio": {"output": {"language": lang}},
                }})
                if secret.status_code == 200:
                    value = secret.json().get("value")
                    if isinstance(value, str) and value:
                        self._ephemeral_key = value
            except (httpx.HTTPError, ValueError, AttributeError):
                pass

            await peer.setLocalDescription(await peer.createOffer())
            url = root + "/calls"
            headers = {"Content-Type": "application/sdp"}
            sdp = peer.localDescription.sdp.encode("utf-8")
            if self._ephemeral_key:
                try:
                    answer = await client.post(url, headers={
                        **headers, "Authorization": f"Bearer {self._ephemeral_key}",
                    }, content=sdp)
                    if answer.status_code == 201:
                        await peer.setRemoteDescription(RTCSessionDescription(sdp=answer.text, type="answer"))
                        return True
                except (httpx.HTTPError, ValueError, OperationError):
                    pass
            answer = await client.post(url, params={"model": _MODELS["openai"]},
                                       headers={**headers, **auth}, content=sdp)
            if answer.status_code != 201:
                raise _SessionLost(f"OpenAI translation call returned HTTP {answer.status_code}")
            await peer.setRemoteDescription(RTCSessionDescription(sdp=answer.text, type="answer"))
            return False

    async def _openai(self, generation, lang):
        if not self._base or not self._token:
            raise _ConfigurationError("Set LLMFOUNDRY_BASE_URL and LLMFOUNDRY_TOKEN in .env for OpenAI")
        track = _QueueAudioTrack(lambda n: self._take_input(generation, n))
        peer = RTCPeerConnection()
        peer.addTrack(track)
        channel = peer.createDataChannel("oai-events")
        ready, ended, close_ack = asyncio.Event(), asyncio.Event(), asyncio.Event()
        end_reason = "OpenAI WebRTC connection closed"
        reader = None

        def lost(reason):
            nonlocal end_reason
            if not ended.is_set():
                end_reason = reason
                ended.set()
                ready.set()

        @channel.on("open")
        @peer.on("connectionstatechange")
        def check_ready():
            if peer.connectionState in {"failed", "closed"}:
                lost("OpenAI WebRTC connection " + peer.connectionState)
            elif peer.connectionState == "connected" and channel.readyState == "open":
                ready.set()

        @channel.on("close")
        def channel_closed():
            close_ack.set()
            lost("OpenAI data channel closed")

        @channel.on("message")
        def message(raw):
            event = _json_message(raw)
            kind = event.get("type")
            if kind in ("session.closed", "session.expired"):
                close_ack.set()
                lost("OpenAI translation " + kind.replace(".", " "))
            elif kind in ("session.created", "session.updated"):
                with self._lock:
                    if generation == self._generation:
                        self._error = None
            elif kind in ("session.output_transcript.delta", "session.input_transcript.delta"):
                self._transcript(generation, kind == "session.input_transcript.delta", event.get("delta"))
            elif kind == "error" and isinstance(event.get("error"), dict):
                detail = event["error"]
                error = str(detail.get("message") or detail.get("code") or "OpenAI session error")
                description = f"{error} {detail.get('code', '')} {detail.get('type', '')}".lower()
                if ("expir" in description and "session" in description) or "max_session_duration" in description:
                    lost("OpenAI translation session expired")
                else:
                    with self._lock:
                        if generation == self._generation:
                            self._error = self._redact(error)[:300]

        async def read_audio(remote):
            try:
                resample = av.AudioResampler(format="s16", layout="mono", rate=_SR)
                while True:
                    for frame in resample.resample(await remote.recv()):
                        self._receive_audio(generation, _from_pcm16(bytes(frame.planes[0])[:frame.samples * 2]))
            except Exception:
                lost("OpenAI remote audio track ended")

        @peer.on("track")
        def remote_track(remote):
            nonlocal reader
            if remote.kind == "audio" and reader is None:
                reader = asyncio.create_task(read_audio(remote))

        async def close_peer():
            try:
                if channel.readyState == "open" and not ended.is_set():
                    with suppress(Exception):
                        channel.send(json.dumps({"type": "session.close"}))
                        await asyncio.wait_for(close_ack.wait(), 1)
            finally:
                if reader is not None:
                    reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                await peer.close()

        try:
            configured = await asyncio.wait_for(self._openai_answer(peer, lang), 40)
            check_ready()
            await asyncio.wait_for(ready.wait(), 20)
            if not ended.is_set() and self._connected(generation, lang):
                applied_lang = lang if configured else None
                while not ended.is_set():
                    with self._lock:
                        target = self._lang if generation == self._generation else lang
                    if target != applied_lang:
                        channel.send(json.dumps({"type": "session.update", "session": {
                            "audio": {"output": {"language": target}},
                        }}))
                        applied_lang = target
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(ended.wait(), 0.1)
            if ended.is_set():
                raise _SessionLost(end_reason)
        finally:
            self._end_attempt(generation)
            closing = asyncio.create_task(close_peer())
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError:
                await closing
                raise

    async def _grpc_capture(self, generation, queue, ready):
        epoch, next_frame = None, time.monotonic()
        while True:
            x, current_epoch = self._take_input(generation, 320)
            if epoch != current_epoch:
                vad, epoch = _UtteranceVAD(), current_epoch
                queue.clear()
            utterance = vad.feed(x, time.monotonic())
            if utterance is not None:
                if len(queue) == queue.maxlen:
                    with self._lock:
                        if generation == self._generation:
                            self._dropped_utterances += 1
                queue.append((epoch, *utterance))
                ready.set()
            next_frame = max(next_frame + 0.02, time.monotonic())
            await asyncio.sleep(max(0, next_frame - time.monotonic()))

    async def _grpc_utterance(self, rpc, metadata, setup, generation, epoch, x, ended, got_audio=None):
        from audio_io import StreamResampler

        def requests():
            yield setup
            for offset in range(0, x.size, 1600):
                chunk = x[offset:offset + 1600]
                blob = _pb(1, b"audio/pcm;rate=16000") + _pb(2, _pcm16(chunk))
                yield _pb(3, _pb(2, blob))
                # grpcio advances the iterator after a successful write.
                with self._lock:
                    if generation == self._generation:
                        self._ledger.in_seconds += chunk.size / _SR
            yield _pb(3, _pb(3, 1))

        resample = StreamResampler(24000, _SR)
        call = rpc(requests(), timeout=30, metadata=metadata)
        try:
            # One utterance can hold several sentences, which Gemini answers as several turns.
            # After a turn_complete keep reading until the stream ends or stays idle for 1.5 s.
            import grpc
            grace = None
            while True:
                try:
                    raw = await (asyncio.wait_for(call.read(), grace) if grace else call.read())
                except asyncio.TimeoutError:
                    break
                if raw is grpc.aio.EOF:
                    break
                content = dict(_pb_fields(raw)).get(3)
                if content is None:
                    continue
                audio, (incoming, outgoing), done = _grpc_content(content)
                self._transcript(generation, True, incoming, epoch=epoch)
                self._transcript(generation, False, outgoing, epoch=epoch)
                for pcm in filter(None, audio):
                    samples = _from_pcm16(pcm)
                    self._receive_audio(generation, resample(samples), samples.size / 24000,
                                        epoch=epoch, utterance_end=ended)
                    ended = None
                    if got_audio is not None:
                        got_audio.append(True)
                grace = 1.5 if done else grace
        finally:
            call.cancel()
            if ended is None:
                # StreamResampler exposes no public end-of-stream operation.
                tail = resample._stream.resample_chunk(np.empty(0, dtype=np.float32), last=True)
                self._receive_audio(generation, tail, epoch=epoch)

    async def _gemini_grpc(self, generation, lang):
        import grpc

        if lang != "en":
            raise _ConfigurationError("Gemini via LLM Foundry (gRPC) can only translate into English; "
                                      "set GEMINI_API_KEY in .env for other target languages")
        host = urlsplit(self._base).netloc
        if not host or not self._token:
            raise _ConfigurationError("Set LLMFOUNDRY_BASE_URL and LLMFOUNDRY_TOKEN in .env for Gemini gRPC")

        def rpc_error(exc):
            code = exc.code()
            error = self._redact(f"Gemini gRPC {code.name}: {exc.details()}")[:300]
            if code in (grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED, grpc.StatusCode.NOT_FOUND):
                raise _ConfigurationError(error) from None
            return error

        setup, metadata = _grpc_setup(), [("authorization", f"Bearer {self._token}")]
        async with grpc.aio.secure_channel(f"{host}:443", grpc.ssl_channel_credentials()) as channel:
            rpc = channel.stream_stream(_GEMINI_GRPC_PATH, response_deserializer=lambda data: data)
            probe = rpc(iter((setup,)), timeout=10, metadata=metadata)
            try:
                async for raw in probe:
                    if 2 in dict(_pb_fields(raw)):
                        break
                else:
                    raise _SessionLost("Gemini gRPC probe ended before setup completed")
            except grpc.aio.AioRpcError as exc:
                raise _SessionLost(rpc_error(exc)) from None
            finally:
                probe.cancel()
            if not self._connected(generation, lang, in_seconds=0.0):
                return
            queue, ready = deque(maxlen=4), asyncio.Event()
            capture = asyncio.create_task(self._grpc_capture(generation, queue, ready))
            unavailable = 0
            try:
                while True:
                    if not queue:
                        ready.clear()
                        await ready.wait()
                        continue
                    epoch, audio, ended = queue.popleft()
                    with self._lock:
                        if generation != self._generation or epoch != self._audio_epoch:
                            continue
                        self._utterances += 1
                    error = None
                    try:
                        got_audio = []
                        try:
                            await self._grpc_utterance(rpc, metadata, setup, generation, epoch, audio, ended, got_audio)
                        except grpc.aio.AioRpcError as exc:
                            # the proxy sometimes drops a stream ("Stream removed"); retry once if nothing was played yet
                            if (got_audio or exc.code() != grpc.StatusCode.UNKNOWN
                                    or "Stream removed" not in (exc.details() or "")):
                                raise
                            await self._grpc_utterance(rpc, metadata, setup, generation, epoch, audio, ended)
                        unavailable = 0
                    except grpc.aio.AioRpcError as exc:
                        error = rpc_error(exc)
                        unavailable = unavailable + 1 if exc.code() == grpc.StatusCode.UNAVAILABLE else 0
                        if unavailable == 3:
                            raise _SessionLost(error) from None
                    with self._lock:
                        if generation == self._generation:
                            self._error = error
            finally:
                self._end_attempt(generation)
                capture.cancel()
                await asyncio.gather(capture, return_exceptions=True)

    async def _gemini_send(self, ws, generation):
        next_frame = time.monotonic()
        while True:
            x, _ = self._take_input(generation, _SR // 10)
            await ws.send(json.dumps(_gemini_audio(x)))
            next_frame = max(next_frame + 0.1, time.monotonic())
            await asyncio.sleep(max(0, next_frame - time.monotonic()))

    def _gemini_message(self, generation, event, resample):
        if isinstance(event.get("usageMetadata"), dict):
            with self._lock:
                if generation == self._generation:
                    self._usage = event["usageMetadata"]
        resume = event.get("sessionResumptionUpdate") or {}
        handle = resume.get("newHandle")
        if resume.get("resumable") and handle:
            self._resume_handle = handle
        content = event.get("serverContent") or {}
        self._transcript(generation, True, (content.get("inputTranscription") or {}).get("text"))
        self._transcript(generation, False, (content.get("outputTranscription") or {}).get("text"))
        for part in (content.get("modelTurn") or {}).get("parts") or []:
            data = (part.get("inlineData") or {}).get("data")
            if data:
                pcm = base64.b64decode(data)
                x = _from_pcm16(pcm)
                self._receive_audio(generation, resample(x), x.size / 24000)
        if "goAway" in event:
            raise _SessionLost("Gemini Live requested a reconnect")

    async def _gemini(self, generation, lang):
        if not self._gemini_key:
            return await self._gemini_grpc(generation, lang)

        from audio_io import StreamResampler

        resample = StreamResampler(24000, _SR)
        url = self._gemini_url or "wss://generativelanguage.googleapis.com" + _GEMINI_PATH
        scheme, host, path, query, _ = urlsplit(url)
        key = urlencode({"key": self._gemini_key})
        url = urlunsplit((scheme, host, path, "&".join(filter(None, (query, key))), ""))
        try:
            async with websocket_connect(url, logger=_GEMINI_LOG,
                                         open_timeout=10, close_timeout=1) as ws:
                handle = self._resume_handle

                async def setup():
                    await ws.send(json.dumps(_gemini_setup(lang, handle)))
                    while True:
                        event = _json_message(await ws.recv())
                        if "setupComplete" in event:
                            return event
                        self._gemini_message(generation, event, resample)

                try:
                    opening_event = await asyncio.wait_for(setup(), 10)
                except ConnectionClosed as exc:
                    if handle and exc.rcvd and exc.rcvd.code in {1007, 1008}:
                        self._resume_handle = None
                    raise
                if not self._connected(generation, lang):
                    return

                async def receive():
                    self._gemini_message(generation, opening_event, resample)
                    while True:
                        self._gemini_message(generation, _json_message(await ws.recv()), resample)

                sender = asyncio.create_task(self._gemini_send(ws, generation))
                receiver = asyncio.create_task(receive())
                try:
                    done, _ = await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                finally:
                    self._end_attempt(generation)
                    for task in (sender, receiver):
                        task.cancel()
                    await asyncio.gather(sender, receiver, return_exceptions=True)
        except InvalidStatus as exc:
            raise _SessionLost(f"Gemini WebSocket upgrade returned HTTP {exc.response.status_code}") from None
        except ConnectionClosed as exc:
            code = f" ({exc.rcvd.code})" if exc.rcvd else ""
            raise _SessionLost("Gemini WebSocket closed" + code) from None
        except OSError:
            raise _SessionLost("Gemini WebSocket connection failed") from None


if __name__ == "__main__":
    ledger = _CostLedger(total=0.25)
    ledger.start("openai", "hi", 100.0)
    assert math.isclose(ledger.snapshot(130.0)["total_usd"], 0.25 + 0.017)
    ledger.finish(160.0)
    ledger.start("gemini", "zh", 170.0)
    ledger.out_seconds = 30.0
    checkpoint = json.loads(json.dumps(ledger.snapshot(230.0)))
    assert math.isclose(checkpoint["total_usd"], 0.25 + 0.034 + 0.0053 + 0.0315 / 2)
    assert checkpoint["sessions"][1]["seconds"] == 60.0
    assert len(ledger.sessions) == 1
    assert datetime.fromisoformat(ledger.finish(230.0)["ended_at"]).utcoffset().total_seconds() == 0
    ledger.start("gemini", "en", 240.0, in_seconds=15.0)
    ledger.out_seconds = 30.0
    assert math.isclose(ledger.current(360.0)["usd"], 0.0053 / 4 + 0.0315 / 2)

    setup = _gemini_setup("zh")["setup"]
    assert setup == {
        "model": "models/gemini-3.5-live-translate-preview",
        "inputAudioTranscription": {}, "outputAudioTranscription": {},
        "generationConfig": {"responseModalities": ["AUDIO"], "translationConfig": {
            "targetLanguageCode": "zh-Hans", "echoTargetLanguage": False,
        }},
    }
    assert _gemini_setup("pt", "resume")["setup"]["sessionResumption"] == {"handle": "resume"}
    audio = _gemini_audio(np.array([-1, 0, 1], dtype=np.float32))["realtimeInput"]["audio"]
    assert audio["mimeType"] == "audio/pcm;rate=16000"
    assert base64.b64decode(audio["data"]) == b"\x00\x80\x00\x00\xff\x7f"

    pcm = b"\x00\x01" * 2400
    part = _pb(3, _pb(1, b"audio/pcm;rate=24000") + _pb(2, pcm))
    response = _pb(3, _pb(1, _pb(1, part)) + _pb(6, _pb(1, b"hola")) +
                   _pb(7, _pb(1, b"hello")) + _pb(2, 1))
    unknown = _pb(50, 300) + _pb(51, b"skip") + _varint(52 << 3 | 1) + bytes(8) + _varint(53 << 3 | 5) + bytes(4)
    assert _grpc_content(dict(_pb_fields(unknown + response))[3]) == ([pcm], ["hola", "hello"], True)

    vad, segments = _UtteranceVAD(), []
    for i, level in enumerate([0.] * 15 + ([0.1] * 10 + [0.] * 35) * 2):
        segment = vad.feed(np.full(320, level, dtype=np.float32), i * 0.02)
        if segment is not None:
            segments.append(segment)
    assert len(segments) == 2
    for (samples, end), last_voice in zip(segments, (24, 69)):
        assert samples.size == (15 + 10 + 25) * 320 and math.isclose(end, last_voice * 0.02)
        assert not samples[:4800].any() and samples[4800:8000].all() and not samples[8000:].any()
    print("Offline cost ledger, Gemini message, and utterance VAD checks passed")
