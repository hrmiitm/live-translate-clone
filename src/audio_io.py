"""16 kHz audio I/O and buffering for the live pipeline."""

import json
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

SR = 16000
FRAME = 320
SINK = "lt_out"
MIC = "lt_mic"
MIC_DESC = "LiveTranslate_Mic"

_PCM_ARGS = (f"--rate={SR}", "--channels=1", "--format=float32le", "--raw")
_PCM_DTYPE = np.dtype("<f4")
_FRAME_BYTES = FRAME * _PCM_DTYPE.itemsize


def _pactl(*args):
    command = ("pactl", *args)
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")
        raise RuntimeError(f"{' '.join(command)}: {detail.strip()}") from exc


def _is_input(name):
    return bool(name) and name not in (SINK, MIC) and not (
        name.endswith(".monitor") or name.startswith("xvc_")
    )


def list_inputs() -> list[tuple[str, str]]:
    try:
        sources = json.loads(_pactl("-f", "json", "list", "sources"))
    except ValueError as exc:
        raise RuntimeError(f"pactl returned invalid source JSON: {exc}") from exc
    return [(s["name"], s.get("description") or s["name"])
            for s in sources if _is_input(s["name"])]


def default_input() -> str:
    try:
        name = _pactl("get-default-source")
    except RuntimeError:
        name = ""
    if _is_input(name):
        return name
    inputs = list_inputs()
    return inputs[0][0] if inputs else ""


class VirtualMic:
    """Own the PipeWire PulseAudio modules for the virtual microphone."""

    def __init__(self):
        runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        self._state = Path(runtime) / "live-translate" / "mods.json"
        self._mods = {}
        self._lock = threading.Lock()
        self.error = None

    @property
    def monitor(self) -> bool:
        return "monitor" in self._mods

    def _save(self):
        if self._mods:
            self._state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            pending = self._state.with_suffix(".tmp")
            pending.write_text(json.dumps(self._mods), encoding="utf-8")
            pending.replace(self._state)
        else:
            self._state.unlink(missing_ok=True)

    def _load(self, key, module, *args):
        self._mods[key] = _pactl("load-module", module, *args)
        try:
            self._save()
        except OSError as exc:
            try:
                _pactl("unload-module", self._mods[key])
                del self._mods[key]
            except RuntimeError as cleanup:
                raise RuntimeError(f"{exc}\n{cleanup}") from exc
            raise

    def _remove_stale(self):
        try:
            saved = json.loads(self._state.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            saved = {}
        monitor_id = str(saved.get("monitor")) if isinstance(saved, dict) else ""
        modules = [line.split(maxsplit=2)
                   for line in _pactl("list", "short", "modules").splitlines()]
        # IDs can be reused after a server restart. Check module arguments as well.
        for kind, arg in (("module-loopback", f"source={SINK}.monitor"),
                          ("module-remap-source", f"source_name={MIC}"),
                          ("module-null-sink", f"sink_name={SINK}")):
            for module_id, module, args in (m for m in modules if len(m) == 3):
                if module == kind and arg in args.split():
                    if kind != "module-loopback" or module_id == monitor_id:
                        _pactl("unload-module", module_id)
        self._state.unlink(missing_ok=True)

    def _remove_modules(self):
        errors = []
        if self._mods:
            for key in ("monitor", "source", "sink"):
                if key in self._mods:
                    try:
                        _pactl("unload-module", self._mods[key])
                        del self._mods[key]
                    except RuntimeError as exc:
                        errors.append(str(exc))
            try:
                self._save()
            except OSError as exc:
                errors.append(str(exc))
        return errors

    def create(self) -> None:
        with self._lock:
            if "sink" in self._mods and "source" in self._mods:
                return
            self.error = None
            try:
                sink = _pactl("get-default-sink")
                source = _pactl("get-default-source")
                try:
                    self._remove_stale()
                    self._mods.clear()
                    self._load("sink", "module-null-sink", f"sink_name={SINK}", f"rate={SR}",
                               "channels=1", "channel_map=mono")
                    self._load("source", "module-remap-source", f"master={SINK}.monitor",
                               f"source_name={MIC}", f"source_properties=device.description={MIC_DESC}")
                finally:
                    errors = []
                    for kind, name in (("sink", sink), ("source", source)):
                        try:
                            _pactl(f"set-default-{kind}", name)
                        except RuntimeError as exc:
                            errors.append(str(exc))
                    if errors:
                        raise RuntimeError("\n".join(errors))
            except (OSError, RuntimeError) as exc:
                self.error = "\n".join([str(exc), *self._remove_modules()])
                raise RuntimeError(self.error) from exc

    def remove(self) -> None:
        with self._lock:
            self.error = "\n".join(self._remove_modules()) or None

    def set_monitor(self, on: bool) -> None:
        with self._lock:
            if on == self.monitor:
                return
            self.error = None
            try:
                if on:
                    if "source" not in self._mods:
                        raise RuntimeError("create the virtual microphone before enabling monitoring")
                    sink = _pactl("get-default-sink")
                    self._load("monitor", "module-loopback", f"source={SINK}.monitor",
                               f"sink={sink}", "latency_msec=60")
                else:
                    _pactl("unload-module", self._mods["monitor"])
                    del self._mods["monitor"]
                    self._save()
            except (OSError, RuntimeError) as exc:
                self.error = str(exc)
                raise RuntimeError(self.error) from exc


def _terminate(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Capture:
    """Read fixed-size physical microphone frames from parec."""

    def __init__(self, on_frame):
        self.on_frame = on_frame
        self.device = self.error = None
        self._proc = self._thread = None
        self._stop = threading.Event()
        self._lock = threading.RLock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, device: str) -> None:
        with self._lock:
            if self.running and self.device == device:
                return
            self.stop()
            self.device, self.error = device, None
            if not device:
                self.error = "no physical microphone selected"
                return
            self._stop.clear()
            try:
                self._proc = subprocess.Popen(
                    ("parec", f"--device={device}", *_PCM_ARGS, "--latency-msec=20"),
                    stdout=subprocess.PIPE,
                )
            except OSError as exc:
                self.error = f"could not start parec: {exc}"
                return
            self._thread = threading.Thread(target=self._read, args=(self._proc,), daemon=True)
            self._thread.start()

    def _read(self, proc):
        try:
            while not self._stop.is_set():
                data = proc.stdout.read(_FRAME_BYTES)
                stamp = time.monotonic()
                if self._stop.is_set():
                    break
                if len(data) != _FRAME_BYTES:
                    raise RuntimeError("parec stopped before delivering a complete frame")
                self.on_frame(np.frombuffer(data, dtype=_PCM_DTYPE).astype(np.float32), stamp)
        except Exception as exc:
            if not self._stop.is_set():
                self.error = f"capture: {exc}"
        finally:
            _terminate(proc)
            proc.stdout.close()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            if self._proc is not None:
                _terminate(self._proc)
                self._thread.join()
                self._proc = self._thread = None


class FileSource:
    """Replay a file as timestamped 20 ms capture frames."""

    def __init__(self, on_frame, path: str, loop: bool = False,
                 lead_silence_s: float = 1.0, tail_silence_s: float = 6.0):
        self.on_frame, self.path, self.loop = on_frame, path, loop
        self._lead = round(lead_silence_s * SR)
        self._tail = round(tail_silence_s * SR)
        self.device = self.error = None
        self.done = False
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.RLock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, device=None) -> None:
        with self._lock:
            self.stop()
            self.device, self.error, self.done = device, None, False
            try:
                audio = decode_to_16k(self.path)
                if not len(audio):
                    raise ValueError("file contains no audio")
                padding = -(self._lead + len(audio) + self._tail) % FRAME
                audio = np.pad(audio, (self._lead, self._tail + padding))
            except (OSError, ValueError, RuntimeError) as exc:
                self.error = f"file capture: {exc}"
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, args=(audio,), daemon=True)
            self._thread.start()

    def _run(self, audio):
        start = time.monotonic()
        emitted = 0
        try:
            while True:
                for offset in range(0, len(audio), FRAME):
                    deadline = start + emitted / SR
                    if self._stop.wait(max(0, deadline - time.monotonic())):
                        return
                    self.on_frame(audio[offset:offset + FRAME].copy(), time.monotonic())
                    emitted += FRAME
                if not self.loop:
                    self.done = not self._stop.wait(max(0, start + emitted / SR - time.monotonic()))
                    return
        except Exception as exc:
            self.error = f"file capture: {exc}"

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            if self._thread is not None:
                self._thread.join()
                self._thread = None


class Playout:
    """Thread-safe jitter buffer with bounded latency and rebuffering."""

    def __init__(self, prebuffer_ms=60, max_ms=400):
        self._lock = threading.Lock()
        self._chunks = deque()
        self._size = self._dropped = self._underruns = 0
        self._priming = True
        self.set_limits(prebuffer_ms, max_ms)

    @property
    def buffered_ms(self) -> float:
        with self._lock:
            return self._size * 1000 / SR

    @property
    def dropped_ms(self) -> float:
        with self._lock:
            return self._dropped * 1000 / SR

    @property
    def underruns(self) -> int:
        with self._lock:
            return self._underruns

    def _take(self, n, out=None):
        self._size -= n
        offset = 0
        while offset < n:
            chunk = self._chunks[0]
            take = min(n - offset, len(chunk))
            if out is not None:
                out[offset:offset + take] = chunk[:take]
            if take == len(chunk):
                self._chunks.popleft()
            else:
                self._chunks[0] = chunk[take:]
            offset += take

    def _trim(self):
        excess = max(0, self._size - self._max)
        self._take(excess)
        self._dropped += excess

    def write(self, x: np.ndarray) -> None:
        if not len(x):
            return
        with self._lock:
            # Copy only samples that can survive the capacity limit.
            keep = min(len(x), self._max)
            self._chunks.append(np.array(x[-keep:], dtype=np.float32, copy=True))
            self._size += keep
            self._dropped += len(x) - keep
            self._trim()

    def read(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        if not n:
            return out
        with self._lock:
            if self._priming and self._size < self._prebuffer:
                return out
            take = min(n, self._size)
            self._take(take, out)
            self._priming = take < n
            self._underruns += self._priming
        return out

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._size = 0
            self._priming = True

    def set_limits(self, prebuffer_ms: int, max_ms: int) -> None:
        prebuffer = int(prebuffer_ms * SR / 1000)
        maximum = int(max_ms * SR / 1000)
        if not 0 <= prebuffer <= maximum or maximum == 0:
            raise ValueError("require 0 <= prebuffer_ms <= max_ms and max_ms > 0")
        with self._lock:
            self._prebuffer, self._max = prebuffer, maximum
            self._trim()


class Output:
    """Write playout frames to the virtual microphone sink."""

    latency_ms = 40.0

    def __init__(self, playout: Playout, on_block=None):
        self.playout, self.on_block = playout, on_block
        self.error = None
        self._proc = self._thread = None
        self._stop = threading.Event()
        self._lock = threading.RLock()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self.stop()
            self.error = None
            self._stop.clear()
            try:
                self._proc = subprocess.Popen(
                    ("pacat", "--playback", f"--device={SINK}", *_PCM_ARGS, "--latency-msec=40"),
                    stdin=subprocess.PIPE, bufsize=0,
                )
            except OSError as exc:
                self.error = f"could not start pacat: {exc}"
                return
            self._thread = threading.Thread(target=self._write, args=(self._proc,), daemon=True)
            self._thread.start()

    def _write(self, proc):
        try:
            while not self._stop.is_set():
                block = self.playout.read(FRAME)
                data = block.astype(_PCM_DTYPE, copy=False).tobytes()
                if proc.stdin.write(data) != len(data):
                    raise RuntimeError("pacat stopped before receiving a complete frame")
                if self.on_block is not None:
                    self.on_block(block, time.monotonic())
        except Exception as exc:
            if not self._stop.is_set():
                self.error = f"output: {exc}"
        finally:
            _terminate(proc)
            proc.stdin.close()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            if self._proc is not None:
                _terminate(self._proc)
                self._thread.join()
                self._proc = self._thread = None


def decode_to_16k(path: str, max_seconds: float | None = None) -> np.ndarray:
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
               "-vn", "-ac", "1", "-ar", str(SR)]
    if max_seconds is not None:
        command += ["-t", str(max_seconds)]
    command += ["-f", "f32le", "pipe:1"]
    try:
        data = subprocess.run(command, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace").strip()
        raise ValueError(f"ffmpeg could not decode {path}: {detail}") from exc
    except OSError as exc:
        raise RuntimeError(f"could not start ffmpeg: {exc}") from exc
    return np.clip(np.frombuffer(data, dtype=_PCM_DTYPE), -1, 1).astype(np.float32, copy=False)


def save_wav(path, x: np.ndarray) -> None:
    import soundfile

    soundfile.write(path, x, SR, subtype="PCM_16")


class StreamResampler:
    def __init__(self, in_rate: int, out_rate: int):
        import soxr

        self._stream = soxr.ResampleStream(in_rate, out_rate, 1, dtype="float32")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._stream.resample_chunk(np.asarray(x, dtype=np.float32))
