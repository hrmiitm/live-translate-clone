"""Measure live pipeline modes using the same real-time file source."""
import argparse
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np
from scipy.signal import correlate, correlation_lags

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent / "src"))

from app import FRAME, FRAME_MS, SR, build_pipeline, exit_on_term, setup_project, voice_choices
from audio_io import decode_to_16k, save_wav

MODES = {1: (False, False), 2: (True, False), 3: (False, True), 4: (True, True)}
OUT = TESTS / "out"
LEAD_S, TAIL_S = 1, 6


def envelope(x):
    x = np.pad(x, (0, -len(x) % FRAME))
    return np.sqrt(np.mean(x.reshape(-1, FRAME) ** 2, axis=1))


def correlation_ms(source_env, x, clock_offset_ms):
    output_env = envelope(x)
    if not source_env.any() or not output_env.any():
        return None
    lags = correlation_lags(len(output_env), len(source_env)) * FRAME_MS + clock_offset_ms
    allowed = (lags >= -100) & (lags <= 10_000)
    if not allowed.any():
        return None
    scores = correlate(output_env, source_env, method="fft")[allowed]
    return float(lags[allowed][scores.argmax()]) if scores.max() > 0 else None


def only_xvc(args, x):
    from voice_converter import VoiceConverter

    vc = VoiceConverter()
    vc.load()
    if not vc.ready:
        raise RuntimeError(vc.error or "X-VC did not load")
    vc.set_voice(str(args.voice))
    if vc.voice != str(args.voice):
        raise RuntimeError(vc.error or "Could not prepare the selected voice")
    stream = vc.stream()  # same windowing as the live pipeline; pad so the tail is flushed
    started = time.monotonic()
    padded = np.concatenate([x, np.zeros(SR, np.float32)])  # feed 20 ms frames, like the live pipeline
    y = np.concatenate([stream.process(padded[i:i + FRAME]) for i in range(0, len(padded), FRAME)])[:len(x)]
    elapsed = time.monotonic() - started
    save_wav(OUT / "xvc.wav", y)
    return dict(wav="xvc.wav", xvc_rtf=elapsed / (len(x) / SR), elapsed_s=elapsed)


def live_modes(args, x, report):
    lock = threading.Lock()
    blocks, first_write, recording = [], None, False

    def record(block, timestamp):
        nonlocal first_write
        with lock:
            if recording:
                if first_write is None:
                    first_write = timestamp
                blocks.append(block.copy())

    args.input_file, args.on_block = args.input, record
    args.load_xvc = any(MODES[mode][1] for mode in args.modes)
    p = build_pipeline(args)
    latest = p.metrics()
    initial_cost = latest["translator"].get("total_cost_usd", 0)
    source_env = np.pad(envelope(x), (LEAD_S * 1000 // FRAME_MS, 0))

    def poll():
        nonlocal latest
        p.heartbeat()
        latest = p.metrics()
        t = latest["translator"]
        spent = max(t.get("session_cost_usd", 0), t.get("total_cost_usd", 0) - initial_cost)
        if spent > args.max_cost:
            p.disconnect("benchmark cost limit")
            raise RuntimeError(f"Translation cost ${spent:.4f} exceeded the ${args.max_cost:.4f} limit")
        if p.output.error:
            raise RuntimeError(p.output.error)
        return latest

    def wait_for(check, seconds, message):
        deadline = time.monotonic() + seconds
        while not check(poll()):
            if time.monotonic() >= deadline:
                raise RuntimeError(message)
            time.sleep(0.04)

    def voice_ready(m):
        if m["loaded_voice"] == str(args.voice):
            return True
        if m["errors"]:
            raise RuntimeError(" • ".join(m["errors"]))
        return False

    def connected(m):
        t = m["translator"]
        if t.get("state") == "error" or (t.get("state") == "disconnected" and t.get("error")):
            raise RuntimeError(t.get("error") or "Translation connection failed")
        return t.get("state") == "connected"

    try:
        if args.load_xvc:
            p.configure(voice=str(args.voice))
            wait_for(voice_ready, 300, "Timed out preparing X-VC")

        session_started = False
        for mode in args.modes:
            translating, converting = MODES[mode]
            before = poll()
            baseline = before
            failure = None
            try:
                if translating:
                    if not session_started:
                        p.connect()
                        session_started = True
                    wait_for(connected, 90, "Timed out connecting translation")
                p.configure(translate=translating, xvc=converting)
                baseline = poll()
                with lock:
                    blocks, first_write, recording = [], None, True
                p.start()
                deadline = time.monotonic() + LEAD_S + len(x) / SR + TAIL_S + 30
                done_at = None
                while True:
                    m = poll()
                    now = time.monotonic()
                    if p.source.done:
                        if done_at is None:
                            done_at = now
                        if now - done_at >= 0.15 and m["capture_ms"] == 0 and m["playout_ms"] <= FRAME_MS:
                            break
                    if now >= deadline:
                        raise RuntimeError("Timed out playing the input or draining the output")
                    time.sleep(0.04)
            except Exception as exc:
                failure = str(exc)
            finally:
                with lock:
                    recording = False
                    y = np.concatenate(blocks) if blocks else np.empty(0, np.float32)
                    blocks = []
            m = latest
            t, previous = m["translator"], before["translator"]
            capture_at = m["capture_at"]
            lag = None
            if not translating and y.size and first_write is not None and capture_at is not None:
                offset = (first_write - capture_at) * 1000 + p.output.latency_ms
                lag = correlation_ms(source_env, y, offset)
            wav = "translated.wav" if args.only_translate else f"mode{mode}.wav"
            save_wav(OUT / wav, y)
            report["modes"][str(mode)] = dict(
                wav=wav, e2e_ms=m["e2e_ms"], correlation_lag_ms=lag,
                xvc_rtf=m["xvc_stats"].get("rtf") if converting else None,
                max_backlog_ms=m["max_backlog_ms"],
                dropped_ms=dict(capture=m["capture_dropped_ms"] - baseline["capture_dropped_ms"],
                                playout=m["playout_dropped_ms"] - baseline["playout_dropped_ms"]),
                xvc_skips=m["xvc_stats"].get("skips", 0) if converting else 0,
                underruns=m["underruns"] - baseline["underruns"],
                first_audio_s=t.get("first_audio_s") if translating else None,
                in_transcript=t.get("in_transcript", "") if translating else "",
                out_transcript=t.get("out_transcript", "") if translating else "",
                cost_delta_usd=max(0, t.get("total_cost_usd", 0) - previous.get("total_cost_usd", 0)),
                errors=m["errors"] + [error for error in (t.get("error"), failure) if error],
            )
            if failure:
                raise RuntimeError(failure)
    finally:
        p.close()


def mode_list(value):
    try:
        modes = [int(part) for part in value.split(",")]
        if any(mode not in MODES for mode in modes):
            raise ValueError
        return list(dict.fromkeys(modes))
    except ValueError:
        raise argparse.ArgumentTypeError("choose a comma-separated list of modes from 1,2,3,4") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--modes", type=mode_list, default="1,2,3,4")
    parser.add_argument("--provider", choices=("openai", "gemini"), default="openai")
    parser.add_argument("--lang", default="hi")
    parser.add_argument("--voice", type=Path)
    parser.add_argument("--max-cost", type=float, default=0.5)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--only-xvc", action="store_true")
    checks.add_argument("--only-translate", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.max_cost) or args.max_cost < 0:
        parser.error("--max-cost must be a finite nonnegative amount")
    setup_project()
    if args.only_translate:
        args.modes = [2]
    if not args.only_xvc and any(MODES[mode][0] for mode in args.modes):
        from translator import LANGS

        if args.lang not in LANGS:
            parser.error(f"unknown target language {args.lang!r}")
    if args.only_xvc or any(MODES[mode][1] for mode in args.modes):
        voices = voice_choices()
        if args.voice is None and voices:
            args.voice = Path(voices[0][1])
        if args.voice is None or not args.voice.is_file():
            parser.error("provide an existing --voice file for X-VC")
        args.voice = args.voice.resolve()
    x = decode_to_16k(str(args.input))
    if not x.size:
        parser.error("--input contains no audio")
    signal.signal(signal.SIGTERM, exit_on_term)
    OUT.mkdir(exist_ok=True)
    report = dict(input=str(args.input), provider=args.provider, lang=args.lang, modes={})
    error = None
    try:
        if args.only_xvc:
            report["only_xvc"] = only_xvc(args, x)
        else:
            live_modes(args, x, report)
    except Exception as exc:
        error = report["error"] = str(exc)
    finally:
        (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if error:
        parser.exit(1, f"{error}\nReport saved to {OUT / 'report.json'}\n")
    print(OUT / "report.json")


if __name__ == "__main__":
    main()
