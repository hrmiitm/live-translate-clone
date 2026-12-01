# AGENTS.md

Guide for coding agents. Users start from [README.md](README.md).

## Goal

A minimal, reliable real-time app: physical mic → optional streaming translation → optional X-VC voice conversion →
PipeWire virtual mic, controlled from one local Gradio page (`uv run python main.py`, `127.0.0.1:7860`).
Keep it small: about four core modules, no database, no React, no Docker, no auth, no extra abstraction layers.

## Layout

| Path | What it is |
|---|---|
| `main.py` | Launcher only: puts `src/` on `sys.path`, calls `app.main()`. |
| `src/app.py` | `Pipeline` (threads, mode switching, latency meter, heartbeat watchdog) and the Gradio dashboard. |
| `src/audio_io.py` | `parec` capture, `pacat` output, `Playout` jitter buffer, virtual mic (`lt_out` null sink + `lt_mic` remap source), monitor loopback, ffmpeg decode, resampling. |
| `src/voice_converter.py` | Thin wrapper over X-VC (imported from `third_party/X-VC` or `XVC_ROOT`, never modified): loads once, caches voice conditioning; `XVCStream` (with `LiveParams`, `HighPass`, `AutoGain`) does the live windowing. |
| `src/translator.py` | `Translator`: OpenAI WebRTC (aiortc), Gemini WebSocket (`GEMINI_API_KEY`) or Gemini gRPC utterance mode through LLM Foundry; reconnects; cost ledger `state/cost.json` with budget cap. |
| `tests/bench.py` | Same sample through modes 1–4 (`FileSource`), writes `tests/out/report.json` and wavs. |
| `scripts/setup.sh`, `scripts/xvc-lowram.patch` | One-time setup: upstream X-VC at a pinned commit plus the low-RAM loading patch, `uv sync`, weight downloads, `.env`. |
| `third_party/X-VC`, `ckpts/`, `pretrained/` | Downloaded X-VC code and weights (created by `scripts/setup.sh`). Gitignored. |
| `voices/`, `samples/`, `state/`, `tests/out/` | Reference voices, test clips, cost ledger, benchmark output. Gitignored; never commit audio or `.env`. |

Audio everywhere inside the pipeline: 16 kHz mono float32, 20 ms frames (320 samples). Providers resample internally.

## Commands

```bash
./scripts/setup.sh
uv run python main.py
uv run python src/translator.py                     # offline self-check (no network)
uv run python tests/bench.py --input clip.wav --modes 1,3 --voice voices/me.wav   # free
```

## Rules

- **Never pass untranslated audio** when translation is on but not connected or failing: output silence and show the error.
- **Paid APIs:** total budget $5, tests at most $2. Run paid tests only when needed, with `--max-cost`. Check
  `state/cost.json` before and after. Never add automatic idle disconnects (user decision); the dashboard's
  Disconnect button and the closed-dashboard watchdog (10 s without heartbeat) are the ways a session stops.
- **No silent model substitution.** Only `gpt-realtime-translate` and `gemini-3.5-live-translate-preview`.
- **Load X-VC once per process** and keep it warm when bypassed. Do not run this app together with X-VC's own web
  app or `virtual_mic.sh` (two copies do not fit in 6 GB VRAM / 16 GB RAM). Do not edit the X-VC code.
- **Live switching:** mode, provider, language, voice or mic changes must not recreate the virtual mic, reload X-VC,
  or reconnect translation when only X-VC changes. Clear stale audio (`Pipeline._reset`) instead.
- **No disk I/O in the audio path**; bounded queues that drop the oldest audio.
- **Devices:** never change the user's default sink/source; never list `*.monitor` or our own devices as inputs.
- **Secrets:** read from `.env`; never log or display tokens (`Translator._redact`).
- Use `uv` only; no new dependencies without need. `protobuf` is pinned to 3.19.6 by X-VC, which is why the Gemini
  gRPC messages are hand-encoded.

## LLM Foundry facts (verified 2026-12-01)

- WebSocket upgrades are rejected by the proxy (HTTP 400 "missing Sec-WebSocket-Key"), for OpenAI and Gemini.
- OpenAI: `POST {base}/openai/v1/realtime/translations/client_secrets` → ephemeral key; `POST …/translations/calls`
  with `Content-Type: application/sdp` → 201 SDP answer.
- Gemini: gRPC `/gemini/google.ai.generativelanguage.v1beta.GenerativeService/BidiGenerateContent` works, but the
  proxy buffers the request stream until half-close, so one call per utterance. `translationConfig` is not in the
  published proto, so the target is English only. Direct Google calls with a proxy-minted token are refused
  (the proxy's key is IP-restricted).
