# Live Translate

Real-time speech translation and voice conversion into a virtual microphone for Meet, Zoom or Discord.

```
Mic ──► [ translation ] ──► [ X-VC voice ] ──► LiveTranslate_Mic
```

- Translation: OpenAI `gpt-realtime-translate` or Google `gemini-3.5-live-translate-preview`.
- Voice conversion: [X-VC](https://github.com/Jerrister/X-VC), running locally on the GPU.
- Four modes (pass-through, translation, voice, translation + voice), switchable during a call from a local dashboard.

## Requirements

- Linux with PipeWire (`pactl`, `parec`, `pacat`), `ffmpeg`, `git` and [uv](https://docs.astral.sh/uv/).
- NVIDIA GPU with about 4 GB free VRAM, and about 5 GB free RAM while X-VC loads.
- About 6 GB of downloads.
- An LLM Foundry token for translation. A Google Gemini API key is optional.

## Setup

```bash
git clone <this-repo-url> live-translate && cd live-translate
./scripts/setup.sh          # then add LLMFOUNDRY_TOKEN to .env
```

`scripts/setup.sh` skips any step that is already done, so it is safe to run again. It does the following:

1. Checks for the required tools.
2. Clones [X-VC](https://github.com/Jerrister/X-VC) at a pinned commit into `third_party/X-VC`, then applies
   `scripts/xvc-lowram.patch`, which cuts peak RAM while loading from 7.6 GB to 4.5 GB.
3. Runs `uv sync` (Python 3.10, torch 2.5.1).
4. Downloads the X-VC weights `ckpts/xvc.pt` (4.7 GB) from Hugging Face.
5. Clones the ERes2Net speaker encoder (27 MB) into `pretrained/`.
6. Creates `.env` from `.env.example`.

The GLM-4 voice tokenizer (1.4 GB) downloads automatically on the first run. To use an existing X-VC checkout instead,
set `XVC_ROOT=/path/to/X-VC` in `.env` before running the script.

## Run

```bash
uv run python main.py        # dashboard at http://127.0.0.1:7860
```

1. Choose the input mic and press **Start**.
2. Turn on **Translation** (choose the provider and language) and/or **X-VC** (choose or upload a voice you have
   permission to use).
3. In the meeting app, choose **LiveTranslate_Mic** as the microphone. Use **Monitor** only with headphones.

The badge at the top shows whether translation is connected and billing, plus the session and total cost.
**Disconnect translation** stops billing. Closing the dashboard also disconnects translation. If translation is
enabled but fails, the virtual mic stays silent instead of sending your untranslated voice.

## Providers

| Provider | Route | Notes |
|---|---|---|
| GPT `gpt-realtime-translate` | LLM Foundry, WebRTC | Streaming. $0.034 per connected minute (about $2/hour). |
| Gemini, with `GEMINI_API_KEY` | Google, WebSocket | Streaming, any target language. About $0.037 per audio minute. |
| Gemini, without a key | LLM Foundry, gRPC | Translates one utterance at a time. English target only. About 7 s delay. |

`LT_BUDGET_USD` (default 5) is a hard spending cap. The cost ledger is `state/cost.json`.

## Measured performance (RTX 4050 6 GB, 15 s English sample, OpenAI translating into Hindi)

| Mode | Delay |
|---|---|
| Mic → virtual mic | ~0.1 s |
| Mic → X-VC | ~0.55 s (X-VC compute at 0.13–0.18× real time) |
| Mic → translation | first words after ~2.7 s; 4–8 s during continuous speech |
| Mic → translation → X-VC | first words after ~3.8 s; 4–7.5 s during continuous speech |
| Gemini via LLM Foundry (gRPC) | ~7 s after each utterance |

The full benchmark (all four modes plus both providers) cost $0.10.

## Tests

Use any 16 kHz speech clip and a reference voice you are authorised to use (20–30 s of clean speech).

```bash
uv run python src/translator.py                                                   # offline self-check
uv run python tests/bench.py --input clip.wav --only-xvc --voice voices/me.wav     # X-VC only, free
uv run python tests/bench.py --input clip.wav --modes 1,3 --voice voices/me.wav    # free modes
uv run python tests/bench.py --input clip.wav --modes 2,4 --lang hi --max-cost 0.10   # paid, about $0.03
```

Results are written to `tests/out/report.json`, with one wav file per mode.

## Licences

Third-party code, models and APIs keep their own terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The GLM-4 voice tokenizer is free for research, but commercial use requires registration. Only convert voices you have
permission to use, and tell meeting participants when translation or voice conversion is active.
