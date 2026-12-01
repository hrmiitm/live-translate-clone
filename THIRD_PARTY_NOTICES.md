# Third-party notices

This project includes no third-party source code apart from a small patch to X-VC (`scripts/xvc-lowram.patch`, MIT). It imports, downloads or calls the components below, each
under its own terms. Check them before distributing or using the app commercially.

## Models and model code

| Component | Used for | Licence | Source |
|---|---|---|---|
| X-VC code (Jerrister Zheng) | Voice conversion; `scripts/setup.sh` clones it into `third_party/X-VC` and applies `scripts/xvc-lowram.patch` | MIT, © 2026 Jerrister Zheng | https://github.com/Jerrister/X-VC |
| X-VC checkpoint `xvc.pt` | Voice-conversion weights | MIT (model card) | https://huggingface.co/chenxie95/X-VC |
| ERes2Net `speech_eres2net_sv_en_voxceleb_16k` | Speaker encoder inside X-VC | Apache License 2.0 (model README) | https://modelscope.cn/models/iic/speech_eres2net_sv_en_voxceleb_16k |
| GLM-4-Voice tokenizer `zai-org/glm-4-voice-tokenizer` | Semantic encoder inside X-VC (downloaded to the Hugging Face cache) | **The glm-4-voice License** (custom) | https://huggingface.co/zai-org/glm-4-voice-tokenizer/raw/main/LICENSE |

Conditions of the glm-4-voice License, summarised (read the full text):
- Academic research use is free.
- Commercial use requires registration with Zhipu AI.
- Copies must keep the licence notice.
- Anyone distributing the materials or derivatives must include the licence and display "Built with glm-4".
- Models trained or improved with it must have names starting with "glm-4".
- No military or illegal use.
- Chinese law governs the licence.

## Python packages (main ones, versions from `uv.lock`)

| Package | Licence |
|---|---|
| gradio 6.17.3, grpcio 1.85.4, transformers 4.44.1 | Apache-2.0 |
| aiortc 1.15.0, av (PyAV) 17.1.0, websockets 16.1.1, httpx 0.29.0, torch / torchaudio 2.5.1, numpy 1.26.4, scipy 1.12.0, soundfile 0.12.1, omegaconf 2.3.0, protobuf 3.19.6, nvidia-ml-py | BSD |
| descript-audiotools 0.7.2, x-transformers 1.40.2, einops 0.8.0, einx 0.3.0, hydra-core 1.3.2, julius 0.2.7 | MIT |
| librosa 0.10.2 | ISC |
| soxr 0.3.7 (python-soxr / libsoxr) | LGPL-2.1-or-later (used as an unmodified, dynamically loaded library) |

PyAV wheels bundle FFmpeg libraries, and torch wheels bundle NVIDIA CUDA libraries. Each comes under its own
licence, shipped inside the wheel. The full dependency list is in `uv.lock`. To print the licence of any package:
`uv run python -c "from importlib.metadata import metadata as m; print(m('PKG').get('License-Expression') or m('PKG').get('License'))"`.

## System tools (not bundled)

PipeWire / PulseAudio utilities (`pactl`, `parec`, `pacat`) and FFmpeg come from the operating system. They are
called as separate programs.

## Paid APIs

Translation sends microphone audio to third-party services under their terms of use and usage policies:
- OpenAI `gpt-realtime-translate`: https://openai.com/policies/
- Google `gemini-3.5-live-translate-preview` (Gemini API terms): https://ai.google.dev/gemini-api/terms
- Access goes through the organisation's LLM Foundry proxy, under that organisation's rules.

Google's live-translate guide asks developers to obtain consent from all parties where required. Tell meeting
participants when translation or voice conversion is active, and only use reference voices you are authorised to use.
