#!/usr/bin/env bash
# One-time setup: X-VC code, Python environment, model weights, .env.
# Safe to re-run: every step is skipped when its result already exists.
set -euo pipefail
cd "$(dirname "$0")/.."

XVC_REPO=https://github.com/Jerrister/X-VC.git
XVC_COMMIT=49df8c591eafc48b096e466d96f9839f9c0dd739   # tested upstream commit
ERES2NET=pretrained/speech_eres2net_sv_en_voxceleb_16k

for tool in git uv ffmpeg pactl parec pacat; do
  command -v "$tool" >/dev/null || { echo "missing tool: $tool (see README requirements)"; exit 1; }
done

# 1. X-VC code (upstream, pinned) + small patch that lowers peak RAM while loading the checkpoint
if grep -qs '^XVC_ROOT=' .env; then
  echo "[1/5] X-VC: using XVC_ROOT from .env"
elif [ ! -d third_party/X-VC ]; then
  echo "[1/5] X-VC: cloning $XVC_REPO"
  git clone -q "$XVC_REPO" third_party/X-VC
  git -C third_party/X-VC checkout -q "$XVC_COMMIT"
  git -C third_party/X-VC apply "$PWD/scripts/xvc-lowram.patch"
else
  echo "[1/5] X-VC: third_party/X-VC already present"
fi

# 2. Python environment (Python 3.10, torch 2.5.1; versions pinned in uv.lock)
echo "[2/5] uv sync"
uv sync

# 3. X-VC voice-conversion weights (4.7 GB)
if [ -f ckpts/xvc.pt ]; then
  echo "[3/5] ckpts/xvc.pt already present"
else
  echo "[3/5] downloading xvc.pt (4.7 GB)"
  uv run hf download chenxie95/X-VC xvc.pt --local-dir ckpts
fi

# 4. ERes2Net speaker encoder (27 MB)
if [ -f "$ERES2NET/pretrained_eres2net.ckpt" ]; then
  echo "[4/5] speaker encoder already present"
else
  echo "[4/5] downloading the ERes2Net speaker encoder"
  git clone -q https://www.modelscope.cn/iic/speech_eres2net_sv_en_voxceleb_16k.git "$ERES2NET"
fi

# 5. credentials
if [ -f .env ]; then
  echo "[5/5] .env already present"
else
  cp .env.example .env
  echo "[5/5] created .env: add your LLMFOUNDRY_TOKEN"
fi

echo "Done. Start with: uv run python main.py   (the GLM-4 voice tokenizer, 1.4 GB, downloads on first run)"
