#!/usr/bin/env bash
# Project-local Python env (does not touch system Python). torch from the CUDA 12.8 index (Blackwell sm_120).
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
grep -v -E '^(torch|torchvision|nvidia-|triton)' requirements.lock.txt > .venv/req.txt
uv pip install -r .venv/req.txt
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_arch_list())"
