#!/usr/bin/env bash
# Idempotent pod setup: venv /root/venv with CUDA torch (cu128 wheel for the node's arch: aarch64 on GB200,
# x86_64 on H100) + tokenizer/data libs. Data preparation is separate (prep_data.py, via pod_init.py).
set -euo pipefail
VENV=/root/venv
if [ ! -x $VENV/bin/python ] || ! $VENV/bin/python -c "import torch,tokenizers,pyarrow,huggingface_hub,numpy; assert torch.cuda.is_available()" 2>/dev/null; then
  command -v uv >/dev/null || { python3 -m pip install -q uv 2>/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH; }
  uv venv --python 3.12 $VENV
  uv pip install --python $VENV/bin/python torch --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python $VENV/bin/python numpy tokenizers pyarrow huggingface_hub zstandard
fi
mkdir -p /root/cache /root/ckpt /root/results /root/logs
$VENV/bin/python -c "import torch, platform; print('torch', torch.__version__, platform.machine(), 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
