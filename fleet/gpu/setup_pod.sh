#!/usr/bin/env bash
# Idempotent pod setup: venv with CUDA torch (aarch64) + tokenizer/data libs.
# Data preparation is separate (prep_data.py) and also idempotent.
set -euo pipefail
VENV=/root/venv
if [ ! -x $VENV/bin/python ] || ! $VENV/bin/python -c "import torch,tokenizers,pyarrow,huggingface_hub,numpy; assert torch.cuda.is_available()" 2>/dev/null; then
  uv venv --python 3.12 $VENV
  uv pip install --python $VENV/bin/python torch --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python $VENV/bin/python numpy tokenizers pyarrow huggingface_hub zstandard
fi
mkdir -p /root/cache /root/ckpt /root/results
$VENV/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
