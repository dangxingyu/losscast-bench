#!/bin/bash
# Idempotent pod setup: venv under /root/venv, models + NCPL code + data under /root/cache.
set -e
export HF_HOME=/root/cache/hf
mkdir -p /root/cache
if [ ! -x /root/venv/bin/python ]; then
  uv venv -p 3.12 /root/venv
fi
source /root/venv/bin/activate
if ! python -c "import torch, transformers, peft, omegaconf" 2>/dev/null; then
  uv pip install -q torch --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q "transformers>=4.51,<5" accelerate peft numpy scipy pandas omegaconf tqdm huggingface_hub safetensors matplotlib scikit-learn
fi
# NCPL code (pinned commit)
if [ ! -d /root/cache/ncpl/src ]; then
  (git clone -q https://github.com/zhqwqwq/Configuration-to-Performance-Scaling-Law /root/cache/ncpl && cd /root/cache/ncpl && git checkout -q 4f6e64b0144ec0fa8070a4398e3aebe33a8b11b1) || echo "WARN: github clone failed"
fi
dl() { # repo revision dir
  if [ ! -f "$3/.done" ]; then
    python - "$1" "$2" "$3" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2] if sys.argv[2] != "main" else None, local_dir=sys.argv[3])
PY
    touch "$3/.done"
  fi
}
dl Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e /root/cache/models/Qwen3-1.7B
dl OptimizerStudy/NCPL-intermediate e1a7faeb82fd42daf38858a775021e23dbd9607b /root/cache/models/NCPL-intermediate
for m in ${EXTRA_MODELS}; do dl "$m" main /root/cache/models/$(basename $m); done
# data: shipped in the workspace as tar parts (engine/data/*.part*)
if [ -d data ] && ls data/lcdata.tar.gz.part* >/dev/null 2>&1; then
  H=$(cat data/lcdata.tar.gz.part* | md5sum | cut -c1-12)
  if [ ! -f /root/cache/data/.h_$H ]; then
    rm -rf /root/cache/data && mkdir -p /root/cache/data
    cat data/lcdata.tar.gz.part* | tar xz -C /root/cache/data
    touch /root/cache/data/.h_$H
  fi
fi
if [ -d data2 ] && ls data2/lcdata.tar.gz.part* >/dev/null 2>&1; then  # data v2 (repo at a later commit)
  H2=$(cat data2/lcdata.tar.gz.part* | md5sum | cut -c1-12)
  if [ ! -f /root/cache/data2/.h_$H2 ]; then
    rm -rf /root/cache/data2 && mkdir -p /root/cache/data2
    cat data2/lcdata.tar.gz.part* | tar xz -C /root/cache/data2
    touch /root/cache/data2/.h_$H2
  fi
fi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
