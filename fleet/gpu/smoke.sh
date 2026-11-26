#!/usr/bin/env bash
# Pipeline smoke test: 2 seeds via the packer (k=2) + a run killed by its time budget and resumed.
set -e
P=/root/venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P smoke.py /root/q_smoke.jsonl /root/q_resume.jsonl
rm -rf /root/results/lcv1_smoke* /root/ckpt/lcv1_smoke*
$P run_queue.py /root/q_smoke.jsonl --k 2 --minutes 20 > $MK_EXEC_OUT/q1.log 2>&1 &
QP=$!
head -1 /root/q_resume.jsonl > /root/r.json
$P train.py /root/r.json --max_minutes 1.0 --ckpt_minutes 100 > $MK_EXEC_OUT/resume_a.log 2>&1 || true
ls -la /root/ckpt
$P train.py /root/r.json > $MK_EXEC_OUT/resume_b.log 2>&1
wait $QP
cp -r /root/results/lcv1_smoke_*sl72m* $MK_EXEC_OUT/runs/
nvidia-smi --query-gpu=memory.used --format=csv
