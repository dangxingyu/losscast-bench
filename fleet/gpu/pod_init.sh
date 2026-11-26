#!/usr/bin/env bash
# Start of every job: under a pod-wide lock (cards share /root), build the venv and the token pools if missing.
set -e
cd "$(dirname "$0")"
python3 -c "
import fcntl, subprocess, sys
f = open('/root/.losscast_init.lock', 'w'); fcntl.flock(f, fcntl.LOCK_EX)
rc = subprocess.call(['bash', 'setup_pod.sh'])
rc = rc or subprocess.call(['/root/venv/bin/python', 'prep_data.py', '--train_tokens', '3e9'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.exit(rc)"
