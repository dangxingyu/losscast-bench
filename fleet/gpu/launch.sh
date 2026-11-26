#!/usr/bin/env bash
# launch.sh CARD K MINUTES NBLOCKS QUEUE [QUEUE ...]
# Sends NBLOCKS detached ~MINUTES-long jobs to CARD; each runs run_queue.py over the queues in order.
# QUEUE = a path inside the workspace (public queues, e.g. engine/queues/x.jsonl relative to engine/), or
# priv:/abs/path for a hidden queue: its content goes to the pod inside the command (base64) and is written
# to /root/q_<name>; hidden queues never pass through the workspace. PRE (env) = extra command before training.
CARD=$1; K=$2; MIN=$3; NB=$4; shift 4
# Paths (no defaults): LOSSCAST_WORKSPACE (dir containing engine/), LOSSCAST_PUBLIC_DIR, LOSSCAST_PRIVATE_DIR
: "${LOSSCAST_WORKSPACE:?set LOSSCAST_WORKSPACE}" "${LOSSCAST_PUBLIC_DIR:?set LOSSCAST_PUBLIC_DIR}" "${LOSSCAST_PRIVATE_DIR:?set LOSSCAST_PRIVATE_DIR}"
cd "$LOSSCAST_WORKSPACE"
WRITE=""; QS=""
for q in "$@"; do
  if [[ $q == priv:* ]]; then
    f=${q#priv:}; QP=/root/q_$(basename $f)
    WRITE="$WRITE echo $(base64 -w0 $f) | base64 -d > $QP &&"
    QS="$QS $QP"
  else
    QS="$QS $q"
  fi
done
# run ids already collected on the login side (public + hidden): a fresh pod must not redo them
DONE=$( (ls "$LOSSCAST_PUBLIC_DIR"; ls "$LOSSCAST_PRIVATE_DIR/runs") 2>/dev/null | grep '^lcv1_' | base64 -w0)
WRITE="$WRITE echo $DONE | base64 -d > /root/done_runs.txt &&"
CMD="$WRITE bash engine/pod_init.sh && ${PRE:-true} && cd engine && /root/venv/bin/python run_queue.py $QS --k $K --minutes $MIN --done /root/done_runs.txt"
for i in $(seq 1 $NB); do
  mk exec --detach --card $CARD --timeout $(( (MIN + 20) * 60 )) -- "$CMD" | tail -1
done
