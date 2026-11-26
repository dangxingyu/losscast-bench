"""Smoke-test queues: s20 (2 seeds) + one StepLaw-arch run killed by its time budget and resumed."""
import sys
from fleet import STEPLAW_ARCH, make_spec, write_queue
sp = [make_spec("smoke", "s20", lr=3e-3, tokens=2**27, seed=s) for s in (0, 1)]
r = make_spec("smoke", "sl72m", lr=2e-3, tokens=2**27, seq_len=1024, batch_tokens=2**16, arch=STEPLAW_ARCH,
              eval_every_tokens=2**24, final_lr_ratio=1e-5 / 2e-3, warmup_steps=200, seed=0)
write_queue(sp, sys.argv[1], "smoke"); write_queue([r], sys.argv[2], "smoke")
