#!/usr/bin/env python3
"""DATA_FLEET checks for v1 run directories: python scripts/validate_v1_run.py RUN_DIR [RUN_DIR ...]
Exit code 1 if any run has errors."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from losscast_bench.evaluation.fleet import check_run  # noqa: E402

bad = 0
for d in sys.argv[1:]:
    e, w = check_run(Path(d))
    status = "ERROR" if e else ("warn" if w else "ok")
    print(f"{status:5s} {Path(d).name}" + "".join(f"\n   E {x}" for x in e) + "".join(f"\n   w {x}" for x in w))
    bad += bool(e)
sys.exit(1 if bad else 0)
