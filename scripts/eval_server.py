#!/usr/bin/env python3
"""v1 eval server CLI (EVAL_SPEC 5.3). Runs a submission in the sandbox on hidden (or, for a dry run, val) configs.

    # dry run on val with the packaged Chinchilla baseline
    python scripts/eval_server.py --submission baselines/submissions/chinchilla --split val \
        --workdir /tmp/lc-eval --python /path/to/venv/bin/python
    # test (private machine only)
    python scripts/eval_server.py --submission DIR --manifest $LOSSCAST_PRIVATE_DIR/test_v1/<version>/manifest.json \
        --workdir $LOSSCAST_PRIVATE_DIR/test_v1/evals --python ...

Writes <workdir>/run_<time>/result.json (family aggregates only; publishable), private_result.json, logs/ and
appends to <workdir>/submissions.log. Exit code 0 if scored, 2 if rejected.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from losscast_bench.evaluation.server import evaluate_submission  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--workdir", required=True, help="must lie under /tmp or /scr (masked from the sandbox)")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--families", default=None)
    ap.add_argument("--public-data", default=None)
    ap.add_argument("--python", default=sys.executable, help="interpreter (venv) the predictor runs with")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--admin-override", action="store_true",
                    help="skip the 7-day test rate limit (organizers' baselines; logged in submissions.log)")
    ap.add_argument("--submitter", default=None, help="account identity for the rate limit (set by the operator)")
    ap.add_argument("--isolation", default="ns", choices=["ns", "none"],
                    help="ns = namespace sandbox (needs userns); none = only inside a platform sandbox")
    a = ap.parse_args()
    if bool(a.manifest) == bool(a.split):
        ap.error("exactly one of --manifest / --split")
    res = evaluate_submission(Path(a.submission), Path(a.workdir), manifest=a.manifest, split=a.split,
                              families=set(a.families.split(",")) if a.families else None,
                              public_data=a.public_data, python=a.python, n_boot=a.n_boot, isolation=a.isolation,
                              admin_override=a.admin_override, submitter=a.submitter)
    show = {k: v for k, v in res.items() if k != "score"}
    if "score" in res:
        show["macro"] = res["score"]["macro"]["metrics"]
        show["families"] = {f: v["metrics"] for f, v in res["score"]["families"].items()}
    print(json.dumps(show, indent=1))
    sys.exit(0 if res["status"] == "scored" else 2)


if __name__ == "__main__":
    main()
