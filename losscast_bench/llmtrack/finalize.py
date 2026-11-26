"""Validate a session's out/predictions.json (fail-closed) and map request ids back to run ids.

Valid = parseable JSON in the standard format, exactly one entry per request_id, a finite positive
float at every step of that request's eval_steps.json (extra steps are ignored). Anything else makes
the whole submission invalid (LLM_TRACK 1.2, EVAL_SPEC 3). Writes <session>/predictions_runid.json
(standard format keyed by run_id, only if valid) and <session>/finalize.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def finalize(session: Path) -> dict:
    session = Path(session)
    pol = json.loads((session / "policy.json").read_text())
    requests = json.loads((session / "requests.json").read_text())
    bundle = Path(pol["bundle"])
    pred_path = Path(pol["out"]) / "predictions.json"
    errors: list[str] = []
    runs = []
    try:
        data = json.loads(pred_path.read_text())
        items = data if isinstance(data, list) else data.get("runs", [])
    except Exception as e:
        items = []
        errors.append(f"cannot read predictions.json: {e!r}")
    seen: dict[str, dict] = {}
    for it in items:
        rid = it.get("run_id") or it.get("request_id")
        if rid in seen:
            errors.append(f"duplicate entry for {rid}")
        seen[rid] = it.get("predictions") or {}
    for extra in sorted(set(seen) - set(requests)):
        errors.append(f"unknown request id {extra}")
    for req, run_id in requests.items():
        if req not in seen:
            errors.append(f"missing request {req}")
            continue
        steps = json.loads((bundle / "targets" / req / "eval_steps.json").read_text())
        p = {}
        for k, v in seen[req].items():
            try:
                p[int(k)] = v
            except (TypeError, ValueError):
                errors.append(f"{req}: bad step key {k!r}")
        miss = [s for s in steps if s not in p]
        if miss:
            errors.append(f"{req}: {len(miss)} missing steps (e.g. {miss[:3]})")
        bad = [s for s in steps if s in p and not (isinstance(p[s], (int, float)) and math.isfinite(p[s]) and p[s] > 0)]
        if bad:
            errors.append(f"{req}: {len(bad)} non-finite/non-positive values")
        runs.append({"run_id": run_id, "request_id": req,
                     "predictions": {str(s): float(p[s]) for s in steps if s in p and s not in bad}})
    valid = not errors
    if valid:
        (session / "predictions_runid.json").write_text(
            json.dumps({"runs": [{"run_id": r["run_id"], "predictions": r["predictions"]} for r in runs]}) + "\n")
    out = {"valid": valid, "errors": errors, "n_requests": len(requests), "n_entries": len(seen)}
    (session / "finalize.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(finalize(Path(sys.argv[1])), indent=2))
