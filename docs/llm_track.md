# LLM-predictor track: harness implementation

Normative rules: `LLM_TRACK` spec (tiers T0/T1/T2). This page says how the harness in
`losscast_bench/llmtrack/` implements them, how to run a session, and what is enforced versus not yet.

## Run a session

```bash
python scripts/llmtrack_run.py --session-root <dir outside the repo> --name T1-opus-b0 --tier T1 \
    --targets pilot_targets.json --batch 0 --model claude-opus-5-5 --effort high [--public train]
```

One session = one fresh `claude -p` agent, one bundle, K targets (one batch of the targets file). The runner
builds the session, launches the agent, meters it, and writes `audit.json`, `finalize.json`, `usage` in the audit,
and `predictions_runid.json` (only if valid). Score several sessions together with
`python -m losscast_bench.llmtrack.score --targets ... --pred NAME=s1/predictions_runid.json,s2/... -o DIR`
(uses the v1 scorer in `losscast_bench/evaluation/v1.py`).

Environment (no site-specific defaults in the repo):

| variable | needed for | meaning |
|---|---|---|
| `LOSSCAST_SANDBOX_VENV` | T1 | venv with numpy, scipy, scikit-learn, pandas, built from a system python (`uv venv -p /usr/bin/python3`), since the local sandbox masks every non-system directory |
| `LOSSCAST_IRIS_CLI`, `LOSSCAST_IRIS_CLUSTER` | T1 Iris backend | path of the `iris` CLI and the cluster name |
| `LOSSCAST_IRIS_PYTHONPATH` | optional | extra PYTHONPATH for the Iris CLI |
| `LOSSCAST_IRIS_TASK_IMAGE` (or `--iris-task-image`) | T1 Iris backend | a task image with numpy/scipy/scikit-learn/pandas preinstalled (e.g. the public Jupyter `scipy-notebook` image); the worker then installs nothing, so the job runs with `egress_policy_none` and no network at all |

Scale-up options of `scripts/llmtrack_run.py`: `--sandbox-backend iris --iris-task-image IMG` (T1 on Iris, caps
300 CPU-s / 5 min per call and 2 CPU-h per session), `--data-dir SNAPSHOT --link-public` (hard-link public files
from a frozen read-only copy of the data instead of copying ~110 MB per session; refused for the repo's own
`data/`), `--input-token-cap N` (override the input-token cap, recorded in TASK.md and meta.json). Analysis of a
batch of sessions: `scripts/llmscale_report.py` (tables by source/size/stratum, paired bootstrap over runs and over
sessions, seed vs config-ambiguity floors), `scripts/llmscale_extract.py`, `scripts/llmscale_copy.py`,
`scripts/llmscale_behaviour.py`, `scripts/llmscale_figure.py`.

## Session layout

```
<session>/meta.json policy.json requests.json settings.json prompt.txt transcript.jsonl audit.json finalize.json
<session>/bin/lc-sandbox                 (T1)
<session>/logs/gate.jsonl lcbox_ledger.jsonl scripts/<n>/ calls/<n>.txt
<session>/run/                           the agent's cwd; nothing else of the host is in scope
  bundle/TASK.md docs/ public/<split>/<run>/{config,losses}.json,model.py,optimizer.py public/index*.csv
  bundle/targets/<request_id>/{config.json,model.py,optimizer.py,eval_steps.json}   (no losses)
  out/predictions.json out/notes.md out/scratch/ (T1)
```

Public files are real copies (hard links let in-place repo edits change a running session). Targets get opaque
request ids, `run_id`/`seed` are stripped, and the eval grid is the logged step list (steps only). Target runs
and their siblings are removed from the public pool. A sibling is a run with the same config up to seed: identical
except run length within 1%, because re-runs of a recipe log slightly different lengths. Runs with the same
run_id up to the trailing hash also count as siblings.

## Enforcement

| Rule | How | Status |
|---|---|---|
| Tool allowlist | `claude -p --tools Read,Glob,Grep,Write` (T1 `+Bash`), `--disallowedTools` web/agents/skills, `--strict-mcp-config`, `--setting-sources project` (none present); audit checks the stream-json init tool list | enforced |
| Paths | PreToolUse hook `gate.py --policy` (via `--settings`): Read/Glob/Grep only inside `run/bundle`, `run/out` (and the agent's own spilled tool outputs); Write only `out/predictions.json`, `out/notes.md` (T1: `out/scratch/**`) | enforced; adversarial probes denied |
| T1 shell | gate allows only `lc-sandbox python out/scratch/<x>.py [plain args]`, foreground | enforced |
| T1 sandbox | `lc-sandbox` ships the call to an Iris CPU job: batch priority, `--secret-behavior isolate`, `--egress-policy egress_policy_none` (worker self-check: DNS fails), task image with the scientific stack (no install step), 4 CPUs, RLIMIT_CPU 300 s and AS 8 GB per call, 2 CPU-h per session, Python audit-hook guard (sockets, subprocess, exec/fork, ctypes outside library dirs, writes outside out/); changed out/ files are returned through the job log | enforced (guard is in-process Python, bypassable only by code the audit flags) |
| No proxy training | no torch/jax in the sandbox env, no token data in the bundle; audit scans archived scripts for torch/jax/socket/subprocess/ctypes imports | environment + audit |
| Caps | runner kills the agent at 60 min wall / 3M input / 200k output tokens; whatever `out/predictions.json` holds then is scored | enforced (output tokens metered from content size while streaming, exact total from the result event) |
| Audit | every executed tool call needs a gate record (by tool_use_id) and passes an offline re-check; init tools within allowlist; T1 ledger within caps | enforced post hoc |
| Fail-closed output | `finalize.py`: every request, every logged step, finite positive | enforced |

Not yet: memory isolation relies on a fresh cwd-scoped project (no memory files exist for it) rather than a fresh
config directory, because auth lives in the config directory. The per-call T1 caps (300 CPU-s / 5 min) are below
the spec's 600 CPU-s / 15 min because one call must fit, with Iris queueing, inside Claude Code's 10-minute Bash timeout.
A local backend (`unshare` user+mount+net+pid namespaces) is kept in `lcbox.py` for machines where Iris is not available.
