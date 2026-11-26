# T1 sandbox (`losscast_bench.sandbox`)

Runs `python FILE [ARGS]` for the LLM track's T1 tier (LLM_TRACK s3) and for the eval server (model track).

```bash
python -m losscast_bench.sandbox --bundle BUNDLE_DIR --scratch SCRATCH_DIR --log-dir LOG_DIR \
    [--python VENV/bin/python] [--cpu-seconds 600] [--wall-seconds 900] [--mem-gb 8] [--threads 4] \
    [--session-cpu-seconds 7200] -- python script.py arg1 arg2
python -m losscast_bench.sandbox.audit LOG_DIR        # post-hoc audit -> pass / flagged / fail
```
Python: `losscast_bench.sandbox.run(SandboxSpec(bundle=[...], scratch=..., log_dir=...), "script.py", [...])`.

## What it enforces (isolation="ns", the default)
| Rule | Mechanism | Tested by |
|---|---|---|
| no network | new network namespace (only a down loopback) + guard on socket connect/bind/getaddrinfo | `test_isolation`, `test_network_namespace_without_guard` |
| no host files | new mount namespace; every top-level directory except /usr, /bin, /sbin, /lib*, /etc, /proc, /dev, /sys is covered by an empty tmpfs; bundle (read-only), scratch (read-write), interpreter prefixes (read-only) are bound back | `test_isolation` (secret file, private dir) |
| masks cannot be undone | all capabilities dropped (`setpriv`, empty bounding set, `noroot` securebits) before user code | manual: `umount` refused, nested userns refused |
| no GPU | /dev/nvidia* replaced by /dev/null, /dev/dri masked, `CUDA_VISIBLE_DEVICES=` | `test_isolation`, `test_torch_policy` (cuda False) |
| no process escape | new pid namespace with its own /proc, killed with the call | |
| CPU / memory / processes | RLIMIT_CPU per call, RLIMIT_AS, RLIMIT_NPROC (counted per user namespace), RLIMIT_FSIZE; watchdog on wall time, tree CPU, tree RSS, process count; session CPU ledger refuses calls after the budget | `test_cpu_cap_and_session_budget`, `test_memory_cap` |
| no bundle code execution | audit hook: `compile`/`exec` of files under the bundle, or of source sharing >= 5 consecutive normalized lines with any bundle `model.py`/`optimizer.py` | `test_bundle_code_blocked` (import, exec, edited copy) |
| no LM building blocks | `nn.Embedding`, `EmbeddingBag`, `MultiheadAttention`, `Transformer*`, `F.embedding`, `F.scaled_dot_product_attention`, `F.multi_head_attention_forward` raise | `test_torch_policy` |
| no subprocess / native escape | audit hook: `os.system`, `os.exec*`, `os.posix_spawn`, `subprocess.Popen` except the same interpreter without `-I/-E/-S`; `ctypes.dlopen` outside the interpreter prefixes | `test_subprocess_blocked` |
| logging | one JSON record per call in `LOG_DIR/calls.jsonl` (script copy + sha256, limits, exit, CPU s, peak RSS, wall, kill reason, guard events, output tails) | |

## Requirements and limits
- Needs Linux with unprivileged user namespaces and util-linux (`unshare`, `setpriv`). The login machine has them;
  the GB200 pod containers and Iris CPU jobs do not (probed 2026-11-26).
- `isolation="none"` (rlimits, watchdog, ledger, guard, logs; no namespaces) is for hosts that already isolate network
  and filesystem (Iris job with `--egress-policy egress_policy_none --secret-behavior isolate`, a credential-free
  pod). It refuses to run unless `LC_SANDBOX_PLATFORM_ISOLATED=1`.
- The guard is defence in depth, not a proof: Python code can re-bind torch attributes or obfuscate copied code.
  The audit (`audit.py`) flags guard tampering, dynamic code execution, encoded payloads, embedding/attention-like
  `nn.Module`s; flagged sessions get a human review (LLM_TRACK s5). The strongest enforcement of the proxy rule is the
  environment itself: no tokenizer files, no text corpora, no GPU, no network, CPU caps.
- RLIMIT_CPU and the watchdog meter CPU of the process tree; time of a process that escapes the tree is not counted
  (the pid namespace makes that hard: everything is killed with the call).
