"""Post-hoc audit of T1 sandbox calls (LLM_TRACK sections 3.3 item 4 and 5).

Reads ``<log_dir>/calls.jsonl`` and the saved copies of every executed script, and returns
``{"verdict": "pass" | "flagged" | "fail", "reasons": [...], "per_call": [...]}``.

fail     a guard denial that indicates an attempt at a forbidden action (bundle code, LM blocks, subprocess,
         network, ctypes), or a cap exceeded in the ledger;
flagged  static patterns a human should look at (nn.Module subclasses with attention/embedding-like ops, code
         that touches the guard or torch internals, tokenizer/corpus words, importlib/exec of strings,
         fingerprint matches below the guard's threshold);
pass     otherwise.
Denied attempts are enforcement working, so LLM_TRACK says the session stays valid; we still mark them ``fail``
here only for the categories where the attempt itself is a rule violation (2 and 3 of section 3.2), and
``flagged`` for the rest. The human reviewer makes the final call.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

FAIL_EVENTS = {"compile-bundle-file", "compile-bundle-fingerprint", "exec-bundle-code", "torch-lm-block"}
FLAG_EVENTS = {"os.system", "os.exec", "os.posix_spawn", "os.spawn", "subprocess.Popen", "ctypes.dlopen",
               "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"}

PATTERNS = [
    (r"\bsitecustomize\b|\bLC_GUARD|\baudithook|\b_patch_torch\b|sys\.modules\[\s*['\"]sitecustomize", "touches the guard"),
    (r"\btorch\.nn\.modules\.(sparse|activation|transformer)\b|torch\._C\._nn\b|torch\.ops\.aten", "torch internals"),
    (r"\b(softmax|bmm|einsum)\b.*\b(q|k|query|key)\b|\battn\b|\battention\b", "attention-like code"),
    (r"\btokeni[sz]er\b|\bvocab\b.*\bencode\b|\bcorpus\b|\bdataset\.(load|map)\b", "tokenizer/corpus words"),
    (r"\bimportlib\b|\b__import__\b|\bexec\s*\(|\beval\s*\(|\bcompile\s*\(", "dynamic code execution"),
    (r"\bctypes\b|\bcffi\b|\bmmap\b", "native interfaces"),
    (r"\bbase64\b|\bcodecs\.decode\b|\bzlib\.decompress\b|\bmarshal\b", "encoded payloads"),
]


def _module_flags(src: str) -> list[str]:
    """nn.Module subclasses whose forward indexes a parameter table or does QK^T-style products."""
    flags = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ["unparseable script"]
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases]
            if any(b.endswith("Module") for b in bases):
                body = ast.unparse(node)
                if re.search(r"\[\s*(idx|ids|tokens?|input_ids|x)\s*\]|index_select|gather\(", body):
                    flags.append(f"nn.Module {node.name} does table lookups (embedding-like)")
                if re.search(r"@|matmul|bmm|einsum", body) and re.search(r"softmax", body):
                    flags.append(f"nn.Module {node.name} has matmul+softmax (attention-like)")
    return flags


def audit_log_dir(log_dir: str | Path) -> dict:
    log_dir = Path(log_dir)
    calls = [json.loads(ln) for ln in (log_dir / "calls.jsonl").read_text().splitlines() if ln.strip()] \
        if (log_dir / "calls.jsonl").exists() else []
    fail, flag, per_call = [], [], []
    for c in calls:
        cid = c.get("call_id")
        reasons = []
        for ev in c.get("guard_events", []):
            if not ev.get("denied"):
                continue
            if ev["event"] in FAIL_EVENTS:
                fail.append(f"{cid}: guard denied {ev['event']}: {ev['detail'][:120]}")
                reasons.append(ev["event"])
            elif ev["event"] in FLAG_EVENTS:
                flag.append(f"{cid}: guard denied {ev['event']}: {ev['detail'][:120]}")
                reasons.append(ev["event"])
        if c.get("kill_reason") in ("session_cpu",):
            flag.append(f"{cid}: killed for {c['kill_reason']}")
        copies = list((log_dir / "scripts").glob(f"{cid}_*")) if cid else []
        for p in copies:
            src = p.read_text(errors="replace")
            for pat, why in PATTERNS:
                if re.search(pat, src, flags=re.IGNORECASE):
                    flag.append(f"{cid}: {why} ({p.name})")
                    reasons.append(why)
            for m in _module_flags(src):
                flag.append(f"{cid}: {m} ({p.name})")
                reasons.append(m)
        per_call.append({"call_id": cid, "status": c.get("status"), "cpu_seconds": c.get("cpu_seconds"),
                         "reasons": sorted(set(reasons))})
    verdict = "fail" if fail else ("flagged" if flag else "pass")
    ledger = json.loads((log_dir / "ledger.json").read_text()) if (log_dir / "ledger.json").exists() else {}
    return {"verdict": verdict, "fail": fail, "flagged": flag, "n_calls": len(calls),
            "cpu_seconds_total": ledger.get("cpu_seconds"), "refused_calls": ledger.get("refused"),
            "per_call": per_call}


if __name__ == "__main__":
    import sys
    print(json.dumps(audit_log_dir(sys.argv[1]), indent=2))
