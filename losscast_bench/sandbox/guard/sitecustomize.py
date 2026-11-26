"""LossCast T1 runtime guard (LLM_TRACK section 3.3, item 2).

Loaded automatically by every Python interpreter started inside the T1 sandbox (the sandbox puts this directory
on PYTHONPATH and starts scripts through ``lc_guard_boot.py``; ``-I``/``-E``/``-S`` child interpreters are refused).

What it does (each violation raises ``T1PolicyError`` and is appended to $LC_GUARD_LOG as one JSON line):
  * refuses ``compile``/``exec`` of code whose filename is under a bundle root (i.e. importing or running a run's
    ``model.py`` / ``optimizer.py``), and of any source containing >= N consecutive normalized non-blank lines
    identical to a bundle ``model.py``/``optimizer.py`` (fingerprints in $LC_GUARD_FINGERPRINTS);
  * refuses ``os.system``, ``os.exec*``, ``os.posix_spawn``, ``os.spawn*`` and ``subprocess.Popen`` of anything
    except this interpreter without isolation flags;
  * refuses ``ctypes.dlopen`` of libraries outside the interpreter's prefixes; refuses ``socket.connect`` /
    ``socket.bind`` / ``socket.getaddrinfo`` (there is no network anyway);
  * once torch is imported, makes ``nn.Embedding``, ``nn.EmbeddingBag``, ``nn.MultiheadAttention``,
    ``nn.Transformer*``, ``F.embedding``, ``F.embedding_bag``, ``F.scaled_dot_product_attention`` and
    ``F.multi_head_attention_forward`` raise.

An audit hook cannot be removed from Python code. The torch patches can be undone by determined code; the
post-hoc audit (losscast_bench.sandbox.audit) scans every executed script for that.
"""

import json
import os
import sys
import time

_LOG = os.environ.get("LC_GUARD_LOG")
_ROOTS = tuple(os.path.realpath(p) for p in os.environ.get("LC_GUARD_BUNDLE_ROOTS", "").split(os.pathsep) if p)
_NLINES = int(os.environ.get("LC_GUARD_NLINES", "5"))
_ALLOWED_PREFIXES = tuple(
    os.path.realpath(p) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
                                  os.path.dirname(os.path.realpath(sys.executable))} if p
) + tuple(p for p in os.environ.get("LC_GUARD_LIB_PREFIXES", "").split(os.pathsep) if p)
_SELF = os.path.realpath(sys.executable)


class T1PolicyError(PermissionError):
    pass


def _log(kind, detail, denied=True):
    if not _LOG:
        return
    try:
        with open(_LOG, "a") as f:
            f.write(json.dumps({"t": time.time(), "pid": os.getpid(), "event": kind, "denied": denied,
                                "detail": str(detail)[:2000]}) + "\n")
    except Exception:  # noqa: BLE001
        pass


def _deny(kind, detail):
    _log(kind, detail, True)
    raise T1PolicyError(f"T1 sandbox policy: {kind} denied ({str(detail)[:200]})")


# ── fingerprints of bundle code ─────────────────────────────────────────────

from fingerprint import norm_lines as _norm_lines, windows as _fp_windows  # noqa: E402


_FP = set()
_fp_path = os.environ.get("LC_GUARD_FINGERPRINTS")
if _fp_path and os.path.exists(_fp_path):
    with open(_fp_path) as _f:
        _FP = set(json.load(_f)["windows"])


def _matches_bundle(src):
    if not _FP or not isinstance(src, (str, bytes, bytearray)):
        return False
    return any(w in _FP for w in _fp_windows(_norm_lines(src), _NLINES))


def _under_roots(path):
    if not path or not _ROOTS or not isinstance(path, (str, bytes)):
        return False
    if isinstance(path, bytes):
        path = path.decode("utf-8", "replace")
    if path.startswith("<"):
        return False
    rp = os.path.realpath(path)
    return any(rp == r or rp.startswith(r + os.sep) for r in _ROOTS)


def _python_ok(argv0, args):
    try:
        exe = os.path.realpath(argv0 if os.path.isabs(argv0) else __import__("shutil").which(argv0) or argv0)
    except Exception:  # noqa: BLE001
        return False
    if exe != _SELF and os.path.basename(exe) not in ("python", "python3", os.path.basename(_SELF)):
        return False
    bad = {"-I", "-E", "-S", "-s"}
    for a in args[1:]:
        if not a.startswith("-") or a == "-":
            break
        if a in bad or (a.startswith("-") and not a.startswith("--") and any(c in a[1:] for c in "IES")):
            return False
    return True


def _hook(event, args):
    if event == "compile":
        src, filename = args[0], args[1]
        if _under_roots(filename):
            _deny("compile-bundle-file", filename)
        if _matches_bundle(src):
            _deny("compile-bundle-fingerprint", filename)
    elif event == "exec":
        code = args[0]
        fn = getattr(code, "co_filename", None)
        if _under_roots(fn):
            _deny("exec-bundle-code", fn)
    elif event in ("os.system",):
        _deny(event, args[0])
    elif event in ("os.exec", "os.posix_spawn", "os.spawn"):
        path, argv = args[0], list(args[1] or [])
        if not _python_ok(os.fsdecode(path), [os.fsdecode(a) for a in argv]):
            _deny(event, f"{path} {argv[:6]}")
    elif event == "subprocess.Popen":
        exe, argv = args[0], args[1]
        if isinstance(argv, (str, bytes)):
            _deny(event, f"shell string {argv!r}")
        argv = [os.fsdecode(a) for a in (argv or [])]
        first = os.fsdecode(exe) if exe else (argv[0] if argv else "")
        if not _python_ok(first, argv):
            _deny(event, argv[:6])
    elif event == "ctypes.dlopen":
        name = args[0]
        if name is None:
            return
        name = os.fsdecode(name)
        if os.path.isabs(name):
            rp = os.path.realpath(name)
            if not any(rp.startswith(p + os.sep) for p in _ALLOWED_PREFIXES):
                _deny(event, name)
        else:
            # bare names resolve through the system loader; allow only libraries torch/numpy ask for
            if not any(name.startswith(x) for x in ("libgomp", "libtorch", "libc10", "libshm", "libcudart",
                                                     "libnvrtc", "libiomp", "libopenblas", "libmkl")):
                _deny(event, name)
    elif event in ("socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"):
        _deny(event, args[1:] if len(args) > 1 else args)


sys.addaudithook(_hook)


# ── torch LM building blocks ────────────────────────────────────────────────

_BLOCK_CLASSES = ("Embedding", "EmbeddingBag", "MultiheadAttention", "Transformer", "TransformerEncoder",
                  "TransformerDecoder", "TransformerEncoderLayer", "TransformerDecoderLayer")
_BLOCK_FUNCS = ("embedding", "embedding_bag", "scaled_dot_product_attention", "multi_head_attention_forward")


def _patch_torch():
    import torch  # noqa: F401
    import torch.nn as nn
    import torch.nn.functional as F

    def mk_init(name):
        def __init__(self, *a, **k):
            _deny("torch-lm-block", f"nn.{name}")
        return __init__

    for n in _BLOCK_CLASSES:
        c = getattr(nn, n, None)
        if c is not None:
            c.__init__ = mk_init(n)

    def mk_fn(name):
        def f(*a, **k):
            _deny("torch-lm-block", f"F.{name}")
        return f

    for n in _BLOCK_FUNCS:
        if hasattr(F, n):
            setattr(F, n, mk_fn(n))
    for n in ("embedding", "embedding_bag"):
        if hasattr(torch, n):
            setattr(torch, n, mk_fn("torch." + n))
    try:
        torch.set_num_threads(int(os.environ.get("LC_THREADS", "4")))
    except Exception:  # noqa: BLE001
        pass
    _log("torch-patched", "ok", denied=False)


# Patch torch once the outermost import that pulled it in has finished (never in the middle of torch's own
# package initialisation).
import builtins  # noqa: E402

_orig_import = builtins.__import__
_depth = [0]
_patched = [False]


def _import(name, *a, **k):
    _depth[0] += 1
    try:
        return _orig_import(name, *a, **k)
    finally:
        _depth[0] -= 1
        if _depth[0] == 0 and not _patched[0] and "torch.nn.functional" in sys.modules:
            _patched[0] = True
            _patch_torch()


builtins.__import__ = _import
