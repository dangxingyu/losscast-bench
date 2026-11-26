"""Code fingerprints shared by the sandbox runner (precompute) and the guard (check). Stdlib only."""
import hashlib


def norm_lines(src):
    if isinstance(src, (bytes, bytearray)):
        src = bytes(src).decode("utf-8", "replace")
    out = []
    for ln in src.splitlines():
        s = " ".join(ln.split())
        if s and not s.startswith("#"):
            out.append(s)
    return out


def windows(lines, n=5):
    for i in range(len(lines) - n + 1):
        yield hashlib.sha256("\n".join(lines[i:i + n]).encode()).hexdigest()[:24]
