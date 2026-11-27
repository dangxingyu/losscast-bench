"""Scrambled (random digital shift) Sobol sequence, Joe-Kuo direction numbers (new-joe-kuo-6.21201), no deps."""
import math

BITS = 30
# (s, a, m_1..m_s) for dims 2..16
JK = [(1, 0, [1]), (2, 1, [1, 3]), (3, 1, [1, 3, 1]), (3, 2, [1, 1, 1]), (4, 1, [1, 1, 3, 3]),
      (4, 4, [1, 3, 5, 13]), (5, 2, [1, 1, 5, 5, 17]), (5, 4, [1, 1, 5, 5, 5]), (5, 7, [1, 1, 7, 11, 19]),
      (5, 11, [1, 1, 5, 1, 1]), (5, 13, [1, 1, 1, 3, 11]), (5, 14, [1, 3, 5, 5, 31]),
      (6, 1, [1, 3, 3, 9, 7, 49]), (6, 13, [1, 1, 1, 15, 21, 21]), (6, 16, [1, 3, 1, 13, 27, 49])]


def directions(dim):
    if dim == 0:
        return [1 << (BITS - 1 - i) for i in range(BITS)]
    s, a, m = JK[dim - 1]
    m = list(m)
    for i in range(s, BITS):
        v = m[i - s] ^ (m[i - s] << s)
        for k in range(1, s):
            v ^= ((a >> (s - 1 - k)) & 1) * (m[i - k] << k)
        m.append(v)
    return [m[i] << (BITS - 1 - i) for i in range(BITS)]


def sobol(n, d, seed):
    V = [directions(j) for j in range(d)]
    state, shifts = seed, []
    for _ in range(d):  # digital shift per dim from a 64-bit LCG
        state = (6364136223846793005 * state + 1442695040888963407) % (1 << 64)
        shifts.append(state >> (64 - BITS))
    x, pts = [0] * d, []
    for i in range(n):
        if i > 0:
            c = (i & -i).bit_length() - 1
            x = [x[j] ^ V[j][c] for j in range(d)]
        pts.append([((x[j] ^ shifts[j]) + 0.5) / (1 << BITS) for j in range(d)])
    return pts


if __name__ == "__main__":  # self-check: 1-D stratification and 2-D (t,m,2)-net balance on the first 256 points
    P = sobol(256, 12, 1)
    for j in range(12):
        assert sorted(int(p[j] * 256) for p in P) == list(range(256)), j
    worst = 0
    for i in range(12):
        for j in range(i + 1, 12):
            cnt = [0] * 64
            for p in P:
                cnt[int(p[i] * 8) * 8 + int(p[j] * 8)] += 1
            worst = max(worst, max(cnt) - min(cnt))
    print("ok 1-D strata; worst 8x8 cell imbalance over pairs:", worst)
