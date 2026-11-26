"""Analysis of the PUBLIC gpu-steplaw runs (never reads private data).

Outputs (notes/results/): steplaw_public_summary.json (per config: final losses per seed, seed spread),
fig_steplaw_lr_batch.png (final loss vs lr per size, batch as colour), fig_steplaw_curves.png
(all curves, primary eval, per size), fig_seed_spread.png (|s0 - s1| along training).
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def _env(name):
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"set {name} (see fleet/gpu/README.md, 'Paths')")
    return v


PUB = _env("LOSSCAST_PUBLIC_DIR")
OUT = os.path.join(_env("LOSSCAST_WORKSPACE"), "notes/results")
FAMILY = os.environ.get("FAMILY", "gpu-steplaw")


def load():
    runs = []
    for d in sorted(glob.glob(os.path.join(PUB, f"lcv1_{FAMILY}_*"))):
        c = json.load(open(os.path.join(d, "config.json")))
        l = json.load(open(os.path.join(d, "losses.json")))
        e = json.load(open(os.path.join(d, "evals.json")))
        m = json.load(open(os.path.join(d, "meta.json")))
        runs.append(dict(c=c, l=l, e=e, m=m))
    return runs


def blew_up(l, thr=0.3):
    """True if the eval loss ever rises more than thr nats above its running minimum (after step 0)."""
    m = float("inf")
    for k in sorted(l, key=int)[1:]:
        m = min(m, l[k])
        if l[k] > m + thr:
            return True
    return False


def main():
    runs = load()
    os.makedirs(OUT, exist_ok=True)
    by_cfg = defaultdict(list)
    for r in runs:
        by_cfg[r["c"]["config_id"]].append(r)
    summ = []
    spreads, spread_c4 = [], []
    for cid, rs in by_cfg.items():
        c = rs[0]["c"]
        fin = {r["c"]["seed"]: r["l"][max(r["l"], key=int)] for r in rs}
        fin_c4 = {r["c"]["seed"]: r["e"]["c4_en"][max(r["l"], key=int)] for r in rs}
        blown = {r["c"]["seed"]: blew_up(r["l"]) for r in rs}
        row = dict(config_id=cid, size=rs[0]["c"]["run_id"].split("_")[2], n_params=c["n_params"],
                   lr=c["optimizer"]["lr"], batch_tokens=c["data"]["batch_tokens"], tokens=c["data"]["tokens_total"],
                   final=fin, final_c4=fin_c4, blew_up=blown, wall_min=[round(r["m"]["wall_seconds"] / 60, 1) for r in rs])
        if len(fin) == 2 and not any(blown.values()):
            row["seed_spread"] = abs(fin[0] - fin[1])
            row["seed_spread_c4"] = abs(fin_c4[0] - fin_c4[1])
            spreads.append(row["seed_spread"])
            spread_c4.append(row["seed_spread_c4"])
        summ.append(row)
    summ.sort(key=lambda r: (r["n_params"], r["lr"]))
    agg = {"n_runs": len(runs), "n_configs": len(by_cfg), "n_two_seed_stable": len(spreads),
           "n_two_seed_configs": sum(len(r["final"]) == 2 for r in summ),
           "n_two_seed_one_blew_up": sum(len(r["final"]) == 2 and sum(r["blew_up"].values()) == 1 for r in summ),
           "n_runs_blew_up": sum(sum(r["blew_up"].values()) for r in summ)}
    if spreads:
        s = np.array(spreads)
        agg.update(seed_spread_mean=float(s.mean()), seed_spread_median=float(np.median(s)),
                   seed_spread_max=float(s.max()), seed_sd_est=float(s.mean() * np.sqrt(np.pi) / 2),
                   seed_spread_c4_mean=float(np.mean(spread_c4)))
    json.dump({"aggregate": agg, "configs": summ}, open(os.path.join(OUT, f"{FAMILY}_public_summary.json"), "w"),
              indent=1)
    print(json.dumps(agg, indent=1))
    for r in summ:
        print(r["size"], f"lr={r['lr']:.3g} bs={r['batch_tokens']}", {k: round(v, 4) for k, v in r["final"].items()},
              f"spread={r.get('seed_spread', float('nan')):.4f}", "BLEW UP" if any(r["blew_up"].values()) else "")

    sizes = sorted({r["size"] for r in summ}, key=lambda s: float(s[:-1]))
    # fig 1: final loss vs lr, colour = log2 batch; runs far above the stable band drawn as triangles at the top
    fig, axes = plt.subplots(1, len(sizes), figsize=(2.3 * len(sizes), 2.6), squeeze=False)
    bvals = sorted({r["batch_tokens"] for r in summ})
    cmap = plt.get_cmap("viridis")
    col = {b: cmap(i / max(1, len(bvals) - 1)) for i, b in enumerate(bvals)}
    from matplotlib.ticker import LogLocator, NullFormatter
    for ax, sz in zip(axes[0], sizes):
        rows = [x for x in summ if x["size"] == sz]
        vals = [v for r in rows for sd, v in r["final"].items() if not r["blew_up"][sd]] or [3.5]
        lo = min(vals)
        top = max(vals) + 0.03
        for b in bvals:  # one line per batch size: mean final loss over stable seeds vs lr
            pts = sorted((r["lr"], np.mean([v for sd, v in r["final"].items() if not r["blew_up"][sd]]))
                         for r in rows if r["batch_tokens"] == b and not all(r["blew_up"].values()))
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col[b], lw=1.2, marker="o", ms=3.5)
        for r in rows:
            for sd, v in r["final"].items():
                if r["blew_up"][sd]:
                    ax.scatter(r["lr"], top - 0.01, marker="^", facecolor="none", edgecolor="r", s=26,
                               linewidth=0.9, zorder=3)
        ax.set_ylim(lo - 0.02, top)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{sz}", fontsize=8)
        ax.set_xlabel("peak lr", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("final loss, dclm_heldout (nats)", fontsize=7)
    hs = [plt.Line2D([], [], marker="o", ms=3.5, color=col[b], label=f"{b // 1024}k tok") for b in bvals]
    hs.append(plt.Line2D([], [], marker="^", ls="", color="w", markeredgecolor="r", label="blew up (off scale)"))
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=6, frameon=False, title="batch",
               title_fontsize=6)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(OUT, f"fig_{FAMILY}_lr_batch.png"), dpi=150)
    plt.close(fig)
    # fig 2: curves
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.2 * len(sizes), 3.0), squeeze=False, sharey=True)
    for ax, sz in zip(axes[0], sizes):
        for r in runs:
            if r["c"]["run_id"].split("_")[2] != sz:
                continue
            t = np.array([r["e"]["tokens"][k] for k in sorted(r["l"], key=int)]) / 1e9
            y = np.array([r["l"][k] for k in sorted(r["l"], key=int)])
            ax.plot(t[1:], y[1:], lw=0.7, alpha=0.8)
        ax.set_title(sz, fontsize=9)
        ax.set_xlabel("tokens (B)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_ylim(top=6.0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("dclm_heldout loss (nats)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig_{FAMILY}_curves.png"), dpi=130)
    plt.close(fig)
    # fig 3: seed spread along training
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for cid, rs in by_cfg.items():
        if len(rs) != 2:
            continue
        a, b = rs
        ks = sorted(set(a["l"]) & set(b["l"]), key=int)[1:]
        frac = np.array([int(k) for k in ks]) / a["c"]["schedule"]["total_steps"]
        ax.plot(frac, [abs(a["l"][k] - b["l"][k]) for k in ks], lw=0.7, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("fraction of training", fontsize=8)
    ax.set_ylabel("|seed0 - seed1| (nats)", fontsize=8)
    ax.set_title("seed spread along training, 2-seed configs", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig_{FAMILY}_seed_spread.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
