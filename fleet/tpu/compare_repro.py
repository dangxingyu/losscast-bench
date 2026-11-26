"""Compare reproduction curves (state/<run>.curve.json) to published NCPL Marin runs (repo data/train)."""
import glob, json, os, sys
STATE = os.path.join(os.environ["LOSSCAST_WORKSPACE"], "state")  # where lc_submit.py collect writes curves
REPO = os.path.join(os.environ["LOSSCAST_REPO"], "data/train")
PAIRS = {"adamw": ["ncpl_marin_sweep-130m-2B-adamw0848ae*", "ncpl_marin_sweep-130m-2B-adamw5098e9*"],
         "muon": ["ncpl_marin_sweep-130m-2B-muon02b4fc*"]}
rows = []
for opt, pubs in PAIRS.items():
    for seed in (0, 1):
        try:
            c = json.load(open(f"{STATE}/repro-{opt}-130m-s{seed}.curve.json"))
        except FileNotFoundError:
            continue
        ours = {int(k): v["eval/paloma/c4_en/loss"] for k, v in c["eval"].items() if "eval/paloma/c4_en/loss" in v}
        for pat in pubs:
            d = glob.glob(f"{REPO}/{pat}")[0]
            pub = {int(k): v for k, v in json.load(open(d + "/losses.json")).items()}
            common = sorted(s for s in pub if s in ours)
            late = [s for s in common if s >= 512]
            fin = max(pub)
            row = {"ours": f"{opt}-s{seed}", "published": d.split("/")[-1][:48], "n_common": len(common),
                   "ours_last_step": max(ours), "final_pub": pub[fin], "final_ours": ours.get(fin, ours.get(fin + 1)),
                   "mae_last90": sum(abs(ours[s] - pub[s]) for s in late) / max(1, len(late)),
                   "diffs": {s: round(ours[s] - pub[s], 4) for s in common}}
            if row["final_ours"] is not None:
                row["final_diff"] = row["final_ours"] - row["final_pub"]
            rows.append(row)
for r in rows:
    print(json.dumps(r))
json.dump(rows, open(f"{STATE}/repro_compare.json", "w"), indent=1)
