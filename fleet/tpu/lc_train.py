# LossCast-Bench v1 TPU data fleet: one Marin-recipe pretraining run on an Iris TPU slice.
#
#   LC_SPEC='{"run_id": ..., ...}' python -m losscast_tpu.lc_train
#
# The run spec (see lc_submit.py) fixes model, optimizer, schedule, batch, seed and data mix (MIXES below; Llama-3
# tokenizer, existing pinned Marin caches, never rebuilt, checked for deleted chunks before training), eval on fixed
# Paloma validation caches. Eval loss is logged every `steps_per_eval` steps
# (fixed token interval for a fixed batch) to $LOSSCAST_GCS_ROOT/<split>/<run_id>/curve.json and to
# stdout as "LOSSCAST_EVAL {json}" lines. Checkpoints go to the same prefix; a restarted task resumes.
import dataclasses
import json
import logging
import math
import os
import sys
import time
from datetime import timedelta
from typing import Any, Mapping, Optional

import draccus
import jax
import jmp
from levanter.checkpoint import CheckpointerConfig
from levanter.data.text.datasets import DatasetComponent, LmDataConfig, UrlDatasetSourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.main import train_lm
from levanter.main.train_lm import TrainLmConfig
from levanter.models.llama import LlamaConfig
from levanter.optim.config import OptimizerConfig
from levanter.store.cache import CacheOptions
from levanter.tracker.tracker import NoopTracker, Tracker, TrackerConfig
from levanter.trainer import TrainerConfig
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger("losscast")
TOKENIZER = "meta-llama/Meta-Llama-3.1-8B"


def need(name: str) -> str:
    """Required environment variable (no internal defaults; lc_submit.py forwards these to the job)."""
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"set {name}")
    return v.rstrip("/")


# Marin's pinned Llama-3 caches, relative to $LOSSCAST_DATA_BUCKET (the bucket that holds Marin's tokenized data,
# in the same region as the TPUs). Raw paths are identity only; caches are never rebuilt.

MIXES = {  # name -> {component: (cache, raw source (identity only), weight, text key)}
    # NCPL/Marin optimizer-study mix. NOTE (2026-11-26): the dclm_baseline-0206f1 token chunks were deleted from the
    # store (ledger/offsets remain, reads return zeros), so this mix cannot currently be trained; check_caches refuses.
    "dclm": {
        "dclm_baseline": ("tokenized/dclm_baseline-0206f1/", "raw/dclm/a3b142c", 3.8, "text"),
        "starcoderdata": ("tokenized/starcoderdata-12f018/", "raw/starcoderdata-720c8c", 0.25, "content"),
        "proofpile_2": ("tokenized/proofpile_2-4a35c7/", "raw/proof-pile-2-f1b1d8", 0.055, "text"),
    },
    # Marin's current pretraining mix (Nemotron-CC buckets + StarCoder + Proof-Pile-2), weights as in marin
    # experiments/references/train_delphi_seeds.py (token proportions). Family A-MARIN-NCC.
    "nemotron": {
        "nemotron_cc/hq_actual": ("tokenized/nemotron_cc/hq_actual-5af4cc", "raw/nemotro-cc-eeb783", 0.91351, "text"),
        "nemotron_cc/hq_synth": ("tokenized/nemotron_cc/hq_synth-3525e2", "raw/nemotro-cc-eeb783", 2.72, "text"),
        "nemotron_cc/medium_high": ("tokenized/nemotron_cc/medium_high-d21701", "raw/nemotro-cc-eeb783", 0.82471, "text"),
        "nemotron_cc/medium": ("tokenized/nemotron_cc/medium-d86506", "raw/nemotro-cc-eeb783", 3.38, "text"),
        "nemotron_cc/medium_low": ("tokenized/nemotron_cc/medium_low-0fdb07", "raw/nemotro-cc-eeb783", 1.54, "text"),
        "nemotron_cc/low_actual": ("tokenized/nemotron_cc/low_actual-cb3f2c", "raw/nemotro-cc-eeb783", 0.70123, "text"),
        "nemotron_cc/low_synth": ("tokenized/nemotron_cc/low_synth-3c57b3", "raw/nemotro-cc-eeb783", 0.62771, "text"),
        "starcoderdata": ("tokenized/starcoderdata-12f018/", "raw/starcoderdata-720c8c", 0.25, "content"),
        "proofpile_2": ("tokenized/proofpile_2-4a35c7/", "raw/proof-pile-2-f1b1d8", 0.055, "text"),
    },
}
# Stratified 24B-token subset of the "nemotron" mix (tpufleet 2026-11-26; built by make_subset.py: 256 evenly spaced
# blocks of whole documents per component, token share = mix weight), copied with the Paloma eval caches to every
# region's bucket under SUBSET_PREFIX so that non-us-central2 TPUs read in-region data. Same weights as "nemotron".
SUBSET_PREFIX = os.environ.get("LOSSCAST_SUBSET_PREFIX", "").strip("/") + "/"  # relative to the data bucket
MIXES["nemotron_sub"] = {k: (SUBSET_PREFIX + c, raw, w, key) for k, (c, raw, w, key) in MIXES["nemotron"].items()}
PALOMA = {
    "c4_en": "c4_en-cf1f79",
    "dolma-v1_5": "dolma-v1_5-d3bed7",
    "wikitext_103": "wikitext_103-1f5636",
    "falcon-refinedweb": "falcon-refinedweb-75d43b",
    "dolma_100_programing_languages": "dolma_100_programing_languages-369132",
    "m2d2_s2orc_unsplit": "m2d2_s2orc_unsplit-7dbcc1",
}


def _metadata(path: str) -> str:
    import urllib.request

    req = urllib.request.Request(f"http://metadata.google.internal/computeMetadata/v1/{path}",
                                 headers={"Metadata-Flavor": "Google"})
    return urllib.request.urlopen(req, timeout=10).read().decode()


def local_bucket() -> str:
    """This VM's regional bucket, for LOSSCAST_DATA_BUCKET / LOSSCAST_GCS_ROOT = "auto" (jobs that may be placed in
    any region read data and write checkpoints in their own region). LOSSCAST_REGION_BUCKETS = JSON {region: bucket}."""
    zone = _metadata("instance/zone").rsplit("/", 1)[-1]  # projects/<n>/zones/us-east5-b
    region = zone.rsplit("-", 1)[0]
    buckets = json.loads(need("LOSSCAST_REGION_BUCKETS"))
    if region not in buckets:
        raise SystemExit(f"LOSSCAST_FATAL no data bucket for region {region}")
    return buckets[region].rstrip("/")


def data_bucket() -> str:
    b = need("LOSSCAST_DATA_BUCKET")
    return local_bucket() if b == "auto" else b


def gcs_root() -> str:
    r = need("LOSSCAST_GCS_ROOT")
    return f"{local_bucket()}/{need('LOSSCAST_STORE_PREFIX').strip('/')}" if r == "auto" else r


def data_config(eval_sets: list[str], mix: str) -> LmDataConfig:
    bucket = data_bucket()
    if mix == "nemotron_sub" and SUBSET_PREFIX == "/":
        raise SystemExit("set LOSSCAST_SUBSET_PREFIX for data mix nemotron_sub")
    components, weights = {}, {}
    for name, (cache, raw, weight, key) in MIXES[mix].items():
        cache, raw = f"{bucket}/{cache}", f"{bucket}/{raw}"
        fmt = TextLmDatasetFormat(text_key=key)
        src = UrlDatasetSourceConfig(cache_dir=cache, format=fmt, tags=[], train_urls=[raw], validation_urls=[])
        components[name] = DatasetComponent(source=src, cache_dir=cache, format=fmt, pack=None, split="validation",
                                            flat_cache=False, tags=[])
        weights[name] = weight
    for short in eval_sets:
        cache = f"{bucket}/{SUBSET_PREFIX if mix == 'nemotron_sub' else ''}tokenized/paloma/{PALOMA[short]}"
        raw = f"{bucket}/raw/paloma-fc6827/65cd6fc/{short}/val/val*.jsonl.gz"
        fmt = TextLmDatasetFormat(text_key="text")
        src = UrlDatasetSourceConfig(cache_dir=cache, format=fmt, tags=[], train_urls=[], validation_urls=[raw])
        components[f"paloma/{short}"] = DatasetComponent(source=src, cache_dir=cache, format=fmt, pack=None,
                                                         split="validation", flat_cache=False, tags=[])
        weights[f"paloma/{short}"] = 0.0
    return LmDataConfig(tokenizer=TOKENIZER, cache_dir=None, components=components, train_weights=weights,
                        auto_build_caches=False, cache_options=CacheOptions(batch_size=128), shuffle=True,
                        permutation_type="feistel", block_cross_document_attention=True, enforce_eos=True,
                        mixture_block_size=2048, stop_strategy="restart", shuffle_before_trainval_split=True)


class CurveTracker(Tracker):
    """Keeps eval losses (all eval steps) and train loss (every `train_every` steps); rewrites curve.json on
    every eval and prints one LOSSCAST_EVAL line per eval step. Merges with an existing curve on resume."""

    name: str = "losscast_curve"

    def __init__(self, out: str, run_id: str, train_every: int):
        self.path = f"{out}/curve.json"
        self.run_id, self.train_every = run_id, train_every
        self.curve = {"run_id": run_id, "eval": {}, "train": {}, "throughput": {}}
        try:
            old = json.loads(StoragePath(self.path).read_text())
            self.curve["eval"].update(old.get("eval", {}))
            self.curve["train"].update(old.get("train", {}))
            self.curve["throughput"].update(old.get("throughput", {}))
            print(f"LOSSCAST_RESUME {json.dumps({'run_id': run_id, 'eval_steps': len(self.curve['eval'])})}", flush=True)
        except Exception:  # first start
            pass
        self.t0 = time.time()

    def log_hyperparameters(self, hparams):
        pass

    def log(self, metrics: Mapping[str, Any], *, step: Optional[int], commit=None):
        if step is None:
            return
        flat = {}
        for k, v in metrics.items():
            try:
                flat[k] = float(v)
            except Exception:
                continue
        ev = {k: v for k, v in flat.items() if k.startswith("eval/") and k.endswith("loss") and math.isfinite(v)}
        if ev:
            self.curve["eval"].setdefault(str(step), {}).update(ev)
            print("LOSSCAST_EVAL " + json.dumps({"run_id": self.run_id, "step": step, **ev,
                                                  "wall": round(time.time() - self.t0, 1)}), flush=True)
            self._flush()
        if "train/loss" in flat and step >= 50 and flat["train/loss"] < 1.5:
            # Real web text cannot reach this in 50 steps; it means degenerate data (e.g. zero-filled cache).
            print("LOSSCAST_FATAL " + json.dumps({"run_id": self.run_id, "step": step, "loss": flat["train/loss"],
                                                   "why": "train loss < 1.5 at step >= 50: degenerate data"}), flush=True)
            self._flush()
            raise SystemExit(3)
        if "train/loss" in flat and step % self.train_every == 0:
            self.curve["train"][str(step)] = flat["train/loss"]
            tp = {k: v for k, v in flat.items() if k.startswith("throughput/")}
            if tp:
                self.curve["throughput"][str(step)] = tp
            if step % (self.train_every * 10) == 0:
                print("LOSSCAST_TRAIN " + json.dumps({"run_id": self.run_id, "step": step, "loss": flat["train/loss"],
                                                       **{k: v for k, v in tp.items() if "mfu" in k or "tokens_per_second" in k or "duration" in k}}), flush=True)

    def _flush(self):
        try:
            StoragePath(self.path).write_text(json.dumps(self.curve))
        except Exception as e:  # never kill training over a log write
            print(f"LOSSCAST_WARN curve write failed: {e!r}", flush=True)

    def log_summary(self, metrics):
        pass

    def log_artifact(self, artifact_path, *, name=None, type=None):
        pass

    def finish(self):
        self.curve["finished_at"] = time.time()
        self._flush()
        print("LOSSCAST_DONE " + json.dumps({"run_id": self.run_id, "n_eval": len(self.curve["eval"])}), flush=True)


@TrackerConfig.register_subclass("losscast_curve")
@dataclasses.dataclass
class CurveTrackerConfig(TrackerConfig):
    output_path: str = ""
    run_id: str = ""
    train_every: int = 10

    def init(self, run_id):
        if jax.process_index() != 0:
            return NoopTracker()
        record_start(json.loads(os.environ["LC_SPEC"]), self.output_path)
        return CurveTracker(self.output_path, self.run_id, self.train_every)


def build(spec: dict) -> tuple[TrainLmConfig, str]:
    run_id = spec["run_id"]
    out = f"{gcs_root()}/{spec.get('split_dir', 'runs')}/{run_id}"
    m, t = spec["model"], dict(spec["train"])
    if t.get("per_device_parallelism") == "auto":  # max sequences per chip per microbatch, by TPU generation
        t["per_device_parallelism"] = t["per_device_eval_parallelism"] = auto_pdp(spec)
    model = LlamaConfig(max_seq_len=t["seq_len"], hidden_dim=m["hidden_dim"], intermediate_dim=m["intermediate_dim"],
                        num_layers=m["num_layers"], num_heads=m["num_heads"], num_kv_heads=m.get("num_kv_heads", m["num_heads"]),
                        tie_word_embeddings=m.get("tie_word_embeddings", False), gradient_checkpointing=True,
                        scan_layers=True)
    optimizer = draccus.decode(OptimizerConfig, dict(spec["optimizer"]))
    trainer = TrainerConfig(
        seed=spec["seed"], id=run_id,
        tracker=(CurveTrackerConfig(output_path=out, run_id=run_id, train_every=t.get("train_log_every", 10)),),
        mp=jmp.get_policy("p=f32,c=bfloat16"),
        train_batch_size=t["batch_size"], per_device_parallelism=t.get("per_device_parallelism", -1),
        per_device_eval_parallelism=t.get("per_device_eval_parallelism", t.get("per_device_parallelism", -1)),
        num_train_steps=t["num_train_steps"], steps_per_eval=t["steps_per_eval"], max_eval_batches=t.get("max_eval_batches"),
        require_accelerator=True,
        checkpointer=CheckpointerConfig(base_path=f"{out}/checkpoints", keep=[], save_interval=timedelta(minutes=t.get("ckpt_minutes", 20)),
                                        append_run_id_to_base_path=False, delete_old_temp_checkpoints=True,
                                        keep_last_temporary_checkpoints=1),
    )
    cfg = TrainLmConfig(data=data_config(spec.get("eval_sets", ["c4_en"]), spec["data_mix"]), trainer=trainer, model=model,
                        optimizer=optimizer, train_seq_len=t["seq_len"], data_seed=spec.get("data_seed"),
                        z_loss_weight=spec.get("z_loss_weight", 0.0), hf_save_path=None, hf_upload=None)
    return cfg, out


def accelerator_type() -> str:
    try:
        return _metadata("instance/attributes/accelerator-type").strip()
    except Exception:
        return os.environ.get("TPU_ACCELERATOR_TYPE", "unknown")


# HBM per chip: v4 32 GB, v5p 95 GB, v6e 32 GB, v5e 16 GB. 4 x 4096-token sequences per chip fit on v4 at 300M.
PDP_CAP = {"v4": 4, "v5p": 8, "v6e": 4, "v5litepod": 2, "v5e": 2}
CHIPS_PER_CORE_UNIT = {"v4": 2, "v5p": 2}  # v4-8 / v5p-8 = 4 chips; v6e-N / v5litepod-N = N chips


def auto_pdp(spec: dict) -> int:
    acc = accelerator_type()  # e.g. v5p-8, v6e-4, v5litepod-8, v4-16
    gen, _, n = acc.partition("-")
    chips = int(n) // CHIPS_PER_CORE_UNIT.get(gen, 1) if n.isdigit() else 4
    per_chip = max(1, spec["train"]["batch_size"] // chips)
    cap = PDP_CAP.get(gen, 2)
    return max(d for d in range(1, min(cap, per_chip) + 1) if per_chip % d == 0)


def record_start(spec: dict, out: str) -> None:
    """Called from the tracker init (process 0, after jax.distributed.initialize); never before it."""
    record = {"spec": spec, "marin_commit": os.environ.get("LC_MARIN_COMMIT"), "accelerator": accelerator_type(),
              "fleet_commit": os.environ.get("LC_FLEET_COMMIT"), "device": str(jax.devices()[0]),
              "n_devices": jax.device_count(), "n_processes": jax.process_count(), "started_at": time.time()}
    try:
        record["levanter_config"] = draccus.encode(build(spec)[0])
    except Exception as e:
        record["levanter_config_error"] = repr(e)
    try:
        old = None
        p = StoragePath(f"{out}/run_config.json")
        try:
            old = json.loads(p.read_text())
        except Exception:
            pass
        if old is not None:  # resumed attempt: keep the first record, log the restart
            old.setdefault("restarts", []).append(time.time())
            record = old
        p.write_text(json.dumps(record, default=str, indent=1))
    except Exception as e:
        print(f"LOSSCAST_WARN config write failed: {e!r}", flush=True)
    print("LOSSCAST_START " + json.dumps({"run_id": spec["run_id"], "out": out.split("/", 3)[-1],
                                           "accelerator": record.get("accelerator"), "n_devices": jax.device_count(),
                                           "n_processes": jax.process_count(), "device": str(jax.devices()[0])}),
          flush=True)


def check_caches(cfg: TrainLmConfig) -> None:
    """Fail closed if a cache lost its token chunks. Marin caches whose `input_ids/data/c/` chunks were deleted
    still load (ledger + offsets remain) and tensorstore silently returns all-zero tokens (seen 2026-11-26 for
    tokenized/dclm_baseline-0206f1). No JAX here: this runs before jax.distributed.initialize."""
    import gcsfs

    fs = gcsfs.GCSFileSystem()
    bad = []
    for name, comp in cfg.data.components.items():
        split = "train" if cfg.data.train_weights.get(name, 0) > 0 else "validation"
        root = f"{comp.cache_dir.rstrip('/')}/{split}/input_ids/data".removeprefix("gs://")
        try:
            entries = {p.rsplit("/", 1)[-1] for p in fs.ls(root)}
        except Exception as e:
            bad.append(f"{name}: {root}: {e!r}")
            continue
        if "c" not in entries:
            bad.append(f"{name}: {root} has no chunk directory (entries: {sorted(entries)})")
    if bad:
        print("LOSSCAST_FATAL missing token data: " + " | ".join(bad), flush=True)
        raise SystemExit(2)


def main():
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    spec = json.loads(os.environ["LC_SPEC"])
    cfg, out = build(spec)  # pure config; no JAX backend calls before levanter.initialize inside train_lm.main
    check_caches(cfg)
    train_lm.main(cfg)


if __name__ == "__main__":
    main()
