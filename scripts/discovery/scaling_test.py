#!/usr/bin/env python3
# Phase 1.3 (plan section 4.0): is H only badly scaled?
#
# Paper 1 standardises each channel with ONE mean/std shared by all layers and
# segments. Raw H grows with depth and has a few huge coordinates, so under that
# scaling they can drown out the rest; Q/K come after the layer norm and suffer
# less. This retrains paper 1's detector on three features under both scalings:
#
#     feature  corpus     channels    scaling
#     hs       hs/        H           channel | cell
#     hsn      hsn/       H           channel | cell
#     qk       default/   Q, K        channel | cell
#
# "cell" = one mean/std per (layer, segment, channel), train split only
# (model.scaling, src/data/dataset.py). The split is fixed (train.split_seed, default
# the config's seed) and each seed changes only the init / batch order, so every run is
# scored on the same test examples and the deltas
# are paired.
#
# Each run is `detector.py train` in its own process (as the QKV-Lens sweeps
# do), under runs/discovery/{dataset}/{llm}/scaling_test/{feature}_{scaling}_split{k}_s{seed}/.
# Finished runs (results.json present) are skipped, so the script resumes.
# Writes scaling_test.csv and scaling_test.md next to them.
#
#   python scripts/discovery/scaling_test.py --config configs/truthfulqa/qwen2.5_1.5b.yaml

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from common import overrides_from  # noqa: E402
from src.config import load_config  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

log = get_logger("scaling_test")

# feature -> --set overrides selecting its corpus and channels
FEATURES = {
    "hs": ["extract.source=hidden-states", "model.keep_channels=null"],
    "hsn": ["extract.source=hidden-states-normed", "model.keep_channels=null"],
    "qk": ["extract.source=qkv", "model.keep_channels=[Q,K]"],
}
SCALINGS = ("channel", "cell")


def run_one(config: str, run_name: str, overrides: list[str], run_dir: Path) -> dict | None:
    cmd = [sys.executable, str(REPO_ROOT / "detector.py"), "--config", config, "train", "--run-name", run_name]
    for o in overrides:
        cmd += ["--set", o]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        log.error("%s failed (exit %d), see %s/train.log\n%s", run_name, proc.returncode, run_dir,
                  "\n".join(proc.stderr.strip().splitlines()[-15:]))
        return None
    log.info("  done in %.0fs", time.time() - t0)
    return json.loads((run_dir / "results.json").read_text())


def mean_sd(xs: list[float]) -> str:
    if not xs:
        return "-"
    a = 100 * np.asarray(xs)
    return f"{a.mean():.1f} ± {a.std(ddof=1):.1f}" if len(a) > 1 else f"{a[0]:.1f}"


def write_report(rows: list[dict], out_dir: Path, header: str) -> None:
    with open(out_dir / "scaling_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by = {(r["feature"], r["scaling"], r["seed"]): r["test_auroc"] for r in rows}
    seeds = sorted({r["seed"] for r in rows})

    def paired(a: tuple[str, str], b: tuple[str, str]) -> list[float]:
        return [by[(*a, s)] - by[(*b, s)] for s in seeds if (*a, s) in by and (*b, s) in by]

    lines = [f"# Scaling test (plan §4.0): {header}", "",
             f"Test AUROC × 100, mean ± sd over training seeds {seeds}, one fixed split.", "",
             "| Feature | per-channel | per-cell | cell − channel (paired) |", "|---|---|---|---|"]
    for feat in FEATURES:
        ch = [by[(feat, "channel", s)] for s in seeds if (feat, "channel", s) in by]
        ce = [by[(feat, "cell", s)] for s in seeds if (feat, "cell", s) in by]
        lines.append(f"| {feat} | {mean_sd(ch)} | {mean_sd(ce)} | {mean_sd(paired((feat, 'cell'), (feat, 'channel')))} |")
    lines += ["", "Gap to Q+K under each scaling (Q+K − feature, paired). The question: does per-cell scaling close it?", "",
              "| Feature | gap, per-channel | gap, per-cell |", "|---|---|---|"]
    for feat in ("hs", "hsn"):
        lines.append(f"| {feat} | {mean_sd(paired(('qk', 'channel'), (feat, 'channel')))} "
                     f"| {mean_sd(paired(('qk', 'cell'), (feat, 'cell')))} |")
    lines += ["", "TruthfulQA's test slice is ~200 examples, so a single AUROC is about ±5 points; read the paired deltas.", ""]
    (out_dir / "scaling_test.md").write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 1.3: per-channel vs per-cell input scaling")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", default="42,43,44", help="training seeds (init / batch order)")
    ap.add_argument("--split-seed", type=int, default=None, help="split seed (default: train.split_seed or train.seed)")
    ap.add_argument("--features", default=",".join(FEATURES))
    ap.add_argument("--scalings", default=",".join(SCALINGS))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="extra overrides for every run, e.g. train.epochs=5 for a quick pass")
    args = ap.parse_args()
    setup_logging()

    cfg = load_config(args.config, overrides_from(args.set))
    seeds = [int(s) for s in args.seeds.split(",")]
    split_seed = args.split_seed if args.split_seed is not None else (
        cfg.train.split_seed if cfg.train.split_seed is not None else cfg.train.seed)
    features = args.features.split(",")
    scalings = args.scalings.split(",")
    for f in features:
        if f not in FEATURES:
            raise SystemExit(f"unknown feature {f!r}; choose from {list(FEATURES)}")
    rel = Path("discovery") / cfg.dataset.name / cfg.llm.alias / "scaling_test"
    out_dir = Path(cfg.runs_root) / rel

    jobs = [(f, sc, s) for s in seeds for f in features for sc in scalings]
    log.info("%d runs (%s x %s x seeds %s) -> %s", len(jobs), features, scalings, seeds, out_dir)
    rows = []
    for k, (feat, scaling, seed) in enumerate(jobs, 1):
        name = f"{feat}_{scaling}_split{split_seed}_s{seed}"
        run_dir = out_dir / name
        overrides = FEATURES[feat] + [f"model.scaling={scaling}", f"train.seed={seed}",
                                      f"train.split_seed={split_seed}"] + args.set
        if (run_dir / "results.json").exists():
            log.info("[%d/%d] %s: already done", k, len(jobs), name)
            res = json.loads((run_dir / "results.json").read_text())
        else:
            log.info("[%d/%d] %s", k, len(jobs), name)
            res = run_one(args.config, str(rel / name), overrides, run_dir)
            if res is None:
                continue
        te = res.get("test", {})
        rows.append({"feature": feat, "scaling": scaling, "seed": seed,
                     "test_auroc": te.get("auroc"), "val_auroc": res.get("val_auroc"),
                     "best_epoch": res.get("best_epoch")})
        log.info("    test AUROC %.4f  (val %.4f, best epoch %s)", te.get("auroc", float("nan")),
                 res.get("val_auroc", float("nan")), res.get("best_epoch"))
        write_report(rows, out_dir, f"{cfg.dataset.name} × {cfg.llm.name}")

    if not rows:
        log.error("no run finished")
        return 1
    log.info("report -> %s", out_dir / "scaling_test.md")
    print((out_dir / "scaling_test.md").read_text())
    return 0 if len(rows) == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
