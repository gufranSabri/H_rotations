# Paper 1's full detector on any corpus, one `detector.py train` subprocess per run
# (as the QKV-Lens sweeps do, so logs and run dirs are exactly the usual ones).
# Every run fixes train.split_seed to the discovery split, so seeds vary only the
# init / batch order and all runs are scored on the same test examples.

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def train_detector(config: str, runs_root: str, run_name: str, overrides: list[str]) -> dict | None:
    # run_name is relative to runs_root; returns results.json, or None if the run failed.
    run_dir = Path(runs_root) / run_name
    if (run_dir / "results.json").exists():
        logger.info("  %s: already done", run_name)
        return json.loads((run_dir / "results.json").read_text())
    cmd = [sys.executable, str(REPO_ROOT / "detector.py"), "--config", config, "train", "--run-name", run_name]
    for o in overrides + [f"runs_root={runs_root}"]:
        cmd += ["--set", o]
    logger.info("  training %s", run_name)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        logger.error("%s failed (exit %d), see %s/train.log\n%s", run_name, proc.returncode, run_dir,
                     "\n".join(proc.stderr.strip().splitlines()[-15:]))
        return None
    res = json.loads((run_dir / "results.json").read_text())
    logger.info("  %s: test AUROC %.4f (val %.4f, epoch %s) in %.0fs", run_name, res.get("test", {}).get("auroc", float("nan")),
                res.get("val_auroc", float("nan")), res.get("best_epoch"), time.time() - t0)
    return res


def corpus_overrides(corpus: str | None, scaling: str, seed: int, split_seed: int) -> list[str]:
    # corpus None = the QKV default/ corpus read as Q+K (paper 1's detector input).
    base = ["extract.source=qkv", "model.keep_channels=[Q,K]"] if corpus is None else \
        [f"extract.corpus={corpus}", "model.keep_channels=null"]
    return base + [f"model.scaling={scaling}", f"train.seed={seed}", f"train.split_seed={split_seed}"]
