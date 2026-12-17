# Shared CLI plumbing for the discovery scripts: --config plus detector.py-style
# --set overrides, logging into the stage's own folder.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import Config, load_config  # noqa: E402
from src.reads.data import stage_dir  # noqa: E402
from src.utils.logger import setup_logging  # noqa: E402


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                    help="config override, as in detector.py (e.g. runs_root=/scratch/runs)")
    return ap


def overrides_from(items: list[str]) -> dict:
    # --set a.b=c flags -> nested override dict, values parsed as YAML (as detector.py does).
    overrides: dict = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        node = overrides
        for part in key.split(".")[:-1]:
            node = node.setdefault(part, {})
        node[key.split(".")[-1]] = yaml.safe_load(value)
    return overrides


def load(args, stage: str) -> tuple[Config, Path]:
    cfg = load_config(args.config, overrides_from(args.set))
    out = stage_dir(cfg, stage)
    setup_logging(log_file=out / f"{stage}.log")
    return cfg, out


def passthrough(args) -> list[str]:
    # The --set flags again, for subprocesses (detector.py train).
    return list(args.set)
