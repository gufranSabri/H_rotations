# The "reads" corpus: the un-pooled residual stream every later step reads
# directions from (plan section 3), written from the SAME decode as the QKV
# default/ field so the two can be checked against each other exactly.
#
#     {data_root}/{dataset}/{llm_alias}/reads/
#         geometry.json      model geometry, hidden size, what each file holds
#         manifest.jsonl     same records as default/'s (labels included, filled in by `label`)
#         00000/N.npy        (1 + T, L, hidden) float16  q_proj's input: block l's pre-attention norm output
#         00000/X.npy        (1 + T, L, hidden) float16  that norm's input: the raw residual stream entering block l
#         00000/C.npy        (1 + T, 2) float32          log-prob of the greedy token, entropy (nats); row 0 NaN
#         00000/meta.txt     prompt / response / gold (lets `label` treat reads/ like any variant)
#
# Row 0 is the prompt's last position, row t + 1 generated token t, the same
# convention as every tokens.npy. Nothing is pooled here: pooled Q/K/N, the
# ladder rows and the learned directions are all computed offline from N and X.
#
# Why both N and X: Q/K are linear in N (Q = W_Q N + b), so N is what any
# direction "reads"; X is ladder row A0 (before the norm) and, being the
# residual stream itself, is what steering would edit.

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.config import Config
from src.extract.qkv_hooks import CONF_COLUMNS, ModelGeometry

READS_DIR = "reads"
READ_VIEWS = ("N", "X")     # per-layer hidden-size views, float16
CONF_VIEW = "C"             # per-token confidence, float32
READ_FILES = (*READ_VIEWS, CONF_VIEW)


def reads_dir(cfg: Config) -> Path:
    return cfg.pair_dir(cfg.dataset.name, cfg.llm.alias) / READS_DIR


def _save_npy(path: Path, arr: np.ndarray) -> None:
    # Write-then-rename, so a job killed mid-write never leaves a truncated file behind.
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def write_reads(out_dir: Path, activations: dict[str, torch.Tensor], save_dtype: torch.dtype) -> None:
    # activations: capture_all(..., capture_reads=True)'s row, already cut to
    # the same (1 + T) rows as the variant fields. meta.txt is written by the caller.
    out_dir.mkdir(parents=True, exist_ok=True)
    n_rows = {activations[v].shape[0] for v in READ_FILES}
    if len(n_rows) != 1:
        raise ValueError(
            f"reads views disagree on row count: "
            f"{ {v: tuple(activations[v].shape) for v in READ_FILES} }"
        )
    for view in READ_VIEWS:
        _save_npy(out_dir / f"{view}.npy", activations[view].to(save_dtype).numpy())
    _save_npy(out_dir / f"{CONF_VIEW}.npy", activations[CONF_VIEW].float().numpy())


def is_read(out_dir: Path) -> bool:
    return all((out_dir / f"{v}.npy").exists() for v in READ_FILES) and (out_dir / "meta.txt").exists()


def write_reads_geometry(root: Path, cfg: Config, geom: ModelGeometry, save_dtype: torch.dtype) -> None:
    root.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        {
            "llm": cfg.llm.name,
            "geometry": asdict(geom),
            "views": {
                "N": "input of q_proj (pre-attention norm output), per layer",
                "X": "input of the pre-attention norm (raw residual stream), per layer",
                "C": list(CONF_COLUMNS),
            },
            "dtype": str(save_dtype).removeprefix("torch."),
            "prompt_row": True,
        },
        indent=2,
    )
    tmp = root / "geometry.json.tmp"
    tmp.write_text(text)
    os.replace(tmp, root / "geometry.json")


def load_reads(root: Path, rec: dict, views: tuple[str, ...] = READ_FILES, mmap: bool = True) -> dict[str, np.ndarray]:
    # {view: array} for one manifest record. mmap by default: a (1 + T, 32, 4096)
    # fp16 file is ~0.26 MB per token and most callers want one layer or the token mean.
    mode = "r" if mmap else None
    return {v: np.load(root / rec["dir"] / f"{v}.npy", mmap_mode=mode) for v in views}
