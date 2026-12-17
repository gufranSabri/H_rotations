# Writes direction sets as corpora in paper 1's format, so src/train.py trains
# its detector on them unchanged (plan section 11):
#
#     {pair}/dirs_{name}/
#         geometry.json     n_rows = L, n_segments = r, projections ["H"] (one channel)
#         manifest.jsonl    the reads/ records, labels included, idx order
#         00000/tokens.npy  (1 + T, L, r, 1) float16, row 0 the prompt's last position
#
# One pass over reads/ serves every set (N and X are read once per example).
# Resumable: examples whose tokens.npy exists are skipped; the manifest is written last.
# geometry.json records the set's fingerprint: a corpus built from other directions is rebuilt.

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from src.config import Config
from src.extract.reads import load_reads
from src.reads.data import load_records, reads_root
from src.reads.features import DirectionSet
from src.utils.logger import get_logger

logger = get_logger(__name__)
PREFIX = "dirs_"


def corpus_name(ds: DirectionSet) -> str:
    return PREFIX + ds.name


def corpus_dir(cfg: Config, ds: DirectionSet) -> Path:
    return cfg.pair_dir(cfg.dataset.name, cfg.llm.alias) / corpus_name(ds)


def _save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def build_corpora(cfg: Config, sets: list[DirectionSet], overwrite: bool = False) -> list[Path]:
    root = reads_root(cfg)
    recs = load_records(root)
    geo = json.loads((root / "geometry.json").read_text())
    todo = []
    for ds in sets:
        out = corpus_dir(cfg, ds)
        fp = ds.fingerprint()
        if (out / "manifest.jsonl").exists() and not overwrite:
            old = json.loads((out / "geometry.json").read_text()).get("fingerprint")
            if old == fp:
                logger.info("corpus %s exists, skipping", out.name)
                continue
            logger.warning("corpus %s was built from other directions (%s != %s): rebuilding", out.name, old, fp)
            (out / "manifest.jsonl").unlink()
            overwrite_this = True
        else:
            overwrite_this = overwrite
        out.mkdir(parents=True, exist_ok=True)
        (out / "geometry.json").write_text(json.dumps({
            "llm": geo["llm"], "geometry": geo["geometry"], "n_segments": ds.r, "n_rows": ds.n_layers,
            "projections": ["H"], "pool": "directions", "source": f"directions:{ds.name}", "view": ds.view,
            "fingerprint": fp, "prompt_row": True}, indent=2))
        todo.append((ds, out, overwrite_this))
    if not todo:
        return [corpus_dir(cfg, ds) for ds in sets]

    views = sorted({ds.view for ds, _, _ in todo})
    logger.info("building %d corpora (%s) from %s over %d examples", len(todo),
                ", ".join(o.name for _, o, _ in todo), root, len(recs))
    for i, rec in enumerate(recs):
        pending = [(ds, out) for ds, out, ow in todo if ow or not (out / rec["dir"] / "tokens.npy").exists()]
        if pending:
            r = load_reads(root, rec, views=tuple(views))
            arrs = {v: np.asarray(r[v], dtype=np.float32) for v in views}
            for ds, out in pending:
                feat = ds.project(arrs[ds.view])                       # (1 + T, L, r)
                (out / rec["dir"]).mkdir(exist_ok=True)
                _save(out / rec["dir"] / "tokens.npy", feat[..., None].astype(np.float16))
        if (i + 1) % 1000 == 0:
            logger.info("  %d / %d", i + 1, len(recs))
    for _, out, _ in todo:
        slim = [{k: rec[k] for k in ("idx", "dir", "n_tokens", "score", "label") if k in rec} for rec in recs]
        tmp = out / "manifest.jsonl.tmp"
        tmp.write_text("".join(json.dumps(s) + "\n" for s in slim))
        os.replace(tmp, out / "manifest.jsonl")
    return [corpus_dir(cfg, ds) for ds in sets]
