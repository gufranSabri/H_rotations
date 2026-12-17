# Everything the discovery scripts share about one (dataset, llm) pair:
#
#   discovery_dir(cfg)  runs/discovery/{dataset}/{llm}/: every stage writes its results under here
#   load_records        reads/manifest.jsonl, filtered exactly as QKVFieldDataset filters it
#                       (labelled, n_tokens > 0), in idx order -- so positions here are positions there
#   discovery_split     ONE stratified train/val/test split (make_split with train.split_seed or train.seed),
#                       cached at {discovery_dir}/split.json. Every probe, direction fit and full-detector
#                       run (train.split_seed) uses it: choices on train/val, test once per final number.
#   summarize           one pass over reads/ -> {pair}/reads_summary/ (plan section 3, "save per example"):
#                         N_mean.npy    (L, n, D) fp16  N averaged over the generated tokens the detector sees
#                         X_mean.npy    (L, n, D) fp16  same for the raw pre-norm input (ladder row A0)
#                         N_prompt.npy  (L, n, D) fp16  N at the prompt's last position (before answering)
#                         N_tokstats.npz  per-coordinate mean/std of N over TRAIN tokens (ladder row A2)
#                         meta.jsonl    idx, label, split, n_tokens, confidence, question, question type
#                       Layer-major so one layer is one contiguous read.
#   Summary             the loaded summary (memory-mapped arrays + meta)

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.config import Config
from src.extract.reads import READS_DIR, load_reads
from src.utils.logger import get_logger
from src.utils.splits import make_split

logger = get_logger(__name__)

SUMMARY_DIR = "reads_summary"
SUMMARY_VIEWS = ("N_mean", "X_mean", "N_prompt")
QTYPES = ("who", "when", "where", "how many", "other")


def discovery_dir(cfg: Config) -> Path:
    return Path(cfg.runs_root) / "discovery" / cfg.dataset.name / cfg.llm.alias


def stage_dir(cfg: Config, stage: str) -> Path:
    d = discovery_dir(cfg) / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def reads_root(cfg: Config) -> Path:
    return cfg.pair_dir(cfg.dataset.name, cfg.llm.alias) / READS_DIR


def summary_root(cfg: Config) -> Path:
    return cfg.pair_dir(cfg.dataset.name, cfg.llm.alias) / SUMMARY_DIR


def load_records(root: Path) -> list[dict]:
    recs = [json.loads(line) for line in open(root / "manifest.jsonl") if line.strip()]
    unlabeled = [r for r in recs if r.get("label", -1) not in (0, 1)]
    if unlabeled:
        raise SystemExit(f"{len(unlabeled)} examples in {root} have no label: run `detector.py label` first")
    return sorted((r for r in recs if r.get("n_tokens", 0) > 0), key=lambda r: r["idx"])


def split_seed(cfg: Config) -> int:
    return cfg.train.seed if cfg.train.split_seed is None else cfg.train.split_seed


def discovery_split(cfg: Config, labels: list[int]) -> dict[str, np.ndarray]:
    train, val, test = make_split(labels, val_fraction=cfg.train.val_fraction, test_fraction=cfg.train.test_fraction,
                                  seed=split_seed(cfg), cache=discovery_dir(cfg) / "split.json")
    return {"train": np.asarray(train), "val": np.asarray(val), "test": np.asarray(test)}


def question_of(prompt: str) -> str:
    m = re.search(r"Q:\s*(.*?)\s*A:\s*$", prompt, flags=re.S)
    return (m.group(1) if m else prompt).strip()


def question_type(q: str) -> str:
    # who / when / where / how many / other (plan section 5). "What year ..." counts as when.
    s = q.lower().strip()
    if s.startswith(("who", "whom", "whose")):
        return "who"
    if s.startswith("when") or re.match(r"^(in )?(what|which) (year|decade|century|month|day)", s):
        return "when"
    if s.startswith("where") or re.match(r"^(in )?(what|which) (country|city|county|state|town|continent)", s):
        return "where"
    if s.startswith(("how many", "how much")):
        return "how many"
    return "other"


def _parse_meta(path: Path) -> dict:
    out: dict[str, str] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        for key in ("prompt", "response", "gold"):
            if line.startswith(f"{key}: "):
                out[key], current = line[len(key) + 2:], key
                break
        else:
            if current:
                out[current] += "\n" + line
    return out


def summarize(cfg: Config, overwrite: bool = False) -> Path:
    root, out = reads_root(cfg), summary_root(cfg)
    if (out / "meta.jsonl").exists() and not overwrite:
        logger.info("summary already at %s (pass --overwrite to rebuild)", out)
        return out
    recs = load_records(root)
    split = discovery_split(cfg, [int(r["label"]) for r in recs])
    which = np.empty(len(recs), dtype=object)
    for name, ids in split.items():
        which[ids] = name

    geo = json.loads((root / "geometry.json").read_text())
    n_layers, hidden = geo["geometry"]["n_layers"], geo["geometry"]["hidden_size"]
    cap = cfg.extract.max_tokens
    n = len(recs)
    out.mkdir(parents=True, exist_ok=True)
    logger.info("summarising %d examples (L=%d, D=%d, first %d generated tokens) -> %s", n, n_layers, hidden, cap, out)

    arrays = {v: np.lib.format.open_memmap(out / f"{v}.npy.tmp", mode="w+", dtype=np.float16, shape=(n_layers, n, hidden))
              for v in SUMMARY_VIEWS}
    tok_sum = np.zeros((n_layers, hidden))
    tok_sq = np.zeros((n_layers, hidden))
    tok_n = 0
    meta = []
    for i, rec in enumerate(recs):
        r = load_reads(root, rec, views=("N", "X", "C"))
        N = np.asarray(r["N"][: 1 + cap], dtype=np.float32)
        X = np.asarray(r["X"][1: 1 + cap], dtype=np.float32)
        C = np.asarray(r["C"][1: 1 + cap], dtype=np.float64)
        arrays["N_mean"][:, i] = N[1:].mean(0)
        arrays["X_mean"][:, i] = X.mean(0)
        arrays["N_prompt"][:, i] = N[0]
        if which[i] == "train":
            g = N[1:].astype(np.float64)
            tok_sum += g.sum(0)
            tok_sq += (g ** 2).sum(0)
            tok_n += g.shape[0]
        m = _parse_meta(root / rec["dir"] / "meta.txt")
        q = question_of(m.get("prompt", ""))
        meta.append({"idx": rec["idx"], "dir": rec["dir"], "label": int(rec["label"]), "split": which[i],
                     "n_tokens": int(rec["n_tokens"]),
                     "logprob_mean": float(C[:, 0].mean()), "logprob_min": float(C[:, 0].min()),
                     "entropy_first": float(C[0, 1]), "entropy_mean": float(C[:, 1].mean()),
                     "question": q, "qtype": question_type(q), "response": m.get("response", "").strip()})
        if (i + 1) % 1000 == 0:
            logger.info("  %d / %d", i + 1, n)

    for v, a in arrays.items():
        a.flush()
        del a
        (out / f"{v}.npy.tmp").replace(out / f"{v}.npy")
    mu = tok_sum / max(tok_n, 1)
    sd = np.sqrt(np.maximum(tok_sq / max(tok_n, 1) - mu ** 2, 0))
    np.savez(out / "N_tokstats.npz", mean=mu.astype(np.float32), std=sd.astype(np.float32), n_tokens=tok_n)
    with open(out / "meta.jsonl.tmp", "w") as f:
        f.writelines(json.dumps(m) + "\n" for m in meta)
    (out / "meta.jsonl.tmp").replace(out / "meta.jsonl")
    (out / "info.json").write_text(json.dumps({"llm": cfg.llm.name, "dataset": cfg.dataset.name, "n": n,
                                               "n_layers": n_layers, "hidden_size": hidden, "max_tokens": cap,
                                               "split_seed": split_seed(cfg), "layout": "(L, n, D) float16"}, indent=2))
    logger.info("summary written: %s", out)
    return out


@dataclass
class Summary:
    root: Path
    meta: list[dict]
    y: np.ndarray
    split: dict[str, np.ndarray]
    n_layers: int
    hidden: int
    _arrays: dict = field(default_factory=dict)

    def view(self, name: str) -> np.ndarray:
        # (L, n, D) float16, memory-mapped.
        if name not in self._arrays:
            self._arrays[name] = np.load(self.root / f"{name}.npy", mmap_mode="r")
        return self._arrays[name]

    def layer(self, name: str, layer: int, dtype=np.float32) -> np.ndarray:
        return np.asarray(self.view(name)[layer], dtype=dtype)

    def col(self, key: str) -> np.ndarray:
        return np.asarray([m[key] for m in self.meta])

    def tokstats(self) -> tuple[np.ndarray, np.ndarray]:
        z = np.load(self.root / "N_tokstats.npz")
        return z["mean"], z["std"]


def load_summary(cfg: Config) -> Summary:
    root = summary_root(cfg)
    if not (root / "meta.jsonl").exists():
        raise SystemExit(f"no reads summary at {root}: run scripts/discovery/summarize_reads.py first")
    meta = [json.loads(line) for line in open(root / "meta.jsonl")]
    info = json.loads((root / "info.json").read_text())
    split = {s: np.asarray([i for i, m in enumerate(meta) if m["split"] == s]) for s in ("train", "val", "test")}
    return Summary(root=root, meta=meta, y=np.asarray([m["label"] for m in meta]), split=split,
                   n_layers=info["n_layers"], hidden=info["hidden_size"])
