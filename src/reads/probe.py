# Linear probes and the statistics every discovery stage reports.
#
#   fit_probe      standardise on train, L2 logistic regression, C chosen on val AUROC
#   layer_probes   one such probe per layer on ALL of a view's D coordinates (the
#                  "single-layer probe" baseline, HalluTracer-style averaging, the
#                  marker score), cached as an .npz so later stages reuse it
#   paired_bootstrap  AUROC difference of two scorers on the same examples, 10,000 resamples
#   holm           Holm-Bonferroni adjustment

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.utils.logger import get_logger

logger = get_logger(__name__)

CS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


@dataclass
class Probe:
    mean: np.ndarray
    std: np.ndarray
    clf: LogisticRegression
    C: float
    val_auroc: float

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.clf.decision_function((x - self.mean) / self.std)


def fit_probe(x: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray, Cs=CS, max_iter: int = 2000) -> Probe:
    mu = x[train].mean(0)
    sd = x[train].std(0) + 1e-6
    xt, xv = (x[train] - mu) / sd, (x[val] - mu) / sd
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=max_iter)
        clf.fit(xt, y[train])
        a = auroc(y[val], clf.decision_function(xv))
        if best is None or a > best[0]:
            best = (a, C, clf)
    return Probe(mu, sd, best[2], best[1], best[0])


def evaluate(scores: np.ndarray, y: np.ndarray, split: dict[str, np.ndarray]) -> dict:
    return {f"{k}_auroc": auroc(y[idx], scores[idx]) for k, idx in split.items() if len(idx)}


def layer_probes(summary, view: str, cache: Path, Cs=(1e-3, 1e-2, 1e-1, 1.0), train: np.ndarray | None = None) -> dict:
    # One probe per layer on all D coordinates of `view` ("N_mean", "N_prompt", "X_mean").
    # Returns {"scores": (L, n) decision values for every example, "val_auroc": (L,),
    # "test_auroc": (L,), "C": (L,)}. Train-split scores are in-sample.
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    split = summary.split
    train = split["train"] if train is None else train
    L, n = summary.n_layers, len(summary.y)
    scores = np.zeros((L, n), np.float32)
    val_a, test_a, Cs_out = np.zeros(L), np.zeros(L), np.zeros(L)
    for layer in range(L):
        x = summary.layer(view, layer)
        p = fit_probe(x, summary.y, train, split["val"], Cs=Cs, max_iter=1000)
        scores[layer] = p.score(x)
        val_a[layer], Cs_out[layer] = p.val_auroc, p.C
        test_a[layer] = auroc(summary.y[split["test"]], scores[layer, split["test"]])
        logger.info("  %s layer %2d: val AUROC %.4f  test %.4f  (C=%g)", view, layer, val_a[layer], test_a[layer], p.C)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, scores=scores, val_auroc=val_a, test_auroc=test_a, C=Cs_out)
    return {"scores": scores, "val_auroc": val_a, "test_auroc": test_a, "C": Cs_out}


def _fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def paired_bootstrap(y: np.ndarray, s1: np.ndarray, s2: np.ndarray, n: int = 10_000, seed: int = 0) -> dict:
    # AUROC(s1) - AUROC(s2) on the same examples; two-sided p from the resampled deltas.
    rng = np.random.default_rng(seed)
    base = _fast_auroc(y, s1) - _fast_auroc(y, s2)
    deltas = np.empty(n)
    m = len(y)
    for b in range(n):
        i = rng.integers(0, m, m)
        deltas[b] = _fast_auroc(y[i], s1[i]) - _fast_auroc(y[i], s2[i])
    deltas = deltas[np.isfinite(deltas)]
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return {"delta": float(base), "ci_lo": float(np.quantile(deltas, 0.025)),
            "ci_hi": float(np.quantile(deltas, 0.975)), "p": float(min(p, 1.0))}


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def write_table(rows: list[dict], path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def md_table(rows: list[dict], cols: list[str], fmt: dict | None = None) -> list[str]:
    fmt = fmt or {}

    def cell(r, c):
        v = r.get(c, "")
        if isinstance(v, float):
            return fmt.get(c, "{:.4f}").format(v) if np.isfinite(v) else "-"
        return str(v)

    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(cell(r, c) for c in cols) + " |" for r in rows]
    return out


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
