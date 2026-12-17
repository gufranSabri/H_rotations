#!/usr/bin/env python3
# Phase 1.7 (plan section 5): what is the signal?
#
# Marker score = the linear probe on all of N at the best layer (chosen on val). It is
# compared with the simple things it might just be:
#   confidence   mean token log-prob, entropy at the first answer token
#   length       log number of generated tokens
#   question type who / when / where / how many / other
# (Entity familiarity needs PopQA, which is not extracted yet: no familiarity or swap test.)
#
# Tests, all on the test split:
#   1. Spearman of the marker with each candidate
#   2. AUROC of (a) candidates alone, (b) marker alone, (c) both. (a) and (c) are logistic
#      models fit on train, with the marker's train scores taken out-of-fold (5-fold), so
#      the marker is never in-sample. If (c) is no better than (a), the marker is only
#      these simple things.
#   3. Matched: marker AUROC within 5 length x 5 confidence bins (bins with >= 5 of each
#      class), size-weighted mean.
#   4. Marker AUROC per question type.
#
# Writes runs/discovery/{dataset}/{llm}/marker_identity/: correlations.csv, auroc.csv,
# matched.csv, by_qtype.csv, marker_identity.md. The per-layer probes are cached at
# runs/discovery/{dataset}/{llm}/probes/layer_probes_N_mean.npz and reused by detector_eval.
#
#   python scripts/discovery/marker_identity.py --config configs/triviaqa/llama3.1_8b.yaml

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from common import load, parser
from src.reads.data import QTYPES, discovery_dir, load_summary
from src.reads.probe import auroc, layer_probes, md_table, save_json, write_table
from src.utils.logger import get_logger

log = get_logger("marker_identity")


def candidates(summary) -> tuple[np.ndarray, list[str]]:
    qt = summary.col("qtype")
    cols = [summary.col("logprob_mean"), summary.col("entropy_first"), np.log(summary.col("n_tokens"))]
    names = ["logprob_mean", "entropy_first", "log_length"]
    for q in QTYPES[:-1]:
        cols.append((qt == q).astype(float))
        names.append(f"qtype={q}")
    return np.stack(cols, 1).astype(np.float64), names


def fit_eval(x: np.ndarray, y: np.ndarray, fit_idx: np.ndarray, eval_idx: np.ndarray) -> float:
    mu, sd = x[fit_idx].mean(0), x[fit_idx].std(0) + 1e-9
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((x[fit_idx] - mu) / sd, y[fit_idx])
    return auroc(y[eval_idx], clf.decision_function((x[eval_idx] - mu) / sd))


def oof_marker(summary, layer: int, C: float, train: np.ndarray, marker: np.ndarray, k: int = 5) -> np.ndarray:
    # The marker with its train-split scores replaced by out-of-fold ones (same layer and C).
    x = summary.layer("N_mean", layer)
    y = summary.y
    out = marker.copy()
    for fit, hold in StratifiedKFold(k, shuffle=True, random_state=0).split(train, y[train]):
        f, h = train[fit], train[hold]
        mu, sd = x[f].mean(0), x[f].std(0) + 1e-6
        clf = LogisticRegression(C=C, max_iter=1000).fit((x[f] - mu) / sd, y[f])
        out[h] = clf.decision_function((x[h] - mu) / sd)
    return out


def oriented_auroc(y, s) -> float:
    a = auroc(y, s)
    return max(a, 1 - a)


def main() -> int:
    ap = parser("Phase 1.7: what does the marker track (confidence, length, question type)?")
    args = ap.parse_args()
    cfg, out = load(args, "marker_identity")
    s = load_summary(cfg)
    lp = layer_probes(s, "N_mean", discovery_dir(cfg) / "probes" / "layer_probes_N_mean.npz")
    best = int(np.argmax(lp["val_auroc"]))
    marker = lp["scores"][best].astype(np.float64)
    tr, va, te = s.split["train"], s.split["val"], s.split["test"]
    y = s.y
    log.info("marker: single-layer probe on N, layer %d (val AUROC %.4f, test %.4f)", best, lp["val_auroc"][best], lp["test_auroc"][best])

    cand, names = candidates(s)

    # 1. correlations
    corr = []
    for j, n in enumerate(names):
        rho, p = spearmanr(marker[te], cand[te, j])
        corr.append({"candidate": n, "spearman": float(rho), "p": float(p),
                     "candidate_auroc_alone": oriented_auroc(y[te], cand[te, j])})
    write_table(corr, out / "correlations.csv")

    # 2. candidates / marker / both (fit on train; the marker out-of-fold there)
    marker_oof = oof_marker(s, best, float(lp["C"][best]), tr, marker)
    both = np.concatenate([cand, marker_oof[:, None]], 1)
    conf_len = cand[:, :3]
    au = [
        {"model": "(a) candidates", "test_auroc": fit_eval(cand, y, tr, te)},
        {"model": "confidence + length only", "test_auroc": fit_eval(conf_len, y, tr, te)},
        {"model": "(b) marker alone", "test_auroc": auroc(y[te], marker[te])},
        {"model": "(c) candidates + marker", "test_auroc": fit_eval(both, y, tr, te)},
        {"model": "perplexity (−mean log-prob)", "test_auroc": auroc(y[te], -s.col("logprob_mean")[te])},
    ]
    write_table(au, out / "auroc.csv")

    # 3. matched bins
    def qbin(v, k=5):
        edges = np.unique(np.quantile(v[te], np.linspace(0, 1, k + 1)))
        return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)

    lb, cb = qbin(np.log(s.col("n_tokens"))), qbin(s.col("logprob_mean"))
    matched, tot, acc_m, acc_c = [], 0, 0.0, 0.0
    for i in np.unique(lb[te]):
        for j in np.unique(cb[te]):
            sel = te[(lb[te] == i) & (cb[te] == j)]
            n1, n0 = int(y[sel].sum()), int((1 - y[sel]).sum())
            if n1 >= 5 and n0 >= 5:
                am = auroc(y[sel], marker[sel])
                ac = auroc(y[sel], -s.col("logprob_mean")[sel])
                matched.append({"length_bin": int(i), "conf_bin": int(j), "n": len(sel), "n_halluc": n1,
                                "marker_auroc": am, "perplexity_auroc": ac})
                tot += len(sel)
                acc_m += am * len(sel)
                acc_c += ac * len(sel)
    write_table(matched, out / "matched.csv")
    matched_mean = acc_m / tot if tot else float("nan")
    matched_ppl = acc_c / tot if tot else float("nan")

    # 4. per question type
    by_q = []
    for q in QTYPES:
        sel = te[s.col("qtype")[te] == q]
        by_q.append({"qtype": q, "n": len(sel), "halluc_rate": float(y[sel].mean()) if len(sel) else float("nan"),
                     "marker_auroc": auroc(y[sel], marker[sel]) if len(sel) else float("nan")})
    write_table(by_q, out / "by_qtype.csv")

    save_json({"best_layer": best, "val_auroc": float(lp["val_auroc"][best]), "test_auroc": float(lp["test_auroc"][best]),
               "matched_marker_auroc": matched_mean, "matched_perplexity_auroc": matched_ppl,
               "matched_coverage": tot / len(te),
               "strong_correlates": [c["candidate"] for c in corr if abs(c["spearman"]) >= 0.2]},
              out / "marker_identity.json")

    lines = [f"# What the marker tracks (plan §5): {cfg.dataset.name} × {cfg.llm.name}", "",
             f"Marker = linear probe on all of N at layer {best} (best on val: {lp['val_auroc'][best]:.4f}; "
             f"test {lp['test_auroc'][best]:.4f}). All numbers on the test split (n = {len(te)}). "
             "No familiarity test: PopQA is not extracted.", "",
             "## 1. Spearman with the marker", "",
             *md_table(corr, ["candidate", "spearman", "p", "candidate_auroc_alone"], {"p": "{:.2g}"}), "",
             "## 2. Candidates alone, marker alone, both", "",
             *md_table(au, ["model", "test_auroc"]), "",
             "If (c) ≈ (a), the marker adds nothing beyond confidence, length and question type.", "",
             f"## 3. Matched on length and confidence (5 × 5 bins, {len(matched)} usable, {100 * tot / len(te):.0f}% of test)", "",
             f"Size-weighted marker AUROC within bins: **{matched_mean:.4f}** (perplexity within the same bins: {matched_ppl:.4f}).", "",
             "## 4. Per question type", "",
             *md_table(by_q, ["qtype", "n", "halluc_rate", "marker_auroc"]), "",
             f"Per-layer probe AUROCs (val/test) are in `{discovery_dir(cfg) / 'probes'}`.", ""]
    (out / "marker_identity.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
