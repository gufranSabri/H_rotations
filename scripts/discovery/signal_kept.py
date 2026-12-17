#!/usr/bin/env python3
# Phase 1.6 (plan sections 4.3-4.4).
#
# 4.3 Signal kept. For a direction set A at layer l: shrinkage LDA on A's token-mean
#     features (train), d' of its scores on val = (mean difference) / (pooled SD),
#     signal kept = d'(A)^2 / d'(all of N)^2. ~1: A keeps everything a linear classifier
#     can use; 0: nothing. Scatter: mean signal kept over layers vs the ladder probe's
#     and detector's test AUROC (one dot per feature). If the dots line up, signal kept
#     predicts which features work without training a detector.
# 4.4 Gain. delta = hallucinated minus correct mean of N (train, token-mean). Per head h,
#     gain = ||W^h delta|| / ||delta||, against 1,000 random directions drawn from N's
#     covariance (W may just amplify whatever is large in N). Reported as the percentile
#     of delta's gain among the controls: a layer x head map for Q and for K.
#
# Needs ladder.py's direction sets. Writes runs/discovery/{dataset}/{llm}/signal_kept/:
# signal_kept.csv, signal_kept_summary.csv, scatter.png, gain_q.csv, gain_k.csv,
# gain_q.png, gain_k.png, signal_kept.md.
#
#   python scripts/discovery/signal_kept.py --config configs/triviaqa/llama3.1_8b.yaml

from __future__ import annotations

import csv
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402

from common import load, parser  # noqa: E402
from src.reads.data import discovery_dir, load_summary, reads_root  # noqa: E402
from src.reads.features import DirectionSet  # noqa: E402
from src.reads.probe import md_table, write_table  # noqa: E402
from src.reads.weights import load_qk_weights  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("signal_kept")

SETS = ["A0", "A1", "A2", "A3_s0", "A4q_s0", "A5q", "A4k_s0", "A5k", "A1_64", "A3_64_s0", "QK64"]


def dprime(x_tr, y_tr, x_va, y_va) -> float:
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x_tr, y_tr)
    s = lda.decision_function(x_va)
    a, b = s[y_va == 1], s[y_va == 0]
    return float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12))


def first_number(s: str) -> float:
    try:
        return float(str(s).split()[0]) / 100
    except (ValueError, IndexError):
        return float("nan")


def gain_map(summary, weights, proj: str, n_heads: int, n_controls: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    # (L, heads) gain of delta and its percentile among covariance-matched random directions.
    rng = np.random.default_rng(seed)
    tr = summary.split["train"]
    y = summary.y[tr]
    L = summary.n_layers
    gain, pct = np.zeros((L, n_heads)), np.zeros((L, n_heads))
    for layer in range(L):
        x = summary.layer("N_mean", layer, np.float64)[tr]
        delta = x[y == 1].mean(0) - x[y == 0].mean(0)
        xc = x - x.mean(0)
        V = xc.T @ rng.standard_normal((len(xc), n_controls)) / np.sqrt(len(xc))     # (D, n_controls) ~ N(0, cov)
        W, _ = weights[(proj, layer)]
        W = W.astype(np.float64)
        hd = W.shape[0] // n_heads
        Wd, WV = W @ delta, W @ V
        nd, nV = np.linalg.norm(delta), np.linalg.norm(V, axis=0)
        for h in range(n_heads):
            sl = slice(h * hd, (h + 1) * hd)
            g = np.linalg.norm(Wd[sl]) / nd
            gc = np.linalg.norm(WV[sl], axis=0) / nV
            gain[layer, h], pct[layer, h] = g, 100 * (gc < g).mean()
    return gain, pct


def plot_map(pct: np.ndarray, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(max(4, pct.shape[1] * 0.25), 6))
    im = ax.imshow(pct, aspect="auto", cmap="viridis", vmin=0, vmax=100, origin="lower")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label="percentile of δ's gain among random directions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = parser("Phase 1.6: signal kept (d' ratio) and per-head gain of the hallucination direction")
    ap.add_argument("--controls", type=int, default=1000)
    args = ap.parse_args()
    cfg, out = load(args, "signal_kept")
    summary = load_summary(cfg)
    ddir = discovery_dir(cfg) / "directions"
    sets = []
    for name in SETS:
        if not (ddir / f"{name}.npz").exists():
            raise SystemExit(f"missing {ddir}/{name}.npz: run ladder.py first")
        sets.append(DirectionSet.load(ddir / f"{name}.npz"))
    tr, va, y = summary.split["train"], summary.split["val"], summary.y

    # ---- 4.3 signal kept, per (set, layer) ------------------------------------------
    cache = out / "signal_kept.json"
    done = json.loads(cache.read_text()) if cache.exists() else {}
    for layer in range(summary.n_layers):
        key_full = f"N_full/{layer}"
        xs = {v: summary.layer(v, layer) for v in ("N_mean", "X_mean")}
        if key_full not in done:
            done[key_full] = dprime(xs["N_mean"][tr], y[tr], xs["N_mean"][va], y[va])
        for ds in sets:
            k = f"{ds.name}/{layer}"
            if k not in done:
                f = ds.project(xs[f"{ds.view}_mean"], layer)
                done[k] = dprime(f[tr], y[tr], f[va], y[va])
        cache.write_text(json.dumps(done))
        log.info("layer %2d: d'(N) %.3f  %s", layer, done[key_full],
                 "  ".join(f"{ds.name} {done[f'{ds.name}/{layer}'] ** 2 / done[key_full] ** 2:.2f}" for ds in sets[:6]))

    rows = []
    for ds in sets + [DirectionSet("N_full", "N", np.zeros((summary.n_layers, summary.hidden, 1)))]:
        for layer in range(summary.n_layers):
            d, dn = done[f"{ds.name}/{layer}"], done[f"N_full/{layer}"]
            rows.append({"set": ds.name, "width": ds.r, "layer": layer, "dprime": d, "dprime_N": dn,
                         "signal_kept": d ** 2 / dn ** 2 if dn else float("nan")})
    write_table(rows, out / "signal_kept.csv")

    ladder_probe = json.loads((discovery_dir(cfg) / "ladder" / "probe.json").read_text()) \
        if (discovery_dir(cfg) / "ladder" / "probe.json").exists() else {}
    det = {}
    det_path = discovery_dir(cfg) / "ladder" / "detector.csv"
    if det_path.exists():
        for r in csv.DictReader(open(det_path)):
            if r["scaling"] == "cell":
                det[r["row"]] = first_number(r["test_auroc"])
    summ = []
    for ds in sets:
        k = np.array([r["signal_kept"] for r in rows if r["set"] == ds.name])
        summ.append({"set": ds.name, "width": ds.r, "kept_mean": float(k.mean()), "kept_max": float(k.max()),
                     "best_layer": int(k.argmax()),
                     "probe_test_auroc": ladder_probe.get(ds.name, {}).get("test_auroc", float("nan")),
                     "detector_test_auroc": det.get(ds.name.replace("_s0", "") if ds.name.endswith("_s0") else ds.name,
                                                    det.get(ds.name, float("nan")))})
    write_table(summ, out / "signal_kept_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, label in ((axes[0], "probe_test_auroc", "linear probe"), (axes[1], "detector_test_auroc", "paper 1's detector")):
        pts = [(s["kept_mean"], s[key], s["set"]) for s in summ if np.isfinite(s[key])]
        for xk, ya, name in pts:
            ax.scatter(xk, ya, s=18)
            ax.annotate(name, (xk, ya), fontsize=7, xytext=(3, 2), textcoords="offset points")
        if len(pts) > 2:
            rho = np.corrcoef([p[0] for p in pts], [p[1] for p in pts])[0, 1]
            ax.set_title(f"{label} (Pearson r = {rho:.2f}, {len(pts)} features)", fontsize=9)
        else:
            ax.set_title(f"{label}: not run yet", fontsize=9)
        ax.set_xlabel("signal kept, mean over layers")
        ax.set_ylabel("test AUROC")
    fig.tight_layout()
    fig.savefig(out / "scatter.png", dpi=150)
    plt.close(fig)

    # ---- 4.4 gain maps ---------------------------------------------------------------
    geo = json.loads((reads_root(cfg) / "geometry.json").read_text())["geometry"]
    weights = load_qk_weights(cfg.llm.name)
    gain_lines = []
    for proj, heads in (("Q", geo["n_heads"]), ("K", geo["n_kv_heads"])):
        path = out / f"gain_{proj.lower()}.csv"
        if path.exists():
            g_rows = list(csv.DictReader(open(path)))
            pct = np.array([float(r["percentile"]) for r in g_rows]).reshape(summary.n_layers, heads)
        else:
            gain, pct = gain_map(summary, weights, proj, heads, args.controls)
            g_rows = [{"layer": layer, "head": h, "gain": gain[layer, h], "percentile": pct[layer, h]}
                      for layer in range(summary.n_layers) for h in range(heads)]
            write_table(g_rows, path)
        plot_map(pct, f"W_{proj} gain of δ vs {args.controls} covariance-matched directions", out / f"gain_{proj.lower()}.png")
        gain_lines.append({"proj": proj, "heads": heads, "share_above_95": float((pct > 95).mean()),
                           "share_below_5": float((pct < 5).mean()), "median_pct": float(np.median(pct)),
                           "layers_most_amplifying": ", ".join(str(i) for i in np.argsort(-pct.mean(1))[:5])})
    write_table(gain_lines, out / "gain_summary.csv")

    lines = [f"# Signal kept and gain (plan §4.3–4.4): {cfg.dataset.name} × {cfg.llm.name}", "",
             "Signal kept = d'(set)² / d'(all of N)² per layer (shrinkage LDA, fit on train, d' on val). "
             "Values above 1 are estimation noise (the 4,096-dim LDA overfits more than a 32-dim one); "
             "read kept_mean, not single layers.", "",
             *md_table(summ, ["set", "width", "kept_mean", "kept_max", "best_layer", "probe_test_auroc", "detector_test_auroc"]),
             "", "![scatter](scatter.png)", "",
             f"Gain of δ through each head vs {args.controls} covariance-matched random directions "
             "(percentile; 50 = no special amplification):", "",
             *md_table(gain_lines, ["proj", "heads", "share_above_95", "share_below_5", "median_pct", "layers_most_amplifying"]),
             "", "![gain Q](gain_q.png) ![gain K](gain_k.png)", ""]
    (out / "signal_kept.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
