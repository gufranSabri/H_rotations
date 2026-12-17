#!/usr/bin/env python3
# Phase 1.8-1.9 (plan section 6): the detector. Per layer, r directions read from N,
# chosen to separate hallucinated from correct answers across question groups while
# ignoring nuisance factors (src/reads/directions.py), then classified.
#
#   groups      k-means (G = 16) on the LLM's own prompt representation (N at the prompt's
#               last position, middle layer, PCA 50), fit on train. TriviaQA has no categories
#               and this needs no extra embedding model. Groups with < 20 of either class drop.
#   nuisances   --nuisances, default length (log tokens) and question type (plan section 5)
#   settings    r in {1,2,4,8,16}, gamma in {0,1,10,100}, lam in {0.01,0.1,1} x mean variance,
#               chosen on val with the small classifier
#
# Small classifier: token-mean features (L x r), L2 logistic, C on val. Reported on test once.
#
#   grid.csv         every (gamma, lam, r): val AUROC
#   ablation.csv     ours / no nuisance (gamma 0) / no groups (G 1) / r = 1 / LDA (G 1, gamma 0, r 1)
#   baselines.csv    Q+K, pooled Q, pooled N, pooled H, best single-layer probe on all of N,
#                    HalluTracer-style mean of per-layer probes, random and PCA at the same r,
#                    perplexity and entropy; paired bootstrap (10,000) of ours vs each, Holm-adjusted
#   size.csv/.png    test AUROC vs numbers per layer (1-64): ours, random, PCA, Q+K, pooled N
#   little_data.csv/.png  100 / 300 / 1,000 / 3,000 / all training examples (3 draws each)
#   prompt_only.csv  before answering: the prompt's last position only
#   full.csv         (--detector) paper 1's detector on our directions, 3 seeds, vs Q+K and pooled N
#   detector_eval.md everything above in one page
#
# Not here (need more data or other code): unseen-dataset tests (one dataset so far),
# directions learned by gradient descent, HARP, HalluShift.
#
#   python scripts/discovery/detector_eval.py --config configs/triviaqa/llama3.1_8b.yaml
#   python scripts/discovery/detector_eval.py --config configs/triviaqa/llama3.1_8b.yaml --detector

from __future__ import annotations

import csv
from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

from common import load, parser, passthrough  # noqa: E402
from src.reads.corpora import PREFIX, build_corpora  # noqa: E402
from src.reads.data import QTYPES, discovery_dir, load_summary, split_seed  # noqa: E402
from src.reads.directions import layer_stats, solve  # noqa: E402
from src.reads.features import (DirectionSet, concat, mean_features, pca, pooled,  # noqa: E402
                                pooled_weights, random_gaussian)
from src.reads.probe import (auroc, fit_probe, holm, layer_probes, md_table, paired_bootstrap,  # noqa: E402
                             save_json, write_table)
from src.reads.runs import corpus_overrides, train_detector  # noqa: E402
from src.reads.weights import load_qk_weights  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("detector_eval")

RS = (1, 2, 4, 8, 16)
GAMMAS = (0.0, 1.0, 10.0, 100.0)
LAMS = (0.01, 0.1, 1.0)
WIDTHS = (1, 2, 4, 8, 16, 32, 64)
SIZES = (100, 300, 1000, 3000)
DETECTOR_SEEDS = (42, 43, 44)


# ---- inputs ---------------------------------------------------------------------------

def nuisance_matrix(summary, names: list[str]) -> np.ndarray:
    cols = []
    for n in names:
        if n == "length":
            cols.append(np.log(summary.col("n_tokens")))
        elif n == "qtype":
            qt = summary.col("qtype")
            cols += [(qt == q).astype(float) for q in QTYPES[:-1]]
        elif n == "confidence":
            cols.append(summary.col("logprob_mean"))
        elif n == "entropy":
            cols.append(summary.col("entropy_first"))
        elif n:
            raise SystemExit(f"unknown nuisance {n!r} (length, qtype, confidence, entropy)")
    return np.stack(cols, 1) if cols else np.zeros((len(summary.y), 0))


def make_groups(summary, G: int, out) -> np.ndarray:
    path = out / f"groups_G{G}.npy"
    if path.exists():
        return np.load(path)
    tr = summary.split["train"]
    x = summary.layer("N_prompt", summary.n_layers // 2, np.float64)
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    z = (x - mu) / sd
    _, _, vt = np.linalg.svd(z[tr], full_matrices=False)
    p = z @ vt[:50].T
    km = KMeans(n_clusters=G, n_init=10, random_state=0).fit(p[tr])
    g = km.predict(p)
    np.save(path, g)
    rows = [{"group": k, "n_train": int((g[tr] == k).sum()), "halluc_train": int(summary.y[tr][g[tr] == k].sum()),
             "correct_train": int((1 - summary.y[tr][g[tr] == k]).sum())} for k in range(G)]
    write_table(rows, out / f"groups_G{G}.csv")
    return g


# ---- fitting: one pass over layers serves many settings ------------------------------------

def fit_and_project(summary, view: str, train: np.ndarray, groups, nuis, keys: list[tuple], r_max: int,
                    min_per_class: int = 20) -> dict:
    # keys: (grouped: bool, gamma, lam). Returns {key: (A (L, r', D), F (n, L, r'))}.
    y = summary.y
    L = summary.n_layers
    A = {k: [] for k in keys}
    F = {k: [] for k in keys}
    need = {True: any(k[0] for k in keys), False: any(not k[0] for k in keys)}
    kept = None
    for layer in range(L):
        x = summary.layer(view, layer, np.float64)
        st = {}
        for grouped in (True, False):
            if need[grouped]:
                st[grouped] = layer_stats(x[train], y[train], groups[train] if grouped else None,
                                          nuis[train] if nuis.size else None, min_per_class)
        kept = st[True].groups_kept if True in st else kept
        for k in keys:
            P, _ = solve(st[k[0]], r_max, k[1], k[2])
            A[k].append(P.astype(np.float32))
            F[k].append((x @ P.T).astype(np.float32))
        if layer % 8 == 0 or layer == L - 1:
            log.info("  fitted layer %d / %d (%d settings, n_train %d%s)", layer + 1, L, len(keys), len(train),
                     f", {len(kept)} groups kept" + (" -> one group" if kept == [0] and len(np.unique(groups)) > 1 else "")
                     if kept is not None else "")
    out = {}
    for k in keys:
        r = min(a.shape[0] for a in A[k])
        out[k] = (np.stack([a[:r] for a in A[k]]), np.stack([f[:, :r] for f in F[k]], 1))
    return out


def small(F: np.ndarray, r: int, summary, train=None) -> tuple[dict, np.ndarray]:
    # Small classifier on the first r directions of F (n, L, r_max).
    x = F[:, :, :r].reshape(len(F), -1)
    tr = summary.split["train"] if train is None else train
    p = fit_probe(x, summary.y, tr, summary.split["val"])
    s = p.score(x)
    return {"val_auroc": p.val_auroc, "test_auroc": auroc(summary.y[summary.split["test"]], s[summary.split["test"]]), "C": p.C}, s


def probe_set(ds: DirectionSet, summary, prompt: bool = False) -> tuple[dict, np.ndarray]:
    x = mean_features(ds, summary, prompt=prompt)
    p = fit_probe(x, summary.y, summary.split["train"], summary.split["val"])
    s = p.score(x)
    return {"val_auroc": p.val_auroc, "test_auroc": auroc(summary.y[summary.split["test"]], s[summary.split["test"]]), "C": p.C}, s


# ---- stages ---------------------------------------------------------------------------------

def grid_search(summary, groups, nuis, out) -> tuple[dict, dict]:
    keys = [(True, g, lam) for g, lam in product(GAMMAS, LAMS)]
    keys += [(False, g, lam) for g, lam in product(GAMMAS, LAMS)]   # G = 1: r = 1 only (ablations)
    fits = fit_and_project(summary, "N_mean", summary.split["train"], groups, nuis, keys, max(RS))
    rows = []
    for (grouped, g, lam), (A, F) in fits.items():
        for r in RS:
            if r > F.shape[2]:
                continue
            m, _ = small(F, r, summary)
            rows.append({"grouped": grouped, "gamma": g, "lam": lam, "r": r, **m})
            log.info("  grouped=%d gamma=%-5g lam=%-4g r=%-2d  val %.4f", grouped, g, lam, r, m["val_auroc"])
    write_table(rows, out / "grid.csv")
    return fits, rows


def best_of(rows, **cond) -> dict:
    sel = [r for r in rows if all(r[k] == v for k, v in cond.items())]
    return max(sel, key=lambda r: r["val_auroc"])


def main() -> int:
    ap = parser("Phase 1.8-1.9: group-robust, nuisance-penalised directions and the detector built on them")
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--nuisances", default="length,qtype")
    ap.add_argument("--seeds", default=",".join(map(str, DETECTOR_SEEDS)), help="training seeds for --detector")
    ap.add_argument("--detector", action="store_true", help="also train paper 1's detector on our directions")
    ap.add_argument("--skip", default="", help="comma-separated stages to skip: size,little,prompt "
                    "(their last saved CSVs, if any, still go into the report)")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    skip = set(filter(None, args.skip.split(",")))
    cfg, out = load(args, "detector_eval")
    summary = load_summary(cfg)
    ddir = discovery_dir(cfg) / "directions"
    y, tr, va, te = summary.y, summary.split["train"], summary.split["val"], summary.split["test"]
    L, D = summary.n_layers, summary.hidden
    nuis = nuisance_matrix(summary, args.nuisances.split(","))
    groups = make_groups(summary, args.groups, out)
    log.info("%d train / %d val / %d test; nuisances %s (%d columns); %d k-means groups",
             len(tr), len(va), len(te), args.nuisances, nuis.shape[1], args.groups)

    # ---- grid and the chosen setting ------------------------------------------------------
    fits, grid = grid_search(summary, groups, nuis, out)
    ours = best_of(grid, grouped=True)
    gamma, lam, r = ours["gamma"], ours["lam"], ours["r"]
    log.info("chosen on val: r=%d gamma=%g lam=%g (val %.4f, test %.4f)", r, gamma, lam, ours["val_auroc"], ours["test_auroc"])
    A_ours, F_ours = fits[(True, gamma, lam)]
    ds_ours = DirectionSet("ours", "N", A_ours[:, :r], meta={"r": r, "gamma": gamma, "lam": lam, "groups": args.groups,
                                                             "nuisances": args.nuisances})
    ds_ours.save(ddir / "ours.npz")
    _, s_ours = small(F_ours, r, summary)

    # ---- ablation -------------------------------------------------------------------------
    abl_specs = [("ours", (True, gamma, lam), r),
                 ("no nuisance (γ=0)", (True, 0.0, lam), best_of(grid, grouped=True, gamma=0.0, lam=lam)["r"]),
                 ("r = 1", (True, gamma, lam), 1),
                 ("no groups (G=1, r=1)", (False, gamma, lam), 1),
                 ("LDA (G=1, γ=0, r=1)", (False, 0.0, lam), 1)]
    ablation = []
    for name, key, rr in abl_specs:
        m, _ = small(fits[key][1], rr, summary)
        ablation.append({"variant": name, "r": rr, "gamma": key[1], "lam": key[2], **m})
    write_table(ablation, out / "ablation.csv")

    # ---- baselines --------------------------------------------------------------------------
    weights = load_qk_weights(cfg.llm.name)

    def ladder_set(name, build):
        p = ddir / f"{name}.npz"
        if p.exists():
            return DirectionSet.load(p)
        ds = build()
        ds.save(p)
        return ds

    a5q = ladder_set("A5q", lambda: pooled_weights("A5q", weights, "Q", L, 32))
    a5k = ladder_set("A5k", lambda: pooled_weights("A5k", weights, "K", L, 32))
    base_sets = [("Q+K pooled (QKV-Lens features)", ladder_set("QK64", lambda: concat("QK64", a5q, a5k))),
                 ("pooled Q", a5q),
                 ("pooled N", ladder_set("A1", lambda: pooled("A1", "N", L, D, 32))),
                 ("pooled H (pre-norm)", ladder_set("A0", lambda: pooled("A0", "X", L, D, 32))),
                 (f"random, r={r}", random_gaussian(f"rand_r{r}", L, D, r, 7000)),
                 (f"PCA, r={r}", pca(f"pca_r{r}", summary, "N_mean", tr, r))]
    baselines, base_scores = [], {}
    for name, ds in base_sets:
        m, s = probe_set(ds, summary)
        baselines.append({"method": name, "per_layer": ds.r, **m})
        base_scores[name] = s
    lp = layer_probes(summary, "N_mean", discovery_dir(cfg) / "probes" / "layer_probes_N_mean.npz")
    best_layer = int(np.argmax(lp["val_auroc"]))
    base_scores["single-layer probe on all of N"] = lp["scores"][best_layer]
    baselines.append({"method": "single-layer probe on all of N", "per_layer": f"{D} (layer {best_layer})",
                      "val_auroc": float(lp["val_auroc"][best_layer]), "test_auroc": float(lp["test_auroc"][best_layer])})
    avg = (1 / (1 + np.exp(-lp["scores"].astype(np.float64)))).mean(0)
    base_scores["mean of per-layer probes (HalluTracer-style)"] = avg
    baselines.append({"method": "mean of per-layer probes (HalluTracer-style)", "per_layer": D,
                      "val_auroc": auroc(y[va], avg[va]), "test_auroc": auroc(y[te], avg[te])})
    for name, sc in (("perplexity (−mean log-prob)", -summary.col("logprob_mean")),
                     ("mean entropy", summary.col("entropy_mean")), ("first-token entropy", summary.col("entropy_first"))):
        base_scores[name] = sc
        baselines.append({"method": name, "per_layer": 0, "val_auroc": auroc(y[va], sc[va]), "test_auroc": auroc(y[te], sc[te])})
    boots = {name: paired_bootstrap(y[te], s_ours[te], sc[te]) for name, sc in base_scores.items()}
    adj = dict(zip(boots, holm([b["p"] for b in boots.values()])))
    for b in baselines:
        bb = boots.get(b["method"], {})
        b.update({"ours_minus": bb.get("delta"), "ci_lo": bb.get("ci_lo"), "ci_hi": bb.get("ci_hi"),
                  "p_holm": adj.get(b["method"])})
    baselines.insert(0, {"method": f"ours (r={r}, γ={gamma:g}, λ={lam:g})", "per_layer": r,
                         "val_auroc": ours["val_auroc"], "test_auroc": ours["test_auroc"]})
    write_table(baselines, out / "baselines.csv")
    np.savez(out / "test_scores.npz", ours=s_ours[te], y=y[te],
             **{k.replace(" ", "_").replace("/", "_"): v[te] for k, v in base_scores.items()})

    # ---- size curve ---------------------------------------------------------------------------
    size_rows = []
    if "size" not in skip:
        for w in WIDTHS:
            if w <= A_ours.shape[1]:
                m, _ = small(F_ours, w, summary)
                size_rows.append({"method": "ours", "per_layer": w, **m})
            for name, ds in (("random", random_gaussian(f"rand_w{w}", L, D, w, 7100 + w)),
                             ("PCA", pca(f"pca_w{w}", summary, "N_mean", tr, w)),
                             ("pooled N", pooled(f"N_w{w}", "N", L, D, w))):
                m, _ = probe_set(ds, summary)
                size_rows.append({"method": name, "per_layer": w, **m})
            if w >= 2:
                qk = concat(f"QK_w{w}", pooled_weights("q", weights, "Q", L, w // 2), pooled_weights("k", weights, "K", L, w // 2))
                m, _ = probe_set(qk, summary)
                size_rows.append({"method": "Q+K pooled", "per_layer": w, **m})
            log.info("  size %d done", w)
        write_table(size_rows, out / "size.csv")
        fig, ax = plt.subplots(figsize=(6, 4))
        for meth in dict.fromkeys(r_["method"] for r_ in size_rows):
            pts = [(r_["per_layer"], r_["test_auroc"]) for r_ in size_rows if r_["method"] == meth]
            ax.plot(*zip(*pts), marker="o", label=meth)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("numbers per layer")
        ax.set_ylabel("test AUROC (small classifier)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "size.png", dpi=150)
        plt.close(fig)
    del weights

    # ---- little data -------------------------------------------------------------------------
    little = []
    if "little" not in skip:
        qk64 = base_sets[0][1]
        x_qk = mean_features(qk64, summary)
        rng = np.random.default_rng(0)
        for n in SIZES + (len(tr),):
            if n > len(tr):
                continue
            for rep in range(3 if n < len(tr) else 1):
                if n < len(tr):
                    sub = np.concatenate([rng.choice(tr[y[tr] == c], max(1, round(n * (y[tr] == c).mean())), replace=False)
                                          for c in (0, 1)])
                else:
                    sub = tr
                key = (True, gamma, lam)
                F = fit_and_project(summary, "N_mean", sub, groups, nuis, [key], r)[key][1]
                m, _ = small(F, min(r, F.shape[2]), summary, train=sub)
                little.append({"n_train": n, "rep": rep, "method": "ours", **m})
                p = fit_probe(x_qk, y, sub, va)
                little.append({"n_train": n, "rep": rep, "method": "Q+K pooled", "val_auroc": p.val_auroc,
                               "test_auroc": auroc(y[te], p.score(x_qk[te]))})
                if n < len(tr):
                    lps = layer_probes(summary, "N_mean", out / "little" / f"probes_n{n}_rep{rep}.npz", train=sub)
                else:
                    lps = lp
                bl = int(np.argmax(lps["val_auroc"]))
                little.append({"n_train": n, "rep": rep, "method": "single-layer probe on all of N",
                               "val_auroc": float(lps["val_auroc"][bl]), "test_auroc": float(lps["test_auroc"][bl])})
                log.info("  little data n=%d rep=%d done", n, rep)
        write_table(little, out / "little_data.csv")
        fig, ax = plt.subplots(figsize=(6, 4))
        for meth in dict.fromkeys(r_["method"] for r_ in little):
            ns = sorted({r_["n_train"] for r_ in little if r_["method"] == meth})
            ax.plot(ns, [np.mean([r_["test_auroc"] for r_ in little if r_["method"] == meth and r_["n_train"] == n]) for n in ns],
                    marker="o", label=meth)
        ax.set_xscale("log")
        ax.set_xlabel("training examples")
        ax.set_ylabel("test AUROC (mean of draws)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "little_data.png", dpi=150)
        plt.close(fig)

    # ---- before answering ---------------------------------------------------------------------
    prompt_rows = []
    if "prompt" not in skip:
        key = (True, gamma, lam)
        A_p, F_p = fit_and_project(summary, "N_prompt", tr, groups, nuis, [key], r)[key]
        DirectionSet("ours_prompt", "N", A_p, meta={"r": r, "gamma": gamma, "lam": lam, "view": "N_prompt"}).save(ddir / "ours_prompt.npz")
        m, _ = small(F_p, min(r, F_p.shape[2]), summary)
        prompt_rows.append({"method": f"ours (r={r})", **m})
        m, _ = probe_set(base_sets[0][1], summary, prompt=True)
        prompt_rows.append({"method": "Q+K pooled", **m})
        lpp = layer_probes(summary, "N_prompt", discovery_dir(cfg) / "probes" / "layer_probes_N_prompt.npz")
        bl = int(np.argmax(lpp["val_auroc"]))
        prompt_rows.append({"method": f"single-layer probe on all of N (layer {bl})",
                            "val_auroc": float(lpp["val_auroc"][bl]), "test_auroc": float(lpp["test_auroc"][bl])})
        write_table(prompt_rows, out / "prompt_only.csv")

    # ---- full detector -------------------------------------------------------------------------
    full_rows = []
    if args.detector:
        sets = [ds_ours]
        if r != 8 and A_ours.shape[1] >= 8:
            sets.append(DirectionSet("ours_r8", "N", A_ours[:, :8], meta={"r": 8, "gamma": gamma, "lam": lam}))
            sets[-1].save(ddir / "ours_r8.npz")
        build_corpora(cfg, sets)
        ss = split_seed(cfg)
        ladder_rel = f"discovery/{cfg.dataset.name}/{cfg.llm.alias}/ladder/detector"
        rel = f"discovery/{cfg.dataset.name}/{cfg.llm.alias}/detector_eval/detector"
        # the fingerprint in the run name keeps results from older directions from being reused
        jobs = [(f"ours (r={ds.r})", PREFIX + ds.name, f"{rel}/{PREFIX}{ds.name}_{ds.fingerprint()}_cell") for ds in sets]
        jobs += [("Q+K (default/, QKV-Lens)", None, f"{ladder_rel}/qk_default_cell"),
                 ("pooled N (A1)", PREFIX + "A1", f"{ladder_rel}/{PREFIX}A1_cell")]
        if not (cfg.pair_dir(cfg.dataset.name, cfg.llm.alias) / (PREFIX + "A1") / "manifest.jsonl").exists():
            build_corpora(cfg, [base_sets[2][1]])
        for label, corpus, run_prefix in jobs:
            res = [rr for seed in seeds
                   if (rr := train_detector(args.config, cfg.runs_root, f"{run_prefix}_s{seed}",
                                            corpus_overrides(corpus, "cell", seed, ss) + passthrough(args)))]
            if res:
                t = 100 * np.array([x["test"]["auroc"] for x in res])
                full_rows.append({"method": label, "n_seeds": len(res), "test_auroc_mean": float(t.mean()) / 100,
                                  "test_auroc_sd": float(t.std(ddof=1)) / 100 if len(t) > 1 else float("nan"),
                                  "test_aurocs": ";".join(f"{v / 100:.4f}" for v in t)})
        write_table(full_rows, out / "full.csv")
    elif (out / "full.csv").exists():
        full_rows = list(csv.DictReader(open(out / "full.csv")))

    # ---- report: skipped stages fall back to their last saved CSVs -----------------------------
    def saved(name):
        path = out / name
        if not path.exists():
            return []
        rows_ = list(csv.DictReader(open(path)))
        for r_ in rows_:
            for k, v in r_.items():
                try:
                    r_[k] = float(v) if k not in ("method", "per_layer") else v
                except (TypeError, ValueError):
                    pass
        return rows_

    size_rows = size_rows or saved("size.csv")
    little = little or saved("little_data.csv")
    prompt_rows = prompt_rows or saved("prompt_only.csv")

    # ---- report ----------------------------------------------------------------------------------
    qk_row = next(b for b in baselines if b["method"].startswith("Q+K"))
    goal = {"ours_test": ours["test_auroc"], "qk_test": qk_row["test_auroc"],
            "gap_points": 100 * (ours["test_auroc"] - qk_row["test_auroc"]), "r": r,
            "goal_same_dataset": "within 0.5 points of Q+K with <= 8 numbers per layer (Q+K: 64)",
            "goal_met_small": bool(r <= 8 and ours["test_auroc"] >= qk_row["test_auroc"] - 0.005)}
    save_json({"chosen": {"r": r, "gamma": gamma, "lam": lam}, "goal": goal}, out / "detector_eval.json")
    lines = [f"# Detector (plan §6): {cfg.dataset.name} × {cfg.llm.name}", "",
             f"Chosen on val: **r = {r}, γ = {gamma:g}, λ = {lam:g}** ({args.groups} k-means groups, nuisances: "
             f"{args.nuisances}). Test n = {len(te)}. Small classifier = token-mean features + L2 logistic.", "",
             f"Same-dataset goal (plan §9): {goal['goal_same_dataset']}. Small classifier: ours − Q+K = "
             f"{goal['gap_points']:+.2f} points at r = {r} → **{'met' if goal['goal_met_small'] else 'not met'}**.", "",
             "## Baselines (small classifier unless noted; ours − baseline with paired bootstrap, Holm-adjusted p)", "",
             *md_table(baselines, ["method", "per_layer", "val_auroc", "test_auroc", "ours_minus", "ci_lo", "ci_hi", "p_holm"],
                       {"p_holm": "{:.3g}"}), "",
             "## Ablation", "", *md_table(ablation, ["variant", "r", "gamma", "lam", "val_auroc", "test_auroc"]), ""]
    if full_rows:
        lines += ["## Paper 1's detector (per-cell scaling, 3 seeds, one split)", "",
                  *md_table(full_rows, ["method", "n_seeds", "test_auroc_mean", "test_auroc_sd", "test_aurocs"]), ""]
    if size_rows:
        lines += ["## Size: test AUROC vs numbers per layer", "", "![size](size.png)", "",
                  *md_table(size_rows, ["method", "per_layer", "val_auroc", "test_auroc"]), ""]
    if little:
        agg = {}
        for r_ in little:
            agg.setdefault((r_["method"], r_["n_train"]), []).append(r_["test_auroc"])
        lrows = [{"method": k[0], "n_train": k[1], "test_auroc_mean": float(np.mean(v)), "draws": len(v)} for k, v in agg.items()]
        lines += ["## Little data", "", "![little](little_data.png)", "",
                  *md_table(lrows, ["method", "n_train", "test_auroc_mean", "draws"]), ""]
    if prompt_rows:
        lines += ["## Before answering (prompt's last position only)", "",
                  *md_table(prompt_rows, ["method", "val_auroc", "test_auroc"]), ""]
    lines += ["Grid of all settings: `grid.csv`. Not run here: unseen-dataset tests (needs a second dataset), "
              "gradient-descent directions, HARP, HalluShift.", ""]
    (out / "detector_eval.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
