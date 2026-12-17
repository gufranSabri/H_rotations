#!/usr/bin/env python3
# Phase 1.5 (plan sections 4.1-4.2): the ladder. Why does pooled Q/K beat pooled H?
# Every row is m = 32 directions per layer read from the same residual stream
# (src/reads/features.py), so rows differ only in WHICH directions:
#
#   A0 raw input, block avg  ->  A1 N, block avg  ->  A2 N standardised, block avg
#   ->  A3 random  ->  A4 W with scrambled outputs  ->  A5 real pooled Q (and K)
#   plus width 64: Q+K vs N at 64 blocks vs 64 random directions.
#
# Linear probe (always): token-mean features, all layers joined, L2 logistic, C on val.
#   Random rows (A3, A4) over 5 seeds. Paired bootstrap (10,000) on test for the
#   adjacent steps of the ladder.
# Full detector (--detector): paper 1's detector, per-cell scaling, 3 training seeds,
#   one fixed split, on A0-A5q and on Q+K from the extracted default/ corpus (that one
#   also under paper 1's per-channel scaling, to connect with paper 1).
#
# Writes runs/discovery/{dataset}/{llm}/ladder/: probe.csv (per set), rows.csv (per row),
# bootstrap.csv, detector.csv, ladder.md; direction sets to .../directions/{name}.npz.
#
#   python scripts/discovery/ladder.py --config configs/triviaqa/llama3.1_8b.yaml
#   python scripts/discovery/ladder.py --config configs/triviaqa/llama3.1_8b.yaml --detector

from __future__ import annotations

import json

import numpy as np

from common import load, parser, passthrough
from src.reads.corpora import PREFIX, build_corpora
from src.reads.data import discovery_dir, load_summary, split_seed
from src.reads.features import DirectionSet, ladder_sets, mean_features, row_of
from src.reads.probe import evaluate, fit_probe, md_table, paired_bootstrap, write_table
from src.reads.runs import corpus_overrides, train_detector
from src.reads.weights import load_qk_weights
from src.utils.logger import get_logger

log = get_logger("ladder")

ROW_ORDER = ["A0", "A1", "A2", "A3", "A4q", "A5q", "A4k", "A5k", "A1_64", "A3_64", "QK64"]
STEPS = [("A1", "A0", "layer norm"), ("A2", "A1", "per-coordinate standardisation"),
         ("A3", "A1", "random mixing vs block averages"), ("A4q", "A3", "W_Q's amplified subspace vs random"),
         ("A5q", "A4q", "head grouping of W_Q"), ("A5q", "A3", "real pooled Q vs random"),
         ("A5q", "A2", "real pooled Q vs standardised N"),
         ("A4k", "A3", "W_K's amplified subspace vs random"), ("A5k", "A4k", "head grouping of W_K"),
         ("QK64", "A1_64", "Q+K vs N at width 64"), ("QK64", "A3_64", "Q+K vs random at width 64")]
DETECTOR_SETS = ["A0", "A1", "A2", "A3_s0", "A4q_s0", "A5q"]
DETECTOR_SEEDS = (42, 43, 44)


def fmt_ms(xs: list[float]) -> str:
    a = 100 * np.asarray(xs)
    return f"{a.mean():.2f} ± {a.std(ddof=1):.2f}" if len(a) > 1 else f"{a[0]:.2f}"


def run_probes(cfg, out, summary, sets: list[DirectionSet]) -> tuple[list[dict], dict[str, np.ndarray]]:
    cache = out / "probe.json"
    done = json.loads(cache.read_text()) if cache.exists() else {}
    scores_path = out / "probe_scores.npz"
    scores = dict(np.load(scores_path)) if scores_path.exists() else {}
    rows = []
    for ds in sets:
        if ds.name not in done or ds.name not in scores:
            x = mean_features(ds, summary)
            p = fit_probe(x, summary.y, summary.split["train"], summary.split["val"])
            s = p.score(x)
            done[ds.name] = {"set": ds.name, "row": row_of(ds.name), "width": ds.r, "C": p.C,
                             **evaluate(s, summary.y, {"val": summary.split["val"], "test": summary.split["test"]})}
            scores[ds.name] = s.astype(np.float32)
            cache.write_text(json.dumps(done, indent=2))
            np.savez(scores_path, **scores)
        log.info("%-10s width %3d  val %.4f  test %.4f", ds.name, ds.r, done[ds.name]["val_auroc"], done[ds.name]["test_auroc"])
        rows.append(done[ds.name])
    return rows, scores


def main() -> int:
    ap = parser("Phase 1.5: the ladder A0-A5 (linear probe; --detector adds paper 1's detector)")
    ap.add_argument("--m", type=int, default=32, help="directions per layer (paper 1's M)")
    ap.add_argument("--seeds", default=",".join(map(str, DETECTOR_SEEDS)), help="training seeds for --detector")
    ap.add_argument("--detector", action="store_true", help="also train paper 1's detector on the ladder rows")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    cfg, out = load(args, "ladder")
    summary = load_summary(cfg)
    weights = load_qk_weights(cfg.llm.name)
    ddir = discovery_dir(cfg) / "directions"

    sets = ladder_sets(summary, weights, m=args.m)
    for ds in sets:
        if not (ddir / f"{ds.name}.npz").exists():
            ds.save(ddir / f"{ds.name}.npz")
    del weights

    probe_rows, scores = run_probes(cfg, out, summary, sets)
    write_table(probe_rows, out / "probe.csv")

    by_row: dict[str, list[dict]] = {}
    for r in probe_rows:
        by_row.setdefault(r["row"], []).append(r)
    row_rows = []
    for row in ROW_ORDER:
        rs = by_row.get(row, [])
        if rs:
            row_rows.append({"row": row, "width": rs[0]["width"], "n_sets": len(rs),
                             "val_auroc": fmt_ms([r["val_auroc"] for r in rs]),
                             "test_auroc": fmt_ms([r["test_auroc"] for r in rs])})
    write_table(row_rows, out / "rows.csv")

    test = summary.split["test"]
    y = summary.y[test]

    def rep(row):   # first seed stands in for a random row
        return row if row in scores else f"{row}_s0"

    boot = []
    for a, b, what in STEPS:
        if rep(a) in scores and rep(b) in scores:
            r = paired_bootstrap(y, scores[rep(a)][test], scores[rep(b)][test])
            boot.append({"step": f"{a} − {b}", "what": what, **r})
            log.info("%-12s %+.4f [%+.4f, %+.4f] p=%.4f  (%s)", f"{a}-{b}", r["delta"], r["ci_lo"], r["ci_hi"], r["p"], what)
    write_table(boot, out / "bootstrap.csv")

    det_rows = []
    if args.detector:
        dsets = [DirectionSet.load(ddir / f"{n}.npz") for n in DETECTOR_SETS]
        build_corpora(cfg, dsets)
        ss = split_seed(cfg)
        jobs = [(n, PREFIX + n, "cell") for n in DETECTOR_SETS]
        jobs += [("QK (default/)", None, "cell"), ("QK (default/)", None, "channel")]
        rel = f"discovery/{cfg.dataset.name}/{cfg.llm.alias}/ladder/detector"
        for label, corpus, scaling in jobs:
            tag = (corpus or "qk_default") + f"_{scaling}"
            res = []
            for seed in seeds:
                r = train_detector(args.config, cfg.runs_root, f"{rel}/{tag}_s{seed}",
                                   corpus_overrides(corpus, scaling, seed, ss) + passthrough(args))
                if r:
                    res.append(r)
            if res:
                det_rows.append({"row": label, "scaling": scaling, "n_seeds": len(res),
                                 "val_auroc": fmt_ms([r["val_auroc"] for r in res]),
                                 "test_auroc": fmt_ms([r["test"]["auroc"] for r in res]),
                                 "test_aurocs": ";".join(f"{r['test']['auroc']:.4f}" for r in res)})
        write_table(det_rows, out / "detector.csv")
    elif (out / "detector.csv").exists():
        import csv
        det_rows = list(csv.DictReader(open(out / "detector.csv")))

    lines = [f"# Ladder (plan §4.1–4.2): {cfg.dataset.name} × {cfg.llm.name}", "",
             f"{args.m} directions per layer unless noted, all {summary.n_layers} layers joined. AUROC × 100; "
             f"seeded rows are mean ± sd over 5 direction seeds. Test n = {len(test)}.", "",
             "## Linear probe (token-mean features, L2 logistic, C on val)", "",
             *md_table(row_rows, ["row", "width", "n_sets", "val_auroc", "test_auroc"]), "",
             "## Ladder steps, paired bootstrap on test (10,000 resamples; random rows use seed 0)", "",
             *md_table(boot, ["step", "what", "delta", "ci_lo", "ci_hi", "p"]), ""]
    if det_rows:
        lines += ["## Paper 1's detector (3 training seeds, one split)", "",
                  *md_table(det_rows, ["row", "scaling", "n_seeds", "val_auroc", "test_auroc", "test_aurocs"]), ""]
    lines += ["## Reading it (plan §9)", "",
              "- A5q or A4q clearly above A3: attention's weights pick out the signal.",
              "- A3 ≈ A5q: any mixing works; the story is that block-averaging H loses the signal.",
              "- A2 ≈ A5q: a few large coordinates were the problem.", ""]
    (out / "ladder.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
