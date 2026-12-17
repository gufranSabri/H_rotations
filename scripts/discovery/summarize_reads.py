#!/usr/bin/env python3
# Phase 1.4a (plan section 3, "save per example"): one pass over reads/ that every
# later stage reads instead of the per-token files.
#
#   {pair}/reads_summary/   N_mean, X_mean, N_prompt (L, n, D) fp16, N_tokstats.npz, meta.jsonl, info.json
#   runs/discovery/{dataset}/{llm}/split.json      the one split every stage uses
#   runs/discovery/{dataset}/{llm}/summary/summary.md   counts per split, hallucination rate, lengths, question types
#
#   python scripts/discovery/summarize_reads.py --config configs/triviaqa/llama3.1_8b.yaml

from __future__ import annotations

from collections import Counter

import numpy as np

from common import load, parser
from src.reads.data import load_summary, summarize
from src.reads.probe import md_table


def main() -> int:
    ap = parser("Phase 1.4a: summarise reads/ (token-mean N/X, prompt-row N, confidence, split)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg, out = load(args, "summary")
    summarize(cfg, overwrite=args.overwrite)
    s = load_summary(cfg)

    rows = []
    for name, idx in s.split.items():
        nt = s.col("n_tokens")[idx]
        rows.append({"split": name, "n": len(idx), "hallucinated": int(s.y[idx].sum()),
                     "halluc_rate": float(s.y[idx].mean()), "tokens_mean": float(nt.mean()),
                     "tokens_median": float(np.median(nt))})
    qt = Counter(s.col("qtype"))
    qrows = [{"qtype": k, "n": v, "halluc_rate": float(s.y[s.col("qtype") == k].mean())} for k, v in qt.most_common()]
    lines = [f"# Reads summary: {cfg.dataset.name} × {cfg.llm.name}", "",
             f"L = {s.n_layers}, D = {s.hidden}; token means over the first {cfg.extract.max_tokens} generated tokens.", "",
             *md_table(rows, list(rows[0]), {"halluc_rate": "{:.3f}", "tokens_mean": "{:.1f}", "tokens_median": "{:.0f}"}),
             "", "Question types (heuristic on the question's first words; a nuisance candidate):", "",
             *md_table(qrows, ["qtype", "n", "halluc_rate"], {"halluc_rate": "{:.3f}"}), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
