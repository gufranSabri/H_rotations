#!/usr/bin/env python3
# Phase 1.4b (plan section 11): write saved direction sets as detector corpora
# ({pair}/dirs_{name}/, paper 1's tokens.npy format) so `detector.py train
# --set extract.corpus=dirs_{name}` trains on them unchanged.
#
# Direction sets are .npz files under runs/discovery/{dataset}/{llm}/directions/,
# written by ladder.py and detector_eval.py (which also call this code themselves
# before training). Use this script to (re)build any of them by hand:
#
#   python scripts/discovery/build_corpora.py --config configs/triviaqa/llama3.1_8b.yaml --sets A1,A5q

from __future__ import annotations

from common import load, parser
from src.reads.corpora import build_corpora
from src.reads.data import discovery_dir
from src.reads.features import DirectionSet


def main() -> int:
    ap = parser("Phase 1.4b: write direction sets as detector corpora")
    ap.add_argument("--sets", required=True, help="comma-separated direction-set names (files in .../directions/)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg, _ = load(args, "corpora")
    ddir = discovery_dir(cfg) / "directions"
    sets = []
    for name in args.sets.split(","):
        path = ddir / f"{name}.npz"
        if not path.exists():
            raise SystemExit(f"no direction set {path}; run ladder.py / detector_eval.py first")
        sets.append(DirectionSet.load(path))
    for p in build_corpora(cfg, sets, overwrite=args.overwrite):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
