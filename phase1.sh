#!/bin/bash
# Phase 1 (docs/implementation_plan.md): TriviaQA x LLaMA-3.1-8B, labelled by a local Ollama judge.
#
#   bash phase1.sh                 # every stage, in order
#   bash phase1.sh ladder signal   # only these stages (names below)
#
# Every stage is resumable: re-running skips finished work (extracted examples, labels,
# cached probes, finished detector runs). Results land in runs/discovery/triviaqa/llama3.1_8b/,
# one folder per stage, and `report` collects them into phase1_report.md there.
#
# Stages and rough cost (one GPU):
#   extract   LLaMA-3.1-8B greedy answers + Q/K/V, hs, hsn and the reads corpus (N, X, confidence).
#             Downloads the model (~16 GB) on first run. Disk: reads ~0.5 MB per token,
#             ~40-50 GB for 10k short TriviaQA answers; check `du -sh data/` after the first chunk.
#   label     Ollama judge (labeling.ollama_model, qwen3.8:27b, ~18 GB download on first pull).
#             Run after extraction: the judge and the 8B model don't need the GPU at the same time.
#   pooling   1.2 gate: pooled Q/K rebuilt from N vs the hooked Q/K. Must PASS before the rest.
#   scaling   1.3 paper 1's detector on hs, hsn, Q+K x per-channel/per-cell scaling, 3 seeds (18 runs)
#   summary   1.4 token-mean N/X, prompt-row N, confidence, the shared split (CPU, one pass over reads/)
#   ladder    1.5 A0-A5 linear probes (CPU), then paper 1's detector on the ladder rows (24 runs)
#   signal    1.6 signal kept (d' ratios) and per-head gain maps (CPU)
#   marker    1.7 what the marker tracks: confidence, length, question type (CPU)
#   detector  1.8-1.9 our directions: grid, ablation, baselines, size, little data, prompt-only (CPU),
#             then paper 1's detector on them (3-6 runs; Q+K and pooled N reuse the ladder's runs)
#   report    one page: runs/discovery/triviaqa/llama3.1_8b/phase1_report.md
#
# Setup once (Python 3.11):  python3.11 -m venv .venv && source .venv/bin/activate && bash scripts/install.sh
# HF_TOKEN goes in scripts/.env (LLaMA-3.1-8B is gated).
# Extra config overrides for every stage, e.g. scratch paths:  SET="--set data_root=/scratch/data --set runs_root=/scratch/runs" bash phase1.sh

set -euo pipefail
cd "$(dirname "$0")"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

C=configs/triviaqa/llama3.1_8b.yaml
JUDGE=qwen3.8:27b                  # must match labeling.ollama_model in configs/default.yaml
read -r -a SET <<< "${SET:-}"      # optional --set overrides, appended to every command below
D=scripts/discovery

py() { python "$@" ${SET[@]+"${SET[@]}"}; }   # (the odd expansion keeps `set -u` happy on old bash)

stage_extract()  { py detector.py --config $C extract --methods qkv-lens,reads --variants hs,hsn; }
stage_label() {
    bash scripts/ollama.sh install
    bash scripts/ollama.sh pull "$JUDGE"
    bash scripts/ollama.sh serve
    py detector.py --config $C label --mode ollama
    bash scripts/ollama.sh stop
}
stage_pooling()  { py $D/check_pooling.py   --config $C --limit 1000; }
stage_scaling()  { py $D/scaling_test.py    --config $C; }
stage_summary()  { py $D/summarize_reads.py --config $C; }
stage_ladder() {
    py $D/ladder.py --config $C
    py $D/ladder.py --config $C --detector
}
stage_signal()   { py $D/signal_kept.py     --config $C; }
stage_marker()   { py $D/marker_identity.py --config $C; }
stage_detector() { py $D/detector_eval.py   --config $C --detector; }
stage_report()   { py $D/report.py          --config $C; }

ALL=(extract label pooling scaling summary ladder signal marker detector report)
STAGES=("${@:-${ALL[@]}}")
for s in "${STAGES[@]}"; do
    declare -F "stage_$s" >/dev/null || { echo "unknown stage '$s'; choose from: ${ALL[*]}"; exit 1; }
done
for s in "${STAGES[@]}"; do
    echo "=================== phase 1: $s ==================="
    "stage_$s"
done
