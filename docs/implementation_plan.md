# Implementation plan: H-reads codebase

How we turn `docs/idea2_technical_plan.md` into code. The new repo copies
QKV-Lens's code and style, then grows the new method on top.
`docs/QKV-Lens/` is a read-only reference: copy from it, never edit it.

## Decisions fixed so far

| Decision | Value |
|---|---|
| Datasets for initial work | TruthfulQA only (817 questions) |
| First model | LLaMA-3.1-8B (bf16, about 16 GB). OPT-6.7B and Qwen2.5-7B follow |
| Paper 1 corpora | Not available locally. **Re-extract and relabel from scratch** |
| Hardware | 36 GB Apple Silicon Mac for development, CUDA cluster later. Code picks cuda > mps > cpu on its own |
| Phase 2 direction | The rest of the codebase gets rebuilt around the new method. QKV stays only as the baseline producer |

### What re-extracting changes

Plan §3 regenerates answers and matches them against paper 1's `meta.txt`, so the labels carry over.
We have no paper 1 corpus here, so instead **one decode writes everything**:

- the QKV-Lens `default/` field (pooled Q/K/V, for the baseline),
- the new per-token reads (N, raw layer input, confidence; see Phase 1.1).

This removes the response-matching step entirely, because both come from the same generation.
`check_pooling` then compares pooled Q/K rebuilt from saved N against the Q/K
the hooks captured in that same decode. That makes it a stricter check than before, not a weaker one.
The cost: our TruthfulQA numbers will not be paper 1's exact numbers. The responses can differ
(MPS vs CUDA kernels, different judge run), so the paper 1 TruthfulQA row should be cited, not mixed with ours.

### Labels on the Mac

`detector.py label` works unchanged. Three ways to run it:

- `--mode api`: the Novita judge. Needs `NOVITA_API_KEY` in `scripts/.env`.
- `--mode ollama`: `qwen3.8:27b`, 18 GB. Fits in 36 GB, but not at the same time as the 8B LLM, so run it after extraction.
- `--mode export`: label the CSV by hand.

## Phase 0: copy and set up (no new science)

1. **Copy unchanged** from `docs/QKV-Lens/` (commit message: *copied from QKV-Lens@7a4240a*):
   - `detector.py`
   - `src/` in full: `config.py`, `utils/`, `label/`, `extract/`, `data/`, `models/`, `train.py`, `test.py`, `cam.py`, `inspect_images.py`
   - `configs/default.yaml`, `configs/truthfulqa/*.yaml`
   - `scripts/__init__.py`, `scripts/install.sh`
   - **Not copied:** `scripts/analysis*`, forecasting, `label_lmstudio.py`, `ollama.sh`, slurm and `all-datasets_*.sh`. Pull them in later only if needed.
2. **Device and dtype** (the only behaviour change in Phase 0):
   - `src/utils/device.py`: `pick_device()` (moved from `seed.py`, re-exported there) and `resolve_dtype(name, device)`.
     The dtype logic: bf16 on CUDA; on MPS, bf16 if this torch supports it, otherwise fp16; fp32 on CPU.
   - `load_llm`: `device_map="auto"` on CUDA (unchanged), but an explicit `.to(device)` on MPS/CPU.
   - Set `PYTORCH_ENABLE_MPS_FALLBACK=1` before torch is imported, so the occasional unsupported op falls back to CPU.
   - DataLoaders use `num_workers=0` on MPS (macOS spawn, plus tensors that are already in memory). `pin_memory` stays CUDA-only.
   - All fitting (eigenproblems, LDA, sklearn) runs on CPU in float64, because MPS has no float64.
3. **Paths and config:** `data_root` and `runs_root` default to `./data` and `./runs` (both git-ignored).
   Add `configs/truthfulqa/qwen2.5_1.5b.yaml` for fast smoke tests.
4. **Smoke test:** `extract`, then `label`, then `train` on 20 TruthfulQA examples with the 1.5B model on MPS.

**Status: done (2026-12-17).** On an M3 Max with torch 2.15 and transformers 5.27, MPS runs bf16.
`extract` (default + hs + hsn) takes about 0.3 s per example for the 1.5B model. `label`, `train` and `test` all run,
on both the QKV field and the hsn field. Other changes needed with current library versions:
- `datasets` now needs namespaced ids: `truthfulqa/truthful_qa` and `mandarjoshi/trivia_qa` (same data).
- `transformers<5.40` is pinned in `install.sh`, because `capture_all` passes `past_key_values=`, which 5.40 removes.
- The HTTP request logging from `huggingface_hub` is silenced in `setup_logging`.

Setup: `python3.11 -m venv .venv && source .venv/bin/activate && bash scripts/install.sh`.
Note that `exact_match` labels about 95% of TruthfulQA answers as hallucinated, so it can't serve even as a quick stand-in. Use the judge.

## Phase 1: discovery (plan §3–6, TruthfulQA × LLaMA first)

Each script follows QKV-Lens conventions:
- a header comment on *why*,
- `argparse` with `--configs alias=path ...`,
- a resumable cache,
- CSVs in `docs/tables/discovery/` and figures in `docs/figures/discovery/`,
- a `run_*.sh` driver.

| # | File | Plan § | Does |
|---|---|---|---|
| 1.1 | `src/extract/run_extraction.py` (new `--methods reads`) + `src/extract/reads.py` | 3 | From the same decode as `default/`, writes `{pair}/reads/{idx}/`: N per token `(1+T, L, D)` fp16; raw pre-norm layer input per token (also gives `hs` and `hsn` offline); per-token log-prob and entropy. Hooks: forward pre-hooks on each layer's `q_proj` (N) and `input_layernorm` (raw). About 10 GB per model on TruthfulQA |
| 1.2 | `scripts/discovery/check_pooling.py` | 3 | Pooled Q/K from N and `W_Q`/`W_K` (row-block means, plus bias for OPT/Qwen) vs `default/tokens.npy`. **Gate: must pass before anything below** |
| 1.3 | `src/data/dataset.py` (per-cell scaling, off by default) + `scripts/discovery/scaling_test.py` | 4.0 | One mean/std per (layer, segment) from train only. Retrains paper 1's detector on hs, hsn, Q+K with both scalings |
| 1.4 | `scripts/discovery/build_corpora.py` | 4.1, 11 | Writes any direction set as a corpus in the existing format (`tokens.npy (1+T, L, M, 1)`, `manifest.jsonl`, `geometry.json`). `src/train.py` then trains on it unchanged |
| 1.5 | `scripts/discovery/ladder.py` | 4.1–4.2 | Rows A0–A5 for Q and K, plus width-matched 64. Linear probe on all rows and seeds; full detector (3 seeds) on A1–A5 and Q+K. Weights read from safetensors on CPU, so no LLM is loaded |
| 1.6 | `scripts/discovery/signal_kept.py` | 4.3–4.4 | Shrinkage-LDA d′ ratio per feature and layer; signal-kept vs AUROC scatter; per-head gain map of δ vs 1,000 covariance-matched random directions |
| 1.7 | `scripts/discovery/marker_identity.py` | 5 | Marker score vs confidence, length, question category: Spearman, candidates/marker/both AUROC, matched bins. No PopQA, so no familiarity or swap test yet |
| 1.8 | `src/reads/directions.py` | 6.2 | Group-robust, nuisance-penalised directions: `scipy.linalg.eigh(S_signal, S_noise + γ S_nuis + λI)`. G=1, r=1, γ=0 reduces to LDA, which serves as a unit test |
| 1.9 | `scripts/discovery/detector_eval.py` | 6.3–6.5 | Small (token-mean + logistic) and full (paper 1 detector) versions against: Q+K, pooled H/N, best single-layer probe, HalluTracer-style averaged probes, random/PCA at the same r, perplexity |

**1.1 status: code done and checked on Qwen2.5-1.5B (2026-12-17).**
Run it as `extract --methods qkv-lens,reads --variants hs,hsn`, then `label --mode ollama`.
Checks on 24 examples:
- pooled N equals `hsn` and pooled X equals `hs` (one-layer shift) to 4e-4, which is fp16 rounding;
- `W_Q`·N + b and `W_K`·N + b, block-averaged, match the hooked field to about 5e-3 relative.

5e-3 is bf16 rounding, because the LLM computes Q in bf16. **check_pooling's tolerance must allow for bf16** (about 1e-2 relative), not fp16.
Size: Qwen-1.5B uses about 2.3 MB per example. LLaMA-8B will use about 0.5 MB per token, so about 6 GB for TruthfulQA.

**Development model:** the LLaMA-3.1-8B download is too slow on the current connection, so 1.2 onward is developed on
TruthfulQA × Qwen2.5-1.5B (`configs/truthfulqa/qwen2.5_1.5b.yaml`), labelled with the Novita judge (`label --mode api`).
815 examples: 603 hallucinated, 212 correct. These numbers are for building the method, not for the paper.

**1.2 status: gate PASSED on TruthfulQA × Qwen2.5-1.5B, all 815 examples (2026-12-17).**
`python scripts/discovery/check_pooling.py --config configs/truthfulqa/qwen2.5_1.5b.yaml`
writes `runs/discovery/truthfulqa/qwen2.5_1.5b/check_pooling.json`. Max relative error:
- Q 6.2e-3, K 5.1e-3 (tolerance 2e-2);
- pooled N vs hsn 4.8e-4, pooled X vs hs 4.8e-4 (tolerance 5e-3);
- C sane on every example.

The check can fail. On example 00023: wrong layer gives 1.07, dropping the bias gives 0.40, Q vs the K channel gives 1.00.
Weights are read from the local HF cache only (`local_files_only`), so the script never downloads.

**Decision point** (plan §9), on TruthfulQA × LLaMA: decide the ladder story and whether the detector holds up on the same dataset.
Then repeat 1.1–1.9 for OPT and Qwen.

Later, not in the first pass: `scripts/discovery/steer.py` (§7), and PopQA for §5's familiarity and swap tests.

### What TruthfulQA-only changes in the method and the stats

1. **Groups:** use TruthfulQA's own `category` field (38 categories), merged into about 4–6 groups with at least 10 per class,
   instead of k-means with G=16. There are about 550 training examples, which cannot support 16 groups × 20 per class.
2. **Development decisions** (r, γ, λ, layer, ladder ordering): use 5 × 5-fold stratified CV on train+val.
   The official `split.json` test slice (about 200 examples, ±5 AUROC points) is used once per final number.
3. **The unseen-dataset claim** (the method's main pitch, plan §6.5.2) **cannot be tested** until a second dataset is extracted.
   TruthfulQA settles the ladder story and the same-dataset detector only.
4. **Familiarity:** TruthfulQA tests misconceptions rather than entity recall, so the familiarity hypothesis
   is expected to be weaker here. The real test of it waits for PopQA.

## Phase 2: rebuild around the new method

- `detector.py` subcommands become `extract`, `label`, `fit` (directions), `train`, `test`, `cam`. `inspect` is dropped or rewritten for (T, L, r).
- A config section `reads:` holding `r`, `gamma`, `lam`, `groups`, `nuisances`, and a `extract.source: reads` field type of shape `(T, L, r)`.
- Removed: the QKV variant zoo (`ALL_VARIANTS`), `keep_channels`, collapse/permute ablations, and the hallushift capture path.
  QKV extraction stays only to produce the QKV-Lens baseline corpus.
- `cam.py` gives attribution over (token, layer, direction).
- README rewritten for the new method. Steering entry point added as a separate top-level script.
