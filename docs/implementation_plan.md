# Implementation plan: H-reads codebase

How we turn `docs/idea2_technical_plan.md` into code. The new repo copies
QKV-Lens's code and style, then grows the new method on top.
`docs/QKV-Lens/` is a read-only reference: copy from it, never edit it.

## Decisions fixed so far

| Decision | Value |
|---|---|
| Datasets for initial work | Phase 1: **TriviaQA** (10k questions), labelled by a local Ollama judge. TruthfulQA (817) proved too noisy (see 1.3) and served only to build and check the code |
| First model | LLaMA-3.1-8B (bf16, about 16 GB). OPT-6.7B and Qwen2.5-7B follow |
| Paper 1 corpora | Not available locally. **Re-extract and relabel from scratch** |
| Hardware | 36 GB Apple Silicon Mac for code checks on Qwen2.5-1.5B; **Phase 1 runs on the CUDA cluster** (`phase1.sh`). Code picks cuda > mps > cpu on its own |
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

## Phase 1: discovery (plan §3–6), TriviaQA × LLaMA-3.1-8B

**Run it:** `bash phase1.sh` (every stage, in order) or `bash phase1.sh ladder signal` (named stages).
Every stage is resumable. Each writes its own folder under `runs/discovery/{dataset}/{llm}/`,
and `report` stitches them into `phase1_report.md` there, so everything can be reviewed at once.

| # | Stage (`phase1.sh`) | Code | Plan § | Writes |
|---|---|---|---|---|
| 1.1 | `extract`, `label` | `detector.py extract --methods qkv-lens,reads --variants hs,hsn`, `label --mode ollama` | 3 | `data/.../{default,hs,hsn,reads}/` |
| 1.2 | `pooling` | `scripts/discovery/check_pooling.py` | 3 | `check_pooling/check_pooling.json`. **Gate** |
| 1.3 | `scaling` | `model.scaling` in `src/data/dataset.py` + `scaling_test.py` | 4.0 | `scaling_test/scaling_test.{csv,md}` |
| 1.4 | `summary` | `summarize_reads.py` (`src/reads/data.py`); corpora via `src/reads/corpora.py` / `build_corpora.py` | 3, 11 | `data/.../reads_summary/`, `split.json`, `summary/summary.md` |
| 1.5 | `ladder` | `ladder.py` (`src/reads/features.py`) | 4.1–4.2 | `ladder/{probe,rows,bootstrap,detector}.csv`, `ladder.md` |
| 1.6 | `signal` | `signal_kept.py` | 4.3–4.4 | `signal_kept/` CSVs, `scatter.png`, `gain_{q,k}.png`, `signal_kept.md` |
| 1.7 | `marker` | `marker_identity.py` | 5 | `marker_identity/` CSVs, `marker_identity.md` |
| 1.8 | (library) | `src/reads/directions.py`, `tests/test_directions.py` | 6.2 | |
| 1.9 | `detector` | `detector_eval.py` | 6.3–6.5 | `detector_eval/` grid, ablation, baselines (+bootstrap, Holm), size, little data, prompt-only, full detector |
| | `report` | `report.py` | | `phase1_report.md` |

Shared library `src/reads/`: `weights.py` (W_Q/W_K from the local HF cache), `data.py` (split + summary),
`features.py` (direction sets), `directions.py`, `probe.py` (probes, per-layer probe cache, bootstrap, Holm),
`corpora.py`, `runs.py` (paper 1's detector as a subprocess).

### Decisions made while building Phase 1

1. **One split for everything.** `split.json` = `make_split` with `train.split_seed` (default: `train.seed`, 42), the same split
   `detector.py train` builds. Every full-detector run fixes `train.split_seed`, so seeds vary only the init and batch order,
   and every number is on the same test examples. (In 1.3 on Qwen/TruthfulQA, varying the split with the seed made most of the variance.)
2. **Every feature is a direction set** `A: (L, r, D)` plus an offset, read from N or X. The ladder rows, random and PCA
   directions, and ours all go through the same projection, probe and corpus code.
3. **A4 without an SVD.** Replacing U with a Haar-random U′ and block-averaging gives `(1/√k) R W`, with R a random
   orthonormal (m × out) frame (Haar invariance). This is the same distribution as the plan's construction, for much less compute.
4. **Groups** (§6.2): TriviaQA has no categories, so k-means (G = 16) on the LLM's own prompt representation
   (N at the prompt's last position, middle layer, PCA 50), fit on train. This needs no extra embedding model.
5. **Nuisances**: length (log tokens) and question type (who / when / where / how many / other, from the question's first words).
   Confidence is not a nuisance by default, because it may be the signal itself (`--nuisances` to change).
6. **Per-cell scaling** for every full-detector run. Q+K is also run with paper 1's per-channel scaling, to connect to paper 1.
7. **Marker tests (§5)** fit the "candidates + marker" model on train, with the marker's train scores out-of-fold (5-fold).
8. **Settings** (r, γ, λ) are chosen on val with the small classifier. Test is used once per reported number.
   Statistics: paired bootstrap (10,000) and Holm across baselines.
9. **Not in Phase 1:** unseen-dataset tests (they need a second dataset), PopQA familiarity and swap tests,
   gradient-descent directions, HARP, HalluShift, steering.

### Rough cost (TriviaQA × LLaMA-3.1-8B, one GPU)

- **Disk:** reads ≈ 0.5 MB per token, so about 40–50 GB for 10k short answers. The summary is about 8 GB.
- **CPU stages:** 10–60 min each. The slowest are the per-layer 4,096-dim probes and `detector_eval`'s grid and little-data runs.
- **Full detector:** 18 runs (scaling), 24 (ladder) and 3–6 (detector, Q+K and pooled N reused from the ladder).

### Status

**All Phase 1 code written and smoke-tested end to end on TruthfulQA × Qwen2.5-1.5B (2026-12-17).** Covered:
- every stage ran;
- the discovery split is identical to `train`'s;
- a corpus built from N reproduces the hooked Q's per-cell statistics;
- the full-detector path ran;
- the unit tests pass.

Real numbers wait for `phase1.sh` on the cluster.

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

**1.3 on TruthfulQA × Qwen2.5-1.5B (3 seeds, each its own split):** test AUROC

| Feature | per-channel | per-cell |
|---|---|---|
| hs | 69.9 ± 9.2 | 74.4 ± 8.2 |
| hsn | 75.0 ± 3.7 | 75.8 ± 0.9 |
| Q+K | 73.9 ± 5.9 | 75.6 ± 1.1 |

- **Q+K − hsn under per-cell scaling:** −0.2 ± 0.6, a tie.
- **Effect of per-cell scaling:** the seed spread shrinks a lot; the means barely move.
- **Noise:** with ~53 correct answers in a ~200-example test set, about ±7 points of AUROC is noise. Validation is only 62 examples,
  and several runs stopped at epoch 2–3.
- **Conclusion:** TruthfulQA is too noisy for the ladder or detector decisions, which moved Phase 1 to TriviaQA.

**Decision point** (plan §9), on TriviaQA × LLaMA: decide the ladder story and whether the detector holds up on the same dataset.
Then repeat for OPT and Qwen.

Later, not in the first pass: `scripts/discovery/steer.py` (§7), and PopQA for §5's familiarity and swap tests.

## Phase 2: rebuild around the new method

- `detector.py` subcommands become `extract`, `label`, `fit` (directions), `train`, `test`, `cam`. `inspect` is dropped or rewritten for (T, L, r).
- A config section `reads:` holding `r`, `gamma`, `lam`, `groups`, `nuisances`, and a `extract.source: reads` field type of shape `(T, L, r)`.
- Removed: the QKV variant zoo (`ALL_VARIANTS`), `keep_channels`, collapse/permute ablations, and the hallushift capture path.
  QKV extraction stays only to produce the QKV-Lens baseline corpus.
- `cam.py` gives attribution over (token, layer, direction).
- README rewritten for the new method. Steering entry point added as a separate top-level script.
