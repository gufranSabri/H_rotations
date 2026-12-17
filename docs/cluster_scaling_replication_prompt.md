# Prompt: is QKV genuinely better than H? (scaling test on the cluster, in QKV-Lens)

Paste the block below into a Claude Code session opened in the QKV-Lens repo on the cluster.

---

In this QKV-Lens repo, run a fair comparison of the paper's detector on three features: Q+K (`default/`, `model.keep_channels=[Q,K]`), pooled hidden states (`hs/`) and pooled normed hidden states (`hsn/`), the last two with `model.keep_channels=null`. Run it for every (dataset, LLM) pair in `configs/` (triviaqa, truthfulqa, coqa × llama3.1_8b, opt_6.7b, qwen2.5_7b), under two input scalings, with at least 5 seeds (42–46). The goal is to tell whether Q+K beats H for a real reason, or only because H is badly scaled. On a 1.5B model, per-cell scaling took raw `hs` from 64.6 to 81.4 test AUROC on one seed and tied it with Q+K. This uses the stored `tokens.npy` corpora, so **do not regenerate any answers or write a new extraction** (the plan's `extract_reads.py`, N-vs-HN option and confidence capture belong to paper 2 and are not needed here). A pair with no `hs/` or `hsn/` corpus needs one, extracted from the same generation as `default/`: check that every response matches `default/`'s `meta.txt` exactly and that labels are copied, not re-judged. Make the code fixes below first, put each one behind a flag whose default reproduces the paper exactly, then rerun one published configuration to confirm its number is unchanged. Report a table per pair of test AUROC mean ± sd over seeds for each (feature, scaling), plus the paired (same seed, same split) differences Q+K − hs and Q+K − hsn under each scaling, with a 95% CI. **Only call QKV "genuinely better" if Q+K beats both hs and hsn under per-cell scaling with a paired CI that excludes 0**, and state for which pairs that holds.

**Required fixes (without them the comparison is biased against H):**

1. **Per-cell scaling.** `compute_stats` and `normalize` in `src/data/dataset.py` use one mean/std per channel, shared by every layer and segment. Raw H grows with depth and has a few outlier coordinates, so under that scaling most cells of `hs` end up close to zero. Q and K are post-norm and suffer less (K's single std was 3.76 against at most 1.23 for any cell, driven by the bias).
   - Add `model.scaling: channel | cell`, default `channel`. `cell` = one mean/std per (layer, segment, channel), pooled over tokens, from the train split only.
   - Store the scaling inside the stats dict (`{"scaling": "cell", "channels", "mean": (L,M,C), "std": (L,M,C)}`) so `test.py` and `cam.py` normalise the same way. In `test.py`, `--recompute-stats` must reuse the checkpoint's scaling.
   - The training log loop over `stats.items()` must handle the new format.
   - Reference implementation: `H_rotations` commit `5dbb98d`.
2. **Identical examples and splits across features.** `make_split` depends on the label list. Before training, assert that `default/`, `hs/` and `hsn/` of a pair have the same `dir` list, the same labels and the same `n_tokens > 0` filter, so every seed gives all features the same train/val/test examples. Fail if not.
3. **Same tuning budget.** The detector's hyperparameters (lr, embed_dim, epochs, patience) were chosen on QKV. Either use the same settings for all features and say so, or give every feature the same small sweep (e.g. lr ∈ {3e-5, 1e-4, 3e-4}) chosen on validation only. Never pick on test.
4. **Enough seeds, small validation sets.** On TruthfulQA (~800 examples) the validation slice is ~60 examples and its AUROC jumps 5–10 points between epochs, so early stopping is noisy. Use ≥5 seeds there (≥3 is enough on TriviaQA), and report sd, not a single run.
5. **State the layer alignment; don't "fix" it.** The two hidden-state corpora sit one layer off from Q/K:
   - `hs` row l is block l's *output*, i.e. `hidden_states[l+1]`;
   - `hsn` row l is q_proj's input of layer l+1, and its last row is the final-normed output;
   - Q/K row l reads block l's *input*.

   So hs/hsn see the final layer's output and miss layer 0's input. This slightly favours H, if anything; mention it in the report.
