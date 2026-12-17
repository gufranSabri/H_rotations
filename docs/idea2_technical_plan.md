# Paper 2 technical plan: what does attention read from H, and can we read it better?

Working title: **What Attention Reads: Finding and Using the Hallucination Signal in the Residual Stream**

Target: ARR, January 4, 2027.

## 1. The paper in short

**Starting point (paper 1).** A detector trained on pooled Q/K beats the same detector trained on pooled H. But Q and K are computed from H, so the signal must already be in H.

**Questions.**
1. What do Q and K pick out of H that pooled H loses?
2. What does that signal represent?
3. If we know what to look for, can we read it straight from H and get a better detector?

**Contributions, as they would appear in the introduction:**

1. **A detector (main contribution).** It reads a few chosen directions per layer straight from H. The directions are chosen to separate hallucinated from correct answers across many kinds of question, while ignoring things like answer length. Goal: match or beat QKV-Lens with far fewer numbers per token, and hold up better on unseen datasets.
2. **An explanation.** A controlled comparison showing why pooled Q/K beats pooled H, and one measurement that says how much of H's hallucination signal any given feature keeps.
3. **What the signal is.** Tests of whether it tracks entity familiarity, model confidence, answer length, or something beyond these.
4. **A causal check.** Changing the signal during generation, and measuring what happens to answers.

The work starts with 2 and 3, because their results feed the detector.

## 2. The key fact the paper is built on

Notation: `N` is the input to `q_proj` and `k_proj` at a layer, meaning H after layer norm. For LLaMA it is 4,096 numbers per token.

A **direction** is a fixed list of 4,096 weights. **Reading** N along it means taking the weighted sum, which gives one number.

In paper 1, pooled Q at M=32 averages each block of 128 Q values. Since Q = W_Q N, averaging block m is the same as reading N along one fixed direction:

    a_m = mean of rows 128m ... 128m+127 of W_Q
    pooled_Q[m] = a_m · N      (plus a constant, for OPT and Qwen, which have bias terms)

So **every pooled feature in paper 1 is a set of 32 directions per layer**:

| Feature | Its 32 directions |
|---|---|
| pooled Q | averages of rows of W_Q (one head per block in LLaMA and OPT) |
| pooled K | averages of rows of W_K (a quarter of a head per block in LLaMA) |
| pooled N | averages of 128 neighbouring coordinates |

This turns "why does Q beat H?" into "why are these 32 directions better than those 32?". It also suggests the method: if directions are all that matter, choose them on purpose.

In Qwen, a Q block is 112 values and a head is 128, so blocks do not line up with heads. The fact above still holds.

## 3. Step 0: extraction (everything else depends on it)

**New file:** `src/extract/extract_reads.py`, reusing `capture_all`, `truncate_runon` and `load_llm`.

1. Regenerate answers with the same greedy settings, prompts and batch size as the paper 1 corpus. Do not re-tokenize the saved text: token boundaries may not match.
2. Apply `truncate_runon`, as the main pipeline does. Compare the text with the `response` in `meta.txt`. Keep only examples that match exactly, and report the match rate. Labels then carry over with no new judging.
3. `capture_all` collects view `"N"` internally but only returns it as `"HN"`, which is shifted by one layer and lacks layer 0. Add an option that returns `N` itself.
4. Also collect the raw layer input (before the norm), and for each generated token its log-probability and the entropy of the next-token distribution.

**Save per example:**

| Saved | Shape | Used for |
|---|---|---|
| N, per token | (1+T, L, 4096), fp16 | the detector, all per-token features |
| N, mean over generated tokens | (L, 4096) | fast probes, analysis |
| N, last prompt token | (L, 4096) | detection before answering |
| Raw layer input, mean over generated tokens | (L, 4096) | ladder row A0 |
| Log-probability and entropy | (T,) | confidence |

**Size:** per-token N is about 0.26 MB per token for LLaMA. 10,000 examples at 15 tokens would be about 40 GB, and at 64 tokens about 170 GB. Check the real average from `n_tokens` in the manifest first. If it is too much, save only the mean and last-prompt versions, and compute the pooled fields during extraction.

**Must pass before going on:** build pooled Q and K from saved N with the formula in section 2, and compare with paper 1's `tokens.npy` on 100 examples. They should agree up to fp16 rounding (allowing for the bias constant in OPT and Qwen). If they don't, stop and fix it.

**Data:** the 9 paper 1 cells (3 models x TriviaQA, TruthfulQA, CoQA), plus **PopQA** for section 5. PopQA has an entity popularity value for each question. It needs new answers from each model; score them by matching against the gold answer aliases.

**Splits:** reuse paper 1's cached `split.json`. Every choice (directions, layers, settings) uses train and val only. Test is used once per final number.

## 4. Step 1: why does Q/K beat H?

### 4.0 Do this first: is it only a scaling problem?

`compute_stats` and `normalize` in `src/data/dataset.py` use **one mean and one standard deviation per channel, shared by all layers and all segments**. In raw H, the size of the values usually grows with depth, and a few coordinates are very large. With one shared scale, those can dominate and leave the rest of H close to zero. Q and K are computed after layer norm, so they may suffer less.

**Test:** give every (layer, segment) cell its own mean and standard deviation, computed on train only. Retrain paper 1's detector on pooled H, pooled normalized H, and Q+K. This uses the stored `tokens.npy` files, so it needs **no new extraction** wherever those corpora exist.

- **The gap stays:** scaling is ruled out, and both papers are stronger for it.
- **The gap shrinks a lot:** part of paper 1's result is a scaling effect. You need to know before arXiv.

Use this per-cell scaling for every experiment below, so that all features are treated equally. Also report the original scaling, to connect with paper 1.

### 4.1 The ladder

Build each row offline from the saved data, with 32 numbers per layer each:

| Row | Directions | If AUROC jumps here |
|---|---|---|
| A0 | raw layer input, block averages | (starting point) |
| A1 | N, block averages | layer norm helps |
| A2 | N, each coordinate standardized first, then block averages | a few very large coordinates were drowning out the rest |
| A3 | N, 32 random Gaussian directions (5 seeds) | any mixing of coordinates is enough |
| A4 | W_Q with its outputs scrambled (5 seeds) | what matters is the part of N that W_Q amplifies |
| A5 | real pooled Q | the grouping into heads matters too |

**How to build A4:** take the SVD, W_Q = U S Vᵀ. Replace U with a random orthogonal matrix, then average blocks as usual. This keeps which parts of N get amplified, and destroys the head structure.

Repeat A3-A5 for K. Also compare Q+K (64 numbers per layer) with N and random at 64, so that width is equal.

We do not include "same singular values, random input directions". After pooling and standardizing, its directions are random, almost the same as A3, so it would tell us nothing.

### 4.2 Two detectors on every row

1. **Linear probe:** token-mean features, all layers joined, L2 logistic regression, C chosen on val. Fast, so run all rows and seeds.
2. **Paper 1's full detector:** same settings, on the per-token field. Run A1, A2, A3, A4, A5 and Q+K, with 3 training seeds.

Run both because paper 1's gap was measured with the full detector. If the two disagree about the order, report it.

### 4.3 One measurement: how much signal is kept

For a set of directions A at one layer:

1. Fit a regularized linear classifier (shrinkage LDA) on train, using only the features A gives.
2. On held-out data, compute d' = (difference between the two class means of its scores) / (their pooled standard deviation).
3. **Signal kept = d'(A)² / d'(all of N)².** About 1 means A keeps everything a linear classifier can use. 0 means it keeps nothing.

Show a scatter plot with signal kept on the x-axis and detector AUROC on the y-axis, one dot per feature type, layer and model. If the dots follow a line, we can predict which features will work without training a detector. That is a useful result by itself.

### 4.4 Does attention amplify the signal?

Let δ be the hallucinated mean minus the correct mean of N at a layer.

- **Per head:** gain = ‖W_Q^h δ‖ / ‖δ‖.
- **Control:** the same gain for 1,000 random directions drawn from the covariance of N. This matters because W_Q may simply amplify whatever is large in N.
- Report the percentile of δ's gain within the control. Show it as a layer x head map.

## 5. Step 2: what is the signal?

Let the **marker score** be the output of the linear classifier on N at the best layer (chosen on val).

| Candidate | How to measure it |
|---|---|
| Entity familiarity | log popularity of the subject entity in PopQA |
| Confidence | mean token log-probability; entropy at the first answer token |
| Answer length | number of generated tokens |
| Question type | who / when / where / how many / other |

**Tests:**

1. **Correlation** of the marker score with each candidate (Spearman).
2. **What is left over.** AUROC of (a) the candidates alone, (b) the marker alone, (c) both. If (c) is no better than (a), the marker is only these simple things. Say so if that happens.
3. **Matched comparison.** AUROC of the marker among answers of the same length and similar confidence (5 bins each).
4. **Swap test.** Fit a direction on PopQA to predict *popularity*, never showing it hallucination labels. Use it to detect *hallucination* on TriviaQA. If it works, familiarity is a real part of the marker. Compare with a direction trained on confidence, and with random directions.
5. **Link to Q/K.** Repeat the gain test of 4.4 with the familiarity and confidence directions. This answers what Q/K emphasize.

**Expectation, to be tested:** familiarity is part of it. Ferrando et al. (2411.14257) report "known / unknown entity" directions that change how attention heads behave, with Llama 3.1 8B among their models.

**Output for the next step:** the list of nuisance factors, meaning things the score follows that do not help on other datasets. Length and question type are the first suspects.

## 6. Step 3: the detector (main contribution)

### 6.1 Why not just one direction per layer?

That is an ordinary linear probe at each layer, and HalluTracer (2608.16353) already averages per-layer probe outputs. Ours must add something. It adds two things: **several directions that hold across kinds of question**, and **explicit removal of nuisance factors** found in step 2.

### 6.2 Choosing the directions

For each layer, using training data only:

1. **Split the training questions into G groups.** Use k-means on question embeddings, G = 16. With several training datasets, group inside each one. Drop groups with fewer than 20 examples of either class.
2. **Signal per group:** δ_g = hallucinated mean minus correct mean, inside group g. Build S_signal = average over g of δ_g δ_gᵀ.
3. **Noise:** S_noise = covariance of N within each class and group.
4. **Nuisance:** for each nuisance factor, regress N on it, *within* each class, and take the coefficient vector c_j (factor scaled to unit variance). S_nuis = sum of c_j c_jᵀ. If there are several training datasets, add the differences between their means.
5. **Solve** for the top r directions p that maximize

       (pᵀ S_signal p) / (pᵀ (S_noise + γ S_nuis + λI) p)

   This is a generalized eigenvalue problem. It has a closed-form solution and needs no GPU training. S_signal has rank at most G, so r ≤ G.

**Settings chosen on val:** r in {1, 2, 4, 8, 16}, γ in {0, 1, 10, 100}, λ in {0.01, 0.1, 1} x the average variance.

With one group, r = 1 and γ = 0, this is exactly a standard linear probe (LDA). So the ablation directly shows what our additions bring.

### 6.3 Classifying

Features are (T, L, r) per answer. Report two versions:

- **Small:** mean over tokens, then logistic regression. At r = 8 on LLaMA that is 256 numbers, so 257 parameters on top of the fixed directions.
- **Full:** paper 1's detector on the new features. The fair head-to-head with QKV-Lens.

When reporting size, count the stored directions too (L x r x 4096 values; about 1 million at r = 8).

### 6.4 Baselines

| Baseline | Why |
|---|---|
| QKV-Lens (Q+K) | the method to beat |
| Pooled H, pooled N | paper 1's comparison |
| Linear probe on all of N, best single layer | the simplest strong baseline; **must be included** |
| Average of per-layer probes (HalluTracer style) | closest to our method |
| Random and PCA directions, same r | shows that choosing matters |
| Directions learned by gradient descent with the detector | the obvious alternative |
| HARP (2509.11536) | also projects hidden states into a small subspace |
| Perplexity, HalluShift | carried over from paper 1 |

### 6.5 Experiments

1. **Same dataset:** 3 models x 3 datasets.
2. **Unseen dataset:** train on two datasets, test on the third, for all three choices. Choose settings on val data from the two training datasets only. Also TriviaQA to PopQA. **This is where the method should win.**
3. **Size:** AUROC against numbers per layer (1 to 64) for ours, Q+K, random and PCA.
4. **Little data:** 100, 300, 1,000, 3,000 and all training examples.
5. **Ablation:** no groups, no nuisance removal, r = 1.
6. **Before answering:** last prompt token only.

TruthfulQA has only 817 questions, so its test set is about 200. Expect wide confidence intervals and do not rest any claim on it alone.

## 7. Step 4: causal check

1. **Direction:** use δ (the difference of class means), not the classifier weights. One recent study (2611.19499) reports that the best probe direction is often a poor steering direction.
2. **Change:** add α · δ to the residual stream at the 1-3 best layers (chosen on val), with α in {-2, -1, 0, 1, 2}. Separately, remove the component along δ.
3. **Prompt:** one version that allows "I don't know". Removing the marker cannot give the model facts it lacks, so refusing more often on questions it gets wrong is the realistic effect.
4. **Data:** 1,000 TriviaQA questions on LLaMA, then Qwen. Use questions from the test split.
5. **Measure:** correct / wrong / refused, and perplexity of the output under the unmodified model to check it stays fluent.
6. **Control:** 5 random directions with the same length as δ, drawn from the covariance of N.

Claim an effect only if it is larger than the controls at similar fluency.

## 8. Tables and figures

| Item | Content | Section |
|---|---|---|
| Fig 1 | Overview: Q, K and pooled H as different directions read from the same H | 2 |
| **Table 1** | Main results: all methods, 3 models x 3 datasets | 6 |
| **Table 2** | Unseen datasets | 6 |
| Table 3 | The ladder, A0-A5, 3 models | 4 |
| Fig 2 | Signal kept against detector AUROC | 4 |
| Fig 3 | Layer x head gain map for the marker | 4 |
| Table 4 | What the marker tracks: candidates alone, marker alone, both; swap test | 5 |
| Fig 4 | AUROC against numbers per layer | 6 |
| Table 5 | Ablation of the method | 6 |
| Fig 5 | Correct / wrong / refused against α | 7 |
| Appendix | K ladder, little data, before answering, all settings, all seeds | |

**Statistics:** paired bootstrap over test examples (10,000 resamples) for every AUROC difference. Mean and spread over seeds for anything random. Holm correction across the 9 cells of the main comparison.

## 9. Decisions after the first results

**Before anything else, December 14-15:** the scaling test in 4.0.

**First check, December 16-17, LLaMA + TriviaQA:** the ladder with the linear probe, and section 6 with the small classifier.

| Ladder result | What the paper says |
|---|---|
| A5 or A4 clearly above A3 | Attention's learned weights pick out the signal. The strongest story. |
| A3 about equal to A5 | Any mixing works, so attention is not the reason. The story becomes "pooling H the usual way loses the signal, and here is how to read it properly". **Paper 1's explanation then needs rewording, so run this before it goes to arXiv.** |
| A2 about equal to A5 | A few large coordinates were the problem. Same story as above, with a very simple fix to report. |

| Detector result | What to do |
|---|---|
| Beats Q+K and the single-layer probe on unseen datasets | Full paper, detector first |
| Ties on accuracy with far fewer numbers | Still a paper. Lead with the explanation, detector as a compact alternative |
| Loses to the plain single-layer probe on N | The detector is not a contribution. Lead with sections 4 and 5, and expect Findings rather than the main conference |

**Goal to fix now, before seeing results:** at least 2 AUROC points over Q+K on average on unseen datasets, or within 0.5 points on the same dataset with at most 8 numbers per layer (Q+K uses 64).

## 10. Schedule

| Dates | Work |
|---|---|
| Dec 14-15 | Scaling test (4.0). Extraction script, the pooled Q/K check, LLaMA + TriviaQA. Read HalluTracer, HARP and Ferrando et al. in full |
| Dec 16-17 | Ladder and first detector on that cell. **Decide the story (section 9)** |
| Dec 17-19 | Extract the other cells and PopQA |
| Dec 18-21 | Sections 4 and 5 on all models |
| Dec 20-25 | Detector: same dataset, unseen dataset, baselines, ablation |
| Dec 24-27 | Causal check |
| Dec 18-29 | Write alongside: method and related work first, then sections 4, 5, 6 |
| Dec 30-Jan 2 | Figures, full revision, check every number against its CSV |
| Jan 3 | Submit, one day early |

**If late, cut in this order:** causal check on Qwen, little-data experiment, before-answering experiment, the whole causal check. **Never cut:** the random directions, the single-layer probe baseline, the unseen-dataset table.

## 11. Code to write

| File | Does |
|---|---|
| `src/extract/extract_reads.py` | Step 0 |
| `scripts/paper2/check_pooling.py` | Pooled Q/K from N against paper 1's files |
| `src/data/dataset.py` (edit) | Option for per-cell scaling, off by default |
| `scripts/paper2/ladder.py` | 4.1, 4.2 (linear probe) |
| `scripts/paper2/signal_kept.py` | 4.3, 4.4 |
| `scripts/paper2/marker_identity.py` | Section 5 |
| `src/reads/directions.py` | Section 6.2 |
| `scripts/paper2/detector_eval.py` | 6.4, 6.5 |
| `scripts/paper2/steer.py` | Section 7 |

To train paper 1's detector on the new features, write each one as a corpus in the existing format (`tokens.npy`, `manifest.jsonl`, `geometry.json`). `src/train.py` should then need little or no change. Write them with one channel (Q+K as 64 segments): `dataset.py` accepts one channel or three, and treats one as hidden states.

## 12. How it differs from other work

| Work | Overlap | Difference |
|---|---|---|
| QKV-Lens (paper 1) | same data and models | It shows Q/K beat H and that their signal is more spread out. We test the cause, identify the signal, and read it directly from H. Cite in the third person |
| HalluTracer, 2608.16353 | per-layer probes on hidden states | Several directions per layer, chosen across question groups, nuisance factors removed. Its claim that the truth signal sits in low-variance directions is relevant to 4.4 |
| HARP, 2509.11536 | projects hidden states into a small subspace | Its subspace comes from the unembedding matrix. Ours comes from the labelled signal |
| Do I Know This Entity?, 2411.14257 | familiarity directions | We test how much of a hallucination detector's signal is familiarity |
| Two Pathways to Truthfulness, 2601.07422 | what truthfulness signals encode | Read it closely before writing section 5; it may overlap |
| ITI, 2306.03341 | directions and steering | We study detection; steering is only a check |

**Novelty status:** two rounds of quick searches found no paper that explains Q/K against H this way or chooses directions this way. I read search summaries, not the papers. Before Dec 17, read the first five external papers and search for "group-robust probe" and "invariant probe" with hallucination.

## 13. Likely reviewer questions

| Question | Answer in the paper |
|---|---|
| Isn't this just a linear probe? | Table 5: r = 1, no groups and no nuisance removal *is* a linear probe. The gap is our contribution |
| Isn't it just detecting long or unsure answers? | Section 5, tests 2 and 3 |
| Is H just badly scaled? | 4.0 |
| Would random directions do the same? | Ladder row A3, and random directions in Fig 4 |
| Does it work on new data? | Table 2 |
| Is it too close to QKV-Lens? | Section 12; none of its tables are reused as results, only as baselines |
