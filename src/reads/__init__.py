# Reading directions out of the residual stream (paper 2).
#
#   weights.py     W_Q / W_K (+ bias) per layer, from the local HF cache, on CPU
#   data.py        the shared discovery split and the reads summary (token-mean N / X, prompt-row N, confidence)
#   features.py    direction sets (A: (L, r, D) + offset), the ladder rows, projection, save/load
#   directions.py  group-robust, nuisance-penalised directions (plan section 6.2)
#   probe.py       L2 logistic probes with C chosen on val, per-layer probes (cached), paired bootstrap
#   runs.py        paper 1's detector on a corpus, one subprocess per run
