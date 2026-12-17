# Group-robust, nuisance-penalised directions (plan section 6.2). Per layer, on
# training data only, find the r directions p maximising
#
#     p^T S_signal p / p^T (S_noise + gamma S_nuis + lam_eff I) p
#
#   S_signal = (1/G) sum_g delta_g delta_g^T     delta_g: hallucinated minus correct mean in group g
#   S_noise  = covariance within each (group, class) cell, pooled (biased, / n)
#   S_nuis   = sum_j c_j c_j^T                    c_j: within-class regression of N on nuisance j,
#                                                 per unit SD of the nuisance
#   lam_eff  = lam * trace(S_noise) / D           (lam is "x the average variance")
#
# S_signal = Dm Dm^T with Dm = [delta_1 .. delta_G] / sqrt(G), rank <= G, so the
# generalised eigenproblem collapses to a G x G one: with Bm = S_noise + ..., the
# eigenvectors are p = Bm^-1 Dm w where (Dm^T Bm^-1 Dm) w = mu w. One Cholesky per
# (gamma, lam); the (D x D) statistics are computed once per layer (LayerStats).
#
# G = 1, gamma = 0, r = 1 gives p ∝ (S_noise + lam_eff I)^-1 delta: shrinkage LDA
# (tests/test_directions.py checks this against scikit-learn).

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class LayerStats:
    deltas: np.ndarray        # (G, D)
    S_noise: np.ndarray       # (D, D)
    nuis: np.ndarray          # (J, D) the c_j
    groups_kept: list[int]

    @property
    def G(self) -> int:
        return self.deltas.shape[0]


def layer_stats(x: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None,
                nuisance: np.ndarray | None = None, min_per_class: int = 20) -> LayerStats:
    # x: (n, D) training features of one layer; y in {0, 1}; groups: (n,) ints or None;
    # nuisance: (n, J) or None. Groups with fewer than min_per_class of either class are dropped;
    # if none survive, everything is one group.
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    g = np.zeros(len(y), int) if groups is None else np.asarray(groups)
    kept = [k for k in np.unique(g) if min(((g == k) & (y == 1)).sum(), ((g == k) & (y == 0)).sum()) >= min_per_class]
    if not kept:
        logger.debug("no group has %d examples of each class; falling back to one group", min_per_class)
        g = np.zeros(len(y), int)
        kept = [0]
    mask = np.isin(g, kept)
    x, y, g = x[mask], y[mask], g[mask]

    deltas, centered = [], np.empty_like(x)
    for k in kept:
        means = {}
        for c in (0, 1):
            sel = (g == k) & (y == c)
            means[c] = x[sel].mean(0)
            centered[sel] = x[sel] - means[c]
        deltas.append(means[1] - means[0])
    S_noise = centered.T @ centered / len(y)

    nuis = np.zeros((0, x.shape[1]))
    if nuisance is not None and np.asarray(nuisance).size:
        f = np.asarray(nuisance, dtype=np.float64)[mask]
        cs = []
        for j in range(f.shape[1]):
            num, den = np.zeros(x.shape[1]), 0.0
            for c in (0, 1):
                sel = y == c
                fc = f[sel, j] - f[sel, j].mean()
                num += fc @ (x[sel] - x[sel].mean(0))
                den += fc @ fc
            if den <= 0:
                continue
            # slope per unit of f, times f's within-class SD: shift of x per SD of the nuisance
            cs.append(num / den * np.sqrt(den / len(y)))
        nuis = np.stack(cs) if cs else nuis
    return LayerStats(np.stack(deltas), S_noise, nuis, [int(k) for k in kept])


def solve(stats: LayerStats, r: int, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    # Top-r directions (r, D), unit norm, and their eigenvalues. r is capped at G.
    D = stats.S_noise.shape[0]
    # The floor keeps Bm positive definite when N has no spread at all (e.g. layer 0 at the
    # prompt's last position, the same token for every question).
    ridge = lam * np.trace(stats.S_noise) / D
    Bm = stats.S_noise + max(ridge, 1e-8) * np.eye(D)
    if gamma and stats.nuis.size:
        Bm = Bm + gamma * stats.nuis.T @ stats.nuis
    Dm = stats.deltas.T / np.sqrt(stats.G)                      # (D, G)
    fac = cho_factor(Bm, lower=True, check_finite=False)
    BiD = cho_solve(fac, Dm, check_finite=False)                # (D, G)
    small = Dm.T @ BiD
    mu, w = eigh((small + small.T) / 2)
    order = np.argsort(mu)[::-1][: min(r, stats.G)]
    P = (BiD @ w[:, order]).T
    norms = np.linalg.norm(P, axis=1, keepdims=True)
    P = np.divide(P, norms, out=np.zeros_like(P), where=norms > 1e-12)   # no signal at all -> zero direction
    # Fix the sign so that each direction scores hallucinated answers higher on average.
    sign = np.sign(P @ stats.deltas.mean(0))
    sign[sign == 0] = 1
    return P * sign[:, None], mu[order]


def fit_directions(x: np.ndarray, y: np.ndarray, r: int, gamma: float = 0.0, lam: float = 0.1,
                   groups: np.ndarray | None = None, nuisance: np.ndarray | None = None,
                   min_per_class: int = 20) -> np.ndarray:
    return solve(layer_stats(x, y, groups, nuisance, min_per_class), r, gamma, lam)[0]
