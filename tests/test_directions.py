# src/reads/directions.py against independent references (plan section 6.2 unit test).
#
#   python -m pytest tests/ -q

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.covariance import EmpiricalCovariance
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.reads.directions import layer_stats, solve  # noqa: E402


def _data(n=600, D=20, G=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    g = rng.integers(0, G, n)
    shift = rng.standard_normal((G, D))
    x = rng.standard_normal((n, D)) @ rng.standard_normal((D, D)) * 0.3
    x += y[:, None] * shift[g] * 0.5 + g[:, None] * 0.2
    nuis = rng.standard_normal((n, 1))
    x += nuis * rng.standard_normal(D)
    return x, y, g, nuis


class _Ridge(EmpiricalCovariance):
    lam = 0.0

    def fit(self, X, y=None):
        super().fit(X)
        self.covariance_ = self.covariance_ + self.lam * np.eye(X.shape[1])
        return self


def test_one_group_no_nuisance_is_shrinkage_lda():
    x, y, _, _ = _data()
    st = layer_stats(x, y)
    lam = 0.1
    P, _ = solve(st, r=1, gamma=0.0, lam=lam)
    _Ridge.lam = lam * np.trace(st.S_noise) / x.shape[1]
    lda = LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=_Ridge()).fit(x, y)
    w = lda.coef_[0] / np.linalg.norm(lda.coef_[0])
    assert abs(P[0] @ w) > 1 - 1e-8


def test_matches_dense_generalised_eigenproblem():
    x, y, g, nuis = _data()
    st = layer_stats(x, y, groups=g, nuisance=nuis, min_per_class=5)
    gamma, lam = 3.0, 0.05
    P, mu = solve(st, r=3, gamma=gamma, lam=lam)
    D = x.shape[1]
    S_sig = st.deltas.T @ st.deltas / st.G
    B = st.S_noise + gamma * st.nuis.T @ st.nuis + lam * np.trace(st.S_noise) / D * np.eye(D)
    vals, vecs = eigh(S_sig, B)
    ref = vecs[:, ::-1][:, :3].T
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    assert np.allclose(np.abs((P * ref).sum(1)), 1, atol=1e-6)
    assert np.allclose(mu, vals[::-1][:3], rtol=1e-6)


def test_large_gamma_suppresses_nuisance():
    x, y, g, nuis = _data()
    st = layer_stats(x, y, groups=g, nuisance=nuis, min_per_class=5)
    c = st.nuis[0] / np.linalg.norm(st.nuis[0])
    free = abs(solve(st, 1, 0.0, 0.01)[0][0] @ c)
    pen = abs(solve(st, 1, 1e4, 0.01)[0][0] @ c)
    assert pen < free


def test_rank_capped_by_groups_and_small_groups_dropped():
    x, y, g, _ = _data(G=4)
    g = g.copy()
    g[(g == 3)] = 3
    keep = ~((g == 3) & (y == 1))
    keep[np.where((g == 3) & (y == 1))[0][:2]] = True   # group 3 has only 2 hallucinated examples
    st = layer_stats(x[keep], y[keep], groups=g[keep], min_per_class=5)
    assert st.groups_kept == [0, 1, 2]
    P, _ = solve(st, r=8, gamma=0.0, lam=0.1)
    assert P.shape == (3, x.shape[1])
