# Direction sets: every feature in this project is r fixed directions per layer read
# from one view of the residual stream (plan section 2):
#
#     feature[t, l, :] = A[l] @ view[t, l, :] + c[l]          A: (L, r, D), c: (L, r)
#
# view is "N" (q_proj's input) or "X" (the raw pre-norm input). Paper 1's pooled Q is
# A[l] = block-mean of W_Q's rows, so the ladder rows, random and PCA directions, and
# the learned directions all live in the same object and go through the same code.
#
# Ladder rows (plan section 4.1), m numbers per layer:
#   A0       X, block averages
#   A1       N, block averages
#   A2       N, each coordinate standardised on train tokens, then block averages
#   A3       N, m random Gaussian directions (unit norm), per seed
#   A4{q,k}  W with its output basis scrambled, then block averages, per seed
#   A5{q,k}  W, block averages (+ bias): real pooled Q / K
#
# A4: W = U S V^T with U replaced by a random orthogonal U'. Then W' = U' U^T W = O W
# with O Haar-random, and block-averaging gives B O W. Block means of k orthonormal rows
# are orthogonal with norm 1/sqrt(k), and Haar invariance makes them jointly distributed
# as 1/sqrt(k) x m random orthonormal rows. So A4 = (1/sqrt(k)) R W with R an (m, out)
# random orthonormal frame: exactly the plan's construction, without the SVD.

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VIEWS = ("N", "X")


@dataclass
class DirectionSet:
    name: str
    view: str                       # "N" or "X"
    A: np.ndarray                   # (L, r, D) float32
    c: np.ndarray | None = None     # (L, r) float32
    meta: dict = field(default_factory=dict)

    @property
    def r(self) -> int:
        return self.A.shape[1]

    @property
    def n_layers(self) -> int:
        return self.A.shape[0]

    def fingerprint(self) -> str:
        import hashlib

        h = hashlib.sha1(np.ascontiguousarray(self.A, dtype=np.float32).tobytes())
        if self.c is not None:
            h.update(np.ascontiguousarray(self.c, dtype=np.float32).tobytes())
        h.update(self.view.encode())
        return h.hexdigest()[:10]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, A=self.A.astype(np.float32), c=self.c if self.c is not None else np.zeros(0),
                 view=self.view, name=self.name, meta=np.asarray(repr(self.meta)))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "DirectionSet":
        z = np.load(path, allow_pickle=False)
        c = z["c"] if z["c"].size else None
        return cls(name=str(z["name"]), view=str(z["view"]), A=z["A"], c=c)

    def project(self, x: np.ndarray, layer: int | None = None) -> np.ndarray:
        # x: (..., L, D) -> (..., L, r); with layer given, x: (..., D) -> (..., r) for that layer.
        if layer is not None:
            out = x @ self.A[layer].T
            return out + self.c[layer] if self.c is not None else out
        out = np.einsum("...ld,lrd->...lr", x, self.A, optimize=True)
        return out + self.c if self.c is not None else out


def concat(name: str, *sets: DirectionSet) -> DirectionSet:
    if len({s.view for s in sets}) != 1:
        raise ValueError("can only concatenate direction sets that read the same view")
    cs = [s.c if s.c is not None else np.zeros(s.A.shape[:2], np.float32) for s in sets]
    return DirectionSet(name, sets[0].view, np.concatenate([s.A for s in sets], 1), np.concatenate(cs, 1),
                        {"parts": [s.name for s in sets]})


def block_matrix(dim: int, m: int) -> np.ndarray:
    # (m, dim): row i averages coordinates [i*k, (i+1)*k), k = dim / m.
    if dim % m:
        raise ValueError(f"{m} blocks do not divide {dim}")
    k = dim // m
    B = np.zeros((m, dim), np.float32)
    for i in range(m):
        B[i, i * k:(i + 1) * k] = 1.0 / k
    return B


def pooled(name: str, view: str, n_layers: int, hidden: int, m: int) -> DirectionSet:
    B = block_matrix(hidden, m)
    return DirectionSet(name, view, np.repeat(B[None], n_layers, 0), meta={"kind": "block", "m": m})


def standardized(name: str, mean: np.ndarray, std: np.ndarray, m: int) -> DirectionSet:
    # block-mean((N - mu) / sd) = (B diag(1/sd)) N - B (mu / sd), per layer.
    L, D = mean.shape
    B = block_matrix(D, m)
    inv = 1.0 / np.maximum(std, 1e-6)
    A = B[None] * inv[:, None, :]
    c = -(mean * inv) @ B.T
    return DirectionSet(name, "N", A.astype(np.float32), c.astype(np.float32), {"kind": "standardized", "m": m})


def random_gaussian(name: str, n_layers: int, hidden: int, m: int, seed: int) -> DirectionSet:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n_layers, m, hidden)).astype(np.float32)
    A /= np.linalg.norm(A, axis=-1, keepdims=True)
    return DirectionSet(name, "N", A, meta={"kind": "random", "m": m, "seed": seed})


def pooled_weights(name: str, weights: dict, proj: str, n_layers: int, m: int) -> DirectionSet:
    A, c = [], []
    for layer in range(n_layers):
        W, b = weights[(proj, layer)]
        B = block_matrix(W.shape[0], m)
        A.append(B @ W)
        c.append(B @ b if b is not None else np.zeros(m, np.float32))
    return DirectionSet(name, "N", np.stack(A).astype(np.float32), np.stack(c).astype(np.float32),
                        {"kind": "pooled_weights", "proj": proj, "m": m})


def scrambled_weights(name: str, weights: dict, proj: str, n_layers: int, m: int, seed: int) -> DirectionSet:
    # See the header: (1/sqrt(k)) R W, R an (m, out) random orthonormal frame, new per layer.
    # The bias is dropped: a constant per feature, removed by standardisation anyway.
    rng = np.random.default_rng(seed)
    A = []
    for layer in range(n_layers):
        W, _ = weights[(proj, layer)]
        out_dim = W.shape[0]
        k = out_dim // m
        Q, R = np.linalg.qr(rng.standard_normal((out_dim, m)))
        Q *= np.sign(np.diag(R))            # Haar, not just orthonormal
        A.append((Q.T / np.sqrt(k)).astype(np.float32) @ W)
    return DirectionSet(name, "N", np.stack(A).astype(np.float32), meta={"kind": "scrambled", "proj": proj, "m": m, "seed": seed})


def pca(name: str, summary, view: str, idx: np.ndarray, r: int) -> DirectionSet:
    # Top-r principal directions of the token-mean view per layer, on the given (train) examples.
    A = []
    for layer in range(summary.n_layers):
        x = summary.layer(view, layer, np.float64)[idx]
        x -= x.mean(0)
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        A.append(vt[:r])
    return DirectionSet(name, "N" if view.startswith("N") else "X", np.stack(A).astype(np.float32),
                        meta={"kind": "pca", "r": r})


def summary_view_for(ds: DirectionSet, prompt: bool = False) -> str:
    if prompt:
        if ds.view != "N":
            raise ValueError("the prompt-row summary exists for N only")
        return "N_prompt"
    return f"{ds.view}_mean"


def mean_features(ds: DirectionSet, summary, prompt: bool = False, layers: list[int] | None = None) -> np.ndarray:
    # Token-mean features (n, L * r), all layers joined (projection is linear, so the
    # token mean of the features is the projection of the token-mean view).
    view = summary_view_for(ds, prompt)
    layers = range(ds.n_layers) if layers is None else layers
    return np.concatenate([ds.project(summary.layer(view, layer), layer) for layer in layers], 1)


def ladder_sets(summary, weights: dict, m: int = 32, seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
                width64: bool = True) -> list[DirectionSet]:
    L, D = summary.n_layers, summary.hidden
    mu, sd = summary.tokstats()
    sets = [pooled("A0", "X", L, D, m), pooled("A1", "N", L, D, m), standardized("A2", mu, sd, m)]
    sets += [random_gaussian(f"A3_s{s}", L, D, m, 1000 + s) for s in seeds]
    for p in ("Q", "K"):
        sets += [scrambled_weights(f"A4{p.lower()}_s{s}", weights, p, L, m, 2000 + 10 * s + (p == "K")) for s in seeds]
        sets.append(pooled_weights(f"A5{p.lower()}", weights, p, L, m))
    if width64:
        a5 = {s.name: s for s in sets}
        sets.append(concat("QK64", a5["A5q"], a5["A5k"]))
        sets.append(pooled("A1_64", "N", L, D, 2 * m))
        sets += [random_gaussian(f"A3_64_s{s}", L, D, 2 * m, 3000 + s) for s in seeds]
    return sets


def row_of(name: str) -> str:
    # "A4q_s3" -> "A4q", "A3_64_s0" -> "A3_64": the ladder row a (possibly seeded) set belongs to.
    return name.rsplit("_s", 1)[0] if "_s" in name and name.rsplit("_s", 1)[1].isdigit() else name
