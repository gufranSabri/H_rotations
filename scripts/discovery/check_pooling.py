#!/usr/bin/env python3
# Phase 1.2 gate (plan section 3): everything downstream treats pooled Q/K as
# fixed directions read from N, i.e. Q block m = a_m . N (+ b_m). This checks
# that claim on the stored data before any direction is fitted.
#
#   For every example in reads/manifest.jsonl:
#     Q, K  block-mean(W_Q N + b_Q), block-mean(W_K N + b_K)  vs default/ channels 0, 1
#     N, X  block-mean(N_{l+1}), block-mean(X_{l+1})          vs hsn/, hs/ row l (one-layer shift;
#                                                              only if those variants were extracted)
#     C     row 0 NaN, logprob <= 0, entropy >= 0
#
# The error per example is max |rebuilt - stored| / max |stored|. The LLM ran in
# bf16 on MPS (fp16/bf16 on CUDA), so Q/K carry bf16 rounding (~5e-3 seen on
# Qwen2.5-1.5B): the default tolerance is 2e-2, not fp16's ~1e-3.
#
# Weights are read on CPU from the local Hugging Face cache only (no LLM is
# loaded, nothing is downloaded). Exits 1 if any check fails.
#
#   python scripts/discovery/check_pooling.py --config configs/truthfulqa/qwen2.5_1.5b.yaml

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config  # noqa: E402
from src.extract.reads import READS_DIR, load_reads  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

log = get_logger("check_pooling")

# model.layers.{l}.self_attn.q_proj.weight (LLaMA, Qwen) / model.decoder.layers.{l}... (OPT)
_PROJ_KEY = re.compile(r"layers\.(\d+)\.self_attn\.([qk])_proj\.(weight|bias)$")


def load_qk_weights(model_name: str) -> dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor | None]]:
    # {("Q"|"K", layer): (W (out, hidden), b (out,) or None)}, float64 on CPU, from the local cache.
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    try:
        wdir = Path(snapshot_download(model_name, allow_patterns=["*.safetensors"], local_files_only=True))
    except Exception as e:
        raise SystemExit(f"{model_name} weights are not in the local HF cache ({e}); "
                         f"run extraction first, which downloads them") from e
    raw: dict[tuple[str, int, str], torch.Tensor] = {}
    for f in sorted(wdir.glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                m = _PROJ_KEY.search(k)
                if m:
                    raw[(m.group(2).upper(), int(m.group(1)), m.group(3))] = sf.get_tensor(k).double()
    out = {}
    for (v, layer, kind) in raw:
        if kind == "weight":
            out[(v, layer)] = (raw[(v, layer, "weight")], raw.get((v, layer, "bias")))
    if not out:
        raise SystemExit(f"no q_proj/k_proj weights found under {wdir}")
    return out


def block_mean(x: np.ndarray | torch.Tensor, n_segments: int):
    return x.reshape(*x.shape[:-1], n_segments, -1).mean(-1)


def rel_err(rebuilt: np.ndarray, stored: np.ndarray) -> float:
    return float(np.abs(rebuilt - stored).max() / (np.abs(stored).max() + 1e-12))


def project_pooled(N: np.ndarray, weights, view: str, n_layers: int, n_segments: int) -> np.ndarray:
    # (1 + T, L, hidden) -> (1 + T, L, M): block-mean of W N + b per layer.
    Nt = torch.from_numpy(np.asarray(N, dtype=np.float64))
    cols = []
    for layer in range(n_layers):
        W, b = weights[(view, layer)]
        y = Nt[:, layer] @ W.T
        if b is not None:
            y = y + b
        cols.append(block_mean(y, n_segments))
    return torch.stack(cols, 1).numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tol", type=float, default=2e-2, help="max relative error for Q/K (bf16-aware)")
    ap.add_argument("--tol-reads", type=float, default=5e-3, help="max relative error for pooled N/X vs hsn/hs (fp16 storage)")
    ap.add_argument("--limit", type=int, default=None, help="check only the first N examples")
    ap.add_argument("--out", default=None, help="report JSON (default runs/discovery/{dataset}/{llm}/check_pooling.json)")
    args = ap.parse_args()
    setup_logging()

    cfg = load_config(args.config)
    pair = cfg.pair_dir(cfg.dataset.name, cfg.llm.alias)
    reads_root, default_root = pair / READS_DIR, cfg.example_dir()
    for root in (reads_root, default_root):
        if not (root / "manifest.jsonl").exists():
            raise SystemExit(f"missing {root}/manifest.jsonl: run `extract --methods qkv-lens,reads` first")
    if default_root.name != "default":
        log.warning("config resolves to variant %s, not default/; comparing against it anyway", default_root.name)

    dgeo = json.loads((default_root / "geometry.json").read_text())
    n_segments, n_layers = dgeo["n_segments"], dgeo["geometry"]["n_layers"]
    projections = dgeo["projections"]
    if dgeo.get("pool") != "mean" or dgeo.get("n_rows") != n_layers:
        raise SystemExit(f"{default_root} is not mean-pooled over all layers ({dgeo.get('pool')}, "
                         f"n_rows={dgeo.get('n_rows')}); the a_m . N identity needs both")

    # Optional one-layer-shift checks against the hidden-state variants.
    shifted = {}
    for view, variant in (("N", "hsn"), ("X", "hs")):
        root = pair / variant
        if (root / "manifest.jsonl").exists():
            g = json.loads((root / "geometry.json").read_text())
            if g.get("pool") == "mean":
                shifted[view] = (root, g["n_segments"])
    log.info("pair %s: L=%d M=%d, Q/K tol %.0e; shift checks: %s", pair, n_layers, n_segments, args.tol,
             ", ".join(f"{v} vs {r.name}" for v, (r, _) in shifted.items()) or "none (no hs/hsn)")

    weights = load_qk_weights(cfg.llm.name)
    biased = sorted({v for (v, _), (_, b) in weights.items() if b is not None})
    log.info("loaded W_Q/W_K for %d layers (bias on: %s)", n_layers, ", ".join(biased) or "none")

    recs = [json.loads(line) for line in open(reads_root / "manifest.jsonl")]
    by_dir = {json.loads(line)["dir"] for line in open(default_root / "manifest.jsonl")}
    recs = [r for r in recs if r["dir"] in by_dir][: args.limit]

    errs: dict[str, list[float]] = {v: [] for v in ("Q", "K", *shifted)}
    worst: dict[str, tuple[float, str]] = {}
    bad_conf, bad_shape = [], []
    for i, rec in enumerate(recs):
        r = load_reads(reads_root, rec, views=("N", "X", "C"))
        field = np.load(default_root / rec["dir"] / "tokens.npy").astype(np.float64)
        if r["N"].shape[0] != field.shape[0] or r["N"].shape[1] != n_layers:
            bad_shape.append(rec["dir"])
            continue
        for c, view in enumerate(projections):
            if view not in ("Q", "K"):
                continue
            e = rel_err(project_pooled(r["N"], weights, view, n_layers, n_segments), field[..., c])
            errs[view].append(e)
            if e > worst.get(view, (-1, ""))[0]:
                worst[view] = (e, rec["dir"])
        for view, (root, m) in shifted.items():
            stored = np.load(root / rec["dir"] / "tokens.npy").astype(np.float64)[..., 0]
            e = rel_err(block_mean(np.asarray(r[view][:, 1:], dtype=np.float64), m), stored[:, :-1])
            errs[view].append(e)
            if e > worst.get(view, (-1, ""))[0]:
                worst[view] = (e, rec["dir"])
        C = np.asarray(r["C"])
        if not (np.isnan(C[0]).all() and (C[1:, 0] <= 1e-6).all() and (C[1:, 1] >= -1e-6).all()):
            bad_conf.append(rec["dir"])
        if (i + 1) % 100 == 0:
            log.info("  %d / %d", i + 1, len(recs))

    report = {"pair": str(pair), "n_examples": len(recs), "n_layers": n_layers, "n_segments": n_segments,
              "tol_qk": args.tol, "tol_reads": args.tol_reads, "bad_shape": bad_shape, "bad_confidence": bad_conf,
              "checks": {}}
    ok = not bad_shape and not bad_conf and len(recs) > 0
    for view, es in errs.items():
        tol = args.tol if view in ("Q", "K") else args.tol_reads
        a = np.asarray(es) if es else np.asarray([np.inf])
        passed = bool(a.max() <= tol)
        ok &= passed
        report["checks"][view] = {"max": float(a.max()), "p99": float(np.quantile(a, 0.99)),
                                  "median": float(np.median(a)), "tol": tol, "worst_dir": worst.get(view, (0, ""))[1],
                                  "pass": passed}
        log.info("%-2s max %.2e  p99 %.2e  median %.2e  (tol %.0e, worst %s)  %s", view, a.max(),
                 np.quantile(a, 0.99), np.median(a), tol, worst.get(view, (0, "-"))[1], "PASS" if passed else "FAIL")
    log.info("C  %s (%d bad)", "PASS" if not bad_conf else "FAIL", len(bad_conf))
    if bad_shape:
        log.error("%d examples with mismatched shapes, e.g. %s", len(bad_shape), bad_shape[:5])
    report["pass"] = bool(ok)

    out = Path(args.out) if args.out else Path(cfg.runs_root) / "discovery" / cfg.dataset.name / cfg.llm.alias / "check_pooling.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    log.info("%s -> %s", "GATE PASSED" if ok else "GATE FAILED", out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
