# q_proj / k_proj weights per layer, read from the local Hugging Face cache on CPU.
# Nothing is downloaded: the cache is filled when extraction loads the LLM.

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# model.layers.{l}.self_attn.q_proj.weight (LLaMA, Qwen) / model.decoder.layers.{l}... (OPT)
_PROJ_KEY = re.compile(r"layers\.(\d+)\.self_attn\.([qk])_proj\.(weight|bias)$")


def load_qk_weights(model_name: str, dtype=np.float32) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray | None]]:
    # {("Q"|"K", layer): (W (out, hidden), b (out,) or None)}.
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    try:
        wdir = Path(snapshot_download(model_name, allow_patterns=["*.safetensors"], local_files_only=True))
    except Exception as e:
        raise SystemExit(f"{model_name} weights are not in the local HF cache ({e}); "
                         f"run extraction first, which downloads them") from e
    raw: dict[tuple[str, int, str], np.ndarray] = {}
    for f in sorted(wdir.glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                m = _PROJ_KEY.search(k)
                if m:
                    raw[(m.group(2).upper(), int(m.group(1)), m.group(3))] = sf.get_tensor(k).float().numpy().astype(dtype)
    out = {}
    for (v, layer, kind) in raw:
        if kind == "weight":
            out[(v, layer)] = (raw[(v, layer, "weight")], raw.get((v, layer, "bias")))
    if not out:
        raise SystemExit(f"no q_proj/k_proj weights found under {wdir}")
    return out
