#!/usr/bin/env python3
# Phase 1 in one page: stitches every stage's own report into
# runs/discovery/{dataset}/{llm}/phase1_report.md, in pipeline order, with a line
# for each stage that has not produced its results yet. Figures are linked by
# relative path, so the report renders next to the stage folders.
#
#   python scripts/discovery/report.py --config configs/triviaqa/llama3.1_8b.yaml

from __future__ import annotations

import json
import re

from common import load, parser
from src.reads.data import discovery_dir

STAGES = [
    ("1.2 Pooling check (gate)", "check_pooling", "check_pooling.json", "check_pooling.py"),
    ("1.3 Scaling test", "scaling_test", "scaling_test.md", "scaling_test.py"),
    ("1.4 Reads summary and split", "summary", "summary.md", "summarize_reads.py"),
    ("1.5 Ladder", "ladder", "ladder.md", "ladder.py"),
    ("1.6 Signal kept and gain", "signal_kept", "signal_kept.md", "signal_kept.py"),
    ("1.7 What the marker tracks", "marker_identity", "marker_identity.md", "marker_identity.py"),
    ("1.8–1.9 Detector", "detector_eval", "detector_eval.md", "detector_eval.py"),
]


def demote(md: str, folder: str) -> str:
    # One level deeper headings; images re-pointed into the stage folder.
    md = re.sub(r"^(#+) ", lambda m: "#" + m.group(1) + " ", md, flags=re.M)
    return re.sub(r"!\[([^\]]*)\]\(([^)/]+)\)", rf"![\1]({folder}/\2)", md)


def main() -> int:
    ap = parser("Phase 1: one report from every stage's results")
    args = ap.parse_args()
    cfg, _ = load(args, "report")
    root = discovery_dir(cfg)
    lines = [f"# Phase 1 report: {cfg.dataset.name} × {cfg.llm.name}", "",
             f"Every stage writes its own folder under `{root}`; this page collects their summaries.", ""]
    for title, folder, fname, script in STAGES:
        path = root / folder / fname
        lines.append(f"## {title}")
        lines.append("")
        if not path.exists():
            lines += [f"_Not run yet:_ `python scripts/discovery/{script} --config ...`", ""]
            continue
        if fname.endswith(".json"):
            d = json.loads(path.read_text())
            lines.append(f"**{'PASSED' if d.get('pass') else 'FAILED'}** on {d.get('n_examples')} examples.")
            lines.append("")
            lines.append("| check | max rel. error | tolerance | pass |")
            lines.append("|---|---|---|---|")
            for k, v in d.get("checks", {}).items():
                lines.append(f"| {k} | {v['max']:.2e} | {v['tol']:.0e} | {v['pass']} |")
            lines.append("")
            continue
        body = path.read_text().split("\n", 1)[1] if path.read_text().startswith("# ") else path.read_text()
        lines += [demote(body, folder), ""]
    out = root / "phase1_report.md"
    out.write_text("\n".join(lines))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
