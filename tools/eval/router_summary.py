#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize privacy_filter_eval router statistics (<set>.00000.router.json)
into rows-per-expert figures per layer: the numbers an NPU dispatch plan
needs (how many experts a window activates and how many token rows each
gets).

  router_summary.py RUN_DIR [--out summary.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    files = sorted(args.run.glob("*.router.json"))
    stats = {f.name.split(".")[0]: json.loads(f.read_text()) for f in files}
    layers = len(next(iter(stats.values()))["layers"])
    experts = next(iter(stats.values()))["experts"]
    out = {"sets": {k: {"windows": v["windows"], "tokens": v["tokens"]} for k, v in stats.items()},
           "experts": experts, "experts_per_token": next(iter(stats.values()))["experts_per_token"],
           "layers": []}
    full = [w for v in stats.values() for w in v["per_window"] if w["tokens"] == 4096]
    small = [w for v in stats.values() for w in v["per_window"] if w["tokens"] < 512]
    for l in range(layers):
        rows = [0] * experts
        for v in stats.values():
            for e, c in enumerate(v["layers"][l]["rows_per_expert"]):
                rows[e] += c
        total = sum(rows)
        mean = total / experts
        layer = {
            "layer": l,
            "rows": total,
            "rows_per_expert_min": min(rows),
            "rows_per_expert_median": statistics.median(rows),
            "rows_per_expert_max": max(rows),
            "max_over_mean": round(max(rows) / mean, 2) if mean else None,
            "unused_experts": sum(1 for r in rows if r == 0),
            "top8_share": round(sum(sorted(rows, reverse=True)[:8]) / total, 3) if total else None,
            "full_4096_windows": {
                "count": len(full),
                "active_experts_mean": round(statistics.mean(w["active_experts"][l] for w in full), 1) if full else None,
                "active_experts_min": min((w["active_experts"][l] for w in full), default=None),
                "max_rows_max": max((w["max_rows"][l] for w in full), default=None),
                "max_rows_mean": round(statistics.mean(w["max_rows"][l] for w in full), 1) if full else None,
            },
            "windows_under_512_tokens": {
                "count": len(small),
                "active_experts_mean": round(statistics.mean(w["active_experts"][l] for w in small), 1) if small else None,
                "rows_per_active_expert_mean": round(statistics.mean(
                    4 * w["tokens"] / w["active_experts"][l] for w in small if w["active_experts"][l]), 2) if small else None,
            },
            "rows_per_expert": rows,
        }
        out["layers"].append(layer)
    text = json.dumps(out, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(json.dumps([{k: v for k, v in L.items() if k != "rows_per_expert"} for L in out["layers"]], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
