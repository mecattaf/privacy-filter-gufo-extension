#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize privacy_filter_eval router statistics (<set>.00000.router.json)
into rows-per-expert figures per layer: the numbers an NPU dispatch plan
needs (how many experts a window activates and how many token rows each
gets). Natural text (fixtures, pii300k, spy, spy-packed) and the
adversarial set (long single-token runs, a periodic 134k-token input) are
kept apart, and windows are grouped by length.

  router_summary.py RUN_DIR [--out summary.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

GROUPS = {"natural": ("fixtures", "pii300k", "spy", "spy-packed"), "adversarial": ("adversarial",)}
BUCKETS = ((1, 127), (128, 511), (512, 1023), (1024, 4095), (4096, 4096))


def summarize(stats: dict, names) -> dict:
    present = [n for n in names if n in stats]
    if not present:
        return {}
    first = stats[present[0]]
    experts, layers = first["experts"], len(first["layers"])
    windows = [w for n in present for w in stats[n]["per_window"]]
    out = {"sets": present, "windows": len(windows), "tokens": sum(w["tokens"] for w in windows),
           "layers": []}
    for l in range(layers):
        rows = [0] * experts
        for n in present:
            for e, c in enumerate(stats[n]["layers"][l]["rows_per_expert"]):
                rows[e] += c
        total = sum(rows)
        mean = total / experts if experts else 0
        layer = {"layer": l, "rows": total, "rows_per_expert_min": min(rows),
                 "rows_per_expert_median": statistics.median(rows), "rows_per_expert_max": max(rows),
                 "max_over_mean": round(max(rows) / mean, 2) if mean else None,
                 "unused_experts": sum(1 for r in rows if r == 0),
                 "top8_share": round(sum(sorted(rows, reverse=True)[:8]) / total, 3) if total else None,
                 "by_window_tokens": {}}
        for lo, hi in BUCKETS:
            ws = [w for w in windows if lo <= w["tokens"] <= hi]
            if not ws:
                continue
            layer["by_window_tokens"][f"{lo}-{hi}"] = {
                "windows": len(ws),
                "tokens_mean": round(statistics.mean(w["tokens"] for w in ws), 1),
                "active_experts_mean": round(statistics.mean(w["active_experts"][l] for w in ws), 1),
                "active_experts_min": min(w["active_experts"][l] for w in ws),
                "active_experts_max": max(w["active_experts"][l] for w in ws),
                "rows_per_active_expert_mean": round(statistics.mean(
                    4 * w["tokens"] / w["active_experts"][l] for w in ws), 2),
                "max_rows_mean": round(statistics.mean(w["max_rows"][l] for w in ws), 1),
                "max_rows_max": max(w["max_rows"][l] for w in ws),
            }
        layer["rows_per_expert"] = rows
        out["layers"].append(layer)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stats = {f.name.split(".")[0]: json.loads(f.read_text()) for f in sorted(args.run.glob("*.router.json"))}
    first = next(iter(stats.values()))
    out = {"run": str(args.run), "backend": first.get("backend"), "number_format": first.get("number_format"),
           "window": first.get("window"), "experts": first["experts"],
           "experts_per_token": first["experts_per_token"],
           "groups": {g: summarize(stats, names) for g, names in GROUPS.items()}}
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n")
    for g, summary in out["groups"].items():
        print(g, summary.get("sets"), summary.get("windows"), summary.get("tokens"))
        for layer in summary.get("layers", []):
            print(" ", layer["layer"], layer["max_over_mean"], layer["top8_share"],
                  json.dumps(layer["by_window_tokens"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
