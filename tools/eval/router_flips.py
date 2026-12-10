#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Locate router flips: tokens whose chosen top-4 experts differ between
opf FP32 (router_margins.py --choices output) and a backend
(privacy_filter_eval --router-choices output). For each row it reports the
flips in layer order with opf's 4th-minus-5th gate-logit margin at that
token, the first flip, and how many tokens differ in each later layer.
No dataset text is printed.

  router_flips.py OPF_CHOICES.jsonl BACKEND_CHOICES.jsonl [--out OUT.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("opf", type=Path)
    parser.add_argument("backend", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    opf = {r["id"]: r for r in map(json.loads, args.opf.read_text().splitlines()) if r}
    rows = []
    for line in args.backend.read_text().splitlines():
        if not line:
            continue
        b = json.loads(line)
        o = opf.get(b["id"])
        if o is None:
            continue
        if len(b["windows"]) != 1:
            rows.append({"id": b["id"], "error": "more than one window"})
            continue
        layers = b["windows"][0]
        k = 4
        row = {"id": b["id"], "tokens": o["tokens"], "flips": [], "differing_tokens_per_layer": []}
        for l, (ol, bl) in enumerate(zip(o["layers"], layers)):
            T = len(ol["top4"])
            if len(bl) != T * k:
                row["error"] = f"layer {l}: {len(bl)} choices for {T} tokens"
                break
            diff = 0
            for t in range(T):
                if sorted(bl[t * k:(t + 1) * k]) != ol["top4"][t]:
                    diff += 1
                    if len(row["flips"]) < 8:
                        row["flips"].append({"layer": l, "token": t, "opf_margin": ol["gap"][t],
                                             "opf": ol["top4"][t],
                                             "backend": sorted(bl[t * k:(t + 1) * k]),
                                             "layer_median_margin": ol["median_gap"]})
            row["differing_tokens_per_layer"].append(diff)
        row["first_flip"] = row["flips"][0] if row["flips"] else None
        rows.append(row)
    out = {"rows": rows,
           "rows_with_flips": sum(1 for r in rows if r.get("first_flip")),
           "rows_compared": len(rows)}
    text = json.dumps(out, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
