#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Selection rules of the pfperf-sweep step, from the probe's stderr logs.

The probe prints one line per timed run ("run 3: 300 tokens in 0.081 s (3703
tokens/s)"). The first run of a process is the warm-up and is left out when a
log has three or more runs. Standard library only; run with python3 -I.

  pfperf_select.py median LOG
  pfperf_select.py geometry DIR [--base-4096 SECONDS]
  pfperf_select.py faster BASE_LOG OTHER_LOG [--percent 10]
  pfperf_select.py threads DIR [--percent 10]
  pfperf_select.py selftest

geometry: logs DIR/geo-<KxGxD>-<tokens>.log. Rule (docs/PERF.md): the lowest
median at 300 tokens among geometries that fit one BfpGemm instance and whose
4,096-token median is at most 10% above the baseline (--base-4096, else the
1x1x1 geometry of the same sweep); within 3% of the best, the one with less
pinned memory.
threads: logs DIR/threads-<N>-300.log; the fewest threads within 10% of the best.
"""
import argparse
import json
import os
import re
import statistics
import sys
import tempfile

RUN = re.compile(r"^run \d+: (\d+) tokens in ([0-9.]+) s")

# Arena bytes of the geometries of the plan's table and whether one BfpGemm
# instance (2 GiB) holds them (computed, docs/NPU-PLAN.md).
GEOMETRIES = {
    "1x1x1": (3_650_000_000, False),
    "3x1x1": (2_460_000_000, False),
    "3x2x4": (1_900_000_000, True),
    "3x4x8": (1_632_632_832, True),
    "6x4x8": (1_730_000_000, True),
}


def median_seconds(path):
    """Median seconds per run of one probe log; None without timed runs."""
    times = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RUN.match(line)
            if m:
                times.append(float(m.group(2)))
    if len(times) >= 3:
        times = times[1:]
    return statistics.median(times) if times else None


def geometry(directory, base_4096=None):
    med = {}
    for name in os.listdir(directory):
        m = re.fullmatch(r"geo-(\d+x\d+x\d+)-(\d+)\.log", name)
        if m:
            value = median_seconds(os.path.join(directory, name))
            if value is not None:
                med[(m.group(1), int(m.group(2)))] = value
    if base_4096 is None:
        base_4096 = med.get(("1x1x1", 4096))
    rows, eligible = [], []
    for geo, (arena, one) in GEOMETRIES.items():
        t300, t4096 = med.get((geo, 300)), med.get((geo, 4096))
        ok = bool(one and t300 is not None and t4096 is not None and base_4096 is not None
                  and t4096 <= 1.10 * base_4096)
        rows.append({"geometry": geo, "median_300_s": t300, "median_4096_s": t4096,
                     "arena_bytes": arena, "one_instance": one, "eligible": ok})
        if ok:
            eligible.append((t300, arena, geo))
    chosen = None
    if eligible:
        best = min(e[0] for e in eligible)
        near = [e for e in eligible if e[0] <= best * 1.03]
        chosen = min(near, key=lambda e: (e[1], e[0]))[2]
    return {"base_4096_s": base_4096, "rows": rows, "chosen": chosen}


def faster(base_log, other_log, percent):
    a, b = median_seconds(base_log), median_seconds(other_log)
    if a is None or b is None:
        return {"base_s": a, "other_s": b, "faster": False, "gain_percent": None}
    gain = (a - b) / a * 100.0
    return {"base_s": a, "other_s": b, "faster": gain >= percent, "gain_percent": round(gain, 1)}


def threads(directory, percent):
    med = {}
    for name in os.listdir(directory):
        m = re.fullmatch(r"threads-(\d+)-300\.log", name)
        if m:
            value = median_seconds(os.path.join(directory, name))
            if value is not None:
                med[int(m.group(1))] = value
    if not med:
        return {"medians_s": {}, "chosen": None}
    best = min(med.values())
    chosen = min(n for n, t in med.items() if t <= best * (1 + percent / 100.0))
    return {"medians_s": med, "chosen": chosen}


def selftest():
    def write(d, name, times):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write("loaded in 3.1 s\n")
            for i, t in enumerate(times):
                f.write("run %d: 300 tokens in %.3f s (%.0f tokens/s)\n" % (i, t, 300 / t))
    with tempfile.TemporaryDirectory() as d:
        write(d, "geo-1x1x1-300.log", [0.5, 0.25, 0.25, 0.26])
        write(d, "geo-1x1x1-4096.log", [2.5, 2.0, 2.0, 2.0])
        write(d, "geo-3x2x4-300.log", [0.3, 0.12, 0.12, 0.12])
        write(d, "geo-3x2x4-4096.log", [2.5, 2.1, 2.1, 2.1])
        write(d, "geo-3x4x8-300.log", [0.3, 0.121, 0.121, 0.12])
        write(d, "geo-3x4x8-4096.log", [2.5, 2.1, 2.1, 2.1])
        write(d, "geo-6x4x8-300.log", [0.3, 0.09, 0.09, 0.09])
        write(d, "geo-6x4x8-4096.log", [3.0, 2.5, 2.5, 2.5])  # 25% above the baseline
        out = geometry(d)
        assert out["chosen"] == "3x4x8", out  # 6x4x8 too slow at 4,096; tie goes to the smaller arena
        for n, t in ((2, 0.2), (4, 0.11), (8, 0.1)):
            write(d, "threads-%d-300.log" % n, [0.5, t, t, t])
        assert threads(d, 10)["chosen"] == 4
        assert faster(os.path.join(d, "threads-2-300.log"), os.path.join(d, "threads-8-300.log"), 10)["faster"]
    print("selftest ok")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("median")
    p.add_argument("log")
    p = sub.add_parser("geometry")
    p.add_argument("dir")
    p.add_argument("--base-4096", type=float)
    p = sub.add_parser("faster")
    p.add_argument("base_log")
    p.add_argument("other_log")
    p.add_argument("--percent", type=float, default=10.0)
    p = sub.add_parser("threads")
    p.add_argument("dir")
    p.add_argument("--percent", type=float, default=10.0)
    sub.add_parser("selftest")
    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "median":
        print(median_seconds(args.log))
        return 0
    if args.cmd == "geometry":
        out = geometry(args.dir, args.base_4096)
    elif args.cmd == "faster":
        out = faster(args.base_log, args.other_log, args.percent)
    else:
        out = threads(args.dir, args.percent)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
