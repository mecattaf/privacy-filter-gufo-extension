#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Markdown tables from privacy_filter_probe --profile JSON files.

  python3 -I tools/perf/profile_report.py [--log STDERR.log] [--log-runs N]
      [--matrix] [--title TEXT] PROFILE.json [PROFILE.json ...]

Per profile (one probe invocation: one backend, format and size):
  * a header line: tokens, windows, layers, threads, runs;
  * a stage table, median over the non-warm-up runs (run 0 is the warm-up
    and is used only when it is the only run): ms per run, ms per window,
    ms per layer per window (layer stages only), share of the wall time;
    for the Gemm stages also Gemm dispatches (Gemm::Run calls), jobs
    (GemmCall entries) and rows per run;
  * tokens/s, CPU ms per 1,000 tokens, VmRSS / VmHWM / VmLck.
--log reads the stderr of a run made with GUFO_NPU_PROFILE=1 (lines such as
"bfpgemm: 32 jobs, pack 2356.3 npu 5841.5 unpack 1808.6 us") and adds a table
of the device dispatches: count, jobs, and pack / npu / unpack ms (total and
per dispatch). Those lines carry no stage name; --log-runs N divides the totals
by the number of forward runs that wrote the log (default: not divided).
--matrix prints one table of the host (non-Gemm) stages with a column per
profile and names the three largest host stages of each.
Standard library only.
"""
import argparse
import json
import re
import statistics
import sys

GEMM_STAGES = ("qkv_gemm", "o_gemm", "gate_up_gemm", "down_gemm")
LOG_RE = re.compile(
    r"bfpgemm:\s+(\d+)\s+jobs,\s+pack\s+([\d.]+)\s+npu\s+([\d.]+)\s+unpack\s+([\d.]+)\s+us")


def med(values):
    return statistics.median(values) if values else 0.0


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def stage_order(doc):
    runs = doc["runs"]
    return list(runs[0]["profile"]["stages"].keys())


def report_one(path, doc, out):
    runs = doc["runs"]
    steady = [r for r in runs if not r["warmup"]]
    note = ""
    if not steady:
        steady, note = runs, " (warm-up only)"
    first = steady[0]["profile"]
    windows = max(first["windows"], 1)
    layers = max(first["layers"], 1)
    wall = med([r["wall_seconds"] for r in steady])
    cpu = med([r["cpu_seconds"] for r in steady])
    tokens = first["tokens"] or doc["tokens"]
    out.append(f"### {doc.get('backend', '?')} {doc.get('format', '')} "
               f"{doc.get('mode', '')} {doc['tokens']} tokens\n")
    out.append(f"`{path}`: {tokens} tokens in {windows} window(s), {layers} layers, "
               f"{doc.get('threads', '?')} threads, {len(steady)} steady run(s){note}; "
               f"median wall {wall * 1000:.1f} ms; warm-up run "
               f"{runs[0]['wall_seconds'] * 1000:.1f} ms.\n")
    out.append("| stage | ms/run | ms/window | ms/layer/window | share of wall | "
               "dispatches | jobs | rows |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    total_ms = 0.0
    for name in stage_order(doc):
        ns = med([r["profile"]["stages"][name]["ns"] for r in steady])
        per_layer = any(any(r["profile"]["stages"][name]["per_layer_calls"])
                        for r in steady)
        ms = ns / 1e6
        total_ms += ms
        layer_cell = f"{ms / windows / layers:.3f}" if per_layer else "-"
        share = f"{100 * ms / (wall * 1000):.1f}%" if wall else "-"
        g = steady[0]["profile"]["stages"][name].get("gemm")
        gcells = "- | - | -"
        if g is not None:
            gcells = " | ".join(str(med([r["profile"]["stages"][name]["gemm"][k]
                                         for r in steady])).rstrip("0").rstrip(".")
                                for k in ("runs", "calls", "rows"))
        out.append(f"| {name} | {ms:.2f} | {ms / windows:.2f} | {layer_cell} | "
                   f"{share} | {gcells} |")
    other = wall * 1000 - total_ms
    out.append(f"| (untimed rest) | {other:.2f} | {other / windows:.2f} | - | "
               f"{100 * other / (wall * 1000) if wall else 0:.1f}% | - | - | - |")
    out.append("")
    pairs = first["pairs"]
    active = first["active_experts_per_layer"]
    out.append(f"Pairs per run {pairs}; active experts per layer (summed over windows): "
               f"{', '.join(str(a) for a in active)}.\n")
    rate = tokens / wall if wall else 0
    cpu_ms_k = cpu * 1000 / (tokens / 1000) if tokens else 0
    vm = steady[-1].get("vm", {})
    out.append(f"{rate:.0f} tokens/s; CPU {cpu * 1000:.0f} ms per run = "
               f"{cpu_ms_k:.0f} ms per 1,000 tokens; "
               f"VmRSS {vm.get('VmRSS_kb', 0) / 1024:.0f} MiB, "
               f"VmHWM {vm.get('VmHWM_kb', 0) / 1024:.0f} MiB, "
               f"VmLck {vm.get('VmLck_kb', 0) / 1024:.0f} MiB.\n")


def report_log(path, runs_divisor, out):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LOG_RE.search(line)
            if m:
                rows.append((int(m.group(1)), *(float(m.group(i)) for i in (2, 3, 4))))
    out.append(f"### Device dispatches from `{path}`\n")
    if not rows:
        out.append("No `bfpgemm:` lines found.\n")
        return
    d = max(runs_divisor, 1)
    n = len(rows)
    jobs = sum(r[0] for r in rows)
    pack, npu, unpack = (sum(r[i] for r in rows) / 1000 for i in (1, 2, 3))
    out.append("| | dispatches | jobs | pack ms | npu ms | unpack ms |")
    out.append("|---|---:|---:|---:|---:|---:|")
    out.append(f"| total{'' if d == 1 else f' / {d} runs'} | {n / d:.1f} | {jobs / d:.1f} | "
               f"{pack / d:.1f} | {npu / d:.1f} | {unpack / d:.1f} |")
    out.append(f"| per dispatch (mean) | - | {jobs / n:.2f} | {pack / n:.3f} | "
               f"{npu / n:.3f} | {unpack / n:.3f} |")
    big = [r for r in rows if r[0] >= 16]
    if big:
        out.append(f"| per dispatch of >= 16 jobs ({len(big)}) | - | "
                   f"{sum(r[0] for r in big) / len(big):.1f} | "
                   f"{sum(r[1] for r in big) / len(big) / 1000:.3f} | "
                   f"{sum(r[2] for r in big) / len(big) / 1000:.3f} | "
                   f"{sum(r[3] for r in big) / len(big) / 1000:.3f} |")
    out.append("")


def host_matrix(paths, out):
    """One table: host stages (not the Gemm stages) in ms per run, a column per
    profile, then the three largest host stages of each."""
    docs = [(p, load(p)) for p in paths]
    cols = []
    for _, doc in docs:
        runs = [r for r in doc["runs"] if not r["warmup"]] or doc["runs"]
        cols.append((doc, runs))
    names = [n for n in stage_order(docs[0][1]) if n not in GEMM_STAGES]
    heads = [f"{d.get('format', '?')} {d['tokens']}" for d, _ in cols]
    out.append("| host stage (ms per run) | " + " | ".join(heads) + " |")
    out.append("|---|" + "---:|" * len(cols))
    ms = {}
    for n in names:
        row = []
        for i, (doc, runs) in enumerate(cols):
            v = med([r["profile"]["stages"][n]["ns"] for r in runs]) / 1e6
            ms[(i, n)] = v
            row.append(f"{v:.2f}")
        out.append(f"| {n} | " + " | ".join(row) + " |")
    out.append("| host total | " + " | ".join(
        f"{sum(ms[(i, n)] for n in names):.2f}" for i in range(len(cols))) + " |")
    out.append("| Gemm stages (emulation time) | " + " | ".join(
        f"{sum(med([r['profile']['stages'][g]['ns'] for r in runs]) for g in GEMM_STAGES) / 1e6:.0f}"
        for _, runs in cols) + " |")
    out.append("| wall | " + " | ".join(
        f"{med([r['wall_seconds'] for r in runs]) * 1000:.0f}" for _, runs in cols) + " |")
    out.append("")
    for i, h in enumerate(heads):
        top = sorted(names, key=lambda n: -ms[(i, n)])[:3]
        out.append(f"- {h}: " + ", ".join(f"{n} {ms[(i, n)]:.2f} ms" for n in top))
    out.append("")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("profiles", nargs="*")
    ap.add_argument("--log", action="append", default=[])
    ap.add_argument("--log-runs", type=int, default=1)
    ap.add_argument("--matrix", action="store_true",
                    help="one host-stage table over all profiles (columns), not one table each")
    ap.add_argument("--title", default="privacy_filter stage profile")
    args = ap.parse_args(argv)
    if not args.profiles and not args.log:
        ap.error("give at least one profile JSON or --log")
    out = [f"## {args.title}\n"]
    if args.matrix and args.profiles:
        host_matrix(args.profiles, out)
    else:
        for path in args.profiles:
            report_one(path, load(path), out)
    for path in args.log:
        report_log(path, args.log_runs, out)
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
