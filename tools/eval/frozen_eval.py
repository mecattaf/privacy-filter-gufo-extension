#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Frozen evaluation of privacy_filter against the official runtime (opf).

Subcommands (run in the CPU reference env; see docs/EVALUATION.md):

  expand     Build DATA/cases/<set>.jsonl for the five frozen sets from the
             repository files and the rows fetch_datasets.py rebuilt, and
             check them against tests/quality/manifest.json
             (--print-manifest prints the values to freeze instead).
  reference  Run opf @ f7f00ca7 in FP32 on rows [start, start+count) of one
             set; write per-row results and log-probabilities.
  extension  Run the extension's privacy_filter_eval program on one set
             with a named backend and number format.
  compare    Apply the gates of docs/EVALUATION.md to a reference run and an
             extension run; write a JSON report.
  formats    Compare extension runs of emulated NPU number formats with the
             FP32 extension run (docs/QUALITY.md section 6): span exact match,
             span recall against the gold spans of the public sets and its
             change, fixture spans; the proposed gate.

Outputs of `reference` and `extension` share one layout, so any backend or
number format (for example an NPU-format emulation) is compared the same way:
  <run>/<set>.<start>.jsonl   one row per case: id, ids, labels, result, ...
  <run>/<set>.<start>.f32     log-probabilities, float32 little-endian,
                              row r at [lp_offset, lp_offset + tokens*33)
Nothing here downloads anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "tests/quality/manifest.json"
OPF_COMMIT = "f7f00ca7fb869683eb732c010299d901457f19c3"
# The opf files the reference imports, hash-checked before import (the same
# list as tools/reference/capture_reference.py) plus the eval helpers used
# for span F1.
OPF_FILES = {
    "opf/_model/model.py": "defec4c5e398d948c0cbc09b9429c61f44d4520681250bbae89f0805477dea42",
    "opf/_core/runtime.py": "b3634f13963e551c259cb45a04b2f37e5552a27bc6e333ad8779ad24d3af4dcb",
    "opf/_core/decoding.py": "785cc314e62b783bf673fdbed09475125f1975d8f0f5cd8a4ee340257e47c926",
    "opf/_core/spans.py": "4f245f345ceb6189ba609a5803b71b4b24c85544ea4dc3efb378d09c808172d6",
    "opf/_core/sequence_labeling.py": "03075733c692c43c4a0a9c08fd03df89d64a4f27e4a93186af22b631ec671c0c",
    "opf/_api.py": "145843b14d967ea287a6f0d40bea8eba2fcfbb9a0a0076ab436e36183e7be52f",
    "opf/_common/label_space.py": "623571c1936909def62a9c078d6b42658a2563b727b9211800a1df7249addeac",
    "opf/_common/constants.py": "159692102facda9b54e5a58709f79ac90b53f9bd08e6aa2ce5ae283ff6ff06e5",
    "opf/_model/weights.py": "ee5097ecfbceaab3a44741f2e2381ebe3ba408a19cbd4376602547c35d3f93b5",
}
O200K_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
SETS = ("fixtures", "adversarial", "pii300k", "spy")
NUM_CLASSES = 33


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    # Written beside the target and renamed, so that a concurrent reader
    # never sees a partial file.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def set_hash(rows: list[dict]) -> str:
    canonical = "\n".join(json.dumps({"id": r["id"], "text": r["text"], "gold": r.get("gold", [])},
                                     ensure_ascii=False, sort_keys=True) for r in rows)
    return sha256_bytes(canonical.encode("utf-8"))


def expand_parts(item: dict) -> str:
    if "text" in item:
        return item["text"]
    out = []
    for part in item["parts"]:
        out.append(part if isinstance(part, str) else part["repeat"] * int(part["count"]))
    return "".join(out)


def tiktoken_encoding(cache: Path):
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    blob = cache / "fb374d419588a4632f3f557e76b4b70aebbca790"
    if not blob.is_file() or sha256_file(blob) != O200K_SHA256:
        raise SystemExit("--tiktoken-cache must hold the verified o200k_base file")
    import tiktoken
    return tiktoken.get_encoding("o200k_base")


# ----------------------------------------------------------------- expand

def cmd_expand(args) -> int:
    data = args.data
    enc = tiktoken_encoding(args.tiktoken_cache)
    sets: dict[str, list[dict]] = {}

    fixture_file = args.opf_source / "examples/data/sample_eval_five_examples.jsonl"
    rows = []
    for item in read_jsonl(fixture_file):
        gold = sorted(([key.split(": ", 1)[0], int(s), int(e)]
                       for key, spans in item["spans"].items() for s, e in spans),
                      key=lambda g: (g[1], g[2], g[0]))
        rows.append({"id": item["info"]["id"], "text": item["text"], "gold": gold})
    sets["fixtures"] = rows
    sets["adversarial"] = [{"id": i["id"], "text": expand_parts(i), "gold": []}
                           for i in read_jsonl(REPO / "tests/quality/adversarial.jsonl")]
    for name in ("pii300k", "spy"):
        sets[name] = [{"id": r["id"], "text": r["text"], "gold": r["gold"]}
                      for r in read_jsonl(data / "sets" / f"{name}.jsonl")]
    golden = json.loads((REPO / "tests/fixtures/tokenizer-golden.json").read_text(encoding="utf-8"))
    tokenizer_rows = [{"id": f"tok-{i}", "text": s["text"]} for i, s in enumerate(golden["strings"])]

    summary = {}
    for name, rows in sets.items():
        tokens = [len(enc.encode(r["text"], allowed_special="all")) for r in rows]
        write_jsonl(data / "cases" / f"{name}.jsonl", rows)
        entry = {"rows": len(rows), "set_sha256": set_hash(rows), "tokens": sum(tokens),
                 "max_tokens": max(tokens), "gold_spans": sum(len(r["gold"]) for r in rows)}
        if name in ("fixtures", "adversarial"):
            entry["row_tokens"] = {r["id"]: t for r, t in zip(rows, tokens)}
        if name in ("fixtures", "adversarial"):
            entry["row_sha256"] = {r["id"]: sha256_bytes(r["text"].encode()) for r in rows}
        summary[name] = entry
    write_jsonl(data / "cases" / "tokenizer.jsonl", tokenizer_rows)
    # Derived input for router statistics only (no gate): SPY rows joined in
    # order until each text has at least 4,096 tokens, so that full CPU
    # windows of natural text exist (no frozen row reaches 4,096 tokens).
    packed, current = [], []
    for r in sets["spy"]:
        current.append(r["text"])
        text = "\n\n".join(current)
        if len(enc.encode(text, allowed_special="all")) >= 4096:
            packed.append({"id": f"spy-packed-{len(packed)}", "text": text, "gold": []})
            current = []
    write_jsonl(data / "cases" / "spy-packed.jsonl", packed)
    summary["tokenizer"] = {"rows": len(tokenizer_rows), "set_sha256": set_hash(tokenizer_rows),
                            "tokens": sum(len(enc.encode(r["text"], allowed_special="all")) for r in tokenizer_rows)}

    # Window facts for the long adversarial cases (asserted, not assumed).
    facts = {}
    adv = {r["id"]: r for r in sets["adversarial"]}
    ids = enc.encode(adv["adv-over-128k-tokens"]["text"], allowed_special="all")
    windows = [tuple(ids[i:i + 4096]) for i in range(0, len(ids), 4096)]
    facts["adv-over-128k-tokens"] = {"tokens": len(ids), "windows": len(windows),
                                     "distinct_windows": len(set(windows))}
    ids = enc.encode(adv["adv-window-boundary"]["text"], allowed_special="all")
    name_ids = enc.encode(" Maria Garcia")
    pos = next(i for i in range(len(ids)) if ids[i:i + len(name_ids)] == name_ids)
    facts["adv-window-boundary"] = {"tokens": len(ids), "name_token_positions": [pos, pos + len(name_ids) - 1]}
    summary["window_facts"] = facts

    if args.print_manifest:
        print(json.dumps(summary, indent=1, ensure_ascii=False))
        return 0
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad = []
    for name in (*SETS, "tokenizer"):
        want, got = manifest["sets"][name], summary[name]
        for key in ("rows", "set_sha256", "tokens"):
            if want.get(key) != got[key]:
                bad.append(f"{name}.{key}: {got[key]} != frozen {want.get(key)}")
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    print(json.dumps({k: {"rows": v["rows"], "tokens": v["tokens"]} for k, v in summary.items()
                      if isinstance(v, dict) and "rows" in v}))
    return 0


# -------------------------------------------------------------- reference

def check_opf(source: Path) -> None:
    for rel, digest in OPF_FILES.items():
        if sha256_file(source / rel) != digest:
            raise SystemExit(f"opf source mismatch: {rel}")


def cmd_reference(args) -> int:
    check_opf(args.opf_source)
    tiktoken_encoding(args.tiktoken_cache)
    config = json.loads((args.checkpoint / "config.json").read_text())
    if config.get("param_dtype") != "fp32":
        raise SystemExit("--checkpoint must be original/ with param_dtype fp32 (see docs/EVALUATION.md)")
    sys.path.insert(0, str(args.opf_source))
    import numpy as np
    import torch
    import torch.nn.functional as F
    from opf._api import OPF

    torch.set_num_threads(args.threads)
    rows = read_jsonl(args.data / "cases" / f"{args.set}.jsonl")
    rows = rows[args.start:args.start + args.count if args.count else None]
    t0 = time.time()
    redactor = OPF(model=str(args.checkpoint), device="cpu", output_mode="typed")
    runtime, decoder = redactor.get_prediction_components()
    model = runtime.model
    load_seconds = time.time() - t0

    # Memoize the forward of identical windows (each window starts at
    # position 0, so equal ids give equal logits). Only the >128k-token
    # adversarial case repeats windows; the first hit is recomputed and
    # compared to show the memo is exact.
    original_forward = model.forward
    cache: dict = {}
    captured: list = []
    memo = {"hits": 0, "misses": 0, "verify_max_abs": None}

    def forward(tokens, *a, **kw):
        key = (tuple(tokens.shape), hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest())
        if key in cache:
            memo["hits"] += 1
            out = cache[key]
            if memo["verify_max_abs"] is None:
                fresh = original_forward(tokens, *a, **kw)
                memo["verify_max_abs"] = float((fresh.float() - out.float()).abs().max())
        else:
            memo["misses"] += 1
            out = original_forward(tokens, *a, **kw)
            if len(cache) > 64:
                cache.clear()
            cache[key] = out.detach().clone()
        captured.append(out.detach().float())
        return out.clone()

    model.forward = forward
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{args.set}.{args.start:05d}"
    offset = 0
    results = []
    with open(f"{stem}.f32.part", "wb") as blob:
        for row in rows:
            captured.clear()
            begin = time.time()
            result = redactor.redact(row["text"]).to_dict()
            seconds = time.time() - begin
            ids = runtime.encoding.encode(row["text"], allowed_special="all")
            entry = {"id": row["id"], "tokens": len(ids), "ids": ids, "result": result,
                     "seconds": round(seconds, 3)}
            if ids:
                logits = torch.cat([w[0] for w in captured], dim=0)
                lp = F.log_softmax(logits, dim=-1)
                entry["labels"] = [int(x) for x in decoder.decode(lp)]
                entry["windows"] = [int(w.shape[1]) for w in captured]
                entry["lp_offset"] = offset
                array = lp.contiguous().numpy().astype("<f4")
                blob.write(array.tobytes())
                offset += array.size
            else:
                entry["labels"] = []
            results.append(entry)
            print(f"{args.set} {row['id']}: {len(ids)} tokens {seconds:.1f} s "
                  f"{len(result['detected_spans'])} spans", flush=True)
    os.replace(f"{stem}.f32.part", f"{stem}.f32")
    write_jsonl(Path(f"{stem}.jsonl"), results)
    receipt = {
        "kind": "reference", "runtime": "opf", "opf_commit": OPF_COMMIT, "number_format": "fp32",
        "checkpoint": str(args.checkpoint), "set": args.set, "start": args.start, "rows": len(rows),
        "threads": torch.get_num_threads(), "torch": torch.__version__, "numpy": np.__version__,
        "host": platform.node(), "load_seconds": round(load_seconds, 1),
        "seconds": round(time.time() - t0, 1), "memo": memo,
        "gpu_visibility": {k: os.environ.get(k) for k in (
            "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")},
    }
    Path(f"{stem}.receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))
    return 0


# -------------------------------------------------------------- extension

def cmd_extension(args) -> int:
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{args.set}.00000"
    cases = args.data / "cases" / f"{args.set}.jsonl"
    argv = [str(args.binary), "--model", str(args.model), "--cases", str(cases),
            "--out", f"{stem}.jsonl", "--log-probs", f"{stem}.f32",
            "--backend", args.backend, "--number-format", args.number_format,
            "--threads", str(args.threads), "--window", str(args.window)]
    if args.set == "tokenizer":
        argv += ["--tokenize-only"]
    else:
        argv += ["--router-stats", f"{stem}.router.json"]
        if args.plan_stats:
            argv += ["--plan-stats", f"{stem}.plan.json"]
    t0 = time.time()
    subprocess.run(argv, check=True)
    receipt = {"kind": "extension", "backend": args.backend, "number_format": args.number_format,
               "set": args.set, "threads": args.threads, "window": args.window,
               "seconds": round(time.time() - t0, 1), "argv": argv, "host": platform.node()}
    Path(f"{stem}.receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))
    return 0


# ---------------------------------------------------------------- compare

def load_run(run: Path, name: str):
    import numpy as np
    rows = {}
    for path in sorted(run.glob(f"{name}.*.jsonl")):
        blob = np.fromfile(str(path)[:-len(".jsonl")] + ".f32", dtype="<f4")
        for row in read_jsonl(path):
            row["ids"] = [int(x) for x in row["ids"]]
            row["labels"] = [int(x) for x in row["labels"]]
            if row.get("tokens"):
                o = row["lp_offset"]
                row["lp"] = blob[o:o + row["tokens"] * NUM_CLASSES].reshape(row["tokens"], NUM_CLASSES)
            rows[row["id"]] = row
    return rows


def span_keys(result: dict) -> list[tuple]:
    return [(s["label"], s["start"], s["end"]) for s in result["detected_spans"]]


def canonical(result: dict) -> str:
    spans = [{k: s[k] for k in ("label", "start", "end", "text", "placeholder")}
             for s in result["detected_spans"]]
    return json.dumps({"schema_version": result.get("schema_version"), "text": result["text"],
                       "redacted_text": result["redacted_text"], "detected_spans": spans,
                       "summary": result["summary"]}, ensure_ascii=False, sort_keys=True)


def span_f1(cases, predictions, opf_source: Path, checkpoint: Path, enc,
            merge_adjacent: bool, typed: bool):
    """opf eval's span metric (opf/_eval/metrics.py, compute_metrics): gold
    char spans are projected onto tokens (opf/_eval/preprocess.py
    labels_from_entities), both sides go through labels_to_spans, char
    offsets and whitespace trimming; precision counts predicted spans inside
    a gold span, recall gold spans inside a predicted span (same label when
    typed, any label when untyped)."""
    sys.path.insert(0, str(opf_source))
    from opf._common.label_space import resolve_label_space_from_config
    from opf._core.sequence_labeling import build_label_info
    from opf._core.spans import labels_to_spans, token_spans_to_char_spans, trim_char_spans_whitespace
    from opf._eval.preprocess import NamedEntity, labels_from_entities, token_char_ranges

    config = json.loads((checkpoint / "config.json").read_text())
    _, _, names = resolve_label_space_from_config(config, context="original")
    info = build_label_info(names)
    tp_p = fp = tp_r = fn = 0
    for case in cases:
        pred = predictions.get(case["id"])
        if pred is None or not pred["ids"]:
            continue
        ids = pred["ids"]
        gold = sorted(case["gold"], key=lambda g: (g[1], g[2]))
        if merge_adjacent:
            merged = []
            for label, s, e in gold:
                if merged and merged[-1][0] == label and case["text"][merged[-1][2]:s].strip() == "":
                    merged[-1][2] = e
                else:
                    merged.append([label, s, e])
            gold = merged
        entities = [NamedEntity(start=s, end=e, label=label) for label, s, e in gold]
        starts, ends = token_char_ranges(ids, enc, case["text"])
        gold_labels = labels_from_entities(ids, case["text"], entities, info, enc,
                                           eval_mode="typed" if typed else "untyped",
                                           token_char_ranges_hint=(starts, ends))
        gold_spans = trim_char_spans_whitespace(token_spans_to_char_spans(
            labels_to_spans(dict(enumerate(gold_labels)), info), starts, ends), case["text"])
        pred_spans = trim_char_spans_whitespace(token_spans_to_char_spans(
            labels_to_spans(dict(enumerate(pred["labels"])), info), starts, ends), case["text"])
        matched_p = {i for i, (pl, ps, pe) in enumerate(pred_spans)
                     if any((not typed or pl == gl) and gs <= ps and ge >= pe for gl, gs, ge in gold_spans)}
        matched_g = {j for j, (gl, gs, ge) in enumerate(gold_spans)
                     if any((not typed or pl == gl) and ps <= gs and pe >= ge for pl, ps, pe in pred_spans)}
        tp_p += len(matched_p)
        fp += len(pred_spans) - len(matched_p)
        tp_r += len(matched_g)
        fn += len(gold_spans) - len(matched_g)
    p = tp_p / (tp_p + fp) if tp_p + fp else None
    r = tp_r / (tp_r + fn) if tp_r + fn else None
    f1 = 2 * p * r / (p + r) if p and r else None
    return {"precision": p, "recall": r, "f1": f1, "predicted_spans": tp_p + fp, "gold_spans": tp_r + fn}


def cmd_compare(args) -> int:
    import numpy as np
    enc = tiktoken_encoding(args.tiktoken_cache)
    report = {"reference": str(args.ref), "extension": str(args.ext), "sets": {}, "gates": {}}

    # Gate 1: tokenizer ids equal tiktoken o200k_base; byte offsets round-trip.
    tok_rows = read_jsonl(args.data / "cases" / "tokenizer.jsonl")
    ext_tok = {r["id"]: r for r in read_jsonl(args.ext / "tokenizer.00000.jsonl")}
    id_mismatch = offset_fail = tokens = 0
    for row in tok_rows:
        want = enc.encode(row["text"], allowed_special="all")
        got = ext_tok[row["id"]]
        tokens += len(want)
        id_mismatch += [int(x) for x in got["ids"]] != want
        data = row["text"].encode("utf-8")
        ok = got.get("round_trips", False) and len(got["byte_starts"]) == len(want)
        cursor = 0
        for tid, b, e in zip(want, map(int, got["byte_starts"]), map(int, got["byte_ends"])):
            ok = ok and b == cursor and data[b:e] == enc.decode_single_token_bytes(tid)
            cursor = e
        ok = ok and cursor == len(data)
        offset_fail += not ok
    report["gates"]["tokenizer"] = {
        "strings": len(tok_rows), "tokens": tokens, "id_mismatch_strings": id_mismatch,
        "offset_roundtrip_failures": offset_fail,
        "pass": id_mismatch == 0 and offset_fail == 0}

    per_set = {}
    for name in SETS:
        ref = load_run(args.ref, name)
        ext = load_run(args.ext, name)
        cases = read_jsonl(args.data / "cases" / f"{name}.jsonl")
        s = {"rows": len(cases), "rows_with_reference": sum(c["id"] in ref for c in cases),
             "rows_with_extension": sum(c["id"] in ext for c in cases), "tokens": 0,
             "id_mismatch_rows": 0, "max_abs_log_prob": 0.0, "rows_log_prob_over_1e-3": 0,
             "argmax_differences": 0,
             "viterbi_label_mismatch_rows": 0, "ref_spans": 0, "matched_spans": 0,
             "ext_only_spans": 0, "result_mismatch_rows": 0, "redacted_text_mismatch_rows": 0,
             "worst_rows": []}
        worst = []
        for case in cases:
            r, e = ref.get(case["id"]), ext.get(case["id"])
            if r is None or e is None:
                continue
            s["tokens"] += r["tokens"]
            s["id_mismatch_rows"] += r["ids"] != e["ids"]
            if r["tokens"] and e.get("tokens") == r["tokens"]:
                diff = float(np.abs(r["lp"].astype(np.float64) - e["lp"]).max())
                s["max_abs_log_prob"] = max(s["max_abs_log_prob"], diff)
                s["rows_log_prob_over_1e-3"] += diff > 1e-3
                s["argmax_differences"] += int((r["lp"].argmax(-1) != e["lp"].argmax(-1)).sum())
                worst.append((diff, case["id"]))
            s["viterbi_label_mismatch_rows"] += r["labels"] != e["labels"]
            rk, ek = span_keys(r["result"]), span_keys(e["result"])
            s["ref_spans"] += len(rk)
            remaining = list(ek)
            for key in rk:
                if key in remaining:
                    remaining.remove(key)
                    s["matched_spans"] += 1
            s["ext_only_spans"] += len(remaining)
            s["result_mismatch_rows"] += canonical(r["result"]) != canonical(e["result"])
            s["redacted_text_mismatch_rows"] += (
                r["result"]["redacted_text"].encode() != e["result"]["redacted_text"].encode())
        worst.sort(reverse=True)
        s["worst_rows"] = [{"id": i, "max_abs_log_prob": d} for d, i in worst[:5]] \
            if name in ("fixtures", "adversarial") else [{"max_abs_log_prob": d} for d, _ in worst[:3]]
        total = s["ref_spans"] + s["ext_only_spans"]
        s["span_exact_match"] = (s["matched_spans"] / total) if total else 1.0
        per_set[name] = s
    report["sets"] = per_set

    a, d, b, c = (per_set[k] for k in ("fixtures", "adversarial", "pii300k", "spy"))

    def covered(*sets: dict) -> bool:
        return all(x["rows_with_reference"] == x["rows"] == x["rows_with_extension"] for x in sets)

    def verdict(ok: bool, *sets: dict):
        # A gate over rows that are not all present on both sides has no
        # verdict (None), not a pass.
        return ok if covered(*sets) else None

    report["complete"] = covered(*(per_set[k] for k in SETS))
    report["gates"]["log_softmax_a_d"] = {
        "max_abs": max(a["max_abs_log_prob"], d["max_abs_log_prob"]), "threshold": 1e-3,
        "argmax_differences": a["argmax_differences"] + d["argmax_differences"],
        "tokens": a["tokens"] + d["tokens"],
        "pass": verdict(max(a["max_abs_log_prob"], d["max_abs_log_prob"]) <= 1e-3
                        and a["argmax_differences"] + d["argmax_differences"] == 0
                        and a["id_mismatch_rows"] + d["id_mismatch_rows"] == 0, a, d)}
    bc_total = b["ref_spans"] + b["ext_only_spans"] + c["ref_spans"] + c["ext_only_spans"]
    bc_match = (b["matched_spans"] + c["matched_spans"]) / bc_total if bc_total else None
    report["gates"]["spans_b_c"] = {"exact_match": bc_match, "threshold": 0.999, "spans": bc_total,
                                    "rows_compared": min(b["rows_with_reference"], b["rows_with_extension"])
                                    + min(c["rows_with_reference"], c["rows_with_extension"]),
                                    "rows": b["rows"] + c["rows"],
                                    "pass": verdict(bc_match is not None and bc_match >= 0.999, b, c)}
    report["gates"]["spans_a"] = {"exact_match": a["span_exact_match"], "threshold": 1.0,
                                  "pass": verdict(a["span_exact_match"] == 1.0, a)}
    report["gates"]["redacted_text_a"] = {"mismatch_rows": a["redacted_text_mismatch_rows"],
                                          "pass": verdict(a["redacted_text_mismatch_rows"] == 0, a)}

    # Sanity (not a gate): span F1 on PII-Masking-300k vs the card's 0.926.
    pii_cases = read_jsonl(args.data / "cases" / "pii300k.jsonl")
    f1 = {}
    for side, run in (("opf_fp32", args.ref), ("extension", args.ext)):
        preds = load_run(run, "pii300k")
        for merge in (False, True):
            for typed in (True, False):
                key = f"{side}.{'typed' if typed else 'untyped'}.{'merged_adjacent_gold' if merge else 'gold_as_given'}"
                f1[key] = span_f1(pii_cases, preds, args.opf_source, args.checkpoint, enc, merge, typed)
    report["span_f1_pii300k"] = {"published_baseline_all_labels": 0.926, "values": f1,
                                 "note": "300 English validation rows, card label map, no rule-based corrections; sanity only"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report["gates"], indent=1))
    return 0


FORMAT_RECALL_GATE_POINTS = 0.5  # largest recall drop on a public set


def cmd_formats(args) -> int:
    """Each emulated number format against the FP32 extension run.

    Per set: log-probability difference and argmax agreement, Viterbi label
    mismatch rows, span exact match (spans of both runs: matched / (base +
    format-only)) and changed rows. On the public sets (pii300k, spy): span
    recall and precision against the gold spans (opf's span metric, typed,
    gold as given; untyped and merged-adjacent variants reported) and the
    recall change in points. Gate (proposed in the work package): recall drop
    <= 0.5 point on each public set and no span change on the five fixtures.
    """
    import numpy as np
    enc = tiktoken_encoding(args.tiktoken_cache)
    report = {"base": str(args.base), "formats": {}, "gate": {
        "recall_drop_points_max": FORMAT_RECALL_GATE_POINTS,
        "fixture_span_changes_max": 0,
        "recall_metric": "typed, gold as given (opf/_eval/metrics.py)"}}
    base = {name: load_run(args.base, name) for name in SETS}
    cases = {name: read_jsonl(args.data / "cases" / f"{name}.jsonl") for name in SETS}
    base_scores = {}
    for name in ("pii300k", "spy"):
        base_scores[name] = {
            f"{'typed' if typed else 'untyped'}.{'merged_adjacent_gold' if merge else 'gold_as_given'}":
            span_f1(cases[name], base[name], args.opf_source, args.checkpoint, enc, merge, typed)
            for merge in (False, True) for typed in (True, False)}
    report["base_scores"] = base_scores
    for item in args.run:
        fmt, path = item.split("=", 1)
        run = Path(path)
        out = {"run": str(run), "sets": {}}
        gate_ok = True
        complete = True
        for name in SETS:
            ext = load_run(run, name)
            s = {"rows": len(cases[name]), "rows_compared": 0, "tokens": 0, "max_abs_log_prob": 0.0,
                 "argmax_differences": 0, "viterbi_label_mismatch_rows": 0, "base_spans": 0,
                 "matched_spans": 0, "format_only_spans": 0, "span_changed_rows": 0,
                 "redacted_text_changed_rows": 0}
            for case in cases[name]:
                b, e = base[name].get(case["id"]), ext.get(case["id"])
                if b is None or e is None:
                    continue
                s["rows_compared"] += 1
                s["tokens"] += b["tokens"]
                if b["tokens"] and e.get("tokens") == b["tokens"]:
                    s["max_abs_log_prob"] = max(s["max_abs_log_prob"], float(
                        np.abs(b["lp"].astype(np.float64) - e["lp"]).max()))
                    s["argmax_differences"] += int((b["lp"].argmax(-1) != e["lp"].argmax(-1)).sum())
                s["viterbi_label_mismatch_rows"] += b["labels"] != e["labels"]
                bk, ek = span_keys(b["result"]), span_keys(e["result"])
                s["base_spans"] += len(bk)
                remaining = list(ek)
                for key in bk:
                    if key in remaining:
                        remaining.remove(key)
                        s["matched_spans"] += 1
                s["format_only_spans"] += len(remaining)
                s["span_changed_rows"] += bk != ek
                s["redacted_text_changed_rows"] += (
                    b["result"]["redacted_text"] != e["result"]["redacted_text"])
            complete = complete and s["rows_compared"] == s["rows"]
            total = s["base_spans"] + s["format_only_spans"]
            s["span_exact_match"] = s["matched_spans"] / total if total else 1.0
            s["argmax_agreement"] = 1 - s["argmax_differences"] / s["tokens"] if s["tokens"] else 1.0
            if name in ("pii300k", "spy"):
                scores = {
                    f"{'typed' if typed else 'untyped'}.{'merged_adjacent_gold' if merge else 'gold_as_given'}":
                    span_f1(cases[name], ext, args.opf_source, args.checkpoint, enc, merge, typed)
                    for merge in (False, True) for typed in (True, False)}
                s["scores"] = scores
                s["recall_change_points"] = {
                    k: 100 * (scores[k]["recall"] - base_scores[name][k]["recall"]) for k in scores}
                s["precision_change_points"] = {
                    k: 100 * (scores[k]["precision"] - base_scores[name][k]["precision"]) for k in scores}
                drop = -s["recall_change_points"]["typed.gold_as_given"]
                s["gate_recall_drop_ok"] = drop <= FORMAT_RECALL_GATE_POINTS
                gate_ok = gate_ok and s["gate_recall_drop_ok"]
            if name == "fixtures":
                s["gate_fixture_spans_ok"] = s["span_changed_rows"] == 0
                gate_ok = gate_ok and s["gate_fixture_spans_ok"]
            out["sets"][name] = s
        bc = [out["sets"][k] for k in ("pii300k", "spy")]
        bc_total = sum(x["base_spans"] + x["format_only_spans"] for x in bc)
        out["span_exact_match_b_c"] = sum(x["matched_spans"] for x in bc) / bc_total if bc_total else 1.0
        out["complete"] = complete
        out["gate_pass"] = gate_ok if complete else None
        report["formats"][fmt] = out
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    summary = {f: {"gate_pass": v["gate_pass"], "span_exact_match_b_c": v["span_exact_match_b_c"],
                   "recall_change_points": {k: v["sets"][k]["recall_change_points"]["typed.gold_as_given"]
                                            for k in ("pii300k", "spy")},
                   "fixture_span_changed_rows": v["sets"]["fixtures"]["span_changed_rows"]}
               for f, v in report["formats"].items()}
    print(json.dumps(summary, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True, help="data dir (sets/, cases/)")
    common.add_argument("--tiktoken-cache", type=Path)
    common.add_argument("--opf-source", type=Path)

    p = sub.add_parser("expand", parents=[common])
    p.add_argument("--print-manifest", action="store_true")
    p.set_defaults(func=cmd_expand)

    p = sub.add_parser("reference", parents=[common])
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="copy of original/ with param_dtype fp32")
    p.add_argument("--set", choices=SETS, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_reference)

    p = sub.add_parser("extension", parents=[common])
    p.add_argument("--binary", type=Path, required=True, help="privacy_filter_eval")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--set", choices=(*SETS, "tokenizer", "spy-packed"), required=True)
    p.add_argument("--backend", default="cpu")
    p.add_argument("--number-format", default="fp32")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--window", type=int, default=4096)
    p.add_argument("--plan-stats", action="store_true",
                   help="also write <set>.00000.plan.json (NPU plan arithmetic per window)")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_extension)

    p = sub.add_parser("compare", parents=[common])
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--ext", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="for the label space")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("formats", parents=[common])
    p.add_argument("--base", type=Path, required=True, help="the FP32 extension run")
    p.add_argument("--run", action="append", required=True, metavar="FORMAT=DIR",
                   help="an emulated-format extension run (repeatable)")
    p.add_argument("--checkpoint", type=Path, required=True, help="for the label space")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_formats)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
