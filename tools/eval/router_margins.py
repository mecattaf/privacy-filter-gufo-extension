#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic: router top-4 margins (4th minus 5th largest gate logit, per
layer and token) in opf FP32, for rows whose log-probabilities differ
between opf and a backend. A margin far below FP32 summation noise means
the two implementations can pick different 4th experts for that token.

  router_margins.py DATA SET ID [ID ...]   (DATA as in frozen_eval.py:
  DATA/opf-src, DATA/ckpt-fp32, DATA/cases/SET.jsonl; prints JSON lines)

With --choices (first argument), each layer also carries "top4": opf's four
chosen experts per token, sorted, and "gap": every token's margin, for
tools/eval/router_flips.py. Single-window rows only (opf's 4,096-token
CPU window).
"""
import json, sys
from pathlib import Path
argv = sys.argv[1:]
choices = bool(argv) and argv[0] == "--choices"
if choices:
    argv = argv[1:]
D = Path(argv[0])
sys.path.insert(0, str(D / "opf-src"))
import torch, torch.nn.functional as F
from opf._api import OPF
torch.set_num_threads(16)
ids = argv[2:]
rows = {json.loads(l)["id"]: json.loads(l) for l in (D / "cases" / f"{argv[1]}.jsonl").read_text().split("\n") if l}
red = OPF(model=str(D / "ckpt-fp32"), device="cpu", output_mode="typed")
runtime, _ = red.get_prediction_components()
model = runtime.model
gates = []
def pre(mod, inp):
    x = inp[0]
    t = mod.norm(x).reshape(-1, x.shape[-1])
    g = F.linear(t.float(), mod.gate.weight.float(), mod.gate.bias.float())
    gates.append(g.detach())
for b in model.block:
    b.mlp.register_forward_pre_hook(pre)
for rid in ids:
    gates.clear()
    red.redact(rows[rid]["text"])
    L = len(model.block)
    if len(gates) != L:
        raise SystemExit(f"{rid}: {len(gates)} router calls for {L} layers (more than one window?)")
    per_layer = []
    for l in range(L):
        g = gates[l]
        top = torch.topk(g, 5, dim=-1).values
        gap = (top[:, 3] - top[:, 4])
        rel = gap / top[:, 3].abs().clamp_min(1e-6)
        order = torch.argsort(gap)[:3]
        entry = {"layer": l, "min_gap": float(gap.min()), "median_gap": float(gap.median()),
                 "smallest": [(int(i), float(gap[i]), float(rel[i])) for i in order]}
        if choices:
            entry["top4"] = torch.sort(torch.topk(g, 4, dim=-1).indices, dim=-1).values.tolist()
            entry["gap"] = [float(v) for v in gap]
        per_layer.append(entry)
    print(json.dumps({"id": rid, "tokens": int(gates[0].shape[0]), "layers": per_layer}))
