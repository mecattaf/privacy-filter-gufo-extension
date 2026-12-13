#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Capture openai/privacy-filter reference outputs with the official runtime.

Runs github.com/openai/privacy-filter (opf) at the pinned commit on the CPU,
in FP32 (param_dtype fp32: BF16 weights widened, all arithmetic FP32) and in
the default BF16, plus transformers' OpenAIPrivacyFilterForTokenClassification
in FP32 on the Hugging Face layout as an independent check of that layout.

Writes:
  <out>/reference.json          cases, ids, offsets, labels, opf results
  <out>/reference.safetensors   FP32 logprobs per case and layer taps
  <out>/fixtures/decoding-golden.json   Viterbi / labels_to_spans goldens
  <out>/fixtures/tokenizer-golden.json  tiktoken ids + char offsets corpus
Nothing here downloads: tiktoken reads TIKTOKEN_CACHE_DIR, transformers runs
offline from the Library copy.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

OPF_COMMIT = "f7f00ca7fb869683eb732c010299d901457f19c3"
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
TAP_CASES = ("opf-sample-1", "unicode-names", "special-token")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_cases(path: Path) -> list[dict]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if "repeat" in item:
            item["text"] = item["repeat"]["text"] * int(item["repeat"]["count"])
            del item["repeat"]
        cases.append({"id": item["id"], "text": item["text"]})
    return cases


def tokenizer_corpus(cases: list[dict], count: int, seed: int) -> list[str]:
    """Deterministic mixed-script strings for o200k parity."""
    rng = random.Random(seed)
    pools = [
        "abcdefghijklmnopqrstuvwxyz",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "0123456789",
        " \t\n\r  ",
        ".,;:!?'\"()[]{}<>/\\@#$%^&*-_=+|~`",
        "éèêëàâäôöûüçñßøåæœÉÀÇÑ",
        "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
        "αβγδεζηθικλμνξοπρστυφχψω",
        "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得就那要下以",
        "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん",
        "العربيةمرحبا",
        "हिन्दीनमस्ते",
        "🙂😀👩‍💻👍🏽🇫🇷❤️✨",
        "  　​  \u0085",
    ]
    specials = ["<|endoftext|>", "<|endofprompt|>", "<|fim_prefix|>"]
    words = [
        "john.doe@example.com", "https://example.org/a?b=c", "+1 (415) 555-0100",
        "4111 1111 1111 1111", "sk-test-ABCdef123", "1987-03-03", "'s", "'re",
        "don't", "I'LL", "   ", "\n\n", "1234567", "3.14159", "____", "....",
    ]
    out = [c["text"] for c in cases if len(c["text"]) < 4000]
    while len(out) < count:
        parts = []
        for _ in range(rng.randint(1, 12)):
            r = rng.random()
            if r < 0.05:
                parts.append(rng.choice(specials))
            elif r < 0.35:
                parts.append(rng.choice(words))
            else:
                pool = rng.choice(pools)
                parts.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 10))))
            if rng.random() < 0.6:
                parts.append(rng.choice([" ", "", "\n", ", ", "  "]))
        out.append("".join(parts))
    return out


def fp32_checkpoint(original: Path, workdir: Path) -> Path:
    """A checkpoint directory identical to original/ but with param_dtype fp32."""
    target = workdir / "ckpt-fp32"
    target.mkdir(parents=True, exist_ok=True)
    config = json.loads((original / "config.json").read_text())
    config["param_dtype"] = "fp32"
    (target / "config.json").write_text(json.dumps(config, indent=2))
    for name in ("model.safetensors", "viterbi_calibration.json"):
        link = target / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(original / name)
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True,
                        help="Library dir with the HF layout and original/")
    parser.add_argument("--opf-source", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tokenizer-corpus", type=int, default=500)
    parser.add_argument("--skip-bf16", action="store_true")
    parser.add_argument("--skip-transformers", action="store_true")
    args = parser.parse_args()

    started = time.time()
    out = args.out
    (out / "fixtures").mkdir(parents=True, exist_ok=True)
    receipt: dict = {
        "schema": "privacy-filter-reference-v1",
        "host": platform.node(),
        "argv": sys.argv,
        "gpu_visibility": {k: os.environ.get(k) for k in (
            "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")},
    }

    # 1. Verify the reference source and inputs before importing anything.
    for rel, digest in OPF_FILES.items():
        actual = sha256(args.opf_source / rel)
        if actual != digest:
            raise SystemExit(f"opf source mismatch: {rel} {actual}")
    receipt["opf"] = {"commit": OPF_COMMIT, "files": OPF_FILES}
    cache = Path(os.environ.get("TIKTOKEN_CACHE_DIR", ""))
    o200k = cache / "fb374d419588a4632f3f557e76b4b70aebbca790"
    if not o200k.is_file() or sha256(o200k) != O200K_SHA256:
        raise SystemExit("TIKTOKEN_CACHE_DIR must hold the verified o200k_base file")
    weights = args.weights
    original = weights / "original"
    receipt["inputs"] = {
        "weights_dir": str(weights),
        "cases_sha256": sha256(args.cases),
    }

    sys.path.insert(0, str(args.opf_source))
    import torch
    import torch.nn.functional as F
    import tiktoken
    from safetensors.torch import save_file
    from tokenizers import Tokenizer as HfTokenizer

    from opf._api import OPF
    from opf._core.decoding import ViterbiCRFDecoder
    from opf._core.sequence_labeling import build_label_info
    from opf._core.spans import decode_text_with_offsets, labels_to_spans
    from opf._common.label_space import resolve_label_space_from_config

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    receipt["environment"] = {
        "python": sys.version,
        "torch": torch.__version__,
        "tiktoken": tiktoken.__version__,
        "threads": torch.get_num_threads(),
    }

    cases = load_cases(args.cases)
    encoding = tiktoken.get_encoding("o200k_base")
    hf_config = json.loads((weights / "config.json").read_text())
    orig_config = json.loads((original / "config.json").read_text())
    _, _, ner_names = resolve_label_space_from_config(orig_config, context="original")
    hf_labels = [hf_config["id2label"][str(i)] for i in range(len(hf_config["id2label"]))]
    if list(ner_names) != hf_labels:
        raise SystemExit("opf label space differs from HF id2label")
    label_info = build_label_info(ner_names)

    tensors: dict[str, torch.Tensor] = {}
    records = []
    for case in cases:
        ids = encoding.encode(case["text"], allowed_special="all")
        decoded, starts, ends = decode_text_with_offsets(ids, encoding) if ids else ("", [], [])
        records.append({
            "id": case["id"],
            "text": case["text"],
            "ids": ids,
            "char_starts": starts,
            "char_ends": ends,
            "decoded_matches": decoded == case["text"],
        })

    # 2. Tokenizer parity: tiktoken o200k_base vs the model's tokenizer.json.
    hf_tok = HfTokenizer.from_file(str(weights / "tokenizer.json"))
    corpus = tokenizer_corpus(cases, args.tokenizer_corpus, seed=20261210)
    golden = []
    mismatches = []
    for i, text in enumerate(corpus):
        tik = encoding.encode(text, allowed_special="all")
        hf = hf_tok.encode(text, add_special_tokens=False).ids
        _, starts, ends = decode_text_with_offsets(tik, encoding) if tik else ("", [], [])
        golden.append({"text": text, "ids": tik, "char_starts": starts, "char_ends": ends})
        if tik != hf:
            mismatches.append({"index": i, "text": text, "tiktoken": tik, "tokenizer_json": hf})
    (out / "fixtures" / "tokenizer-golden.json").write_text(
        json.dumps({"schema": 1, "encoding": "o200k_base", "tiktoken": tiktoken.__version__,
                    "strings": golden}, ensure_ascii=False))
    receipt["tokenizer_parity"] = {
        "strings": len(corpus),
        "tokens": sum(len(g["ids"]) for g in golden),
        "mismatches": len(mismatches),
        "first_mismatches": mismatches[:5],
    }
    print(f"tokenizer parity: {len(mismatches)} mismatches / {len(corpus)}", flush=True)

    # 3. Decoding goldens from opf's own decoder and span builder.
    rng = random.Random(7)
    decoding = {"labels": hf_labels, "viterbi": [], "labels_to_spans": []}
    bias_sets = [
        {k: 0.0 for k in ("transition_bias_background_stay", "transition_bias_background_to_start",
                          "transition_bias_inside_to_continue", "transition_bias_inside_to_end",
                          "transition_bias_end_to_background", "transition_bias_end_to_start")},
        {"transition_bias_background_stay": 0.3, "transition_bias_background_to_start": -0.7,
         "transition_bias_inside_to_continue": 0.25, "transition_bias_inside_to_end": -0.1,
         "transition_bias_end_to_background": 0.5, "transition_bias_end_to_start": -1.25},
    ]
    gen = torch.Generator().manual_seed(11)
    for b, biases in enumerate(bias_sets):
        decoder = ViterbiCRFDecoder(label_info=label_info, **biases)
        for length in (1, 2, 7, 40, 129):
            # Peaked random emissions so spans actually occur.
            logits = torch.randn((length, len(hf_labels)), generator=gen) * 3.0
            lp = F.log_softmax(logits, dim=-1)
            path = decoder.decode(lp)
            decoding["viterbi"].append({
                "biases": biases, "log_probs": lp.flatten().tolist(),
                "tokens": length, "path": path,
            })
    for n in range(60):
        length = rng.randint(0, 25)
        labels = [rng.randrange(len(hf_labels)) if rng.random() < 0.6 else 0 for _ in range(length)]
        spans = labels_to_spans({i: l for i, l in enumerate(labels)}, label_info)
        decoding["labels_to_spans"].append({"labels": labels, "spans": [list(s) for s in spans]})
    (out / "fixtures" / "decoding-golden.json").write_text(json.dumps(decoding))

    # 4. opf FP32 and BF16 full pipeline with per-window logits and taps.
    def run_opf(checkpoint: Path, tag: str, taps_wanted: bool) -> None:
        t0 = time.time()
        redactor = OPF(model=str(checkpoint), device="cpu", output_mode="typed")
        runtime, decoder = redactor.get_prediction_components()
        model = runtime.model
        receipt.setdefault("runtime", {})[tag] = {
            "n_ctx": runtime.n_ctx,
            "param_dtype": str(next(model.parameters()).dtype),
        }
        window_logits: list[torch.Tensor] = []
        taps: dict[str, list[torch.Tensor]] = {}
        hooks = []

        def keep(name):
            def hook(_module, _inputs, output):
                taps.setdefault(name, []).append(output.detach().float().clone())
            return hook

        hooks.append(model.register_forward_hook(
            lambda _m, _i, o: window_logits.append(o.detach().float().clone())))
        if taps_wanted:
            hooks.append(model.embedding.register_forward_hook(keep("embedding")))
            for li, block in enumerate(model.block):
                hooks.append(block.attn.register_forward_hook(keep(f"layer{li}.after_attention")))
                hooks.append(block.mlp.register_forward_hook(keep(f"layer{li}.after_mlp")))
                # opf calls the router through F.linear on the MLP norm output
                # (model.py:743), so capture that input and recompute it.
                hooks.append(block.mlp.norm.register_forward_hook(keep(f"layer{li}.mlp_norm")))
            hooks.append(model.norm.register_forward_hook(keep("final_norm")))
        for record in records:
            window_logits.clear()
            taps.clear()
            result = redactor.redact(record["text"]).to_dict()
            record.setdefault("opf", {})[tag] = result
            if not record["ids"]:
                continue
            logits = torch.cat([w[0] for w in window_logits], dim=0)
            lp = F.log_softmax(logits.float(), dim=-1)
            labels = decoder.decode(lp)
            record.setdefault("labels", {})[tag] = labels
            record.setdefault("windows", {})[tag] = [int(w.shape[1]) for w in window_logits]
            tensors[f"{record['id']}.{tag}.log_probs"] = lp.contiguous()
            if taps_wanted and record["id"] in TAP_CASES:
                for name, values in taps.items():
                    tensors[f"{record['id']}.{tag}.{name}"] = values[0][0].contiguous()
            print(f"{tag} {record['id']}: {len(record['ids'])} tokens, "
                  f"{len(result['detected_spans'])} spans", flush=True)
        for h in hooks:
            h.remove()
        receipt["runtime"][tag]["seconds"] = round(time.time() - t0, 1)
        del redactor, runtime, decoder, model
        gc.collect()

    run_opf(fp32_checkpoint(original, out), "fp32", taps_wanted=True)
    if not args.skip_bf16:
        run_opf(original, "bf16", taps_wanted=False)

    # 5. transformers on the HF layout (FP32, eager), single window per case.
    if not args.skip_transformers:
        from transformers import AutoModelForTokenClassification
        t0 = time.time()
        hf = AutoModelForTokenClassification.from_pretrained(
            str(weights), dtype=torch.float32, local_files_only=True,
            attn_implementation="eager")
        hf.eval()
        diffs = {}
        with torch.inference_mode():
            for record in records:
                if not record["ids"] or len(record["ids"]) > 4096:
                    continue
                ids = torch.tensor([record["ids"]], dtype=torch.long)
                logits = hf(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0].float()
                lp = F.log_softmax(logits, dim=-1)
                ref = tensors[f"{record['id']}.fp32.log_probs"]
                diffs[record["id"]] = {
                    "max_abs_log_prob": float((lp - ref).abs().max()),
                    "argmax_equal": bool((lp.argmax(-1) == ref.argmax(-1)).all()),
                }
                tensors[f"{record['id']}.transformers_fp32.log_probs"] = lp.contiguous()
        sb = hf.score.bias.detach().float()
        receipt["transformers"] = {
            "version": __import__("transformers").__version__,
            "seconds": round(time.time() - t0, 1),
            "score_bias_max_abs": float(sb.abs().max()),
            "vs_opf_fp32": diffs,
        }
        del hf
        gc.collect()

    # Router choices for the tap cases: opf's FP32 router (model.py:743-751)
    # recomputed from the captured MLP norm output.
    import safetensors
    with safetensors.safe_open(str(original / "model.safetensors"), framework="pt") as f:
        gates = {li: (f.get_tensor(f"block.{li}.mlp.gate.weight").float(),
                      f.get_tensor(f"block.{li}.mlp.gate.bias").float())
                 for li in range(int(orig_config["num_hidden_layers"]))}
    for name in list(tensors):
        if name.endswith(".mlp_norm"):
            li = int(name.split(".layer")[1].split(".")[0])
            weight, bias = gates[li]
            router = F.linear(tensors[name].float(), weight, bias)
            tensors[name.replace(".mlp_norm", ".router_logits")] = router.contiguous()
            top = torch.topk(router, k=4, dim=-1, sorted=True)
            tensors[name.replace(".mlp_norm", ".router_experts")] = top.indices.to(torch.int32).contiguous()
            tensors[name.replace(".mlp_norm", ".router_weights")] = torch.softmax(top.values, dim=-1).contiguous()

    save_file(tensors, str(out / "reference.safetensors"))
    receipt["seconds"] = round(time.time() - started, 1)
    (out / "reference.json").write_text(json.dumps(
        {"receipt": receipt, "labels": hf_labels, "cases": records}, ensure_ascii=False, indent=1))
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False))
    print(json.dumps({k: receipt[k] for k in ("tokenizer_parity", "seconds")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
