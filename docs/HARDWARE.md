# Hardware checks still to run

Updated 2026-12-11. The NPU backend (`docs/NPU-PLAN.md`) is **compiled,
not run**: the build machine has no XDNA device, and this work opened no NPU
or GPU. These are the checks that need a machine with an AMD XDNA NPU
(Strix Halo with the `amdxdna` driver bound: `/sys/class/accel/accel0/device/driver`
links to `amdxdna`, `/dev/accel/accel0` exists) and Gufo 0.41.0 with its
installed NPU programs (`share/gufo/npu/{bfpgemm,q8gemm}`). Run them in
order; each gate decides whether the next one is worth running.

Common setup (adjust paths):

```sh
MODEL=/path/to/openai-privacy-filter@7ffa9a04   # models.lock.json hashes
B=/path/to/in-tree-build                          # built as in README "Build and test"
BIN=$B/extensions/build/privacy_filter/build
DATA=/path/to/frozen-eval-data                    # docs/EVALUATION.md
```

## N1. Probe and weight upload

```sh
printf '%s\n' '{"text": "Hi, I am Maria Garcia. Call me at +1 415 555 0134."}' > request.json
gufo decide --model "$MODEL" --npu --request request.json
GUFO_PRIVACY_FILTER_MODEL=$MODEL ctest --test-dir "$B" -R '^privacy_filter\.npu_device$' -V
```

What happens: the provider finds the device (`gufo::npu::ProbeDevices`),
opens it, opens two BfpGemm instances with 1,826,095,104-byte arenas (four
layers each, `docs/NPU-PLAN.md` section 3) and uploads 8 x (2 + 256)
matrices.

Gate: both commands start without an error; `decide` returns the same four
spans as the CPU run in `tools/serve_smoke.sh`. Record the load time, the
process's pinned memory (planned 5.29 GB for bfp16, 3.49 GB for q8x2) and
how many hardware contexts XRT accepted. The bfp16 split asks for up to
four: two BfpGemm instances, each loading `bfpgemm` and, where installed,
`bfpgemm_s`, one `xrt::hw_context` per program (`docs/NPU-PLAN.md`
section 3). Run N1 twice: once as the only NPU user, and once with another
NPU user loaded (for example a second `gufo` process serving an NPU model),
and record in both runs whether all four contexts opened. If a context or
the second instance fails to open, that is a finding for the split: try
q8x2 (one Q8Gemm arena, one program) with `--privacy-filter-npu-format q8x2`.

## N2. One-layer numerics against the CPU and the emulation

`privacy_filter.npu_device` (label `npu`; skips with exit 77 without a
device) runs the device backend and its CPU emulation on the 23 reference
cases and compares the per-layer taps (after attention, after the experts)
and the logits; formats from `GUFO_PRIVACY_FILTER_NPU_FORMATS`
(default `bfp16`; try `bfp16,q8x2,q8`).

```sh
GUFO_PRIVACY_FILTER_MODEL=$MODEL GUFO_PRIVACY_FILTER_NPU_FORMATS=bfp16,q8x2 \
GUFO_PRIVACY_FILTER_REPORT=npu-device.json \
  ctest --test-dir "$B" -R '^privacy_filter\.npu_device$' -V
```

Gate: layer 0 after the experts equals the emulation (expected exactly, if
the assumptions in `docs/NPU-PLAN.md` section 4 hold; any difference is a
finding about the device arithmetic and must be explained before N3); the
five opf fixtures keep their spans; argmax agreement with the CPU backend at
least 99% (the test's own gates).

## N3. Full parity and the recall gate

The frozen evaluation with the device backend, compared with the FP32 run
and the emulated run of the same format:

```sh
for s in tokenizer fixtures adversarial pii300k spy; do
  python3 -I tools/eval/frozen_eval.py extension --data "$DATA" --binary "$BIN/privacy_filter_eval" \
    --model "$MODEL" --set $s --backend npu --number-format bfp16 --threads 8 --out runs/npu-bfp16
done
python3 -I tools/eval/frozen_eval.py formats --data "$DATA" --tiktoken-cache ... --opf-source ... \
  --checkpoint ... --base runs/cpu-fp32 --run npu-bfp16=runs/npu-bfp16 --run emulated-bfp16=runs/emu-bfp16 \
  --out reports/formats-npu.json
```

Gate (as for the emulation, `docs/QUALITY.md` section 6): span recall on
PII-Masking-300k and on SPY at most 0.5 point below the FP32 run (typed,
gold spans as given), no span change on the five fixtures; and the device
run equal to the emulated run (if N2 found differences, report the span
changes they cause instead).

## N4. Tokens per second against the CPU baseline

```sh
$BIN/privacy_filter_probe --model "$MODEL" --backend npu --number-format bfp16 --bench 4096 --repeat 5
$BIN/privacy_filter_probe --model "$MODEL" --backend cpu --threads 8 --bench 4096 --repeat 5
```

Also at `--bench 128`, `--bench 512` and `--bench 32768`, and on a quiet
host. The plan (`docs/NPU-PLAN.md` section 5, assumed costs) expects the
NPU's products alone to be slower than the CPU's whole forward below about
512 tokens and much faster at 4,096; the 128- and 512-token runs test that. The
baseline to beat: 2,280 to 2,640 tokens/s with 8 threads and 3,060 to 3,710
with 16 on compute-host (shared host, `docs/QUALITY.md` section 4).
Gate: the NPU backend is worth enabling by default only if it is faster than
the 8-thread CPU at 512 and 4,096 tokens or frees the CPU at equal speed;
otherwise it stays behind `--npu`. Run once more with `GUFO_NPU_PROFILE=1`
(Gufo's switch: BfpGemm and Q8Gemm print jobs and pack / NPU / unpack time
per dispatch) and compare the dispatch counts with the plan in
`docs/NPU-PLAN.md` section 5.
