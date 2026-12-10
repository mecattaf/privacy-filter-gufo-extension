"""Copy a privacy_filter reference capture and perturb two layer taps, to
check that forward_test's per-layer tolerances fire at the right layer.
Usage: doctor_reference.py SRC_DIR DST_DIR"""
import json, shutil, struct, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for name in ("reference.json", "receipt.json", "reference.safetensors"):
    shutil.copyfile(src / name, dst / name)
path = dst / "reference.safetensors"
data = bytearray(path.read_bytes())
n = struct.unpack_from("<Q", data, 0)[0]
header = json.loads(data[8:8 + n])
base = 8 + n
# (tensor, element, added value): 0.5 on a tap whose largest value is about
# 1.4e3 is 3.5e-4 relative (gate 1e-4); 2e-4 on a router weight (gate 1e-4).
edits = [("opf-sample-1.fp32.layer3.after_attention", 100, 0.5),
         ("unicode-names.fp32.layer5.router_weights", 7, 2e-4)]
for name, index, delta in edits:
    info = header[name]
    assert info["dtype"] == "F32", info
    offset = base + info["data_offsets"][0] + 4 * index
    (value,) = struct.unpack_from("<f", data, offset)
    struct.pack_into("<f", data, offset, value + delta)
    print(f"{name}[{index}]: {value!r} -> {value + delta!r}")
path.write_bytes(bytes(data))
