# SPDX-License-Identifier: Apache-2.0
# Host-only: call BfpGemm's dispatch_generate (no device) to find which b_rep values generate.
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
f = lib.dispatch_generate
f.restype = ctypes.c_int64
f.argtypes = [ctypes.c_int32] * 16 + [ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32))]
def gen(s):
    out = ctypes.POINTER(ctypes.c_uint32)()
    try:
        n = f(*s, ctypes.byref(out))
    except Exception as e:
        return -1
    return n
band = int(sys.argv[2])  # 128 for bfpgemm_s, 512 for bfpgemm
fail = [1, 3, 16, 3, 6, 16, 1474560, 0, 27648, 0, 36864, 0, 24576, 3, 3, 1]
print("failing list ->", gen(fail))
W = 294912  # words of one 640x640 matrix (one group, kp 1024)
for nb in (2, 3, 4):
    res = []
    for d in range(1, 9):
        s = [1, nb, 16, nb, nb * 2, 16, d * W, 0, nb * 2 * (band // 4) * 512 // 8 * 9 // 4, 0, 36864, 0, nb * band * 128 // 2, nb, nb, 1]
        res.append((d, gen(s)))
    print("nb", nb, res)
# binary search the largest b_rep that generates for nb=2
lo, hi = 1, 1 << 24
while lo < hi:
    mid = (lo + hi + 1) // 2
    s = [1, 2, 16, 2, 4, 16, mid, 0, 4 * (band // 4) * 512 // 8 * 9 // 4, 0, 36864, 0, 2 * band * 128 // 2, 2, 2, 1]
    if gen(s) > 4: lo = mid
    else: hi = mid - 1
print("largest b_rep generating (nb=2):", lo, "=", hex(lo))
