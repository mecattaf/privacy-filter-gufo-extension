## Host stages, emulated bfp16

| host stage (ms per run) | bfp16 128 | bfp16 300 | bfp16 512 | bfp16 4096 |
|---|---:|---:|---:|---:|
| tokenize | 0.00 | 0.00 | 0.00 | 0.00 |
| embed | 0.02 | 0.01 | 0.04 | 0.07 |
| attn_norm | 0.19 | 0.25 | 0.59 | 4.84 |
| qkv_bias_rope | 0.46 | 0.72 | 1.80 | 27.56 |
| attention | 12.49 | 33.53 | 72.90 | 518.25 |
| o_residual | 0.25 | 0.19 | 0.55 | 2.20 |
| mlp_norm | 0.27 | 0.24 | 0.55 | 2.95 |
| router_topk | 0.85 | 1.19 | 2.48 | 12.89 |
| expert_gather | 0.91 | 1.65 | 6.29 | 203.45 |
| bias_swiglu | 2.10 | 3.53 | 8.76 | 47.19 |
| down_scatter | 0.39 | 0.51 | 1.64 | 15.92 |
| weighted_sum | 0.77 | 0.69 | 1.86 | 117.88 |
| final_head | 0.11 | 0.15 | 0.39 | 2.06 |
| viterbi | 0.00 | 0.00 | 0.00 | 0.00 |
| spans_json | 0.00 | 0.00 | 0.00 | 0.00 |
| host total | 18.82 | 42.68 | 97.84 | 955.27 |
| Gemm stages (emulation time) | 145 | 268 | 659 | 3203 |
| wall | 168 | 314 | 767 | 4449 |

- bfp16 128: attention 12.49 ms, bias_swiglu 2.10 ms, expert_gather 0.91 ms
- bfp16 300: attention 33.53 ms, bias_swiglu 3.53 ms, expert_gather 1.65 ms
- bfp16 512: attention 72.90 ms, bias_swiglu 8.76 ms, expert_gather 6.29 ms
- bfp16 4096: attention 518.25 ms, expert_gather 203.45 ms, weighted_sum 117.88 ms

## Host stages, emulated fp32

| host stage (ms per run) | fp32 128 | fp32 300 | fp32 512 | fp32 4096 |
|---|---:|---:|---:|---:|
| tokenize | 0.00 | 0.00 | 0.00 | 0.00 |
| embed | 0.01 | 0.02 | 0.02 | 0.08 |
| attn_norm | 0.13 | 0.25 | 0.33 | 4.38 |
| qkv_bias_rope | 0.27 | 0.68 | 0.82 | 11.04 |
| attention | 7.75 | 30.81 | 55.04 | 526.06 |
| o_residual | 0.09 | 0.18 | 0.21 | 2.21 |
| mlp_norm | 0.11 | 0.24 | 0.31 | 2.51 |
| router_topk | 0.41 | 1.06 | 1.38 | 12.57 |
| expert_gather | 0.69 | 1.83 | 3.05 | 220.06 |
| bias_swiglu | 1.37 | 3.16 | 5.25 | 49.21 |
| down_scatter | 0.27 | 0.50 | 0.87 | 14.66 |
| weighted_sum | 0.59 | 0.68 | 0.64 | 134.04 |
| final_head | 0.07 | 0.15 | 0.19 | 2.10 |
| viterbi | 0.00 | 0.00 | 0.00 | 0.00 |
| spans_json | 0.00 | 0.00 | 0.00 | 0.00 |
| host total | 11.76 | 39.57 | 68.11 | 978.93 |
| Gemm stages (emulation time) | 45 | 77 | 110 | 719 |
| wall | 58 | 120 | 183 | 1922 |

- fp32 128: attention 7.75 ms, bias_swiglu 1.37 ms, expert_gather 0.69 ms
- fp32 300: attention 30.81 ms, bias_swiglu 3.16 ms, expert_gather 1.83 ms
- fp32 512: attention 55.04 ms, bias_swiglu 5.25 ms, expert_gather 3.05 ms
- fp32 4096: attention 526.06 ms, expert_gather 220.06 ms, weighted_sum 134.04 ms

