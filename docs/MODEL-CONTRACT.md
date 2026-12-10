# Model contract

The provider loads the Hugging Face layout that `openai/privacy-filter`
ships at its root (revision `7ffa9a043d54d1be65afb281eddf0ffbe629385b`). It
refuses anything else with a message naming the first mismatch.

## Files

| File | Use |
| --- | --- |
| `config.json` | Checked strictly (below); `id2label` gives the 33 labels. |
| `model.safetensors` | Memory-mapped; every tensor is checked for name, dtype and shape. |
| `tokenizer.json` | o200k_base as a Hugging Face byte-level BPE; loaded by the Rust bridge. |
| `viterbi_calibration.json` | The six transition biases of `operating_points.default` (all zero at this revision). Exact keys required. |

`probe` needs `config.json` and `model.safetensors`; `resolve` and `create`
need all four.

## config.json

`model_type` `openai_privacy_filter`; architectures include
`OpenAIPrivacyFilterForTokenClassification`; `hidden_size` 640,
`num_hidden_layers` 8, `vocab_size` 200064, `intermediate_size` 640,
`num_local_experts` 128, `num_experts_per_tok` 4, `num_attention_heads` 14,
`num_key_value_heads` 2, `head_dim` 64, `sliding_window` 128,
`pad_token_id` 199999, `rms_norm_eps` 1e-5, `attention_bias` true,
`tie_word_embeddings` false, no `quantization_config`; `rope_parameters`:
`rope_type` yarn, `rope_theta` 150000, `factor` 32, `beta_fast` 32,
`beta_slow` 1, `original_max_position_embeddings` 4096, `truncate` false.
Labels must be `O` plus `B-`/`I-`/`E-`/`S-` for each category.

## Tensors (HF layout; `N` = 0..7)

| Name | Dtype | Shape |
| --- | --- | --- |
| `model.embed_tokens.weight` | BF16 | [200064, 640] |
| `model.layers.N.input_layernorm.weight`, `post_attention_layernorm.weight` | BF16 | [640] |
| `model.layers.N.self_attn.q_proj.weight` / `.bias` | BF16 | [896, 640] / [896] |
| `model.layers.N.self_attn.k_proj.weight` / `.bias`, `v_proj` likewise | BF16 | [128, 640] / [128] |
| `model.layers.N.self_attn.o_proj.weight` / `.bias` | BF16 | [640, 896] / [640] |
| `model.layers.N.self_attn.sinks` | F32 | [14] (natural log: opf's log2 sinks times ln 2) |
| `model.layers.N.mlp.router.weight` / `.bias` | BF16 | [128, 640] / [128] |
| `model.layers.N.mlp.experts.gate_up_proj` / `_bias` | BF16 | [128, 640, 1280] / [128, 1280] |
| `model.layers.N.mlp.experts.down_proj` / `_bias` | BF16 | [128, 640, 640] / [128, 640] |
| `model.norm.weight` | BF16 | [640] |
| `score.weight` / `score.bias` | BF16 | [33, 640] / [33] (bias is zero) |

Expert matrices are stored `[in, out]` (`x @ W`); `gate_up_proj` holds the
gate in its first 640 output columns and the linear part in the last 640.

## Computation (CPU backend)

FP32 activations; BF16 weights widened exactly. Per layer: RMSNorm, q/k/v
projections with bias, interleaved YaRN RoPE (concentration
0.1 ln 32 + 1 on cos and sin), q and k each scaled by 64^-1/4, banded
attention over positions i-128..i+128 with a per-head sink logit in the
softmax denominator, grouped-query heads (7 query heads per kv head), output
projection and residual; RMSNorm, FP32 router (linear with bias), top-4
experts, softmax over the four selected logits, per expert
`swiglu(x W1 + b1) W2 + b2` with gate clamped to at most 7, linear part to
[-7, 7], `g * sigmoid(1.702 g) * (l + 1)`, weighted sum and residual. Final
RMSNorm, score head, log-softmax per token. Windows of
`--privacy-filter-window` tokens (default 4096) are run independently from
position 0, as opf does.
