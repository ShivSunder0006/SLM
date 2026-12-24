# EdgeLM-100M architecture spec

This is the reference for model shapes, parameter counts and naming. All counts below are
**exact arithmetic** from the formulas shown, not measurements. Phase 3 (P3-AC1) checks them
against counted model parameters.

## 1. Default architecture (`configs/edgelm_100m.yaml`)

Decoder-only Transformer, Llama-compatible: pre-norm RMSNorm, RoPE, SwiGLU MLP, grouped-query
attention (GQA).

| Field | Value | Reason |
|---|---|---|
| vocab_size | 8192 | TinyStories has a tiny vocabulary. Keeps the embedding share small (6.3%) and fits uint16 shards. |
| d_model | 768 | 3 × 256, so it is k-quant friendly. |
| n_layers | 15 | Lands at about 100M parameters with GQA. |
| n_heads / head_dim | 12 / 64 | Standard. |
| n_kv_heads | 4 (GQA, 3 query heads per KV head) | 3× smaller KV cache. Tested in Phase 6. |
| ffn_dim (SwiGLU) | 2048 | 8/3 × 768, and a multiple of 256. |
| context (max_seq_len) | 512 | Most stories are shorter. Attention is about 10% of FLOPs. |
| rope_theta / norm_eps | 10000 / 1e-5 | Llama defaults. |
| tie_embeddings | true | Tested in Phase 6. |
| bias / dropout | none / 0.0 | Llama-compatible. No dropout in pretraining. |

All inner dimensions of the 100M model (768, 2048, and 256 = 4 KV heads × 64) are multiples of
256, as llama.cpp k-quants (Q4_K_M) require.

## 2. Parameter math (100M, GQA, L = 15)

| Component | Formula | Params |
|---|---|---|
| q_proj | 768 × 768 | 589,824 |
| k_proj, v_proj | 2 × 768 × (4 × 64) | 393,216 |
| o_proj | 768 × 768 | 589,824 |
| SwiGLU (gate, up, down) | 3 × 768 × 2048 | 4,718,592 |
| 2 × RMSNorm | 2 × 768 | 1,536 |
| **Per layer** | | **6,292,992** |
| 15 layers | 15 × 6,292,992 | 94,394,880 |
| Embedding | 8192 × 768 | 6,291,456 |
| Final norm | 768 | 768 |
| **Total, tied** | | **100,687,104** |
| **Total, untied** (+ lm_head 8192 × 768) | | **106,978,560** |

### MHA fallback (used only if Phase 6 rejects GQA): L = 13, n_kv_heads = 12

| Quantity | Params |
|---|---|
| Per layer (4 × 768² + 3 × 768 × 2048 + 2 × 768) | 7,079,424 |
| **Total, tied** | **98,324,736** |
| Total, untied | 104,616,192 |

### Smaller configurations (all d_model 384, n_heads 6, ffn_dim 1024, vocab 8192, tied)

| Config | Shape | Per layer | Params (tied) |
|---|---|---|---|
| Pilot (`configs/pilot_10m.yaml`) | L 6, KV 2 | 1,573,632 | **12,587,904** |
| Ablation proxy, GQA | L 9, KV 2 | 1,573,632 | **17,308,800** |
| Ablation proxy, MHA | L 8, KV 6 | 1,770,240 | **17,308,032** |

The two ablation proxies are matched to within 768 parameters.

General formula, with `h = n_heads × head_dim = d_model` and `kv = n_kv_heads × head_dim`:

```
per_layer = 2·d·d + 2·d·kv + 3·d·ffn + 2·d
total_tied = L·per_layer + vocab·d + d
total_untied = total_tied + vocab·d
```

## 3. KV cache at 512 context, FP16

`2 (K and V) × n_layers × 512 × kv_dim × 2 bytes`:

| Variant | Formula | Bytes |
|---|---|---|
| GQA-15 | 2 × 15 × 512 × 256 × 2 | 7,864,320 (7.9 MB) |
| MHA-13 | 2 × 13 × 512 × 768 × 2 | 20,447,232 (20.4 MB) |

## 4. Module naming (must match HF `LlamaForCausalLM` exactly)

```
model.embed_tokens
model.layers.{i}.input_layernorm
model.layers.{i}.self_attn.q_proj
model.layers.{i}.self_attn.k_proj
model.layers.{i}.self_attn.v_proj
model.layers.{i}.self_attn.o_proj
model.layers.{i}.post_attention_layernorm
model.layers.{i}.mlp.gate_proj
model.layers.{i}.mlp.up_proj
model.layers.{i}.mlp.down_proj
model.norm
lm_head
```

With matching names, HF export is a no-op rename. When embeddings are tied, `lm_head.weight` is
dropped on save (safetensors) and re-tied on load.

## 5. RoPE convention

Use the HF **`rotate_half`** (non-interleaved) convention: the head dimension is split into two
halves, and `rotate_half(x) = cat(-x[..., d/2:], x[..., :d/2])`. Don't use the interleaved
(even/odd pair) form. llama.cpp's converter applies its own Q/K permutation from the HF layout, so
the HF layout is the only one we produce. rope_theta = 10000.

## 6. Tokenizer and special tokens

- Byte-level BPE, vocab 8192, `ByteLevel(add_prefix_space=False, use_regex=True)` with the GPT-2
  regex, and **no normalizer**. llama.cpp compatibility depends on this.
- Special tokens:

| Token | Id |
|---|---|
| `<\|bos\|>` | 0 |
| `<\|eos\|>` | 1 |
| `<\|pad\|>` | 2 (never a training target) |

- Each story is encoded as `[BOS] story [EOS]`. BOS comes from the tokenizer post-processor; the
  data pipeline appends EOS.
- The tokenizer is trained on the **train** split only.

## 7. Numerics on T4 (training)

FP16 autocast + GradScaler (never BF16). RMSNorm and the loss run in FP32, and the residual stream
stays FP32 under autocast. Attention uses `torch.nn.functional.scaled_dot_product_attention` only:
no FlashAttention-2, no custom CUDA or Triton kernels. No QK-norm, because it breaks Llama/llama.cpp
compatibility.
