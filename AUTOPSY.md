# Architectural Autopsy: `Muse-Glimmer-1.5-30B` vs `Muse-Spark-816B-A42B` vs `Gemma 4 31B`

Every claim below was extracted directly from `llama.cpp` revision `2f90a7aab` (`src/models/muse-glimmer.cpp`, `src/models/muse-spark.cpp`, `src/models/gemma4.cpp`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`, `convert_hf_to_gguf_update.py`) using `tools/mg_dissect.py --llama-cpp-audit` and verified bit-exact against `libggml-base.so`.

## Verdict: Is `Muse-Glimmer-1.5-30B` Distilled from `Gemma 4 31B`?

**No — structurally it is a Meta Muse-family dense model (direct dense sibling of `Muse-Spark-Open-816B-A42B`), not a Gemma 4 distillation.**

Both models sit in the ~30B dense hybrid-SWA design class and share two convergent tricks (pre/post-RMSNorm with `+1` weight folding, and final logit `tanh` softcapping — explicitly annotated in `muse-glimmer.cpp:176` as `// Final logit tanh softcap (from gemma3.cpp)`). Everywhere else in the forward pass, tensor layout, and tokenizer, `Muse-Glimmer-1.5-30B` matches `Muse-Spark` and diverges fundamentally from `Gemma 4 31B`.

## Side-by-Side Source-Code Comparison (`llama.cpp` rev `2f90a7aab`)

| Dimension | `Muse-Glimmer-1.5-30B` (`muse-glimmer.cpp`) | `Muse-Spark-816B-A42B` (`muse-spark.cpp`) | `Gemma 4 31B` (`gemma4.cpp`) |
| --- | --- | --- | --- |
| **Tokenizer** | `l4_202k` (`202,048` BPE, `gpt-4o` regex, `<\|start\|>`, `<\|message\|>`, `<\|eot\|>`) | Same `l4_202k` (`convert_hf_to_gguf_update.py:199`) | `262,144` SentencePiece (`<bos>=2`, `<\|turn>=105`, `<\|channel>=100`) |
| **Embedding Transform** | Weightless RMSNorm: `build_norm(tok_embd, nullptr, ...)` (`L70-71`) | Same weightless RMSNorm (`L88-89`) | Scalar multiply `tok_embd * sqrt(5376)` (`L209`), **no** RMSNorm |
| **Layers & SWA Cadence** | `52` layers (`L17`), `3:1` Local/Global `[L,L,L,G]*13` (`load_swa_pattern(ml, 4)`, `L13`), SWA `2,048` | `62` layers (`L21`), interleaved SWA/Global | `60` layers (`L39`), `5:1` Sliding/Full, SWA `1,024` |
| **Attention Geometry** | `32` Q / `2` KV (`16:1` GQA), `hd=128`, `kq_scale = 1/sqrt(128)` (`L77`) | `kq_scale = 1/sqrt(head_dim)` (`L95`) | Sliding: `32Q/16KV` `hd=256`; Full: `32Q/4KV` `hd=512`, `k=v` (`L324`), `scale=1.0` (`L12`) |
| **QK / V Norms** | Synthesized `attn_q_norm` absorbs `qk_scale_factor`; `attn_k_norm` = ones (`L95-99`); raw `V` | Same `attn_q_norm` metap scale + identity `attn_k_norm` (`L112-115`) | Learned `q_norm` / `k_norm` + **weightless RMSNorm on `V`** (`L333`) |
| **Attention Output Gate** | `cur = cur * sigmoid(wqkv_gate @ attn_inp)` before `o_proj` (`L45, L122-127`, AFMoE-style) | Same `wqkv_gate` + `ggml_sigmoid` (`L51, L143-148`) + per-head `attn_o_norm` | **None** |
| **Global Pos Encoding** | **NoPE** on global layers (`rope_pattern = is_swa_impl`, `L14`); RoPE `theta=500k` on local only | **NoPE** on global layers (`L18`) | **Proportional RoPE** (`rope_freqs`, `theta=1e6`, `j<64`, `L103`) on full; `theta=1e4` on sliding |
| **Post-Norm Epsilon** | Separate `post_norm_eps = 1e-8f` (`L64`) for `attn_post_norm` & `ffn_post_norm` | Separate `hparams.f_post_norm_eps` (`L5`) + `alpha/beta` norm-preserving residual | Uniform `f_norm_rms_eps = 1e-6f` |
| **FFN** | Dense **SwiGLU** (`LLM_FFN_SILU`, `L151`), `hidden=6656`, `inter=19968` | Latent-space MoE **SwiGLU** (`LLM_FFN_SILU`, `L185`) | Dense **GeGLU** (`LLM_FFN_GELU`, `L390`), `hidden=5376`, `inter=21504` |
| **LM Head & Logits** | **Untied** `output.weight` (`L27`) × `logit_scale` (`1/sqrt(26)`) + `tanh` softcap `20.0` (`L174-180`) | **Untied** `output.weight` × `logit_scale` + `tanh` softcap (`L213-220`) | **Tied** `tok_embd` (`L62`), no `logit_scale`, `tanh` softcap `30.0`, per-layer `layer_scalar` (`L99`) |

## Six Traps Hidden in `Muse-Glimmer-1.5` Weights & Quantized Blocks

1. **Embedding Norm vs Scaling**: Unlike Gemma 4 (`* sqrt(H)`), Muse-Glimmer applies a **weightless RMSNorm** directly to `token_embd` before Layer 0 (`muse-glimmer.cpp:70`). Omitting it breaks every layer's activation scale.
2. **Attention Output Gate Uses Pre-Attention Normed Input**: `wqkv_gate` (`blk.i.attn_gate.weight`) projects the **pre-attention normed hidden state `attn_inp`**, applies `sigmoid`, and multiplies SDPA output **before** `wo` (`o_proj`), **not** after `o_proj`.
3. **Dual RMSNorm Epsilons**: Pre-norms use `f_norm_rms_eps`, while `attn_post_norm` and `ffn_post_norm` hardcode `post_norm_eps = 1e-8f` (`muse-glimmer.cpp:64`).
4. **Conversion-Time Synthesized `attn_q_norm` & `+1` Norm Folding**: Pre/post-attention and FFN norms fold `weight + 1` at GGUF conversion time; `attn_q_norm` absorbs `qk_scale_factor` while `attn_k_norm` is materialized as ones.
5. **IQ2_XS Sign Indirection (`ksigns_iq2xs`)**: In `block_iq2_xs` (74 B), the top 7 bits of each `uint16_t qs` entry (`qs >> 9`) are **not** raw bitmasks — they index the 128-byte parity table `ksigns_iq2xs[0..127]`.
6. **IQ3_S Grid Width & Scale Formula**: `iq3s_grid` has **512** `uint32_t` entries (4 bytes per entry, two lookups `grid1`/`grid2` per 8 outputs), and its sub-block scale is `d * (1 + 2 * nibble)` — completely different from `IQ2_S`/`IQ2_XS` (`d * (0.5 + nibble) * 0.25`).

## Reproducing the Audit & Dissecting Your GGUF

```bash
# 1. Zero-download source-code autopsy against local llama.cpp
make autopsy

# 2. Build & verify all 4 zero-libc x86-64 static ELF dequantizers (bit-exact vs NumPy + libggml-base.so)
make clean && make verify
make xray

# 3. Full byte-by-byte GGUF dissection on a real Muse-Glimmer GGUF file
python3 tools/mg_dissect.py /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf --json-out build/muse_receipt.json

# 4. Run real-tensor hardware parity inside make verify
MUSE_GGUF=/path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf make verify
```
