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
| **Global Pos Encoding** | **NoPE** on global layers (`rope_pattern = is_swa_impl`, `L14`); local RoPE `theta=500k` using **`LLAMA_ROPE_TYPE_NORM`** consecutive pairs `(2j, 2j+1)` (`llama-model.cpp:3502`) | **NoPE** on global layers (`L18`), **`LLAMA_ROPE_TYPE_NORM`** (`llama-model.cpp:3504`) | **Proportional RoPE** (`rope_freqs`, `theta=1e6`, `j<64`, `L103`) on full; `theta=1e4` on sliding; **`LLAMA_ROPE_TYPE_NEOX`** half-split pairs `(j, j+hd/2)` |
| **Post-Norm Epsilon** | Separate `post_norm_eps = 1e-8f` (`L64`) for `attn_post_norm` & `ffn_post_norm` | Separate `hparams.f_post_norm_eps` (`L5`) + `alpha/beta` norm-preserving residual | Uniform `f_norm_rms_eps = 1e-6f` |
| **FFN** | Dense **SwiGLU** (`LLM_FFN_SILU`, `L151`), `hidden=6656`, `inter=19968` | Latent-space MoE **SwiGLU** (`LLM_FFN_SILU`, `L185`) | Dense **GeGLU** (`LLM_FFN_GELU`, `L390`), `hidden=5376`, `inter=21504` |
| **LM Head & Logits** | **Untied** `output.weight` (`L27`) × `logit_scale` (`1/sqrt(26)`) + `tanh` softcap `20.0` (`L174-180`) | **Untied** `output.weight` × `logit_scale` + `tanh` softcap (`L213-220`) | **Tied** `tok_embd` (`L62`), no `logit_scale`, `tanh` softcap `30.0`, per-layer `layer_scalar` (`L99`) |

## Seven Implementation Details Verified in Weights & Quantized Blocks

1. **Embedding Norm vs Scaling**: Unlike Gemma 4 (`* sqrt(H)`), Muse-Glimmer applies a **weightless RMSNorm** directly to `token_embd` before Layer 0 (`muse-glimmer.cpp:70`). Omitting it breaks every layer's activation scale.
2. **Attention Output Gate Uses Pre-Attention Normed Input**: `wqkv_gate` (`blk.i.attn_gate.weight`) projects the **pre-attention normed hidden state `attn_inp`**, applies `sigmoid`, and multiplies SDPA output **before** `wo` (`o_proj`), **not** after `o_proj`.
3. **Dual RMSNorm Epsilons**: Pre-norms use `f_norm_rms_eps`, while `attn_post_norm` and `ffn_post_norm` hardcode `post_norm_eps = 1e-8f` (`muse-glimmer.cpp:64`).
4. **Conversion-Time Synthesized `attn_q_norm` & `+1` Norm Folding**: Pre/post-attention and FFN norms fold `weight + 1` at GGUF conversion time; `attn_q_norm` absorbs `qk_scale_factor` while `attn_k_norm` is materialized as ones.
5. **IQ2_XS Sign Indirection (`ksigns_iq2xs`)**: In `block_iq2_xs` (74 B), the top 7 bits of each `uint16_t qs` entry (`qs >> 9`) are **not** raw bitmasks — they index the 128-byte parity table `ksigns_iq2xs[0..127]`.
6. **IQ3_S Grid Width & Scale Formula**: `iq3s_grid` has **512** `uint32_t` entries (4 bytes per entry, two lookups `grid1`/`grid2` per 8 outputs), and its sub-block scale is `d * (1 + 2 * nibble)` — completely different from `IQ2_S`/`IQ2_XS` (`d * (0.5 + nibble) * 0.25`).
7. **RoPE Pairing Divergence (`NORM` vs `NEOX`)**: `Muse-Glimmer` (`llama-model.cpp:3502`) uses **`LLAMA_ROPE_TYPE_NORM`** (consecutive pairs `(2j, 2j+1)`), whereas `Gemma 4` uses **`LLAMA_ROPE_TYPE_NEOX`** (half-split pairs `(j, j + hd/2)`). Reusing Gemma 4's `rotate_half` silently corrupts every local attention layer.

## Pure-Assembly 52-Layer Verification & Live `llama.cpp` Parity (`build/mg-run`, `67,032 B`)

`asm/models/muse_glimmer/run.s` + `asm/common/dequant_lib.s` runs all **52 layers** (`39` local `SWA=2048 + RoPE NORM`, `13` global `NoPE`), `output_norm`, untied `output.weight` (`202,048 × 6,656`), `logit_scale = 1/sqrt(26)`, and `tanh` softcap `20.0` (engine capability: **18 GGML dtypes**; audited `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf` tensor census: **15 dtypes** across `731` tensors):

1. **Synthetic 4-Layer (`L0..L2` Local + `L3` Global NoPE) fp64 Gate (`tests/verify_run_fp64.py`):**
   - 1-token prefill: `cos=1.000000000000`, `rmse/rms=2.853e-08`, `max_abs=1.102e-06`
   - 3-step KV-cached autoregressive decode (`cur_pos = 0 -> 2 -> 3 -> 4`): `cos=1.000000000000`, `rmse/rms=3.586e-08`, `--threads 1 == --threads 4` **bit-exact**
2. **SWA-2048 Ring-Buffer Wrap & Eviction Gate (`tests/test_swa_wrap.py`):**
   - Links actual `build/muse_run.o` (`kv_write_rows` + `attention_gqa16`) and runs `2,060` autoregressive steps (`cur_pos = 0..2059`) crossing `SWA_WIN = 2048` with a 64-float scores redzone (`redzone=CLEAN`).
   - Exact fp64 parity: `SWA_worst_rel = 1.738e-06`, `Global_worst_rel = 1.557e-06`; planted canary spikes at `pos 0..11` are fully evicted at `pos=2059` in Local SWA (`mean=+0.0004`) and preserved in Global NoPE (`mean=-24.8364`).
3. **Fused AVX2/FMA Dequant-Dot Gate (`tests/verify_fused_dot.py`):**
   - Verifies `fused_dot_row` across `IQ2_S` (`3.05e-07`), `IQ2_XS` (`4.21e-07`), `IQ3_XXS` (`2.48e-07`), and `IQ3_S` (`2.79e-07`) against `fp64` oracle at `H=6656`.
4. **Live 52-Layer Parity on `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf` (`tokens=[1, 2, 3, 4]`, `202,048` logits):**
   - vs clean CPU `llama.cpp` (`-ngl 0`, `type_k=F32`, `type_v=F32`, `FA=OFF`, `Q8_K` activations): `cosine_similarity = 0.999812362299`, `rmse/rms = 2.470e-02`, `top-5 = 5/5` exact rank order, `top-20 = 20/20`, and **`16/16` exact greedy tokens** (`140680, 328, 19669, 200023, 2991, 1657, 328, 3168, 38, 1941, 37939, 392, 3668, 373, 290, 5326`).
   - vs CUDA `llama.cpp` (`-ngl 99`, `Q8_1` activations): `cosine_similarity = 0.999931725627`, `rmse/rms = 1.912e-02`, `top-5 = 5/5` exact rank order.
   - Speedup (`--bench`, 12 threads): fused AVX2/FMA decode reaches **`0.31 tok/s`** (`3.225 s/tok`, `4.43×` over scalar `0.07 tok/s`, `peak_rss_kb=8904780`) at `67,032 B` (`+176 B`).
5. **Vision Perception Encoder Dissection (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, `tools/mg_dissect.py`):**
   - `ViT-G/14` (`50` layers, `810` tensors, `1,921,845,760` params, `Q8_0` 303 + `F32` 507, `0` alignment gaps, `0` NaN/Inf).
   - Temporal 2-frame patch conv (`v.patch_embd.weight` `W0` + `v.patch_embd.weight.1` `W1`, `[14, 14, 3, 1536] F32`): static image kernel `W_sum = W0 + W1` (`rms=0.050346`, `L2=47.8460`) vs motion kernel `W_diff = W0 - W1` (`rms=0.006116`, `L2=5.8122`, top motion filter `#1209` with `cos(W0,W1)=-0.8617`).

## Pure-Assembly Layer 0 (Local RoPE) & Layer 3 (Global NoPE) Verification (`build/mg-layer0`, `59,240 B` Static ELF)

`asm/models/muse_glimmer/layer_run.s` + `asm/common/dequant_lib.s` executes embeddings + any layer `0..51` directly from an `mmap`'d GGUF v3 file across 18 GGML quant formats, automatically applying `LLAMA_ROPE_TYPE_NORM` on local layers and **NoPE** on global layers (`layer % 4 == 3`). Observed `tests/verify_layer0_fp64.py` (`T=4`, `H=6656`, `32Q/2KV`, `FF=19968`) vs `float64` reference:

| Layer & Stage | Cosine Similarity | `rmse / rms` | `max_abs` |
| --- | ---: | ---: | ---: |
| `L0 embd` (weightless `embd_norm`) | `1.000000000000` | `3.381e-07` | `6.272e-07` |
| `L0 q` (`QK-norm` + `RoPE NORM`) | `1.000000000000` | `2.465e-07` | `1.282e-06` |
| `L0 attn_out` (`16:1 GQA` SDPA) | `1.000000000000` | `4.417e-07` | `2.122e-05` |
| `L0 attn_gated` (`sigmoid(attn_gate)`) | `1.000000000000` | `4.787e-07` | `1.599e-05` |
| `L0 ffn_inp` (`o_proj` + `post_norm(1e-8)`) | `1.000000000000` | `3.859e-07` | `2.954e-06` |
| `L0 l_out` (`SwiGLU` + `post_norm(1e-8)`) | `1.000000000000` | `4.326e-07` | `3.614e-06` |
| `L3 NoPE q` (`QK-norm`, RoPE skipped) | `1.000000000000` | `2.442e-07` | `1.282e-06` |
| `L3 NoPE l_out` (full global layer) | `1.000000000000` | `4.375e-07` | `3.106e-06` |

## Reproducing the Audit & Dissecting Your GGUF

```bash
# 1. Zero-download source-code autopsy against local llama.cpp
make autopsy

# 2. Build & verify all 6 zero-libc x86-64 static ELFs (bit-exact vs NumPy + libggml-base.so + fp64 gates)
make clean && make verify
make xray

# 3. Full byte-by-byte GGUF dissection on a real Muse-Glimmer GGUF file
python3 tools/mg_dissect.py /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf --json-out build/muse_receipt.json

# 4. Run real-tensor hardware parity inside make verify
MUSE_GGUF=/path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf make verify
```
