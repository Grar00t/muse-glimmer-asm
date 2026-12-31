# Pure-Assembly LLM Architecture Reference (`x86-64` Linux, Zero-Libc)

Source-verified transformer forward-pass specifications and GGML quantization bit-layouts implemented in x86-64 assembly (`as` + `ld`, raw Linux syscalls, zero `libc`).

Every entry is verified against `llama.cpp` (`rev 2f90a7aab`) and/or `float64` numerical references (`cos = 1.000000000000`).

---

## 1. Architecture Comparison Matrix

| Property | `Muse-Glimmer-1.5-30B` | `Muse-Spark-816B-A42B` | `Gemma 4 31B` |
| --- | --- | --- | --- |
| **Assembly Status** | 52-layer runner (`build/mg-run`, `66,856 B`, live `cos=0.999932`, `Top-5 5/5` vs `llama.cpp`; scalar dequant-bound `0.07 tok/s` vs `1.82 tok/s` CPU / `23.47 tok/s` RTX 3060) + Layer `0..51` dissector (`build/mg-layer0`); **18** engine dtypes (**15** in audited GGUF) | Verified from `muse-spark.cpp` | 60-layer inference + UTF-8 tokenizer/REPL (`gemma4-asm`) |
| **Lineage / Reference** | Meta Muse Dense (`src/models/muse-glimmer.cpp`) | Meta Muse Latent-MoE (`src/models/muse-spark.cpp`) | Google Gemma 4 Dense (`src/models/gemma4.cpp`) |
| **Tokenizer** | `l4_202k` (`202,048` BPE, `gpt-4o` regex, `<\|start\|>`, `<\|message\|>`, `<\|eot\|>`) | `l4_202k` (`202,048` BPE) | `262,144` SentencePiece (`<bos>=2`, `<\|turn>=105`, `<\|channel>=100`) |
| **Embedding Input** | Weightless RMSNorm (`embd_norm`) | Weightless RMSNorm (`embd_norm`) | Scalar multiply `sqrt(5376) = 73.3212` (no RMSNorm) |
| **Layers & Cadence** | `52` layers (`3:1` Local/Global `[L,L,L,G]*13`), SWA=`2,048` | `62` layers (interleaved SWA/Global) | `60` layers (`5:1` Sliding/Full), SWA=`1,024` |
| **Hidden / FFN Dim** | `H=6656`, `FF=19968` (**SwiGLU**, SiLU) | Latent MoE (`moe_latent_size`, **SwiGLU**) | `H=5376`, `FF=21504` (**GeGLU**, `gelu_pytorch_tanh`) |
| **Attention Heads** | `32Q / 2KV` (`16:1` GQA), `hd=128`, `scale=1/sqrt(128)` | GQA, `scale=1/sqrt(hd)` + per-head `attn_o_norm` | Sliding `32Q/16KV hd=256`; Full `32Q/4KV hd=512`, `k=v`, `scale=1.0` |
| **QK / V Norms** | Synthesized `attn_q_norm` (`qk_scale_factor`), `attn_k_norm=ones`, raw `V` | Synthesized `attn_q_norm`, `attn_k_norm=ones` | Learned `q_norm`/`k_norm` + **weightless RMSNorm on `V`** |
| **Attention Output Gate** | `att *= sigmoid(attn_gate @ attn_inp)` before `o_proj` | Same `sigmoid(attn_gate @ attn_inp)` | None |
| **Positional Encoding** | Local: **`LLAMA_ROPE_TYPE_NORM`** `(2j, 2j+1)`, `theta=500k`; Global: **NoPE** | Local: **`LLAMA_ROPE_TYPE_NORM`**; Global: **NoPE** | Sliding: `theta=10k`; Full: **Proportional RoPE** `theta=1e6` (`j<64`), **`NEOX`** `(j, j+hd/2)` |
| **Post-Norm & Residual** | Separate `post_norm_eps = 1e-8f` | Separate `f_post_norm_eps` + learned `alpha`/`beta` residual | Uniform `f_norm_rms_eps = 1e-6f` + per-layer `layer_scalar` |
| **LM Head & Logits** | Untied `output.weight` × `logit_scale (1/sqrt(26))` + `tanh` softcap `20.0` | Untied `output.weight` × `logit_scale` + `tanh` softcap | Tied `tok_embd`, no `logit_scale`, `tanh` softcap `30.0` |

---

## 2. GGML Quantization Kernel Catalog (`asm/common/dequant_lib.s` & `asm/kernels/`)

- **Engine capability:** `18` GGML dtypes implemented in `asm/common/dequant_lib.s`.
- **Audited GGUF census (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf`, `731` tensors):** `15` dtypes (`F16`, `Q6_K`, `IQ4_NL` are implemented in the engine but do not appear in this GGUF).

| GGML Type | Raw ID | Elements / Block | Bytes / Block | Nominal bpw | Standalone ELF | `dequant_lib.s` | Lookup Table (`ggml-common.h`) |
| --- | ---: | ---: | ---: | ---: | --- | :---: | --- |
| `F32` | `0` | `1` | `4` | `32.000` | — | Yes | — |
| `F16` | `1` | `1` | `2` | `16.000` | `asm/common/fp16.s` | Yes | IEEE-754 exact (subnormals, `±0`, `±inf`, `qNaN`) |
| `BF16` | `30` | `1` | `2` | `16.000` | — | Yes | `shl 16` |
| `Q8_0` | `8` | `32` | `34` | `8.500` | — | Yes | — |
| `Q6_K` | `14` | `256` | `210` | `6.562` | — | Yes | — |
| `Q4_K` | `12` | `256` | `144` | `4.500` | — | Yes | `get_scale_min_k4` |
| `IQ4_NL` | `20` | `32` | `18` | `4.500` | — | Yes | `kvalues_iq4nl[16]` |
| `IQ4_XS` | `23` | `256` | `136` | `4.250` | — | Yes | `kvalues_iq4nl[16]` |
| `IQ3_S` | `21` | `256` | `110` | `3.438` | `build/mg-iq3s-dequant` | Yes | `iq3s_grid[512]` (`u32`) + `kmask_iq2xs[8]` |
| `IQ2_S` | `22` | `256` | `82` | `2.562` | `build/mg-iq2s-dequant` | Yes | `iq2s_grid[1024]` (`u64`) + `kmask_iq2xs[8]` |
| `IQ2_XS` | `17` | `256` | `74` | `2.312` | `build/mg-iq2xs-dequant` | Yes | `iq2xs_grid[512]` (`u64`) + `ksigns_iq2xs[128]` + `kmask_iq2xs[8]` |
| `Q2_0` | `42` | `64` | `18` | `2.250` | `build/mg-q2-dequant` | Yes | `{-1, 0, +1, +2}` |
| `Q2_K` | `10` | `256` | `84` | `2.625` | — | Yes | 4-bit scales/mins |
| `Q3_K` | `11` | `256` | `110` | `3.438` | — | Yes | 6-bit scales + `hmask` |
| `IQ3_XXS` | `18` | `256` | `98` | `3.062` | — | Yes | `iq3xxs_grid[256]` (`u32`) + `ksigns_iq2xs[128]` |
| `IQ2_XXS` | `16` | `256` | `66` | `2.062` | — | Yes | `iq2xxs_grid[256]` (`u64`) + `ksigns_iq2xs[128]` |
| `IQ1_S` | `19` | `256` | `50` | `1.562` | — | Yes | `iq1s_grid[2048]` (`u64`) + `IQ1S_DELTA` |
| `IQ1_M` | `29` | `256` | `56` | `1.750` | — | Yes | `iq1s_grid[2048]` (`u64`) + 3-bit sub-block scales |

---

## 3. Repository Layout (Extensible Multi-Model Structure)

```text
asm/
├── common/                 # Shared zero-libc primitives (fp16.s, dequant_lib.s)
├── kernels/                # Minimal streaming single-dtype static ELFs (q2_0, iq2_s, iq2_xs, iq3_s)
└── models/
    └── muse_glimmer/       # layer_run.s (Layer 0..51 dissector) and run.s (52-layer runner)
docs/
├── ATLAS.md                # Architecture & quantization reference
├── EQUATIONS.md            # Bit-level formulas & block struct offsets
└── ADDING_A_MODEL.md       # 5-step checklist to add an architecture in assembly
tools/
├── gen_iq_tables.py        # Extracts GGML_TABLE_BEGIN lookup tables from llama.cpp/ggml
└── mg_dissect.py           # Byte-level GGUF dissector + llama.cpp source-code auditor
tests/
├── _common.py              # Shared libggml-base.so ctypes oracle + GGUF reader
├── verify_*.py             # Bit-exact kernel tests + fp64 Layer 0 & Layer 3 NoPE precision gates
└── test_dissect.py         # GGUF & llama.cpp audit self-test
```
