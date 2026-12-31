# muse-glimmer-asm

Zero-libc x86-64 Linux assembly reference runner and GGUF dissector for `Muse-Glimmer-1.5-30B` (`52` layers, hybrid `SWA=2048` + `Global NoPE` KV-cache; engine supports `18` GGML dtypes, audited GGUF contains `15` dtypes across `731` tensors).

`66,856 B static ELF` · `0 libc / 0 libpthread / 0 .so` · `cos = 0.999932 vs llama.cpp (52 layers)` · `Top-5: 5/5 exact rank match` · `18 supported GGML dtypes (15 in GGUF)` · Companion to [`Grar00t/gemma4-asm`](https://github.com/Grar00t/gemma4-asm)

---

## Live 52-Layer Receipt (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf`, `11.8 GB`)

Running all **52 layers** (`39` Local `SWA=2048 + RoPE NORM` + `13` Global `NoPE`), untied `202,048 × 6,656` LM head, `logit_scale = 1/sqrt(26)`, and `tanh` softcap `20.0` directly from the `mmap`'d GGUF (`66,856 B` static x86-64 ELF):

```bash
./build/mg-run /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf \
  --tokens 1,2,3,4 --layers 52 --threads auto --max-tokens 16 --bench --quiet
```

- **16 greedy autoregressive tokens generated (`cur_pos = 0 -> 4 -> ... -> 19`):**
  ```text
  IDs:  140680, 328, 19669, 200023, 2991, 1657, 328, 3168, 38, 1941, 37939, 392, 3668, 373, 290, 5326
  Text: assistant to=self<|message|>We need to answer: user asks "What is the difference
  ```
- **52-layer logits parity vs `llama.cpp` (`2f90a7aab`, `ngl=99`, `202,048` FP32 logits on `[1, 2, 3, 4]`):**
  - `cosine_similarity = 0.999931725627`
  - `rmse = 1.801249e-01` · `rmse/rms = 1.912419e-02` · `max_abs = 6.274652e-01`
  - **`top-1` match:** `140680 == 140680` (`assistant`)
  - **`top-5` overlap:** **`5/5` in exact rank order** (`140680` `assistant`, `198` `\n`, `368` `\n\n`, `200022` `<|start|>`, `1149` `]\n`)
- **Measured `--bench` telemetry (`12` raw `sys_clone`/`sys_futex` threads):**
  ```text
  BENCH binary_bytes=66856 mmap_bytes=11805729024 peak_rss_kb=8906816 threads=12 prefill_tokens=4 prefill_ms=15112 decode_tokens=15 decode_ms=214234 decode_tok_per_sec=0.07
  ```

## Same-Host Benchmark Comparison (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf`, `10.98 GiB`)

Measured on the exact same Linux x86-64 host (`12` CPU threads, `16 GB` RAM, NVIDIA RTX 3060 `12 GB` `sm_86`):

| Engine | Backend / Precision | Binary Surface | Prefill | Decode | Role |
| --- | --- | --- | ---: | ---: | --- |
| **`build/mg-run`** | CPU 12T, FP32 act/KV (scalar dequant -> AVX2/FMA) | `66,856 B` static ELF (`0 .so`, zero libc) | `15.11 s` (`pp4`, `0.26 tok/s`) | `0.07 tok/s` (`14.28 s/tok`, `8.49 GiB` RSS) | Zero-libc audit & FP32 reference |
| **`llama.cpp`** (`2f90a7aab`) | CPU 12T (`-ngl 0`), fused `Q8_K` SIMD matmul | Shared C++ stack | `2.43 tok/s` (`pp4`) | `1.82 tok/s` (`tg15`) | CPU baseline |
| **`llama.cpp`** (`2f90a7aab`) | RTX 3060 12GB (`-ngl 99`, `sm_86`, CUDA FA `q4_1`) | `~113 MB` CUDA libs | `656.79 tok/s` (`pp512`) | `23.47 tok/s` (`tg128`) | GPU baseline |

**Bottleneck & dtype scope:** `build/mg-run` is **scalar dequant-bound** — every weight row is dequantized to FP32 on the fly before AVX2/FMA accumulation with FP32 activations/KV, producing `0.07 tok/s` decode vs `1.82 tok/s` on `llama.cpp` CPU (`Q8_K` SIMD dot kernels) and `23.47 tok/s` on `llama.cpp` RTX 3060 (CUDA FlashAttention). Engine capability is **18 GGML dtypes** (`asm/common/dequant_lib.s`); the audited `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf` file contains **15 dtypes** across `731` tensors (`BF16`, `F32`, `Q8_0`, `Q4_K`, `Q3_K`, `Q2_K`, `Q2_0`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`; `F16`, `Q6_K`, `IQ4_NL` are absent from the file).

---

## Repository Map

```text
muse-glimmer-asm/
├── asm/
│   ├── common/
│   │   ├── fp16.s                 # Exact IEEE-754 binary16 -> binary32 (subnormals, +-0, inf, qNaN)
│   │   └── dequant_lib.s          # Thread-safe 18-dtype GGML row dequantizer (0 writable globals)
│   ├── kernels/
│   │   ├── q2_0.s                 # Streaming Q2_0 static ELF (9,016 B)
│   │   ├── iq2_s.s                # Streaming IQ2_S static ELF (17,384 B)
│   │   ├── iq2_xs.s               # Streaming IQ2_XS static ELF (13,456 B)
│   │   └── iq3_s.s                # Streaming IQ3_S static ELF (11,176 B)
│   └── models/
│       └── muse_glimmer/
│           ├── layer_run.s        # Single-layer stage dissector (--layer 0..51 --stage ..., 59,240 B)
│           └── run.s              # Full 52-layer runner + hybrid SWA/NoPE KV + untied head (66,856 B)
├── docs/
│   ├── ATLAS.md                   # Architecture & GGML quantization reference
│   ├── EQUATIONS.md               # Verified bit-layout & math equations
│   └── ADDING_A_MODEL.md          # 5-step checklist for adding an architecture in x86-64 asm
├── tools/
│   ├── gen_iq_tables.py           # Extracts verified GGML_TABLE_BEGIN tables from llama.cpp
│   └── mg_dissect.py              # Byte-level GGUF dissector + llama.cpp source-code auditor
├── tests/                         # Bit-exact NumPy + libggml-base.so + fp64 L0/L3/52L-runner gates
├── AUTOPSY.md                     # Forensic comparison: Muse-Glimmer vs Muse-Spark vs Gemma 4
└── Makefile                       # Reproducible static builds, xray, autopsy, atlas
```

## Quickstart & Verification

```bash
# 1. Build all 6 zero-libc static ELFs, verify bit-for-bit reproducibility (sha256) & ldd,
#    run libggml-base.so bit-exact parity + fp64 L0/L3/run verification + dissector self-test
make clean && make verify

# 2. Inspect ELF program headers & AVX2/FMA disassembly
make xray

# 3. Source-code architectural autopsy against local llama.cpp (Muse-Glimmer vs Muse-Spark vs Gemma 4)
make autopsy

# 4. Run against a real Muse-Glimmer-1.5 GGUF (hardware parity + GGUF census)
MUSE_GGUF=/path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf make verify
python3 tools/mg_dissect.py /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf --llama-cpp-audit --json-out build/muse_receipt.json
```

## Verified Build Receipts (`make clean && make verify`)

| Binary | Scope | Bytes | `ldd` | Reproducible `sha256` | Verification |
| --- | --- | ---: | --- | --- | --- |
| `build/mg-run` | Full 52-layer runner (hybrid SWA/NoPE KV, MT pool, untied head, `--bench`) | `66,856` | `not a dynamic executable` | `46ea944bd318f3018f1c6acba36aa27a7a398785d36aaf872136766a1ea9caf1` | fp64 `cos=1.000000000000` (`2.85e-08`), `t1==t4` bit-exact; live 52L `cos=0.999932` vs `llama.cpp` |
| `build/mg-layer0` | Layer `0..51` stage dissector (`L0` RoPE NORM + `L3` NoPE, 18 GGML dtypes) | `59,240` | `not a dynamic executable` | `a2a877d7010212dfd42203711835612e8672a1aac8401f4772464d9939730327` | fp64 `cos=1.000000000000` (`L0` `4.326e-07`, `L3 NoPE` `4.375e-07`) |
| `build/mg-q2-dequant` | `Q2_0` (`42`, `18 B -> 64 f32`) | `9,016` | `not a dynamic executable` | `78d50be1e129d26a5745511f3b4fb01cd3fb77f79c9969af711bdba5d95e8a56` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq2s-dequant` | `IQ2_S` (`22`, `82 B -> 256 f32`) | `17,384` | `not a dynamic executable` | `22228df60fff25e628ae734b463e71c6a0faf8112612300e8889330edf3fc449` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq2xs-dequant` | `IQ2_XS` (`17`, `74 B -> 256 f32`) | `13,456` | `not a dynamic executable` | `e68c5f7af40959beac5e9a989ce4e6345fe7739d7068a2fb75ae8178994f1ab7` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq3s-dequant` | `IQ3_S` (`21`, `110 B -> 256 f32`) | `11,176` | `not a dynamic executable` | `5e5af801f674e2ec7867e2367a0f1adc72f82ffeb55f70937abe717db169e1ed` | NumPy + `libggml-base.so` bit-exact |
