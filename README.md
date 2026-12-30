# muse-glimmer-asm

Zero-libc x86-64 Linux assembly LLM architecture & quantization encyclopedia — starting with a full **Muse-Glimmer-1.5-30B** Layer `0..51` GGUF runner (`Local RoPE NORM` + `Global NoPE`), **12 GGML quantization decoders**, and a source-verified forensic autopsy against **Muse-Spark-816B-A42B** and **Gemma 4 31B**.

## Repository Map (Multi-Model Assembly Atlas)

```text
muse-glimmer-asm/
├── asm/
│   ├── common/
│   │   ├── fp16.s                 # Exact IEEE-754 binary16 -> binary32 (subnormals, +-0, inf, qNaN)
│   │   └── dequant_lib.s          # Unified 12-dtype GGML row dequantizer
│   ├── kernels/
│   │   ├── q2_0.s                 # Streaming Q2_0 static ELF (mg-q2-dequant)
│   │   ├── iq2_s.s                # Streaming IQ2_S static ELF (mg-iq2s-dequant)
│   │   ├── iq2_xs.s               # Streaming IQ2_XS static ELF (mg-iq2xs-dequant)
│   │   └── iq3_s.s                # Streaming IQ3_S static ELF (mg-iq3s-dequant)
│   └── models/
│       └── muse_glimmer/
│           └── layer_run.s        # Muse-Glimmer-1.5-30B Layer 0..51 GGUF runner (mg-layer0)
├── docs/
│   ├── ATLAS.md                   # Pure-Assembly LLM Architecture & Quantization Encyclopedia
│   ├── EQUATIONS.md               # Verified bit-layout & math equations
│   └── ADDING_A_MODEL.md          # 5-step blueprint for adding new LLM architectures in x86-64 asm
├── tools/
│   ├── gen_iq_tables.py           # Extracts verified GGML_TABLE_BEGIN tables from llama.cpp
│   └── mg_dissect.py              # Byte-level GGUF dissector + llama.cpp source-code auditor
├── tests/                         # Bit-exact NumPy + libggml-base.so + fp64 Layer 0 / Layer 3 NoPE gates
├── AUTOPSY.md                     # Muse-Glimmer vs Muse-Spark vs Gemma 4 forensic autopsy
└── Makefile                       # Reproducible static builds, xray, autopsy, atlas
```

## Quickstart

```bash
# Build all 5 zero-libc static ELFs, check bit-for-bit reproducibility (sha256) & ldd,
# verify Q2_0/IQ2_S/IQ2_XS/IQ3_S against NumPy + libggml-base.so, and verify L0 (RoPE) + L3 (NoPE) vs fp64
make clean && make verify

# Inspect ELF segments & AVX2/FMA disassembly
make xray

# Run source-code architectural autopsy against local llama.cpp
make autopsy

# Print the pure-assembly LLM Architecture Atlas
make atlas
```

## Run Directly on a Real `Muse-Glimmer-1.5` GGUF (Zero Python at Runtime)

```bash
# 1. Verify all 4 assembly kernels on real GGUF tensors + synthetic edge blocks
MUSE_GGUF=/path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf make verify

# 2. Run pure-assembly Layer 0 (Local SWA + LLAMA_ROPE_TYPE_NORM) directly from GGUF
./build/mg-layer0 /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf --layer 0 --tokens 1,2,3,4 --out build/l0.f32

# 3. Run pure-assembly Layer 3 (Global NoPE) or inspect any intermediate stage (--stage)
./build/mg-layer0 /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf --layer 3 --tokens 1,2,3,4 --stage attn_gated --out build/l3_gated.f32

# 4. Byte-level GGUF census (dtypes, params, bpw, alignment gaps, norm & qk_scale audit) + JSON receipt
python3 tools/mg_dissect.py /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf --llama-cpp-audit --json-out build/muse_receipt.json
```

## Verified Build Receipts (`make verify`)

| Binary | Scope | Bytes | `ldd` | Reproducible `sha256` | Parity |
| --- | --- | ---: | --- | --- | --- |
| `build/mg-layer0` | Layer `0..51` GGUF runner (`L0` RoPE NORM + `L3` NoPE, 12 GGML dtypes) | `39,632` | `not a dynamic executable` | `7c7b248819b1e75d798a0ac4c3400976ffd561d000ac465caad09f339e30a29c` | fp64 `cos=1.000000000000` (`L0` `4.326e-07`, `L3 NoPE` `4.375e-07`) |
| `build/mg-q2-dequant` | `Q2_0` (`42`, `18 B -> 64 f32`) | `9,016` | `not a dynamic executable` | `78d50be1e129d26a5745511f3b4fb01cd3fb77f79c9969af711bdba5d95e8a56` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq2s-dequant` | `IQ2_S` (`22`, `82 B -> 256 f32`) | `17,384` | `not a dynamic executable` | `22228df60fff25e628ae734b463e71c6a0faf8112612300e8889330edf3fc449` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq2xs-dequant` | `IQ2_XS` (`17`, `74 B -> 256 f32`) | `13,456` | `not a dynamic executable` | `e68c5f7af40959beac5e9a989ce4e6345fe7739d7068a2fb75ae8178994f1ab7` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq3s-dequant` | `IQ3_S` (`21`, `110 B -> 256 f32`) | `11,176` | `not a dynamic executable` | `5e5af801f674e2ec7867e2367a0f1adc72f82ffeb55f70937abe717db169e1ed` | NumPy + `libggml-base.so` bit-exact |
