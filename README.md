# muse-glimmer-asm

Zero-libc x86-64 Linux assembly dequantization kernels (`Q2_0`, `IQ2_S`, `IQ2_XS`, `IQ3_S`) and forensic `GGUF` / `llama.cpp` architectural autopsy for **Muse-Glimmer-1.5-30B** (compared directly against **Muse-Spark-816B-A42B** and **Gemma 4 31B**).

## Key Highlights
- **4 Bit-for-Bit Reproducible Static ELFs (`as` + `ld`, zero libc / `.so`)**:
  - `build/mg-q2-dequant` (`9,024 B`): `GGML_TYPE_Q2_0` (`18 B -> 64 f32`)
  - `build/mg-iq2s-dequant` (`17,384 B`): `GGML_TYPE_IQ2_S` (`82 B -> 256 f32`)
  - `build/mg-iq2xs-dequant` (`13,456 B`): `GGML_TYPE_IQ2_XS` (`74 B -> 256 f32`)
  - `build/mg-iq3s-dequant` (`11,176 B`): `GGML_TYPE_IQ3_S` (`110 B -> 256 f32`)
- **Exact IEEE-754 FP16 -> FP32** ([src/mg_fp16.s](src/mg_fp16.s)): preserves subnormals, signed zero, `±inf`, and `qNaN`.
- **Dual Bit-Exact Verification**: every kernel is verified bit-for-bit against both a NumPy reference **and** `llama.cpp`'s compiled `libggml-base.so` (`dequantize_row_q2_0`, `dequantize_row_iq2_s`, `dequantize_row_iq2_xs`, `dequantize_row_iq3_s`), plus optional real `MUSE_GGUF` tensors.
- **Forensic Dissector & Source Autopsy**: [tools/mg_dissect.py](tools/mg_dissect.py) dissects any `GGUF` byte-by-byte and audits `llama.cpp` source files directly ([AUTOPSY.md](AUTOPSY.md), [docs/EQUATIONS.md](docs/EQUATIONS.md)).

## Quickstart

```bash
# Build, verify reproducibility (sha256), zero dynamic deps (ldd), bit-exact NumPy + libggml parity, and dissector self-test
make clean && make verify

# Inspect ELF program headers and fp16_to_fp32_bits disassembly
make xray

# Run source-code architectural autopsy (Muse-Glimmer vs Muse-Spark vs Gemma 4)
make autopsy
```

## Dissect & Verify Against a Real `Muse-Glimmer-1.5` GGUF

```bash
# 1. Verify all 4 assembly kernels on real GGUF weight tensors + synthetic edge blocks
MUSE_GGUF=/path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf make verify

# 2. Byte-level GGUF census (dtypes, params, bpw, alignment gaps, norm & qk_scale audit) + JSON receipt
python3 tools/mg_dissect.py /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf --json-out build/muse_receipt.json
```

## Verified Build Receipts (`make verify`)

| Binary | GGML Type | Block | Bytes | `ldd` | Reproducible `sha256` | Parity |
| --- | --- | --- | ---: | --- | --- | --- |
| `build/mg-q2-dequant` | `Q2_0` (`42`) | `18 B -> 64 f32` | `9,024` | `not a dynamic executable` | `126b5981e85db0f4810efe369155b317a553d80b348c108efba6dcbf25a4181a` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq2s-dequant` | `IQ2_S` (`22`) | `82 B -> 256 f32` | `17,384` | `not a dynamic executable` | `9d86e0cff0c14b2570e6e0d97fa4d350616e6c64043e8d214d7218766162151c` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq2xs-dequant` | `IQ2_XS` (`17`) | `74 B -> 256 f32` | `13,456` | `not a dynamic executable` | `16f6ce155e5651c02b57f9f33c8b6069c8928e6325136752df9d40e975719db6` | NumPy + `libggml-base.so` bit-exact |
| `build/mg-iq3s-dequant` | `IQ3_S` (`21`) | `110 B -> 256 f32` | `11,176` | `not a dynamic executable` | `1c7e7f1e6d1bd86db9e5e21fedce1b1855c404d9c20aa9ad1f720c36d4c0456c` | NumPy + `libggml-base.so` bit-exact |
