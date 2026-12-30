# Adding a New LLM Architecture to the Pure-Assembly Atlas

Keep every model addition minimal, reproducible, and verified against `float64` (zero guesswork, zero runtime frameworks).

## 5-Step Checklist

1. **Extract Ground Truth from `llama.cpp`**
   - Read `llama.cpp/src/models/<arch>.cpp` (exact norm order, epsilons, attention scale, gating, FFN activation, head scaling/softcap).
   - Check `llama.cpp/src/llama-model.cpp` (`llm_rope_type`) to confirm **`LLAMA_ROPE_TYPE_NORM`** `(2j, 2j+1)` vs **`LLAMA_ROPE_TYPE_NEOX`** `(j, j+hd/2)` vs **NoPE** — never assume!
   - Add an audit entry in `tools/mg_dissect.py` and a column in `docs/ATLAS.md`.

2. **Reuse Shared Assembly Primitives**
   - Link `asm/common/fp16.s` and `asm/common/dequant_lib.s` (12 GGML dtypes already verified against `libggml-base.so`).
   - Only add new GGML quant types to `asm/common/dequant_lib.s` after adding a bit-exact `libggml-base.so` test under `tests/`.

3. **Implement Layer 0 (and First Architectural-Variant Layer) Under `asm/models/<arch>/`**
   - Follow `asm/models/muse_glimmer/layer_run.s`: raw Linux syscalls (`open`, `fstat`, `mmap`), startup CPUID guard (`rc=72`), dynamic `--layer N`, and `--stage <name>` dumps for surgical stage-by-stage debugging.

4. **Add an Independent `float64` Verification Gate (`tests/verify_<arch>_fp64.py`)**
   - Build a synthetic real-dimension GGUF exercising multiple quantized dtypes.
   - Verify every intermediate stage and final output to `cos > 0.99999999` and `rmse/rms < 5e-6`.

5. **Wire Into `Makefile` Reproducibility & OPSEC Gates**
   - Link with `ld --build-id=none -z noexecstack`.
   - Assert identical `sha256sum` across consecutive clean builds and `ldd` == `not a dynamic executable`.
   - Run a `git grep` OPSEC check before committing (`0` local paths, emails, tokens, or hostnames).
