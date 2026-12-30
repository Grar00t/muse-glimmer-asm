# Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S Verified Equations

Verified against `llama.cpp` (`2f90a7aab`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`, `src/models/muse-glimmer.cpp`) and bit-exact parity against compiled `libggml-base.so`.

## Q2_0 (`GGML_TYPE_Q2_0 = 42`, `QK2_0 = 64`, `18` bytes/block -> `256` B fp32)
- Layout: `d: fp16 [0..1]`, `qs[16]: uint8 [2..17]`.
- Packing: `byte_index = j / 4`, `bit_offset = (j % 4) * 2` (LSB-first).
- Codebook: `00 -> -1`, `01 -> 0`, `10 -> +1`, `11 -> +2`.
- Formula: `y[i * 64 + j] = (q - 1) * float32(d)`.
- Subnormal rule: preserve IEEE-754 FP16 denormals, signed zero, infinities, and qNaNs (`asm/common/fp16.s`).

## IQ2_XS (`GGML_TYPE_IQ2_XS = 17`, `QK_K = 256`, `74` bytes/block -> `1024` B fp32)
- Layout: `d: fp16 [0..1]`, `qs[32]: uint16 [2..65]`, `scales[8]: uint8 [66..73]`.
- Sub-block scale (`ib32 = 0..7`): `db[0] = d * (0.5 + (scales[ib32] & 0x0f)) * 0.25`, `db[1] = d * (0.5 + (scales[ib32] >> 4)) * 0.25`.
- Grid lookup (`l = 0..3`): `grid = (uint8_t *)(iq2xs_grid + (qs[4*ib32 + l] & 511))` (`512 x uint64_t` = 8 bytes/entry).
- Sign byte: `signs = ksigns_iq2xs[qs[4*ib32 + l] >> 9]` (`128`-byte parity table).
- Output (`j = 0..7`): `y[j] = db[l/2] * grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f)`.

## IQ2_S (`GGML_TYPE_IQ2_S = 22`, `QK_K = 256`, `82` bytes/block -> `1024` B fp32)
- Layout: `d: fp16 [0..1]`, `qs[32] [2..33]`, `signs[32] [34..65]` (`qs + QK_K/8`), `qh[8] [66..73]`, `scales[8] [74..81]`.
- Sub-block scale (`ib32 = 0..7`): `db[0] = d * (0.5 + (scales[ib32] & 0x0f)) * 0.25`, `db[1] = d * (0.5 + (scales[ib32] >> 4)) * 0.25`.
- Grid index (`l = 0..3`): `qs[4*ib32 + l] | ((qh[ib32] << (8 - 2*l)) & 0x300)` into `iq2s_grid[1024]` (`1024 x uint64_t` = 8 bytes/entry).
- Output (`j = 0..7`): `y[j] = db[l/2] * grid[j] * ((signs[4*ib32 + l] & kmask_iq2xs[j]) ? -1.0f : 1.0f)`.

## IQ3_S (`GGML_TYPE_IQ3_S = 21`, `QK_K = 256`, `110` bytes/block -> `1024` B fp32)
- Layout: `d: fp16 [0..1]`, `qs[64] [2..65]`, `qh[8] [66..73]`, `signs[32] [74..105]`, `scales[4] [106..109]`.
- Sub-block scale (`ib32 = 0..7`): `nib = (ib32 & 1) ? (scales[ib32/2] >> 4) : (scales[ib32/2] & 0x0f)`; `db = d * (1 + 2 * nib)`.
- Grid indices (`l = 0..3`):
  - `idx1 = qs[8*ib32 + 2*l + 0] | ((qh[ib32] << (8 - 2*l)) & 256)` into `iq3s_grid[512]` (`512 x uint32_t` = 4 bytes/entry).
  - `idx2 = qs[8*ib32 + 2*l + 1] | ((qh[ib32] << (7 - 2*l)) & 256)` into `iq3s_grid[512]`.
- Output (`j = 0..3`):
  - `y[j]     = db * grid1[j] * ((signs[4*ib32 + l] & kmask_iq2xs[j])     ? -1.0f : 1.0f)`
  - `y[j + 4] = db * grid2[j] * ((signs[4*ib32 + l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f)`

## Model Forward-Pass Snapshot (`src/models/muse-glimmer.cpp`)
- `layers=52`, `pattern=[L,L,L,G]*13` (`39` local `sliding_window=2048` with RoPE `theta=500000.0`, `13` global `[3,7,...,51]` with **NoPE**).
- `embedding_length=6656`, `ffn=19968` (SwiGLU), `heads=32`, `kv_heads=2` (16:1 GQA), `head_dim=128`, `kq_scale = 1/sqrt(128)`.
- `embd_norm`: weightless RMSNorm on `token_embd` before Layer 0.
- `attn_gate`: `cur = cur * sigmoid(wqkv_gate @ attn_inp)` before `o_proj`.
- `post_norm_eps = 1e-8f` (distinct from pre-norm `f_norm_rms_eps`).
- `output.weight` untied (`vocab=202,048`), `logit_scale=0.1961161345243454` (`1/sqrt(26)`), `final_logit_softcapping=20.0`.
