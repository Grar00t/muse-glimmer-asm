# Muse-Glimmer-1.5-30B Vision Parity Checkpoint (2026-12-31)

## 1. Weights & Integrity (VERIFIED)
- Repo: `meta-models/Muse-Glimmer-1.5-30B` -> `/run/media/user/DATA/muse-glimmer-1.5-safetensors`
- 12/12 safetensors shards: `59,553,432,752` bytes, `1,436` tensors, `INDEX_CHECK: PASS`, `LFS_CHECK: checked=12 bad=0`, `ok=19/19`.
- GGUF mmproj: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2,055,298,080` bytes, `810` tensors).

## 2. Static Weight Parity (model-00012 BF16 vs mmproj Q8_0)
- `v.patch_embd.weight` / `.1` (F32): `max_abs=0.0`, `cos=1.0`; temporal layout verified as outer split `[:, :588]` / `[:, 588:]` (`cos=0.971337` vs `(1536,3,2,14,14)` `0.690177`).
- `v.pre_ln.weight` / `v.post_ln.weight` (F32): `max_abs=0.0`.
- `fc1/mm.0` (Q8_0): `rel_frob=5.180e-3`, `cos=0.99978173`; pixel-shuffle layout verified interleaved `(1536, 4)` (`::4` pairwise cos `0.5149..0.7086` vs contiguous `0.0021..0.0050`; row-major `2x2` confirmed in `mtmd-subcontext.cpp:1597-1601` and `muse-glimmer.cpp:122-126`).
- `fc2/mm.1` (Q8_0): `rel_frob=5.336e-3`, `cos=0.99984550`, `cond=192909.42` (BF16) / `233887.56` (Q8_0).
- `vision_projection/mm.2` (Q8_0): `rel_frob=5.421e-3`, `cos=0.99980754`.
- `perception_emb_norm`: parameter-free `MuseGlimmerRMSNorm` (`0` weights in safetensors/mmproj); applied in `transformers` after `vision_projection`, omitted inside `mtmd` projector.

## 3. End-to-End Parity (`896x672` asymmetric test image -> `768x6656`)
- HF BF16 CUDA peak VRAM: `3847.9 MiB`.
- `HF pre_norm` L2 norms span `3.928..3148.134` (top-10 tokens = `37.93%` energy); `post_norm` normalizes all tokens to `81.3608..81.6947`.
- `HF BF16 vs MMPROJ CUDA (raw pre_norm)`: `gcos=0.78297862`, `tok_cos p50=0.982077`, `mean=0.927254`.
- `HF post_norm vs RMSNorm(MMPROJ CUDA)`: `gcos=0.92724990` (layout sanity: identity `0.927250`, transpose `0.438747`, hflip `0.496493`, vflip `0.508046`).
- `HF post_norm vs RMSNorm(MMPROJ CPU)`: `gcos=0.93019322`, `tok_cos p50=0.980810`.
- `MMPROJ CUDA vs CPU (same Q8_0 weights)`: `pre gcos=0.93698556`, `post gcos=0.98144043`, outlier set (`L2 > 500`) overlap `76/99` (`HF&CUDA=67/107`, `HF&CPU=66/109`).
- `GGML_PREC_BF16` confirmed active in `ggml-cuda` (`mm.cu:416`, `ggml-cuda.cu:3714`) and `ggml-cpu` (`ops.cpp:9755`).

## 4. Pending Next Session
1. Run `cb_eval` checkpoints (`after_posemb`, `after_inv_perm`, `encoder_out`) + `CUDA FA=OFF` comparison.
2. Run natural photograph parity test (avoid synthetic gradient sink-token flipping).
3. Test `HF FP32` on CPU (or GPU after checking free VRAM) + optional `GGML_PREC_DEFAULT` A/B check.
