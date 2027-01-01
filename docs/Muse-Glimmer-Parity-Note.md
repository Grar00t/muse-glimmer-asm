# Muse-Glimmer-1.5 Vision Parity Investigation

Date: 2027-01-01
Hardware: RTX 3060 12GB, CUDA build at ~/Projects/llama.cpp/build-cuda
Weights: mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf, text Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf
Reference: HF safetensors /run/media/user/DATA/muse-glimmer-1.5-safetensors, shard model-00012-of-00012
Test image: mg_test_asym_896x672.png, 896x672, grid 64x48, 3072 tokens, hidden 1536, merged 768 tokens, projected dim 6656
Dumps: /run/media/user/DATA/ai-models/muse-glimmer-1.5/parity-dumps-2026-12-31/{cb_fa,cb_nofa,cb_layers_fa,cb_layers_nofa}
Tools: /tmp/mg_dump_layers (use_fa arg maps to LLAMA_FLASH_ATTN_TYPE_AUTO), /tmp/mg_logits, /tmp/mg_fa_layers.py, /tmp/mg_ref_bisect.py

Claim classes: [OBSERVED] measured in logs, [VERIFIED] checked by construction or hash, [DERIVED] inference from observed, [UNKNOWN] not measured.

## Verdict

No llama.cpp correctness bug found [DERIVED]. All encoder gaps (HF vs CUDA NOFA, FA vs NOFA, BF16 reference vs FP32 reference) share one mechanism: per-layer precision perturbation ~1e-3 accumulates through L30, crosses FFN channel-1082 ignition threshold at L31, flips borderline token assignment at L33, amplifies at L49. Language model absorbs projected difference: logit cos 0.9997639, greedy output identical [OBSERVED]. Use NOFA for strict tensor parity baselines; FA is a valid F16-attention variant [DERIVED].

## Front end cleared

- after_posemb.bin and after_sp_perm.bin bit-identical FA vs NOFA: cos 1.0000000, rel 0, maxabs_diff 0 [OBSERVED].
- sp_perm + ln_pre cleared earlier: g=1.000000, 3072/3072 [OBSERVED, prior session].
- Sparse windows: pgrid 32, sp_slens [1024, 1024, 512, 512] [DERIVED from grid 64x48].
- mtmd-graph.cpp:392 F16 type is mask tensor dtype in build_inp_attn_mask; mask values 0/-inf exact in F16 [OBSERVED source].
- build_attn FA branch lines 581-589: K and V cast to F16, Q not cast, ggml_flash_attn_ext, F32 accumulate [OBSERVED source]. NOFA: F32 mul_mat QK^T, F32 soft_max_ext [OBSERVED source].

## FA vs NOFA per layer

Stage: after_inv_perm cos 0.9450211 rel 3.3509e-01 maxabs_diff 8.95; projected cos 0.9266483 rel 3.9055e-01 maxabs_diff 363.28 [OBSERVED].
cb_layers_fa after_inv_perm md5 cd3d1b9ba54ebb6180685fc6b93e80ab equals cb_fa [VERIFIED hash].

| layer | cos | rel | maxabs_diff |
|---|---|---|---|
| 0 | 0.9999995 | 1.0330e-03 | 0.23 |
| 15 | 0.9999973 | 2.3080e-03 | 0.75 |
| 24 | 0.9999909 | 4.2596e-03 | 7.56 |
| 30 | 0.9999692 | 7.8429e-03 | 13.10 |
| 31 | 0.9998426 | 1.7745e-02 | 104.79 |
| 32 | 0.9996528 | 2.6349e-02 | 185.90 |
| 33 | 0.9941735 | 1.0795e-01 | 1386.63 |
| 48 | 0.9919019 | 1.2727e-01 | 1855.71 |
| 49 | 0.9895766 | 1.4586e-01 | 197164.48 |

ch1082 seeds [2098, 757, 708, 2036, 2483, 1578]:
L30 FA [-346,-316,-365,-339,-338,-449] NOFA [-345,-314,-367,-341,-337,-449] [OBSERVED]
L31 FA [-362,-413,-527,-517,-730,-1118] NOFA [-467,-359,-573,-507,-719,-1118] [OBSERVED]
L33 FA [-215,-468,-329,-1121,-3688,-4301] NOFA [-273,-247,-1131,-716,-3645,-4297] [OBSERVED]
L49 FA [-186112,-190648,-174785,-189005,-102062,-86383] NOFA [-174194,-197371,-192083,-195617,-105777,-88319], finite both sides, no FP16 overflow [OBSERVED]. Attention input is normed; residual and FFN path F32 [DERIVED].

Interpretation: smooth drift L0-L30 rules out mask/perm/RoPE/layout bug; L31 jump and L33 token flip (708 ignites NOFA -1131, fails FA -329) is threshold crossing [DERIVED].

## HF vs NOFA

Current FP32-cast HF reference vs old block-outs vs ggml NOFA, rel:
L0 cur_old 9.2408e-03 cur_gg 1.1803e-02 old_gg 6.6297e-03
L30 cur_old 1.9850e-02 cur_gg 2.3843e-02 old_gg 1.3131e-02
L33 cur_old 2.2852e-01 cur_gg 2.8120e-01 old_gg 1.9108e-01 [OBSERVED]
Old reference closer to ggml at every layer; likely native BF16 weights vs FP32 cast [DERIVED, exact old config UNKNOWN].
Seed 2098 ch1082 L30 cur/old/gg -345/-345/-345; L31 -537/-613/-467; L33 -1105/-2442/-273 [OBSERVED].
Identical-input injection at L31 cleared L31-L33 layer math cos 0.999998 [OBSERVED, prior session].

Injection bisect, inject ggml layer k-1 into HF block k, L33 rel vs ggml:
k=8 4.4063e-02, 16 2.2698e-02, 20 1.8294e-02, 24 9.6585e-03, 27 7.6497e-03, 30 5.0029e-03, 31 4.1483e-03, clean 2.8120e-01 [OBSERVED].
Smooth monotonic rescue, no defective layer; injection at block 8 removes 97.5% of error energy [DERIVED].

## Downstream logits

Setup: BOS + 768 projected embd + "\nDescribe this image in one sentence.", text-side FA disabled both runs, greedy 32 tokens [VERIFIED by tool construction].
FA top5: [200007 '<|eom|>' 13.299] [4984 'Answer' 10.791] [220 ' ' 10.376] [954 'The' 10.359] [45 'A' 9.513]
NOFA top5: [200007 '<|eom|>' 13.270] [4984 'Answer' 10.983] [954 'The' 10.546] [220 ' ' 10.157] [45 'A' 9.647] [OBSERVED]
logit_cos=0.9997639 maxabs_diff=1.014 top5_overlap=5/5 KL_fa_nofa=0.006457 KL_nofa_fa=0.006661 TV=0.047354 [OBSERVED]
Greedy identical both: "<|eom|><|start|>assistant to=user<|message|>A colorful gradient background with vertical white lines and four solid shapes: a red rectangle top-left, a green circle top-right, a" [OBSERVED]

Caveat: one synthetic image, one question, greedy decoding. Absorption demonstrated here, not universal; small-margin tasks (OCR, counting) untested [UNKNOWN].

## Practical rules

1. Tensor parity baseline: NOFA only.
2. FA vs NOFA projected cos ~0.927 is expected precision sensitivity, not regression, provided L0-L30 rel stays <= ~7.8e-03 and front stages bit-identical.
3. Regression signal would be: after_posemb/after_sp_perm mismatch, L0 rel >> 1e-3, or non-finite L49.

## Appendix: Counting Prompt Check (Textual Markers) and Cleanup State

* **OBSERVED - Textual-marker counting prompt:** Sequence was BOS + 768 projected embeddings + 21-token marker/question text, tokenized with add_special=false and parse_special=false, so the start/end markers are not established as special-token IDs. FA vs NOFA: logit_cos = 0.9996290, maxabs_diff = 1.614, top5_overlap = 4/5, KL(FA||NOFA) = 0.043409, KL(NOFA||FA) = 0.043704, TV = 0.116014. Step-0 argmax flip: FA ## 6.826 vs NOFA Count 7.353.
* **OBSERVED - Unframed counting prompt:** 12 tokens; logit_cos = 0.9997028, maxabs_diff = 0.913, top5_overlap = 4/5, KL(FA||NOFA) = 0.013680, KL(NOFA||FA) = 0.013347, TV = 0.064752. Step-0 argmax flip: FA eom token 11.897 vs NOFA space-Count token 11.923. FA generated a coherent 4-shapes answer; NOFA echoed the question repeatedly within the 32-token cap.
* **DERIVED - Framing sensitivity:** With textual markers both paths produced semantically convergent partial descriptions after divergent prefixes (## Count... vs Count...), but neither completed the count/text answer within 32 tokens. This supports prompt-framing sensitivity and a turn-boundary token flip interaction. It does not verify OCR, because no known text target was tested.
* **VERIFIED - Cleanup:** test ! -e confirmed absence of /tmp/mg_logits, /tmp/mg_logits.cpp, /tmp/mg_logits_ocr.log, and /tmp/mg_logits_chat.log during the correction run. Pre-append head was e0ac1d60f7097230497bfcbcd1d5e347493dbc4c; appendix commit was 1041bc19c7b40fddc52bf6f32acd05234c1fbe45.
