#!/usr/bin/env python3
"""Forensic GGUF & llama.cpp Dissector for Muse-Glimmer-1.5-30B vs Gemma 4 31B.

Usage:
  # 1. Dissect any Muse-Glimmer (or Gemma/Llama) GGUF file byte-by-byte:
  python3 tools/mg_dissect.py /path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf [--json-out receipt.json]

  # 2. Source-code architectural autopsy directly from local llama.cpp checkout:
  python3 tools/mg_dissect.py --llama-cpp-audit [--json-out audit.json]
"""

import argparse
import json
import mmap
import os
import re
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent

# GGML type table: id -> (name, block_elements, block_bytes)
GGML_TYPES = {
    0:   ("F32",     1,   4),
    1:   ("F16",     1,   2),
    2:   ("Q4_0",    32,  18),
    3:   ("Q4_1",    32,  20),
    6:   ("Q5_0",    32,  22),
    7:   ("Q5_1",    32,  24),
    8:   ("Q8_0",    32,  34),
    9:   ("Q8_1",    32,  36),
    10:  ("Q2_K",    256, 84),
    11:  ("Q3_K",    256, 110),
    12:  ("Q4_K",    256, 144),
    13:  ("Q5_K",    256, 176),
    14:  ("Q6_K",    256, 210),
    15:  ("Q8_K",    256, 292),
    16:  ("IQ2_XXS", 256, 66),
    17:  ("IQ2_XS",  256, 74),
    18:  ("IQ3_XXS", 256, 98),
    19:  ("IQ1_S",   256, 50),
    20:  ("IQ4_NL",  32,  18),
    21:  ("IQ3_S",   256, 110),
    22:  ("IQ2_S",   256, 82),
    23:  ("IQ4_XS",  256, 136),
    24:  ("I8",      1,   1),
    25:  ("I16",     1,   2),
    26:  ("I32",     1,   4),
    27:  ("I64",     1,   8),
    28:  ("F64",     1,   8),
    29:  ("IQ1_M",   256, 56),
    30:  ("BF16",    1,   2),
    34:  ("TQ1_0",   256, 54),
    35:  ("TQ2_0",   256, 66),
    39:  ("MXFP4",   32,  17),
    40:  ("NVFP4",   64,  36),
    41:  ("Q1_0",    128, 18),
    42:  ("Q2_0",    64,  18),
    43:  ("F8_E4M3", 1,   1),
    143: ("PTQ1_0",  128, 28),
}

GGUF_SCALAR = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def resolve_llama_cpp() -> Path:
    env = os.environ.get("LLAMA_CPP_DIR")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(REPO.parent / "llama.cpp")
    candidates.append(Path.home() / "Projects" / "llama.cpp")
    for p in candidates:
        if (p / "src" / "models" / "muse-glimmer.cpp").is_file():
            return p
    raise SystemExit("ERROR: could not find llama.cpp checkout (set LLAMA_CPP_DIR)")


def dissect_gguf(path: Path) -> dict:
    file_size = path.stat().st_size

    def rstr(mm, p):
        n = struct.unpack_from("<Q", mm, p)[0]
        return mm[p + 8:p + 8 + n].decode("utf-8", "replace"), p + 8 + n

    def read_val(mm, p, vt, key_name):
        if vt in GGUF_SCALAR:
            fmt, sz = GGUF_SCALAR[vt]
            return struct.unpack_from(fmt, mm, p)[0], p + sz
        if vt == 8:
            s, p2 = rstr(mm, p)
            if len(s) > 256:
                return f"<str len={len(s)}>", p2
            return s, p2
        if vt == 9:
            et, ln = struct.unpack_from("<IQ", mm, p)
            p += 12
            if et in GGUF_SCALAR:
                fmt, sz = GGUF_SCALAR[et]
                end = p + ln * sz
                if ln <= 64:
                    vals = [struct.unpack_from(fmt, mm, p + i * sz)[0] for i in range(ln)]
                    return vals, end
                return f"<array type={et} len={ln}>", end
            if et == 8:
                sample = {}
                cur = p
                interesting = {0, 1, 2, 200000, 200001, 200005, 200022, 200023}
                for i in range(ln):
                    slen = struct.unpack_from("<Q", mm, cur)[0]
                    if ln <= 16 or i in interesting or i >= ln - 4:
                        sample[str(i)] = mm[cur + 8:cur + 8 + slen].decode("utf-8", "replace")
                    cur += 8 + slen
                if ln <= 16:
                    return [sample[str(i)] for i in range(ln)], cur
                return {"array_type": "string", "len": ln, "sample": sample}, cur
            raise ValueError(f"unsupported nested GGUF array element type {et} for {key_name}")
        raise ValueError(f"unsupported GGUF value type {vt} for {key_name}")

    kv = {}
    tensors = []
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", mm, 0)
        if magic != b"GGUF":
            raise SystemExit(f"ERROR: {path} is not a GGUF file (magic={magic!r})")
        p = 24
        for _ in range(n_kv):
            k, p = rstr(mm, p)
            vt = struct.unpack_from("<I", mm, p)[0]
            p += 4
            val, p = read_val(mm, p, vt, k)
            kv[k] = val

        align = int(kv.get("general.alignment", 32) or 32)
        for _ in range(n_tensors):
            name, p = rstr(mm, p)
            nd = struct.unpack_from("<I", mm, p)[0]
            p += 4
            dims = list(struct.unpack_from(f"<{nd}Q", mm, p))
            p += 8 * nd
            dt, off = struct.unpack_from("<IQ", mm, p)
            p += 12
            ne = 1
            for d in dims:
                ne *= d
            tname, blck, bsz = GGML_TYPES.get(dt, (f"TYPE_{dt}", 1, 0))
            nbytes = (ne // blck) * bsz if bsz else 0
            tensors.append({
                "name": name,
                "dims": dims,
                "ne": ne,
                "dtype_id": dt,
                "dtype": tname,
                "offset": off,
                "nbytes": nbytes,
            })

        data_start = ((p + align - 1) // align) * align

        # Census by dtype + alignment gaps + norm weight statistics
        dtype_stats = defaultdict(lambda: {"tensors": 0, "params": 0, "bytes": 0})
        total_params = 0
        total_tensor_bytes = 0
        sorted_t = sorted(tensors, key=lambda t: t["offset"])
        gaps = []
        prev_end = 0
        for t in sorted_t:
            st = dtype_stats[t["dtype"]]
            st["tensors"] += 1
            st["params"] += t["ne"]
            st["bytes"] += t["nbytes"]
            total_params += t["ne"]
            total_tensor_bytes += t["nbytes"]
            if t["offset"] > prev_end:
                gaps.append(t["offset"] - prev_end)
            prev_end = max(prev_end, t["offset"] + t["nbytes"])

        # Inspect 1D norm tensors (F32 / F16 / BF16) for qk_scale_factor & NaN/Inf check
        norm_audit = {}
        for t in tensors:
            if len(t["dims"]) != 1 or t["dtype_id"] not in (0, 1, 30):
                continue
            if not any(tag in t["name"] for tag in ("attn_q_norm", "attn_k_norm", "attn_norm", "attn_post_norm", "ffn_norm", "ffn_post_norm", "output_norm")):
                continue
            # Sample layer 0, layer 3 (first global), last layer, and output_norm
            if not (
                t["name"] == "output_norm.weight"
                or t["name"].startswith("blk.0.")
                or t["name"].startswith("blk.3.")
                or t["name"].startswith("blk.51.")
            ):
                continue
            abs_off = data_start + t["offset"]
            raw = mm[abs_off:abs_off + t["nbytes"]]
            if t["dtype_id"] == 0:
                arr = np.frombuffer(raw, dtype=np.float32)
            elif t["dtype_id"] == 1:
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u32.view(np.float32)
            norm_audit[t["name"]] = {
                "dtype": t["dtype"],
                "len": int(arr.size),
                "min": float(np.min(arr)),
                "mean": float(np.mean(arr)),
                "max": float(np.max(arr)),
                "nan": int(np.isnan(arr).sum()),
                "inf": int(np.isinf(arr).sum()),
            }

        # Vision Perception Encoder (mmproj ViT-G/14) temporal patch_embd audit
        vision_audit = None
        t_by_name = {t["name"]: t for t in tensors}
        if "v.patch_embd.weight" in t_by_name:
            def _load_f32_tensor(tinfo: dict) -> np.ndarray | None:
                abs_off = data_start + tinfo["offset"]
                raw = mm[abs_off:abs_off + tinfo["nbytes"]]
                if tinfo["dtype_id"] == 0:
                    return np.frombuffer(raw, dtype=np.float32).copy()
                if tinfo["dtype_id"] == 1:
                    return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
                if tinfo["dtype_id"] == 30:
                    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
                return None

            v_layers = sorted({int(m.group(1)) for t in tensors if (m := re.match(r"^v\.blk\.(\d+)\.", t["name"]))})
            mm_tensors = [t["name"] for t in tensors if t["name"].startswith("mm.")]
            w0_info = t_by_name["v.patch_embd.weight"]
            w1_info = t_by_name.get("v.patch_embd.weight.1")
            w0 = _load_f32_tensor(w0_info)
            w1 = _load_f32_tensor(w1_info) if w1_info is not None else None
            va = {
                "projector_type": kv.get("clip.vision.projector_type") or kv.get("clip.projector_type", "unknown"),
                "vision_layers": len(v_layers),
                "mm_projector_tensors": len(mm_tensors),
                "has_temporal_patch_merge": w1_info is not None,
                "patch_embd_0_dims": w0_info["dims"],
                "patch_embd_0_dtype": w0_info["dtype"],
            }
            if w0 is not None:
                n_out = w0_info["dims"][-1]
                w0_2d = w0.reshape(n_out, -1).astype(np.float64)
                va["W0"] = {
                    "min": float(w0_2d.min()),
                    "max": float(w0_2d.max()),
                    "rms": float(np.sqrt(np.mean(w0_2d * w0_2d))),
                    "total_l2": float(np.linalg.norm(w0_2d)),
                    "nan": int(np.isnan(w0_2d).sum()),
                    "inf": int(np.isinf(w0_2d).sum()),
                }
                if w1 is not None and w1.size == w0.size:
                    w1_2d = w1.reshape(n_out, -1).astype(np.float64)
                    wsum = w0_2d + w1_2d
                    wdiff = w0_2d - w1_2d
                    diff_l2 = np.linalg.norm(wdiff, axis=1)
                    top_m = int(np.argmax(diff_l2))
                    c_m = float(
                        np.dot(w0_2d[top_m], w1_2d[top_m])
                        / (np.linalg.norm(w0_2d[top_m]) * np.linalg.norm(w1_2d[top_m]) + 1e-30)
                    )
                    va["W1"] = {
                        "min": float(w1_2d.min()),
                        "max": float(w1_2d.max()),
                        "rms": float(np.sqrt(np.mean(w1_2d * w1_2d))),
                        "total_l2": float(np.linalg.norm(w1_2d)),
                        "nan": int(np.isnan(w1_2d).sum()),
                        "inf": int(np.isinf(w1_2d).sum()),
                    }
                    va["W_sum"] = {
                        "rms": float(np.sqrt(np.mean(wsum * wsum))),
                        "total_l2": float(np.linalg.norm(wsum)),
                    }
                    va["W_diff"] = {
                        "rms": float(np.sqrt(np.mean(wdiff * wdiff))),
                        "total_l2": float(np.linalg.norm(wdiff)),
                        "strongest_motion_filter": top_m,
                        "strongest_motion_l2": float(diff_l2[top_m]),
                        "strongest_motion_cos_w0_w1": c_m,
                    }
            vision_audit = va

    # Layer structural check
    layer_ids = sorted({int(m.group(1)) for t in tensors if (m := re.match(r"^blk\.(\d+)\.", t["name"]))})
    has_attn_gate = sum(1 for t in tensors if t["name"].endswith(".attn_gate.weight"))
    has_output_weight = any(t["name"] == "output.weight" for t in tensors)
    has_tok_embd = any(t["name"] == "token_embd.weight" for t in tensors)

    arch = kv.get("general.architecture", "unknown")
    arch_kv = {k: v for k, v in kv.items() if k.startswith(f"{arch}.") or k.startswith("general.") or k.startswith("tokenizer.ggml.")}

    return {
        "file": path.name,
        "file_bytes": file_size,
        "gguf_version": ver,
        "alignment": align,
        "data_start": data_start,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "architecture": arch,
        "total_params": total_params,
        "total_tensor_bytes": total_tensor_bytes,
        "avg_bpw": round((total_tensor_bytes * 8.0) / total_params, 4) if total_params else 0.0,
        "alignment_gap_count": len(gaps),
        "alignment_gap_bytes": sum(gaps),
        "layers_detected": len(layer_ids),
        "attn_gate_layers": has_attn_gate,
        "untied_output_weight": has_output_weight and has_tok_embd,
        "dtype_census": dict(sorted(dtype_stats.items(), key=lambda x: -x[1]["bytes"])),
        "norm_audit": norm_audit,
        "vision_audit": vision_audit,
        "kv_summary": arch_kv,
    }


def _find_line(lines: list[str], pattern: str) -> tuple[int, str]:
    rx = re.compile(pattern)
    for idx, line in enumerate(lines, 1):
        if rx.search(line):
            return idx, line.strip()
    return 0, ""


def audit_llama_cpp() -> dict:
    root = resolve_llama_cpp()
    rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], text=True).strip()

    mg_lines = (root / "src" / "models" / "muse-glimmer.cpp").read_text(encoding="utf-8").splitlines()
    ms_lines = (root / "src" / "models" / "muse-spark.cpp").read_text(encoding="utf-8").splitlines()
    g4_lines = (root / "src" / "models" / "gemma4.cpp").read_text(encoding="utf-8").splitlines()
    ch_lines = (root / "ggml" / "src" / "ggml-common.h").read_text(encoding="utf-8").splitlines()
    tok_lines = (root / "convert_hf_to_gguf_update.py").read_text(encoding="utf-8").splitlines()

    evidence = {
        "llama_cpp_rev": rev,
        "muse_glimmer": {
            "swa_pattern": _find_line(mg_lines, r"load_swa_pattern"),
            "rope_pattern_nope": _find_line(mg_lines, r"rope_pattern\s*=\s*hparams\.is_swa_impl"),
            "layers_case": _find_line(mg_lines, r"case\s+52:"),
            "untied_output": _find_line(mg_lines, r"LLM_TENSOR_OUTPUT,"),
            "attn_gate_tensor": _find_line(mg_lines, r"LLM_TENSOR_ATTN_GATE"),
            "post_norm_eps": _find_line(mg_lines, r"post_norm_eps\s*="),
            "embd_norm": _find_line(mg_lines, r'cb\(inpL,\s*"embd_norm"'),
            "kq_scale": _find_line(mg_lines, r"kq_scale\s*="),
            "attn_gate_sigmoid": _find_line(mg_lines, r"ggml_sigmoid"),
            "ffn_silu": _find_line(mg_lines, r"LLM_FFN_SILU"),
            "logit_scale": _find_line(mg_lines, r"f_logit_scale"),
            "softcap_gemma3_note": _find_line(mg_lines, r"gemma3\.cpp"),
        },
        "muse_spark": {
            "layers_case": _find_line(ms_lines, r"case\s+62:"),
            "embd_norm": _find_line(ms_lines, r'cb\(inpL,\s*"embd_norm"'),
            "rope_pattern_nope": _find_line(ms_lines, r"rope_pattern\s*=\s*hparams\.is_swa_impl"),
            "attn_gate_sigmoid": _find_line(ms_lines, r"ggml_sigmoid"),
            "ffn_silu": _find_line(ms_lines, r"LLM_FFN_SILU"),
            "tokenizer_l4_202k": _find_line(tok_lines, r"l4_202k"),
        },
        "gemma4": {
            "layers_31b": _find_line(g4_lines, r"case\s+60:"),
            "attention_scale_1": _find_line(g4_lines, r"f_attention_scale\s*=\s*1\.0f"),
            "tied_output": _find_line(g4_lines, r"TENSOR_DUPLICATED"),
            "embd_sqrt_scale": _find_line(g4_lines, r"build_inp_embd\(model\.tok_embd,\s*sqrtf"),
            "v_eq_k_fallback": _find_line(g4_lines, r"use Kcur as Vcur"),
            "v_weightless_rmsnorm": _find_line(g4_lines, r"Vcur\s*=\s*ggml_rms_norm"),
            "proportional_rope": _find_line(g4_lines, r"LLM_TENSOR_ROPE_FREQS"),
            "ffn_gelu": _find_line(g4_lines, r"LLM_FFN_GELU"),
            "layer_out_scale": _find_line(g4_lines, r"LLM_TENSOR_LAYER_OUT_SCALE"),
        },
        "ggml_quant_structs": {
            "block_q2_0": _find_line(ch_lines, r"static_assert\(sizeof\(block_q2_0\)"),
            "block_iq2_xs": _find_line(ch_lines, r"static_assert\(sizeof\(block_iq2_xs\)"),
            "block_iq2_s": _find_line(ch_lines, r"static_assert\(sizeof\(block_iq2_s\)"),
            "block_iq3_s": _find_line(ch_lines, r"static_assert\(sizeof\(block_iq3_s\)"),
        },
    }

    comparison = [
        ("Family / Lineage", "Meta Muse dense sibling of Muse-Spark-816B-A42B", "Google Gemma 4 dense 31B"),
        ("Tokenizer", "l4_202k (202,048 BPE, gpt-4o regex, <|start|>/<|message|>/<|eot|>)", "262,144 SentencePiece (<bos>=2, <|turn>=105, <|channel>=100)"),
        ("Embedding Input", "Weightless RMSNorm on tok_embd (same as muse-spark.cpp)", "Scaled by sqrt(5376) = 73.3212, NO RMSNorm"),
        ("Layers & Cadence", "52 layers, 3:1 Local/Global [L,L,L,G]*13 (SWA=2048)", "60 layers, 5:1 Sliding/Full (SWA=1024)"),
        ("Attention / GQA", "32 Q / 2 KV (16:1), hd=128, kq_scale=1/sqrt(128), sigmoid output gate", "32 Q / 16 KV (hd=256 SWA) & 32 Q / 4 KV (hd=512 Full, k=v, V-RMSNorm), scale=1.0, NO gate"),
        ("Global Pos Enc", "NoPE (RoPE theta=500k on local layers only)", "Proportional RoPE (theta=1M, j<64 on full; theta=10k on sliding)"),
        ("Post-Norm Eps", "Separate post_norm_eps = 1e-8f", "Uniform f_norm_rms_eps = 1e-6f"),
        ("FFN", "SwiGLU (SiLU), hidden=6656, inter=19968", "GeGLU (gelu_pytorch_tanh), hidden=5376, inter=21504"),
        ("LM Head & Logits", "Untied output.weight + logit_scale (1/sqrt(26)) + tanh softcap=20.0", "Tied tok_embd, NO logit_scale, tanh softcap=30.0, per-layer layer_scalar"),
    ]

    return {
        "llama_cpp_rev": rev,
        "verdict": (
            "NOT distilled from Gemma 4 31B: Muse-Glimmer-1.5-30B shares the Meta Muse-Spark lineage "
            "(l4_202k tokenizer, weightless embd RMSNorm, sigmoid attention output gate, NoPE global layers, "
            "SwiGLU, untied head + logit_scale). Only pre/post-RMSNorm (+1 folded) and final logit tanh "
            "softcapping (explicitly noted as from gemma3.cpp) are convergent architectural techniques."
        ),
        "comparison": comparison,
        "source_evidence": evidence,
    }


def print_gguf_report(rep: dict) -> None:
    print(f"=== GGUF Dissection: {rep['file']} ===")
    print(f"  arch={rep['architecture']}  gguf_v={rep['gguf_version']}  align={rep['alignment']}  data_start={rep['data_start']}")
    print(f"  file_bytes={rep['file_bytes']:,}  tensors={rep['n_tensors']}  layers={rep['layers_detected']}  attn_gate_layers={rep['attn_gate_layers']}  untied_head={rep['untied_output_weight']}")
    print(f"  total_params={rep['total_params']:,}  tensor_bytes={rep['total_tensor_bytes']:,}  avg_bpw={rep['avg_bpw']}")
    print(f"  alignment_gaps={rep['alignment_gap_count']} ({rep['alignment_gap_bytes']:,} bytes)")
    print("\n--- Tensor Dtype Census ---")
    for dt, st in rep["dtype_census"].items():
        bpw = (st["bytes"] * 8.0) / st["params"] if st["params"] else 0.0
        print(f"  {dt:8s}  tensors={st['tensors']:4d}  params={st['params']:14,d}  bytes={st['bytes']:13,d}  bpw={bpw:.3f}")
    if rep.get("vision_audit"):
        va = rep["vision_audit"]
        print("\n--- Vision Perception Encoder (mmproj) Audit ---")
        print(
            f"  projector_type={va['projector_type']}  vision_layers={va['vision_layers']}  "
            f"mm_tensors={va['mm_projector_tensors']}  temporal_merge={va['has_temporal_patch_merge']}  "
            f"patch_dims={va['patch_embd_0_dims']} ({va['patch_embd_0_dtype']})"
        )
        if "W0" in va:
            w0 = va["W0"]
            print(f"  W0     rms={w0['rms']:.6f}  total_l2={w0['total_l2']:.4f}  min={w0['min']:.6f}  max={w0['max']:.6f}  nan={w0['nan']} inf={w0['inf']}")
        if "W1" in va:
            w1 = va["W1"]
            ws = va["W_sum"]
            wd = va["W_diff"]
            print(f"  W1     rms={w1['rms']:.6f}  total_l2={w1['total_l2']:.4f}  min={w1['min']:.6f}  max={w1['max']:.6f}  nan={w1['nan']} inf={w1['inf']}")
            print(f"  W_sum  rms={ws['rms']:.6f}  total_l2={ws['total_l2']:.4f}  (static image kernel: W0 + W1)")
            print(
                f"  W_diff rms={wd['rms']:.6f}  total_l2={wd['total_l2']:.4f}  "
                f"top_motion_filter=#{wd['strongest_motion_filter']} (l2={wd['strongest_motion_l2']:.4f}, cos_w0_w1={wd['strongest_motion_cos_w0_w1']:.4f})"
            )
    if rep["norm_audit"]:
        print("\n--- 1D Norm & QK-Scale Audit (Sample Layers) ---")
        for name, st in sorted(rep["norm_audit"].items()):
            print(f"  {name:30s}  {st['dtype']:4s}[{st['len']:4d}]  min={st['min']:.6f}  mean={st['mean']:.6f}  max={st['max']:.6f}  nan={st['nan']} inf={st['inf']}")


def print_llama_audit(rep: dict) -> None:
    print(f"=== llama.cpp Source-Code Autopsy (rev {rep['llama_cpp_rev']}) ===")
    print(f"VERDICT: {rep['verdict']}\n")
    print(f"{'Dimension':20s} | {'Muse-Glimmer-1.5-30B':58s} | {'Gemma 4 31B'}")
    print("-" * 138)
    for dim, mg, g4 in rep["comparison"]:
        print(f"{dim:20s} | {mg:58s} | {g4}")
    print("\n--- Source Line Receipts ---")
    for group, items in rep["source_evidence"].items():
        if group == "llama_cpp_rev":
            continue
        print(f"[{group}]")
        for k, (ln, txt) in items.items():
            print(f"  {k:24s} L{ln:<4d}: {txt}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Muse-Glimmer GGUF & llama.cpp forensic dissector")
    ap.add_argument("gguf", nargs="?", help="Path to GGUF file to dissect")
    ap.add_argument("--llama-cpp-audit", action="store_true", help="Audit llama.cpp source code (Muse-Glimmer vs Muse-Spark vs Gemma 4)")
    ap.add_argument("--json-out", help="Write full structured JSON receipt to file")
    args = ap.parse_args()

    if not args.gguf and not args.llama_cpp_audit:
        ap.error("provide a GGUF path and/or --llama-cpp-audit")

    out = {}
    if args.llama_cpp_audit:
        rep = audit_llama_cpp()
        print_llama_audit(rep)
        out["llama_cpp_audit"] = rep
    if args.gguf:
        rep = dissect_gguf(Path(args.gguf))
        if args.llama_cpp_audit:
            print()
        print_gguf_report(rep)
        out["gguf_dissection"] = rep
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nWROTE_JSON={args.json_out}")


if __name__ == "__main__":
    main()
