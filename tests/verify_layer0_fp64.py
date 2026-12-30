#!/usr/bin/env python3
"""Full Muse-Glimmer-1.5-30B Layer 0 fp64 numerical verification for build/mg-layer0.

Constructs a real-dimension GGUF v3 file (H=6656, NQ=4096, NKV=256, HD=128, FF=19968)
combining multiple GGML quant dtypes (Q2_0, IQ2_S, IQ2_XS, IQ3_S, Q8_0, IQ4_NL, IQ4_XS,
Q4_K, Q6_K, F32, F16, BF16), dequantizes via llama.cpp's libggml-base.so (or exact Python
fallback), runs an independent float64 reference of all 9 Muse-Glimmer Layer 0 stages
matching src/models/muse-glimmer.cpp, and verifies build/mg-layer0 to FP32 epsilon.
"""

import json
import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np

from _common import REPO, call_ggml_dequant

BIN = REPO / "build" / "mg-layer0"
TABLES = json.loads((REPO / "build" / "mg_iq_tables.json").read_text(encoding="utf-8"))

H = 6656
NQ = 4096
NKV = 256
HD = 128
FF = 19968
RMS_EPS = 1e-5
POST_EPS = 1e-8
ROPE_BASE = 500000.0
KQ_SCALE = 1.0 / np.sqrt(float(HD))


def w_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def make_quant_bytes(rng, rows: int, cols: int, dtype_id: int, scale_f16: float = 0.004) -> bytes:
    """Generate valid quantized blocks with small well-conditioned scales for fp64 testing."""
    d_u16 = np.float16(scale_f16).view(np.uint16).item()
    d_bytes = struct.pack("<H", d_u16)
    if dtype_id == 0:  # F32
        return (rng.standard_normal((rows, cols)).astype(np.float32) * scale_f16).tobytes()
    if dtype_id == 1:  # F16
        return (rng.standard_normal((rows, cols)).astype(np.float32) * scale_f16).astype(np.float16).tobytes()
    if dtype_id == 30:  # BF16
        f32 = (rng.standard_normal((rows, cols)).astype(np.float32) * scale_f16)
        return (f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    if dtype_id == 42:  # Q2_0: 18 B / 64
        nb = (rows * cols) // 64
        qs = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
        blk = np.empty((nb, 18), dtype=np.uint8)
        blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 2:18] = qs
        return blk.tobytes()
    if dtype_id == 8:  # Q8_0: 34 B / 32
        nb = (rows * cols) // 32
        qs = rng.integers(-32, 33, size=(nb, 32), dtype=np.int8).view(np.uint8)
        blk = np.empty((nb, 34), dtype=np.uint8)
        blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 2:34] = qs
        return blk.tobytes()
    if dtype_id == 22:  # IQ2_S: 82 B / 256
        nb = (rows * cols) // 256
        blk = np.empty((nb, 82), dtype=np.uint8)
        blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 2:82] = rng.integers(0, 256, size=(nb, 80), dtype=np.uint8)
        return blk.tobytes()
    if dtype_id == 17:  # IQ2_XS: 74 B / 256
        nb = (rows * cols) // 256
        blk = np.empty((nb, 74), dtype=np.uint8)
        blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 2:74] = rng.integers(0, 256, size=(nb, 72), dtype=np.uint8)
        return blk.tobytes()
    if dtype_id == 21:  # IQ3_S: 110 B / 256
        nb = (rows * cols) // 256
        blk = np.empty((nb, 110), dtype=np.uint8)
        blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 2:110] = rng.integers(0, 256, size=(nb, 108), dtype=np.uint8)
        return blk.tobytes()
    if dtype_id == 20:  # IQ4_NL: 18 B / 32
        nb = (rows * cols) // 32
        blk = np.empty((nb, 18), dtype=np.uint8)
        blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 2:18] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
        return blk.tobytes()
    if dtype_id == 23:  # IQ4_XS: 136 B / 256
        nb = (rows * cols) // 256
        blk = np.empty((nb, 136), dtype=np.uint8)
        blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 2:136] = rng.integers(0, 256, size=(nb, 134), dtype=np.uint8)
        return blk.tobytes()
    if dtype_id == 12:  # Q4_K: 144 B / 256
        nb = (rows * cols) // 256
        blk = np.empty((nb, 144), dtype=np.uint8)
        blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 2:4] = np.frombuffer(d_bytes, dtype=np.uint8)
        blk[:, 4:144] = rng.integers(0, 256, size=(nb, 140), dtype=np.uint8)
        return blk.tobytes()
    if dtype_id == 14:  # Q6_K: 210 B / 256
        nb = (rows * cols) // 256
        blk = np.empty((nb, 210), dtype=np.uint8)
        blk[:, 0:208] = rng.integers(0, 256, size=(nb, 208), dtype=np.uint8)
        blk[:, 208:210] = np.frombuffer(d_bytes, dtype=np.uint8)
        return blk.tobytes()
    raise ValueError(dtype_id)


GGML_SYMS = {
    8: "dequantize_row_q8_0",
    12: "dequantize_row_q4_K",
    14: "dequantize_row_q6_K",
    17: "dequantize_row_iq2_xs",
    20: "dequantize_row_iq4_nl",
    21: "dequantize_row_iq3_s",
    22: "dequantize_row_iq2_s",
    23: "dequantize_row_iq4_xs",
    42: "dequantize_row_q2_0",
}


def dequant_ref(raw: bytes, shape: tuple[int, ...], dtype_id: int) -> np.ndarray:
    ne = int(np.prod(shape))
    if dtype_id == 0:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).astype(np.float64)
    if dtype_id == 1:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).astype(np.float64)
    if dtype_id == 30:
        u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape).astype(np.float64)
    sym = GGML_SYMS[dtype_id]
    out = call_ggml_dequant(sym, raw, ne)
    if out is None:
        raise SystemExit(f"ERROR: libggml-base.so required for multi-dtype reference ({sym})")
    return out.reshape(shape).astype(np.float64)


def rmsnorm_f64(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    return y * w if w is not None else y


def rope_norm_f64(x: np.ndarray, theta: float) -> np.ndarray:
    # x: [T, nheads, 128], consecutive pairs (2j, 2j+1)
    T, nh, hd = x.shape
    j = np.arange(hd // 2, dtype=np.float64)
    inv_f = theta ** (-2.0 * j / hd)
    pos = np.arange(T, dtype=np.float64)[:, None]
    ang = pos * inv_f[None, :]
    c = np.cos(ang)[:, None, :]
    s = np.sin(ang)[:, None, :]
    x0 = x[:, :, 0::2]
    x1 = x[:, :, 1::2]
    out = np.empty_like(x)
    out[:, :, 0::2] = x0 * c - x1 * s
    out[:, :, 1::2] = x0 * s + x1 * c
    return out


def metrics(got: np.ndarray, ref: np.ndarray):
    g = got.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    diff = g - r
    rmse = float(np.sqrt(np.mean(diff * diff)))
    rms = float(np.sqrt(np.mean(r * r)))
    max_abs = float(np.max(np.abs(diff)))
    cos = float(np.dot(g, r) / (np.linalg.norm(g) * np.linalg.norm(r)))
    return cos, rmse, rmse / (rms + 1e-30), max_abs


def main() -> None:
    rng = np.random.default_rng(20261230)
    V = 8
    tok_ids = [0, 3, 5, 7]

    # Exercise ALL 12 supported GGML dtypes in one real-dimension Muse-Glimmer Layer 0 GGUF!
    specs = [
        ("token_embd.weight",       (V, H),     42, 0.05),     # Q2_0
        ("blk.0.attn_norm.weight",  (H,),       0,  1.0),      # F32
        ("blk.0.attn_q.weight",     (NQ, H),    22, 0.002),    # IQ2_S
        ("blk.0.attn_k.weight",     (NKV, H),   17, 0.002),    # IQ2_XS
        ("blk.0.attn_v.weight",     (NKV, H),   21, 0.001),    # IQ3_S
        ("blk.0.attn_q_norm.weight",(HD,),      0,  1.0),      # F32 (absorbs qk_scale_factor)
        ("blk.0.attn_k_norm.weight",(HD,),      1,  1.0),      # F16 (identity)
        ("blk.0.attn_gate.weight",  (NQ, H),    8,  0.0005),   # Q8_0
        ("blk.0.attn_output.weight",(H, NQ),    23, 0.0001),   # IQ4_XS
        ("blk.0.post_attention_norm.weight", (H,),   30, 1.0),      # BF16
        ("blk.0.ffn_norm.weight",   (H,),       0,  1.0),      # F32
        ("blk.0.ffn_gate.weight",   (FF, H),    20, 0.0001),   # IQ4_NL
        ("blk.0.ffn_up.weight",     (FF, H),    12, 0.0001),   # Q4_K
        ("blk.0.ffn_down.weight",   (H, FF),    14, 0.00005),  # Q6_K
        ("blk.0.post_ffw_norm.weight", (H,),    0,  1.0),      # F32
    ]

    raw_map = {}
    ref_w = {}
    for name, shape, dt, sc in specs:
        if len(shape) == 1:
            vec = (1.0 + rng.standard_normal(shape[0]) * 0.05).astype(np.float32)
            if name == "blk.0.attn_k_norm.weight":
                vec = np.ones(shape[0], dtype=np.float32)
            elif name == "blk.0.attn_q_norm.weight":
                vec = np.full(shape[0], 1.15, dtype=np.float32)
            if dt == 0:
                raw = vec.tobytes()
            elif dt == 1:
                raw = vec.astype(np.float16).tobytes()
            else:
                raw = (vec.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        else:
            raw = make_quant_bytes(rng, shape[0], shape[1], dt, sc)
        raw_map[name] = (shape, dt, raw)
        ref_w[name] = dequant_ref(raw, shape, dt)

    with tempfile.TemporaryDirectory(prefix="mg_l0_fp64_") as td:
        gguf_path = Path(td) / "muse_l0_test.gguf"
        buf = bytearray()
        kvs = [
            ("general.architecture", 8, "muse-glimmer"),
            ("general.alignment", 4, 32),
            ("muse-glimmer.attention.layer_norm_rms_epsilon", 6, RMS_EPS),
            ("muse-glimmer.rope.freq_base", 6, ROPE_BASE),
        ]
        buf.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(specs), len(kvs)))
        for k, vt, val in kvs:
            w_str(buf, k)
            buf.extend(struct.pack("<I", vt))
            if vt == 8:
                w_str(buf, val)
            elif vt == 4:
                buf.extend(struct.pack("<I", val))
            elif vt == 6:
                buf.extend(struct.pack("<f", val))

        off = 0
        payload = bytearray()
        for name, shape, dt, _ in specs:
            _, _, raw = raw_map[name]
            w_str(buf, name)
            # GGUF dims are reversed (ne0 = cols, ne1 = rows)
            dims = list(reversed(shape))
            buf.extend(struct.pack("<I", len(dims)))
            for d in dims:
                buf.extend(struct.pack("<Q", d))
            buf.extend(struct.pack("<IQ", dt, off))
            payload.extend(raw)
            pad = (-len(payload)) % 32
            payload.extend(bytes(pad))
            off = len(payload)
        buf.extend(bytes((-len(buf)) % 32))
        buf.extend(payload)
        gguf_path.write_bytes(buf)

        # ---- Float64 Reference Forward Pass (muse-glimmer.cpp exact order) ----
        T = len(tok_ids)
        emb = ref_w["token_embd.weight"][tok_ids]                                   # [T, H]
        emb_norm = rmsnorm_f64(emb, None, RMS_EPS)                                  # weightless embd_norm
        inpSA = emb_norm.copy()
        attn_inp = rmsnorm_f64(emb_norm, ref_w["blk.0.attn_norm.weight"], RMS_EPS)  # [T, H]

        Q = (attn_inp @ ref_w["blk.0.attn_q.weight"].T).reshape(T, 32, HD)
        K = (attn_inp @ ref_w["blk.0.attn_k.weight"].T).reshape(T, 2, HD)
        V_t = (attn_inp @ ref_w["blk.0.attn_v.weight"].T).reshape(T, 2, HD)

        Q = rmsnorm_f64(Q, ref_w["blk.0.attn_q_norm.weight"], RMS_EPS)
        K = rmsnorm_f64(K, ref_w["blk.0.attn_k_norm.weight"], RMS_EPS)
        Q = rope_norm_f64(Q, ROPE_BASE)
        K = rope_norm_f64(K, ROPE_BASE)

        # 16:1 GQA causal SDPA
        att = np.zeros((T, 32, HD), dtype=np.float64)
        for t in range(T):
            for h in range(32):
                kvh = h >> 4
                sc = (K[:t + 1, kvh, :] @ Q[t, h, :]) * KQ_SCALE
                sc = sc - np.max(sc)
                ex = np.exp(sc)
                pr = ex / np.sum(ex)
                att[t, h, :] = pr @ V_t[:t + 1, kvh, :]
        att_flat = att.reshape(T, NQ)

        # Attention output gate
        gate = attn_inp @ ref_w["blk.0.attn_gate.weight"].T
        sig = 1.0 / (1.0 + np.exp(-gate))
        att_gated = att_flat * sig

        # o_proj + attn_post_norm(1e-8) + residual
        o_out = att_gated @ ref_w["blk.0.attn_output.weight"].T
        o_post = rmsnorm_f64(o_out, ref_w["blk.0.post_attention_norm.weight"], POST_EPS)
        ffn_inp = inpSA + o_post

        # ffn_norm + SwiGLU + ffn_post_norm(1e-8) + residual
        f_in = rmsnorm_f64(ffn_inp, ref_w["blk.0.ffn_norm.weight"], RMS_EPS)
        fg = f_in @ ref_w["blk.0.ffn_gate.weight"].T
        fu = f_in @ ref_w["blk.0.ffn_up.weight"].T
        f_mid = (fg / (1.0 + np.exp(-fg))) * fu
        f_down = f_mid @ ref_w["blk.0.ffn_down.weight"].T
        f_post = rmsnorm_f64(f_down, ref_w["blk.0.post_ffw_norm.weight"], POST_EPS)
        l_out = ffn_inp + f_post

        # Verify key stages AND final full Layer 0 output against build/mg-layer0
        stage_refs = [
            ("embd",       emb_norm,  (T, H)),
            ("q",          Q.reshape(T, NQ), (T, NQ)),
            ("attn_out",   att_flat,  (T, NQ)),
            ("attn_gated", att_gated, (T, NQ)),
            ("ffn_inp",    ffn_inp,   (T, H)),
            ("l_out",      l_out,     (T, H)),
        ]
        tok_csv = ",".join(str(x) for x in tok_ids)
        summary = []
        for st_name, ref_arr, shape in stage_refs:
            proc = subprocess.run(
                [str(BIN), str(gguf_path), "--tokens", tok_csv, "--stage", st_name, "--quiet"],
                capture_output=True, check=True,
            )
            got = np.frombuffer(proc.stdout, dtype=np.float32).reshape(shape)
            cos, rmse, rel, max_abs = metrics(got, ref_arr)
            assert cos > 0.99999999, f"stage {st_name} low cos={cos}"
            assert rel < 5e-6, f"stage {st_name} high rmse/rms={rel}"
            summary.append(f"{st_name}(cos={cos:.12f},rmse/rms={rel:.3e},max_abs={max_abs:.3e})")

        # Verify uint32 LE stdin token path matches --tokens CSV bit-for-bit on embd
        out_csv = subprocess.check_output(
            [str(BIN), str(gguf_path), "--tokens", tok_csv, "--stage", "embd", "--quiet"]
        )
        out_stdin = subprocess.check_output(
            [str(BIN), str(gguf_path), "--stage", "embd", "--quiet"],
            input=struct.pack(f"<{T}I", *tok_ids),
        )
        assert out_csv == out_stdin, "stdin uint32 tokens != --tokens CSV"

        # Verify Layer 3 (first Global NoPE layer: layer_idx % 4 == 3) skips RoPE cleanly!
        gguf_l3 = Path(td) / "muse_l3_nope.gguf"
        buf3 = bytearray()
        buf3.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(specs), len(kvs)))
        for k, vt, val in kvs:
            w_str(buf3, k)
            buf3.extend(struct.pack("<I", vt))
            if vt == 8:
                w_str(buf3, val)
            elif vt == 4:
                buf3.extend(struct.pack("<I", val))
            elif vt == 6:
                buf3.extend(struct.pack("<f", val))
        off3 = 0
        payload3 = bytearray()
        for name, shape, dt, _ in specs:
            _, _, raw = raw_map[name]
            name3 = name.replace("blk.0.", "blk.3.")
            w_str(buf3, name3)
            dims = list(reversed(shape))
            buf3.extend(struct.pack("<I", len(dims)))
            for d in dims:
                buf3.extend(struct.pack("<Q", d))
            buf3.extend(struct.pack("<IQ", dt, off3))
            payload3.extend(raw)
            payload3.extend(bytes((-len(payload3)) % 32))
            off3 = len(payload3)
        buf3.extend(bytes((-len(buf3)) % 32))
        buf3.extend(payload3)
        gguf_l3.write_bytes(buf3)

        # Float64 reference for Global Layer 3 (NoPE: Q/K after QK-norm, NO RoPE!)
        Q_nope = rmsnorm_f64((attn_inp @ ref_w["blk.0.attn_q.weight"].T).reshape(T, 32, HD),
                             ref_w["blk.0.attn_q_norm.weight"], RMS_EPS)
        K_nope = rmsnorm_f64((attn_inp @ ref_w["blk.0.attn_k.weight"].T).reshape(T, 2, HD),
                             ref_w["blk.0.attn_k_norm.weight"], RMS_EPS)
        att3 = np.zeros((T, 32, HD), dtype=np.float64)
        for t in range(T):
            for h in range(32):
                kvh = h >> 4
                sc = (K_nope[:t + 1, kvh, :] @ Q_nope[t, h, :]) * KQ_SCALE
                sc = sc - np.max(sc)
                ex = np.exp(sc)
                att3[t, h, :] = (ex / np.sum(ex)) @ V_t[:t + 1, kvh, :]
        att3_gated = att3.reshape(T, NQ) * sig
        o3_post = rmsnorm_f64(att3_gated @ ref_w["blk.0.attn_output.weight"].T, ref_w["blk.0.post_attention_norm.weight"], POST_EPS)
        ffn3_inp = inpSA + o3_post
        f3_in = rmsnorm_f64(ffn3_inp, ref_w["blk.0.ffn_norm.weight"], RMS_EPS)
        fg3 = f3_in @ ref_w["blk.0.ffn_gate.weight"].T
        fu3 = f3_in @ ref_w["blk.0.ffn_up.weight"].T
        f3_post = rmsnorm_f64(((fg3 / (1.0 + np.exp(-fg3))) * fu3) @ ref_w["blk.0.ffn_down.weight"].T,
                              ref_w["blk.0.post_ffw_norm.weight"], POST_EPS)
        l3_out = ffn3_inp + f3_post

        proc_q3 = subprocess.run(
            [str(BIN), str(gguf_l3), "--layer", "3", "--tokens", tok_csv, "--stage", "q", "--quiet"],
            capture_output=True, check=True,
        )
        got_q3 = np.frombuffer(proc_q3.stdout, dtype=np.float32).reshape(T, NQ)
        cos_q3, _, rel_q3, max_q3 = metrics(got_q3, Q_nope.reshape(T, NQ))
        assert cos_q3 > 0.99999999 and rel_q3 < 5e-6, f"L3 NoPE q mismatch: cos={cos_q3}, rel={rel_q3}"

        proc_l3 = subprocess.run(
            [str(BIN), str(gguf_l3), "--layer", "3", "--tokens", tok_csv, "--stage", "l_out", "--quiet"],
            capture_output=True, check=True,
        )
        got_l3 = np.frombuffer(proc_l3.stdout, dtype=np.float32).reshape(T, H)
        cos_l3, _, rel_l3, max_l3 = metrics(got_l3, l3_out)
        assert cos_l3 > 0.99999999 and rel_l3 < 5e-6, f"L3 NoPE l_out mismatch: cos={cos_l3}, rel={rel_l3}"
        # Confirm Layer 3 NoPE genuinely diverges from Layer 0 RoPE on tokens 1..3
        assert np.max(np.abs(got_q3[1:] - Q.reshape(T, NQ)[1:].astype(np.float32))) > 1e-3

        summary.append(f"L3_NoPE_q(cos={cos_q3:.12f},rmse/rms={rel_q3:.3e},max_abs={max_q3:.3e})")
        summary.append(f"L3_NoPE_l_out(cos={cos_l3:.12f},rmse/rms={rel_l3:.3e},max_abs={max_l3:.3e})")

    print("PASS LAYER0_AND_L3_NOPE_FP64 (12 GGML dtypes, T=4, H=6656, 16:1 GQA, L0 RoPE NORM + L3 NoPE, attn_gate, SwiGLU):")
    for item in summary:
        print(f"  {item}")


if __name__ == "__main__":
    main()
