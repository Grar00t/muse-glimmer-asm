#!/usr/bin/env python3
"""End-to-end fp64 verification for build/mg-run (hybrid SWA/Global KV cache + LM head).

Builds a 4-layer Muse-Glimmer GGUF (L0..L2 local SWA + RoPE NORM, L3 global NoPE)
plus output_norm and untied output.weight (with logit_scale=1/sqrt(26) and softcap=20.0),
keeping RAM <1.2 GB by streaming dequantization in the fp64 reference, and verifies:
  1. 1-token prefill -> build/mg_logits.f32 vs fp64 reference (cos=1.000000000000)
  2. Multi-step autoregressive decode (--tokens 1,2 --max-tokens 3, cur_pos=0->2->3->4)
     against fp64 reference AND bit-exact --threads 1 == --threads 4 parity.
"""

import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np

from _common import REPO, call_ggml_dequant

BIN = REPO / "build" / "mg-run"
H = 6656
NQ = 4096
NKV = 256
HD = 128
FF = 19968
RMS_EPS = 1e-5
POST_EPS = 1e-8
ROPE_BASE = 500000.0
LOGIT_SCALE = 1.0 / np.sqrt(26.0)
SOFTCAP = 20.0
KQ_SCALE = 1.0 / np.sqrt(float(HD))


def w_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def make_q2_0_bytes(rng, rows: int, cols: int, scale_f16: float) -> bytes:
    nb = (rows * cols) // 64
    d_u16 = np.float16(scale_f16).view(np.uint16).item()
    d_bytes = struct.pack("<H", d_u16)
    blk = np.empty((nb, 18), dtype=np.uint8)
    blk[:, 0:2] = np.frombuffer(d_bytes, dtype=np.uint8)
    blk[:, 2:18] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
    return blk.tobytes()


def dequant_q2_0_f64(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    out = call_ggml_dequant("dequantize_row_q2_0", raw, int(np.prod(shape)))
    if out is not None:
        return out.reshape(shape).astype(np.float64)
    lut = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = np.ascontiguousarray(arr[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = arr[:, 2:18]
    codes = np.stack([(qs >> sh) & 3 for sh in (0, 2, 4, 6)], axis=2).reshape(-1, 64)
    return (lut[codes] * d).reshape(shape).astype(np.float64)


def matmul_q2_f64(x: np.ndarray, raw: bytes, out_dim: int, in_dim: int) -> np.ndarray:
    """Compute x @ W.T in float64 by chunking rows to keep RAM tiny."""
    row_bytes = (in_dim // 64) * 18
    chunk = 2048
    y = np.empty((x.shape[0], out_dim), dtype=np.float64)
    for r0 in range(0, out_dim, chunk):
        r1 = min(r0 + chunk, out_dim)
        w = dequant_q2_0_f64(raw[r0 * row_bytes : r1 * row_bytes], (r1 - r0, in_dim))
        y[:, r0:r1] = x @ w.T
    return y


def rmsnorm_f64(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    return y * w if w is not None else y


def rope_norm_f64(x: np.ndarray, theta: float) -> np.ndarray:
    T, _nh, hd = x.shape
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
    return cos, rmse / (rms + 1e-30), max_abs


def forward_f64(toks: list[int], raw_q2: dict, norms: dict, n_layers: int, V: int) -> np.ndarray:
    """Streaming-memory float64 reference matching muse-glimmer.cpp (L0..L2 local RoPE, L3 global NoPE)."""
    T = len(toks)
    emb_w = dequant_q2_0_f64(raw_q2["token_embd.weight"], (V, H))
    x = rmsnorm_f64(emb_w[toks], None, RMS_EPS)
    for li in range(n_layers):
        p = f"blk.{li}."
        tag = "glob" if (li % 4) == 3 else "loc"
        inpSA = x.copy()
        attn_inp = rmsnorm_f64(x, norms[p + "attn_norm.weight"], RMS_EPS)
        Q = matmul_q2_f64(attn_inp, raw_q2[f"{tag}_q"], NQ, H).reshape(T, 32, HD)
        K = matmul_q2_f64(attn_inp, raw_q2[f"{tag}_k"], NKV, H).reshape(T, 2, HD)
        V_t = matmul_q2_f64(attn_inp, raw_q2[f"{tag}_v"], NKV, H).reshape(T, 2, HD)
        Q = rmsnorm_f64(Q, norms[p + "attn_q_norm.weight"], RMS_EPS)
        K = rmsnorm_f64(K, norms[p + "attn_k_norm.weight"], RMS_EPS)
        if (li % 4) != 3:
            Q = rope_norm_f64(Q, ROPE_BASE)
            K = rope_norm_f64(K, ROPE_BASE)
        att = np.zeros((T, 32, HD), dtype=np.float64)
        for t in range(T):
            for h in range(32):
                kvh = h >> 4
                sc = (K[:t + 1, kvh, :] @ Q[t, h, :]) * KQ_SCALE
                sc -= np.max(sc)
                ex = np.exp(sc)
                att[t, h, :] = (ex / np.sum(ex)) @ V_t[:t + 1, kvh, :]
        gate = matmul_q2_f64(attn_inp, raw_q2[f"{tag}_gate"], NQ, H)
        att_g = att.reshape(T, NQ) * (1.0 / (1.0 + np.exp(-gate)))
        o_out = matmul_q2_f64(att_g, raw_q2[f"{tag}_o"], H, NQ)
        o_post = rmsnorm_f64(o_out, norms[p + "post_attention_norm.weight"], POST_EPS)
        ffn_inp = inpSA + o_post
        f_in = rmsnorm_f64(ffn_inp, norms[p + "ffn_norm.weight"], RMS_EPS)
        fg = matmul_q2_f64(f_in, raw_q2[f"{tag}_fg"], FF, H)
        fu = matmul_q2_f64(f_in, raw_q2[f"{tag}_fu"], FF, H)
        f_mid = (fg / (1.0 + np.exp(-fg))) * fu
        f_down = matmul_q2_f64(f_mid, raw_q2[f"{tag}_fd"], H, FF)
        f_post = rmsnorm_f64(f_down, norms[p + "post_ffw_norm.weight"], POST_EPS)
        x = ffn_inp + f_post

    h_last = rmsnorm_f64(x[-1:], norms["output_norm.weight"], RMS_EPS)
    logits = matmul_q2_f64(h_last, raw_q2["output.weight"], V, H)[0] * LOGIT_SCALE
    logits = SOFTCAP * np.tanh(logits / SOFTCAP)
    return logits


def main() -> None:
    rng = np.random.default_rng(20261231)
    V = 64
    NL = 4  # L0, L1, L2 (local SWA + RoPE NORM) + L3 (global NoPE)

    # Distinct Q2_0 weight banks for local vs global layers (~270 MB total on disk)
    raw_q2 = {
        "token_embd.weight": make_q2_0_bytes(rng, V, H, 0.05),
        "output.weight":     make_q2_0_bytes(rng, V, H, 0.03),
    }
    for tag in ("loc", "glob"):
        raw_q2[f"{tag}_q"]    = make_q2_0_bytes(rng, NQ, H, 0.004)
        raw_q2[f"{tag}_k"]    = make_q2_0_bytes(rng, NKV, H, 0.004)
        raw_q2[f"{tag}_v"]    = make_q2_0_bytes(rng, NKV, H, 0.004)
        raw_q2[f"{tag}_gate"] = make_q2_0_bytes(rng, NQ, H, 0.004)
        raw_q2[f"{tag}_o"]    = make_q2_0_bytes(rng, H, NQ, 0.004)
        raw_q2[f"{tag}_fg"]   = make_q2_0_bytes(rng, FF, H, 0.003)
        raw_q2[f"{tag}_fu"]   = make_q2_0_bytes(rng, FF, H, 0.003)
        raw_q2[f"{tag}_fd"]   = make_q2_0_bytes(rng, H, FF, 0.003)

    norms = {"output_norm.weight": (1.0 + rng.standard_normal(H) * 0.05).astype(np.float32).astype(np.float64)}
    for li in range(NL):
        p = f"blk.{li}."
        for nm in ("attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"):
            norms[p + nm] = (1.0 + rng.standard_normal(H) * 0.05).astype(np.float32).astype(np.float64)
        norms[p + "attn_q_norm.weight"] = np.full(HD, 1.15, dtype=np.float32).astype(np.float64)
        norms[p + "attn_k_norm.weight"] = np.ones(HD, dtype=np.float32).astype(np.float64)

    # Deduplicate shared local Q2_0 weight blocks via GGUF offsets (valid GGUF v3)
    with tempfile.TemporaryDirectory(prefix="mg_run_fp64_") as td:
        gguf_path = Path(td) / "muse_4l_test.gguf"
        payload = bytearray()
        bank_off = {}

        def add_blob(key: str, raw: bytes) -> int:
            if key not in bank_off:
                bank_off[key] = len(payload)
                payload.extend(raw)
                payload.extend(bytes((-len(payload)) % 32))
            return bank_off[key]

        tensors = [
            ("token_embd.weight", (V, H), 42, add_blob("token_embd.weight", raw_q2["token_embd.weight"])),
            ("output_norm.weight", (H,), 0, add_blob("output_norm.weight", norms["output_norm.weight"].astype(np.float32).tobytes())),
            ("output.weight", (V, H), 42, add_blob("output.weight", raw_q2["output.weight"])),
        ]
        for li in range(NL):
            p = f"blk.{li}."
            tag = "glob" if (li % 4) == 3 else "loc"
            tensors.extend([
                (p + "attn_norm.weight", (H,), 0, add_blob(p + "attn_norm.weight", norms[p + "attn_norm.weight"].astype(np.float32).tobytes())),
                (p + "attn_q.weight", (NQ, H), 42, add_blob(f"{tag}_q", raw_q2[f"{tag}_q"])),
                (p + "attn_k.weight", (NKV, H), 42, add_blob(f"{tag}_k", raw_q2[f"{tag}_k"])),
                (p + "attn_v.weight", (NKV, H), 42, add_blob(f"{tag}_v", raw_q2[f"{tag}_v"])),
                (p + "attn_q_norm.weight", (HD,), 0, add_blob(p + "attn_q_norm.weight", norms[p + "attn_q_norm.weight"].astype(np.float32).tobytes())),
                (p + "attn_k_norm.weight", (HD,), 0, add_blob(p + "attn_k_norm.weight", norms[p + "attn_k_norm.weight"].astype(np.float32).tobytes())),
                (p + "attn_gate.weight", (NQ, H), 42, add_blob(f"{tag}_gate", raw_q2[f"{tag}_gate"])),
                (p + "attn_output.weight", (H, NQ), 42, add_blob(f"{tag}_o", raw_q2[f"{tag}_o"])),
                (p + "post_attention_norm.weight", (H,), 0, add_blob(p + "post_attention_norm.weight", norms[p + "post_attention_norm.weight"].astype(np.float32).tobytes())),
                (p + "ffn_norm.weight", (H,), 0, add_blob(p + "ffn_norm.weight", norms[p + "ffn_norm.weight"].astype(np.float32).tobytes())),
                (p + "ffn_gate.weight", (FF, H), 42, add_blob(f"{tag}_fg", raw_q2[f"{tag}_fg"])),
                (p + "ffn_up.weight", (FF, H), 42, add_blob(f"{tag}_fu", raw_q2[f"{tag}_fu"])),
                (p + "ffn_down.weight", (H, FF), 42, add_blob(f"{tag}_fd", raw_q2[f"{tag}_fd"])),
                (p + "post_ffw_norm.weight", (H,), 0, add_blob(p + "post_ffw_norm.weight", norms[p + "post_ffw_norm.weight"].astype(np.float32).tobytes())),
            ])

        buf = bytearray()
        kvs = [
            ("general.architecture", 8, "muse-glimmer"),
            ("general.alignment", 4, 32),
            ("muse-glimmer.attention.layer_norm_rms_epsilon", 6, RMS_EPS),
            ("muse-glimmer.rope.freq_base", 6, ROPE_BASE),
            ("muse-glimmer.logit_scale", 6, float(LOGIT_SCALE)),
            ("muse-glimmer.final_logit_softcapping", 6, float(SOFTCAP)),
        ]
        buf.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
        for k, vt, val in kvs:
            w_str(buf, k)
            buf.extend(struct.pack("<I", vt))
            if vt == 8:
                w_str(buf, val)
            elif vt == 4:
                buf.extend(struct.pack("<I", val))
            elif vt == 6:
                buf.extend(struct.pack("<f", val))
        for name, shape, dt, off in tensors:
            w_str(buf, name)
            dims = list(reversed(shape))
            buf.extend(struct.pack("<I", len(dims)))
            for d in dims:
                buf.extend(struct.pack("<Q", d))
            buf.extend(struct.pack("<IQ", dt, off))
        buf.extend(bytes((-len(buf)) % 32))
        buf.extend(payload)
        gguf_path.write_bytes(buf)

        # 1. 1-token prefill sanity -> build/mg_logits.f32
        out_logits = REPO / "build" / "mg_logits.f32"
        p1 = subprocess.run(
            [str(BIN), str(gguf_path), "--layers", str(NL), "--tokens", "1",
             "--max-tokens", "1", "--threads", "4", "--out", str(out_logits), "--quiet"],
            capture_output=True, text=True, check=True,
        )
        got1 = np.frombuffer(out_logits.read_bytes(), dtype=np.float32)
        ref1 = forward_f64([1], raw_q2, norms, NL, V)
        cos1, rel1, max1 = metrics(got1, ref1)
        assert got1.shape == (V,)
        assert cos1 > 0.99999999 and rel1 < 5e-6, f"1-tok mismatch: cos={cos1} rel={rel1}"
        assert int(np.argmax(got1)) == int(np.argmax(ref1))
        assert f"next_token_id={int(np.argmax(ref1))}" in p1.stdout

        # 2. Multi-step autoregressive decode (cur_pos=0->2->3->4) + t1 == t4 bit-exact parity
        out_t1 = Path(td) / "logits_t1.f32"
        out_t4 = Path(td) / "logits_t4.f32"
        p_t1 = subprocess.run(
            [str(BIN), str(gguf_path), "--layers", str(NL), "--tokens", "1,2",
             "--max-tokens", "3", "--threads", "1", "--out", str(out_t1), "--quiet"],
            capture_output=True, text=True, check=True,
        )
        p_t4 = subprocess.run(
            [str(BIN), str(gguf_path), "--layers", str(NL), "--tokens", "1,2",
             "--max-tokens", "3", "--threads", "4", "--out", str(out_t4), "--quiet"],
            capture_output=True, text=True, check=True,
        )
        assert p_t1.stdout == p_t4.stdout, f"MT token mismatch: {p_t1.stdout!r} != {p_t4.stdout!r}"
        assert out_t1.read_bytes() == out_t4.read_bytes(), "MT logits t1 != t4 bit-exact!"

        gen_ids = [int(line.split("=")[1]) for line in p_t1.stdout.strip().splitlines()]
        assert len(gen_ids) == 3

        seq = [1, 2]
        for step in range(3):
            ref_step = forward_f64(seq, raw_q2, norms, NL, V)
            pred = int(np.argmax(ref_step))
            assert pred == gen_ids[step], f"step {step} argmax mismatch: {pred} != {gen_ids[step]}"
            if step == 2:
                got3 = np.frombuffer(out_t4.read_bytes(), dtype=np.float32)
                cos3, rel3, max3 = metrics(got3, ref_step)
                assert cos3 > 0.99999999 and rel3 < 5e-6, f"step3 mismatch: cos={cos3} rel={rel3}"
            seq.append(pred)

    print(
        f"PASS MG_RUN_FP64 (4L hybrid SWA+NoPE KV, untied head+softcap): "
        f"1tok(shape={got1.shape},cos={cos1:.12f},rmse/rms={rel1:.3e},max_abs={max1:.3e},argmax={int(np.argmax(got1))},min={float(got1.min()):.4f},mean={float(got1.mean()):.4f},max={float(got1.max()):.4f}) "
        f"3step_kv(ids={gen_ids},cos={cos3:.12f},rmse/rms={rel3:.3e},max_abs={max3:.3e},mt_t1_eq_t4=BIT_EXACT)"
    )


if __name__ == "__main__":
    main()
