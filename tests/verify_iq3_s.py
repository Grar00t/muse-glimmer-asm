#!/usr/bin/env python3
"""Bit-exact verification of build/mg-iq3s-dequant (GGML_TYPE_IQ3_S, raw_id=21)."""

import json
import os
import struct
import subprocess
from pathlib import Path
import numpy as np

from _common import (
    REPO,
    call_ggml_dequant,
    compare_f32_bit_exact,
    read_real_gguf_blocks,
    run_asm_dequant,
)

BIN = REPO / "build" / "mg-iq3s-dequant"
TABLES = json.loads((REPO / "build" / "mg_iq_tables.json").read_text(encoding="utf-8"))
GRID = np.array(TABLES["iq3s_grid"]["values"], dtype=np.uint32).view(np.uint8).reshape(512, 4).astype(np.float32)
KMASK = np.array(TABLES["kmask_iq2xs"]["values"], dtype=np.uint8)
MUSE_ENV = os.environ.get("MUSE_GGUF", "")


def ref_dequant_iq3_s(raw_bytes: bytes) -> np.ndarray:
    nb = len(raw_bytes) // 110
    out = np.empty((nb, 256), dtype=np.float32)
    fp1 = np.float32(1.0)
    fm1 = np.float32(-1.0)
    with np.errstate(invalid="ignore"):
        for i in range(nb):
            blk = memoryview(raw_bytes)[i * 110:(i + 1) * 110]
            d = np.frombuffer(blk[0:2], dtype=np.float16)[0].astype(np.float32)
            qs = blk[2:66]
            qh = blk[66:74]
            signs = blk[74:106]
            scales = blk[106:110]
            pos = 0
            for ib32 in range(8):
                sb = scales[ib32 >> 1]
                nib = (sb >> 4) if (ib32 & 1) else (sb & 0x0f)
                db = np.float32(d * np.float32(1 + 2 * nib))
                qhb = qh[ib32]
                for l in range(4):
                    idx1 = qs[ib32 * 8 + 2 * l + 0] | ((qhb << (8 - 2 * l)) & 256)
                    idx2 = qs[ib32 * 8 + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 256)
                    g1 = GRID[idx1]
                    g2 = GRID[idx2]
                    sbyte = signs[ib32 * 4 + l]
                    sgn1 = np.where((sbyte & KMASK[:4]) != 0, fm1, fp1).astype(np.float32)
                    sgn2 = np.where((sbyte & KMASK[4:]) != 0, fm1, fp1).astype(np.float32)
                    out[i, pos:pos + 4] = (db * g1) * sgn1
                    out[i, pos + 4:pos + 8] = (db * g2) * sgn2
                    pos += 8
    return out


def run_check(label: str, raw_bytes: bytes) -> None:
    got = run_asm_dequant(BIN, raw_bytes, 256)
    exp = ref_dequant_iq3_s(raw_bytes)
    compare_f32_bit_exact(f"IQ3_S/{label}/numpy", got, exp)

    ggml_out = call_ggml_dequant("dequantize_row_iq3_s", raw_bytes, got.size)
    ggml_tag = "skip"
    if ggml_out is not None:
        compare_f32_bit_exact(f"IQ3_S/{label}/libggml", got, ggml_out.reshape(-1, 256), strict_nan_sign=False)
        ggml_tag = "bit_exact"
    print(f"PASS IQ3_S {label}: blocks={got.shape[0]} elems={got.size} numpy=bit_exact libggml={ggml_tag}")


def make_edge_blocks() -> bytes:
    d_bits = [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7e00]
    rng = np.random.default_rng(789)
    return b"".join(struct.pack("<H", db) + rng.integers(0, 256, size=108, dtype=np.uint8).tobytes() for db in d_bits)


def main() -> None:
    run_check("synthetic_edges", make_edge_blocks())
    if MUSE_ENV and Path(MUSE_ENV).is_file():
        desc, raw_real = read_real_gguf_blocks(Path(MUSE_ENV), 21, 110, 256, 128)
        if raw_real:
            print(f"REAL_SAMPLE IQ3_S tensor={desc}")
            run_check("muse_real", raw_real)
    else:
        print("SKIP IQ3_S real sample (set MUSE_GGUF to enable)")

    neg = subprocess.run([str(BIN)], input=b"\x00" * 17, capture_output=True, check=False)
    if neg.returncode != 1:
        raise SystemExit(f"FAIL IQ3_S negative_control: rc={neg.returncode}")
    print("PASS IQ3_S negative_control: truncated_block rc=1")


if __name__ == "__main__":
    main()
