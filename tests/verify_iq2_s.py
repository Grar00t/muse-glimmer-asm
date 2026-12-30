#!/usr/bin/env python3
"""Bit-exact verification of build/mg-iq2s-dequant (GGML_TYPE_IQ2_S, raw_id=22)."""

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

BIN = REPO / "build" / "mg-iq2s-dequant"
TABLES = json.loads((REPO / "build" / "mg_iq_tables.json").read_text(encoding="utf-8"))
GRID = np.array(TABLES["iq2s_grid"]["values"], dtype=np.uint64).view(np.uint8).reshape(1024, 8).astype(np.float32)
KMASK = np.array(TABLES["kmask_iq2xs"]["values"], dtype=np.uint8)
MUSE_ENV = os.environ.get("MUSE_GGUF", "")


def ref_dequant_iq2_s(raw_bytes: bytes) -> np.ndarray:
    nb = len(raw_bytes) // 82
    out = np.empty((nb, 256), dtype=np.float32)
    f05 = np.float32(0.5)
    f025 = np.float32(0.25)
    fp1 = np.float32(1.0)
    fm1 = np.float32(-1.0)
    with np.errstate(invalid="ignore"):
        for i in range(nb):
            blk = memoryview(raw_bytes)[i * 82:(i + 1) * 82]
            d = np.frombuffer(blk[0:2], dtype=np.float16)[0].astype(np.float32)
            qs = blk[2:34]
            signs = blk[34:66]
            qh = blk[66:74]
            scales = blk[74:82]
            pos = 0
            for ib32 in range(8):
                sb = scales[ib32]
                db0 = np.float32(np.float32(d * np.float32(f05 + np.float32(sb & 0x0f))) * f025)
                db1 = np.float32(np.float32(d * np.float32(f05 + np.float32(sb >> 4))) * f025)
                qhb = qh[ib32]
                for l in range(4):
                    dl = db0 if l < 2 else db1
                    idx = qs[ib32 * 4 + l] | ((qhb << (8 - 2 * l)) & 0x300)
                    g = GRID[idx]
                    sbyte = signs[ib32 * 4 + l]
                    sgn = np.where((sbyte & KMASK) != 0, fm1, fp1).astype(np.float32)
                    out[i, pos:pos + 8] = (dl * g) * sgn
                    pos += 8
    return out


def run_check(label: str, raw_bytes: bytes) -> None:
    got = run_asm_dequant(BIN, raw_bytes, 256)
    exp = ref_dequant_iq2_s(raw_bytes)
    compare_f32_bit_exact(f"IQ2_S/{label}/numpy", got, exp)

    ggml_out = call_ggml_dequant("dequantize_row_iq2_s", raw_bytes, got.size)
    ggml_tag = "skip"
    if ggml_out is not None:
        compare_f32_bit_exact(f"IQ2_S/{label}/libggml", got, ggml_out.reshape(-1, 256), strict_nan_sign=False)
        ggml_tag = "bit_exact"
    print(f"PASS IQ2_S {label}: blocks={got.shape[0]} elems={got.size} numpy=bit_exact libggml={ggml_tag}")


def make_edge_blocks() -> bytes:
    d_bits = [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x7e00]
    rng = np.random.default_rng(123)
    return b"".join(struct.pack("<H", db) + rng.integers(0, 256, size=80, dtype=np.uint8).tobytes() for db in d_bits)


def main() -> None:
    run_check("synthetic_edges", make_edge_blocks())
    if MUSE_ENV and Path(MUSE_ENV).is_file():
        desc, raw_real = read_real_gguf_blocks(Path(MUSE_ENV), 22, 82, 256, 128)
        if raw_real:
            print(f"REAL_SAMPLE IQ2_S tensor={desc}")
            run_check("muse_real", raw_real)
    else:
        print("SKIP IQ2_S real sample (set MUSE_GGUF to enable)")

    neg = subprocess.run([str(BIN)], input=b"\x00" * 17, capture_output=True, check=False)
    if neg.returncode != 1:
        raise SystemExit(f"FAIL IQ2_S negative_control: rc={neg.returncode}")
    print("PASS IQ2_S negative_control: truncated_block rc=1")


if __name__ == "__main__":
    main()
