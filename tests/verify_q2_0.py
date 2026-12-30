#!/usr/bin/env python3
"""Bit-exact verification of build/mg-q2-dequant (GGML_TYPE_Q2_0, raw_id=42)."""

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

BIN = REPO / "build" / "mg-q2-dequant"
MUSE_ENV = os.environ.get("MUSE_GGUF", "")
LUT = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32)


def ref_dequant(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 18)
    d = np.ascontiguousarray(arr[:, 0:2]).view(np.float16).astype(np.float32).reshape(-1, 1)
    qs = arr[:, 2:18]
    codes = np.stack([(qs >> sh) & 3 for sh in (0, 2, 4, 6)], axis=2).reshape(-1, 64)
    with np.errstate(invalid="ignore"):
        return (LUT[codes] * d).astype(np.float32)


def run_check(label: str, raw_bytes: bytes) -> None:
    got = run_asm_dequant(BIN, raw_bytes, 64)
    exp = ref_dequant(raw_bytes)
    compare_f32_bit_exact(f"Q2_0/{label}/numpy", got, exp)

    ggml_out = call_ggml_dequant("dequantize_row_q2_0", raw_bytes, got.size)
    ggml_tag = "skip"
    if ggml_out is not None:
        compare_f32_bit_exact(f"Q2_0/{label}/libggml", got, ggml_out.reshape(-1, 64), strict_nan_sign=False)
        ggml_tag = "bit_exact"
    print(f"PASS Q2_0 {label}: blocks={got.shape[0]} elems={got.size} numpy=bit_exact libggml={ggml_tag}")


def make_edge_blocks() -> bytes:
    d_bits = [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e00]
    rng = np.random.default_rng(42)
    chunks = [struct.pack("<H", db) + rng.integers(0, 256, size=16, dtype=np.uint8).tobytes() for db in d_bits]
    chunks.append(struct.pack("<H", 0x3c00) + bytes([0xE4] * 16))
    return b"".join(chunks)


def main() -> None:
    run_check("synthetic_edges", make_edge_blocks())
    if MUSE_ENV and Path(MUSE_ENV).is_file():
        desc, raw_real = read_real_gguf_blocks(Path(MUSE_ENV), 42, 18, 64, 256)
        if raw_real:
            print(f"REAL_SAMPLE Q2_0 tensor={desc}")
            run_check("muse_real", raw_real)
    else:
        print("SKIP Q2_0 real sample (set MUSE_GGUF to enable)")

    neg = subprocess.run([str(BIN)], input=b"\x00" * 5, capture_output=True, check=False)
    if neg.returncode != 1:
        raise SystemExit(f"FAIL Q2_0 negative_control: rc={neg.returncode}")
    print("PASS Q2_0 negative_control: truncated_block rc=1")


if __name__ == "__main__":
    main()
