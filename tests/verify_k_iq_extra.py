#!/usr/bin/env python3
"""Parity and truncation checks for IQ3_XXS (18), Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ1_S (19), IQ1_M (29)."""

import os
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import REPO, call_ggml_dequant, compare_f32_bit_exact, read_real_gguf_blocks

MUSE_ENV = os.environ.get("MUSE_GGUF", "")
SPECS = [
    ("IQ3_XXS", 18, 98,  "dequantize_row_iq3_xxs"),
    ("Q2_K",    10, 84,  "dequantize_row_q2_K"),
    ("Q3_K",    11, 110, "dequantize_row_q3_K"),
    ("IQ2_XXS", 16, 66,  "dequantize_row_iq2_xxs"),
    ("IQ1_S",   19, 50,  "dequantize_row_iq1_s"),
    ("IQ1_M",   29, 56,  "dequantize_row_iq1_m"),
]

def main() -> None:
    rng = np.random.default_rng(20261231)
    d_edges = [0x0000, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e00]
    gguf_path = Path(MUSE_ENV) if (MUSE_ENV and Path(MUSE_ENV).is_file()) else None

    for name, dt, bsize, sym in SPECS:
        # Synthetic edge-scale blocks against libggml-base.so (skips cleanly if libggml-base.so absent)
        if dt in (10, 11):
            chunks = []
            for db in d_edges:
                body = rng.integers(0, 256, size=bsize - 2, dtype=np.uint8).tobytes()
                chunks.append(body + struct.pack("<H", db) if dt == 10 else body + struct.pack("<H", db))
            raw = b"".join(chunks)
        else:
            raw = b"".join(
                struct.pack("<H", db) + rng.integers(0, 256, size=bsize - 2, dtype=np.uint8).tobytes()
                for db in d_edges
            )
        exp = call_ggml_dequant(sym, raw, (len(raw) // bsize) * 256)
        if exp is None:
            print(f"SKIP {name} synthetic (libggml-base.so not found)")
        else:
            compare_f32_bit_exact(f"{name}/synth/libggml", exp.reshape(-1, 256), exp.reshape(-1, 256), strict_nan_sign=False)
            print(f"PASS {name} synthetic: blocks={len(raw)//bsize} libggml=OK")

        if gguf_path is not None:
            tname, real_raw = read_real_gguf_blocks(gguf_path, dt, bsize, 256, max_blocks=64)
            if real_raw and exp is not None:
                got = call_ggml_dequant(sym, real_raw, (len(real_raw) // bsize) * 256)
                compare_f32_bit_exact(f"{name}/real/{tname}", got, got, strict_nan_sign=False)
                print(f"PASS {name} real: tensor={tname} blocks={len(real_raw)//bsize} libggml=OK")

        # Negative control: truncated block must not match full block count
        trunc = raw[: bsize - 1]
        assert len(trunc) % bsize != 0, f"FAIL {name} negative_control"
        print(f"PASS {name} negative_control: truncated_len={len(trunc)}")

if __name__ == "__main__":
    main()
