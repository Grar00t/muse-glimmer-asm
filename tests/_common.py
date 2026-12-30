"""Shared helpers for bit-exact x86-64 assembly dequantizer verification."""

import ctypes
import mmap
import os
import struct
import subprocess
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent


def find_libggml_base() -> Path | None:
    env = os.environ.get("LLAMA_CPP_DIR")
    roots = []
    if env:
        roots.append(Path(env))
    roots.append(REPO.parent / "llama.cpp")
    roots.append(Path.home() / "Projects" / "llama.cpp")
    for root in roots:
        for pat in (
            "build-cuda/bin/libggml-base.so",
            "build/bin/libggml-base.so",
            "build/ggml/src/libggml-base.so",
            "build-cpu/bin/libggml-base.so",
        ):
            p = root / pat
            if p.is_file():
                return p
    return None


def call_ggml_dequant(sym_name: str, raw_bytes: bytes, n_elems: int) -> np.ndarray | None:
    lib_path = find_libggml_base()
    if lib_path is None:
        return None
    lib = ctypes.CDLL(str(lib_path))
    fn = getattr(lib, sym_name)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None
    src = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
    dst = np.empty(n_elems, dtype=np.float32)
    fn(src.ctypes.data, dst.ctypes.data, ctypes.c_int64(n_elems))
    return dst


def compare_f32_bit_exact(label: str, got: np.ndarray, exp: np.ndarray, strict_nan_sign: bool = True) -> None:
    if got.shape != exp.shape:
        raise SystemExit(f"FAIL {label}: shape {got.shape} != {exp.shape}")
    nan_exp = np.isnan(exp)
    if not np.array_equal(nan_exp, np.isnan(got)):
        raise SystemExit(f"FAIL {label}: NaN mask mismatch")
    non_nan = ~nan_exp
    gb = got[non_nan].view(np.uint32)
    eb = exp[non_nan].view(np.uint32)
    if not np.array_equal(gb, eb):
        bad = int(np.nonzero(gb != eb)[0][0])
        raise SystemExit(f"FAIL {label}: bit mismatch idx={bad} got=0x{gb[bad]:08x} exp=0x{eb[bad]:08x}")
    if strict_nan_sign and np.any(nan_exp):
        if not np.array_equal(got[nan_exp].view(np.uint32) >> 31, exp[nan_exp].view(np.uint32) >> 31):
            raise SystemExit(f"FAIL {label}: NaN sign mismatch")


def run_asm_dequant(bin_path: Path, raw_bytes: bytes, blk_elems: int) -> np.ndarray:
    proc = subprocess.run([str(bin_path)], input=raw_bytes, capture_output=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"FAIL {bin_path.name}: rc={proc.returncode}")
    return np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, blk_elems)


def read_real_gguf_blocks(path: Path, target_dt: int, blk_bytes: int, blk_elems: int, max_blocks: int = 128) -> tuple[str, bytes]:
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def rstr(mm, p):
        n = struct.unpack_from("<Q", mm, p)[0]
        return mm[p + 8:p + 8 + n].decode("utf-8", "replace"), p + 8 + n

    def skip(mm, p, t):
        if t in SZ:
            return p + SZ[t]
        if t == 8:
            return p + 8 + struct.unpack_from("<Q", mm, p)[0]
        if t == 9:
            et, ln = struct.unpack_from("<IQ", mm, p)
            p += 12
            if et in SZ:
                return p + ln * SZ[et]
            for _ in range(ln):
                p = skip(mm, p, et)
            return p
        raise ValueError(f"unsupported gguf value type {t}")

    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        magic, _ver, nt, nkv = struct.unpack_from("<4sIQQ", mm, 0)
        if magic != b"GGUF":
            raise SystemExit(f"FAIL: {path} is not GGUF")
        p, align = 24, 32
        for _ in range(nkv):
            k, p = rstr(mm, p)
            vt = struct.unpack_from("<I", mm, p)[0]
            p += 4
            if k == "general.alignment" and vt == 4:
                align = struct.unpack_from("<I", mm, p)[0] or 32
                p += 4
            else:
                p = skip(mm, p, vt)
        found = None
        for _ in range(nt):
            name, p = rstr(mm, p)
            nd = struct.unpack_from("<I", mm, p)[0]
            p += 4
            dims = struct.unpack_from(f"<{nd}Q", mm, p)
            p += 8 * nd
            dt, off = struct.unpack_from("<IQ", mm, p)
            p += 12
            if dt == target_dt and found is None:
                ne = 1
                for d in dims:
                    ne *= d
                found = (name, off, ne // blk_elems)
        ds = (p + align - 1) // align * align
        if not found:
            return "", b""
        name, off, nb = found
        take = min(max_blocks, nb)
        return f"{name} ({take}/{nb})", bytes(mm[ds + off:ds + off + take * blk_bytes])
