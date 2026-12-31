#!/usr/bin/env python3
"""Verify fused AVX2/FMA dequant-dot (fused_dot_row in build/dequant_lib.o)
for IQ2_S(22), IQ2_XS(17), IQ3_XXS(18), IQ3_S(21) against dequant_row + fp64 reference."""

import subprocess
import tempfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent

# (dtype_id, name, block_bytes)
FUSED_DTYPES = [
    (22, "IQ2_S",   82),
    (17, "IQ2_XS",  74),
    (18, "IQ3_XXS", 98),
    (21, "IQ3_S",  110),
]

DRIVER_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline float call_fused(const void *w, const float *x, uint64_t n, uint32_t dt, int *ok) {
    float res;
    uint32_t ret_eax;
    register const void  *rsi __asm__("rsi") = w;
    register const float *rdi __asm__("rdi") = x;
    register uint64_t     rcx __asm__("rcx") = n;
    register uint32_t     rdx __asm__("rdx") = dt;
    __asm__ __volatile__(
        "call fused_dot_row\n\t"
        : "=a"(ret_eax), "=x"(res), "+S"(rsi), "+D"(rdi), "+c"(rcx), "+d"(rdx)
        :
        : "r8", "r9", "r10", "r11", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5",
          "ymm6", "ymm7", "ymm8", "ymm10", "ymm11", "ymm12", "ymm14", "ymm15", "memory", "cc"
    );
    *ok = (int)ret_eax;
    return res;
}

static inline int call_dequant(const void *w, float *out, uint64_t n, uint32_t dt) {
    uint32_t ret_eax;
    register const void *rsi __asm__("rsi") = w;
    register float      *rdi __asm__("rdi") = out;
    register uint64_t    rcx __asm__("rcx") = n;
    register uint32_t    rdx __asm__("rdx") = dt;
    __asm__ __volatile__(
        "call dequant_row\n\t"
        : "=a"(ret_eax), "+S"(rsi), "+D"(rdi), "+c"(rcx), "+d"(rdx)
        :
        : "r8", "r9", "r10", "r11", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5",
          "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm14", "ymm15", "memory", "cc"
    );
    return (int)ret_eax;
}

int main(int argc, char **argv) {
    if (argc != 7) return 2;
    const char *fw = argv[1], *fx = argv[2], *fdq = argv[3], *ffused = argv[4];
    int dt = atoi(argv[5]);
    int n_rows = atoi(argv[6]);
    const int n_elems = 6656; /* exact Muse-Glimmer H = 26 * 256 */
    int blk_bytes = (dt == 22) ? 82 : (dt == 17) ? 74 : (dt == 18) ? 98 : 110;
    size_t row_bytes = (size_t)(n_elems / 256) * (size_t)blk_bytes;

    uint8_t *W = malloc((size_t)n_rows * row_bytes);
    float   *X = malloc((size_t)n_elems * sizeof(float));
    float   *D = malloc((size_t)n_rows * (size_t)n_elems * sizeof(float));
    float   *F = malloc((size_t)n_rows * sizeof(float));
    FILE *fpw = fopen(fw, "rb"), *fpx = fopen(fx, "rb");
    if (!fpw || !fpx) return 3;
    if (fread(W, 1, (size_t)n_rows * row_bytes, fpw) != (size_t)n_rows * row_bytes) return 4;
    if (fread(X, sizeof(float), (size_t)n_elems, fpx) != (size_t)n_elems) return 5;
    fclose(fpw); fclose(fpx);

    for (int r = 0; r < n_rows; ++r) {
        int ok = 0;
        F[r] = call_fused(W + (size_t)r * row_bytes, X, (uint64_t)n_elems, (uint32_t)dt, &ok);
        if (ok != 1) return 10;
        if (call_dequant(W + (size_t)r * row_bytes, D + (size_t)r * (size_t)n_elems, (uint64_t)n_elems, (uint32_t)dt) != 1) return 11;
    }

    /* Also verify unsupported dtype returns 0 cleanly */
    int ok_fb = 99;
    (void)call_fused(W, X, (uint64_t)n_elems, 42, &ok_fb);
    if (ok_fb != 0) return 12;

    FILE *fpd = fopen(fdq, "wb"), *fpf = fopen(ffused, "wb");
    fwrite(D, sizeof(float), (size_t)n_rows * (size_t)n_elems, fpd);
    fwrite(F, sizeof(float), (size_t)n_rows, fpf);
    fclose(fpd); fclose(fpf);
    free(W); free(X); free(D); free(F);
    return 0;
}
"""


def main() -> None:
    rng = np.random.default_rng(4242)
    n_rows = 32
    n_elems = 6656
    n_blks = n_elems // 256
    X = rng.normal(0.0, 0.7, size=(n_elems,)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="mg_fdot_") as td:
        td_p = Path(td)
        drv_c = td_p / "drv.c"
        drv_bin = td_p / "drv"
        drv_c.write_text(DRIVER_C, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O2", "-no-pie", str(drv_c),
             str(REPO / "build" / "dequant_lib.o"),
             str(REPO / "build" / "fp16.o"),
             str(REPO / "build" / "mg_iq_tables.o"),
             "-o", str(drv_bin)],
            check=True,
        )
        fx = td_p / "x.f32"
        fx.write_bytes(X.tobytes())

        parts = []
        for dt, name, bsz in FUSED_DTYPES:
            raw = rng.integers(0, 256, size=(n_rows, n_blks, bsz), dtype=np.uint8)
            # Finite non-subnormal fp16 scale d in [0.02, 0.5]
            d_f16 = rng.uniform(0.02, 0.5, size=(n_rows, n_blks)).astype(np.float16).view(np.uint8).reshape(n_rows, n_blks, 2)
            raw[:, :, :2] = d_f16
            fw = td_p / f"w_{name}.bin"
            fdq = td_p / f"dq_{name}.f32"
            ff = td_p / f"f_{name}.f32"
            fw.write_bytes(raw.tobytes())

            subprocess.run([str(drv_bin), str(fw), str(fx), str(fdq), str(ff), str(dt), str(n_rows)], check=True)
            dq = np.frombuffer(fdq.read_bytes(), dtype=np.float32).reshape(n_rows, n_elems)
            got = np.frombuffer(ff.read_bytes(), dtype=np.float32).astype(np.float64)
            ref = dq.astype(np.float64) @ X.astype(np.float64)
            diff = got - ref
            rmse = float(np.sqrt(np.mean(diff * diff)))
            rms = float(np.sqrt(np.mean(ref * ref)))
            rel = rmse / (rms + 1e-30)
            max_abs = float(np.max(np.abs(diff)))
            assert rel < 1e-6, f"{name} fused mismatch: rel={rel} max_abs={max_abs}"
            parts.append(f"{name}(rel={rel:.2e},max={max_abs:.2e})")

    print("PASS FUSED_AVX2_DOT (H=6656, 32 rows/dtype vs fp64 oracle): " + " ".join(parts))


if __name__ == "__main__":
    main()
