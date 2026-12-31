#!/usr/bin/env python3
"""Verify exact SWA-2048 ring-buffer wrap & eviction (cur_pos > 2048) + Global > 2048
on the ACTUAL assembled x86-64 code of build/muse_run.o (kv_write_rows + attention_gqa16).

Links build/muse_run.o directly (redefining _start via objcopy) into a minimal C harness
and drives 2,060 real steps (cur_pos = 0..2059), checking:
  1. Local SWA=2048: canary spikes at pos 0..11 are visible at cur_pos=2047 (window [0..2047]),
     then evicted and overwritten in ring slots 0..11 for cur_pos=2048..2059;
     relative scores[0..2047] indexing never overflows; exact fp64 parity (< 5e-6 rmse/rms).
  2. Global NoPE: all 2,060 positions [0..2059] remain visible with zero wrapping, exact fp64 parity.
"""

import ctypes
import math
import subprocess
import tempfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
N_STEPS = 2060
SWA_WIN = 2048
NQ_HEADS = 32
NKV_HEADS = 2
HD = 128
CHECK_POSITIONS = [0, 15, 2047, 2048, 2055, 2059]

HARNESS_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern float *scores_mmap_ptr;
extern uint64_t cur_pos;
extern uint64_t ntok;
extern uint64_t kv_cur_base;
extern uint64_t kv_cur_cap;
extern uint64_t kv_cur_global;

extern float qbuf[];
extern float kbuf[];
extern float vbuf[];
extern float att[];

extern void attention_gqa16(void);

static inline void call_kv_write_rows(uint64_t pos, void *kv_base, uint64_t kv_cap, uint32_t is_global) {
    register uint64_t r8  __asm__("r8")  = pos;
    register uint64_t r9  __asm__("r9")  = (uint64_t)kv_base;
    register uint64_t r10 __asm__("r10") = kv_cap;
    register uint64_t r11 __asm__("r11") = (uint64_t)is_global;
    __asm__ __volatile__(
        "call kv_write_rows\n\t"
        : "+r"(r8), "+r"(r9), "+r"(r10), "+r"(r11)
        :
        : "rax", "rcx", "rdx", "rsi", "rdi", "memory", "cc"
    );
}

int run_swa_wrap_sim(
    const float *Q_all,      /* [n_steps, 32, 128] */
    const float *K_all,      /* [n_steps,  2, 128] */
    const float *V_all,      /* [n_steps,  2, 128] */
    int n_steps,
    int is_global,
    int kv_cap,
    const int *check_pos,
    int n_checks,
    float *att_out           /* [n_checks, 32, 128] */
) {
    size_t kv_bytes = (size_t)kv_cap * 2ULL * 1024ULL;
    void *kv_mem = calloc(1, kv_bytes);
    if (!kv_mem) return 1;

    /* Allocate exact scores buffer with redzone sentinel right after capacity */
    int score_cap = is_global ? kv_cap : 2048;
    float *scores_buf = (float *)malloc(((size_t)score_cap + 64) * sizeof(float));
    if (!scores_buf) { free(kv_mem); return 2; }
    for (int i = 0; i < score_cap + 64; ++i) scores_buf[i] = 123456.0f;

    scores_mmap_ptr = scores_buf;
    kv_cur_base     = (uint64_t)kv_mem;
    kv_cur_cap      = (uint64_t)kv_cap;
    kv_cur_global   = (uint64_t)is_global;
    ntok            = 1;

    int chk_idx = 0;
    for (int pos = 0; pos < n_steps; ++pos) {
        cur_pos = (uint64_t)pos;
        memcpy(kbuf, K_all + (size_t)pos * 256ULL, 256ULL * sizeof(float));
        memcpy(vbuf, V_all + (size_t)pos * 256ULL, 256ULL * sizeof(float));
        call_kv_write_rows((uint64_t)pos, kv_mem, (uint64_t)kv_cap, (uint32_t)is_global);

        if (chk_idx < n_checks && check_pos[chk_idx] == pos) {
            memcpy(qbuf, Q_all + (size_t)pos * 4096ULL, 4096ULL * sizeof(float));
            attention_gqa16();
            memcpy(att_out + (size_t)chk_idx * 4096ULL, att, 4096ULL * sizeof(float));
            /* Verify scores redzone sentinel was never overwritten (proves relative j indexing) */
            for (int z = 0; z < 64; ++z) {
                if (scores_buf[score_cap + z] != 123456.0f) {
                    free(scores_buf);
                    free(kv_mem);
                    return 99;
                }
            }
            chk_idx++;
        }
    }

    free(scores_buf);
    free(kv_mem);
    return 0;
}
"""


def ref_attention_f64(Q_step, K_all, V_all, pos, is_global):
    s_start = 0 if is_global else max(0, pos - (SWA_WIN - 1))
    K_win = K_all[s_start:pos + 1].astype(np.float64)   # [W, 2, 128]
    V_win = V_all[s_start:pos + 1].astype(np.float64)   # [W, 2, 128]
    Q = Q_step.astype(np.float64)                       # [32, 128]
    scale = 1.0 / math.sqrt(float(HD))
    out = np.zeros((NQ_HEADS, HD), dtype=np.float64)
    for h in range(NQ_HEADS):
        kv_h = h >> 4
        sc = (K_win[:, kv_h, :] @ Q[h]) * scale
        sc = sc - np.max(sc)
        w = np.exp(sc)
        w = w / np.sum(w)
        out[h] = w @ V_win[:, kv_h, :]
    return out


def metrics(got: np.ndarray, ref: np.ndarray):
    g = got.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    diff = g - r
    cos = float(np.dot(g, r) / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-30))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    rms = float(np.sqrt(np.mean(r * r)))
    return cos, rmse / (rms + 1e-30), float(np.max(np.abs(diff)))


def main() -> None:
    rng = np.random.default_rng(20261231)
    Q_all = rng.normal(0.0, 0.35, size=(N_STEPS, NQ_HEADS, HD)).astype(np.float32)
    K_all = rng.normal(0.0, 0.35, size=(N_STEPS, NKV_HEADS, HD)).astype(np.float32)
    V_all = rng.normal(0.0, 0.35, size=(N_STEPS, NKV_HEADS, HD)).astype(np.float32)

    # Plant unmistakable canary spikes at positions 0..11 to prove eviction on SWA wrap
    # and preservation on Global NoPE.
    K_all[:12] = 1.5
    V_all[:12] = -25.0
    Q_all[2047] = 0.6
    Q_all[2048] = 0.6
    Q_all[2055] = 0.6
    Q_all[2059] = 0.6

    with tempfile.TemporaryDirectory(prefix="mg_swa_wrap_") as td:
        td_p = Path(td)
        run_lib_o = td_p / "muse_run_lib.o"
        harness_c = td_p / "harness.c"
        harness_so = td_p / "libswa_harness.so"
        harness_c.write_text(HARNESS_C, encoding="utf-8")

        subprocess.run(
            ["objcopy", "--redefine-sym", "_start=mg_run_unused_start",
             str(REPO / "build" / "muse_run.o"), str(run_lib_o)],
            check=True,
        )
        # Link into a non-PIE test executable? Wait: shared object needs PIC, while
        # muse_run.o uses RIP-relative addressing so a small non-PIE CLI or -shared works!
        # Let's build a standalone C executable (zero PIC issues with static asm symbols).
        driver_c = td_p / "driver.c"
        driver_c.write_text(
            HARNESS_C
            + r"""
#include <stdio.h>
int main(int argc, char **argv) {
    if (argc != 7) return 2;
    const char *f_q = argv[1], *f_k = argv[2], *f_v = argv[3], *f_out = argv[4];
    int is_global = atoi(argv[5]);
    int kv_cap    = atoi(argv[6]);
    int n_steps = 2060;
    int checks[6] = {0, 15, 2047, 2048, 2055, 2059};
    float *Q = malloc((size_t)n_steps * 4096 * sizeof(float));
    float *K = malloc((size_t)n_steps *  256 * sizeof(float));
    float *V = malloc((size_t)n_steps *  256 * sizeof(float));
    float *O = malloc(6ULL * 4096 * sizeof(float));
    FILE *fq = fopen(f_q, "rb"), *fk = fopen(f_k, "rb"), *fv = fopen(f_v, "rb");
    if (!fq || !fk || !fv) return 3;
    if (fread(Q, sizeof(float), (size_t)n_steps * 4096, fq) != (size_t)n_steps * 4096) return 4;
    if (fread(K, sizeof(float), (size_t)n_steps *  256, fk) != (size_t)n_steps *  256) return 5;
    if (fread(V, sizeof(float), (size_t)n_steps *  256, fv) != (size_t)n_steps *  256) return 6;
    fclose(fq); fclose(fk); fclose(fv);
    int rc = run_swa_wrap_sim(Q, K, V, n_steps, is_global, kv_cap, checks, 6, O);
    if (rc != 0) return rc;
    FILE *fo = fopen(f_out, "wb");
    if (!fo) return 7;
    fwrite(O, sizeof(float), 6ULL * 4096, fo);
    fclose(fo);
    free(Q); free(K); free(V); free(O);
    return 0;
}
""",
            encoding="utf-8",
        )
        driver_bin = td_p / "swa_driver"
        subprocess.run(
            ["gcc", "-O2", "-no-pie", str(driver_c), str(run_lib_o),
             str(REPO / "build" / "dequant_lib.o"),
             str(REPO / "build" / "fp16.o"),
             str(REPO / "build" / "mg_iq_tables.o"),
             "-o", str(driver_bin)],
            check=True,
        )

        fq, fk, fv = td_p / "q.f32", td_p / "k.f32", td_p / "v.f32"
        fq.write_bytes(Q_all.tobytes())
        fk.write_bytes(K_all.tobytes())
        fv.write_bytes(V_all.tobytes())

        # Mode A: Local SWA=2048 ring wrap (kv_cap=2048, is_global=0)
        fout_swa = td_p / "out_swa.f32"
        subprocess.run([str(driver_bin), str(fq), str(fk), str(fv), str(fout_swa), "0", "2048"], check=True)
        got_swa = np.frombuffer(fout_swa.read_bytes(), dtype=np.float32).reshape(len(CHECK_POSITIONS), NQ_HEADS, HD)

        # Mode B: Global NoPE full context (kv_cap=2064, is_global=1)
        fout_glob = td_p / "out_glob.f32"
        subprocess.run([str(driver_bin), str(fq), str(fk), str(fv), str(fout_glob), "1", "2064"], check=True)
        got_glob = np.frombuffer(fout_glob.read_bytes(), dtype=np.float32).reshape(len(CHECK_POSITIONS), NQ_HEADS, HD)

    worst_swa_rel = 0.0
    worst_glob_rel = 0.0
    for idx, pos in enumerate(CHECK_POSITIONS):
        ref_s = ref_attention_f64(Q_all[pos], K_all, V_all, pos, is_global=False)
        cos_s, rel_s, max_s = metrics(got_swa[idx], ref_s)
        assert cos_s > 0.9999999 and rel_s < 5e-6, f"SWA mismatch at pos={pos}: cos={cos_s} rel={rel_s} max={max_s}"
        worst_swa_rel = max(worst_swa_rel, rel_s)

        ref_g = ref_attention_f64(Q_all[pos], K_all, V_all, pos, is_global=True)
        cos_g, rel_g, max_g = metrics(got_glob[idx], ref_g)
        assert cos_g > 0.9999999 and rel_g < 5e-6, f"Global mismatch at pos={pos}: cos={cos_g} rel={rel_g} max={max_g}"
        worst_glob_rel = max(worst_glob_rel, rel_g)

    # Explicit canary eviction proof: at pos=2059, SWA must have evicted ALL 12 canary positions (mean ~ 0),
    # while Global NoPE must still strongly attend to the -25.0 canaries (mean << -20)!
    swa_2059_mean = float(np.mean(got_swa[-1]))
    glob_2059_mean = float(np.mean(got_glob[-1]))
    assert abs(swa_2059_mean) < 0.25, f"SWA failed to evict pos 0..11 canaries: mean={swa_2059_mean}"
    assert glob_2059_mean < -20.0, f"Global NoPE lost pos 0..11 canaries: mean={glob_2059_mean}"

    print(
        f"PASS SWA_WRAP_2048 (actual build/muse_run.o kv_write_rows + attention_gqa16, 2060 steps, redzone=CLEAN): "
        f"SWA_worst_rel={worst_swa_rel:.3e} Global_worst_rel={worst_glob_rel:.3e} "
        f"canary_eviction_proof(pos=2059: swa_mean={swa_2059_mean:+.4f}, global_mean={glob_2059_mean:+.4f})"
    )


if __name__ == "__main__":
    main()
