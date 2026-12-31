# run.s: Standalone zero-libc x86-64 static ELF full 52-layer inference runner
# for Muse-Glimmer-1.5-30B directly from a GGUF v3 file.
#
# Usage:
#   mg-run <model.gguf> [--tokens ID,...] [--layers 1..52] [--max-ctx N]
#          [--max-tokens N] [--threads 1..64|auto] [--out FILE] [--quiet]
#
# Architecture verified against llama.cpp (rev 2f90a7aab, src/models/muse-glimmer.cpp):
#   - 52 layers, 3:1 Local/Global cadence ([L,L,L,G]*13):
#       Local  (layer % 4 != 3): SWA=2048 ring KV cache + LLAMA_ROPE_TYPE_NORM (theta=500000)
#       Global (layer % 4 == 3): Full causal KV cache (max_ctx) + NoPE (RoPE skipped)
#   - H=6656, NQ=4096 (32x128), NKV=256 (2x128, 16:1 GQA), FF=19968 (SwiGLU)
#   - Weightless embd_norm -> pre-norm -> QKV -> QK-norm -> RoPE/NoPE -> kv_write_rows
#     -> 16:1 GQA SDPA (relative SWA score index j) -> sigmoid(attn_gate @ attn_inp)
#     -> o_proj -> post_attention_norm(1e-8) + residual -> ffn_norm -> SwiGLU
#     -> post_ffw_norm(1e-8) + residual
#   - Final output_norm -> untied output.weight (202048 x 6656) * logit_scale
#     -> tanh softcap (20.0) -> dump logits to --out (default build/mg_logits.f32)
#
# Exit codes: 0=ok, 64=usage, 65=bad tokens, 72=missing AVX2/FMA/OS_YMM, 74=bad GGUF/IO

.intel_syntax noprefix

.equ N_LAYERS,       52
.equ LAYER_STRIDE,   256            # 15 * 16 B slots + 16 B metadata
.equ SLOT_STRIDE,    16             # +0: u64 ptr, +8: u32 dtype, +12: u32 seen
.equ META_KV_BASE,   240            # +240: u64 kv_base
.equ META_IS_GLOBAL, 248            # +248: u32 is_global (layer_idx % 4 == 3)
.equ META_KV_CAP,    252            # +252: u32 kv_cap (2048 local / max_ctx global)
.equ VOCAB_SIZE,     202048
.equ H_DIM,          6656
.equ LOGITS_BYTES,   VOCAB_SIZE * 4

.equ H,              6656
.equ NQ,             4096           # 32 heads x 128
.equ NKV,            256            # 2 kv heads x 128
.equ HD,             128
.equ FF,             19968
.equ TMAX,           16             # max tokens per prefill batch
.equ SWA_WIN,        2048           # local sliding window (power of 2)
.equ SWA_MASK,       2047
.equ MAX_THREADS,    64
.equ WORKER_BYTES,   131072         # 128 KiB/worker: [0..86015]=rowbuf, [98304..131071]=stack

# Per-layer slot indices (0..14)
.equ S_ANORM,        0
.equ S_WQ,           1
.equ S_WK,           2
.equ S_WV,           3
.equ S_QNORM,        4
.equ S_KNORM,        5
.equ S_AGATE,        6
.equ S_WO,           7
.equ S_APNORM,       8
.equ S_FNORM,        9
.equ S_FGATE,        10
.equ S_FUP,          11
.equ S_FDOWN,        12
.equ S_FPNORM,       13
.equ S_WQKV,         14
.equ S_COUNT,        15

# Linux x86-64 syscalls & constants
.equ SYS_READ,       0
.equ SYS_WRITE,      1
.equ SYS_OPEN,       2
.equ SYS_CLOSE,      3
.equ SYS_STAT,       4
.equ SYS_FSTAT,      5
.equ SYS_MMAP,       9
.equ SYS_MUNMAP,     11
.equ SYS_CLONE,      56
.equ SYS_EXIT,       60
.equ SYS_GETRUSAGE,  98
.equ SYS_FUTEX,      202
.equ SYS_SCHED_GAFF, 204
.equ SYS_CLOCK_GET,  228
.equ SYS_EXIT_GRP,   231
.equ CLOCK_MONO,     1
.equ RU_MAXRSS_OFF,  32
.equ CLONE_FLAGS,    0x10F00        # CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD
.equ FUTEX_WAIT_P,   128
.equ FUTEX_WAKE_P,   129
.equ O_WR_CREAT,     0x241
.equ MODE_0644,      0x1A4
.equ GGUF_MAGIC,     0x46554747
.equ ISA_REQ,        23             # AVX(1)|AVX2(2)|FMA(4)|OS_YMM(16)

.macro SAY fd, m
    mov     edi, \fd
    lea     rsi, [rip + \m]
    mov     edx, \m\()_len
    call    write_fd
.endm
.macro LOG m
    cmp     qword ptr [rip + quiet], 0
    jne     99f
    SAY     2, \m
99:
.endm
.macro MSG name, text
\name: .ascii "\text"
.equ \name\()_len, . - \name
.endm

.section .rodata
.balign 16
f_logit_scale:  .double 0.19611613513818404    # 1 / sqrt(26)
f_softcap:      .double 20.0
k_two:          .double 2.0
f_one:          .float 1.0
f_kq_scale:     .float 0.08838834764831845     # 1 / sqrt(128)
f_post_eps:     .float 0.00000001              # 1e-8f (muse-glimmer.cpp:64)
f_def_eps:      .float 0.00001                 # fallback 1e-5f
f_def_rope:     .float 500000.0
f_ninf:         .long 0xFF800000
i_hd:           .long 128

opt_tokens:     .asciz "--tokens"
opt_layers:     .asciz "--layers"
opt_maxctx:     .asciz "--max-ctx"
opt_maxtok:     .asciz "--max-tokens"
opt_threads:    .asciz "--threads"
opt_bench:      .asciz "--bench"
opt_out:        .asciz "--out"
opt_q1:         .asciz "-q"
opt_q2:         .asciz "--quiet"
opt_h1:         .asciz "-h"
opt_h2:         .asciz "--help"
val_auto:       .asciz "auto"
def_out_path:   .asciz "build/mg_logits.f32"
p_self_exe:     .asciz "/proc/self/exe"

kv_align:       .asciz "general.alignment"
kv_eps:         .asciz "muse-glimmer.attention.layer_norm_rms_epsilon"
kv_rope:        .asciz "muse-glimmer.rope.freq_base"
kv_rope_swa:    .asciz "muse-glimmer.rope.freq_base_swa"
kv_lscale:      .asciz "muse-glimmer.logit_scale"
kv_softcap:     .asciz "muse-glimmer.final_logit_softcapping"

gn_embd:        .asciz "token_embd.weight"
gn_onorm:       .asciz "output_norm.weight"
gn_output:      .asciz "output.weight"

sn_anorm:       .asciz "attn_norm.weight"
sn_wq:          .asciz "attn_q.weight"
sn_wk:          .asciz "attn_k.weight"
sn_wv:          .asciz "attn_v.weight"
sn_qnorm:       .asciz "attn_q_norm.weight"
sn_knorm:       .asciz "attn_k_norm.weight"
sn_agate:       .asciz "attn_gate.weight"
sn_wo:          .asciz "attn_output.weight"
sn_apnorm:      .asciz "post_attention_norm.weight"
sn_apnorm_alt:  .asciz "attn_post_norm.weight"
sn_fnorm:       .asciz "ffn_norm.weight"
sn_fgate:       .asciz "ffn_gate.weight"
sn_fup:         .asciz "ffn_up.weight"
sn_fdown:       .asciz "ffn_down.weight"
sn_fpnorm:      .asciz "post_ffw_norm.weight"
sn_fpnorm_alt:  .asciz "ffn_post_norm.weight"
sn_wqkv:        .asciz "attn_qkv.weight"

.balign 8
sn_table:
    .quad sn_anorm, sn_wq, sn_wk, sn_wv, sn_qnorm, sn_knorm, sn_agate
    .quad sn_wo, sn_apnorm, sn_fnorm, sn_fgate, sn_fup, sn_fdown, sn_fpnorm, sn_wqkv

MSG m_usage,   "usage: mg-run <model.gguf> [--tokens ID,...] [--layers 1..52] [--max-ctx N] [--max-tokens N] [--threads 1..64|auto] [--bench] [--out FILE] [--quiet]\n"
MSG m_noisa,   "error: CPU missing required ISA (AVX2 + FMA + OS YMM)\n"
MSG m_io,      "error: cannot open/map GGUF, mmap KV/logits, or write output\n"
MSG m_badgguf, "error: invalid GGUF, missing tensor, or unsupported quant dtype\n"
MSG m_badtok,  "error: need 1..16 token ids < n_vocab (via --tokens CSV or uint32 LE stdin)\n"
MSG m_embd,    "[mg-run] embd + weightless embd_norm (H=6656)\n"
MSG m_layer,   "[mg-run] layer "
MSG m_loc,     " (local SWA=2048 + RoPE NORM)\n"
MSG m_glob,    " (global NoPE)\n"
MSG m_head,    "[mg-run] output_norm + untied output.weight + logit_scale + softcap\n"
MSG m_next,    "next_token_id="
MSG m_b1,      "BENCH binary_bytes="
MSG m_b2,      " mmap_bytes="
MSG m_b3,      " peak_rss_kb="
MSG m_b4,      " threads="
MSG m_b5,      " prefill_tokens="
MSG m_b6,      " prefill_ms="
MSG m_b7,      " decode_tokens="
MSG m_b8,      " decode_ms="
MSG m_b9,      " decode_tok_per_sec="
MSG m_dot,     "."
MSG m_zero,    "0"
MSG m_nl,      "\n"

.section .bss
.balign 64
layer_table:        .skip N_LAYERS * LAYER_STRIDE
global_embd_desc:   .skip SLOT_STRIDE
global_onorm_desc:  .skip SLOT_STRIDE
global_output_desc: .skip SLOT_STRIDE
logits_mmap_ptr:    .skip 8
logits_mmap_len:    .skip 8
kv_pool_ptr:        .skip 8
kv_pool_len:        .skip 8
.globl scores_mmap_ptr, cur_pos, ntok, kv_cur_base, kv_cur_cap, kv_cur_global
.globl qbuf, kbuf, vbuf, att
scores_mmap_ptr:    .skip 8
scores_mmap_len:    .skip 8
layer_idx:          .skip 8
max_ctx:            .skip 8
cur_pos:            .skip 8
nlayers:            .skip 8
max_tokens:         .skip 8
gen_step:           .skip 8
n_vocab:            .skip 8
out_vocab:          .skip 8
ntok:               .skip 8
nthreads:           .skip 8
nworkers:           .skip 8

# Active layer KV metadata (read by attention_gqa16 without clobbering rdi/r12/r15)
kv_cur_base:        .skip 8
kv_cur_cap:         .skip 8
kv_cur_global:      .skip 8
cur_s_start:        .skip 8
cur_n_keys:         .skip 8

# Runtime config / GGUF state
base:               .skip 8
fsize:              .skip 8
align_val:          .skip 8
data_start:         .skip 8
p_gguf:             .skip 8
p_tokens:           .skip 8
p_out:              .skip 8
quiet:              .skip 8
bench_mode:         .skip 8
prompt_ntok:        .skip 8
t_prefill_start:    .skip 8
t_prefill_end:      .skip 8
t_total_end:        .skip 8
tsbuf:              .skip 16
rusage_buf:         .skip 144
f_rms_eps:          .skip 4
f_rope_base:        .skip 4
d_logit_scale:      .skip 8
d_softcap:          .skip 8
softcap_on:         .skip 8

# Activation buffers (TMAX=16)
.balign 64
x:                  .skip TMAX*H*4
inpSA:              .skip TMAX*H*4
hbuf:               .skip TMAX*H*4
tbuf:               .skip TMAX*H*4
qbuf:               .skip TMAX*NQ*4
kbuf:               .skip TMAX*NKV*4
vbuf:               .skip TMAX*NKV*4
att:                .skip TMAX*NQ*4
gatebuf:            .skip TMAX*NQ*4
gbuf:               .skip TMAX*FF*4
ubuf:               .skip TMAX*FF*4
rowbuf:             .skip FF*4
wvec:               .skip H*4
cosT:               .skip TMAX*64*4
sinT:               .skip TMAX*64*4
invf:               .skip 64*4
tokens:             .skip TMAX*4+4
statb:              .skip 144
cpu_mask:           .skip 128
numbuf:             .skip 24
scratch:            .skip 16

# Thread pool state (cache-line aligned)
.balign 64
job_gen:            .skip 4
job_done:           .skip 4
alive_workers:      .skip 4
pool_started:       .skip 4
job_op:             .skip 8         # 1=matmul, 2=lm_head, 3=exit
job_W:              .skip 8
job_dt:             .skip 8
job_stride:         .skip 8
job_X:              .skip 8
job_Y:              .skip 8
job_in:             .skip 8
job_out:            .skip 8
worker_mem:         .skip MAX_THREADS*8

.section .text
.globl _start
_start:
    # Defaults
    mov     qword ptr [rip + align_val], 32
    mov     qword ptr [rip + nlayers], N_LAYERS
    mov     qword ptr [rip + max_ctx], 4096
    mov     qword ptr [rip + max_tokens], 1
    mov     qword ptr [rip + nthreads], 1
    mov     qword ptr [rip + cur_pos], 0
    lea     rax, [rip + def_out_path]
    mov     [rip + p_out], rax
    mov     eax, dword ptr [rip + f_def_eps]
    mov     dword ptr [rip + f_rms_eps], eax
    mov     eax, dword ptr [rip + f_def_rope]
    mov     dword ptr [rip + f_rope_base], eax
    mov     rax, qword ptr [rip + f_logit_scale]
    mov     qword ptr [rip + d_logit_scale], rax
    mov     rax, qword ptr [rip + f_softcap]
    mov     qword ptr [rip + d_softcap], rax
    mov     qword ptr [rip + softcap_on], 1

    # Parse CLI arguments
    mov     r12, [rsp]
    lea     r13, [rsp + 8]
    cmp     r12, 2
    jb      err_usage
    mov     r14d, 1
.Larg_lp:
    cmp     r14, r12
    jae     .Larg_done
    mov     rbx, [r13 + r14 * 8]
    mov     rdi, rbx
    lea     rsi, [rip + opt_h1]
    call    streq
    test    eax, eax
    jnz     show_help
    mov     rdi, rbx
    lea     rsi, [rip + opt_h2]
    call    streq
    test    eax, eax
    jnz     show_help
    mov     rdi, rbx
    lea     rsi, [rip + opt_q1]
    call    streq
    test    eax, eax
    jnz     .Lset_q
    mov     rdi, rbx
    lea     rsi, [rip + opt_q2]
    call    streq
    test    eax, eax
    jnz     .Lset_q
    mov     rdi, rbx
    lea     rsi, [rip + opt_tokens]
    call    streq
    test    eax, eax
    jnz     .Lset_tok
    mov     rdi, rbx
    lea     rsi, [rip + opt_layers]
    call    streq
    test    eax, eax
    jnz     .Lset_layers
    mov     rdi, rbx
    lea     rsi, [rip + opt_maxctx]
    call    streq
    test    eax, eax
    jnz     .Lset_maxctx
    mov     rdi, rbx
    lea     rsi, [rip + opt_maxtok]
    call    streq
    test    eax, eax
    jnz     .Lset_maxtok
    mov     rdi, rbx
    lea     rsi, [rip + opt_threads]
    call    streq
    test    eax, eax
    jnz     .Lset_threads
    mov     rdi, rbx
    lea     rsi, [rip + opt_bench]
    call    streq
    test    eax, eax
    jnz     .Lset_bench
    mov     rdi, rbx
    lea     rsi, [rip + opt_out]
    call    streq
    test    eax, eax
    jnz     .Lset_out
    cmp     byte ptr [rbx], '-'
    je      err_usage
    cmp     qword ptr [rip + p_gguf], 0
    jne     err_usage
    mov     [rip + p_gguf], rbx
    inc     r14
    jmp     .Larg_lp

.Lset_q:
    mov     qword ptr [rip + quiet], 1
    inc     r14
    jmp     .Larg_lp
.Lset_bench:
    mov     qword ptr [rip + bench_mode], 1
    inc     r14
    jmp     .Larg_lp
.Lset_tok:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rax, [r13 + r14 * 8]
    mov     [rip + p_tokens], rax
    inc     r14
    jmp     .Larg_lp
.Lset_out:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rax, [r13 + r14 * 8]
    mov     [rip + p_out], rax
    inc     r14
    jmp     .Larg_lp
.Lset_layers:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u32
    test    edx, edx
    jz      err_usage
    test    eax, eax
    jz      err_usage
    cmp     eax, N_LAYERS
    ja      err_usage
    mov     [rip + nlayers], rax
    inc     r14
    jmp     .Larg_lp
.Lset_maxctx:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u32
    test    edx, edx
    jz      err_usage
    cmp     eax, 16
    jb      err_usage
    cmp     eax, 131072
    ja      err_usage
    mov     [rip + max_ctx], rax
    inc     r14
    jmp     .Larg_lp
.Lset_maxtok:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u32
    test    edx, edx
    jz      err_usage
    test    eax, eax
    jz      err_usage
    cmp     eax, 1024
    ja      err_usage
    mov     [rip + max_tokens], rax
    inc     r14
    jmp     .Larg_lp
.Lset_threads:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rdi, [r13 + r14 * 8]
    lea     rsi, [rip + val_auto]
    call    streq
    test    eax, eax
    jnz     .Lthr_auto
    mov     rdi, [r13 + r14 * 8]
    call    parse_u32
    test    edx, edx
    jz      err_usage
    test    eax, eax
    jz      err_usage
    cmp     eax, MAX_THREADS
    ja      err_usage
    mov     [rip + nthreads], rax
    inc     r14
    jmp     .Larg_lp
.Lthr_auto:
    call    detect_online_cpus
    mov     [rip + nthreads], rax
    inc     r14
    jmp     .Larg_lp

.Larg_done:
    cmp     qword ptr [rip + p_gguf], 0
    je      err_usage

    call    check_isa
    test    eax, eax
    jz      err_isa

    # Open + fstat + mmap GGUF v3
    mov     eax, SYS_OPEN
    mov     rdi, [rip + p_gguf]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      err_io
    mov     r12, rax
    mov     eax, SYS_FSTAT
    mov     rdi, r12
    lea     rsi, [rip + statb]
    syscall
    test    rax, rax
    jnz     err_io
    mov     rax, [rip + statb + 48]
    cmp     rax, 64
    jb      err_gguf
    mov     [rip + fsize], rax
    mov     eax, SYS_MMAP
    xor     edi, edi
    mov     rsi, [rip + fsize]
    mov     edx, 1                  # PROT_READ
    mov     r10d, 2                 # MAP_PRIVATE
    mov     r8, r12
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      err_io
    mov     [rip + base], rax
    mov     eax, SYS_CLOSE
    mov     rdi, r12
    syscall

    # Parse GGUF metadata + all 52 layers + global tensors
    call    parse_gguf_full

    # Parse prompt tokens
    mov     rdi, [rip + p_tokens]
    test    rdi, rdi
    jz      .Lrd_stdin
    call    parse_tokens_csv
    jmp     .Ltok_ready
.Lrd_stdin:
    call    read_stdin_tokens
.Ltok_ready:
    mov     rax, [rip + ntok]
    add     rax, [rip + max_tokens]
    cmp     rax, [rip + max_ctx]
    ja      err_tok

    # Allocate hybrid SWA/Global KV pool, scores[], and logits[] via sys_mmap
    call    alloc_runtime_mmaps
    call    start_worker_pool

    mov     qword ptr [rip + gen_step], 0
    mov     qword ptr [rip + cur_pos], 0
    mov     rax, [rip + ntok]
    mov     [rip + prompt_ntok], rax
    call    now_ns
    mov     [rip + t_prefill_start], rax

.Lstep_loop:
    # ---- Embeddings + Weightless embd_norm ----
    LOG     m_embd
    mov     rdi, H
    mov     esi, dword ptr [rip + global_embd_desc + 8]
    call    row_bytes_for_dtype
    mov     r14, rax
    xor     r13d, r13d
.Lemb_lp:
    lea     rax, [rip + tokens]
    mov     eax, dword ptr [rax + r13 * 4]
    imul    rax, r14
    add     rax, [rip + global_embd_desc]
    mov     rsi, rax
    imul    rdi, r13, H * 4
    lea     rcx, [rip + x]
    add     rdi, rcx
    mov     ecx, H
    mov     edx, dword ptr [rip + global_embd_desc + 8]
    call    dequant_row
    test    eax, eax
    jz      err_gguf
    inc     r13
    cmp     r13, [rip + ntok]
    jb      .Lemb_lp

    lea     rsi, [rip + x]
    lea     rdi, [rip + x]
    xor     edx, edx
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    # ---- Precompute RoPE tables for positions cur_pos .. cur_pos + ntok - 1 ----
    call    build_rope_tables

    # ---- 52-Layer Forward Loop ----
    mov     qword ptr [rip + layer_idx], 0
.Llayer_lp:
    mov     r15, [rip + layer_idx]
    cmp     r15, [rip + nlayers]
    jae     .Llayers_done

    cmp     qword ptr [rip + quiet], 0
    jne     .Lno_llog
    SAY     2, m_layer
    mov     rax, r15
    mov     edi, 2
    call    write_num_fd
    mov     rax, r15
    and     eax, 3
    cmp     eax, 3
    je      .Llog_g
    SAY     2, m_loc
    jmp     .Lno_llog
.Llog_g:
    SAY     2, m_glob
.Lno_llog:
    imul    r12, r15, LAYER_STRIDE
    lea     rax, [rip + layer_table]
    add     r12, rax                # r12 = &layer_table[layer_idx]
    call    run_one_layer

    inc     qword ptr [rip + layer_idx]
    jmp     .Llayer_lp

.Llayers_done:
    # ---- Final Output Norm + Untied output.weight + logit_scale + softcap ----
    LOG     m_head
    lea     rdi, [rip + global_onorm_desc]
    mov     ecx, H
    call    load_norm_desc
    imul    rsi, [rip + ntok], H * 4
    sub     rsi, H * 4              # last token hidden state x[ntok-1]
    lea     rax, [rip + x]
    add     rsi, rax
    lea     rdi, [rip + hbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8d, 1
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    call    compute_lm_head

    # Greedy argmax over logits_mmap_ptr[0..out_vocab-1]
    mov     rsi, [rip + logits_mmap_ptr]
    mov     rcx, [rip + out_vocab]
    vmovss  xmm0, dword ptr [rip + f_ninf]
    xor     r13d, r13d              # best_id
    xor     edx, edx
.Largmax_lp:
    vmovss  xmm1, dword ptr [rsi + rdx * 4]
    vucomiss xmm1, xmm0
    jbe     .Largmax_nx
    vmovaps xmm0, xmm1
    mov     r13, rdx
.Largmax_nx:
    inc     rdx
    cmp     rdx, rcx
    jb      .Largmax_lp

    # Emit next_token_id=<best_id>\n
    SAY     1, m_next
    mov     rax, r13
    mov     edi, 1
    call    write_num_fd
    SAY     1, m_nl

    # Record prefill end timestamp right after step 0 completes
    cmp     qword ptr [rip + gen_step], 0
    jne     .Lnot_pf_end
    call    now_ns
    mov     [rip + t_prefill_end], rax
.Lnot_pf_end:

    # Advance autoregressive decode if --max-tokens > 1
    mov     rax, [rip + cur_pos]
    add     rax, [rip + ntok]
    mov     [rip + cur_pos], rax
    inc     qword ptr [rip + gen_step]
    mov     rax, [rip + gen_step]
    cmp     rax, [rip + max_tokens]
    jae     .Ldump_logits

    mov     dword ptr [rip + tokens], r13d
    mov     qword ptr [rip + ntok], 1
    jmp     .Lstep_loop

.Ldump_logits:
    call    now_ns
    mov     [rip + t_total_end], rax

    # Dump final logits (out_vocab * 4 bytes) to --out (default build/mg_logits.f32)
    mov     rdi, [rip + p_out]
    mov     rsi, [rip + logits_mmap_ptr]
    mov     rdx, [rip + out_vocab]
    shl     rdx, 2
    call    write_file_all

    call    stop_worker_pool
    call    free_runtime_mmaps
    cmp     qword ptr [rip + bench_mode], 0
    je      .Lexit_clean
    call    emit_bench_report
.Lexit_clean:
    xor     edi, edi
exit_now:
    mov     eax, SYS_EXIT_GRP
    syscall

show_help:
    SAY     1, m_usage
    xor     edi, edi
    jmp     exit_now
err_usage:
    SAY     2, m_usage
    mov     edi, 64
    jmp     exit_now
err_tok:
    SAY     2, m_badtok
    mov     edi, 65
    jmp     exit_now
err_isa:
    SAY     2, m_noisa
    mov     edi, 72
    jmp     exit_now
err_io:
    SAY     2, m_io
    mov     edi, 74
    jmp     exit_now
err_gguf:
    SAY     2, m_badgguf
    mov     edi, 74
    jmp     exit_now

# ---- Single Layer Execution (r12 = &layer_table[layer_idx]) ----
run_one_layer:
    push    r12
    # Save inpSA = x
    lea     rdi, [rip + inpSA]
    lea     rsi, [rip + x]
    imul    rcx, [rip + ntok], H
    rep     movsd

    # 1. attn_norm -> hbuf (also preserved as attn_inp for attn_gate!)
    lea     rdi, [r12 + S_ANORM * SLOT_STRIDE]
    mov     ecx, H
    call    load_norm_desc
    lea     rsi, [rip + x]
    lea     rdi, [rip + hbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    # 2. Q, K, V projections
    lea     rdi, [r12 + S_WQ * SLOT_STRIDE]
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + qbuf]
    mov     ecx, H
    mov     r8d, NQ
    call    matmul_desc

    lea     rdi, [r12 + S_WK * SLOT_STRIDE]
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + kbuf]
    mov     ecx, H
    mov     r8d, NKV
    call    matmul_desc

    lea     rdi, [r12 + S_WV * SLOT_STRIDE]
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + vbuf]
    mov     ecx, H
    mov     r8d, NKV
    call    matmul_desc

    # 3. Per-head QK-norm (HD=128)
    lea     rdi, [r12 + S_QNORM * SLOT_STRIDE]
    mov     ecx, HD
    call    load_norm_desc
    lea     rsi, [rip + qbuf]
    lea     rdi, [rip + qbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, HD
    mov     r8, [rip + ntok]
    shl     r8, 5
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    lea     rdi, [r12 + S_KNORM * SLOT_STRIDE]
    mov     ecx, HD
    call    load_norm_desc
    lea     rsi, [rip + kbuf]
    lea     rdi, [rip + kbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, HD
    mov     r8, [rip + ntok]
    shl     r8, 1
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    # 4. RoPE (Local) vs NoPE (Global: is_global == 1)
    mov     eax, dword ptr [r12 + META_IS_GLOBAL]
    test    eax, eax
    jnz     .Lrope_done
    lea     rdi, [rip + qbuf]
    mov     esi, 32
    call    apply_rope_norm
    lea     rdi, [rip + kbuf]
    mov     esi, 2
    call    apply_rope_norm
.Lrope_done:

    # 5. Write K, V rows into hybrid SWA/Global KV cache
    mov     r8, [rip + cur_pos]
    mov     r9, [r12 + META_KV_BASE]
    mov     r10d, dword ptr [r12 + META_KV_CAP]
    mov     r11d, dword ptr [r12 + META_IS_GLOBAL]
    mov     [rip + kv_cur_base], r9
    mov     [rip + kv_cur_cap], r10
    mov     [rip + kv_cur_global], r11
    call    kv_write_rows

    # 6. 16:1 GQA Causal SDPA (with SWA=2048 ring & relative score index j)
    call    attention_gqa16

    # 7. Attention output gate: att *= sigmoid(attn_gate @ attn_inp)
    lea     rdi, [r12 + S_AGATE * SLOT_STRIDE]
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + gatebuf]
    mov     ecx, H
    mov     r8d, NQ
    call    matmul_desc

    lea     rdi, [rip + att]
    lea     rsi, [rip + gatebuf]
    imul    rcx, [rip + ntok], NQ
    call    apply_sigmoid_mul

    # 8. o_proj + post_attention_norm(1e-8) + residual
    lea     rdi, [r12 + S_WO * SLOT_STRIDE]
    lea     rsi, [rip + att]
    lea     rdx, [rip + tbuf]
    mov     ecx, NQ
    mov     r8d, H
    call    matmul_desc

    lea     rdi, [r12 + S_APNORM * SLOT_STRIDE]
    mov     ecx, H
    call    load_norm_desc
    lea     rsi, [rip + tbuf]
    lea     rdi, [rip + tbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_post_eps]
    call    rmsnorm_rows

    lea     rdi, [rip + x]
    lea     rsi, [rip + inpSA]
    lea     rdx, [rip + tbuf]
    imul    rcx, [rip + ntok], H
    call    add_vecs

    # 9. ffn_norm + SwiGLU(19968) -> ffn_down + post_ffw_norm(1e-8) + residual
    lea     rdi, [r12 + S_FNORM * SLOT_STRIDE]
    mov     ecx, H
    call    load_norm_desc
    lea     rsi, [rip + x]
    lea     rdi, [rip + hbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    lea     rdi, [r12 + S_FGATE * SLOT_STRIDE]
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + gbuf]
    mov     ecx, H
    mov     r8d, FF
    call    matmul_desc

    lea     rdi, [r12 + S_FUP * SLOT_STRIDE]
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + ubuf]
    mov     ecx, H
    mov     r8d, FF
    call    matmul_desc

    lea     rdi, [rip + gbuf]
    lea     rsi, [rip + ubuf]
    imul    rcx, [rip + ntok], FF
    call    apply_swiglu

    lea     rdi, [r12 + S_FDOWN * SLOT_STRIDE]
    lea     rsi, [rip + gbuf]
    lea     rdx, [rip + tbuf]
    mov     ecx, FF
    mov     r8d, H
    call    matmul_desc

    lea     rdi, [r12 + S_FPNORM * SLOT_STRIDE]
    mov     ecx, H
    call    load_norm_desc
    lea     rsi, [rip + tbuf]
    lea     rdi, [rip + tbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_post_eps]
    call    rmsnorm_rows

    lea     rdi, [rip + x]
    lea     rsi, [rip + x]
    lea     rdx, [rip + tbuf]
    imul    rcx, [rip + ntok], H
    call    add_vecs

    pop     r12
    ret

# ---- Hybrid KV-Cache Writer ----
# Assumes r8 = cur_pos, r9 = kv_base, r10 = kv_cap, r11d = is_global (0=local, 1=global)
.globl kv_write_rows
kv_write_rows:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    xor     rbx, rbx                # t = 0..ntok-1
.Lkv_t:
    lea     rax, [r8 + rbx]         # pos = cur_pos + t
    test    r11d, r11d
    jnz     .Lkv_slot_ok
    and     eax, SWA_MASK           # SWA ring wrap (2048)
.Lkv_slot_ok:
    shl     rax, 10                 # slot * 1024 B

    # Copy K row (1024 B)
    lea     rsi, [rip + kbuf]
    mov     rdx, rbx
    shl     rdx, 10
    add     rsi, rdx
    lea     rdi, [r9 + rax]
    mov     ecx, 128
    rep     movsq

    # Copy V row (1024 B) at kv_base + kv_cap*1024 + slot*1024
    lea     rsi, [rip + vbuf]
    add     rsi, rdx
    mov     rdx, r10
    shl     rdx, 10
    lea     rdi, [r9 + rdx]
    add     rdi, rax
    mov     ecx, 128
    rep     movsq

    inc     rbx
    cmp     rbx, [rip + ntok]
    jb      .Lkv_t
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret

# ---- 16:1 GQA Causal SDPA over Hybrid SWA/Global KV Cache ----
# Uses relative index j = 0 .. (n_keys - 1) into scores_mmap_ptr[] to avoid overflow
# when cur_pos > 2048, and preserves rdi = &att[t, h] across .Lag_v / .Lag_acc.
.globl attention_gqa16
attention_gqa16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    vmovss  xmm7, dword ptr [rip + f_kq_scale]
    xor     r12d, r12d              # t = 0..ntok-1
.Lag_t:
    # qi_abs = cur_pos + t
    mov     rax, [rip + cur_pos]
    add     rax, r12
    xor     edx, edx                # s_start = 0 (global default)
    cmp     qword ptr [rip + kv_cur_global], 0
    jne     .Lag_win_ok
    cmp     rax, SWA_WIN
    jb      .Lag_win_ok
    lea     rdx, [rax - SWA_MASK]   # qi_abs - 2047
.Lag_win_ok:
    mov     [rip + cur_s_start], rdx
    sub     rax, rdx
    inc     rax                     # n_keys = qi_abs - s_start + 1
    mov     [rip + cur_n_keys], rax

    xor     r13d, r13d              # h = 0..31
.Lag_h:
    mov     rax, r12
    shl     rax, 5
    add     rax, r13
    shl     rax, 9                  # * 512 B
    lea     rbx, [rip + qbuf]
    add     rbx, rax                # rbx = Q[t, h]
    mov     r14, r13
    shr     r14, 4                  # kv_h = h >> 4 (16:1 GQA)
    shl     r14, 9                  # r14 = kv_h * 512 B

    # Score loop over relative j = 0 .. n_keys - 1
    xor     r15d, r15d              # j
.Lag_sc:
    mov     rax, [rip + cur_s_start]
    add     rax, r15                # s = s_start + j
    cmp     qword ptr [rip + kv_cur_global], 0
    jne     .Lag_ks_ok
    and     eax, SWA_MASK
.Lag_ks_ok:
    shl     rax, 10                 # slot * 1024 B
    mov     rdi, [rip + kv_cur_base]
    add     rdi, rax
    add     rdi, r14                # K[slot, kv_h]
    mov     rsi, rbx
    mov     ecx, HD
    call    dot_avx2
    vmulss  xmm0, xmm0, xmm7
    mov     rax, [rip + scores_mmap_ptr]
    vmovss  dword ptr [rax + r15 * 4], xmm0
    inc     r15
    cmp     r15, [rip + cur_n_keys]
    jb      .Lag_sc

    # Softmax max over relative j = 0 .. n_keys - 1
    mov     rax, [rip + scores_mmap_ptr]
    mov     rbp, [rip + cur_n_keys]
    vmovss  xmm1, dword ptr [rax]
    xor     ecx, ecx
.Lag_max:
    vmaxss  xmm1, xmm1, dword ptr [rax + rcx * 4]
    inc     rcx
    cmp     rcx, rbp
    jb      .Lag_max

    # Softmax exp + sum over relative j = 0 .. n_keys - 1
    vxorps  xmm2, xmm2, xmm2
    xor     ecx, ecx
.Lag_exp:
    vmovss  xmm0, dword ptr [rax + rcx * 4]
    vsubss  xmm0, xmm0, xmm1
    vmovss  dword ptr [rip + scratch], xmm0
    fld     dword ptr [rip + scratch]
    call    x87_exp
    fstp    dword ptr [rax + rcx * 4]
    vaddss  xmm2, xmm2, dword ptr [rax + rcx * 4]
    inc     rcx
    cmp     rcx, rbp
    jb      .Lag_exp

    # Zero att[t, h] and keep rdi = &att[t, h] preserved across .Lag_v / .Lag_acc
    mov     rax, r12
    shl     rax, 5
    add     rax, r13
    shl     rax, 9
    lea     rdi, [rip + att]
    add     rdi, rax
    vxorps  ymm0, ymm0, ymm0
    xor     ecx, ecx
.Lag_zero:
    vmovups [rdi + rcx * 4], ymm0
    add     ecx, 8
    cmp     ecx, HD
    jb      .Lag_zero

    # Accumulate weighted V[slot, kv_h] over relative j = 0 .. n_keys - 1
    mov     r8, [rip + kv_cur_cap]
    shl     r8, 10
    add     r8, [rip + kv_cur_base] # r8 = V base = kv_base + kv_cap * 1024
    xor     r15d, r15d              # j
.Lag_v:
    mov     rax, [rip + scores_mmap_ptr]
    vmovss  xmm0, dword ptr [rax + r15 * 4]
    vdivss  xmm0, xmm0, xmm2
    vbroadcastss ymm0, xmm0
    mov     rax, [rip + cur_s_start]
    add     rax, r15                # s = s_start + j
    cmp     qword ptr [rip + kv_cur_global], 0
    jne     .Lag_vs_ok
    and     eax, SWA_MASK
.Lag_vs_ok:
    shl     rax, 10                 # slot * 1024 B
    lea     rsi, [r8 + rax]
    add     rsi, r14                # V[slot, kv_h]
    xor     ecx, ecx
.Lag_acc:
    vmovups ymm1, [rdi + rcx * 4]
    vfmadd231ps ymm1, ymm0, [rsi + rcx * 4]
    vmovups [rdi + rcx * 4], ymm1
    add     ecx, 8
    cmp     ecx, HD
    jb      .Lag_acc
    inc     r15
    cmp     r15, rbp
    jb      .Lag_v

    inc     r13
    cmp     r13, 32
    jb      .Lag_h
    inc     r12
    cmp     r12, [rip + ntok]
    jb      .Lag_t
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

# ---- Allocation / Free of Hybrid KV Pool, scores[], and logits[] ----
alloc_runtime_mmaps:
    push    rbx
    push    r12
    push    r13
    # Compute total KV bytes across 0..nlayers-1
    xor     r12d, r12d              # total_bytes
    xor     ecx, ecx
.Lkv_sz_lp:
    cmp     rcx, [rip + nlayers]
    jae     .Lkv_sz_done
    imul    rbx, rcx, LAYER_STRIDE
    lea     rax, [rip + layer_table]
    add     rbx, rax
    mov     rax, rcx
    and     eax, 3
    cmp     eax, 3
    je      .Lkv_is_g
    mov     dword ptr [rbx + META_IS_GLOBAL], 0
    mov     eax, SWA_WIN
    jmp     .Lkv_set_cap
.Lkv_is_g:
    mov     dword ptr [rbx + META_IS_GLOBAL], 1
    mov     rax, [rip + max_ctx]
.Lkv_set_cap:
    mov     dword ptr [rbx + META_KV_CAP], eax
    mov     [rbx + META_KV_BASE], r12   # temporarily store relative offset
    shl     rax, 11                     # 2 * kv_cap * 1024 B (K + V)
    add     r12, rax
    inc     rcx
    jmp     .Lkv_sz_lp
.Lkv_sz_done:
    mov     [rip + kv_pool_len], r12
    mov     eax, SYS_MMAP
    xor     edi, edi
    mov     rsi, r12
    mov     edx, 3                  # PROT_READ|PROT_WRITE
    mov     r10d, 0x22              # MAP_PRIVATE|MAP_ANONYMOUS
    mov     r8, -1
    xor     r9d, r9d
    syscall
    test    rax, rax
    js      err_io
    mov     [rip + kv_pool_ptr], rax

    # Patch absolute kv_base pointers in layer_table[0..nlayers-1]
    xor     ecx, ecx
.Lkv_fix_lp:
    cmp     rcx, [rip + nlayers]
    jae     .Lkv_fix_done
    imul    rbx, rcx, LAYER_STRIDE
    lea     rdx, [rip + layer_table]
    add     rbx, rdx
    add     [rbx + META_KV_BASE], rax
    inc     rcx
    jmp     .Lkv_fix_lp
.Lkv_fix_done:

    # Allocate scores_mmap_ptr (max(max_ctx, 2048) * 4 bytes)
    mov     rsi, [rip + max_ctx]
    cmp     rsi, SWA_WIN
    jae     .Lsc_sz_ok
    mov     esi, SWA_WIN
.Lsc_sz_ok:
    shl     rsi, 2
    mov     [rip + scores_mmap_len], rsi
    mov     eax, SYS_MMAP
    xor     edi, edi
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    syscall
    test    rax, rax
    js      err_io
    mov     [rip + scores_mmap_ptr], rax

    # Allocate logits_mmap_ptr (out_vocab * 4 bytes)
    mov     rsi, [rip + out_vocab]
    shl     rsi, 2
    mov     [rip + logits_mmap_len], rsi
    mov     eax, SYS_MMAP
    xor     edi, edi
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    syscall
    test    rax, rax
    js      err_io
    mov     [rip + logits_mmap_ptr], rax

    pop     r13
    pop     r12
    pop     rbx
    ret

free_runtime_mmaps:
    mov     rdi, [rip + kv_pool_ptr]
    test    rdi, rdi
    jz      .Lfr_sc
    mov     rsi, [rip + kv_pool_len]
    mov     eax, SYS_MUNMAP
    syscall
.Lfr_sc:
    mov     rdi, [rip + scores_mmap_ptr]
    test    rdi, rdi
    jz      .Lfr_lg
    mov     rsi, [rip + scores_mmap_len]
    mov     eax, SYS_MUNMAP
    syscall
.Lfr_lg:
    mov     rdi, [rip + logits_mmap_ptr]
    test    rdi, rdi
    jz      .Lfr_done
    mov     rsi, [rip + logits_mmap_len]
    mov     eax, SYS_MUNMAP
    syscall
.Lfr_done:
    ret

# ---- Full 52-Layer GGUF v3 Parser ----
parse_gguf_full:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, [rip + base]
    mov     r13, [rip + fsize]
    cmp     r13, 24
    jb      err_gguf
    cmp     dword ptr [r12], GGUF_MAGIC
    jne     err_gguf
    mov     r14, [r12 + 8]          # n_tensors
    mov     r15, [r12 + 16]         # n_kv
    mov     ebx, 24

.Lkv_lp:
    test    r15, r15
    jz      .Lkv_done
    dec     r15
    lea     rax, [rbx + 8]
    cmp     rax, r13
    ja      err_gguf
    mov     rbp, [r12 + rbx]        # key len
    add     rbx, 8
    lea     rax, [rbx + rbp + 4]
    cmp     rax, r13
    ja      err_gguf
    lea     rsi, [r12 + rbx]        # key ptr
    add     rbx, rbp
    mov     r8d, dword ptr [r12 + rbx] # value type
    add     rbx, 4

    cmp     r8d, 4                  # u32: general.alignment
    jne     .Lkv_chk_f32
    lea     rdi, [rip + kv_align]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lkv_skip
    lea     rax, [rbx + 4]
    cmp     rax, r13
    ja      err_gguf
    mov     eax, dword ptr [r12 + rbx]
    test    eax, eax
    jz      .Lkv_skip
    mov     [rip + align_val], rax
    add     rbx, 4
    jmp     .Lkv_lp

.Lkv_chk_f32:
    cmp     r8d, 6                  # f32 hyperparams
    jne     .Lkv_skip
    lea     rax, [rbx + 4]
    cmp     rax, r13
    ja      err_gguf

    lea     rdi, [rip + kv_eps]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lkv_c_rope
    mov     eax, dword ptr [r12 + rbx]
    mov     dword ptr [rip + f_rms_eps], eax
    add     rbx, 4
    jmp     .Lkv_lp

.Lkv_c_rope:
    lea     rdi, [rip + kv_rope]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jnz     .Lkv_s_rope
    lea     rdi, [rip + kv_rope_swa]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lkv_c_lscale
.Lkv_s_rope:
    mov     eax, dword ptr [r12 + rbx]
    mov     dword ptr [rip + f_rope_base], eax
    add     rbx, 4
    jmp     .Lkv_lp

.Lkv_c_lscale:
    lea     rdi, [rip + kv_lscale]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lkv_c_scap
    vcvtss2sd xmm0, xmm0, dword ptr [r12 + rbx]
    vmovsd  qword ptr [rip + d_logit_scale], xmm0
    add     rbx, 4
    jmp     .Lkv_lp

.Lkv_c_scap:
    lea     rdi, [rip + kv_softcap]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lkv_skip
    mov     eax, dword ptr [r12 + rbx]
    vcvtss2sd xmm0, xmm0, dword ptr [r12 + rbx]
    vmovsd  qword ptr [rip + d_softcap], xmm0
    test    eax, 0x7FFFFFFF
    setnz   al
    movzx   eax, al
    mov     [rip + softcap_on], rax
    add     rbx, 4
    jmp     .Lkv_lp

.Lkv_skip:
    mov     edi, r8d
    call    skip_gguf_val
    jmp     .Lkv_lp

.Lkv_done:
    # Loop over n_tensors
.Lt_lp:
    test    r14, r14
    jz      .Lt_done
    dec     r14
    lea     rax, [rbx + 8]
    cmp     rax, r13
    ja      err_gguf
    mov     rbp, [r12 + rbx]        # name len
    add     rbx, 8
    lea     rax, [rbx + rbp + 4]
    cmp     rax, r13
    ja      err_gguf
    lea     r8, [r12 + rbx]         # name ptr
    add     rbx, rbp
    mov     r9d, dword ptr [r12 + rbx] # ndims
    add     rbx, 4
    cmp     r9d, 4
    ja      err_gguf
    mov     rax, r9
    shl     rax, 3
    lea     rcx, [rbx + rax + 12]
    cmp     rcx, r13
    ja      err_gguf
    xor     r10d, r10d
    xor     r11d, r11d
    test    r9d, r9d
    jz      .Lt_d_ok
    mov     r10, [r12 + rbx]
    cmp     r9d, 2
    jb      .Lt_d_ok
    mov     r11, [r12 + rbx + 8]
.Lt_d_ok:
    add     rbx, rax
    mov     edx, dword ptr [r12 + rbx] # dtype
    mov     rax, [r12 + rbx + 4]       # offset
    add     rbx, 12

    # Save (offset, dtype) on stack while matching name
    push    rax                     # [rsp+8] = offset
    push    rdx                     # [rsp]   = dtype

    # Check global tensors: token_embd.weight, output_norm.weight, output.weight
    lea     rdi, [rip + gn_embd]
    mov     rsi, r8
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lt_chk_onorm
    pop     rdx
    pop     rax
    mov     [rip + global_embd_desc], rax
    mov     dword ptr [rip + global_embd_desc + 8], edx
    mov     dword ptr [rip + global_embd_desc + 12], 1
    mov     [rip + n_vocab], r11
    jmp     .Lt_lp

.Lt_chk_onorm:
    lea     rdi, [rip + gn_onorm]
    mov     rsi, r8
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lt_chk_out
    pop     rdx
    pop     rax
    mov     [rip + global_onorm_desc], rax
    mov     dword ptr [rip + global_onorm_desc + 8], edx
    mov     dword ptr [rip + global_onorm_desc + 12], 1
    jmp     .Lt_lp

.Lt_chk_out:
    lea     rdi, [rip + gn_output]
    mov     rsi, r8
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lt_chk_blk
    pop     rdx
    pop     rax
    mov     [rip + global_output_desc], rax
    mov     dword ptr [rip + global_output_desc + 8], edx
    mov     dword ptr [rip + global_output_desc + 12], 1
    mov     [rip + out_vocab], r11
    jmp     .Lt_lp

.Lt_chk_blk:
    # Check prefix "blk.<L>.<suffix>"
    cmp     rbp, 7
    jb      .Lt_nomatch
    cmp     dword ptr [r8], 0x2E6B6C62  # "blk."
    jne     .Lt_nomatch
    # Parse layer number L at r8+4 until '.'
    xor     r9d, r9d                # L
    mov     ecx, 4
.Lt_ldig:
    cmp     rcx, rbp
    jae     .Lt_nomatch
    movzx   eax, byte ptr [r8 + rcx]
    cmp     al, '.'
    je      .Lt_ldot
    sub     eax, '0'
    cmp     eax, 9
    ja      .Lt_nomatch
    imul    r9, r9, 10
    add     r9, rax
    cmp     r9, N_LAYERS
    jae     .Lt_nomatch
    inc     rcx
    jmp     .Lt_ldig
.Lt_ldot:
    cmp     ecx, 4
    je      .Lt_nomatch
    inc     rcx                     # skip '.'
    lea     r10, [r8 + rcx]         # suffix ptr
    mov     r11, rbp
    sub     r11, rcx                # suffix len

    # Match suffix against sn_table[0..S_COUNT-1] + alt norm aliases
    xor     ecx, ecx
.Lt_sm:
    cmp     ecx, S_COUNT
    jae     .Lt_chk_alt
    push    rcx
    lea     rdi, [rip + sn_table]
    mov     rdi, [rdi + rcx * 8]
    mov     rsi, r10
    mov     rcx, r11
    call    streq_len
    pop     rcx
    test    eax, eax
    jnz     .Lt_store_slot
    inc     ecx
    jmp     .Lt_sm

.Lt_chk_alt:
    lea     rdi, [rip + sn_apnorm_alt]
    mov     rsi, r10
    mov     rcx, r11
    call    streq_len
    test    eax, eax
    jz      .Lt_chk_alt2
    mov     ecx, S_APNORM
    jmp     .Lt_store_slot
.Lt_chk_alt2:
    lea     rdi, [rip + sn_fpnorm_alt]
    mov     rsi, r10
    mov     rcx, r11
    call    streq_len
    test    eax, eax
    jz      .Lt_nomatch
    mov     ecx, S_FPNORM

.Lt_store_slot:
    pop     rdx                     # dtype
    pop     rax                     # offset
    imul    r9, r9, LAYER_STRIDE
    lea     rdi, [rip + layer_table]
    add     rdi, r9
    shl     rcx, 4                  # slot * 16
    mov     [rdi + rcx], rax
    mov     dword ptr [rdi + rcx + 8], edx
    mov     dword ptr [rdi + rcx + 12], 1
    jmp     .Lt_lp

.Lt_nomatch:
    add     rsp, 16
    jmp     .Lt_lp

.Lt_done:
    # data_start = ceil(rbx / align_val) * align_val
    mov     rax, rbx
    mov     rcx, [rip + align_val]
    lea     rax, [rax + rcx - 1]
    xor     edx, edx
    div     rcx
    imul    rax, rcx
    cmp     rax, r13
    ja      err_gguf
    mov     [rip + data_start], rax

    # Resolve & validate global descriptors
    lea     rdi, [rip + global_embd_desc]
    call    resolve_and_check_desc
    lea     rdi, [rip + global_onorm_desc]
    call    resolve_and_check_desc
    lea     rdi, [rip + global_output_desc]
    call    resolve_and_check_desc
    cmp     qword ptr [rip + n_vocab], 0
    je      err_gguf
    cmp     qword ptr [rip + out_vocab], 0
    je      err_gguf

    # Resolve & validate all slots for layers 0..nlayers-1
    xor     r14d, r14d
.Lv_lay:
    cmp     r14, [rip + nlayers]
    jae     .Lv_ok
    imul    r15, r14, LAYER_STRIDE
    lea     rax, [rip + layer_table]
    add     r15, rax

    # Optional fused attn_qkv -> populate S_WQ, S_WK, S_WV if S_WQ absent
    cmp     dword ptr [r15 + S_WQ * SLOT_STRIDE + 12], 0
    jne     .Lv_slots
    cmp     dword ptr [r15 + S_WQKV * SLOT_STRIDE + 12], 0
    je      err_gguf
    lea     rdi, [r15 + S_WQKV * SLOT_STRIDE]
    call    resolve_and_check_desc
    mov     edi, H
    mov     esi, dword ptr [r15 + S_WQKV * SLOT_STRIDE + 8]
    call    row_bytes_for_dtype
    test    rax, rax
    jz      err_gguf
    mov     rdx, [r15 + S_WQKV * SLOT_STRIDE]
    mov     ecx, dword ptr [r15 + S_WQKV * SLOT_STRIDE + 8]
    mov     [r15 + S_WQ * SLOT_STRIDE], rdx
    mov     dword ptr [r15 + S_WQ * SLOT_STRIDE + 8], ecx
    mov     dword ptr [r15 + S_WQ * SLOT_STRIDE + 12], 2   # already resolved
    imul    r8, rax, NQ
    add     rdx, r8
    mov     [r15 + S_WK * SLOT_STRIDE], rdx
    mov     dword ptr [r15 + S_WK * SLOT_STRIDE + 8], ecx
    mov     dword ptr [r15 + S_WK * SLOT_STRIDE + 12], 2
    imul    r8, rax, NKV
    add     rdx, r8
    mov     [r15 + S_WV * SLOT_STRIDE], rdx
    mov     dword ptr [r15 + S_WV * SLOT_STRIDE + 8], ecx
    mov     dword ptr [r15 + S_WV * SLOT_STRIDE + 12], 2

.Lv_slots:
    xor     ecx, ecx
.Lv_s_lp:
    cmp     ecx, S_WQKV
    jae     .Lv_lay_nx
    mov     rax, rcx
    shl     rax, 4
    lea     rdi, [r15 + rax]
    push    rcx
    call    resolve_and_check_desc
    pop     rcx
    inc     ecx
    jmp     .Lv_s_lp
.Lv_lay_nx:
    inc     r14
    jmp     .Lv_lay

.Lv_ok:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

# resolve_and_check_desc(rdi=&desc, r12=base, r13=fsize)
resolve_and_check_desc:
    mov     eax, dword ptr [rdi + 12]
    test    eax, eax
    jz      err_gguf
    cmp     eax, 2
    je      .Lrcd_dt
    mov     rax, [rdi]
    add     rax, [rip + data_start]
    cmp     rax, r13
    jae     err_gguf
    add     rax, r12
    mov     [rdi], rax
    mov     dword ptr [rdi + 12], 2
.Lrcd_dt:
    push    rdi
    mov     esi, dword ptr [rdi + 8]
    mov     edi, 256
    call    row_bytes_for_dtype
    pop     rdi
    test    rax, rax
    jz      err_gguf
    ret

skip_gguf_val:
    cmp     edi, 0;  je .Lsk1
    cmp     edi, 1;  je .Lsk1
    cmp     edi, 7;  je .Lsk1
    cmp     edi, 2;  je .Lsk2
    cmp     edi, 3;  je .Lsk2
    cmp     edi, 4;  je .Lsk4
    cmp     edi, 5;  je .Lsk4
    cmp     edi, 6;  je .Lsk4
    cmp     edi, 10; je .Lsk8
    cmp     edi, 11; je .Lsk8
    cmp     edi, 12; je .Lsk8
    cmp     edi, 8;  je .Lsk_str
    cmp     edi, 9;  je .Lsk_arr
    jmp     err_gguf
.Lsk1: add rbx, 1; cmp rbx, r13; ja err_gguf; ret
.Lsk2: add rbx, 2; cmp rbx, r13; ja err_gguf; ret
.Lsk4: add rbx, 4; cmp rbx, r13; ja err_gguf; ret
.Lsk8: add rbx, 8; cmp rbx, r13; ja err_gguf; ret
.Lsk_str:
    lea     rax, [rbx + 8]
    cmp     rax, r13
    ja      err_gguf
    mov     rax, [r12 + rbx]
    add     rbx, 8
    add     rbx, rax
    cmp     rbx, r13
    ja      err_gguf
    ret
.Lsk_arr:
    push    r8
    push    r9
    lea     rax, [rbx + 12]
    cmp     rax, r13
    ja      err_gguf
    mov     r8d, dword ptr [r12 + rbx]
    mov     r9, [r12 + rbx + 4]
    add     rbx, 12
    cmp     r8d, 0;  je .Lska_1
    cmp     r8d, 1;  je .Lska_1
    cmp     r8d, 7;  je .Lska_1
    cmp     r8d, 2;  je .Lska_2
    cmp     r8d, 3;  je .Lska_2
    cmp     r8d, 4;  je .Lska_4
    cmp     r8d, 5;  je .Lska_4
    cmp     r8d, 6;  je .Lska_4
    cmp     r8d, 10; je .Lska_8
    cmp     r8d, 11; je .Lska_8
    cmp     r8d, 12; je .Lska_8
.Lska_lp:
    test    r9, r9
    jz      .Lska_done
    dec     r9
    mov     edi, r8d
    call    skip_gguf_val
    jmp     .Lska_lp
.Lska_1: add rbx, r9; jmp .Lska_chk
.Lska_2: lea rbx, [rbx + r9 * 2]; jmp .Lska_chk
.Lska_4: lea rbx, [rbx + r9 * 4]; jmp .Lska_chk
.Lska_8: lea rbx, [rbx + r9 * 8]
.Lska_chk:
    cmp     rbx, r13
    ja      err_gguf
.Lska_done:
    pop     r9
    pop     r8
    ret

# ---- Math, Matmul, LM Head & Multi-Thread Worker Pool ----

load_norm_desc:
    mov     rsi, [rdi]
    mov     edx, dword ptr [rdi + 8]
    lea     rdi, [rip + wvec]
    call    dequant_row
    test    eax, eax
    jz      err_gguf
    ret

dot_avx2:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
.Ldot_lp:
    vmovups ymm4, [rsi]
    vfmadd231ps ymm0, ymm4, [rdi]
    vmovups ymm4, [rsi + 32]
    vfmadd231ps ymm1, ymm4, [rdi + 32]
    vmovups ymm4, [rsi + 64]
    vfmadd231ps ymm2, ymm4, [rdi + 64]
    vmovups ymm4, [rsi + 96]
    vfmadd231ps ymm3, ymm4, [rdi + 96]
    add     rsi, 128
    add     rdi, 128
    sub     rcx, 32
    jnz     .Ldot_lp
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

# matmul_desc(rdi=&desc, rsi=X[ntok,in], rdx=Y[ntok,out], rcx=in, r8=out)
matmul_desc:
    push    r12
    push    r13
    mov     rax, [rdi]
    mov     [rip + job_W], rax
    mov     eax, dword ptr [rdi + 8]
    mov     [rip + job_dt], rax
    mov     [rip + job_X], rsi
    mov     [rip + job_Y], rdx
    mov     [rip + job_in], rcx
    mov     [rip + job_out], r8
    mov     rdi, rcx
    mov     esi, dword ptr [rip + job_dt]
    call    row_bytes_for_dtype
    test    rax, rax
    jz      err_gguf
    mov     [rip + job_stride], rax
    cmp     qword ptr [rip + nthreads], 1
    ja      .Lmm_mt
    xor     r12d, r12d
    lea     r13, [rip + rowbuf]
    call    matmul_worker_slice
    pop     r13
    pop     r12
    ret
.Lmm_mt:
    mov     qword ptr [rip + job_op], 1
    mov     dword ptr [rip + job_done], 0
    lock add dword ptr [rip + job_gen], 1
    mov     eax, SYS_FUTEX
    lea     rdi, [rip + job_gen]
    mov     esi, FUTEX_WAKE_P
    mov     edx, 0x7FFFFFFF
    syscall
    xor     r12d, r12d
    lea     r13, [rip + rowbuf]
    call    matmul_worker_slice
    call    wait_workers_done
    pop     r13
    pop     r12
    ret

# matmul_worker_slice(r12=tid, r13=thread_local_rowbuf)
matmul_worker_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                 # [rsp]=rowbuf, [rsp+8]=r_end
    mov     [rsp], r13
    mov     rax, r12
    mul     qword ptr [rip + job_out]
    div     qword ptr [rip + nthreads]
    mov     rbx, rax                # r_start
    lea     rax, [r12 + 1]
    mul     qword ptr [rip + job_out]
    div     qword ptr [rip + nthreads]
    mov     [rsp + 8], rax          # r_end
    mov     r15, [rip + job_in]
    mov     rbp, [rip + job_out]
    mov     r14, [rip + job_Y]
    mov     rax, rbx
    imul    rax, [rip + job_stride]
    mov     r12, [rip + job_W]
    add     r12, rax
.Lmws_row:
    cmp     rbx, [rsp + 8]
    jae     .Lmws_done
    cmp     qword ptr [rip + ntok], 1
    jne     .Lmws_fallback
    mov     rsi, r12
    mov     rdi, [rip + job_X]
    mov     rcx, r15
    mov     edx, dword ptr [rip + job_dt]
    call    fused_dot_row
    test    eax, eax
    jz      .Lmws_fallback
    vmovss  dword ptr [r14 + rbx * 4], xmm0
    add     r12, [rip + job_stride]
    inc     rbx
    jmp     .Lmws_row
.Lmws_fallback:
    mov     rsi, r12
    mov     rdi, [rsp]
    mov     rcx, r15
    mov     edx, dword ptr [rip + job_dt]
    call    dequant_row
    xor     r9d, r9d
    mov     r10, [rip + job_X]
    lea     r11, [r14 + rbx * 4]
.Lmws_tok:
    mov     rsi, [rsp]
    mov     rdi, r10
    mov     rcx, r15
    call    dot_avx2
    vmovss  dword ptr [r11], xmm0
    lea     r10, [r10 + r15 * 4]
    lea     r11, [r11 + rbp * 4]
    inc     r9
    cmp     r9, [rip + ntok]
    jb      .Lmws_tok
    add     r12, [rip + job_stride]
    inc     rbx
    jmp     .Lmws_row
.Lmws_done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

# compute_lm_head(): logits[v] = softcap(logit_scale * dot(output.weight[v], hbuf))
compute_lm_head:
    push    r12
    push    r13
    mov     rax, [rip + global_output_desc]
    mov     [rip + job_W], rax
    mov     eax, dword ptr [rip + global_output_desc + 8]
    mov     [rip + job_dt], rax
    mov     edi, H
    mov     esi, eax
    call    row_bytes_for_dtype
    test    rax, rax
    jz      err_gguf
    mov     [rip + job_stride], rax
    cmp     qword ptr [rip + nthreads], 1
    ja      .Llmh_mt
    xor     r12d, r12d
    lea     r13, [rip + rowbuf]
    call    lm_head_worker_slice
    pop     r13
    pop     r12
    ret
.Llmh_mt:
    mov     qword ptr [rip + job_op], 2
    mov     dword ptr [rip + job_done], 0
    lock add dword ptr [rip + job_gen], 1
    mov     eax, SYS_FUTEX
    lea     rdi, [rip + job_gen]
    mov     esi, FUTEX_WAKE_P
    mov     edx, 0x7FFFFFFF
    syscall
    xor     r12d, r12d
    lea     r13, [rip + rowbuf]
    call    lm_head_worker_slice
    call    wait_workers_done
    pop     r13
    pop     r12
    ret

# lm_head_worker_slice(r12=tid, r13=thread_local_rowbuf) — 100% thread-safe (uses [rsp])
lm_head_worker_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16                 # [rsp]=f32 scratch, [rsp+8]=v_end
    mov     r14, r13                # rowbuf
    mov     rax, r12
    mul     qword ptr [rip + out_vocab]
    div     qword ptr [rip + nthreads]
    mov     rbx, rax                # v_start
    lea     rax, [r12 + 1]
    mul     qword ptr [rip + out_vocab]
    div     qword ptr [rip + nthreads]
    mov     [rsp + 8], rax          # v_end
    mov     rax, rbx
    imul    rax, [rip + job_stride]
    mov     r12, [rip + job_W]
    add     r12, rax
    mov     r15, [rip + logits_mmap_ptr]
.Llh_lp:
    cmp     rbx, [rsp + 8]
    jae     .Llh_done
    mov     rsi, r12
    lea     rdi, [rip + hbuf]
    mov     ecx, H
    mov     edx, dword ptr [rip + job_dt]
    call    fused_dot_row
    test    eax, eax
    jnz     .Llh_have_dot
    mov     rsi, r12
    mov     rdi, r14
    mov     ecx, H
    mov     edx, dword ptr [rip + job_dt]
    call    dequant_row
    mov     rsi, r14
    lea     rdi, [rip + hbuf]
    mov     ecx, H
    call    dot_avx2
.Llh_have_dot:
    vmovss  dword ptr [rsp], xmm0
    fld     dword ptr [rsp]
    fmul    qword ptr [rip + d_logit_scale]
    cmp     qword ptr [rip + softcap_on], 0
    je      .Llh_store
    fdiv    qword ptr [rip + d_softcap]
    fadd    st(0), st(0)            # 2z
    call    x87_exp                 # exp(2z)
    fld1
    faddp                           # exp(2z) + 1
    fld     qword ptr [rip + k_two]
    fdiv    st(0), st(1)            # 2 / (exp(2z) + 1)
    fstp    st(1)
    fld1
    fsub    st(0), st(1)            # 1 - 2 / (exp(2z) + 1) = tanh(z)
    fstp    st(1)
    fmul    qword ptr [rip + d_softcap]
.Llh_store:
    fstp    dword ptr [r15 + rbx * 4]
    add     r12, [rip + job_stride]
    inc     rbx
    jmp     .Llh_lp
.Llh_done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

# Raw sys_clone + sys_futex worker pool (zero libpthread)
start_worker_pool:
    mov     rax, [rip + nthreads]
    cmp     rax, 1
    jbe     .Lswp_ret
    push    r12
    push    r13
    dec     rax
    mov     [rip + nworkers], rax
    mov     dword ptr [rip + job_gen], 0
    mov     dword ptr [rip + job_done], 0
    mov     dword ptr [rip + alive_workers], 0
    mov     dword ptr [rip + pool_started], 1
    mov     r12d, 1                 # tid = 1..nthreads-1
.Lswp_spawn:
    cmp     r12, [rip + nthreads]
    jae     .Lswp_done
    mov     eax, SYS_MMAP
    xor     edi, edi
    mov     esi, WORKER_BYTES
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    syscall
    test    rax, rax
    js      err_io
    lea     rcx, [rip + worker_mem]
    mov     [rcx + r12 * 8], rax
    mov     r13, rax                # worker_base (rowbuf at +0)
    lea     rsi, [rax + WORKER_BYTES - 16]
    mov     [rsi], r12              # tid
    mov     [rsi + 8], r13          # rowbuf
    lock add dword ptr [rip + alive_workers], 1
    mov     eax, SYS_CLONE
    mov     edi, CLONE_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    syscall
    test    rax, rax
    js      err_io
    jz      worker_entry
    inc     r12
    jmp     .Lswp_spawn
.Lswp_done:
    pop     r13
    pop     r12
.Lswp_ret:
    ret

worker_entry:
    mov     r12, [rsp]              # tid
    mov     r13, [rsp + 8]          # rowbuf
    xor     ebx, ebx                # last seen gen
.Lwk_wait:
    mov     eax, dword ptr [rip + job_gen]
    cmp     eax, ebx
    jne     .Lwk_run
    mov     edx, ebx
    mov     eax, SYS_FUTEX
    lea     rdi, [rip + job_gen]
    mov     esi, FUTEX_WAIT_P
    xor     r10d, r10d
    syscall
    jmp     .Lwk_wait
.Lwk_run:
    mov     ebx, eax
    mov     rax, [rip + job_op]
    cmp     rax, 1
    je      .Lwk_mm
    cmp     rax, 2
    je      .Lwk_head
    jmp     .Lwk_exit
.Lwk_mm:
    call    matmul_worker_slice
    jmp     .Lwk_fin
.Lwk_head:
    call    lm_head_worker_slice
.Lwk_fin:
    mov     eax, 1
    lock xadd dword ptr [rip + job_done], eax
    inc     eax
    cmp     eax, dword ptr [rip + nworkers]
    jb      .Lwk_wait
    mov     eax, SYS_FUTEX
    lea     rdi, [rip + job_done]
    mov     esi, FUTEX_WAKE_P
    mov     edx, 1
    syscall
    jmp     .Lwk_wait
.Lwk_exit:
    lock sub dword ptr [rip + alive_workers], 1
    jnz     .Lwk_die
    mov     eax, SYS_FUTEX
    lea     rdi, [rip + alive_workers]
    mov     esi, FUTEX_WAKE_P
    mov     edx, 1
    syscall
.Lwk_die:
    mov     eax, SYS_EXIT
    xor     edi, edi
    syscall

wait_workers_done:
    mov     r8d, dword ptr [rip + nworkers]
.Lwwd_lp:
    mov     eax, dword ptr [rip + job_done]
    cmp     eax, r8d
    jae     .Lwwd_ret
    mov     edx, eax
    mov     eax, SYS_FUTEX
    lea     rdi, [rip + job_done]
    mov     esi, FUTEX_WAIT_P
    xor     r10d, r10d
    syscall
    jmp     .Lwwd_lp
.Lwwd_ret:
    ret

stop_worker_pool:
    cmp     dword ptr [rip + pool_started], 0
    je      .Lstp_ret
    push    r12
    mov     dword ptr [rip + pool_started], 0
    mov     qword ptr [rip + job_op], 3
    lock add dword ptr [rip + job_gen], 1
    mov     eax, SYS_FUTEX
    lea     rdi, [rip + job_gen]
    mov     esi, FUTEX_WAKE_P
    mov     edx, 0x7FFFFFFF
    syscall
.Lstp_wait:
    mov     eax, dword ptr [rip + alive_workers]
    test    eax, eax
    jz      .Lstp_unmap
    mov     edx, eax
    mov     eax, SYS_FUTEX
    lea     rdi, [rip + alive_workers]
    mov     esi, FUTEX_WAIT_P
    xor     r10d, r10d
    syscall
    jmp     .Lstp_wait
.Lstp_unmap:
    mov     r12d, 1
.Lstp_fr:
    cmp     r12, [rip + nthreads]
    jae     .Lstp_done
    lea     rax, [rip + worker_mem]
    mov     rdi, [rax + r12 * 8]
    test    rdi, rdi
    jz      .Lstp_nx
    mov     esi, WORKER_BYTES
    mov     eax, SYS_MUNMAP
    syscall
.Lstp_nx:
    inc     r12
    jmp     .Lstp_fr
.Lstp_done:
    pop     r12
.Lstp_ret:
    ret

# ---- RMSNorm, RoPE, Activations, Residuals ----

rmsnorm_rows:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi
    mov     r13, rdi
    mov     rbx, rdx
    mov     r14, rcx
    mov     r15, r8
.Lrn_row:
    mov     rsi, r12
    mov     rdi, r12
    mov     rcx, r14
    call    dot_avx2
    vcvtsi2ss xmm1, xmm1, r14
    vdivss  xmm0, xmm0, xmm1
    vaddss  xmm0, xmm0, xmm6
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, dword ptr [rip + f_one]
    vdivss  xmm1, xmm1, xmm0
    vbroadcastss ymm1, xmm1
    xor     ecx, ecx
.Lrn_col:
    vmulps  ymm0, ymm1, [r12 + rcx * 4]
    test    rbx, rbx
    jz      .Lrn_st
    vmulps  ymm0, ymm0, [rbx + rcx * 4]
.Lrn_st:
    vmovups [r13 + rcx * 4], ymm0
    add     rcx, 8
    cmp     rcx, r14
    jb      .Lrn_col
    lea     r12, [r12 + r14 * 4]
    lea     r13, [r13 + r14 * 4]
    dec     r15
    jnz     .Lrn_row
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

x87_pow2:
    fld     st(0)
    frndint
    fxch
    fsub    st(0), st(1)
    f2xm1
    fld1
    faddp
    fscale
    fstp    st(1)
    ret

x87_exp:
    fldl2e
    fmulp
    jmp     x87_pow2

# build_rope_tables(): cosT/sinT for absolute positions pos = cur_pos + t (t = 0..ntok-1)
build_rope_tables:
    xor     ecx, ecx
.Lbr_inv:
    lea     eax, [ecx + ecx]
    neg     eax
    mov     dword ptr [rip + scratch], eax
    fild    dword ptr [rip + scratch]
    fidiv   dword ptr [rip + i_hd]
    fld     dword ptr [rip + f_rope_base]
    fyl2x
    call    x87_pow2
    lea     rax, [rip + invf]
    fstp    dword ptr [rax + rcx * 4]
    inc     ecx
    cmp     ecx, 64
    jb      .Lbr_inv

    xor     r8d, r8d                # t = 0..ntok-1
.Lbr_pos:
    mov     rax, [rip + cur_pos]
    add     rax, r8                 # abs_pos = cur_pos + t
    mov     dword ptr [rip + scratch], eax
    imul    r9, r8, 64 * 4
    lea     rdi, [rip + cosT]
    lea     rsi, [rip + sinT]
    add     rdi, r9
    add     rsi, r9
    xor     ecx, ecx
.Lbr_j:
    fild    dword ptr [rip + scratch]
    lea     rax, [rip + invf]
    fmul    dword ptr [rax + rcx * 4]
    fsincos
    fstp    dword ptr [rdi + rcx * 4]
    fstp    dword ptr [rsi + rcx * 4]
    inc     ecx
    cmp     ecx, 64
    jb      .Lbr_j
    inc     r8
    cmp     r8, [rip + ntok]
    jb      .Lbr_pos
    ret

apply_rope_norm:
    xor     r8d, r8d
.Larn_pos:
    imul    rax, r8, 64 * 4
    lea     r10, [rip + cosT]
    lea     r11, [rip + sinT]
    add     r10, rax
    add     r11, rax
    mov     r9d, esi
.Larn_hd:
    xor     ecx, ecx
.Larn_j:
    vmovss  xmm0, dword ptr [rdi + rcx * 8]
    vmovss  xmm1, dword ptr [rdi + rcx * 8 + 4]
    vmovss  xmm2, dword ptr [r10 + rcx * 4]
    vmovss  xmm3, dword ptr [r11 + rcx * 4]
    vmulss  xmm4, xmm0, xmm2
    vmulss  xmm5, xmm1, xmm3
    vsubss  xmm4, xmm4, xmm5
    vmulss  xmm5, xmm0, xmm3
    vmulss  xmm6, xmm1, xmm2
    vaddss  xmm5, xmm5, xmm6
    vmovss  dword ptr [rdi + rcx * 8], xmm4
    vmovss  dword ptr [rdi + rcx * 8 + 4], xmm5
    inc     ecx
    cmp     ecx, 64
    jb      .Larn_j
    add     rdi, HD * 4
    dec     r9d
    jnz     .Larn_hd
    inc     r8
    cmp     r8, [rip + ntok]
    jb      .Larn_pos
    ret

apply_sigmoid_mul:
.Lsm_lp:
    fld     dword ptr [rsi]
    fchs
    call    x87_exp
    fld1
    faddp
    fld1
    fdiv    st(0), st(1)
    fstp    st(1)
    fstp    dword ptr [rip + scratch]
    vmovss  xmm0, dword ptr [rdi]
    vmulss  xmm0, xmm0, dword ptr [rip + scratch]
    vmovss  dword ptr [rdi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rcx
    jnz     .Lsm_lp
    ret

apply_swiglu:
.Lsw_lp:
    fld     dword ptr [rdi]
    fld     st(0)
    fchs
    call    x87_exp
    fld1
    faddp
    fxch
    fdiv    st(0), st(1)
    fstp    st(1)
    fstp    dword ptr [rdi]
    vmovss  xmm0, dword ptr [rdi]
    vmulss  xmm0, xmm0, dword ptr [rsi]
    vmovss  dword ptr [rdi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rcx
    jnz     .Lsw_lp
    ret

add_vecs:
.Lav_lp:
    vmovups ymm0, [rsi]
    vaddps  ymm0, ymm0, [rdx]
    vmovups [rdi], ymm0
    add     rdi, 32
    add     rsi, 32
    add     rdx, 32
    sub     rcx, 8
    jnz     .Lav_lp
    ret

# ---- Utility Helpers (CPUID, Affinity, Strings, Numbers, I/O) ----

check_isa:
    push    rbx
    xor     r8d, r8d
    xor     eax, eax
    cpuid
    cmp     eax, 7
    jb      .Lci_ret
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    test    ecx, (1 << 28)
    jz      .Lci_fma
    or      r8d, 1
.Lci_fma:
    test    ecx, (1 << 12)
    jz      .Lci_osx
    or      r8d, 4
.Lci_osx:
    test    ecx, (1 << 27)
    jz      .Lci_l7
    xor     ecx, ecx
    xgetbv
    and     eax, 6
    cmp     eax, 6
    jne     .Lci_l7
    or      r8d, 16
.Lci_l7:
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, (1 << 5)
    jz      .Lci_ret
    or      r8d, 2
.Lci_ret:
    and     r8d, ISA_REQ
    cmp     r8d, ISA_REQ
    sete    al
    movzx   eax, al
    pop     rbx
    ret

detect_online_cpus:
    mov     eax, SYS_SCHED_GAFF
    xor     edi, edi
    mov     esi, 128
    lea     rdx, [rip + cpu_mask]
    syscall
    test    rax, rax
    jle     .Ldoc_1
    mov     rcx, rax
    lea     rsi, [rip + cpu_mask]
    xor     eax, eax
    xor     r8d, r8d
.Ldoc_b:
    cmp     r8, rcx
    jae     .Ldoc_cl
    movzx   edx, byte ptr [rsi + r8]
.Ldoc_bit:
    test    edx, edx
    jz      .Ldoc_nx
    mov     r9d, edx
    dec     r9d
    and     edx, r9d
    inc     rax
    jmp     .Ldoc_bit
.Ldoc_nx:
    inc     r8
    jmp     .Ldoc_b
.Ldoc_cl:
    test    rax, rax
    jz      .Ldoc_1
    cmp     rax, MAX_THREADS
    jbe     .Ldoc_ret
    mov     eax, MAX_THREADS
.Ldoc_ret:
    ret
.Ldoc_1:
    mov     eax, 1
    ret

streq:
    xor     ecx, ecx
.Lse_lp:
    mov     al, byte ptr [rdi + rcx]
    cmp     al, byte ptr [rsi + rcx]
    jne     .Lse_no
    test    al, al
    jz      .Lse_yes
    inc     rcx
    jmp     .Lse_lp
.Lse_yes:
    mov     eax, 1
    ret
.Lse_no:
    xor     eax, eax
    ret

streq_len:
    xor     edx, edx
.Lsel_lp:
    cmp     rdx, rcx
    jae     .Lsel_end
    mov     al, byte ptr [rdi + rdx]
    test    al, al
    jz      .Lsel_no
    cmp     al, byte ptr [rsi + rdx]
    jne     .Lsel_no
    inc     rdx
    jmp     .Lsel_lp
.Lsel_end:
    cmp     byte ptr [rdi + rdx], 0
    jne     .Lsel_no
    mov     eax, 1
    ret
.Lsel_no:
    xor     eax, eax
    ret

parse_u32:
    xor     eax, eax
    xor     ecx, ecx
.Lpu_lp:
    movzx   edx, byte ptr [rdi + rcx]
    test    dl, dl
    jz      .Lpu_end
    sub     edx, '0'
    cmp     edx, 9
    ja      .Lpu_bad
    imul    rax, rax, 10
    add     rax, rdx
    cmp     rax, 10000000
    ja      .Lpu_bad
    inc     rcx
    jmp     .Lpu_lp
.Lpu_end:
    test    ecx, ecx
    jz      .Lpu_bad
    mov     edx, 1
    ret
.Lpu_bad:
    xor     edx, edx
    ret

parse_tokens_csv:
    xor     r8d, r8d
.Lpt_next:
    movzx   eax, byte ptr [rdi]
    test    al, al
    jz      err_tok
    xor     edx, edx
    xor     ecx, ecx
.Lpt_dig:
    movzx   eax, byte ptr [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .Lpt_endnum
    imul    rdx, rdx, 10
    add     rdx, rax
    cmp     rdx, [rip + n_vocab]
    jae     err_tok
    inc     rdi
    inc     ecx
    jmp     .Lpt_dig
.Lpt_endnum:
    test    ecx, ecx
    jz      err_tok
    cmp     r8, TMAX
    jae     err_tok
    lea     rax, [rip + tokens]
    mov     dword ptr [rax + r8 * 4], edx
    inc     r8
    movzx   eax, byte ptr [rdi]
    test    al, al
    jz      .Lpt_done
    cmp     al, ','
    jne     err_tok
    inc     rdi
    jmp     .Lpt_next
.Lpt_done:
    mov     [rip + ntok], r8
    ret

read_stdin_tokens:
    xor     ebx, ebx
.Lrst_lp:
    mov     eax, SYS_READ
    xor     edi, edi
    lea     rsi, [rip + tokens]
    add     rsi, rbx
    mov     edx, TMAX * 4 + 4
    sub     edx, ebx
    jz      err_tok
    syscall
    cmp     rax, -4
    je      .Lrst_lp
    test    rax, rax
    js      err_tok
    jz      .Lrst_done
    add     rbx, rax
    jmp     .Lrst_lp
.Lrst_done:
    test    ebx, 3
    jnz     err_tok
    shr     ebx, 2
    jz      err_tok
    cmp     ebx, TMAX
    ja      err_tok
    mov     [rip + ntok], rbx
    xor     ecx, ecx
.Lrst_chk:
    lea     rax, [rip + tokens]
    mov     eax, dword ptr [rax + rcx * 4]
    cmp     rax, [rip + n_vocab]
    jae     err_tok
    inc     ecx
    cmp     rcx, rbx
    jb      .Lrst_chk
    ret

write_fd:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.Lwf_lp:
    test    r13, r13
    jz      .Lwf_ok
    mov     eax, SYS_WRITE
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    cmp     rax, -4
    je      .Lwf_lp
    test    rax, rax
    jle     err_io
    add     r12, rax
    sub     r13, rax
    jmp     .Lwf_lp
.Lwf_ok:
    pop     r13
    pop     r12
    pop     rbx
    ret

write_num_fd:
    push    rbx
    mov     ebx, edi
    lea     rsi, [rip + numbuf + 23]
    xor     ecx, ecx
    mov     r8d, 10
.Lwn_lp:
    xor     edx, edx
    div     r8
    add     dl, '0'
    dec     rsi
    mov     byte ptr [rsi], dl
    inc     ecx
    test    rax, rax
    jnz     .Lwn_lp
    mov     edi, ebx
    mov     edx, ecx
    call    write_fd
    pop     rbx
    ret

now_ns:
    mov     eax, SYS_CLOCK_GET
    mov     edi, CLOCK_MONO
    lea     rsi, [rip + tsbuf]
    syscall
    test    rax, rax
    js      .Lnns_0
    mov     rax, [rip + tsbuf]
    imul    rax, rax, 1000000000
    add     rax, [rip + tsbuf + 8]
    ret
.Lnns_0:
    xor     eax, eax
    ret

emit_bench_report:
    push    rbx
    push    r12
    push    r13
    push    r14
    # prefill_ns -> r12, decode_ns -> r13, decode_tokens -> r14
    mov     r12, [rip + t_prefill_end]
    sub     r12, [rip + t_prefill_start]
    jns     .Lbr_pf_ok
    xor     r12d, r12d
.Lbr_pf_ok:
    mov     r13, [rip + t_total_end]
    sub     r13, [rip + t_prefill_end]
    jns     .Lbr_dc_ok
    xor     r13d, r13d
.Lbr_dc_ok:
    mov     r14, [rip + gen_step]
    test    r14, r14
    jz      .Lbr_dt_ok
    dec     r14                     # decode_tokens = gen_step - 1 (steps after prefill)
.Lbr_dt_ok:
    # binary_bytes via stat("/proc/self/exe")
    mov     eax, SYS_STAT
    lea     rdi, [rip + p_self_exe]
    lea     rsi, [rip + statb]
    syscall
    xor     ebx, ebx
    test    rax, rax
    jnz     .Lbr_p1
    mov     rbx, [rip + statb + 48]
.Lbr_p1:
    SAY     1, m_b1
    mov     edi, 1
    mov     rax, rbx
    call    write_num_fd

    SAY     1, m_b2
    mov     edi, 1
    mov     rax, [rip + fsize]
    call    write_num_fd

    SAY     1, m_b3
    mov     eax, SYS_GETRUSAGE
    xor     edi, edi
    lea     rsi, [rip + rusage_buf]
    syscall
    test    rax, rax
    jz      .Lbr_rss_ok
    xor     eax, eax
    jmp     .Lbr_rss
.Lbr_rss_ok:
    mov     rax, [rip + rusage_buf + RU_MAXRSS_OFF]
.Lbr_rss:
    mov     edi, 1
    call    write_num_fd

    SAY     1, m_b4
    mov     edi, 1
    mov     rax, [rip + nthreads]
    call    write_num_fd

    SAY     1, m_b5
    mov     edi, 1
    mov     rax, [rip + prompt_ntok]
    call    write_num_fd

    SAY     1, m_b6
    mov     rax, r12
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     edi, 1
    call    write_num_fd

    SAY     1, m_b7
    mov     edi, 1
    mov     rax, r14
    call    write_num_fd

    SAY     1, m_b8
    mov     rax, r13
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     edi, 1
    call    write_num_fd

    SAY     1, m_b9
    test    r14, r14
    jz      .Lbr_zero_tps
    test    r13, r13
    jz      .Lbr_zero_tps
    # centi_tps = (decode_tokens * 100_000_000_000) / decode_ns
    mov     rax, r14
    movabs  rcx, 100000000000
    mul     rcx                     # rdx:rax = decode_tokens * 1e11
    div     r13                     # rax = centi_tps
    xor     edx, edx
    mov     rcx, 100
    div     rcx                     # rax = whole, rdx = frac (0..99)
    mov     rbx, rdx
    mov     edi, 1
    call    write_num_fd
    SAY     1, m_dot
    cmp     rbx, 10
    jae     .Lbr_frac
    SAY     1, m_zero
.Lbr_frac:
    mov     edi, 1
    mov     rax, rbx
    call    write_num_fd
    SAY     1, m_nl
    jmp     .Lbr_ret
.Lbr_zero_tps:
    SAY     1, m_zero
    SAY     1, m_dot
    SAY     1, m_zero
    SAY     1, m_zero
    SAY     1, m_nl
.Lbr_ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

write_file_all:
    push    rbx
    push    rsi
    push    rdx
    mov     eax, SYS_OPEN
    mov     esi, O_WR_CREAT
    mov     edx, MODE_0644
    syscall
    test    rax, rax
    js      err_io
    mov     rbx, rax
    pop     rdx
    pop     rsi
    mov     edi, ebx
    call    write_fd
    mov     eax, SYS_CLOSE
    mov     edi, ebx
    syscall
    pop     rbx
    ret

.section .note.GNU-stack,"",@progbits
