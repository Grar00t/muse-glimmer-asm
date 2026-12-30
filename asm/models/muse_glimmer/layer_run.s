# mg_layer0.s: Standalone zero-libc x86-64 static ELF executing Muse-Glimmer-1.5-30B
# embeddings + full Layer 0 directly from a mapped GGUF v3 file.
#
# Usage:
#   mg-layer0 <model.gguf> [--tokens ID,...] [--stage NAME] [--out FILE] [--quiet]
#
# Architecture verified against llama.cpp (rev 2f90a7aab, src/models/muse-glimmer.cpp):
#   H=6656, NQ=4096 (32x128), NKV=256 (2x128, 16:1 GQA), FF=19968 (SwiGLU)
#   1. token_embd lookup + weightless RMSNorm (embd_norm, eps=f_norm_rms_eps)
#   2. attn_norm (RMSNorm, eps=f_norm_rms_eps) -> saved as attn_inp
#   3. Q (4096), K (256), V (256) projections (separate or fused attn_qkv)
#   4. Per-head QK-norm (HD=128) + LLAMA_ROPE_TYPE_NORM (consecutive pairs, theta=500000)
#   5. 16:1 GQA causal SDPA (kq_scale = 1/sqrt(128))
#   6. Attention output gate: att *= sigmoid(blk.0.attn_gate @ attn_inp)
#   7. o_proj -> attn_post_norm (post_norm_eps = 1e-8f) + residual
#   8. ffn_norm -> SwiGLU (silu(ffn_gate) * ffn_up -> ffn_down)
#   9. ffn_post_norm (post_norm_eps = 1e-8f) + residual
#
# Exit codes: 0=ok, 64=usage, 65=bad tokens, 72=missing AVX2/FMA/OS_YMM, 74=bad GGUF/dtype

.intel_syntax noprefix

.equ H,          6656
.equ NQ,         4096               # 32 heads x 128
.equ NKV,        256                # 2 kv heads x 128
.equ HD,         128
.equ FF,         19968
.equ TMAX,       16
.equ O_WR_CREAT, 0x241              # O_WRONLY|O_CREAT|O_TRUNC
.equ MODE_0644,  0x1A4
.equ GGUF_MAGIC, 0x46554747         # "GGUF"
.equ ISA_REQ,    23                 # AVX(1)|AVX2(2)|FMA(4)|OS_YMM(16)

# Tensor slot indices in t_ptr[] / t_dt[] / t_rows[]
.equ T_EMBD,      0
.equ T_ANORM,     1
.equ T_WQ,        2
.equ T_WK,        3
.equ T_WV,        4
.equ T_QNORM,     5
.equ T_KNORM,     6
.equ T_AGATE,     7
.equ T_WO,        8
.equ T_APNORM,    9
.equ T_FNORM,     10
.equ T_FGATE,     11
.equ T_FUP,       12
.equ T_FDOWN,     13
.equ T_FPNORM,    14
.equ T_WQKV,      15
.equ T_COUNT,     16

# Stage IDs
.equ ST_LOUT,     0
.equ ST_EMBD,     1
.equ ST_ANORM,    2
.equ ST_Q,        3
.equ ST_K,        4
.equ ST_V,        5
.equ ST_AOUT,     6
.equ ST_AGATED,   7
.equ ST_FFNINP,   8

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
.balign 8
f_one:         .float 1.0
f_kq_scale:    .float 0.08838834764831845   # 1 / sqrt(128)
f_post_eps:    .float 0.00000001            # 1e-8f (muse-glimmer.cpp:64)
f_def_eps:     .float 0.00001               # fallback 1e-5f if KV absent
f_def_rope:    .float 500000.0              # default local RoPE theta
i_hd:          .long 128

opt_tokens:    .asciz "--tokens"
opt_layer:     .asciz "--layer"
opt_stage:     .asciz "--stage"
opt_out:       .asciz "--out"
opt_q1:        .asciz "-q"
opt_q2:        .asciz "--quiet"
opt_h1:        .asciz "-h"
opt_h2:        .asciz "--help"

st_lout:       .asciz "l_out"
st_embd:       .asciz "embd"
st_anorm:      .asciz "attn_norm"
st_q:          .asciz "q"
st_k:          .asciz "k"
st_v:          .asciz "v"
st_aout:       .asciz "attn_out"
st_agated:     .asciz "attn_gated"
st_ffninp:     .asciz "ffn_inp"

kv_align:      .asciz "general.alignment"
kv_eps:        .asciz "muse-glimmer.attention.layer_norm_rms_epsilon"
kv_rope:       .asciz "muse-glimmer.rope.freq_base"
kv_rope_swa:   .asciz "muse-glimmer.rope.freq_base_swa"

tn_embd:       .asciz "token_embd.weight"
tn_anorm:      .asciz "attn_norm.weight"
tn_wq:         .asciz "attn_q.weight"
tn_wk:         .asciz "attn_k.weight"
tn_wv:         .asciz "attn_v.weight"
tn_qnorm:      .asciz "attn_q_norm.weight"
tn_knorm:      .asciz "attn_k_norm.weight"
tn_agate:      .asciz "attn_gate.weight"
tn_wo:         .asciz "attn_output.weight"
tn_apnorm:     .asciz "post_attention_norm.weight"
tn_fnorm:      .asciz "ffn_norm.weight"
tn_fgate:      .asciz "ffn_gate.weight"
tn_fup:        .asciz "ffn_up.weight"
tn_fdown:      .asciz "ffn_down.weight"
tn_fpnorm:     .asciz "post_ffw_norm.weight"
tn_wqkv:       .asciz "attn_qkv.weight"

.balign 8
tn_table:
    .quad tn_embd, tn_anorm, tn_wq, tn_wk, tn_wv, tn_qnorm, tn_knorm, tn_agate
    .quad tn_wo, tn_apnorm, tn_fnorm, tn_fgate, tn_fup, tn_fdown, tn_fpnorm, tn_wqkv

MSG m_usage,  "usage: mg-layer0 <model.gguf> [--layer 0..51] [--tokens ID,...] [--stage embd|attn_norm|q|k|v|attn_out|attn_gated|ffn_inp|l_out] [--out FILE] [--quiet]\n"
MSG m_noisa,  "error: CPU missing required ISA (AVX2 + FMA + OS YMM)\n"
MSG m_io,     "error: cannot open/map GGUF or write output\n"
MSG m_badgguf,"error: invalid GGUF, missing layer tensor, or unsupported quant dtype\n"
MSG m_badtok, "error: need 1..16 token ids < n_vocab (via --tokens CSV or uint32 LE stdin)\n"
MSG m_s_embd, "[mg-layer0] stage 1/6: token_embd + weightless embd_norm (H=6656)\n"
MSG m_s_qkv,  "[mg-layer0] stage 2/6: attn_norm + Q(4096) K(256) V(256) + QK-norm\n"
MSG m_s_nope, "[mg-layer0] global layer (NoPE): skipping RoPE per muse-glimmer.cpp:14\n"
MSG m_s_rope, "[mg-layer0] local layer (SWA=2048): applying LLAMA_ROPE_TYPE_NORM\n"
MSG m_s_sdpa, "[mg-layer0] stage 3/6: 16:1 GQA causal SDPA (32Q/2KV, hd=128, scale=1/sqrt(128))\n"
MSG m_s_gate, "[mg-layer0] stage 4/6: sigmoid(attn_gate @ attn_inp) * attn_out -> o_proj + post_norm(1e-8)\n"
MSG m_s_ffn,  "[mg-layer0] stage 5/6: ffn_norm + SwiGLU(19968) -> ffn_down + post_norm(1e-8)\n"
MSG m_s_done, "[mg-layer0] stage 6/6: layer 0 complete\n"

.section .bss
.balign 64
x:          .skip TMAX*H*4
inpSA:      .skip TMAX*H*4
hbuf:       .skip TMAX*H*4
tbuf:       .skip TMAX*H*4
qbuf:       .skip TMAX*NQ*4
kbuf:       .skip TMAX*NKV*4
vbuf:       .skip TMAX*NKV*4
att:        .skip TMAX*NQ*4
gatebuf:    .skip TMAX*NQ*4
gbuf:       .skip TMAX*FF*4
ubuf:       .skip TMAX*FF*4
rowbuf:     .skip FF*4
wvec:       .skip H*4
cosT:       .skip TMAX*64*4
sinT:       .skip TMAX*64*4
invf:       .skip 64*4
scores:     .skip TMAX*4
tokens:     .skip TMAX*4+4
statb:      .skip 144
t_off:      .skip T_COUNT*8
t_ptr:      .skip T_COUNT*8
t_dt:       .skip T_COUNT*8
t_seen:     .skip T_COUNT*8
t_ne0:      .skip T_COUNT*8
t_ne1:      .skip T_COUNT*8
base:       .skip 8
fsize:      .skip 8
align_val:  .skip 8
data_start: .skip 8
n_vocab:    .skip 8
ntok:       .skip 8
p_gguf:     .skip 8
p_tokens:   .skip 8
p_out:      .skip 8
layer_idx:  .skip 8
blk_pfx:    .skip 16
blk_pfx_len:.skip 8
stage_id:   .skip 8
quiet:      .skip 8
f_rms_eps:  .skip 4
f_rope_base:.skip 4
scratch:    .skip 16

.section .text
.globl _start
_start:
    # Default hyperparams
    mov     qword ptr [rip + align_val], 32
    mov     eax, dword ptr [rip + f_def_eps]
    mov     dword ptr [rip + f_rms_eps], eax
    mov     eax, dword ptr [rip + f_def_rope]
    mov     dword ptr [rip + f_rope_base], eax
    mov     qword ptr [rip + stage_id], ST_LOUT

    # Parse argv
    mov     r12, [rsp]              # argc
    lea     r13, [rsp + 8]          # argv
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
    lea     rsi, [rip + opt_layer]
    call    streq
    test    eax, eax
    jnz     .Lset_layer
    mov     rdi, rbx
    lea     rsi, [rip + opt_stage]
    call    streq
    test    eax, eax
    jnz     .Lset_stage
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
.Lset_tok:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rax, [r13 + r14 * 8]
    mov     [rip + p_tokens], rax
    inc     r14
    jmp     .Larg_lp
.Lset_layer:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_u32_simple
    test    edx, edx
    jz      err_usage
    cmp     eax, 51
    ja      err_usage
    mov     [rip + layer_idx], rax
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
.Lset_stage:
    inc     r14
    cmp     r14, r12
    jae     err_usage
    mov     rdi, [r13 + r14 * 8]
    call    parse_stage
    cmp     eax, 0
    jl      err_usage
    mov     [rip + stage_id], rax
    inc     r14
    jmp     .Larg_lp

.Larg_done:
    cmp     qword ptr [rip + p_gguf], 0
    je      err_usage

    # Startup CPUID guard (AVX + AVX2 + FMA + OS_YMM)
    call    check_isa
    test    eax, eax
    jz      err_isa

    # Open + fstat + mmap GGUF
    mov     eax, 2                  # sys_open
    mov     rdi, [rip + p_gguf]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      err_io
    mov     r12, rax                # fd
    mov     eax, 5                  # sys_fstat
    mov     rdi, r12
    lea     rsi, [rip + statb]
    syscall
    test    rax, rax
    jnz     err_io
    mov     rax, [rip + statb + 48]
    cmp     rax, 64
    jb      err_gguf
    mov     [rip + fsize], rax
    mov     eax, 9                  # sys_mmap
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
    mov     eax, 3                  # sys_close
    mov     rdi, r12
    syscall

    # Build "blk.<layer_idx>." prefix and parse GGUF header, KV metadata, and layer tensors
    call    build_blk_prefix
    call    parse_gguf

    # Parse tokens (--tokens CSV or uint32 LE stdin)
    mov     rdi, [rip + p_tokens]
    test    rdi, rdi
    jz      .Lread_stdin_toks
    call    parse_tokens_csv
    jmp     .Ltoks_ok
.Lread_stdin_toks:
    call    read_stdin_tokens
.Ltoks_ok:

    # ---- Stage 1: token_embd lookup + weightless embd_norm ----
    LOG     m_s_embd
    mov     rdi, H
    mov     esi, dword ptr [rip + t_dt + T_EMBD * 8]
    call    row_bytes_for_dtype
    mov     r14, rax                # embd row stride bytes
    xor     r13d, r13d
.Lemb_lp:
    lea     rax, [rip + tokens]
    mov     eax, dword ptr [rax + r13 * 4]
    imul    rax, r14
    add     rax, [rip + t_ptr + T_EMBD * 8]
    mov     rsi, rax
    imul    rdi, r13, H * 4
    lea     rcx, [rip + x]
    add     rdi, rcx
    mov     ecx, H
    mov     edx, dword ptr [rip + t_dt + T_EMBD * 8]
    call    dequant_row
    test    eax, eax
    jz      err_gguf
    inc     r13
    cmp     r13, [rip + ntok]
    jb      .Lemb_lp

    # Weightless RMSNorm on embeddings (muse-glimmer.cpp:70)
    lea     rsi, [rip + x]
    lea     rdi, [rip + x]
    xor     edx, edx
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    cmp     qword ptr [rip + stage_id], ST_EMBD
    jne     .Ls2_start
    lea     rsi, [rip + x]
    imul    rdx, [rip + ntok], H * 4
    call    emit_output
    jmp     done_ok

.Ls2_start:
    # Save inpSA = x
    lea     rdi, [rip + inpSA]
    lea     rsi, [rip + x]
    imul    rcx, [rip + ntok], H
    rep     movsd

    # ---- Stage 2: attn_norm + Q/K/V + QK-norm + RoPE (NORM) ----
    LOG     m_s_qkv
    mov     edi, T_ANORM
    mov     ecx, H
    call    load_norm_vec
    lea     rsi, [rip + x]
    lea     rdi, [rip + hbuf]       # hbuf holds attn_inp (reused for attn_gate!)
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    cmp     qword ptr [rip + stage_id], ST_ANORM
    jne     .Ldo_qkv
    lea     rsi, [rip + hbuf]
    imul    rdx, [rip + ntok], H * 4
    call    emit_output
    jmp     done_ok

.Ldo_qkv:
    mov     edi, T_WQ
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + qbuf]
    mov     ecx, H
    mov     r8d, NQ
    call    matmul_tensor

    mov     edi, T_WK
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + kbuf]
    mov     ecx, H
    mov     r8d, NKV
    call    matmul_tensor

    mov     edi, T_WV
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + vbuf]
    mov     ecx, H
    mov     r8d, NKV
    call    matmul_tensor

    cmp     qword ptr [rip + stage_id], ST_V
    jne     .Ldo_qknorm
    lea     rsi, [rip + vbuf]
    imul    rdx, [rip + ntok], NKV * 4
    call    emit_output
    jmp     done_ok

.Ldo_qknorm:
    # QK-norm (per head of HD=128)
    mov     edi, T_QNORM
    mov     ecx, HD
    call    load_norm_vec
    lea     rsi, [rip + qbuf]
    lea     rdi, [rip + qbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, HD
    mov     r8, [rip + ntok]
    shl     r8, 5                   # ntok * 32 heads
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    mov     edi, T_KNORM
    mov     ecx, HD
    call    load_norm_vec
    lea     rsi, [rip + kbuf]
    lea     rdi, [rip + kbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, HD
    mov     r8, [rip + ntok]
    shl     r8, 1                   # ntok * 2 kv heads
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    # Local layer (layer_idx % 4 != 3): apply LLAMA_ROPE_TYPE_NORM; Global (== 3): NoPE!
    mov     rax, [rip + layer_idx]
    and     eax, 3
    cmp     eax, 3
    je      .Lskip_rope_nope
    LOG     m_s_rope
    call    build_rope_tables
    lea     rdi, [rip + qbuf]
    mov     esi, 32
    call    apply_rope_norm
    lea     rdi, [rip + kbuf]
    mov     esi, 2
    call    apply_rope_norm
    jmp     .Lrope_done
.Lskip_rope_nope:
    LOG     m_s_nope
.Lrope_done:

    cmp     qword ptr [rip + stage_id], ST_Q
    jne     .Lchk_st_k
    lea     rsi, [rip + qbuf]
    imul    rdx, [rip + ntok], NQ * 4
    call    emit_output
    jmp     done_ok
.Lchk_st_k:
    cmp     qword ptr [rip + stage_id], ST_K
    jne     .Ls3_start
    lea     rsi, [rip + kbuf]
    imul    rdx, [rip + ntok], NKV * 4
    call    emit_output
    jmp     done_ok

.Ls3_start:
    # ---- Stage 3: 16:1 GQA Causal SDPA (scale = 1/sqrt(128)) ----
    LOG     m_s_sdpa
    call    attention_gqa16

    cmp     qword ptr [rip + stage_id], ST_AOUT
    jne     .Ls4_start
    lea     rsi, [rip + att]
    imul    rdx, [rip + ntok], NQ * 4
    call    emit_output
    jmp     done_ok

.Ls4_start:
    # ---- Stage 4: Attention Output Gate + o_proj + attn_post_norm(1e-8) + residual ----
    LOG     m_s_gate
    mov     edi, T_AGATE
    lea     rsi, [rip + hbuf]       # attn_inp!
    lea     rdx, [rip + gatebuf]
    mov     ecx, H
    mov     r8d, NQ
    call    matmul_tensor

    # att[i] *= sigmoid(gatebuf[i])
    lea     rdi, [rip + att]
    lea     rsi, [rip + gatebuf]
    imul    rcx, [rip + ntok], NQ
    call    apply_sigmoid_mul

    cmp     qword ptr [rip + stage_id], ST_AGATED
    jne     .Ldo_oproj
    lea     rsi, [rip + att]
    imul    rdx, [rip + ntok], NQ * 4
    call    emit_output
    jmp     done_ok

.Ldo_oproj:
    mov     edi, T_WO
    lea     rsi, [rip + att]
    lea     rdx, [rip + tbuf]
    mov     ecx, NQ
    mov     r8d, H
    call    matmul_tensor

    # attn_post_norm uses post_norm_eps = 1e-8f (muse-glimmer.cpp:64,132)
    mov     edi, T_APNORM
    mov     ecx, H
    call    load_norm_vec
    lea     rsi, [rip + tbuf]
    lea     rdi, [rip + tbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_post_eps]
    call    rmsnorm_rows

    # ffn_inp = inpSA + tbuf -> x
    lea     rdi, [rip + x]
    lea     rsi, [rip + inpSA]
    lea     rdx, [rip + tbuf]
    imul    rcx, [rip + ntok], H
    call    add_vecs

    cmp     qword ptr [rip + stage_id], ST_FFNINP
    jne     .Ls5_start
    lea     rsi, [rip + x]
    imul    rdx, [rip + ntok], H * 4
    call    emit_output
    jmp     done_ok

.Ls5_start:
    # ---- Stage 5: ffn_norm + SwiGLU(19968) + ffn_post_norm(1e-8) + residual ----
    LOG     m_s_ffn
    mov     edi, T_FNORM
    mov     ecx, H
    call    load_norm_vec
    lea     rsi, [rip + x]
    lea     rdi, [rip + hbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_rms_eps]
    call    rmsnorm_rows

    mov     edi, T_FGATE
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + gbuf]
    mov     ecx, H
    mov     r8d, FF
    call    matmul_tensor

    mov     edi, T_FUP
    lea     rsi, [rip + hbuf]
    lea     rdx, [rip + ubuf]
    mov     ecx, H
    mov     r8d, FF
    call    matmul_tensor

    # SwiGLU: gbuf[i] = silu(gbuf[i]) * ubuf[i]
    lea     rdi, [rip + gbuf]
    lea     rsi, [rip + ubuf]
    imul    rcx, [rip + ntok], FF
    call    apply_swiglu

    mov     edi, T_FDOWN
    lea     rsi, [rip + gbuf]
    lea     rdx, [rip + tbuf]
    mov     ecx, FF
    mov     r8d, H
    call    matmul_tensor

    # ffn_post_norm uses post_norm_eps = 1e-8f (muse-glimmer.cpp:154)
    mov     edi, T_FPNORM
    mov     ecx, H
    call    load_norm_vec
    lea     rsi, [rip + tbuf]
    lea     rdi, [rip + tbuf]
    lea     rdx, [rip + wvec]
    mov     ecx, H
    mov     r8, [rip + ntok]
    vmovss  xmm6, dword ptr [rip + f_post_eps]
    call    rmsnorm_rows

    # l_out = x + tbuf -> x
    lea     rdi, [rip + x]
    lea     rsi, [rip + x]
    lea     rdx, [rip + tbuf]
    imul    rcx, [rip + ntok], H
    call    add_vecs

    LOG     m_s_done
    lea     rsi, [rip + x]
    imul    rdx, [rip + ntok], H * 4
    call    emit_output

done_ok:
    xor     edi, edi
exit_now:
    mov     eax, 231                # sys_exit_group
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

# ---- GGUF v3 parser (pure x86-64) ----
parse_gguf:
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
    mov     ebx, 24                 # cursor offset

    # Loop over n_kv metadata entries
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
    mov     r8d, dword ptr [r12 + rbx] # value type (preserved across streq_len)
    add     rbx, 4

    # Check general.alignment (vt=4 u32)
    cmp     r8d, 4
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
    cmp     r8d, 6
    jne     .Lkv_skip
    lea     rax, [rbx + 4]
    cmp     rax, r13
    ja      err_gguf
    lea     rdi, [rip + kv_eps]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lkv_chk_rope
    mov     eax, dword ptr [r12 + rbx]
    mov     dword ptr [rip + f_rms_eps], eax
    add     rbx, 4
    jmp     .Lkv_lp
.Lkv_chk_rope:
    lea     rdi, [rip + kv_rope]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jnz     .Lkv_set_rope
    lea     rdi, [rip + kv_rope_swa]
    mov     rcx, rbp
    call    streq_len
    test    eax, eax
    jz      .Lkv_skip
.Lkv_set_rope:
    mov     eax, dword ptr [r12 + rbx]
    mov     dword ptr [rip + f_rope_base], eax
    add     rbx, 4
    jmp     .Lkv_lp

.Lkv_skip:
    mov     edi, r8d
    call    skip_gguf_val           # advances rbx
    jmp     .Lkv_lp

.Lkv_done:
    # Loop over n_tensors descriptors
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
    xor     r10d, r10d              # ne0
    xor     r11d, r11d              # ne1
    test    r9d, r9d
    jz      .Lt_dims_ok
    mov     r10, [r12 + rbx]
    cmp     r9d, 2
    jb      .Lt_dims_ok
    mov     r11, [r12 + rbx + 8]
.Lt_dims_ok:
    add     rbx, rax
    mov     edx, dword ptr [r12 + rbx] # dtype
    mov     rax, [r12 + rbx + 4]    # offset
    add     rbx, 12

    # Match name against slot 0 (token_embd.weight) or blk.<N>.<suffix> for slots 1..T_COUNT-1
    xor     ecx, ecx
.Lt_match:
    cmp     ecx, T_COUNT
    jae     .Lt_lp
    push    rcx
    push    rax
    push    rdx
    test    ecx, ecx
    jnz     .Lt_match_blk
    lea     rdi, [rip + tn_embd]
    mov     rsi, r8
    mov     rcx, rbp
    call    streq_len
    jmp     .Lt_match_res
.Lt_match_blk:
    mov     rax, [rip + blk_pfx_len]
    cmp     rbp, rax
    jbe     .Lt_match_zero
    push    rcx
    lea     rdi, [rip + blk_pfx]
    mov     rsi, r8
    mov     rcx, rax
    call    memeq_len
    pop     rcx
    test    eax, eax
    jz      .Lt_match_zero
    lea     rdi, [rip + tn_table]
    mov     rdi, [rdi + rcx * 8]
    mov     rax, [rip + blk_pfx_len]
    lea     rsi, [r8 + rax]
    mov     rcx, rbp
    sub     rcx, rax
    call    streq_len
    jmp     .Lt_match_res
.Lt_match_zero:
    xor     eax, eax
.Lt_match_res:
    pop     rdx
    pop     rcx                     # restore offset
    xchg    rcx, rax                # rcx=match, rax=offset
    pop     rdi                     # slot idx
    test    ecx, ecx
    jz      .Lt_next_slot
    lea     rsi, [rip + t_off]
    mov     [rsi + rdi * 8], rax
    lea     rsi, [rip + t_dt]
    mov     [rsi + rdi * 8], rdx
    lea     rsi, [rip + t_seen]
    mov     qword ptr [rsi + rdi * 8], 1
    lea     rsi, [rip + t_ne0]
    mov     [rsi + rdi * 8], r10
    lea     rsi, [rip + t_ne1]
    mov     [rsi + rdi * 8], r11
    jmp     .Lt_lp
.Lt_next_slot:
    lea     ecx, [edi + 1]
    jmp     .Lt_match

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

    # Resolve pointers for all seen tensors
    xor     ecx, ecx
.Lt_res:
    cmp     ecx, T_COUNT
    jae     .Lt_chk_req
    lea     rax, [rip + t_seen]
    cmp     qword ptr [rax + rcx * 8], 0
    je      .Lt_res_next
    lea     rax, [rip + t_off]
    mov     rax, [rax + rcx * 8]
    add     rax, [rip + data_start]
    cmp     rax, r13
    jae     err_gguf
    add     rax, r12
    lea     rdx, [rip + t_ptr]
    mov     [rdx + rcx * 8], rax
.Lt_res_next:
    inc     ecx
    jmp     .Lt_res

.Lt_chk_req:
    # Support fused blk.0.attn_qkv.weight if separate Q/K/V absent
    cmp     qword ptr [rip + t_seen + T_WQ * 8], 0
    jne     .Lt_verify_all
    cmp     qword ptr [rip + t_seen + T_WQKV * 8], 0
    je      err_gguf
    mov     edi, H
    mov     esi, dword ptr [rip + t_dt + T_WQKV * 8]
    call    row_bytes_for_dtype
    test    rax, rax
    jz      err_gguf
    mov     rdx, [rip + t_ptr + T_WQKV * 8]
    mov     [rip + t_ptr + T_WQ * 8], rdx
    mov     rcx, [rip + t_dt + T_WQKV * 8]
    mov     [rip + t_dt + T_WQ * 8], rcx
    mov     qword ptr [rip + t_seen + T_WQ * 8], 1
    imul    r8, rax, NQ
    add     rdx, r8
    mov     [rip + t_ptr + T_WK * 8], rdx
    mov     [rip + t_dt + T_WK * 8], rcx
    mov     qword ptr [rip + t_seen + T_WK * 8], 1
    imul    r8, rax, NKV
    add     rdx, r8
    mov     [rip + t_ptr + T_WV * 8], rdx
    mov     [rip + t_dt + T_WV * 8], rcx
    mov     qword ptr [rip + t_seen + T_WV * 8], 1

.Lt_verify_all:
    # Require slots 0..14 present and supported dtype
    xor     ecx, ecx
.Lt_v_lp:
    cmp     ecx, T_WQKV
    jae     .Lt_v_ok
    lea     rax, [rip + t_seen]
    cmp     qword ptr [rax + rcx * 8], 0
    je      err_gguf
    push    rcx
    mov     edi, 256
    lea     rax, [rip + t_dt]
    mov     esi, dword ptr [rax + rcx * 8]
    call    row_bytes_for_dtype
    pop     rcx
    test    rax, rax
    jz      err_gguf
    inc     ecx
    jmp     .Lt_v_lp

.Lt_v_ok:
    mov     rax, [rip + t_ne1 + T_EMBD * 8]
    test    rax, rax
    jz      err_gguf
    mov     [rip + n_vocab], rax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

# skip_gguf_val(edi=vt, r12=base, r13=fsize, rbx=cursor) -> updates rbx
skip_gguf_val:
    cmp     edi, 0
    je      .Lsk1
    cmp     edi, 1
    je      .Lsk1
    cmp     edi, 7
    je      .Lsk1
    cmp     edi, 2
    je      .Lsk2
    cmp     edi, 3
    je      .Lsk2
    cmp     edi, 4
    je      .Lsk4
    cmp     edi, 5
    je      .Lsk4
    cmp     edi, 6
    je      .Lsk4
    cmp     edi, 10
    je      .Lsk8
    cmp     edi, 11
    je      .Lsk8
    cmp     edi, 12
    je      .Lsk8
    cmp     edi, 8
    je      .Lsk_str
    cmp     edi, 9
    je      .Lsk_arr
    jmp     err_gguf
.Lsk1:
    add     rbx, 1
    cmp     rbx, r13
    ja      err_gguf
    ret
.Lsk2:
    add     rbx, 2
    cmp     rbx, r13
    ja      err_gguf
    ret
.Lsk4:
    add     rbx, 4
    cmp     rbx, r13
    ja      err_gguf
    ret
.Lsk8:
    add     rbx, 8
    cmp     rbx, r13
    ja      err_gguf
    ret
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
    mov     r8d, dword ptr [r12 + rbx] # elem type
    mov     r9, [r12 + rbx + 4]        # elem count
    add     rbx, 12
    # Fast-path fixed-size scalar arrays
    cmp     r8d, 0
    je      .Lska_1
    cmp     r8d, 1
    je      .Lska_1
    cmp     r8d, 7
    je      .Lska_1
    cmp     r8d, 2
    je      .Lska_2
    cmp     r8d, 3
    je      .Lska_2
    cmp     r8d, 4
    je      .Lska_4
    cmp     r8d, 5
    je      .Lska_4
    cmp     r8d, 6
    je      .Lska_4
    cmp     r8d, 10
    je      .Lska_8
    cmp     r8d, 11
    je      .Lska_8
    cmp     r8d, 12
    je      .Lska_8
.Lska_loop:
    test    r9, r9
    jz      .Lska_done
    dec     r9
    mov     edi, r8d
    call    skip_gguf_val
    jmp     .Lska_loop
.Lska_1:
    add     rbx, r9
    jmp     .Lska_chk
.Lska_2:
    lea     rbx, [rbx + r9 * 2]
    jmp     .Lska_chk
.Lska_4:
    lea     rbx, [rbx + r9 * 4]
    jmp     .Lska_chk
.Lska_8:
    lea     rbx, [rbx + r9 * 8]
.Lska_chk:
    cmp     rbx, r13
    ja      err_gguf
.Lska_done:
    pop     r9
    pop     r8
    ret

# ---- Math & Tensor Kernels (AVX2/FMA + x87) ----

# load_norm_vec(edi=slot, ecx=len) -> dequants 1D weight into wvec[]
load_norm_vec:
    lea     rax, [rip + t_ptr]
    mov     rsi, [rax + rdi * 8]
    lea     rax, [rip + t_dt]
    mov     edx, dword ptr [rax + rdi * 8]
    lea     rdi, [rip + wvec]
    call    dequant_row
    test    eax, eax
    jz      err_gguf
    ret

# dot_avx2(rsi=a, rdi=b, rcx=len_mult32) -> xmm0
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

# matmul_tensor(edi=slot, rsi=X[ntok,in], rdx=Y[ntok,out], rcx=in, r8=out)
matmul_tensor:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 # [rsp]=dtype, [rsp+8]=row_stride, [rsp+16]=X
    mov     [rsp + 16], rsi
    mov     r14, rdx                # Y
    mov     r15, rcx                # in_dim
    mov     rbp, r8                 # out_dim
    lea     rax, [rip + t_ptr]
    mov     r12, [rax + rdi * 8]    # W ptr
    lea     rax, [rip + t_dt]
    mov     eax, dword ptr [rax + rdi * 8]
    mov     [rsp], rax              # dtype
    mov     rdi, r15
    mov     esi, eax
    call    row_bytes_for_dtype
    test    rax, rax
    jz      err_gguf
    mov     [rsp + 8], rax          # row_stride
    xor     ebx, ebx                # row = 0..out_dim-1
.Lmm_row:
    mov     rsi, r12
    lea     rdi, [rip + rowbuf]
    mov     rcx, r15
    mov     edx, dword ptr [rsp]
    call    dequant_row
    test    eax, eax
    jz      err_gguf
    xor     r9d, r9d                # t = 0..ntok-1
    mov     r10, [rsp + 16]         # X_t
    lea     r11, [r14 + rbx * 4]    # &Y[t, row]
.Lmm_tok:
    lea     rsi, [rip + rowbuf]
    mov     rdi, r10
    mov     rcx, r15
    call    dot_avx2
    vmovss  dword ptr [r11], xmm0
    lea     r10, [r10 + r15 * 4]
    lea     r11, [r11 + rbp * 4]
    inc     r9
    cmp     r9, [rip + ntok]
    jb      .Lmm_tok
    add     r12, [rsp + 8]
    inc     rbx
    cmp     rbx, rbp
    jb      .Lmm_row
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

# rmsnorm_rows(rsi=in, rdi=out, rdx=w_or_0, rcx=dim, r8=nrows, xmm6=eps)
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

# x87_pow2: st(0) -> 2^st(0)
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

# x87_exp: st(0) -> exp(st(0))
x87_exp:
    fldl2e
    fmulp
    jmp     x87_pow2

# build_rope_tables(): invf[j] = f_rope_base^(-2j / 128) for j=0..63; cosT/sinT for pos=0..ntok-1
build_rope_tables:
    xor     ecx, ecx
.Lbr_inv:
    lea     eax, [ecx + ecx]
    neg     eax
    mov     dword ptr [rip + scratch], eax
    fild    dword ptr [rip + scratch]
    fidiv   dword ptr [rip + i_hd]  # -2j / 128
    fld     dword ptr [rip + f_rope_base]
    fyl2x                           # (-2j / 128) * log2(theta)
    call    x87_pow2
    lea     rax, [rip + invf]
    fstp    dword ptr [rax + rcx * 4]
    inc     ecx
    cmp     ecx, 64
    jb      .Lbr_inv

    xor     r8d, r8d                # pos = 0..ntok-1
.Lbr_pos:
    mov     dword ptr [rip + scratch], r8d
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

# apply_rope_norm(rdi=buf[ntok, nheads, 128], esi=nheads)
# LLAMA_ROPE_TYPE_NORM: consecutive pairs (2j, 2j+1)
apply_rope_norm:
    xor     r8d, r8d                # pos = 0..ntok-1
.Larn_pos:
    imul    rax, r8, 64 * 4
    lea     r10, [rip + cosT]
    lea     r11, [rip + sinT]
    add     r10, rax
    add     r11, rax
    mov     r9d, esi                # head counter
.Larn_hd:
    xor     ecx, ecx                # j = 0..63
.Larn_j:
    vmovss  xmm0, dword ptr [rdi + rcx * 8]     # x0 = h[2j]
    vmovss  xmm1, dword ptr [rdi + rcx * 8 + 4] # x1 = h[2j+1]
    vmovss  xmm2, dword ptr [r10 + rcx * 4]     # cos
    vmovss  xmm3, dword ptr [r11 + rcx * 4]     # sin
    vmulss  xmm4, xmm0, xmm2
    vmulss  xmm5, xmm1, xmm3
    vsubss  xmm4, xmm4, xmm5                    # x0*cos - x1*sin
    vmulss  xmm5, xmm0, xmm3
    vmulss  xmm6, xmm1, xmm2
    vaddss  xmm5, xmm5, xmm6                    # x0*sin + x1*cos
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

# attention_gqa16(): 32 Q heads, 2 KV heads (kv_h = q_h >> 4), HD=128, causal, scale=1/sqrt(128)
attention_gqa16:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    vmovss  xmm7, dword ptr [rip + f_kq_scale]
    xor     r12d, r12d              # t = 0..ntok-1
.Lag_t:
    xor     r13d, r13d              # h = 0..31
.Lag_h:
    mov     rax, r12
    shl     rax, 5
    add     rax, r13
    shl     rax, 9                  # * 128 * 4 = 512 B
    lea     rbx, [rip + qbuf]
    add     rbx, rax                # Q[t, h]
    mov     r14, r13
    shr     r14, 4                  # kv_h = h >> 4 (16:1 GQA)
    shl     r14, 9                  # kv_h * 512 B
    xor     r15d, r15d              # s = 0..t
.Lag_sc:
    mov     rax, r15
    shl     rax, 10                 # s * 2 * 512 = s * 1024 B
    lea     rdi, [rip + kbuf]
    add     rdi, rax
    add     rdi, r14                # K[s, kv_h]
    mov     rsi, rbx
    mov     ecx, HD
    call    dot_avx2
    vmulss  xmm0, xmm0, xmm7        # * 1/sqrt(128)
    lea     rax, [rip + scores]
    vmovss  dword ptr [rax + r15 * 4], xmm0
    inc     r15
    cmp     r15, r12
    jbe     .Lag_sc

    # Softmax over scores[0..t]
    lea     rax, [rip + scores]
    vmovss  xmm1, dword ptr [rax]
    xor     ecx, ecx
.Lag_max:
    vmaxss  xmm1, xmm1, dword ptr [rax + rcx * 4]
    inc     rcx
    cmp     rcx, r12
    jbe     .Lag_max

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
    cmp     rcx, r12
    jbe     .Lag_exp

    # Zero att[t, h]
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

    # Accumulate weighted V[s, kv_h]
    xor     r15d, r15d
.Lag_v:
    lea     rax, [rip + scores]
    vmovss  xmm0, dword ptr [rax + r15 * 4]
    vdivss  xmm0, xmm0, xmm2
    vbroadcastss ymm0, xmm0
    mov     rax, r15
    shl     rax, 10
    lea     rsi, [rip + vbuf]
    add     rsi, rax
    add     rsi, r14
    xor     ecx, ecx
.Lag_acc:
    vmovups ymm1, [rdi + rcx * 4]
    vfmadd231ps ymm1, ymm0, [rsi + rcx * 4]
    vmovups [rdi + rcx * 4], ymm1
    add     ecx, 8
    cmp     ecx, HD
    jb      .Lag_acc
    inc     r15
    cmp     r15, r12
    jbe     .Lag_v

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
    pop     rbx
    ret

# apply_sigmoid_mul(rdi=att, rsi=gate, rcx=count): att[i] *= 1/(1+exp(-gate[i]))
apply_sigmoid_mul:
.Lsm_lp:
    fld     dword ptr [rsi]
    fchs
    call    x87_exp
    fld1
    faddp                           # st(0) = 1 + exp(-z)
    fld1                            # st(0) = 1, st(1) = denom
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

# apply_swiglu(rdi=g, rsi=u, rcx=count): g[i] = (g[i]/(1+exp(-g[i]))) * u[i]
apply_swiglu:
.Lsw_lp:
    fld     dword ptr [rdi]
    fld     st(0)
    fchs
    call    x87_exp
    fld1
    faddp                           # st(0) = 1 + exp(-g), st(1) = g
    fxch                            # st(0) = g, st(1) = denom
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

# add_vecs(rdi=dst, rsi=a, rdx=b, rcx=count_mult8)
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

# ---- CLI, Token Parsing, CPUID, I/O Helpers ----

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

# memeq_len(rdi=a, rsi=b, rcx=len) -> eax=1 equal / 0 not equal
memeq_len:
    xor     edx, edx
.Lmel_lp:
    cmp     rdx, rcx
    jae     .Lmel_yes
    mov     al, byte ptr [rdi + rdx]
    cmp     al, byte ptr [rsi + rdx]
    jne     .Lmel_no
    inc     rdx
    jmp     .Lmel_lp
.Lmel_yes:
    mov     eax, 1
    ret
.Lmel_no:
    xor     eax, eax
    ret

# parse_u32_simple(rdi=cstr) -> eax=val, edx=1 ok / 0 bad
parse_u32_simple:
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
    cmp     rax, 1000000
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

# build_blk_prefix(): writes "blk.<layer_idx>." into blk_pfx and length into blk_pfx_len
build_blk_prefix:
    lea     rdi, [rip + blk_pfx]
    mov     byte ptr [rdi + 0], 'b'
    mov     byte ptr [rdi + 1], 'l'
    mov     byte ptr [rdi + 2], 'k'
    mov     byte ptr [rdi + 3], '.'
    mov     rax, [rip + layer_idx]
    cmp     rax, 10
    jb      .Lbp_1dig
    xor     edx, edx
    mov     ecx, 10
    div     rcx                     # rax=tens, rdx=ones
    add     al, '0'
    add     dl, '0'
    mov     byte ptr [rdi + 4], al
    mov     byte ptr [rdi + 5], dl
    mov     byte ptr [rdi + 6], '.'
    mov     qword ptr [rip + blk_pfx_len], 7
    ret
.Lbp_1dig:
    add     al, '0'
    mov     byte ptr [rdi + 4], al
    mov     byte ptr [rdi + 5], '.'
    mov     qword ptr [rip + blk_pfx_len], 6
    ret

# streq_len(rdi=cstr, rsi=buf, rcx=len) -> eax=1 match / 0 no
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

parse_stage:
    push    rbx
    mov     rbx, rdi
    lea     rsi, [rip + st_lout]
    call    streq
    test    eax, eax
    jnz     .Lps_0
    mov     rdi, rbx
    lea     rsi, [rip + st_embd]
    call    streq
    test    eax, eax
    jnz     .Lps_1
    mov     rdi, rbx
    lea     rsi, [rip + st_anorm]
    call    streq
    test    eax, eax
    jnz     .Lps_2
    mov     rdi, rbx
    lea     rsi, [rip + st_q]
    call    streq
    test    eax, eax
    jnz     .Lps_3
    mov     rdi, rbx
    lea     rsi, [rip + st_k]
    call    streq
    test    eax, eax
    jnz     .Lps_4
    mov     rdi, rbx
    lea     rsi, [rip + st_v]
    call    streq
    test    eax, eax
    jnz     .Lps_5
    mov     rdi, rbx
    lea     rsi, [rip + st_aout]
    call    streq
    test    eax, eax
    jnz     .Lps_6
    mov     rdi, rbx
    lea     rsi, [rip + st_agated]
    call    streq
    test    eax, eax
    jnz     .Lps_7
    mov     rdi, rbx
    lea     rsi, [rip + st_ffninp]
    call    streq
    test    eax, eax
    jnz     .Lps_8
    mov     eax, -1
    pop     rbx
    ret
.Lps_0: mov eax, ST_LOUT;   pop rbx; ret
.Lps_1: mov eax, ST_EMBD;   pop rbx; ret
.Lps_2: mov eax, ST_ANORM;  pop rbx; ret
.Lps_3: mov eax, ST_Q;      pop rbx; ret
.Lps_4: mov eax, ST_K;      pop rbx; ret
.Lps_5: mov eax, ST_V;      pop rbx; ret
.Lps_6: mov eax, ST_AOUT;   pop rbx; ret
.Lps_7: mov eax, ST_AGATED; pop rbx; ret
.Lps_8: mov eax, ST_FFNINP; pop rbx; ret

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
    xor     eax, eax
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
    mov     eax, 1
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

emit_output:
    push    rbx
    push    rsi
    push    rdx
    mov     rdi, [rip + p_out]
    test    rdi, rdi
    jz      .Leo_std
    mov     eax, 2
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
    mov     eax, 3
    mov     edi, ebx
    syscall
    pop     rbx
    ret
.Leo_std:
    pop     rdx
    pop     rsi
    mov     edi, 1
    call    write_fd
    pop     rbx
    ret

.section .note.GNU-stack,"",@progbits
