.intel_syntax noprefix

# Reusable zero-libc x86-64 row dequantizer for GGML tensor types used in
# Muse-Glimmer-1.5 GGUFs:
#   F32(0), F16(1), Q8_0(8), Q4_K(12), Q6_K(14), IQ2_XS(17),
#   IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23), BF16(30), Q2_0(42)

.section .rodata
.align 32
dl_v_bitmask:
    .long 1, 2, 4, 8, 16, 32, 64, 128
dl_v_signbit:
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000
.align 16
dl_lut_q2_0:
    .long 0xbf800000, 0x00000000, 0x3f800000, 0x40000000
dl_f_half:    .long 0x3f000000
dl_f_quarter: .long 0x3e800000
dl_f_pos1:    .long 0x3f800000
dl_f_neg1:    .long 0xbf800000

.section .text

# row_bytes_for_dtype(rdi=nelems, esi=dtype) -> rax=row_bytes (0 if unsupported)
.globl row_bytes_for_dtype
.type row_bytes_for_dtype, @function
row_bytes_for_dtype:
    mov     rax, rdi
    cmp     esi, 0                  # F32
    je      .Lrb_f32
    cmp     esi, 1                  # F16
    je      .Lrb_16
    cmp     esi, 30                 # BF16
    je      .Lrb_16
    cmp     esi, 8                  # Q8_0: 34 B / 32
    je      .Lrb_q8_0
    cmp     esi, 12                 # Q4_K: 144 B / 256
    je      .Lrb_q4_k
    cmp     esi, 14                 # Q6_K: 210 B / 256
    je      .Lrb_q6_k
    cmp     esi, 17                 # IQ2_XS: 74 B / 256
    je      .Lrb_iq2_xs
    cmp     esi, 20                 # IQ4_NL: 18 B / 32
    je      .Lrb_iq4_nl
    cmp     esi, 21                 # IQ3_S: 110 B / 256
    je      .Lrb_iq3_s
    cmp     esi, 22                 # IQ2_S: 82 B / 256
    je      .Lrb_iq2_s
    cmp     esi, 23                 # IQ4_XS: 136 B / 256
    je      .Lrb_iq4_xs
    cmp     esi, 42                 # Q2_0: 18 B / 64
    je      .Lrb_q2_0
    cmp     esi, 10                 # Q2_K: 84 B / 256
    je      .Lrb_q2_k
    cmp     esi, 11                 # Q3_K: 110 B / 256
    je      .Lrb_q3_k
    cmp     esi, 18                 # IQ3_XXS: 98 B / 256
    je      .Lrb_iq3_xxs
    cmp     esi, 16                 # IQ2_XXS: 66 B / 256
    je      .Lrb_iq2_xxs
    cmp     esi, 19                 # IQ1_S: 50 B / 256
    je      .Lrb_iq1_s
    cmp     esi, 29                 # IQ1_M: 56 B / 256
    je      .Lrb_iq1_m
    xor     eax, eax
    ret
.Lrb_f32:
    shl     rax, 2
    ret
.Lrb_16:
    shl     rax, 1
    ret
.Lrb_q8_0:
    shr     rax, 5
    imul    rax, rax, 34
    ret
.Lrb_q4_k:
    shr     rax, 8
    imul    rax, rax, 144
    ret
.Lrb_q6_k:
    shr     rax, 8
    imul    rax, rax, 210
    ret
.Lrb_iq2_xs:
    shr     rax, 8
    imul    rax, rax, 74
    ret
.Lrb_iq4_nl:
    shr     rax, 5
    imul    rax, rax, 18
    ret
.Lrb_iq3_s:
    shr     rax, 8
    imul    rax, rax, 110
    ret
.Lrb_iq2_s:
    shr     rax, 8
    imul    rax, rax, 82
    ret
.Lrb_iq4_xs:
    shr     rax, 8
    imul    rax, rax, 136
    ret
.Lrb_q2_0:
    shr     rax, 6
    imul    rax, rax, 18
    ret
.Lrb_q2_k:
    shr     rax, 8
    imul    rax, rax, 84
    ret
.Lrb_q3_k:
    shr     rax, 8
    imul    rax, rax, 110
    ret
.Lrb_iq3_xxs:
    shr     rax, 8
    imul    rax, rax, 98
    ret
.Lrb_iq2_xxs:
    shr     rax, 8
    imul    rax, rax, 66
    ret
.Lrb_iq1_s:
    shr     rax, 8
    imul    rax, rax, 50
    ret
.Lrb_iq1_m:
    shr     rax, 8
    imul    rax, rax, 56
    ret

# dequant_row(rsi=src, rdi=dst_f32, rcx=nelems, edx=dtype) -> eax=1 ok / 0 unsupported
.globl dequant_row
.type dequant_row, @function
dequant_row:
    cmp     edx, 0
    je      .Ldq_f32
    cmp     edx, 1
    je      .Ldq_f16
    cmp     edx, 30
    je      .Ldq_bf16
    cmp     edx, 8
    je      .Ldq_q8_0
    cmp     edx, 12
    je      .Ldq_q4_k
    cmp     edx, 14
    je      .Ldq_q6_k
    cmp     edx, 17
    je      .Ldq_iq2_xs
    cmp     edx, 20
    je      .Ldq_iq4_nl
    cmp     edx, 21
    je      .Ldq_iq3_s
    cmp     edx, 22
    je      .Ldq_iq2_s
    cmp     edx, 23
    je      .Ldq_iq4_xs
    cmp     edx, 42
    je      .Ldq_q2_0
    cmp     edx, 10
    je      .Ldq_q2_k
    cmp     edx, 11
    je      .Ldq_q3_k
    cmp     edx, 18
    je      .Ldq_iq3_xxs
    cmp     edx, 16
    je      .Ldq_iq2_xxs
    cmp     edx, 19
    je      .Ldq_iq1_s
    cmp     edx, 29
    je      .Ldq_iq1_m
    xor     eax, eax
    ret

.Ldq_f32:
    rep     movsd
    mov     eax, 1
    ret

.Ldq_bf16:
    xor     r8d, r8d
.Ldq_bf16_lp:
    movzx   eax, word ptr [rsi + r8 * 2]
    shl     eax, 16
    mov     dword ptr [rdi + r8 * 4], eax
    inc     r8
    cmp     r8, rcx
    jb      .Ldq_bf16_lp
    mov     eax, 1
    ret

.Ldq_f16:
    push    r12
    push    r13
    push    r14
    mov     r12, rsi
    mov     r13, rdi
    mov     r14, rcx
    xor     r8d, r8d
.Ldq_f16_lp:
    movzx   eax, word ptr [r12 + r8 * 2]
    call    fp16_to_fp32_bits
    mov     dword ptr [r13 + r8 * 4], eax
    inc     r8
    cmp     r8, r14
    jb      .Ldq_f16_lp
    pop     r14
    pop     r13
    pop     r12
    mov     eax, 1
    ret

# Q8_0 (34 B -> 32 f32): d:fp16 [0..1], qs[32]:int8 [2..33]
.Ldq_q8_0:
    push    r12
    push    r13
    push    r14
    mov     r12, rsi
    mov     r13, rdi
    mov     r14, rcx
    shr     r14, 5                  # nb = nelems / 32
.Lq8_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    xor     ecx, ecx
.Lq8_el:
    movsx   eax, byte ptr [r12 + rcx + 2]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm0
    vmovss  dword ptr [r13 + rcx * 4], xmm1
    inc     ecx
    cmp     ecx, 32
    jb      .Lq8_el
    add     r12, 34
    add     r13, 128
    dec     r14
    jnz     .Lq8_blk
    pop     r14
    pop     r13
    pop     r12
    mov     eax, 1
    ret

# Q2_0 (18 B -> 64 f32): d:fp16 [0..1], qs[16] [2..17]
.Ldq_q2_0:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi
    mov     r13, rdi
    mov     r14, rcx
    shr     r14, 6                  # nb = nelems / 64
    lea     r15, [rip + dl_lut_q2_0]
.Lq20_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    xor     ecx, ecx
.Lq20_byte:
    movzx   edx, byte ptr [r12 + rcx + 2]
    mov     eax, edx
    and     eax, 3
    vmulss  xmm1, xmm0, dword ptr [r15 + rax * 4]
    vmovss  dword ptr [r13], xmm1
    mov     eax, edx
    shr     eax, 2
    and     eax, 3
    vmulss  xmm1, xmm0, dword ptr [r15 + rax * 4]
    vmovss  dword ptr [r13 + 4], xmm1
    mov     eax, edx
    shr     eax, 4
    and     eax, 3
    vmulss  xmm1, xmm0, dword ptr [r15 + rax * 4]
    vmovss  dword ptr [r13 + 8], xmm1
    mov     eax, edx
    shr     eax, 6
    and     eax, 3
    vmulss  xmm1, xmm0, dword ptr [r15 + rax * 4]
    vmovss  dword ptr [r13 + 12], xmm1
    add     r13, 16
    inc     ecx
    cmp     ecx, 16
    jb      .Lq20_byte
    add     r12, 18
    dec     r14
    jnz     .Lq20_blk
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    mov     eax, 1
    ret

# IQ4_NL (18 B -> 32 f32): d:fp16 [0..1], qs[16] [2..17]
.Ldq_iq4_nl:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi
    mov     r13, rdi
    mov     r14, rcx
    shr     r14, 5
    lea     r15, [rip + kvalues_iq4nl]
.Liq4nl_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    xor     ecx, ecx
.Liq4nl_j:
    movzx   edx, byte ptr [r12 + rcx + 2]
    mov     eax, edx
    and     eax, 0x0f
    movsx   eax, byte ptr [r15 + rax]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm0
    vmovss  dword ptr [r13 + rcx * 4], xmm1
    shr     edx, 4
    movsx   eax, byte ptr [r15 + rdx]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm0
    vmovss  dword ptr [r13 + rcx * 4 + 64], xmm1
    inc     ecx
    cmp     ecx, 16
    jb      .Liq4nl_j
    add     r12, 18
    add     r13, 128
    dec     r14
    jnz     .Liq4nl_blk
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    mov     eax, 1
    ret

# IQ4_XS (136 B -> 256 f32): d:fp16 [0..1], scales_h:u16 [2..3], scales_l[4] [4..7], qs[128] [8..135]
.Ldq_iq4_xs:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi
    mov     r13, rdi
    mov     r14, rcx
    shr     r14, 8
    lea     r15, [rip + kvalues_iq4nl]
.Liq4xs_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    movzx   ebx, word ptr [r12 + 2] # scales_h
    lea     r9, [r12 + 8]           # qs ptr
    xor     r8d, r8d                # ib = 0..7
.Liq4xs_ib:
    mov     edx, r8d
    shr     edx, 1
    movzx   eax, byte ptr [r12 + rdx + 4]
    test    r8d, 1
    jz      .Liq4xs_slo
    shr     eax, 4
.Liq4xs_slo:
    and     eax, 0x0f
    mov     ecx, r8d
    shl     ecx, 1
    mov     edx, ebx
    shr     edx, cl
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0        # dl = d * (ls - 32)
    xor     ecx, ecx
.Liq4xs_j:
    movzx   edx, byte ptr [r9 + rcx]
    mov     eax, edx
    and     eax, 0x0f
    movsx   eax, byte ptr [r15 + rax]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm2
    vmovss  dword ptr [r13 + rcx * 4], xmm1
    shr     edx, 4
    movsx   eax, byte ptr [r15 + rdx]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm2
    vmovss  dword ptr [r13 + rcx * 4 + 64], xmm1
    inc     ecx
    cmp     ecx, 16
    jb      .Liq4xs_j
    add     r9, 16
    add     r13, 128
    inc     r8d
    cmp     r8d, 8
    jb      .Liq4xs_ib
    add     r12, 136
    dec     r14
    jnz     .Liq4xs_blk
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    mov     eax, 1
    ret

# Q4_K (144 B -> 256 f32): d:fp16 [0..1], dmin:fp16 [2..3], scales[12] [4..15], qs[128] [16..143]
.Ldq_q4_k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12, rsi
    mov     r13, rdi
    mov     r14, rcx
    shr     r14, 8
.Lq4k_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax               # d
    movzx   eax, word ptr [r12 + 2]
    call    fp16_to_fp32_bits
    vmovd   xmm1, eax               # dmin
    lea     r9, [r12 + 16]          # q = qs
    xor     r8d, r8d                # is = 0, 2, 4, 6
.Lq4k_grp:
    # get_scale_min_k4(is, scales) -> eax=sc, edx=m
    mov     ecx, r8d
    call    .Lget_sc_m_k4
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm2, xmm0        # d1
    vcvtsi2ss xmm3, xmm3, edx
    vmulss  xmm3, xmm3, xmm1        # m1
    lea     ecx, [r8 + 1]
    call    .Lget_sc_m_k4
    vcvtsi2ss xmm4, xmm4, eax
    vmulss  xmm4, xmm4, xmm0        # d2
    vcvtsi2ss xmm5, xmm5, edx
    vmulss  xmm5, xmm5, xmm1        # m2
    xor     ecx, ecx
.Lq4k_lo:
    movzx   eax, byte ptr [r9 + rcx]
    and     eax, 0x0f
    vcvtsi2ss xmm6, xmm6, eax
    vmulss  xmm6, xmm6, xmm2
    vsubss  xmm6, xmm6, xmm3
    vmovss  dword ptr [r13 + rcx * 4], xmm6
    inc     ecx
    cmp     ecx, 32
    jb      .Lq4k_lo
    add     r13, 128
    xor     ecx, ecx
.Lq4k_hi:
    movzx   eax, byte ptr [r9 + rcx]
    shr     eax, 4
    vcvtsi2ss xmm6, xmm6, eax
    vmulss  xmm6, xmm6, xmm4
    vsubss  xmm6, xmm6, xmm5
    vmovss  dword ptr [r13 + rcx * 4], xmm6
    inc     ecx
    cmp     ecx, 32
    jb      .Lq4k_hi
    add     r13, 128
    add     r9, 32
    add     r8d, 2
    cmp     r8d, 8
    jb      .Lq4k_grp
    add     r12, 144
    dec     r14
    jnz     .Lq4k_blk
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# helper: ecx=j (0..7), r12=block_q4_K -> eax=sc, edx=m
.Lget_sc_m_k4:
    cmp     ecx, 4
    jae     .Lgsm_hi
    movzx   eax, byte ptr [r12 + rcx + 4]
    and     eax, 63
    movzx   edx, byte ptr [r12 + rcx + 8]
    and     edx, 63
    ret
.Lgsm_hi:
    movzx   r10d, byte ptr [r12 + rcx + 8]  # q[j+4]
    mov     eax, r10d
    and     eax, 0x0f
    movzx   ebx, byte ptr [r12 + rcx]       # q[j-4] (offset 4 + j - 4 = j)
    shr     ebx, 6
    shl     ebx, 4
    or      eax, ebx
    mov     edx, r10d
    shr     edx, 4
    movzx   ebx, byte ptr [r12 + rcx + 4]   # q[j]
    shr     ebx, 6
    shl     ebx, 4
    or      edx, ebx
    ret

# Q6_K (210 B -> 256 f32): ql[128] [0..127], qh[64] [128..191], scales[16] [192..207], d:fp16 [208..209]
.Ldq_q6_k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rsi
    mov     r13, rdi
    mov     r14, rcx
    shr     r14, 8
.Lq6k_blk:
    movzx   eax, word ptr [r12 + 208]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax               # d
    mov     r9, r12                 # ql
    lea     r10, [r12 + 128]        # qh
    lea     r11, [r12 + 192]        # sc
    xor     r8d, r8d                # half = 0, 1
.Lq6k_half:
    xor     ecx, ecx                # l = 0..31
.Lq6k_l:
    mov     ebx, ecx
    shr     ebx, 4                  # is = l / 16
    movzx   ebp, byte ptr [r10 + rcx]   # qh[l]
    movzx   r15d, byte ptr [r9 + rcx]   # ql[l]
    movzx   esi, byte ptr [r9 + rcx + 32] # ql[l+32]

    # q1 -> y[l+0]
    mov     eax, r15d
    and     eax, 0x0f
    mov     edx, ebp
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    movsx   edx, byte ptr [r11 + rbx]
    vcvtsi2ss xmm1, xmm1, edx
    vmulss  xmm1, xmm1, xmm0
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm1, xmm1, xmm2
    vmovss  dword ptr [r13 + rcx * 4], xmm1

    # q2 -> y[l+32]
    mov     eax, esi
    and     eax, 0x0f
    mov     edx, ebp
    shr     edx, 2
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    movsx   edx, byte ptr [r11 + rbx + 2]
    vcvtsi2ss xmm1, xmm1, edx
    vmulss  xmm1, xmm1, xmm0
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm1, xmm1, xmm2
    vmovss  dword ptr [r13 + rcx * 4 + 128], xmm1

    # q3 -> y[l+64]
    mov     eax, r15d
    shr     eax, 4
    mov     edx, ebp
    shr     edx, 4
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    movsx   edx, byte ptr [r11 + rbx + 4]
    vcvtsi2ss xmm1, xmm1, edx
    vmulss  xmm1, xmm1, xmm0
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm1, xmm1, xmm2
    vmovss  dword ptr [r13 + rcx * 4 + 256], xmm1

    # q4 -> y[l+96]
    mov     eax, esi
    shr     eax, 4
    mov     edx, ebp
    shr     edx, 6
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    movsx   edx, byte ptr [r11 + rbx + 6]
    vcvtsi2ss xmm1, xmm1, edx
    vmulss  xmm1, xmm1, xmm0
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm1, xmm1, xmm2
    vmovss  dword ptr [r13 + rcx * 4 + 384], xmm1

    inc     ecx
    cmp     ecx, 32
    jb      .Lq6k_l
    add     r13, 512
    add     r9, 64
    add     r10, 32
    add     r11, 8
    inc     r8d
    cmp     r8d, 2
    jb      .Lq6k_half
    add     r12, 210
    dec     r14
    jnz     .Lq6k_blk
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# IQ2_XS (74 B -> 256 f32)
.Ldq_iq2_xs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    mov     [rsp], rcx              # nb
    vmovss  xmm7, dword ptr [rip + dl_f_half]
    vmovss  xmm8, dword ptr [rip + dl_f_quarter]
    vmovdqa ymm14, ymmword ptr [rip + dl_v_bitmask]
    vmovdqa ymm15, ymmword ptr [rip + dl_v_signbit]
    lea     r15, [rip + iq2xs_grid]
    lea     rbp, [rip + ksigns_iq2xs]
.Liq2xs_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    vmulss  xmm0, xmm0, xmm8        # d * 0.25
    xor     r8d, r8d
    xor     r10d, r10d
.Liq2xs_ib32:
    movzx   eax, byte ptr [r12 + r8 + 66]
    mov     edx, eax
    and     edx, 0x0f
    vxorps  xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, edx
    vaddss  xmm4, xmm4, xmm7
    vmulss  xmm4, xmm4, xmm0
    vbroadcastss ymm11, xmm4
    shr     eax, 4
    vxorps  xmm5, xmm5, xmm5
    vcvtsi2ss xmm5, xmm5, eax
    vaddss  xmm5, xmm5, xmm7
    vmulss  xmm5, xmm5, xmm0
    vbroadcastss ymm12, xmm5
    xor     r9d, r9d
.Liq2xs_l:
    vmovaps ymm6, ymm11
    cmp     r9d, 2
    jb      .Liq2xs_dl
    vmovaps ymm6, ymm12
.Liq2xs_dl:
    movzx   eax, word ptr [r12 + r10 * 2 + 2]
    mov     edx, eax
    and     edx, 0x1ff
    shr     eax, 9
    movzx   esi, byte ptr [rbp + rax]
    vpmovzxbd ymm2, qword ptr [r15 + rdx * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vmulps  ymm2, ymm2, ymm6
    vmovups ymmword ptr [r14], ymm2
    add     r14, 32
    inc     r10d
    inc     r9d
    cmp     r9d, 4
    jb      .Liq2xs_l
    inc     r8d
    cmp     r8d, 8
    jb      .Liq2xs_ib32
    add     r12, 74
    dec     qword ptr [rsp]
    jnz     .Liq2xs_blk
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# IQ2_S (82 B -> 256 f32, AVX2 branchless 8-lane)
.Ldq_iq2_s:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    mov     [rsp], rcx              # nb
    vmovss  xmm7, dword ptr [rip + dl_f_half]
    vmovss  xmm8, dword ptr [rip + dl_f_quarter]
    vmovdqa ymm14, ymmword ptr [rip + dl_v_bitmask]
    vmovdqa ymm15, ymmword ptr [rip + dl_v_signbit]
    lea     r15, [rip + iq2s_grid]
.Liq2s_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    vmulss  xmm0, xmm0, xmm8        # d * 0.25
    xor     r8d, r8d
    xor     r10d, r10d
.Liq2s_ib32:
    movzx   eax, byte ptr [r12 + r8 + 74]
    mov     edx, eax
    and     edx, 0x0f
    vxorps  xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, edx
    vaddss  xmm4, xmm4, xmm7
    vmulss  xmm4, xmm4, xmm0
    vbroadcastss ymm11, xmm4
    shr     eax, 4
    vxorps  xmm5, xmm5, xmm5
    vcvtsi2ss xmm5, xmm5, eax
    vaddss  xmm5, xmm5, xmm7
    vmulss  xmm5, xmm5, xmm0
    vbroadcastss ymm12, xmm5
    movzx   r11d, byte ptr [r12 + r8 + 66]
    xor     r9d, r9d
.Liq2s_l:
    vmovaps ymm6, ymm11
    cmp     r9d, 2
    jb      .Liq2s_dl
    vmovaps ymm6, ymm12
.Liq2s_dl:
    mov     eax, r11d
    mov     ecx, 8
    sub     ecx, r9d
    sub     ecx, r9d
    shl     eax, cl
    and     eax, 0x300
    movzx   edx, byte ptr [r12 + r10 + 2]
    or      eax, edx
    movzx   esi, byte ptr [r12 + r10 + 34]
    vpmovzxbd ymm2, qword ptr [r15 + rax * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vmulps  ymm2, ymm2, ymm6
    vmovups ymmword ptr [r14], ymm2
    add     r14, 32
    inc     r10d
    inc     r9d
    cmp     r9d, 4
    jb      .Liq2s_l
    inc     r8d
    cmp     r8d, 8
    jb      .Liq2s_ib32
    add     r12, 82
    dec     qword ptr [rsp]
    jnz     .Liq2s_blk
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    mov     eax, 1
    ret

# IQ3_S (110 B -> 256 f32, AVX2 branchless 8-lane)
.Ldq_iq3_s:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    mov     [rsp], rcx              # nb
    vmovdqa ymm14, ymmword ptr [rip + dl_v_bitmask]
    vmovdqa ymm15, ymmword ptr [rip + dl_v_signbit]
    lea     r15, [rip + iq3s_grid]
.Liq3s_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    xor     r8d, r8d
    xor     r10d, r10d
.Liq3s_ib32:
    mov     edx, r8d
    shr     edx, 1
    movzx   eax, byte ptr [r12 + rdx + 106]
    test    r8d, 1
    jz      .Liq3s_slo
    shr     eax, 4
.Liq3s_slo:
    and     eax, 0x0f
    lea     eax, [eax + eax + 1]
    vxorps  xmm6, xmm6, xmm6
    vcvtsi2ss xmm6, xmm6, eax
    vmulss  xmm6, xmm6, xmm0
    vbroadcastss ymm6, xmm6
    movzx   ebp, byte ptr [r12 + r8 + 66]
    xor     r9d, r9d
.Liq3s_l:
    movzx   esi, byte ptr [r12 + r10 + 74]
    mov     eax, ebp
    mov     ecx, 8
    sub     ecx, r9d
    sub     ecx, r9d
    shl     eax, cl
    and     eax, 256
    movzx   edx, byte ptr [r12 + r10 * 2 + 2]
    or      eax, edx
    mov     ebx, dword ptr [r15 + rax * 4]
    mov     eax, ebp
    dec     ecx
    shl     eax, cl
    and     eax, 256
    movzx   edx, byte ptr [r12 + r10 * 2 + 3]
    or      eax, edx
    mov     edx, dword ptr [r15 + rax * 4]
    shl     rdx, 32
    or      rdx, rbx
    vmovq   xmm2, rdx
    vpmovzxbd ymm2, xmm2
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vmulps  ymm2, ymm2, ymm6
    vmovups ymmword ptr [r14], ymm2
    add     r14, 32
    inc     r10d
    inc     r9d
    cmp     r9d, 4
    jb      .Liq3s_l
    inc     r8d
    cmp     r8d, 8
    jb      .Liq3s_ib32
    add     r12, 110
    dec     qword ptr [rsp]
    jnz     .Liq3s_blk
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret


# ---- IQ3_XXS (dt=18, 98 B / 256 elems, AVX2 branchless 8-lane) ----
.Ldq_iq3_xxs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    jz      .Liq3xxs_done
    mov     [rsp], rcx
    lea     r15, [rip + iq3xxs_grid]
    lea     rbp, [rip + ksigns_iq2xs]
    vmovss  xmm7, dword ptr [rip + .Ldq_ext_half]
    vmovdqa ymm14, ymmword ptr [rip + dl_v_bitmask]
    vmovdqa ymm15, ymmword ptr [rip + dl_v_signbit]
.Liq3xxs_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    vmulss  xmm0, xmm0, xmm7        # d * 0.5
    xor     r8d, r8d
    lea     r13, [r12 + 2]
.Liq3xxs_ib32:
    mov     r11d, dword ptr [r12 + r8 * 4 + 66]
    mov     eax, r11d
    shr     eax, 28
    vxorps  xmm6, xmm6, xmm6
    vcvtsi2ss xmm6, xmm6, eax
    vaddss  xmm6, xmm6, xmm7
    vmulss  xmm6, xmm0, xmm6
    vbroadcastss ymm6, xmm6
    xor     r9d, r9d
.Liq3xxs_l:
    mov     eax, r11d
    and     eax, 127
    movzx   esi, byte ptr [rbp + rax]
    movzx   eax, byte ptr [r13 + r9 * 2]
    mov     ebx, dword ptr [r15 + rax * 4]
    movzx   eax, byte ptr [r13 + r9 * 2 + 1]
    mov     edx, dword ptr [r15 + rax * 4]
    shl     rdx, 32
    or      rdx, rbx
    vmovq   xmm2, rdx
    vpmovzxbd ymm2, xmm2
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vmulps  ymm2, ymm2, ymm6
    vmovups ymmword ptr [r14], ymm2
    add     r14, 32
    shr     r11d, 7
    inc     r9d
    cmp     r9d, 4
    jb      .Liq3xxs_l

    add     r13, 8
    inc     r8d
    cmp     r8d, 8
    jb      .Liq3xxs_ib32

    add     r12, 98
    dec     qword ptr [rsp]
    jnz     .Liq3xxs_blk
.Liq3xxs_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# ---- Q2_K (dt=10, 84 B / 256 elems, ggml-quants.c:970-1000) ----
.Ldq_q2_k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    jz      .Lq2k_done
    mov     [rsp], rcx
.Lq2k_blk:
    movzx   eax, word ptr [r12 + 80]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    movzx   eax, word ptr [r12 + 82]
    call    fp16_to_fp32_bits
    vmovd   xmm1, eax
    lea     r13, [r12 + 16]
    xor     r8d, r8d
    xor     r9d, r9d
.Lq2k_half:
    xor     r10d, r10d
.Lq2k_j:
    movzx   eax, byte ptr [r12 + r8]
    inc     r8d
    mov     edx, eax
    and     edx, 0x0f
    vxorps  xmm2, xmm2, xmm2
    vcvtsi2ss xmm2, xmm2, edx
    vmulss  xmm2, xmm0, xmm2
    shr     eax, 4
    vxorps  xmm3, xmm3, xmm3
    vcvtsi2ss xmm3, xmm3, eax
    vmulss  xmm3, xmm1, xmm3
    mov     ecx, r10d
    xor     r11d, r11d
.Lq2k_l1:
    movzx   eax, byte ptr [r13 + r11]
    shr     eax, cl
    and     eax, 3
    vxorps  xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, eax
    vmulss  xmm4, xmm2, xmm4
    vsubss  xmm4, xmm4, xmm3
    vmovss  dword ptr [r14], xmm4
    add     r14, 4
    inc     r11d
    cmp     r11d, 16
    jb      .Lq2k_l1

    movzx   eax, byte ptr [r12 + r8]
    inc     r8d
    mov     edx, eax
    and     edx, 0x0f
    vxorps  xmm2, xmm2, xmm2
    vcvtsi2ss xmm2, xmm2, edx
    vmulss  xmm2, xmm0, xmm2
    shr     eax, 4
    vxorps  xmm3, xmm3, xmm3
    vcvtsi2ss xmm3, xmm3, eax
    vmulss  xmm3, xmm1, xmm3
    mov     ecx, r10d
    xor     r11d, r11d
.Lq2k_l2:
    movzx   eax, byte ptr [r13 + r11 + 16]
    shr     eax, cl
    and     eax, 3
    vxorps  xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, eax
    vmulss  xmm4, xmm2, xmm4
    vsubss  xmm4, xmm4, xmm3
    vmovss  dword ptr [r14], xmm4
    add     r14, 4
    inc     r11d
    cmp     r11d, 16
    jb      .Lq2k_l2

    add     r10d, 2
    cmp     r10d, 8
    jb      .Lq2k_j
    add     r13, 32
    inc     r9d
    cmp     r9d, 2
    jb      .Lq2k_half
    add     r12, 84
    dec     qword ptr [rsp]
    jnz     .Lq2k_blk
.Lq2k_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# ---- Q3_K (dt=11, 110 B / 256 elems, ggml-quants.c:1315-1363) ----
.Ldq_q3_k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    jz      .Lq3k_done
    mov     [rsp + 16], rcx
.Lq3k_blk:
    mov     eax, dword ptr [r12 + 96]
    mov     edx, dword ptr [r12 + 100]
    mov     ecx, dword ptr [r12 + 104]
    mov     r8d, eax
    shr     r8d, 4
    and     r8d, 0x0f0f0f0f
    mov     r9d, ecx
    shr     r9d, 4
    and     r9d, 0x03030303
    shl     r9d, 4
    or      r8d, r9d
    mov     dword ptr [rsp + 8], r8d

    mov     r8d, edx
    shr     r8d, 4
    and     r8d, 0x0f0f0f0f
    mov     r9d, ecx
    shr     r9d, 6
    and     r9d, 0x03030303
    shl     r9d, 4
    or      r8d, r9d
    mov     dword ptr [rsp + 12], r8d

    mov     r8d, eax
    and     r8d, 0x0f0f0f0f
    mov     r9d, ecx
    and     r9d, 0x03030303
    shl     r9d, 4
    or      r8d, r9d
    mov     dword ptr [rsp + 0], r8d

    mov     r8d, edx
    and     r8d, 0x0f0f0f0f
    mov     r9d, ecx
    shr     r9d, 2
    and     r9d, 0x03030303
    shl     r9d, 4
    or      r8d, r9d
    mov     dword ptr [rsp + 4], r8d

    movzx   eax, word ptr [r12 + 108]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    lea     r13, [r12 + 32]
    mov     ebx, 1
    xor     r8d, r8d
    xor     r9d, r9d
.Lq3k_half:
    xor     r10d, r10d
.Lq3k_j:
    movsx   eax, byte ptr [rsp + r8]
    inc     r8d
    sub     eax, 32
    vxorps  xmm2, xmm2, xmm2
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm0, xmm2
    mov     ecx, r10d
    xor     r11d, r11d
.Lq3k_l1:
    movzx   eax, byte ptr [r13 + r11]
    shr     eax, cl
    and     eax, 3
    movzx   edx, byte ptr [r12 + r11]
    test    edx, ebx
    jnz     .Lq3k_no4_1
    sub     eax, 4
.Lq3k_no4_1:
    vxorps  xmm3, xmm3, xmm3
    vcvtsi2ss xmm3, xmm3, eax
    vmulss  xmm3, xmm2, xmm3
    vmovss  dword ptr [r14], xmm3
    add     r14, 4
    inc     r11d
    cmp     r11d, 16
    jb      .Lq3k_l1

    movsx   eax, byte ptr [rsp + r8]
    inc     r8d
    sub     eax, 32
    vxorps  xmm2, xmm2, xmm2
    vcvtsi2ss xmm2, xmm2, eax
    vmulss  xmm2, xmm0, xmm2
    mov     ecx, r10d
    xor     r11d, r11d
.Lq3k_l2:
    movzx   eax, byte ptr [r13 + r11 + 16]
    shr     eax, cl
    and     eax, 3
    movzx   edx, byte ptr [r12 + r11 + 16]
    test    edx, ebx
    jnz     .Lq3k_no4_2
    sub     eax, 4
.Lq3k_no4_2:
    vxorps  xmm3, xmm3, xmm3
    vcvtsi2ss xmm3, xmm3, eax
    vmulss  xmm3, xmm2, xmm3
    vmovss  dword ptr [r14], xmm3
    add     r14, 4
    inc     r11d
    cmp     r11d, 16
    jb      .Lq3k_l2

    add     r10d, 2
    shl     ebx, 1
    cmp     r10d, 8
    jb      .Lq3k_j
    add     r13, 32
    inc     r9d
    cmp     r9d, 2
    jb      .Lq3k_half
    add     r12, 110
    dec     qword ptr [rsp + 16]
    jnz     .Lq3k_blk
.Lq3k_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret


# ---- IQ2_XXS (dt=16, 66 B / 256 elems, ggml-quants.c:2603-2627) ----
.Ldq_iq2_xxs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    jz      .Liq2xxs_done
    mov     [rsp], rcx
    lea     r15, [rip + iq2xxs_grid]
    lea     rbx, [rip + kmask_iq2xs]
    lea     rbp, [rip + ksigns_iq2xs]
    vmovss  xmm7, dword ptr [rip + .Ldq_ext_half]
    vmovss  xmm8, dword ptr [rip + .Ldq_ext_quarter]
    vmovss  xmm9, dword ptr [rip + .Ldq_ext_pos1]
    vmovss  xmm10, dword ptr [rip + .Ldq_ext_neg1]
.Liq2xxs_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    xor     r8d, r8d
.Liq2xxs_ib32:
    lea     r13, [r12 + r8 * 8 + 2]
    mov     r11d, dword ptr [r13 + 4]
    mov     eax, r11d
    shr     eax, 28
    vxorps  xmm6, xmm6, xmm6
    vcvtsi2ss xmm6, xmm6, eax
    vaddss  xmm6, xmm6, xmm7
    vmulss  xmm6, xmm0, xmm6
    vmulss  xmm6, xmm6, xmm8
    xor     r9d, r9d
.Liq2xxs_l:
    movzx   eax, byte ptr [r13 + r9]
    lea     r10, [r15 + rax * 8]
    mov     eax, r11d
    and     eax, 127
    movzx   esi, byte ptr [rbp + rax]
    xor     ecx, ecx
.Liq2xxs_j:
    movzx   eax, byte ptr [r10 + rcx]
    vxorps  xmm1, xmm1, xmm1
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm6, xmm1
    movzx   edx, byte ptr [rbx + rcx]
    test    esi, edx
    vmovaps xmm2, xmm9
    jz      .Liq2xxs_pos
    vmovaps xmm2, xmm10
.Liq2xxs_pos:
    vmulss  xmm1, xmm1, xmm2
    vmovss  dword ptr [r14], xmm1
    add     r14, 4
    inc     ecx
    cmp     ecx, 8
    jb      .Liq2xxs_j
    shr     r11d, 7
    inc     r9d
    cmp     r9d, 4
    jb      .Liq2xxs_l
    inc     r8d
    cmp     r8d, 8
    jb      .Liq2xxs_ib32
    add     r12, 66
    dec     qword ptr [rsp]
    jnz     .Liq2xxs_blk
.Liq2xxs_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# ---- IQ1_S (dt=19, 50 B / 256 elems, ggml-quants.c:2765-2788) ----
.Ldq_iq1_s:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    jz      .Liq1s_done
    mov     [rsp], rcx
    lea     r15, [rip + iq1s_grid]
    vmovss  xmm7, dword ptr [rip + .Ldq_ext_iq1_delta]
    vmovss  xmm8, dword ptr [rip + .Ldq_ext_iq1_ndelta]
.Liq1s_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    lea     r13, [r12 + 2]
    xor     r8d, r8d
.Liq1s_ib:
    movzx   r11d, word ptr [r12 + r8 * 2 + 34]
    mov     eax, r11d
    shr     eax, 12
    and     eax, 7
    lea     eax, [rax * 2 + 1]
    vxorps  xmm6, xmm6, xmm6
    vcvtsi2ss xmm6, xmm6, eax
    vmulss  xmm6, xmm0, xmm6
    vmovaps xmm5, xmm7
    test    r11d, 0x8000
    jz      .Liq1s_dpos
    vmovaps xmm5, xmm8
.Liq1s_dpos:
    xor     r9d, r9d
.Liq1s_l:
    mov     eax, r11d
    and     eax, 7
    shl     eax, 8
    movzx   edx, byte ptr [r13 + r9]
    or      eax, edx
    lea     r10, [r15 + rax * 8]
    xor     ecx, ecx
.Liq1s_j:
    movsx   eax, byte ptr [r10 + rcx]
    vxorps  xmm1, xmm1, xmm1
    vcvtsi2ss xmm1, xmm1, eax
    vaddss  xmm1, xmm1, xmm5
    vmulss  xmm1, xmm6, xmm1
    vmovss  dword ptr [r14], xmm1
    add     r14, 4
    inc     ecx
    cmp     ecx, 8
    jb      .Liq1s_j
    shr     r11d, 3
    inc     r9d
    cmp     r9d, 4
    jb      .Liq1s_l
    add     r13, 4
    inc     r8d
    cmp     r8d, 8
    jb      .Liq1s_ib
    add     r12, 50
    dec     qword ptr [rsp]
    jnz     .Liq1s_blk
.Liq1s_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# ---- IQ1_M (dt=29, 56 B / 256 elems, ggml-quants.c:2790-2836) ----
.Ldq_iq1_m:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    jz      .Liq1m_done
    mov     [rsp], rcx
    lea     r15, [rip + iq1s_grid]
    vmovss  xmm7, dword ptr [rip + .Ldq_ext_iq1_delta]
    vmovss  xmm8, dword ptr [rip + .Ldq_ext_iq1_ndelta]
.Liq1m_blk:
    movzx   eax, word ptr [r12 + 48]
    shr     eax, 12
    movzx   edx, word ptr [r12 + 50]
    shr     edx, 8
    and     edx, 0x00f0
    or      eax, edx
    movzx   edx, word ptr [r12 + 52]
    shr     edx, 4
    and     edx, 0x0f00
    or      eax, edx
    movzx   edx, word ptr [r12 + 54]
    and     edx, 0xf000
    or      eax, edx
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    mov     r13, r12
    lea     rbp, [r12 + 32]
    xor     r8d, r8d
.Liq1m_ib:
    mov     edx, r8d
    shr     edx, 1
    movzx   r11d, word ptr [r12 + rdx * 2 + 48]
    test    r8d, 1
    jz      .Liq1m_even
    shr     r11d, 6
.Liq1m_even:
    mov     eax, r11d
    and     eax, 7
    lea     eax, [rax * 2 + 1]
    vxorps  xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, eax
    vmulss  xmm4, xmm0, xmm4

    mov     eax, r11d
    shr     eax, 3
    and     eax, 7
    lea     eax, [rax * 2 + 1]
    vxorps  xmm5, xmm5, xmm5
    vcvtsi2ss xmm5, xmm5, eax
    vmulss  xmm5, xmm0, xmm5

    xor     r9d, r9d
.Liq1m_l:
    mov     edx, r9d
    shr     edx, 1
    movzx   eax, byte ptr [rbp + rdx]
    test    r9d, 1
    jz      .Liq1m_lo
    shr     eax, 4
.Liq1m_lo:
    mov     esi, eax
    and     eax, 7
    shl     eax, 8
    movzx   edx, byte ptr [r13 + r9]
    or      eax, edx
    lea     r10, [r15 + rax * 8]
    vmovaps xmm3, xmm7
    test    esi, 8
    jz      .Liq1m_dpos
    vmovaps xmm3, xmm8
.Liq1m_dpos:
    vmovaps xmm6, xmm4
    cmp     r9d, 2
    jb      .Liq1m_dlok
    vmovaps xmm6, xmm5
.Liq1m_dlok:
    xor     ecx, ecx
.Liq1m_j:
    movsx   eax, byte ptr [r10 + rcx]
    vxorps  xmm1, xmm1, xmm1
    vcvtsi2ss xmm1, xmm1, eax
    vaddss  xmm1, xmm1, xmm3
    vmulss  xmm1, xmm6, xmm1
    vmovss  dword ptr [r14], xmm1
    add     r14, 4
    inc     ecx
    cmp     ecx, 8
    jb      .Liq1m_j
    inc     r9d
    cmp     r9d, 4
    jb      .Liq1m_l
    add     r13, 4
    add     rbp, 2
    inc     r8d
    cmp     r8d, 8
    jb      .Liq1m_ib
    add     r12, 56
    dec     qword ptr [rsp]
    jnz     .Liq1m_blk
.Liq1m_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# ==============================================================================
# Fused AVX2/FMA FP32 Dequant-Dot: fused_dot_row(rsi=W_row, rdi=X_row, rcx=nelems, edx=dtype)
#   Returns: eax=1 and xmm0=dot(W_row, X_row) for fused formats (IQ2_S, IQ2_XS, IQ3_XXS, IQ3_S)
#            eax=0 if dtype is not fused (caller falls back to dequant_row + dot_avx2).
#   Zero rowbuf writes, zero branches in inner 8-lane loop, 100% FP32 exact.
# ==============================================================================
.globl fused_dot_row
.type fused_dot_row, @function
fused_dot_row:
    cmp     edx, 22                 # IQ2_S (66 matrices, 6.66B params)
    je      .Lfdot_iq2_s
    cmp     edx, 17                 # IQ2_XS (62 matrices, 4.86B params)
    je      .Lfdot_iq2_xs
    cmp     edx, 18                 # IQ3_XXS (55 matrices, 4.77B params)
    je      .Lfdot_iq3_xxs
    cmp     edx, 21                 # IQ3_S (26 matrices incl. 202048x6656 output.weight)
    je      .Lfdot_iq3_s
    xor     eax, eax
    ret

# ---- Fused AVX2/FMA IQ2_S (dt=22, 82 B / 256 elems) ----
.Lfdot_iq2_s:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    mov     [rsp], rcx
    vxorps  ymm10, ymm10, ymm10
    vmovss  xmm7, dword ptr [rip + dl_f_half]
    vmovss  xmm8, dword ptr [rip + dl_f_quarter]
    vmovdqa ymm14, ymmword ptr [rip + dl_v_bitmask]
    vmovdqa ymm15, ymmword ptr [rip + dl_v_signbit]
    lea     r15, [rip + iq2s_grid]
.Lfiq2s_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    vmulss  xmm0, xmm0, xmm8        # d * 0.25
    xor     r8d, r8d
    xor     r10d, r10d
.Lfiq2s_ib32:
    movzx   eax, byte ptr [r12 + r8 + 74]
    mov     edx, eax
    and     edx, 0x0f
    vxorps  xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, edx
    vaddss  xmm4, xmm4, xmm7
    vmulss  xmm4, xmm4, xmm0
    vbroadcastss ymm11, xmm4
    shr     eax, 4
    vxorps  xmm5, xmm5, xmm5
    vcvtsi2ss xmm5, xmm5, eax
    vaddss  xmm5, xmm5, xmm7
    vmulss  xmm5, xmm5, xmm0
    vbroadcastss ymm12, xmm5
    movzx   r11d, byte ptr [r12 + r8 + 66]

    # l = 0 (dl_lo)
    mov     eax, r11d
    shl     eax, 8
    and     eax, 0x300
    movzx   edx, byte ptr [r12 + r10 + 2]
    or      eax, edx
    movzx   esi, byte ptr [r12 + r10 + 34]
    vpmovzxbd ymm2, qword ptr [r15 + rax * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vmulps  ymm1, ymm2, ymmword ptr [r14]

    # l = 1 (dl_lo)
    mov     eax, r11d
    shl     eax, 6
    and     eax, 0x300
    movzx   edx, byte ptr [r12 + r10 + 3]
    or      eax, edx
    movzx   esi, byte ptr [r12 + r10 + 35]
    vpmovzxbd ymm2, qword ptr [r15 + rax * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vfmadd231ps ymm1, ymm2, ymmword ptr [r14 + 32]
    vfmadd231ps ymm10, ymm1, ymm11

    # l = 2 (dl_hi)
    mov     eax, r11d
    shl     eax, 4
    and     eax, 0x300
    movzx   edx, byte ptr [r12 + r10 + 4]
    or      eax, edx
    movzx   esi, byte ptr [r12 + r10 + 36]
    vpmovzxbd ymm2, qword ptr [r15 + rax * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vmulps  ymm1, ymm2, ymmword ptr [r14 + 64]

    # l = 3 (dl_hi)
    mov     eax, r11d
    shl     eax, 2
    and     eax, 0x300
    movzx   edx, byte ptr [r12 + r10 + 5]
    or      eax, edx
    movzx   esi, byte ptr [r12 + r10 + 37]
    vpmovzxbd ymm2, qword ptr [r15 + rax * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vfmadd231ps ymm1, ymm2, ymmword ptr [r14 + 96]
    vfmadd231ps ymm10, ymm1, ymm12

    add     r14, 128
    add     r10d, 4
    inc     r8d
    cmp     r8d, 8
    jb      .Lfiq2s_ib32
    add     r12, 82
    dec     qword ptr [rsp]
    jnz     .Lfiq2s_blk

    vextractf128 xmm1, ymm10, 1
    vaddps  xmm0, xmm10, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    mov     eax, 1
    ret

# ---- Fused AVX2/FMA IQ2_XS (dt=17, 74 B / 256 elems) ----
.Lfdot_iq2_xs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    mov     [rsp], rcx
    vxorps  ymm10, ymm10, ymm10
    vmovss  xmm7, dword ptr [rip + dl_f_half]
    vmovss  xmm8, dword ptr [rip + dl_f_quarter]
    vmovdqa ymm14, ymmword ptr [rip + dl_v_bitmask]
    vmovdqa ymm15, ymmword ptr [rip + dl_v_signbit]
    lea     r15, [rip + iq2xs_grid]
    lea     rbp, [rip + ksigns_iq2xs]
.Lfiq2xs_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    vmulss  xmm0, xmm0, xmm8        # d * 0.25
    xor     r8d, r8d
    xor     r10d, r10d
.Lfiq2xs_ib32:
    movzx   eax, byte ptr [r12 + r8 + 66]
    mov     edx, eax
    and     edx, 0x0f
    vxorps  xmm4, xmm4, xmm4
    vcvtsi2ss xmm4, xmm4, edx
    vaddss  xmm4, xmm4, xmm7
    vmulss  xmm4, xmm4, xmm0
    vbroadcastss ymm11, xmm4
    shr     eax, 4
    vxorps  xmm5, xmm5, xmm5
    vcvtsi2ss xmm5, xmm5, eax
    vaddss  xmm5, xmm5, xmm7
    vmulss  xmm5, xmm5, xmm0
    vbroadcastss ymm12, xmm5

    # l = 0 (dl_lo)
    movzx   eax, word ptr [r12 + r10 * 2 + 2]
    mov     edx, eax
    and     edx, 0x1ff
    shr     eax, 9
    movzx   esi, byte ptr [rbp + rax]
    vpmovzxbd ymm2, qword ptr [r15 + rdx * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vmulps  ymm1, ymm2, ymmword ptr [r14]

    # l = 1 (dl_lo)
    movzx   eax, word ptr [r12 + r10 * 2 + 4]
    mov     edx, eax
    and     edx, 0x1ff
    shr     eax, 9
    movzx   esi, byte ptr [rbp + rax]
    vpmovzxbd ymm2, qword ptr [r15 + rdx * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vfmadd231ps ymm1, ymm2, ymmword ptr [r14 + 32]
    vfmadd231ps ymm10, ymm1, ymm11

    # l = 2 (dl_hi)
    movzx   eax, word ptr [r12 + r10 * 2 + 6]
    mov     edx, eax
    and     edx, 0x1ff
    shr     eax, 9
    movzx   esi, byte ptr [rbp + rax]
    vpmovzxbd ymm2, qword ptr [r15 + rdx * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vmulps  ymm1, ymm2, ymmword ptr [r14 + 64]

    # l = 3 (dl_hi)
    movzx   eax, word ptr [r12 + r10 * 2 + 8]
    mov     edx, eax
    and     edx, 0x1ff
    shr     eax, 9
    movzx   esi, byte ptr [rbp + rax]
    vpmovzxbd ymm2, qword ptr [r15 + rdx * 8]
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vfmadd231ps ymm1, ymm2, ymmword ptr [r14 + 96]
    vfmadd231ps ymm10, ymm1, ymm12

    add     r14, 128
    add     r10d, 4
    inc     r8d
    cmp     r8d, 8
    jb      .Lfiq2xs_ib32
    add     r12, 74
    dec     qword ptr [rsp]
    jnz     .Lfiq2xs_blk

    vextractf128 xmm1, ymm10, 1
    vaddps  xmm0, xmm10, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# ---- Fused AVX2/FMA IQ3_XXS (dt=18, 98 B / 256 elems) ----
.Lfdot_iq3_xxs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    mov     [rsp], rcx
    vxorps  ymm10, ymm10, ymm10
    vmovss  xmm7, dword ptr [rip + .Ldq_ext_half]
    vmovdqa ymm14, ymmword ptr [rip + dl_v_bitmask]
    vmovdqa ymm15, ymmword ptr [rip + dl_v_signbit]
    lea     r15, [rip + iq3xxs_grid]
    lea     rbp, [rip + ksigns_iq2xs]
.Lfiq3xxs_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    vmulss  xmm0, xmm0, xmm7        # d * 0.5
    xor     r8d, r8d
    lea     r13, [r12 + 2]
.Lfiq3xxs_ib32:
    mov     r11d, dword ptr [r12 + r8 * 4 + 66]
    mov     eax, r11d
    shr     eax, 28
    vxorps  xmm6, xmm6, xmm6
    vcvtsi2ss xmm6, xmm6, eax
    vaddss  xmm6, xmm6, xmm7
    vmulss  xmm6, xmm0, xmm6
    vbroadcastss ymm11, xmm6
    vxorps  ymm1, ymm1, ymm1
    xor     r9d, r9d
.Lfiq3xxs_l:
    mov     eax, r11d
    and     eax, 127
    movzx   esi, byte ptr [rbp + rax]
    movzx   eax, byte ptr [r13 + r9 * 2]
    mov     ebx, dword ptr [r15 + rax * 4]
    movzx   eax, byte ptr [r13 + r9 * 2 + 1]
    mov     edx, dword ptr [r15 + rax * 4]
    shl     rdx, 32
    or      rdx, rbx
    vmovq   xmm2, rdx
    vpmovzxbd ymm2, xmm2
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vfmadd231ps ymm1, ymm2, ymmword ptr [r14]
    add     r14, 32
    shr     r11d, 7
    inc     r9d
    cmp     r9d, 4
    jb      .Lfiq3xxs_l
    vfmadd231ps ymm10, ymm1, ymm11
    add     r13, 8
    inc     r8d
    cmp     r8d, 8
    jb      .Lfiq3xxs_ib32
    add     r12, 98
    dec     qword ptr [rsp]
    jnz     .Lfiq3xxs_blk

    vextractf128 xmm1, ymm10, 1
    vaddps  xmm0, xmm10, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

# ---- Fused AVX2/FMA IQ3_S (dt=21, 110 B / 256 elems) ----
.Lfdot_iq3_s:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    mov     r14, rdi
    shr     rcx, 8
    mov     [rsp], rcx
    vxorps  ymm10, ymm10, ymm10
    vmovdqa ymm14, ymmword ptr [rip + dl_v_bitmask]
    vmovdqa ymm15, ymmword ptr [rip + dl_v_signbit]
    lea     r15, [rip + iq3s_grid]
.Lfiq3s_blk:
    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    vmovd   xmm0, eax
    xor     r8d, r8d
    xor     r10d, r10d
.Lfiq3s_ib32:
    mov     edx, r8d
    shr     edx, 1
    movzx   eax, byte ptr [r12 + rdx + 106]
    test    r8d, 1
    jz      .Lfiq3s_slo
    shr     eax, 4
.Lfiq3s_slo:
    and     eax, 0x0f
    lea     eax, [eax + eax + 1]
    vxorps  xmm6, xmm6, xmm6
    vcvtsi2ss xmm6, xmm6, eax
    vmulss  xmm6, xmm6, xmm0
    vbroadcastss ymm11, xmm6
    movzx   ebp, byte ptr [r12 + r8 + 66]
    vxorps  ymm1, ymm1, ymm1
    xor     r9d, r9d
.Lfiq3s_l:
    movzx   esi, byte ptr [r12 + r10 + 74]
    mov     eax, ebp
    mov     ecx, 8
    sub     ecx, r9d
    sub     ecx, r9d
    shl     eax, cl
    and     eax, 256
    movzx   edx, byte ptr [r12 + r10 * 2 + 2]
    or      eax, edx
    mov     ebx, dword ptr [r15 + rax * 4]
    mov     eax, ebp
    dec     ecx
    shl     eax, cl
    and     eax, 256
    movzx   edx, byte ptr [r12 + r10 * 2 + 3]
    or      eax, edx
    mov     edx, dword ptr [r15 + rax * 4]
    shl     rdx, 32
    or      rdx, rbx
    vmovq   xmm2, rdx
    vpmovzxbd ymm2, xmm2
    vcvtdq2ps ymm2, ymm2
    vmovd   xmm3, esi
    vpbroadcastd ymm3, xmm3
    vpand   ymm3, ymm3, ymm14
    vpcmpeqd ymm3, ymm3, ymm14
    vpand   ymm3, ymm3, ymm15
    vxorps  ymm2, ymm2, ymm3
    vfmadd231ps ymm1, ymm2, ymmword ptr [r14]
    add     r14, 32
    inc     r10d
    inc     r9d
    cmp     r9d, 4
    jb      .Lfiq3s_l
    vfmadd231ps ymm10, ymm1, ymm11
    inc     r8d
    cmp     r8d, 8
    jb      .Lfiq3s_ib32
    add     r12, 110
    dec     qword ptr [rsp]
    jnz     .Lfiq3s_blk

    vextractf128 xmm1, ymm10, 1
    vaddps  xmm0, xmm10, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    mov     eax, 1
    ret

.section .rodata
.align 16
.Ldq_ext_half: .long 0x3f000000
.Ldq_ext_pos1: .long 0x3f800000
.Ldq_ext_neg1: .long 0xbf800000
.Ldq_ext_quarter:    .long 0x3e800000
.Ldq_ext_iq1_delta:  .long 0x3e000000
.Ldq_ext_iq1_ndelta: .long 0xbe000000

.section .note.GNU-stack,"",@progbits
