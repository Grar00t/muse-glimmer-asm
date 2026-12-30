.intel_syntax noprefix

# Pure x86-64 static ELF streaming dequantizer for GGML_TYPE_IQ3_S (raw_id=21)
# Verified against llama.cpp ggml/src/ggml-common.h & ggml/src/ggml-quants.c:2722
# block_iq3_s (110 B -> 256 x float32 = 1024 B):
#   d:         fp16     [0..1]
#   qs[64]:    uint8_t  [2..65]
#   qh[8]:     uint8_t  [66..73]
#   signs[32]: uint8_t  [74..105]
#   scales[4]: uint8_t  [106..109]
# For ib32 = 0..7:
#   nib = (ib32 & 1) ? (scales[ib32/2] >> 4) : (scales[ib32/2] & 0x0f)
#   db  = d * (1 + 2 * nib)
#   For l = 0..3:
#     idx1  = qs[ib32*8 + 2*l + 0] | ((qh[ib32] << (8 - 2*l)) & 256)
#     idx2  = qs[ib32*8 + 2*l + 1] | ((qh[ib32] << (7 - 2*l)) & 256)
#     grid1 = (uint8_t *)(iq3s_grid + idx1)  # 4 bytes
#     grid2 = (uint8_t *)(iq3s_grid + idx2)  # 4 bytes
#     sbyte = signs[ib32*4 + l]
#     y[0..3] = db * grid1[j] * (sbyte & kmask_iq2xs[j]   ? -1.f : 1.f)
#     y[4..7] = db * grid2[j] * (sbyte & kmask_iq2xs[j+4] ? -1.f : 1.f)

.section .rodata
.align 16
f_pos1:    .long 0x3f800000   # +1.0f
f_neg1:    .long 0xbf800000   # -1.0f

.section .bss
.align 16
in_buf:  .space 110
.align 16
out_buf: .space 1024

.section .text
.globl _start
_start:
    movss   xmm9, dword ptr [rip + f_pos1]
    movss   xmm10, dword ptr [rip + f_neg1]
    lea     r15, [rip + iq3s_grid]
    lea     rbx, [rip + kmask_iq2xs]

.Lnext_block:
    lea     r12, [rip + in_buf]
    xor     r13d, r13d
.Lread_loop:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [r12 + r13]
    mov     edx, 110
    sub     edx, r13d
    syscall
    cmp     rax, -4
    je      .Lread_loop
    test    rax, rax
    js      .Lread_err
    je      .Lread_eof
    add     r13, rax
    cmp     r13, 110
    jb      .Lread_loop

    movzx   eax, word ptr [r12]     # x[i].d (fp16)
    call    fp16_to_fp32_bits
    movd    xmm0, eax               # xmm0 = d (fp32)

    lea     r14, [rip + out_buf]
    xor     r8d, r8d                # ib32 = 0..7
    xor     r10d, r10d              # linear signs index = ib32*4 + l
.Lib32:
    mov     edx, r8d
    shr     edx, 1                  # ib32 / 2
    movzx   eax, byte ptr [r12 + rdx + 106] # scales[ib32/2]
    test    r8d, 1
    jz      .Lsc_lo
    shr     eax, 4
.Lsc_lo:
    and     eax, 0x0f
    lea     eax, [eax + eax + 1]    # 1 + 2 * nib
    xorps   xmm6, xmm6
    cvtsi2ss xmm6, eax
    mulss   xmm6, xmm0              # db = d * (1 + 2 * nib)

    xor     r9d, r9d                # l = 0..3
.Ll_loop:
    # Load qh[ib32] and signs[ib32*4 + l]
    movzx   ebp, byte ptr [r12 + r8 + 66]   # qh[ib32]
    movzx   esi, byte ptr [r12 + r10 + 74]  # signs[ib32*4 + l]

    # grid1: qs[2*(ib32*4+l) + 0] | ((qh[ib32] << (8 - 2*l)) & 256)
    mov     eax, ebp
    mov     ecx, 8
    sub     ecx, r9d
    sub     ecx, r9d                # 8 - 2*l
    shl     eax, cl
    and     eax, 256
    movzx   edx, byte ptr [r12 + r10 * 2 + 2]
    or      eax, edx                # idx1 (0..511)
    lea     r11, [r15 + rax * 4]    # grid1 (4 bytes)

    xor     ecx, ecx                # j = 0..3
.Lj1_loop:
    movzx   eax, byte ptr [r11 + rcx]
    xorps   xmm1, xmm1
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm6              # db * grid1[j]
    movzx   edx, byte ptr [rbx + rcx]
    test    esi, edx
    movaps  xmm2, xmm9
    jz      .Lsgn1_ok
    movaps  xmm2, xmm10
.Lsgn1_ok:
    mulss   xmm1, xmm2
    movss   dword ptr [r14], xmm1
    add     r14, 4
    inc     ecx
    cmp     ecx, 4
    jb      .Lj1_loop

    # grid2: qs[2*(ib32*4+l) + 1] | ((qh[ib32] << (7 - 2*l)) & 256)
    mov     eax, ebp
    mov     ecx, 7
    sub     ecx, r9d
    sub     ecx, r9d                # 7 - 2*l
    shl     eax, cl
    and     eax, 256
    movzx   edx, byte ptr [r12 + r10 * 2 + 3]
    or      eax, edx                # idx2 (0..511)
    lea     r11, [r15 + rax * 4]    # grid2 (4 bytes)

    xor     ecx, ecx                # j = 0..3 (sign mask index j+4)
.Lj2_loop:
    movzx   eax, byte ptr [r11 + rcx]
    xorps   xmm1, xmm1
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm6              # db * grid2[j]
    movzx   edx, byte ptr [rbx + rcx + 4]
    test    esi, edx
    movaps  xmm2, xmm9
    jz      .Lsgn2_ok
    movaps  xmm2, xmm10
.Lsgn2_ok:
    mulss   xmm1, xmm2
    movss   dword ptr [r14], xmm1
    add     r14, 4
    inc     ecx
    cmp     ecx, 4
    jb      .Lj2_loop

    inc     r10d
    inc     r9d
    cmp     r9d, 4
    jb      .Ll_loop

    inc     r8d
    cmp     r8d, 8
    jb      .Lib32

    lea     r12, [rip + out_buf]
    xor     r13d, r13d
.Lwrite_loop:
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [r12 + r13]
    mov     edx, 1024
    sub     edx, r13d
    syscall
    cmp     rax, -4
    je      .Lwrite_loop
    test    rax, rax
    jle     .Lwrite_err
    add     r13, rax
    cmp     r13, 1024
    jb      .Lwrite_loop
    jmp     .Lnext_block

.Lread_eof:
    test    r13, r13
    je      .Lexit_ok
    mov     edi, 1
    jmp     .Lexit
.Lread_err:
    mov     edi, 2
    jmp     .Lexit
.Lwrite_err:
    mov     edi, 3
    jmp     .Lexit
.Lexit_ok:
    xor     edi, edi
.Lexit:
    mov     eax, 231
    syscall

.section .note.GNU-stack,"",@progbits
