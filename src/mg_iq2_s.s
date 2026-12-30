.intel_syntax noprefix

.section .rodata
.align 16
f_half:    .long 0x3f000000   # 0.5f
f_quarter: .long 0x3e800000   # 0.25f
f_pos1:    .long 0x3f800000   # +1.0f
f_neg1:    .long 0xbf800000   # -1.0f

.section .bss
.align 16
in_buf:
    .space 82
.align 16
out_buf:
    .space 1024

.section .text
.globl _start
_start:
    movss   xmm7, dword ptr [rip + f_half]
    movss   xmm8, dword ptr [rip + f_quarter]
    movss   xmm9, dword ptr [rip + f_pos1]
    movss   xmm10, dword ptr [rip + f_neg1]
    lea     r15, [rip + iq2s_grid]
    lea     rbx, [rip + kmask_iq2xs]

.Lnext_block:
    lea     r12, [rip + in_buf]
    xor     r13d, r13d
.Lread_loop:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [r12 + r13]
    mov     edx, 82
    sub     edx, r13d
    syscall
    cmp     rax, -4
    je      .Lread_loop
    test    rax, rax
    js      .Lread_err
    je      .Lread_eof
    add     r13, rax
    cmp     r13, 82
    jb      .Lread_loop

    movzx   eax, word ptr [r12]     # x[i].d (fp16)
    call    fp16_to_fp32_bits       # eax = fp32 bits (preserves subnormals & +-0)
    movd    xmm0, eax

    lea     r14, [rip + out_buf]
    xor     r8d, r8d                # ib32 = 0..7
    xor     r10d, r10d              # linear qs/signs index = ib32*4 + l

.Lib32_loop:
    movzx   eax, byte ptr [r12 + r8 + 74]  # scales[ib32]
    mov     edx, eax
    and     edx, 0x0f
    xorps   xmm4, xmm4
    cvtsi2ss xmm4, edx
    addss   xmm4, xmm7              # 0.5f + (scales & 0xf)
    mulss   xmm4, xmm0              # d * (...)
    mulss   xmm4, xmm8              # * 0.25f -> db[0]

    shr     eax, 4
    xorps   xmm5, xmm5
    cvtsi2ss xmm5, eax
    addss   xmm5, xmm7              # 0.5f + (scales >> 4)
    mulss   xmm5, xmm0
    mulss   xmm5, xmm8              # * 0.25f -> db[1]

    xor     r9d, r9d                # l = 0..3
.Ll_loop:
    movaps  xmm6, xmm4
    cmp     r9d, 2
    jb      .Ldl_ok
    movaps  xmm6, xmm5
.Ldl_ok:
    movzx   eax, byte ptr [r12 + r8 + 66]  # qh[ib32]
    mov     ecx, 8
    sub     ecx, r9d
    sub     ecx, r9d                # shift = 8 - 2*l (8, 6, 4, 2)
    shl     eax, cl
    and     eax, 0x300
    movzx   edx, byte ptr [r12 + r10 + 2]  # qs[ib32*4 + l]
    or      eax, edx                # idx = 0..1023
    lea     r11, [r15 + rax * 8]    # (const uint8_t *)(iq2s_grid + idx)
    movzx   esi, byte ptr [r12 + r10 + 34] # signs[ib32*4 + l]

    xor     r13d, r13d              # j = 0..7
.Lj_loop:
    movzx   eax, byte ptr [r11 + r13]
    xorps   xmm1, xmm1
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm6              # dl * grid[j]
    movzx   edx, byte ptr [rbx + r13]
    test    esi, edx
    movaps  xmm2, xmm9
    jz      .Lpos_sign
    movaps  xmm2, xmm10
.Lpos_sign:
    mulss   xmm1, xmm2              # * (sign ? -1.0f : 1.0f)
    movss   dword ptr [r14], xmm1
    add     r14, 4
    inc     r13d
    cmp     r13d, 8
    jb      .Lj_loop

    inc     r10d
    inc     r9d
    cmp     r9d, 4
    jb      .Ll_loop

    inc     r8d
    cmp     r8d, 8
    jb      .Lib32_loop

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
