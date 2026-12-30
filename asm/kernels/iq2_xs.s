.intel_syntax noprefix

# Pure x86-64 static ELF streaming dequantizer for GGML_TYPE_IQ2_XS (raw_id=17)
# block_iq2_xs (74 B -> 256 x float32 = 1024 B):
#   d:          fp16      [0..1]
#   qs[32]:     uint16_t  [2..65]   (low 9 bits = iq2xs_grid[0..511], high 7 bits = ksigns_iq2xs[0..127])
#   scales[8]:  uint8_t   [66..73]  (low/high nibbles -> db[0], db[1] = d * (0.5 + nib) * 0.25)

.section .rodata
.align 16
f_half:    .long 0x3f000000
f_quarter: .long 0x3e800000
f_pos1:    .long 0x3f800000
f_neg1:    .long 0xbf800000

.section .bss
.align 16
in_buf:  .space 74
.align 16
out_buf: .space 1024

.section .text
.globl _start
_start:
    movss   xmm7, dword ptr [rip + f_half]
    movss   xmm8, dword ptr [rip + f_quarter]
    movss   xmm9, dword ptr [rip + f_pos1]
    movss   xmm10, dword ptr [rip + f_neg1]
    lea     r15, [rip + iq2xs_grid]
    lea     rbx, [rip + kmask_iq2xs]
    lea     rbp, [rip + ksigns_iq2xs]

.Lnext_block:
    lea     r12, [rip + in_buf]
    xor     r13d, r13d
.Lread_loop:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [r12 + r13]
    mov     edx, 74
    sub     edx, r13d
    syscall
    cmp     rax, -4
    je      .Lread_loop
    test    rax, rax
    js      .Lread_err
    je      .Lread_eof
    add     r13, rax
    cmp     r13, 74
    jb      .Lread_loop

    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    movd    xmm0, eax

    lea     r14, [rip + out_buf]
    xor     r8d, r8d                # ib32 = 0..7
    xor     r10d, r10d              # linear qs index = 4*ib32 + l
.Lib32:
    movzx   eax, byte ptr [r12 + r8 + 66] # scales[ib32]
    mov     edx, eax
    and     edx, 0x0f
    xorps   xmm4, xmm4
    cvtsi2ss xmm4, edx
    addss   xmm4, xmm7
    mulss   xmm4, xmm0
    mulss   xmm4, xmm8              # db[0]

    shr     eax, 4
    xorps   xmm5, xmm5
    cvtsi2ss xmm5, eax
    addss   xmm5, xmm7
    mulss   xmm5, xmm0
    mulss   xmm5, xmm8              # db[1]

    xor     r9d, r9d                # l = 0..3
.Ll_loop:
    movaps  xmm6, xmm4
    cmp     r9d, 2
    jb      .Ldl_ok
    movaps  xmm6, xmm5
.Ldl_ok:
    movzx   eax, word ptr [r12 + r10 * 2 + 2]
    mov     edx, eax
    and     edx, 0x1ff              # grid idx (0..511)
    shr     eax, 9                  # sign table idx (0..127)
    movzx   eax, byte ptr [rbp + rax] # signs = ksigns_iq2xs[qs >> 9]
    lea     r11, [r15 + rdx * 8]    # (const uint8_t *)(iq2xs_grid + idx)
    xor     ecx, ecx                # j = 0..7
.Lj_loop:
    movzx   edx, byte ptr [r11 + rcx]
    xorps   xmm1, xmm1
    cvtsi2ss xmm1, edx
    mulss   xmm1, xmm6              # db[l/2] * grid[j]
    movzx   esi, byte ptr [rbx + rcx]
    test    eax, esi
    movaps  xmm2, xmm9
    jz      .Lsgn_ok
    movaps  xmm2, xmm10
.Lsgn_ok:
    mulss   xmm1, xmm2
    movss   dword ptr [r14], xmm1
    add     r14, 4
    inc     ecx
    cmp     ecx, 8
    jb      .Lj_loop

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
