.intel_syntax noprefix

.section .rodata
.align 16
lut_q2_0:
    .long 0xbf800000, 0x00000000, 0x3f800000, 0x40000000

.section .bss
.align 16
in_buf:
    .space 18
out_buf:
    .space 256

.section .text
.globl _start
_start:
.Lnext_block:
    lea     r12, [rip + in_buf]
    xor     r13d, r13d
.Lread_loop:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [r12 + r13]
    mov     edx, 18
    sub     edx, r13d
    syscall
    cmp     rax, -4
    je      .Lread_loop
    test    rax, rax
    js      .Lread_err
    je      .Lread_eof
    add     r13, rax
    cmp     r13, 18
    jb      .Lread_loop

    movzx   eax, word ptr [r12]
    call    fp16_to_fp32_bits
    movd    xmm0, eax

    lea     r14, [rip + out_buf]
    lea     r15, [rip + lut_q2_0]
    xor     ecx, ecx
.Lbyte_loop:
    movzx   edx, byte ptr [r12 + rcx + 2]

    mov     eax, edx
    and     eax, 3
    movss   xmm1, dword ptr [r15 + rax * 4]
    mulss   xmm1, xmm0
    movss   dword ptr [r14], xmm1

    mov     eax, edx
    shr     eax, 2
    and     eax, 3
    movss   xmm1, dword ptr [r15 + rax * 4]
    mulss   xmm1, xmm0
    movss   dword ptr [r14 + 4], xmm1

    mov     eax, edx
    shr     eax, 4
    and     eax, 3
    movss   xmm1, dword ptr [r15 + rax * 4]
    mulss   xmm1, xmm0
    movss   dword ptr [r14 + 8], xmm1

    mov     eax, edx
    shr     eax, 6
    and     eax, 3
    movss   xmm1, dword ptr [r15 + rax * 4]
    mulss   xmm1, xmm0
    movss   dword ptr [r14 + 12], xmm1

    add     r14, 16
    inc     ecx
    cmp     ecx, 16
    jb      .Lbyte_loop

    lea     r12, [rip + out_buf]
    xor     r13d, r13d
.Lwrite_loop:
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [r12 + r13]
    mov     edx, 256
    sub     edx, r13d
    syscall
    cmp     rax, -4
    je      .Lwrite_loop
    test    rax, rax
    jle     .Lwrite_err
    add     r13, rax
    cmp     r13, 256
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
