.intel_syntax noprefix

.section .text
.globl fp16_to_fp32_bits
.type fp16_to_fp32_bits, @function
# Input:  ax = IEEE-754 binary16 (zero-extended in eax)
# Output: eax = IEEE-754 binary32 (preserves subnormals, signed zero, inf, qNaN)
# Clobbers: ecx, edx
fp16_to_fp32_bits:
    mov     edx, eax
    shr     edx, 15
    shl     edx, 31

    mov     ecx, eax
    shr     ecx, 10
    and     ecx, 0x1f
    and     eax, 0x3ff

    test    ecx, ecx
    je      .Lfp16_zero_or_sub
    cmp     ecx, 0x1f
    je      .Lfp16_inf_or_nan

    add     ecx, 112
    shl     ecx, 23
    shl     eax, 13
    or      eax, ecx
    or      eax, edx
    ret

.Lfp16_zero_or_sub:
    test    eax, eax
    je      .Lfp16_ret_sign
    mov     ecx, 113
.Lfp16_norm_loop:
    test    eax, 0x400
    jne     .Lfp16_norm_done
    shl     eax, 1
    dec     ecx
    jmp     .Lfp16_norm_loop
.Lfp16_norm_done:
    and     eax, 0x3ff
    shl     eax, 13
    shl     ecx, 23
    or      eax, ecx
    or      eax, edx
    ret

.Lfp16_inf_or_nan:
    test    eax, eax
    je      .Lfp16_inf
    shl     eax, 13
    or      eax, 0x7fc00000
    or      eax, edx
    ret
.Lfp16_inf:
    mov     eax, 0x7f800000
    or      eax, edx
    ret
.Lfp16_ret_sign:
    mov     eax, edx
    ret

.section .note.GNU-stack,"",@progbits
