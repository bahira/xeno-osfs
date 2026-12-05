/*
 * xeno_v7_dec_blk_asm.S — décodeur XENO-SIMD v7 (BF16, AVX2 vpshufb) en assembleur
 * Intel syntax (GNU as), 100% freestanding : pas de libc, pas de compilateur runtime.
 *
 * Même séquence d'instructions que xeno_v7_dec_blk() dans core/xeno_core.h :
 *   1) expand des 16K nibbles -> exponents via LUT top-15 (vpshufb 8-lane)
 *   2) fusion mantisse haute (byte sm) + exponent (LUT) -> u16 bf16
 *   3) patch des exceptions (idx u16 + exp_val u8, 3 octets par exception)
 *
 * ABI System V AMD64 : rdi = in (bloc compressé), rsi = wo (16K u16 de sortie).
 * Décode exactement XENO_V7_BLK (16384) mots. Aucune allocation, aucun appel.
 *
 * Vérifié bit-exact contre l'implémentation C (tests/asm : test_v7_dec.c) sur
 * blocs gaussiens, aléatoires uniformes (max d'exceptions) et zéros.
 *
 * Build + test :
 *   gcc -O2 -mavx2 -c xeno_v7_dec_blk_asm.S -o xeno_v7_dec_blk_asm.o
 *   gcc -O2 -mavx2 test_v7_dec.c xeno_v7_dec_blk_asm.o -o test_v7_dec -lm
 *
 * Port NASM (même séquence instruction par instruction) : xeno_v7_dec_nasm.asm
 * — intégrable tel quel dans llm.asm/00-engine (bits 64, SysV, zéro libc).
 */
    .intel_syntax noprefix
    .text
    .globl  xeno_v7_dec_blk_asm
    .hidden xeno_v7_dec_blk_asm
    .type   xeno_v7_dec_blk_asm, @function
/* rdi = in, rsi = wo                                                      */
xeno_v7_dec_blk_asm:
    vmovdqu     xmm0, [rdi]              /* lut16 = entete (16 premiers octets)   */
    vinserti128 ymm4, ymm4, xmm0, 0      /* lut 8-lane (dup bas puis vpermq)       */
    vpermq      ymm4, ymm4, 0x44
    vmovdqa     xmm5, [rip+.Lm0f]        /* 0x0F x16                              */
    vmovdqa     ymm6, [rip+.Lm80]        /* 0x0080 x16                            */
    vmovdqa     ymm7, [rip+.Lm7f]        /* 0x007F x16                            */
    lea         rdx, [rdi+28]            /* nib  = in + sizeof(V7H)               */
    lea         rcx, [rdx+8192]          /* sm   = nib + 16384/2                  */
    xor         r8d, r8d                 /* i = 0 (index mots)                    */
    xor         r11d, r11d               /* i/2 (index octets de nibbles)         */
.Lloop:
    vmovdqu     xmm1, [rdx+r11]          /* nb (16 octets de nibbles = 32 mots)   */
    vmovdqa     xmm2, xmm1
    vpsrlw      xmm2, xmm2, 4
    vpand       xmm2, xmm2, xmm5         /* nibbles hauts                         */
    vpand       xmm1, xmm1, xmm5         /* nibbles bas                           */
    vinserti128 ymm1, ymm1, xmm1, 0      /* lane 0 = nibbles bas (lane 1 écrasée) */
    vinserti128 ymm1, ymm1, xmm2, 1      /* ymm1 = [lo | hi]                      */
    vpshufb     ymm1, ymm4, ymm1         /* e32 = LUT[caractère] 8-lane           */
    vmovdqu     ymm2, [rcx+r8]           /* s32 (32 octets mantisse haute)        */
    vpmovzxbw   ymm3,  xmm2              /* sl = s32.lo -> u16                    */
    vextracti128 xmm8, ymm2, 1
    vpmovzxbw   ymm9,  xmm8              /* sh = s32.hi -> u16                    */
    vpmovzxbw   ymm10, xmm1              /* el = e32.lo -> u16                    */
    vextracti128 xmm11, ymm1, 1
    vpmovzxbw   ymm12, xmm11             /* eh = e32.hi -> u16                    */
    vpand       ymm13, ymm3, ymm6
    vpsllw      ymm13, ymm13, 8          /* (sl & 0x80) << 8                      */
    vpsllw      ymm10, ymm10, 7          /* el << 7                               */
    vpand       ymm3,  ymm3, ymm7
    vpor        ymm10, ymm10, ymm3       /* el<<7 | (sl & 0x7F)                   */
    vpor        ymm13, ymm13, ymm10      /* wl                                    */
    vmovdqu     [rsi+r8*2], ymm13
    vpand       ymm14, ymm9, ymm6
    vpsllw      ymm14, ymm14, 8          /* (sh & 0x80) << 8                      */
    vpsllw      ymm12, ymm12, 7          /* eh << 7                               */
    vpand       ymm9,  ymm9, ymm7
    vpor        ymm12, ymm12, ymm9       /* eh<<7 | (sh & 0x7F)                   */
    vpor        ymm14, ymm14, ymm12      /* wh                                    */
    vmovdqu     [rsi+r8*2+32], ymm14
    add         r8d, 32
    add         r11d, 16
    cmp         r8d, 16384
    jb          .Lloop
    /* exceptions : idx u16 + exp_val u8 (3 octets), écrasent le mot décodé    */
    mov         edx, DWORD PTR [rdi+16]  /* n_exc                                 */
    test        edx, edx
    jz          .Ldone
    mov         r9d, DWORD PTR [rdi+20]  /* exc_off (u32, zero-extend via r9d)     */
    lea         r9,  [rdi+r9]
.Lexc:
    movzx       r10d, WORD PTR [r9]      /* idx                                   */
    movzx       r11d, BYTE PTR [r9+2]    /* ev                                    */
    movzx       eax,  BYTE PTR [rcx+r10] /* s = sm[idx]                           */
    mov         r8d,  eax
    and         r8d,  0x80
    shl         r8d,  8                  /* ((s & 0x80) << 8)                     */
    and         eax,  0x7F
    shl         r11d, 7                  /* ev << 7                               */
    or          r8d,  r11d
    or          r8d,  eax                /* | (s & 0x7F)                          */
    mov         WORD PTR [rsi+r10*2], r8w
    add         r9, 3
    dec         edx
    jnz         .Lexc
.Ldone:
    ret
    .size xeno_v7_dec_blk_asm, .-xeno_v7_dec_blk_asm

    .section .rodata
    .align 32
.Lm0f: .byte 15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
    .align 32
.Lm80: .word 0x0080,0x0080,0x0080,0x0080,0x0080,0x0080,0x0080,0x0080
       .word 0x0080,0x0080,0x0080,0x0080,0x0080,0x0080,0x0080,0x0080
    .align 32
.Lm7f: .word 0x007F,0x007F,0x007F,0x007F,0x007F,0x007F,0x007F,0x007F
       .word 0x007F,0x007F,0x007F,0x007F,0x007F,0x007F,0x007F,0x007F
    .section .note.GNU-stack,"",@progbits
