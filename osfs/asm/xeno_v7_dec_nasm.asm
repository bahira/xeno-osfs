; xeno_v7_dec_nasm.asm — décodeur XENO-SIMD v7 (BF16, AVX2 vpshufb), NASM pur.
; Port NASM de osfs/asm/xeno_v7_dec_blk_asm.S — séquence d'instructions IDENTIQUE
; (vérifiée bit-exact contre core/xeno_core.h via osfs/asm/test_v7_dec.c).
;
; Style llm.asm/00-engine : bits 64, SysV ABI, zéro libc, zéro appel, zéro pile.
;   rdi = in  (bloc compressé v7 : V7H + nibbles + mantisse haute + exceptions)
;   rsi = wo  (16 384 u16 BF16 décodés)
;
; Intégration llm.asm (loader GGUF) :
;   après lecture BlockIO d'un span de poids compressés, appeler ce décodeur
;   bloc par bloc vers le buffer de staging existant, puis brancher pack_*_row.
;
; Assemblage : nasm -f elf64 xeno_v7_dec_nasm.asm -o xeno_v7_dec_nasm.o
; Test bit-exact : voir osfs/asm/test_v7_dec.c (lie l'objet NASM à la place du .S)

bits 64
default rel

section .rodata
align 32
m0f: times 16 db 0x0F
align 32
m80: times 16 dw 0x0080
align 32
m7f: times 16 dw 0x007F

section .text

global xeno_v7_dec_blk_asm:function

; ------------------------------------------------------------------
; void xeno_v7_dec_blk_asm(const uint8_t *in /*rdi*/, uint16_t *wo /*rsi*/)
; ------------------------------------------------------------------
xeno_v7_dec_blk_asm:
    vmovdqu     xmm0, [rdi]              ; lut16 = 16 premiers octets de l'entete
    vinserti128 ymm4, ymm4, xmm0, 0
    vpermq      ymm4, ymm4, 0x44         ; lut 8-lane (broadcast 128 bas)
    vmovdqa     xmm5, [m0f]              ; 0x0F x16
    vmovdqa     ymm6, [m80]              ; 0x0080 x16
    vmovdqa     ymm7, [m7f]              ; 0x007F x16
    lea         rdx, [rdi+28]            ; nib  = in + sizeof(V7H)
    lea         rcx, [rdx+8192]          ; sm   = nib + 16384/2
    xor         r8d, r8d                 ; i = 0 (index mots)
    xor         r11d, r11d               ; i/2 (index octets de nibbles)
.loop:
    vmovdqu     xmm1, [rdx+r11]          ; nb (16 octets de nibbles = 32 mots)
    vmovdqa     xmm2, xmm1
    vpsrlw      xmm2, xmm2, 4
    vpand       xmm2, xmm2, xmm5         ; nibbles hauts
    vpand       xmm1, xmm1, xmm5         ; nibbles bas
    vinserti128 ymm1, ymm1, xmm1, 0      ; lane 0 = nibbles bas (lane 1 ecrasee ensuite)
    vinserti128 ymm1, ymm1, xmm2, 1      ; ymm1 = [lo | hi]
    vpshufb     ymm1, ymm4, ymm1         ; e32 = LUT 8-lane
    vmovdqu     ymm2, [rcx+r8]           ; s32 (32 octets mantisse haute)
    vpmovzxbw   ymm3,  xmm2              ; sl
    vextracti128 xmm8, ymm2, 1
    vpmovzxbw   ymm9,  xmm8              ; sh
    vpmovzxbw   ymm10, xmm1              ; el
    vextracti128 xmm11, ymm1, 1
    vpmovzxbw   ymm12, xmm11             ; eh
    vpand       ymm13, ymm3, ymm6
    vpsllw      ymm13, ymm13, 8          ; (sl & 0x80) << 8
    vpsllw      ymm10, ymm10, 7          ; el << 7
    vpand       ymm3,  ymm3, ymm7
    vpor        ymm10, ymm10, ymm3       ; el<<7 | (sl & 0x7F)
    vpor        ymm13, ymm13, ymm10
    vmovdqu     [rsi+r8*2], ymm13        ; wo[i .. i+15]
    vpand       ymm14, ymm9, ymm6
    vpsllw      ymm14, ymm14, 8          ; (sh & 0x80) << 8
    vpsllw      ymm12, ymm12, 7          ; eh << 7
    vpand       ymm9,  ymm9, ymm7
    vpor        ymm12, ymm12, ymm9       ; eh<<7 | (sh & 0x7F)
    vpor        ymm14, ymm14, ymm12
    vmovdqu     [rsi+r8*2+32], ymm14     ; wo[i+16 .. i+31]
    add         r8d, 32
    add         r11d, 16
    cmp         r8d, 16384
    jb          .loop
    ; exceptions : idx u16 + exp_val u8 (3 octets), ecrasent le mot decode
    mov         edx, DWORD [rdi+16]      ; n_exc
    test        edx, edx
    jz          .done
    mov         r9d, DWORD [rdi+20]      ; exc_off (u32, zero-extend via r9d)
    lea         r9,  [rdi+r9]
.exc:
    movzx       r10d, WORD [r9]          ; idx
    movzx       r11d, BYTE [r9+2]        ; ev
    movzx       eax,  BYTE [rcx+r10]     ; s = sm[idx]
    mov         r8d,  eax
    and         r8d,  0x80
    shl         r8d,  8                  ; ((s & 0x80) << 8)
    and         eax,  0x7F
    shl         r11d, 7                  ; ev << 7
    or          r8d,  r11d
    or          r8d,  eax                ; | (s & 0x7F)
    mov         WORD [rsi+r10*2], r8w
    add         r9, 3
    dec         edx
    jnz         .exc
.done:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
