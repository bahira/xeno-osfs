// test_v7_dec.c — bit-exactness + débit : décodeur v7 asm vs C (core/xeno_core.h)
// Build : gcc -O2 -mavx2 -mbmi2 test_v7_dec.c xeno_v7_dec_blk_asm.o -o test_v7_dec -lm
//        (ou : gcc -O2 -mavx2 -mbmi2 test_v7_dec.c xeno_v7_dec_blk_asm.S -o test_v7_dec -lm)
#include "../../core/xeno_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void xeno_v7_dec_blk_asm(const uint8_t *in, uint16_t *wo);

static uint32_t st = 12345;
static uint32_t rnd(void){ st^=st<<13; st^=st>>17; st^=st<<5; return st; }
static float grn(void){ float u=(rnd()+1.0f)/4294967296.0f, v=(rnd()+1.0f)/4294967296.0f; return sqrtf(-2.0f*logf(u))*cosf(6.2831853f*v); }

static void make_lut(const uint16_t *w, uint8_t lut[16], __m256i vl[15]) {
    uint32_t cnt[256]={0};
    for (size_t i=0;i<XENO_V7_BLK;i++) cnt[(w[i]>>7)&0xFF]++;
    for (int k=0;k<15;k++){ int b=0; for(int s=1;s<256;s++) if(cnt[s]>cnt[b]) b=s; lut[k]=(uint8_t)b; vl[k]=_mm256_set1_epi8((char)b); cnt[b]=0; }
}

int main(void) {
    // 4 familles de blocs : gaussien bf16, uniforme aléatoire (max d'exceptions), zéros, "tous exceptions"
    enum { NB = 8 };
    static uint16_t src[NB][XENO_V7_BLK];
    static uint8_t  enc[NB][sizeof(XenoV7Hdr)+XENO_V7_BLK/2+XENO_V7_BLK+3*XENO_V7_BLK];
    static uint16_t ref[NB][XENO_V7_BLK], out[NB][XENO_V7_BLK];
    for (int b=0;b<NB;b++){
        for (int i=0;i<(int)XENO_V7_BLK;i++){
            switch(b){
            case 0: { float x=grn()*0.02f; uint32_t u; memcpy(&u,&x,4); src[b][i]=(uint16_t)(((u+(rnd()&1))>>16)); break; }
            case 1: src[b][i]=(uint16_t)rnd(); break;
            case 2: src[b][i]=0; break;
            case 3: { uint8_t e=(uint8_t)(rnd()&0xFF); src[b][i]=(uint16_t)((e<<7)|(rnd()&0x7F)); break; }
            default: { float x=grn()*0.02f; uint32_t u; memcpy(&u,&x,4); src[b][i]=(uint16_t)((u+(rnd()&1))>>16); break; }
            }
        }
        uint8_t lut[16]; __m256i vl[15]; make_lut(src[b], lut, vl);
        size_t sz = xeno_v7_enc_blk(src[b], enc[b], lut, vl);
        (void)sz;
        xeno_v7_dec_blk(enc[b], ref[b]);                       // référence C (intrinsics)
    }
    int ok = 1;
    for (int b=0;b<NB;b++){
        memset(out[b], 0xAA, sizeof(out[b]));
        xeno_v7_dec_blk_asm(enc[b], (uint16_t*)out[b]);
        if (memcmp(out[b], ref[b], sizeof(ref[b])) != 0) { printf("FAIL bloc %d (vs C)\n", b); ok = 0; }
        if (b <= 3 && memcmp(out[b], src[b], sizeof(src[b])) != 0) { printf("FAIL bloc %d (vs source)\n", b); ok = 0; }
    }
    // débit : 512 Mo virtuels
    double t0 = xeno_now_sec(); long reps = 512*32; // 512 MiB = 512*1MiB... 1 bloc = 32K o -> 16384 blocs/GiB
    for (long r=0;r<reps;r++) xeno_v7_dec_blk_asm(enc[r%NB], (uint16_t*)out[0]);
    double t1 = xeno_now_sec();
    double t2 = xeno_now_sec();
    for (long r=0;r<reps;r++) xeno_v7_dec_blk(enc[r%NB], (uint16_t*)out[0]);
    double t3 = xeno_now_sec();
    double gb = (double)reps*XENO_V7_BLK*2/1e9;
    printf("asm v7 : %.1f GB/s   C intrinsics : %.1f GB/s   %s\n",
           gb/(t1-t0), gb/(t3-t2), ok?"BIT-EXACT ✅":"FAIL ❌");
    return ok?0:1;
}
