/*
 * xeno_core.h — Bibliothèque Header-Only XENO-2765 & XENO-CPU v6/v7
 * Inclut : Subbotin Range Coder, Modes 0..5, Auto-Routeur "XN27", Mode 6b XENO-SIMD v7 + XENO-GEMV v7
 */
#ifndef XENO_CORE_H
#define XENO_CORE_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <omp.h>

#if defined(_WIN32) && !defined(DECLSPEC_ALREADY_DEFINED)
#include <malloc.h>
// MinGW-Builds msvcrt ne declare pas aligned_alloc (C11) ; free()/_aligned_free
// seraient dissocies. Tout le code n'utilise que loadu/storeu : malloc suffit.
static inline void* aligned_alloc(size_t alignment, size_t size) { (void)alignment; return malloc(size); }
#endif

static inline double xeno_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline int xeno_bitlen32(uint32_t v) { return 32 - __builtin_clz(v); }
static inline uint32_t xeno_f32_to_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float xeno_u32_to_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t xeno_f32_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static inline float xeno_bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static inline int32_t xeno_phi_f32(uint32_t u) { uint32_t m=u&0x7FFFFFFFu; return (u&0x80000000u)?-(int32_t)m-1:(int32_t)m; }
static inline uint32_t xeno_inv_phi_f32(int32_t v) { return (v<0)?(0x80000000u|(uint32_t)(-(v+1))):(uint32_t)v; }
static inline uint32_t xeno_zigzag32(int32_t x) { return ((uint32_t)x<<1)^(uint32_t)(x>>31); }
static inline int32_t xeno_unzigzag32(uint32_t z) { return (int32_t)((z>>1)^(uint32_t)(-(int32_t)(z&1u))); }

static inline uint64_t xeno_bzhi_u64(uint64_t x, uint32_t n) {
#if defined(__BMI2__) && (defined(__x86_64__) || defined(_M_X64))
    return _bzhi_u64(x, n);
#else
    return (n >= 64u) ? x : (x & ((1ULL << n) - 1ULL));
#endif
}

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
static inline float xeno_hsum256_ps(__m256 v) {
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo); lo=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,lo); return _mm_cvtss_f32(_mm_add_ss(lo,shuf));
}
#endif

// --- 1. Subbotin Carryless Range Coder ---
#define XENO_RC_TOP (1u << 24)
#define XENO_RC_BOT (1u << 16)
typedef struct { uint32_t low, range; uint8_t *buf; size_t pos; } XenoRangeEnc;
typedef struct { uint32_t low, range, code; const uint8_t *buf; size_t pos, len; } XenoRangeDec;

static inline void xrc_enc_init(XenoRangeEnc *rc, uint8_t *out) { rc->low=0; rc->range=0xFFFFFFFFu; rc->buf=out; rc->pos=0; }
static inline void xrc_enc_norm(XenoRangeEnc *rc) {
    while ((rc->low ^ (rc->low + rc->range)) < XENO_RC_TOP ||
           (rc->range < XENO_RC_BOT && ((rc->range = (0u - rc->low) & (XENO_RC_BOT - 1u)), 1))) {
        rc->buf[rc->pos++] = (uint8_t)(rc->low >> 24); rc->range <<= 8; rc->low <<= 8;
    }
}
static inline void xrc_enc_sym(XenoRangeEnc *rc, uint32_t cum, uint32_t freq, uint32_t total) {
    rc->range /= total; rc->low += cum * rc->range; rc->range *= freq; xrc_enc_norm(rc);
}
static inline size_t xrc_enc_finish(XenoRangeEnc *rc) {
    for(int i=0;i<4;i++){ rc->buf[rc->pos++]=(uint8_t)(rc->low>>24); rc->low<<=8; } return rc->pos;
}
static inline void xrc_dec_init(XenoRangeDec *rc, const uint8_t *in, size_t len) {
    rc->low=0; rc->range=0xFFFFFFFFu; rc->code=0; rc->buf=in; rc->pos=0; rc->len=len;
    for(int i=0;i<4;i++){ uint8_t b=(rc->pos<rc->len)?rc->buf[rc->pos++]:0; rc->code=(rc->code<<8)|b; }
}
static inline uint32_t xrc_dec_freq(XenoRangeDec *rc, uint32_t total) { rc->range /= total; return (rc->code - rc->low) / rc->range; }
static inline void xrc_dec_upd(XenoRangeDec *rc, uint32_t cum, uint32_t freq) {
    rc->low += cum * rc->range; rc->range *= freq;
    while ((rc->low ^ (rc->low + rc->range)) < XENO_RC_TOP ||
           (rc->range < XENO_RC_BOT && ((rc->range = (0u - rc->low) & (XENO_RC_BOT - 1u)), 1))) {
        uint8_t b=(rc->pos<rc->len)?rc->buf[rc->pos++]:0; rc->code=(rc->code<<8)|b; rc->range<<=8; rc->low<<=8;
    }
}

// --- 2. Mode 1: SmallAlpha ---
static inline size_t xeno_enc_m1(const uint8_t *in, size_t N, uint8_t *out) {
    if(!in || !out || N==0) return 0;
    uint8_t pr[256]={0}; int K=0;
    for(size_t i=0;i<N;i++){ uint8_t b=in[i]; if(!pr[b]){ pr[b]=1; if(++K>16) return 0; } }
    uint8_t al[16], mp[256]={0}; int idx=0;
    for(int s=0;s<256;s++) if(pr[s]){ al[idx]=(uint8_t)s; mp[s]=(uint8_t)idx; idx++; }
    if(!idx) return 0;
    out[0]=(uint8_t)idx; memcpy(out+1,al,(size_t)idx); if(idx==1) return 1+(size_t)idx;
    uint16_t *cf=malloc(4096*16*2), *ct=malloc(4096*2);
    if(!cf || !ct){ free(cf); free(ct); return 0; }
    for(int c=0;c<4096;c++){ for(int k=0;k<idx;k++) cf[c*16+k]=1; ct[c]=(uint16_t)idx; }
    XenoRangeEnc rc; xrc_enc_init(&rc, out+1+idx); uint32_t ctx=0;
    for(size_t i=0;i<N;i++){
        int s=mp[in[i]]; uint16_t *f=&cf[ctx*16]; uint32_t tot=ct[ctx], cum=0;
        for(int k=0;k<s;k++) cum+=f[k];
        xrc_enc_sym(&rc,cum,f[s],tot);
        f[s]+=8; ct[ctx]+=8; if(ct[ctx]>=16384){ uint16_t nt=0; for(int k=0;k<idx;k++){f[k]=(f[k]>>1)|1;nt+=f[k];} ct[ctx]=nt; }
        ctx=((ctx<<4)|(uint32_t)s)&0xFFFu;
    }
    size_t rsz=xrc_enc_finish(&rc); free(cf); free(ct); return 1+(size_t)idx+rsz;
}
static inline void xeno_dec_m1(const uint8_t *in, size_t clen, size_t N, uint8_t *out) {
    if(!in || !out || N==0 || clen==0) return;
    int K=in[0]; if(K<1 || K>16 || clen<1u+(size_t)K) return;
    const uint8_t *al=in+1; if(K==1){ memset(out,al[0],N); return; }
    uint16_t *cf=malloc(4096*16*2), *ct=malloc(4096*2);
    if(!cf || !ct){ free(cf); free(ct); return; }
    for(int c=0;c<4096;c++){ for(int k=0;k<K;k++) cf[c*16+k]=1; ct[c]=(uint16_t)K; }
    XenoRangeDec rc; xrc_dec_init(&rc, in+1+K, clen-(1+(size_t)K)); uint32_t ctx=0;
    for(size_t i=0;i<N;i++){
        uint16_t *f=&cf[ctx*16]; uint32_t tot=ct[ctx], tgt=xrc_dec_freq(&rc,tot), cum=0; int s=0;
        while(s<K-1 && cum+f[s]<=tgt){ cum+=f[s]; s++; } xrc_dec_upd(&rc,cum,f[s]); out[i]=al[s];
        f[s]+=8; ct[ctx]+=8; if(ct[ctx]>=16384){ uint16_t nt=0; for(int k=0;k<K;k++){f[k]=(f[k]>>1)|1;nt+=f[k];} ct[ctx]=nt; }
        ctx=((ctx<<4)|(uint32_t)s)&0xFFFu;
    }
    free(cf); free(ct);
}

// --- 3. Mode 4: Xeno-BWT (LZP + Cyclic BWT + MTF + RUNA/RUNB + Escape-15) ---
static inline size_t xeno_lzp_enc(const uint8_t *in, size_t N, uint8_t *out, uint8_t *esc_out) {
    if(N<64) return 0;
    uint32_t cnt[256]={0}; for(size_t i=0;i<N;i++) cnt[in[i]]++;
    uint8_t esc=0; for(int s=1;s<256;s++) if(cnt[s]<cnt[esc]) esc=(uint8_t)s; *esc_out=esc;
    int32_t *ht=malloc(65536*4); if(!ht) return 0; memset(ht,-1,65536*4); size_t pos=0;
    for(size_t i=0;i<4;i++){ uint8_t b=in[i]; out[pos++]=b; if(b==esc) out[pos++]=0; }
    size_t i=4;
    while(i<N){
        uint32_t ctx=((uint32_t)in[i-4]<<24)|((uint32_t)in[i-3]<<16)|((uint32_t)in[i-2]<<8)|in[i-1];
        int32_t ref=ht[(ctx*2654435761u)>>16]; ht[(ctx*2654435761u)>>16]=(int32_t)i; size_t m=0;
        if(ref>=0){ size_t r=(size_t)ref; while(i+m<N && m<257 && in[r+m]==in[i+m]) m++; }
        if(m>=3){ out[pos++]=esc; out[pos++]=(uint8_t)(m-2);
            for(size_t k=1;k<m && i+k<N;k++){ uint32_t c2=((uint32_t)in[i+k-4]<<24)|((uint32_t)in[i+k-3]<<16)|((uint32_t)in[i+k-2]<<8)|in[i+k-1]; ht[(c2*2654435761u)>>16]=(int32_t)(i+k); } i+=m;
        } else { uint8_t b=in[i++]; out[pos++]=b; if(b==esc) out[pos++]=0; }
    }
    free(ht); return pos;
}
static inline size_t xeno_lzp_dec(const uint8_t *in, size_t clen, uint8_t esc, uint8_t *out, size_t ocap) {
    // ocap bounds every write: a hostile stream stops here instead of
    // overflowing the caller's output buffer.
    int32_t *ht=malloc(65536*4); if(!ht) return 0; memset(ht,-1,65536*4); size_t ip=0, op=0;
    while(op<4 && op<ocap && ip<clen){ uint8_t b=in[ip++]; if(b==esc) ip++; out[op++]=b; }
    while(ip<clen && op<ocap){
        uint32_t ctx=((uint32_t)out[op-4]<<24)|((uint32_t)out[op-3]<<16)|((uint32_t)out[op-2]<<8)|out[op-1];
        int32_t ref=ht[(ctx*2654435761u)>>16]; ht[(ctx*2654435761u)>>16]=(int32_t)op; uint8_t b=in[ip++];
        if(b==esc){ if(ip>=clen) break; uint8_t code=in[ip++]; if(code==0) out[op++]=esc; else { size_t m=(size_t)code+2, r=(size_t)ref;
            if(ref<0 || r>=op || m>ocap-op) break;
            for(size_t k=0;k<m;k++){ if(k>0){ uint32_t c2=((uint32_t)out[op-4]<<24)|((uint32_t)out[op-3]<<16)|((uint32_t)out[op-2]<<8)|out[op-1]; ht[(c2*2654435761u)>>16]=(int32_t)op; } out[op]=out[r+k]; op++; } }
        } else out[op++]=b;
    }
    free(ht); return op;
}
static inline uint32_t xeno_bwt_fwd(const uint8_t *in, size_t N, uint8_t *out) {
    if(N<=1){ if(N==1) out[0]=in[0]; return 0; }
    int32_t *sa=malloc(N*4),*rk=malloc(N*4),*tmp=malloc(N*4),*nrk=malloc(N*4),*cnt=malloc((N>256?N:256)*4);
    if(!sa||!rk||!tmp||!nrk||!cnt){ free(sa); free(rk); free(tmp); free(nrk); free(cnt); return 0; }
    memset(cnt,0,256*4); for(size_t i=0;i<N;i++){ rk[i]=in[i]; cnt[in[i]]++; }
    for(int i=1;i<256;i++) cnt[i]+=cnt[i-1];
    for(int64_t i=(int64_t)N-1;i>=0;i--) sa[--cnt[rk[i]]]=(int32_t)i;
    int32_t cls=256;
    for(size_t k=1;k<N;k<<=1){
        for(size_t i=0;i<N;i++){ int32_t p=sa[i]-(int32_t)k; if(p<0) p+=(int32_t)N; tmp[i]=p; }
        memset(cnt,0,(size_t)cls*4); for(size_t i=0;i<N;i++) cnt[rk[tmp[i]]]++;
        for(int32_t i=1;i<cls;i++) cnt[i]+=cnt[i-1];
        for(int64_t i=(int64_t)N-1;i>=0;i--){ int32_t id=tmp[i]; sa[--cnt[rk[id]]]=id; }
        nrk[sa[0]]=0; int32_t nc=1;
        for(size_t i=1;i<N;i++){ int32_t cur=sa[i],prv=sa[i-1]; size_t c2=(size_t)cur+k,p2=(size_t)prv+k; if(c2>=N)c2-=N; if(p2>=N)p2-=N; if(rk[cur]!=rk[prv]||rk[c2]!=rk[p2]) nc++; nrk[cur]=nc-1; }
        memcpy(rk,nrk,N*4); cls=nc; if(cls==(int32_t)N) break;
    }
    uint32_t pidx=0; for(size_t i=0;i<N;i++){ int32_t idx=sa[i]; if(idx==0){pidx=(uint32_t)i; out[i]=in[N-1];} else out[i]=in[idx-1]; }
    free(sa); free(rk); free(tmp); free(nrk); free(cnt); return pidx;
}
static inline void xeno_bwt_inv(const uint8_t *in, size_t N, uint32_t pidx, uint8_t *out) {
    if(N<=1){ if(N==1) out[0]=in[0]; return; }
    uint32_t cnt[256]={0}, base[256], sum=0; for(size_t i=0;i<N;i++) cnt[in[i]]++;
    for(int s=0;s<256;s++){ base[s]=sum; sum+=cnt[s]; }
    uint32_t *lf=malloc(N*4); if(!lf) return; for(size_t i=0;i<N;i++) lf[i]=base[in[i]]++;
    uint32_t pos=pidx; for(int64_t i=(int64_t)N-1;i>=0;i--){ out[i]=in[pos]; pos=lf[pos]; } free(lf);
}
static inline size_t xeno_enc_m4(const uint8_t *in, size_t N, uint8_t *out) {
    uint8_t *lb=malloc(N*2+64), esc=0; if(!lb) return 0; size_t ls=xeno_lzp_enc(in,N,lb,&esc);
    const uint8_t *st=in; size_t sn=N; uint8_t ul=0; if(ls>0 && ls*2<N){ st=lb; sn=ls; ul=1; }
    uint8_t *bwt=malloc(sn+16); if(!bwt){ free(lb); return 0; } uint32_t pidx=xeno_bwt_fwd(st,sn,bwt);
    size_t hp=0; out[hp++]=ul; if(ul) out[hp++]=esc;
    uint32_t sn32=(uint32_t)sn; memcpy(out+hp,&sn32,4); hp+=4; memcpy(out+hp,&pidx,4); hp+=4;
    uint8_t mtf[256]; for(int i=0;i<256;i++) mtf[i]=(uint8_t)i;
    uint16_t fr[16]; for(int i=0;i<16;i++) fr[i]=1; uint32_t tot=16; XenoRangeEnc rc; xrc_enc_init(&rc,out+hp);
    #define XEMIT16(sv) do{ int _s=(sv); uint32_t _c=0; for(int _k=0;_k<_s;_k++) _c+=fr[_k]; xrc_enc_sym(&rc,_c,fr[_s],tot); \
        fr[_s]+=16; tot+=16; if(tot>=16384){uint32_t _n=0;for(int _k=0;_k<16;_k++){fr[_k]=(fr[_k]>>1)|1;_n+=fr[_k];}tot=_n;} }while(0)
    size_t rz=0;
    for(size_t i=0;i<sn;i++){ uint8_t b=bwt[i]; int idx=0; while(mtf[idx]!=b) idx++;
        if(idx>0){ memmove(mtf+1,mtf,(size_t)idx); mtf[0]=b; while(rz>0){ XEMIT16((rz-1)&1); rz=(rz-1)>>1; }
            if(idx<=13) XEMIT16(idx+1); else { int v=idx-14; XEMIT16(15); XEMIT16(v>>4); XEMIT16(v&0xF); }
        } else rz++;
    }
    while(rz>0){ XEMIT16((rz-1)&1); rz=(rz-1)>>1; }
    #undef XEMIT16
    size_t rsz=xrc_enc_finish(&rc); free(lb); free(bwt); return hp+rsz;
}
static inline int xeno_dec_m4_b(const uint8_t *in, size_t clen, size_t cap, uint8_t *out) {
    if(!in || !out || clen<9) return 0;
    size_t hp=0; uint8_t ul=in[hp++]; uint8_t esc=ul?in[hp++]:0;
    uint32_t sn=0, pidx=0; memcpy(&sn,in+hp,4); hp+=4; memcpy(&pidx,in+hp,4); hp+=4;
    // sn comes from the payload: bound it by the caller's output size and the
    // BWT index by sn before allocating or indexing anything.
    if(sn>cap || (sn>0 && pidx>=sn)) return 0;
    uint8_t *bwt=malloc(sn+16), mtf[256]; if(!bwt) return 0; for(int i=0;i<256;i++) mtf[i]=(uint8_t)i;
    uint16_t fr[16]; for(int i=0;i<16;i++) fr[i]=1; uint32_t tot=16; XenoRangeDec rc; xrc_dec_init(&rc,in+hp,clen-hp);
    #define XRD16(os) do{ uint32_t _t=xrc_dec_freq(&rc,tot),_c=0; int _s=0; while(_s<15 && _c+fr[_s]<=_t){_c+=fr[_s];_s++;} \
        xrc_dec_upd(&rc,_c,fr[_s]); fr[_s]+=16; tot+=16; if(tot>=16384){uint32_t _n=0;for(int _k=0;_k<16;_k++){fr[_k]=(fr[_k]>>1)|1;_n+=fr[_k];}tot=_n;} (os)=_s; }while(0)
    size_t oi=0; int pend=-1;
    while(oi<sn){ int sym; if(pend>=0){sym=pend;pend=-1;} else XRD16(sym);
        if(sym==0||sym==1){ size_t run=0,w=1; while(sym==0||sym==1){ run+=(size_t)(sym+1)*w; w<<=1; if(oi+run>=sn){sym=-1;break;} XRD16(sym); }
            if(sym>=0) pend=sym;
            memset(bwt+oi,mtf[0],run); oi+=run;
        } else { int idx; if(sym<=14) idx=sym-1; else { int hi,lo; XRD16(hi); XRD16(lo); idx=((hi<<4)|lo)+14; }
            uint8_t b=mtf[idx]; memmove(mtf+1,mtf,(size_t)idx); mtf[0]=b; bwt[oi++]=b; }
    }
    #undef XRD16
    if(ul){ uint8_t *lo=malloc(sn+16); if(!lo){ free(bwt); return 0; } xeno_bwt_inv(bwt,sn,pidx,lo); xeno_lzp_dec(lo,sn,esc,out,cap); free(lo); }
    else xeno_bwt_inv(bwt,sn,pidx,out);
    free(bwt);
    return 1;
}
static inline void xeno_dec_m4(const uint8_t *in, size_t clen, uint8_t *out) { (void)xeno_dec_m4_b(in, clen, SIZE_MAX, out); }

// --- 4. tANS 8-Lanes Engine (TLOG=10) ---
static inline void xeno_norm_freqs(const uint32_t counts[256], uint16_t norm[256], uint32_t L) {
    uint64_t tot=0; for(int s=0;s<256;s++) tot+=counts[s];
    if(!tot){ memset(norm,0,512); norm[0]=(uint16_t)L; return; }
    int rem=(int)L; for(int s=0;s<256;s++){ if(!counts[s]) norm[s]=0; else { uint32_t f=(uint32_t)((counts[s]*(uint64_t)L)/tot); if(!f)f=1; norm[s]=(uint16_t)f; rem-=(int)f; } }
    while(rem>0){ int b=-1; for(int s=0;s<256;s++) if(counts[s]&&(b<0||counts[s]*(uint64_t)norm[b]>counts[b]*(uint64_t)norm[s]))b=s; norm[b]++; rem--; }
    while(rem<0){ int b=-1; for(int s=0;s<256;s++) if(norm[s]>1&&(b<0||norm[s]>norm[b]))b=s; norm[b]--; rem++; }
}

static inline size_t xeno_tans10_comp(const uint8_t *in, size_t N, uint8_t *out, uint8_t *scratch) {
    // The 8-lane codec processes N/8 groups: pad the tail (issue #31).
    // Contract: decomp must be called with the SAME N; old N%8 streams that
    // dropped the tail are not decodable by the fixed decomp.
    if (N & 7) {
        size_t Np = (N + 7) & ~(size_t)7;
        uint8_t *p = (uint8_t *)malloc(Np);
        if (!p) return 0;
        memcpy(p, in, N); memset(p + N, in[N - 1], Np - N);
        size_t r = xeno_tans10_comp(p, Np, out, scratch);
        free(p);
        return r;
    }
    const uint32_t L=1024, SP=643;
    uint32_t cnt[256]={0}; for(size_t i=0;i<N;i++) cnt[in[i]]++;
    uint16_t norm[256]; xeno_norm_freqs(cnt,norm,L);
    uint16_t ns=0; for(int s=0;s<256;s++) if(norm[s]) ns++;
    if(ns==1){ out[0]=0xFF; out[1]=in[0]; return 2; }
    uint8_t ts[1024]; uint32_t p=0; for(int s=0;s<256;s++) for(uint16_t k=0;k<norm[s];k++){ ts[p]=(uint8_t)s; p=(p+SP)&1023; }
    uint32_t tot=0, ss[256], nsub[256]; for(int s=0;s<256;s++){ ss[s]=tot; tot+=norm[s]; nsub[s]=norm[s]; }
    uint16_t et[1024]; for(uint32_t i=0;i<L;i++){ uint8_t s=ts[i]; et[ss[s]+(nsub[s]++-norm[s])]=(uint16_t)(L+i); }
    int32_t dNb[256]={0}, dFS[256]={0}; for(int s=0;s<256;s++){ uint32_t f=norm[s]; if(!f)continue; int m=10-(xeno_bitlen32(f)-1); dNb[s]=(m<<16)-(int)(f<<m); dFS[s]=(int)ss[s]-(int)f; }
    out[0]=0x01; out[1]=(uint8_t)(ns-1); size_t hp=2;
    for(int s=0;s<256;s++) if(norm[s]){ out[hp++]=(uint8_t)s; out[hp++]=(uint8_t)(norm[s]&0xFF); out[hp++]=(uint8_t)(norm[s]>>8); }
    uint8_t *so=out+hp+48;
    size_t ln=N/8, ts_o=0;
    for(int l=0;l<8;l++){
        uint32_t st=L; uint64_t bb=0; int bc=0; uint32_t rp=0;
        for(int64_t step=(int64_t)ln-1;step>=0;step--){
            uint8_t s=in[(size_t)step*8+l]; uint32_t nb=(uint32_t)((int32_t)st+dNb[s])>>16;
            bb=(bb<<nb)|(st&((1u<<nb)-1u)); bc+=(int)nb;
            while(bc>=8){ bc-=8; scratch[rp++]=(uint8_t)((bb>>bc)&0xFF); bb&=(1ULL<<bc)-1ULL; }
            st=et[dFS[s]+(int32_t)(st>>nb)];
        }
        uint32_t ibp=0, sl=0; if(bc>0){ so[ts_o+sl++]=(uint8_t)((bb<<(8-bc))&0xFF); ibp=(uint32_t)(8-bc); }
        for(int32_t k=(int32_t)rp-1;k>=0;k--) so[ts_o+sl++]=scratch[k];
        uint16_t hv=(uint16_t)(((st-L)&0x3FF)|((ibp&7u)<<11)); uint32_t lv=sl;
        memcpy(out+hp+2*l,&hv,2); memcpy(out+hp+16+4*l,&lv,4); /* hp arbitrary: memcpy avoids misaligned stores */ ts_o+=sl;
    }
    return hp+48+ts_o;
}

static inline void xeno_tans10_decomp_b(const uint8_t *in, size_t ilen, size_t N, uint8_t *out) {
    // ilen bounds every read of the compressed stream: a truncated or hostile
    // stream stops the decode instead of reading past the payload.
    if (!in || !out || ilen < 2) return;
    // Mirror of the tail padding in comp (issue #31): decode Np, keep N.
    if (N & 7) {
        size_t Np = (N + 7) & ~(size_t)7;
        uint8_t *t = (uint8_t *)malloc(Np);
        if (!t) return;
        xeno_tans10_decomp_b(in, ilen, Np, t);
        memcpy(out, t, N);
        free(t);
        return;
    }
    if(in[0]==0xFF){ memset(out,in[1],N); return; }
    const uint32_t L=1024, SP=643;
    uint16_t norm[256]={0}, ns=(uint16_t)in[1]+1; size_t pos=2;
    if((size_t)ns > (ilen - 2) / 3) return;
    for(uint16_t k=0;k<ns;k++){ uint8_t s=in[pos++]; norm[s]=(uint16_t)in[pos]|((uint16_t)in[pos+1]<<8); pos+=2; }
    uint32_t nsum=0; for(int s=0;s<256;s++) nsum+=norm[s];
    if(nsum!=L) return; /* valid tables sum to L; also keeps nb >= 0 below */
    uint8_t ts[1024]; uint32_t p=0; for(int s=0;s<256;s++) for(uint16_t k=0;k<norm[s];k++){ ts[p]=(uint8_t)s; p=(p+SP)&1023; }
    uint32_t nsub[256], tbl[1024]; for(int s=0;s<256;s++) nsub[s]=norm[s];
    for(uint32_t i=0;i<L;i++){ uint8_t s=ts[i]; uint32_t sub=nsub[s]++; uint32_t nb=10-(xeno_bitlen32(sub)-1); tbl[i]=(((sub<<nb)-L)<<20)|(nb<<16)|s; }
    if(ilen - pos < 48) return;
    uint16_t hdrs[8]; uint32_t lens[8];
    for(int l=0;l<8;l++){ memcpy(&hdrs[l],in+pos+2*l,2); memcpy(&lens[l],in+pos+16+4*l,4); }
    const uint8_t *cur=in+pos+48, *ptrs[8]; uint32_t st[8], bp[8];
    uint64_t total64=0; for(int l=0;l<8;l++) total64+=lens[l];
    if(total64>(uint64_t)N*2+1024 || total64>(uint64_t)SIZE_MAX-8) return;
    if(total64 > (uint64_t)(ilen - pos - 48)) return;
    // Fast 8-byte word loads can read up to 7 bytes past the last lane, and a
    // corrupt stream can starve a lane so its pointer keeps advancing; nb is
    // at most 15 bits per symbol, so N/8 symbols per lane advance it by at
    // most 15*N/64 bytes. Sizing the copy for that keeps hostile streams
    // inside the allocation (ASan-clean); only the valid stream is decoded.
    size_t total=(size_t)total64, loff=0;
    uint8_t *pad=(uint8_t*)malloc(total + N/2 + 16); if(!pad) return;
    if(total) memcpy(pad,cur,total);
    memset(pad+total,0,8);
    for(int l=0;l<8;l++){ ptrs[l]=pad+loff; loff+=lens[l]; st[l]=hdrs[l]&0x3FF; bp[l]=(hdrs[l]>>11)&7; }
    size_t ln=N/8, step=0;
    while(step+5<=ln){
        uint64_t w0,w1,w2,w3,w4,w5,w6,w7;
        memcpy(&w0,ptrs[0],8); memcpy(&w1,ptrs[1],8); memcpy(&w2,ptrs[2],8); memcpy(&w3,ptrs[3],8);
        memcpy(&w4,ptrs[4],8); memcpy(&w5,ptrs[5],8); memcpy(&w6,ptrs[6],8); memcpy(&w7,ptrs[7],8);
        for(int k=0;k<5;k++){
            uint32_t e0=tbl[st[0]&1023],e1=tbl[st[1]&1023],e2=tbl[st[2]&1023],e3=tbl[st[3]&1023],e4=tbl[st[4]&1023],e5=tbl[st[5]&1023],e6=tbl[st[6]&1023],e7=tbl[st[7]&1023];
            uint64_t pk=((uint64_t)(uint8_t)e0)|((uint64_t)(uint8_t)e1<<8)|((uint64_t)(uint8_t)e2<<16)|((uint64_t)(uint8_t)e3<<24)|
                ((uint64_t)(uint8_t)e4<<32)|((uint64_t)(uint8_t)e5<<40)|((uint64_t)(uint8_t)e6<<48)|((uint64_t)(uint8_t)e7<<56);
            memcpy(out+(step+k)*8,&pk,8);
            uint32_t n0=(e0>>16)&0xF,n1=(e1>>16)&0xF,n2=(e2>>16)&0xF,n3=(e3>>16)&0xF,n4=(e4>>16)&0xF,n5=(e5>>16)&0xF,n6=(e6>>16)&0xF,n7=(e7>>16)&0xF;
            st[0]=(e0>>20)+(uint32_t)xeno_bzhi_u64(w0>>(bp[0]&63),n0); bp[0]+=n0; st[1]=(e1>>20)+(uint32_t)xeno_bzhi_u64(w1>>(bp[1]&63),n1); bp[1]+=n1;
            st[2]=(e2>>20)+(uint32_t)xeno_bzhi_u64(w2>>(bp[2]&63),n2); bp[2]+=n2; st[3]=(e3>>20)+(uint32_t)xeno_bzhi_u64(w3>>(bp[3]&63),n3); bp[3]+=n3;
            st[4]=(e4>>20)+(uint32_t)xeno_bzhi_u64(w4>>(bp[4]&63),n4); bp[4]+=n4; st[5]=(e5>>20)+(uint32_t)xeno_bzhi_u64(w5>>(bp[5]&63),n5); bp[5]+=n5;
            st[6]=(e6>>20)+(uint32_t)xeno_bzhi_u64(w6>>(bp[6]&63),n6); bp[6]+=n6; st[7]=(e7>>20)+(uint32_t)xeno_bzhi_u64(w7>>(bp[7]&63),n7); bp[7]+=n7;
        }
        for(int l=0;l<8;l++){ ptrs[l]+=(bp[l]>>3); bp[l]&=7; } step+=5;
    }
    if(step<ln){ uint64_t ws[8]; for(int l=0;l<8;l++) memcpy(&ws[l],ptrs[l],8);
        while(step<ln){ uint64_t pk=0; for(int l=0;l<8;l++){ uint32_t e=tbl[st[l]&1023]; pk|=((uint64_t)(uint8_t)e)<<(l*8); uint32_t nb=(e>>16)&0xF; st[l]=(e>>20)+(uint32_t)xeno_bzhi_u64(ws[l]>>(bp[l]&63),nb); bp[l]+=nb; } memcpy(out+step*8,&pk,8); step++; }
    }
    free(pad);
}
// Compat wrapper for callers that own their buffers (benches, tests, CLI).
static inline void xeno_tans10_decomp(const uint8_t *in, size_t N, uint8_t *out) { xeno_tans10_decomp_b(in, SIZE_MAX, N, out); }

// Force each IEEE operation to round separately (volatile) so FP contraction
// (FMA) and compiler choices cannot change least-squares coefficients or the
// encoded bytes: gcc -O0/-O2/-O3 and clang -O2 produce identical XN27 output.
static inline double xfp_add(double a, double b) { volatile double r = a + b; return r; }
static inline double xfp_sub(double a, double b) { volatile double r = a - b; return r; }
static inline double xfp_mul(double a, double b) { volatile double r = a * b; return r; }
static inline double xfp_div(double a, double b) { volatile double r = a / b; return r; }
static inline void xeno_solve3(double A[3][4]) {
    for(int c=0;c<3;c++){
        int pv=c; for(int r=c+1;r<3;r++) if(fabs(A[r][c])>fabs(A[pv][c])) pv=r;
        for(int k=c;k<4;k++){ double t=A[c][k]; A[c][k]=A[pv][k]; A[pv][k]=t; }
        for(int r=0;r<3;r++) if(r!=c){
            double f=xfp_div(A[r][c],A[c][c]);
            for(int k=c;k<4;k++) A[r][k]=xfp_sub(A[r][k],xfp_mul(f,A[c][k]));
        }
    }
}

// --- 5. Modes 2, 3, 5 + Auto-Router "XN27" ---
static inline size_t xeno_enc_m2(const int32_t *x, size_t n, uint8_t *out, uint8_t *wk) {
    double s00=0,s01=0,s02=0,s11=0,s12=0,s22=0,r0=0,r1=0,r2=0; size_t fn=n>8192?8192:n;
    for(size_t i=2;i<fn;i++){ double x1=x[i-1],x2=x[i-2],y=x[i];
        s00=xfp_add(s00,xfp_mul(x1,x1)); s01=xfp_add(s01,xfp_mul(x1,x2)); s02=xfp_add(s02,x1);
        s11=xfp_add(s11,xfp_mul(x2,x2)); s12=xfp_add(s12,x2); s22=xfp_add(s22,1.0);
        r0=xfp_add(r0,xfp_mul(x1,y)); r1=xfp_add(r1,xfp_mul(x2,y)); r2=xfp_add(r2,y); }
    double A[3][4]={{xfp_add(s00,1e-9),s01,s02,r0},{s01,xfp_add(s11,1e-9),s12,r1},{s02,s12,xfp_add(s22,1e-9),r2}};
    xeno_solve3(A);
    int32_t qa=(int32_t)llround(xfp_mul(256.0,xfp_div(A[0][3],A[0][0]))), qb=(int32_t)llround(xfp_mul(256.0,xfp_div(A[1][3],A[1][1]))), qc=(int32_t)llround(xfp_mul(256.0,xfp_div(A[2][3],A[2][2])));
    memcpy(out,&qa,4); memcpy(out+4,&qb,4); memcpy(out+8,&qc,4); memcpy(out+12,&x[0],4); memcpy(out+16,&x[1],4);
    size_t rn=n-2, pn=(rn+7)&~7ULL; uint8_t *ln[4]={wk,wk+pn,wk+2*pn,wk+3*pn}, *sc=wk+4*pn;
    for(size_t i=2;i<n;i++){ int64_t p=((int64_t)qa*x[i-1]+(int64_t)qb*x[i-2]+qc+128)>>8; uint32_t zz=xeno_zigzag32((int32_t)(x[i]-p)); size_t id=i-2; ln[0][id]=zz&0xFF; ln[1][id]=(zz>>8)&0xFF; ln[2][id]=(zz>>16)&0xFF; ln[3][id]=(zz>>24)&0xFF; }
    for(size_t id=rn;id<pn;id++) for(int p=0;p<4;p++) ln[p][id]=0;
    size_t pos=36; for(int p=0;p<4;p++){ size_t s=xeno_tans10_comp(ln[p],pn,out+pos,sc); uint32_t sl=(uint32_t)s; memcpy(out+20+4*p,&sl,4); pos+=s; }
    memset(out+pos,0,16); return pos;
}
static inline int xeno_dec_m2_b(const uint8_t *in, size_t plen, size_t n, int32_t *xo, uint8_t *wk) {
    if(!in || !xo || n<2 || plen<36) return 0;
    int32_t qa,qb,qc; memcpy(&qa,in,4); memcpy(&qb,in+4,4); memcpy(&qc,in+8,4); memcpy(&xo[0],in+12,4); memcpy(&xo[1],in+16,4);
    size_t rn=n-2, pn=(rn+7)&~7ULL; uint8_t *ln[4]={wk,wk+pn,wk+2*pn,wk+3*pn};
    size_t pos=36; for(int p=0;p<4;p++){ uint32_t sl; memcpy(&sl,in+20+4*p,4); if(pos>plen || sl>plen-pos) return 0; xeno_tans10_decomp_b(in+pos,sl,pn,ln[p]); pos+=sl; }
    for(size_t i=2;i<n;i++){ size_t id=i-2; uint32_t zz=(uint32_t)ln[0][id]|((uint32_t)ln[1][id]<<8)|((uint32_t)ln[2][id]<<16)|((uint32_t)ln[3][id]<<24); int32_t base=(int32_t)(((int64_t)qa*xo[i-1]+(int64_t)qb*xo[i-2]+qc+128)>>8); xo[i]=(int32_t)((uint32_t)base+(uint32_t)xeno_unzigzag32(zz)); }
    return 1;
}
static inline void xeno_dec_m2(const uint8_t *in, size_t n, int32_t *xo, uint8_t *wk) { (void)xeno_dec_m2_b(in, SIZE_MAX, n, xo, wk); }
static inline float xeno_canon_pred(float p) { return (!isfinite(p) || p == 0.0f) ? 0.0f : p; } // deterministic bits for NaN/Inf/-0.0 across loops
static inline size_t xeno_enc_m5(const float *x, size_t n, uint8_t *out, uint8_t *wk) {
    double s00=0,s01=0,s02=0,s11=0,s12=0,s22=0,r0=0,r1=0,r2=0; size_t fn=n>8192?8192:n;
    for(size_t i=2;i<fn;i++){ double x1=x[i-1],x2=x[i-2],y=x[i]; if(!isfinite(x1)||!isfinite(x2)||!isfinite(y)) continue;
        s00=xfp_add(s00,xfp_mul(x1,x1)); s01=xfp_add(s01,xfp_mul(x1,x2)); s02=xfp_add(s02,x1);
        s11=xfp_add(s11,xfp_mul(x2,x2)); s12=xfp_add(s12,x2); s22=xfp_add(s22,1.0);
        r0=xfp_add(r0,xfp_mul(x1,y)); r1=xfp_add(r1,xfp_mul(x2,y)); r2=xfp_add(r2,y); }
    double A[3][4]={{xfp_add(s00,1e-9),s01,s02,r0},{s01,xfp_add(s11,1e-9),s12,r1},{s02,s12,xfp_add(s22,1e-9),r2}};
    xeno_solve3(A);
    float a=(float)xfp_div(A[0][3],A[0][0]), b=(float)xfp_div(A[1][3],A[1][1]), c=(float)xfp_div(A[2][3],A[2][2]);
    memcpy(out,&a,4); memcpy(out+4,&b,4); memcpy(out+8,&c,4); memcpy(out+12,&x[0],4); memcpy(out+16,&x[1],4);
    size_t rn=n-2, pn=(rn+7)&~7ULL; uint8_t *ln[4]={wk,wk+pn,wk+2*pn,wk+3*pn}, *sc=wk+4*pn;
    for(size_t i=2;i<n;i++){ float pred=xeno_canon_pred(fmaf(a,x[i-1],fmaf(b,x[i-2],c))); uint32_t zz=xeno_zigzag32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_to_u32(x[i]))-(uint32_t)xeno_phi_f32(xeno_f32_to_u32(pred)))); size_t id=i-2; ln[0][id]=zz&0xFF; ln[1][id]=(zz>>8)&0xFF; ln[2][id]=(zz>>16)&0xFF; ln[3][id]=(zz>>24)&0xFF; }
    for(size_t id=rn;id<pn;id++) for(int p=0;p<4;p++) ln[p][id]=0;
    size_t pos=36; for(int p=0;p<4;p++){ size_t s=xeno_tans10_comp(ln[p],pn,out+pos,sc); uint32_t sl=(uint32_t)s; memcpy(out+20+4*p,&sl,4); pos+=s; }
    memset(out+pos,0,16); return pos;
}
static inline int xeno_dec_m5_b(const uint8_t *in, size_t plen, size_t n, float *xo, uint8_t *wk) {
    if(!in || !xo || n<2 || plen<36) return 0;
    float a,b,c; memcpy(&a,in,4); memcpy(&b,in+4,4); memcpy(&c,in+8,4); memcpy(&xo[0],in+12,4); memcpy(&xo[1],in+16,4);
    size_t rn=n-2, pn=(rn+7)&~7ULL; uint8_t *ln[4]={wk,wk+pn,wk+2*pn,wk+3*pn};
    size_t pos=36; for(int p=0;p<4;p++){ uint32_t sl; memcpy(&sl,in+20+4*p,4); if(pos>plen || sl>plen-pos) return 0; xeno_tans10_decomp_b(in+pos,sl,pn,ln[p]); pos+=sl; }
    for(size_t i=2;i<n;i++){ float pred=xeno_canon_pred(fmaf(a,xo[i-1],fmaf(b,xo[i-2],c))); size_t id=i-2; uint32_t zz=(uint32_t)ln[0][id]|((uint32_t)ln[1][id]<<8)|((uint32_t)ln[2][id]<<16)|((uint32_t)ln[3][id]<<24); xo[i]=xeno_u32_to_f32(xeno_inv_phi_f32((int32_t)((uint32_t)xeno_phi_f32(xeno_f32_to_u32(pred))+(uint32_t)xeno_unzigzag32(zz)))); }
    return 1;
}
static inline void xeno_dec_m5(const uint8_t *in, size_t n, float *xo, uint8_t *wk) { (void)xeno_dec_m5_b(in, SIZE_MAX, n, xo, wk); }
static inline uint32_t xeno_detect_w(const uint8_t *img, size_t N) {
    if(N%3!=0||N<192) return 0;
    size_t np=N/3; static const uint32_t cw[]={32,48,64,96,128,160,192,256,320,384,512,640,768,1024};
    uint32_t bw=0; double bs=1e18;
    for(size_t ci=0;ci<14;ci++){ uint32_t W=cw[ci]; if(np%W!=0||np/W<8) continue; size_t H=np/W,my=H>32?32:H; uint64_t dv=0,cnt=0; for(size_t y=1;y<my;y++) for(size_t x=0;x<W;x++){ dv+=abs((int)img[3*(y*W+x)+1]-(int)img[3*((y-1)*W+x)+1]); cnt++; } double sc=(double)dv/cnt; if(sc<bs){bs=sc;bw=W;} }
    return (bs<25.0)?bw:0;
}
static inline size_t xeno_enc_m3(const uint8_t *img, uint32_t W, uint32_t H, uint8_t *out, uint8_t *wk) {
    size_t np=(size_t)W*H, pn=(np+7)&~7ULL; uint8_t *ch[3]={wk,wk+pn,wk+2*pn}, *res[3]={wk+3*pn,wk+4*pn,wk+5*pn}, *sc=wk+6*pn;
    for(size_t i=0;i<np;i++){ uint8_t R=img[3*i],G=img[3*i+1],B=img[3*i+2]; ch[0][i]=G; ch[1][i]=(uint8_t)(R-G); ch[2][i]=(uint8_t)(B-G); }
    for(int c=0;c<3;c++){ const uint8_t *p=ch[c]; uint8_t *r=res[c]; for(uint32_t y=0;y<H;y++) for(uint32_t x=0;x<W;x++){ uint8_t a=x>0?p[y*W+x-1]:0,b=y>0?p[(y-1)*W+x]:0,d=(x>0&&y>0)?p[(y-1)*W+x-1]:0; uint8_t pd=(d>=(a>b?a:b))?(a<b?a:b):((d<=(a<b?a:b))?(a>b?a:b):(uint8_t)((int)a+(int)b-(int)d)); r[y*W+x]=(uint8_t)(p[y*W+x]-pd); } for(size_t idx=np;idx<pn;idx++) r[idx]=0; }
    memcpy(out,&W,4); memcpy(out+4,&H,4); size_t pos=20; for(int c=0;c<3;c++){ size_t s=xeno_tans10_comp(res[c],pn,out+pos,sc); uint32_t sl=(uint32_t)s; memcpy(out+8+4*c,&sl,4); pos+=s; } memset(out+pos,0,16); return pos;
}
static inline int xeno_dec_m3_b(const uint8_t *in, size_t plen, size_t cap, uint8_t *img, uint8_t *wk) {
    if(!in || !img || plen<20) return 0;
    uint32_t W,H; memcpy(&W,in,4); memcpy(&H,in+4,4); size_t np=(size_t)W*H;
    // W and H come from the payload: require a non-overflowing product whose
    // RGB output fits the size the header declared.
    if(W==0 || H==0 || np/W!=H || np>SIZE_MAX/3 || np*3>cap) return 0;
    size_t pn=(np+7)&~7ULL;
    uint8_t *ch[3]={wk,wk+pn,wk+2*pn}, *res[3]={wk+3*pn,wk+4*pn,wk+5*pn}; size_t pos=20;
    for(int c=0;c<3;c++){ uint32_t cl; memcpy(&cl,in+8+4*c,4); if(pos>plen || cl>plen-pos) return 0; xeno_tans10_decomp_b(in+pos,cl,pn,res[c]); pos+=cl; uint8_t *p=ch[c]; const uint8_t *r=res[c]; for(uint32_t y=0;y<H;y++) for(uint32_t x=0;x<W;x++){ uint8_t a=x>0?p[y*W+x-1]:0,b=y>0?p[(y-1)*W+x]:0,d=(x>0&&y>0)?p[(y-1)*W+x-1]:0; uint8_t pd=(d>=(a>b?a:b))?(a<b?a:b):((d<=(a<b?a:b))?(a>b?a:b):(uint8_t)((int)a+(int)b-(int)d)); p[y*W+x]=(uint8_t)(pd+r[y*W+x]); } }
    for(size_t i=0;i<np;i++){ uint8_t G=ch[0][i]; img[3*i]=(uint8_t)(G+ch[1][i]); img[3*i+1]=G; img[3*i+2]=(uint8_t)(G+ch[2][i]); }
    return 1;
}
static inline void xeno_dec_m3(const uint8_t *in, uint8_t *img, uint8_t *wk) { (void)xeno_dec_m3_b(in, SIZE_MAX, SIZE_MAX, img, wk); }
static inline size_t xeno_compress_auto(const uint8_t *in, size_t N, uint8_t *out, uint8_t *mode_used) {
    uint32_t cnt[256]={0}; size_t asc=0; for(size_t i=0;i<N;i++){ uint8_t b=in[i]; cnt[b]++; if((b>=32&&b<=126)||b=='\n'||b=='\r'||b=='\t') asc++; }
    int K=0; for(int s=0;s<256;s++) if(cnt[s]>0) K++; double H0=0; for(int s=0;s<256;s++) if(cnt[s]>0){ double p=(double)cnt[s]/N; H0-=p*log2(p); }
    uint8_t *cand=malloc(N*2+4096), *wk=malloc(N*6+65536); size_t bsz=N; uint8_t bm=0;
    if(!cand || !wk){ free(cand); free(wk); return 0; }
    if(K<=16){ size_t s=xeno_enc_m1(in,N,cand); if(s>0&&s<bsz){bsz=s;bm=1;memcpy(out+13,cand,s);} }
    else if((double)asc/N>0.85){ size_t s=xeno_enc_m4(in,N,cand); if(s>0&&s<bsz){bsz=s;bm=4;memcpy(out+13,cand,s);} }
    else {
        uint32_t W=xeno_detect_w(in,N); if(W>0){ size_t s=xeno_enc_m3(in,W,(uint32_t)((N/3)/W),cand,wk); if(s>0&&s<bsz){bsz=s;bm=3;memcpy(out+13,cand,s);} }
        if(N>=32 && N%4==0 && bm==0){ size_t n4=N/4, pr=n4>512?512:n4; const float *xf=(const float*)in; const int32_t *xi=(const int32_t*)in; double fok=0,fsm=0,ism=0;
            for(size_t i=1;i<pr;i++){ float v0=xf[i-1],v1=xf[i]; if(isfinite(v0)&&isfinite(v1)&&fabsf(v1)>1e-12f&&fabsf(v1)<1e12f) fok++; fsm+=fabsf(v1-v0); ism+=fabs((double)xi[i]-(double)xi[i-1]); }
            if(fok>0.9*(pr-1)&&fsm<1e6*pr&&ism>1e5*pr){ size_t s=xeno_enc_m5(xf,n4,cand,wk); if(s<bsz){bsz=s;bm=5;memcpy(out+13,cand,s);} }
            else { size_t s=xeno_enc_m2(xi,n4,cand,wk); if(s<bsz){bsz=s;bm=2;memcpy(out+13,cand,s);} }
        }
        if(bm==0 && H0<7.90){ size_t s=xeno_enc_m4(in,N,cand); if(s>0&&s<bsz){bsz=s;bm=4;memcpy(out+13,cand,s);} }
    }
    if(bm==0){ memcpy(out+13,in,N); bsz=N; }
    out[0]='X'; out[1]='N'; out[2]='2'; out[3]='7'; out[4]=bm|0x80; /* bit7: header etendu, taille u64 (fiche la limite 4 GiB du format initial) */
    uint64_t n64=(uint64_t)N; memcpy(out+5,&n64,8); *mode_used=bm;
    free(cand); free(wk); return 13+bsz;
}
static inline size_t xeno_decompress_auto(const uint8_t *in, size_t clen, uint8_t *out) {
    if(!in || !out || clen<9||in[0]!='X'||in[1]!='N'||in[2]!='2'||in[3]!='7') return 0;
    uint8_t mb=in[4]&0x7F; int ext=in[4]&0x80; uint64_t on=0;
    if(ext){ if(clen<13) return 0; memcpy(&on,in+5,8); } else { uint32_t o32; memcpy(&o32,in+5,4); on=o32; }
    if(mb>5) return 0;
    size_t hsz=ext?13:9; const uint8_t *pl=in+hsz; size_t pln=clen-hsz;
    // The declared size is untrusted: reject it before it can overflow the
    // workspace size, over-read the payload (raw mode), or mis-size the
    // 4-lane modes. Per-mode decoders re-check their own payload lengths.
    if(on>(uint64_t)((SIZE_MAX-65536)/6)) return 0;
    if(mb==0 && on>pln) return 0;
    if((mb==2||mb==5) && (on&3)) return 0;
    // The workspace is only needed by the modes that take it, and each one
    // needs exactly its lane buffers: modes 2/5 keep 4 lanes of n/4 bytes
    // (~on), mode 3 keeps 6 channel/residual planes of ~on/3 pixels (~2*on).
    uint8_t *wk = NULL;
    if (mb == 2 || mb == 5) {
        wk = malloc((size_t)on + 65536);
        if (!wk) return 0;
    } else if (mb == 3) {
        wk = malloc((size_t)on * 2 + 65536);
        if (!wk) return 0;
    }
    int ok = 1;
    if(mb==0) memcpy(out,pl,on); else if(mb==1) xeno_dec_m1(pl,pln,on,out); else if(mb==2) ok=xeno_dec_m2_b(pl,pln,on/4,(int32_t*)out,wk);
    else if(mb==3) ok=xeno_dec_m3_b(pl,pln,(size_t)on,out,wk); else if(mb==4) ok=xeno_dec_m4_b(pl,pln,(size_t)on,out); else ok=xeno_dec_m5_b(pl,pln,on/4,(float*)out,wk);
    free(wk); return ok?(size_t)on:0;
}

// --- 6. Mode 6b: XENO-SIMD v7 (AVX2 vpshufb / ARM64 NEON vqtbl1q_u8 Top-15 + XENO-GEMV v7) ---
#define XENO_V7_BLK 16384
typedef struct { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) XenoV7Hdr;
typedef struct { uint16_t idx; uint8_t exp_val; } __attribute__((packed)) XenoV7Exc;

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
typedef __m256i xeno_v7_lut_vec_t;

static inline size_t xeno_v7_enc_blk(const uint16_t *restrict w, uint8_t *restrict out, const uint8_t lut16[16], const xeno_v7_lut_vec_t vl[15]) {
    XenoV7Hdr *hdr=(XenoV7Hdr*)out; memcpy(hdr->lut16,lut16,16);
    uint8_t *nib=out+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2); XenoV7Exc *exc=(XenoV7Exc*)(sm+XENO_V7_BLK); uint32_t ne=0;
    const __m256i mff=_mm256_set1_epi16(0x00FF),m80=_mm256_set1_epi16(0x0080),m7f=_mm256_set1_epi16(0x007F),v15=_mm256_set1_epi8(15);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        __m256i w0=_mm256_loadu_si256((const __m256i*)(w+i)), w1=_mm256_loadu_si256((const __m256i*)(w+i+16));
        __m256i exp32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(_mm256_srli_epi16(w0,7),mff),_mm256_and_si256(_mm256_srli_epi16(w1,7),mff)),0xD8);
        __m256i sm32=_mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w0,8),m80),_mm256_and_si256(w0,m7f)),_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(w1,8),m80),_mm256_and_si256(w1,m7f))),0xD8);
        _mm256_storeu_si256((__m256i*)(sm+i),sm32);
        __m256i mt=_mm256_setzero_si256(), ac=_mm256_setzero_si256();
        #pragma GCC unroll 15
        for(int k=0;k<15;k++){ __m256i eq=_mm256_cmpeq_epi8(exp32,vl[k]); mt=_mm256_or_si256(mt,eq); ac=_mm256_or_si256(ac,_mm256_and_si256(eq,_mm256_set1_epi8((char)k))); }
        __m256i cd=_mm256_or_si256(ac,_mm256_andnot_si256(mt,v15)); uint32_t em=(uint32_t)(~_mm256_movemask_epi8(mt));
        if(__builtin_expect(em!=0,0)){ uint8_t te[32]; _mm256_storeu_si256((__m256i*)te,exp32); while(em){ int b=__builtin_ctz(em); exc[ne].idx=(uint16_t)(i+b); exc[ne].exp_val=te[b]; ne++; em&=em-1; } }
        _mm_storeu_si128((__m128i*)(nib+(i>>1)), _mm_or_si128(_mm256_castsi256_si128(cd), _mm_slli_epi16(_mm256_extracti128_si256(cd,1),4)));
    }
    hdr->n_exc=ne; hdr->exc_off=(uint32_t)(sizeof(XenoV7Hdr)+(XENO_V7_BLK/2)+XENO_V7_BLK); hdr->total_bytes=hdr->exc_off+ne*(uint32_t)sizeof(XenoV7Exc); return hdr->total_bytes;
}

static inline void xeno_v7_dec_blk(const uint8_t *restrict in, uint16_t *restrict wo) {
    const XenoV7Hdr *hdr=(const XenoV7Hdr*)in; const uint8_t *nib=in+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2);
    __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)hdr->lut16));
    const __m128i m0f=_mm_set1_epi8(0x0F); const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        __m128i nb=_mm_loadu_si128((const __m128i*)(nib+(i>>1)));
        __m256i exp32=_mm256_shuffle_epi8(lut,_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb,4),m0f),_mm_and_si128(nb,m0f)));
        __m256i sm32=_mm256_loadu_si256((const __m256i*)(sm+i));
        __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32,1));
        __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32,1));
        _mm256_storeu_si256((__m256i*)(wo+i), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f))));
        _mm256_storeu_si256((__m256i*)(wo+i+16), _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_and_si256(sh,m7f))));
    }
    if(__builtin_expect(hdr->n_exc>0,0)){ const XenoV7Exc *exc=(const XenoV7Exc*)(in+hdr->exc_off); for(uint32_t k=0;k<hdr->n_exc;k++){ uint16_t id=exc[k].idx,s=sm[id]; wo[id]=(uint16_t)(((s&0x80)<<8)|((uint16_t)exc[k].exp_val<<7)|(s&0x7F)); } }
}

static inline void xeno_v7_gemv_blk(const uint8_t *restrict in, const float *restrict x, uint32_t cols, float *restrict yr) {
    const XenoV7Hdr *hdr=(const XenoV7Hdr*)in; const uint8_t *nib=in+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2);
    __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)hdr->lut16));
    const __m128i m0f=_mm_set1_epi8(0x0F); const __m256i m80=_mm256_set1_epi16(0x0080), m7f=_mm256_set1_epi16(0x007F);
    uint32_t rows=XENO_V7_BLK/cols;
    for(uint32_t r=0;r<rows;r++){
        uint32_t base=r*cols; __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps(),a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
        for(uint32_t c=0;c<cols;c+=32){
            uint32_t i=base+c; __m128i nb=_mm_loadu_si128((const __m128i*)(nib+(i>>1)));
            __m256i exp32=_mm256_shuffle_epi8(lut,_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(nb,4),m0f),_mm_and_si128(nb,m0f)));
            __m256i sm32=_mm256_loadu_si256((const __m256i*)(sm+i));
            __m256i el=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), eh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32,1));
            __m256i sl=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32)), sh=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32,1));
            __m256i wl=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sl,m80),8),_mm256_or_si256(_mm256_slli_epi16(el,7),_mm256_and_si256(sl,m7f)));
            __m256i wh=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sh,m80),8),_mm256_or_si256(_mm256_slli_epi16(eh,7),_mm256_and_si256(sh,m7f)));
            a0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wl)),16)),_mm256_loadu_ps(x+c),a0);
            a1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wl,1)),16)),_mm256_loadu_ps(x+c+8),a1);
            a2=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wh)),16)),_mm256_loadu_ps(x+c+16),a2);
            a3=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wh,1)),16)),_mm256_loadu_ps(x+c+24),a3);
        }
        yr[r]=xeno_hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
    }
    if(__builtin_expect(hdr->n_exc>0,0)){ const XenoV7Exc *exc=(const XenoV7Exc*)(in+hdr->exc_off); for(uint32_t k=0;k<hdr->n_exc;k++){ uint16_t id=exc[k].idx,s=sm[id]; uint32_t r=id/cols,c=id%cols; uint16_t wd=(uint16_t)(((s&0x80)<<8)|((uint16_t)hdr->lut16[15]<<7)|(s&0x7F)), wt=(uint16_t)(((s&0x80)<<8)|((uint16_t)exc[k].exp_val<<7)|(s&0x7F)); yr[r]+=(xeno_bf16_to_f32(wt)-xeno_bf16_to_f32(wd))*x[c]; } }
}

#elif defined(__aarch64__) || defined(__ARM_NEON)
typedef uint8_t xeno_v7_lut_vec_t;

static inline size_t xeno_v7_enc_blk(const uint16_t *restrict w, uint8_t *restrict out, const uint8_t lut16[16], const xeno_v7_lut_vec_t vl[15]) {
    (void)vl;
    XenoV7Hdr *hdr=(XenoV7Hdr*)out; memcpy(hdr->lut16,lut16,16);
    uint8_t *nib=out+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2); XenoV7Exc *exc=(XenoV7Exc*)(sm+XENO_V7_BLK); uint32_t ne=0;
    uint8_t lut_inv[256]; memset(lut_inv, 15, sizeof(lut_inv));
    for(int k=14;k>=0;k--) lut_inv[lut16[k]] = (uint8_t)k;
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        uint8_t codes[32];
        for(uint32_t j=0;j<32;j++){
            uint16_t v = w[i+j];
            uint8_t e = (uint8_t)((v >> 7) & 0xFFu);
            sm[i+j] = (uint8_t)(((v >> 8) & 0x80u) | (v & 0x7Fu));
            uint8_t c = lut_inv[e];
            codes[j] = c;
            if(__builtin_expect(c==15,0)){ exc[ne].idx=(uint16_t)(i+j); exc[ne].exp_val=e; ne++; }
        }
        uint8x16_t lo = vld1q_u8(codes), hi = vld1q_u8(codes+16);
        vst1q_u8(nib+(i>>1), vorrq_u8(lo, vshlq_n_u8(hi, 4)));
    }
    hdr->n_exc=ne; hdr->exc_off=(uint32_t)(sizeof(XenoV7Hdr)+(XENO_V7_BLK/2)+XENO_V7_BLK); hdr->total_bytes=hdr->exc_off+ne*(uint32_t)sizeof(XenoV7Exc); return hdr->total_bytes;
}

static inline void xeno_v7_dec_blk(const uint8_t *restrict in, uint16_t *restrict wo) {
    const XenoV7Hdr *hdr=(const XenoV7Hdr*)in; const uint8_t *nib=in+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2);
    const uint8x16_t lut = vld1q_u8(hdr->lut16);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint16x8_t m80 = vdupq_n_u16(0x0080u), m7f = vdupq_n_u16(0x007Fu);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        uint8x16_t nb = vld1q_u8(nib+(i>>1));
        uint8x16_t e0 = vqtbl1q_u8(lut, vandq_u8(nb, m0f));
        uint8x16_t e1 = vqtbl1q_u8(lut, vshrq_n_u8(nb, 4));
        uint8x16_t s0 = vld1q_u8(sm+i);
        uint8x16_t s1 = vld1q_u8(sm+i+16);
        uint16x8_t e0l = vmovl_u8(vget_low_u8(e0)),  e0h = vmovl_high_u8(e0);
        uint16x8_t e1l = vmovl_u8(vget_low_u8(e1)),  e1h = vmovl_high_u8(e1);
        uint16x8_t s0l = vmovl_u8(vget_low_u8(s0)),  s0h = vmovl_high_u8(s0);
        uint16x8_t s1l = vmovl_u8(vget_low_u8(s1)),  s1h = vmovl_high_u8(s1);
        vst1q_u16(wo+i,    vorrq_u16(vshlq_n_u16(vandq_u16(s0l,m80),8), vorrq_u16(vshlq_n_u16(e0l,7), vandq_u16(s0l,m7f))));
        vst1q_u16(wo+i+8,  vorrq_u16(vshlq_n_u16(vandq_u16(s0h,m80),8), vorrq_u16(vshlq_n_u16(e0h,7), vandq_u16(s0h,m7f))));
        vst1q_u16(wo+i+16, vorrq_u16(vshlq_n_u16(vandq_u16(s1l,m80),8), vorrq_u16(vshlq_n_u16(e1l,7), vandq_u16(s1l,m7f))));
        vst1q_u16(wo+i+24, vorrq_u16(vshlq_n_u16(vandq_u16(s1h,m80),8), vorrq_u16(vshlq_n_u16(e1h,7), vandq_u16(s1h,m7f))));
    }
    if(__builtin_expect(hdr->n_exc>0,0)){ const XenoV7Exc *exc=(const XenoV7Exc*)(in+hdr->exc_off); for(uint32_t k=0;k<hdr->n_exc;k++){ uint16_t id=exc[k].idx,s=sm[id]; wo[id]=(uint16_t)(((s&0x80)<<8)|((uint16_t)exc[k].exp_val<<7)|(s&0x7F)); } }
}

static inline void xeno_v7_gemv_blk(const uint8_t *restrict in, const float *restrict x, uint32_t cols, float *restrict yr) {
    const XenoV7Hdr *hdr=(const XenoV7Hdr*)in; const uint8_t *nib=in+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2);
    const uint8x16_t lut = vld1q_u8(hdr->lut16);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint16x8_t m80 = vdupq_n_u16(0x0080u), m7f = vdupq_n_u16(0x007Fu);
    uint32_t rows=XENO_V7_BLK/cols;
    for(uint32_t r=0;r<rows;r++){
        uint32_t base=r*cols;
        float32x4_t a0=vdupq_n_f32(0), a1=vdupq_n_f32(0), a2=vdupq_n_f32(0), a3=vdupq_n_f32(0);
        for(uint32_t c=0;c<cols;c+=32){
            uint32_t i=base+c;
            uint8x16_t nb = vld1q_u8(nib+(i>>1));
            uint8x16_t e0 = vqtbl1q_u8(lut, vandq_u8(nb, m0f));
            uint8x16_t e1 = vqtbl1q_u8(lut, vshrq_n_u8(nb, 4));
            uint8x16_t s0 = vld1q_u8(sm+i), s1 = vld1q_u8(sm+i+16);
            uint16x8_t w0l = vorrq_u16(vshlq_n_u16(vandq_u16(vmovl_u8(vget_low_u8(s0)),m80),8),  vorrq_u16(vshlq_n_u16(vmovl_u8(vget_low_u8(e0)),7),  vandq_u16(vmovl_u8(vget_low_u8(s0)),m7f)));
            uint16x8_t w0h = vorrq_u16(vshlq_n_u16(vandq_u16(vmovl_high_u8(s0),m80),8),           vorrq_u16(vshlq_n_u16(vmovl_high_u8(e0),7),           vandq_u16(vmovl_high_u8(s0),m7f)));
            uint16x8_t w1l = vorrq_u16(vshlq_n_u16(vandq_u16(vmovl_u8(vget_low_u8(s1)),m80),8),  vorrq_u16(vshlq_n_u16(vmovl_u8(vget_low_u8(e1)),7),  vandq_u16(vmovl_u8(vget_low_u8(s1)),m7f)));
            uint16x8_t w1h = vorrq_u16(vshlq_n_u16(vandq_u16(vmovl_high_u8(s1),m80),8),           vorrq_u16(vshlq_n_u16(vmovl_high_u8(e1),7),           vandq_u16(vmovl_high_u8(s1),m7f)));
            a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(w0l)),16)), vld1q_f32(x+c));
            a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(w0l),16)),          vld1q_f32(x+c+4));
            a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(w0h)),16)), vld1q_f32(x+c+8));
            a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(w0h),16)),          vld1q_f32(x+c+12));
            a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(w1l)),16)), vld1q_f32(x+c+16));
            a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(w1l),16)),          vld1q_f32(x+c+20));
            a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(w1h)),16)), vld1q_f32(x+c+24));
            a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(w1h),16)),          vld1q_f32(x+c+28));
        }
        yr[r]=vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));
    }
    if(__builtin_expect(hdr->n_exc>0,0)){ const XenoV7Exc *exc=(const XenoV7Exc*)(in+hdr->exc_off); for(uint32_t k=0;k<hdr->n_exc;k++){ uint16_t id=exc[k].idx,s=sm[id]; uint32_t r=id/cols,c=id%cols; uint16_t wd=(uint16_t)(((s&0x80)<<8)|((uint16_t)hdr->lut16[15]<<7)|(s&0x7F)), wt=(uint16_t)(((s&0x80)<<8)|((uint16_t)exc[k].exp_val<<7)|(s&0x7F)); yr[r]+=(xeno_bf16_to_f32(wt)-xeno_bf16_to_f32(wd))*x[c]; } }
}

#else
typedef uint8_t xeno_v7_lut_vec_t;

static inline size_t xeno_v7_enc_blk(const uint16_t *restrict w, uint8_t *restrict out, const uint8_t lut16[16], const xeno_v7_lut_vec_t vl[15]) {
    (void)vl;
    XenoV7Hdr *hdr=(XenoV7Hdr*)out; memcpy(hdr->lut16,lut16,16);
    uint8_t *nib=out+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2); XenoV7Exc *exc=(XenoV7Exc*)(sm+XENO_V7_BLK); uint32_t ne=0;
    uint8_t lut_inv[256]; memset(lut_inv, 15, sizeof(lut_inv));
    for(int k=14;k>=0;k--) lut_inv[lut16[k]] = (uint8_t)k;
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        for(uint32_t j=0;j<16;j++){
            uint16_t v0=w[i+j], v1=w[i+16+j];
            uint8_t e0=(uint8_t)((v0>>7)&0xFFu), e1=(uint8_t)((v1>>7)&0xFFu);
            sm[i+j]=(uint8_t)(((v0>>8)&0x80u)|(v0&0x7Fu));
            sm[i+16+j]=(uint8_t)(((v1>>8)&0x80u)|(v1&0x7Fu));
            uint8_t c0=lut_inv[e0], c1=lut_inv[e1];
            nib[(i>>1)+j]=(uint8_t)(c0 | (c1<<4));
            if(c0==15){ exc[ne].idx=(uint16_t)(i+j); exc[ne].exp_val=e0; ne++; }
            if(c1==15){ exc[ne].idx=(uint16_t)(i+16+j); exc[ne].exp_val=e1; ne++; }
        }
    }
    hdr->n_exc=ne; hdr->exc_off=(uint32_t)(sizeof(XenoV7Hdr)+(XENO_V7_BLK/2)+XENO_V7_BLK); hdr->total_bytes=hdr->exc_off+ne*(uint32_t)sizeof(XenoV7Exc); return hdr->total_bytes;
}

static inline void xeno_v7_dec_blk(const uint8_t *restrict in, uint16_t *restrict wo) {
    const XenoV7Hdr *hdr=(const XenoV7Hdr*)in; const uint8_t *nib=in+sizeof(XenoV7Hdr), *sm=nib+(XENO_V7_BLK/2);
    for(uint32_t i=0;i<XENO_V7_BLK;i+=32){
        for(uint32_t j=0;j<16;j++){
            uint8_t nb=nib[(i>>1)+j];
            uint16_t s0=sm[i+j], s1=sm[i+16+j];
            wo[i+j]=(uint16_t)(((s0&0x80u)<<8)|((uint16_t)hdr->lut16[nb&0x0Fu]<<7)|(s0&0x7Fu));
            wo[i+16+j]=(uint16_t)(((s1&0x80u)<<8)|((uint16_t)hdr->lut16[nb>>4]<<7)|(s1&0x7Fu));
        }
    }
    if(__builtin_expect(hdr->n_exc>0,0)){ const XenoV7Exc *exc=(const XenoV7Exc*)(in+hdr->exc_off); for(uint32_t k=0;k<hdr->n_exc;k++){ uint16_t id=exc[k].idx,s=sm[id]; wo[id]=(uint16_t)(((s&0x80)<<8)|((uint16_t)exc[k].exp_val<<7)|(s&0x7F)); } }
}

static inline void xeno_v7_gemv_blk(const uint8_t *restrict in, const float *restrict x, uint32_t cols, float *restrict yr) {
    uint16_t tmp[XENO_V7_BLK]; xeno_v7_dec_blk(in, tmp);
    uint32_t rows=XENO_V7_BLK/cols;
    for(uint32_t r=0;r<rows;r++){
        float acc=0.0f; uint32_t base=r*cols;
        for(uint32_t c=0;c<cols;c++) acc+=xeno_bf16_to_f32(tmp[base+c])*x[c];
        yr[r]=acc;
    }
}
#endif
#endif
