// sha256mini.h — SHA-256 compact (FIPS 180-4), zéro dépendance. Usage :
//   sha256_ctx c; sha256_init(&c); sha256_update(&c, data, len); sha256_final(&c, out20? out32);
#ifndef SHA256MINI_H
#define SHA256MINI_H
#include <stdint.h>
#include <string.h>

typedef struct { uint32_t h[8]; uint64_t n; uint8_t buf[64]; size_t bl; } sha256_ctx;
static const uint32_t sha_k[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define SHR(x,n) ((x)>>(n))
#define ROTR(x,n) (((x)>>(n))|((x)<<(32-(n))))
static void sha256_compress(sha256_ctx *c, const uint8_t *p) {
    uint32_t w[64], a,b,cc,d,e,f,g,h,t1,t2;
    for (int i = 0; i < 16; i++) w[i] = ((uint32_t)p[i*4]<<24)|((uint32_t)p[i*4+1]<<16)|((uint32_t)p[i*4+2]<<8)|p[i*4+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROTR(w[i-15],7)^ROTR(w[i-15],18)^(SHR(w[i-15],3));
        uint32_t s1 = ROTR(w[i-2],17)^ROTR(w[i-2],19)^(SHR(w[i-2],10));
        w[i] = w[i-16]+s0+w[i-7]+s1;
    }
    a=c->h[0];b=c->h[1];cc=c->h[2];d=c->h[3];e=c->h[4];f=c->h[5];g=c->h[6];h=c->h[7];
    for (int i = 0; i < 64; i++) {
        t1 = h + (ROTR(e,6)^ROTR(e,11)^ROTR(e,25)) + ((e&f)^(~e&g)) + sha_k[i] + w[i];
        t2 = (ROTR(a,2)^ROTR(a,13)^ROTR(a,22)) + ((a&b)^(a&cc)^(b&cc));
        h=g;g=f;f=e;e=d+t1;d=cc;cc=b;b=a;a=t1+t2;
    }
    c->h[0]+=a;c->h[1]+=b;c->h[2]+=cc;c->h[3]+=d;c->h[4]+=e;c->h[5]+=f;c->h[6]+=g;c->h[7]+=h;
}
static void sha256_init(sha256_ctx *c) {
    static const uint32_t H0[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    memcpy(c->h,H0,32); c->n=0; c->bl=0;
}
static void sha256_update(sha256_ctx *c, const void *data, size_t len) {
    const uint8_t *p = data; c->n += len;
    while (len) {
        size_t take = 64 - c->bl; if (take > len) take = len;
        memcpy(c->buf + c->bl, p, take); c->bl += take; p += take; len -= take;
        if (c->bl == 64) { sha256_compress(c, c->buf); c->bl = 0; }
    }
}
static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
    uint64_t bits = c->n*8; uint8_t pad = 0x80;
    sha256_update(c, &pad, 1); pad = 0;
    while (c->bl != 56) sha256_update(c, &pad, 1);
    uint8_t lenb[8]; for (int i = 0; i < 8; i++) lenb[i] = (uint8_t)(bits >> (56 - i*8));
    // update ajouterait n — écrire directement dans buf
    memcpy(c->buf + 56, lenb, 8); sha256_compress(c, c->buf); c->bl = 0;
    for (int i = 0; i < 8; i++) { out[i*4] = (uint8_t)(c->h[i]>>24); out[i*4+1] = (uint8_t)(c->h[i]>>16); out[i*4+2] = (uint8_t)(c->h[i]>>8); out[i*4+3] = (uint8_t)c->h[i]; }
}
static void sha256_hex(const uint8_t d[32], char hex[65]) {
    static const char *hx = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { hex[i*2] = hx[d[i]>>4]; hex[i*2+1] = hx[d[i]&15]; }
    hex[64] = 0;
}
#endif
