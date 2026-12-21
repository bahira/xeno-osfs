// xenofs_pack.c v2 — empaquette un fichier au format XENO-OS (lu par libxenofs.so)
//
// Modes (auto par défaut) :
//   v7   -> conteneur "XNF2" : plan u16 découpé en blocs 16384 mots, AVX2 vpshufb
//           top-15 exponents + exceptions. Ratio ~75% sur poids BF16. Détection
//           d'alignement : essaye shift 0/1 et garde le meilleur (GGUF mal aligné, dumps).
//   gen  -> conteneur "XN2G" : fichier découpé en chunks de 2 MiB, chacun compressé
//           en flux XN27 auto-routé (modes 0-5). Sert tout fichier (GGUF f16/f32, etc.)
//
// Fix v2 : buffer d'encodage dimensionné au pire cas (heap-buffer-overflow ASAN
// signalé sur données incompressibles : jusqu'à 16383 exceptions * 3 o par bloc).
//
// Build : gcc -O3 -march=native -mavx2 xenofs_pack.c -o xenofs_pack
// Usage : ./xenofs_pack modele.bf16 modele.bf16.xeno          (auto)
//         ./xenofs_pack model.gguf model.gguf.xeno -g         (générique forcé)
//         ./xenofs_pack weights.u16 weights.u16.xeno -v7      (v7 forcé)
//         puis : rm modele.bf16   ->   LD_PRELOAD=osfs/libxenofs.so toute-app lit modele.bf16
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif
#include "../core/xeno_core.h"

#define V7_BLK 16384
typedef struct { uint8_t lut16[16]; uint32_t n_exc, exc_off, total_bytes; } __attribute__((packed)) V7H;
typedef struct { uint16_t idx; uint8_t ev; } __attribute__((packed)) V7E;

// pire cas bloc : entete + nibbles + mantisse + 16383 exceptions (3 o chacun)
#define V7_BLK_MAX (sizeof(V7H) + V7_BLK/2 + V7_BLK + 3UL*V7_BLK)

static uint64_t slurp(const char *p, uint8_t **buf) {
    FILE *fi = fopen(p, "rb"); if (!fi) { perror("open in"); exit(1); }
    fseek(fi, 0, SEEK_END); long long ls = ftell(fi); fseek(fi, 0, SEEK_SET);
    if (ls < 0) { fprintf(stderr, "taille illisible\n"); exit(1); }
    uint8_t *b = malloc(ls ? (size_t)ls : 1);
    if (!b) { fprintf(stderr, "out of memory\n"); fclose(fi); exit(1); }
    if (ls > 0 && fread(b, 1, (size_t)ls, fi) != (size_t)ls) { fprintf(stderr, "short read\n"); free(b); fclose(fi); exit(1); }
    fclose(fi); *buf = b; return (uint64_t)ls;
}

// couverture du LUT top-15 sur l'octet (w>>7) échantillonné uniformément sur tout le fichier
static double lut_cov2(const uint8_t *w, uint64_t nb, uint64_t shift, uint8_t lut[16]) {
    memset(lut, 0, 16);
    uint64_t n = (nb - shift) / 2; if (n < 4096) return 0.0;
    uint64_t step = (n > 524288) ? (n / 524288) : 1;
    uint32_t cnt[256] = {0};
    for (uint64_t i = 0; i < n; i += step) { uint16_t v; memcpy(&v, w + shift + 2*i, 2); cnt[(v >> 7) & 0xFF]++; }
    uint64_t tot = 0; for (int s = 0; s < 256; s++) tot += cnt[s];
    uint64_t cov = 0;
    for (int k = 0; k < 15; k++) { int b = 0; for (int s = 1; s < 256; s++) if (cnt[s] > cnt[b]) b = s; lut[k] = (uint8_t)b; cov += cnt[b]; cnt[b] = 0; }
    lut[15] = 0;
    return (double)cov / (double)tot;
}

static uint64_t pack_v7(const uint8_t *w, uint64_t nb, uint64_t shift, uint8_t *out_blocks, uint64_t *offs, uint8_t lut[16]) {
    xeno_v7_lut_vec_t vl[15];
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
    for (int k = 0; k < 15; k++) vl[k] = _mm256_set1_epi8((char)lut[k]);
#else
    for (int k = 0; k < 15; k++) vl[k] = lut[k];
#endif
    uint64_t nw = (nb - shift) / 2, nblk = (nw + V7_BLK - 1) / V7_BLK, cur = 0;
    uint16_t *blk = malloc(V7_BLK * 2);
    if (!blk) { fprintf(stderr, "out of memory\n"); exit(1); }
    for (uint64_t b = 0; b < nblk; b++) {
        offs[b] = cur;
        uint64_t have = nw - b * V7_BLK; if (have > V7_BLK) have = V7_BLK;
        memset(blk, 0, V7_BLK * 2); memcpy(blk, w + shift + b * V7_BLK * 2, have * 2);
        cur += xeno_v7_enc_blk(blk, out_blocks + cur, lut, vl);
    }
    free(blk);
    return cur;
}

int main(int argc, char **argv) {
    int force = 0; // 0=auto, 1=v7 forcé, 2=générique forcé
    const char *in = NULL, *outp = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-v7")) force = 1;
        else if (!strcmp(argv[i], "-g")) force = 2;
        else if (!in) in = argv[i];
        else if (!outp) outp = argv[i];
    }
    if (!in || !outp) { fprintf(stderr, "Usage: %s <in> <out.xeno> [-v7|-g]\n", argv[0]); return 1; }

    uint8_t *w; uint64_t nb = slurp(in, &w);
    FILE *fo = fopen(outp, "wb"); if (!fo) { perror("open out"); free(w); return 1; }

    if (force != 2 && nb >= (4u<<20)) {
        // candidat v7 : meilleur shift 0/1, couverture LUT >= 0.88
        uint8_t lut[16] = {0}, lut1[16] = {0};
        double c0 = ((nb % 2) == 0) ? lut_cov2(w, nb, 0, lut) : 0.0;
        // shift=1 seulement si la taille est impaire : XNF2 ne stocke pas d'octet de queue isolé,
        // (nb - shift) doit être pair (sinon le dernier octet serait perdu)
        double c1 = ((nb % 2) == 1) ? lut_cov2(w, nb, 1, lut1) : 0.0;
        uint8_t shift = 0; double cov = c0;
        if (c1 > c0) { shift = 1; cov = c1; memcpy(lut, lut1, 16); }
        if (cov >= 0.88 && (nb - shift) >= (4u<<20)) {
            uint64_t nw = (nb - shift) / 2, nblk = (nw + V7_BLK - 1) / V7_BLK;
            uint8_t *blocks = malloc((size_t)nblk * V7_BLK_MAX);
            uint64_t *offs = malloc((size_t)nblk * 8);
            if (!blocks || !offs) { fprintf(stderr, "out of memory\n"); free(blocks); free(offs); free(w); fclose(fo); return 1; }
            uint64_t tot = pack_v7(w, nb, shift, blocks, offs, lut);
            uint64_t base = 24 + nblk * 8 + 1; // offs absolus dans le fichier (semantique XNFS v1)
            for (uint64_t b = 0; b < nblk; b++) offs[b] += base;
            uint8_t hdr[24]; memcpy(hdr, "XNF2", 4); hdr[4] = 2; hdr[5] = shift;
            uint16_t flags = 0; memcpy(hdr + 6, &flags, 2);
            memcpy(hdr + 8, &nb, 8); memcpy(hdr + 16, &nblk, 8);
            uint8_t lead[1] = { shift ? w[0] : 0 };
            if (fwrite(hdr, 1, 24, fo) != 24 ||
                fwrite(offs, 8, (size_t)nblk, fo) != (size_t)nblk ||
                fwrite(lead, 1, 1, fo) != 1 ||
                fwrite(blocks, 1, (size_t)tot, fo) != (size_t)tot ||
                fclose(fo) != 0) {
                fprintf(stderr, "write failed\n");
                free(blocks); free(offs); free(w); return 1;
            }
            printf("%s : %llu o -> %llu o (%.2f%%) v7 shift=%u couv=%.1f%% -> %s\n",
                   in, (unsigned long long)nb, (unsigned long long)(24 + nblk * 8 + 1 + tot),
                   100.0 * (24 + nblk * 8 + 1 + tot) / nb, shift, cov * 100.0, outp);
            free(blocks); free(offs); free(w); return 0;
        }
    }
    if (force == 1) { fprintf(stderr, "v7 demandé mais fichier non candidat (couverture LUT/alignement)\n"); fclose(fo); free(w); return 1; }
    if (nb == 0) { fprintf(stderr, "fichier vide non supporté en XN2G\n"); fclose(fo); free(w); return 1; }

    // générique chunké XN2G : 2 MiB par chunk, XN27 auto par chunk
    const uint32_t chunk = 2u<<20;
    uint64_t nchk = (nb + chunk - 1) / chunk;
    uint8_t *cbuf = malloc((size_t)chunk * 2 + 65536);
    uint64_t *offs = malloc((size_t)nchk * 8);
    uint8_t **chunks = malloc((size_t)nchk * sizeof(void*));
    uint64_t *csz = malloc((size_t)nchk * 8);
    if (!cbuf || !offs || !chunks || !csz) {
        fprintf(stderr, "out of memory\n");
        free(w); free(cbuf); free(offs); free(chunks); free(csz); fclose(fo); return 1;
    }
    uint8_t hdr[20]; memcpy(hdr, "XN2G", 4); memcpy(hdr + 4, &nb, 8); memcpy(hdr + 12, &chunk, 4); memcpy(hdr + 16, &nchk, 4);
    if (fwrite(hdr, 1, 20, fo) != 20) {
        fprintf(stderr, "write failed\n");
        free(w); free(cbuf); free(offs); free(chunks); free(csz); fclose(fo); return 1;
    }
    uint64_t tab = 20; uint64_t cur = 20 + nchk * 8; // table offs @20, data après
    for (uint64_t c = 0; c < nchk; c++) offs[c] = 0; // deux passes (taille inconnue avant comp)
    // passe 1 : compresser et accumuler en mémoire (chunks 2-4 MiB comp, ok en RAM)
    for (uint64_t c = 0; c < nchk; c++) {
        size_t in_len = (nb - c * chunk > chunk) ? chunk : (size_t)(nb - c * chunk);
        uint8_t mode = 0;
        csz[c] = xeno_compress_auto(w + c * chunk, in_len, cbuf, &mode);
        chunks[c] = csz[c] ? malloc((size_t)csz[c]) : NULL;
        if (!chunks[c]) {
            fprintf(stderr, "compression/OOM failed\n");
            for (uint64_t j = 0; j < c; j++) free(chunks[j]);
            free(w); free(cbuf); free(offs); free(chunks); free(csz); fclose(fo); return 1;
        }
        memcpy(chunks[c], cbuf, (size_t)csz[c]);
        offs[c] = cur; cur += csz[c];
    }
    int werr = 0;
    if (fseek(fo, (long)tab, SEEK_SET) != 0 || fwrite(offs, 8, (size_t)nchk, fo) != (size_t)nchk) werr = 1;
    for (uint64_t c = 0; c < nchk; c++) {
        if (!werr && fwrite(chunks[c], 1, (size_t)csz[c], fo) != (size_t)csz[c]) werr = 1;
        free(chunks[c]);
    }
    if (fclose(fo) != 0) werr = 1;
    if (werr) {
        fprintf(stderr, "write failed\n");
        free(w); free(cbuf); free(offs); free(chunks); free(csz); return 1;
    }
    printf("%s : %llu o -> %llu o (%.2f%%) XN2G %llu chunks de %u o -> %s\n",
           in, (unsigned long long)nb, (unsigned long long)cur, 100.0 * cur / nb,
           (unsigned long long)nchk, chunk, outp);
    free(w); free(cbuf); free(offs); free(chunks); free(csz); return 0;
}
