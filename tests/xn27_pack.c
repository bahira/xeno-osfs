/* Minimal standalone XN27 packer for XENO-OS tests (uses core/xeno_core.h). */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../core/xeno_core.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s c <in> [out]\n", argv[0]); return 2; }
    const char *in_p = argv[2];
    char out_buf[1024];
    const char *out_p = (argc >= 4) ? argv[3] : NULL;
    if (!out_p) { snprintf(out_buf, sizeof out_buf, "%s.xn27", in_p); out_p = out_buf; }
    FILE *fi = fopen(in_p, "rb");
    if (!fi) { perror("open in"); return 1; }
    fseek(fi, 0, SEEK_END); long sz = ftell(fi); fseek(fi, 0, SEEK_SET);
    if (sz < 0) { fclose(fi); return 1; }
    uint8_t *in = malloc(sz ? (size_t)sz : 1);
    if (!in || fread(in, 1, (size_t)sz, fi) != (size_t)sz) { fclose(fi); free(in); return 1; }
    fclose(fi);
    uint8_t *out = malloc((size_t)sz * 2 + 65536);
    uint8_t mode = 0;
    size_t csz = xeno_compress_auto(in, (size_t)sz, out, &mode);
    FILE *fo = fopen(out_p, "wb");
    if (!fo || fwrite(out, 1, csz, fo) != csz) { if (fo) fclose(fo); free(in); free(out); return 1; }
    fclose(fo); free(in); free(out);
    return 0;
}
