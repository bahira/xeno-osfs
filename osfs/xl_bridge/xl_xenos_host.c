/* xl_xenos_host.c - Run a genuine XL-compiled BF16 kernel on files served via XENO-OS. */
#ifndef _WIN32
#define _FILE_OFFSET_BITS 64
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XL_ROWS 256
#define XL_COLS 1024
#define XL_TILE (XL_ROWS * XL_COLS)
#define XL_TILE_BYTES ((size_t)XL_TILE * sizeof(uint16_t))

/* Emitted from osfs/xl_bridge/xl_bf16_kernel.xl by xeno-lang/xlc.py */
extern double xl_bf16_tile_gemv(float *restrict out, uint16_t *restrict w_bf16, float *restrict x);

static uint64_t fnv1a_f32(const float *p, size_t n, uint64_t h) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n * sizeof(float); i++) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    int use_mmap = 0;
    const char *path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mmap")) use_mmap = 1;
        else if (!path) path = argv[i];
    }
    if (!path) {
        fprintf(stderr, "usage: %s <weights_bf16.bin> [--mmap]\n", argv[0]);
        return 2;
    }

    float x[XL_COLS];
    float out[XL_ROWS];
    for (int i = 0; i < XL_COLS; i++) {
        x[i] = 0.015625f * (float)((i % 17) - 8);
    }

    uint64_t total_bytes = 0;
    size_t tiles = 0;
    double checksum = 0.0;
    uint64_t out_hash = 14695981039346656037ULL;

    if (use_mmap) {
#ifdef _WIN32
        HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "CreateFileA failed (%lu)\n", GetLastError()); return 1; }
        LARGE_INTEGER lsz;
        if (!GetFileSizeEx(h, &lsz) || lsz.QuadPart <= 0) { CloseHandle(h); fprintf(stderr, "GetFileSizeEx failed\n"); return 1; }
        total_bytes = (uint64_t)lsz.QuadPart;
        HANDLE mh = CreateFileMappingA(h, NULL, PAGE_READONLY, 0, 0, NULL);
        const uint8_t *view = mh ? (const uint8_t *)MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : NULL;
        if (!view) {
            if (mh) CloseHandle(mh);
            CloseHandle(h);
            fprintf(stderr, "MapViewOfFile failed\n");
            return 1;
        }
        tiles = (size_t)(total_bytes / XL_TILE_BYTES);
        uint16_t *tile = (uint16_t *)malloc(XL_TILE_BYTES);
        if (!tile) return 1;
        for (size_t t = 0; t < tiles; t++) {
            memcpy(tile, view + t * XL_TILE_BYTES, XL_TILE_BYTES);
            checksum += xl_bf16_tile_gemv(out, tile, x);
            out_hash = fnv1a_f32(out, XL_ROWS, out_hash);
        }
        free(tile);
        UnmapViewOfFile(view);
        CloseHandle(mh);
        CloseHandle(h);
#else
        int fd = open(path, O_RDONLY);
        if (fd < 0) { perror("open"); return 1; }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { perror("fstat"); close(fd); return 1; }
        total_bytes = (uint64_t)st.st_size;
        void *view = mmap(NULL, (size_t)total_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) { perror("mmap"); close(fd); return 1; }
        tiles = (size_t)(total_bytes / XL_TILE_BYTES);
        uint16_t *tile = (uint16_t *)malloc(XL_TILE_BYTES);
        if (!tile) return 1;
        for (size_t t = 0; t < tiles; t++) {
            memcpy(tile, (const uint8_t *)view + t * XL_TILE_BYTES, XL_TILE_BYTES);
            checksum += xl_bf16_tile_gemv(out, tile, x);
            out_hash = fnv1a_f32(out, XL_ROWS, out_hash);
        }
        free(tile);
        munmap(view, (size_t)total_bytes);
        close(fd);
#endif
    } else {
        FILE *f = fopen(path, "rb");
        if (!f) { perror("fopen"); return 1; }
        uint16_t *tile = (uint16_t *)malloc(XL_TILE_BYTES);
        if (!tile) { fclose(f); return 1; }
        while (fread(tile, 1, XL_TILE_BYTES, f) == XL_TILE_BYTES) {
            total_bytes += XL_TILE_BYTES;
            tiles++;
            checksum += xl_bf16_tile_gemv(out, tile, x);
            out_hash = fnv1a_f32(out, XL_ROWS, out_hash);
        }
        if (ferror(f)) { free(tile); fclose(f); fprintf(stderr, "read error\n"); return 1; }
        free(tile);
        fclose(f);
    }

    if (tiles == 0) {
        fprintf(stderr, "no complete BF16 tiles found\n");
        return 1;
    }
    printf("XL_XENOS mode=%s bytes=%llu tiles=%zu checksum=%.6f out_hash=%016llx\n",
           use_mmap ? "mmap" : "stdio",
           (unsigned long long)total_bytes,
           tiles,
           checksum,
           (unsigned long long)out_hash);
    return 0;
}
