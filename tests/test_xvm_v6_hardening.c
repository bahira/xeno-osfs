/* test_xvm_v6_hardening.c — Fail-closed streaming prefix inspector,
 * overflow/OOM-bomb rejection, Lazarus torn-write/burst healing, and
 * zero-heap-allocation proof for XVM v6 (xvm_v6_cert.h).
 *
 * Strictly portable ISO C99 (-std=c99 -Wall -Wextra -Werror, -lm only).
 * Compile with -DXVM_TEST_WRAP_ALLOC -Wl,--wrap=malloc -Wl,--wrap=calloc
 * -Wl,--wrap=realloc on ELF targets to prove 0 heap allocations on hot paths.
 * Do NOT combine -DXVM_TEST_WRAP_ALLOC with -fsanitize=address.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xvm_v6_cert.h"

#ifdef XVM_TEST_WRAP_ALLOC
static int g_alloc_gate = 0;
static uint64_t g_alloc_calls = 0;

void *__real_malloc(size_t sz);
void *__real_calloc(size_t nmemb, size_t sz);
void *__real_realloc(void *ptr, size_t sz);

void *__wrap_malloc(size_t sz) {
    if (g_alloc_gate) g_alloc_calls++;
    return __real_malloc(sz);
}

void *__wrap_calloc(size_t nmemb, size_t sz) {
    if (g_alloc_gate) g_alloc_calls++;
    return __real_calloc(nmemb, sz);
}

void *__wrap_realloc(void *ptr, size_t sz) {
    if (g_alloc_gate) g_alloc_calls++;
    return __real_realloc(ptr, sz);
}
#endif

static uint64_t rng_next(uint64_t *s) {
    *s = (*s) * 6364136223846793005ULL + 1442695040888963407ULL;
    return *s;
}

static uint8_t *read_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int write_bytes(const char *path, const uint8_t *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int rc = (fwrite(data, 1, len, f) == len) ? 0 : -1;
    if (fclose(f) != 0) rc = -1;
    return rc;
}

static int make_raw_bank(const char *raw_path, size_t n_tiles) {
    const size_t tile_elems = 256u * 1024u;
    uint16_t *tile = (uint16_t *)malloc(tile_elems * sizeof(uint16_t));
    if (!tile) return -1;
    FILE *f = fopen(raw_path, "wb");
    if (!f) { free(tile); return -1; }
    uint64_t rng = 0x123456789ABCDEF0ULL;
    int rc = 0;
    for (size_t t = 0u; t < n_tiles; ++t) {
        for (size_t i = 0u; i < tile_elems; ++i) {
            float v = ((float)((int)(rng_next(&rng) & 0xFFu) - 128)) / 256.0f;
            tile[i] = xvm_v6_f32_bf16_rn(v);
        }
        if (fwrite(tile, sizeof(uint16_t), tile_elems, f) != tile_elems) {
            rc = -1;
            break;
        }
    }
    if (fclose(f) != 0) rc = -1;
    free(tile);
    return rc;
}

static int write_receipt(
    const char *path,
    int prefix_checks,
    int adversarial_checks,
    int torn_checks,
    int burst_heals,
    uint64_t alloc_calls,
    int wrap_enabled
) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f,
            "{\n"
            "  \"suite\": \"xeno-osfs-xvm-v6-hardening\",\n"
            "  \"status\": \"PASS\",\n"
            "  \"streaming_prefix_checks\": %d,\n"
            "  \"adversarial_rejections\": %d,\n"
            "  \"torn_write_rejections\": %d,\n"
            "  \"lazarus_burst_heals\": %d,\n"
            "  \"five_byte_rejected\": true,\n"
            "  \"wrap_alloc_enabled\": %s,\n"
            "  \"hot_path_heap_allocs\": %" PRIu64 "\n"
            "}\n",
            prefix_checks, adversarial_checks, torn_checks, burst_heals,
            wrap_enabled ? "true" : "false", alloc_calls);
    return fclose(f);
}

int main(int argc, char **argv) {
    const char *receipt_path = NULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--receipt") == 0) receipt_path = argv[i + 1];
    }

    const char *raw_path = "xvm_harden_raw.bin";
    const char *xv6b_path = "xvm_harden_bank.xv6b";
    const char *torn_path = "xvm_harden_torn.xv6b";

    if (make_raw_bank(raw_path, 2u) != 0) {
        fprintf(stderr, "FAIL: make_raw_bank\n");
        return 1;
    }
    if (xvm_v6_pack_bank(raw_path, xv6b_path, XVM_CODEC_XBT1) != 0) {
        fprintf(stderr, "FAIL: xvm_v6_pack_bank\n");
        remove(raw_path);
        return 2;
    }
    size_t bank_len = 0u;
    uint8_t *bank_bytes = read_all(xv6b_path, &bank_len);
    if (!bank_bytes) {
        fprintf(stderr, "FAIL: read_all\n");
        remove(raw_path); remove(xv6b_path);
        return 3;
    }

    XvmV6Bank bank;
    if (xvm_v6_bank_open(&bank, xv6b_path) != 0) {
        fprintf(stderr, "FAIL: valid xvm_v6_bank_open failed\n");
        free(bank_bytes); remove(raw_path); remove(xv6b_path);
        return 4;
    }

    uint64_t hdr_table_bytes =
        (uint64_t)XVM_V6_HDR_BYTES +
        (uint64_t)bank.n_tiles * (uint64_t)sizeof(XvmV6TileDir) +
        (uint64_t)bank.total_pages * (uint64_t)sizeof(XvmPageCrc);

    int prefix_checks = 0;
    int adversarial_checks = 0;
    int torn_checks = 0;
    int burst_heals = 0;
    int rc = 0;

    /* 1. Streaming prefix check across every short prefix [0, hdr_table_bytes) */
    uint8_t *mut_buf = (uint8_t *)malloc(bank_len);
    if (!mut_buf) { rc = 5; goto done; }

#ifdef XVM_TEST_WRAP_ALLOC
    g_alloc_calls = 0;
    g_alloc_gate = 1;
#endif

    XvmV6InspectInfo info;
    for (size_t n = 0u; n < (size_t)hdr_table_bytes; ++n) {
        XvmV6InspectStatus st = xvm_v6_inspect_prefix(bank_bytes, n, (uint64_t)bank_len, &info);
        if (st != XVM_INSPECT_NEED_MORE_BYTES) {
            fprintf(stderr, "FAIL: prefix len=%zu expected NEED_MORE_BYTES got %d\n", n, (int)st);
            rc = 6; goto done_gate;
        }
        uint64_t want = (n < XVM_V6_HDR_BYTES) ? (uint64_t)XVM_V6_HDR_BYTES : hdr_table_bytes;
        if (info.needed_bytes != want) {
            fprintf(stderr, "FAIL: prefix len=%zu needed=%" PRIu64 " want=%" PRIu64 "\n",
                    n, info.needed_bytes, want);
            rc = 7; goto done_gate;
        }
        prefix_checks++;
    }
    if (xvm_v6_inspect_prefix(bank_bytes, (size_t)hdr_table_bytes, (uint64_t)bank_len, &info) != XVM_INSPECT_OK) {
        fprintf(stderr, "FAIL: exact header prefix rejected\n");
        rc = 8; goto done_gate;
    }
    prefix_checks++;

    /* Hot-path zero-alloc verify & heal check */
    if (xvm_v6_verify_tile_noheal(&bank, 0u) != 0 || xvm_v6_verify_tile_noheal(&bank, 1u) != 0) {
        fprintf(stderr, "FAIL: intact tile verify failed\n");
        rc = 9; goto done_gate;
    }
    for (int burst = 1; burst <= 4; ++burst) {
        size_t off = (size_t)bank.dirs[0].offset + 128u;
        uint8_t saved[4];
        memcpy(saved, bank.buf + off, 4u);
        for (int b = 0; b < burst; ++b) bank.buf[off + (size_t)b] ^= (uint8_t)(0x55u + (uint8_t)b * 0x11u);
        if (xvm_v6_verify_tile_noheal(&bank, 0u) == 0) {
            fprintf(stderr, "FAIL: burst=%d corruption undetected\n", burst);
            rc = 10; goto done_gate;
        }
        uint64_t healed = 0u;
        if (xvm_v6_check_and_heal_tile(&bank, 0u, &healed) != 0 || healed != 1u ||
            memcmp(bank.buf + off, saved, 4u) != 0) {
            fprintf(stderr, "FAIL: burst=%d heal failed\n", burst);
            rc = 11; goto done_gate;
        }
        burst_heals++;
    }

    /* 5-byte corruption must fail closed */
    {
        size_t off = (size_t)bank.dirs[0].offset + 256u;
        uint8_t saved5[5];
        memcpy(saved5, bank.buf + off, 5u);
        for (int b = 0; b < 5; ++b) bank.buf[off + (size_t)b] ^= (uint8_t)(0xA1u + (uint8_t)b);
        uint64_t healed = 0u;
        if (xvm_v6_check_and_heal_tile(&bank, 0u, &healed) != -1) {
            fprintf(stderr, "FAIL: 5-byte corruption unexpectedly healed\n");
            rc = 12; goto done_gate;
        }
        memcpy(bank.buf + off, saved5, 5u);
        adversarial_checks++;
    }

#ifdef XVM_TEST_WRAP_ALLOC
    g_alloc_gate = 0;
#endif

    /* 2. Adversarial header & tile directory rejection cases (all fail-closed) */
    memcpy(mut_buf, bank_bytes, bank_len);
    if (xvm_v6_inspect_prefix(NULL, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_BAD_HEADER) { rc = 20; goto done; }
    adversarial_checks++;

    mut_buf[0] ^= 0xFFu;
    if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_BAD_MAGIC) { rc = 21; goto done; }
    adversarial_checks++;

    memcpy(mut_buf, bank_bytes, bank_len);
    xvm_v6_wr32(mut_buf + 4, 99u); /* bad version */
    if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_BAD_HEADER) { rc = 22; goto done; }
    adversarial_checks++;

    memcpy(mut_buf, bank_bytes, bank_len);
    xvm_v6_wr32(mut_buf + 8, 99u); /* bad codec */
    if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_BAD_HEADER) { rc = 23; goto done; }
    adversarial_checks++;

    memcpy(mut_buf, bank_bytes, bank_len);
    xvm_v6_wr32(mut_buf + 12, 0u); /* n_tiles = 0 */
    if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_BAD_HEADER) { rc = 24; goto done; }
    adversarial_checks++;

    memcpy(mut_buf, bank_bytes, bank_len);
    xvm_v6_wr32(mut_buf + 12, XVM_V6_MAX_TILES + 1u); /* OOM bomb */
    if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_LIMIT_EXCEEDED) { rc = 25; goto done; }
    adversarial_checks++;

    memcpy(mut_buf, bank_bytes, bank_len);
    xvm_v6_wr32(mut_buf + 16, XVM_V6_MAX_PAGES + 1u); /* page-count bomb */
    if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_LIMIT_EXCEEDED) { rc = 26; goto done; }
    adversarial_checks++;

    /* u64 offset wraparound in tile 0 */
    {
        XvmV6TileDir d;
        memcpy(mut_buf, bank_bytes, bank_len);
        memcpy(&d, mut_buf + XVM_V6_HDR_BYTES, sizeof d);
        d.offset = UINT64_MAX - 8ULL;
        memcpy(mut_buf + XVM_V6_HDR_BYTES, &d, sizeof d);
        if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_OVERFLOW) { rc = 27; goto done; }
        adversarial_checks++;
    }

    /* Overlapping tile 1 (offset = 0 < prev_end) */
    {
        XvmV6TileDir d;
        memcpy(mut_buf, bank_bytes, bank_len);
        memcpy(&d, mut_buf + XVM_V6_HDR_BYTES + sizeof(XvmV6TileDir), sizeof d);
        d.offset = 0u;
        memcpy(mut_buf + XVM_V6_HDR_BYTES + sizeof(XvmV6TileDir), &d, sizeof d);
        if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_BAD_TILE) { rc = 28; goto done; }
        adversarial_checks++;
    }

    /* n_pages = 0 CRC-bypass attempt */
    {
        XvmV6TileDir d;
        memcpy(mut_buf, bank_bytes, bank_len);
        memcpy(&d, mut_buf + XVM_V6_HDR_BYTES, sizeof d);
        d.n_pages = 0u;
        memcpy(mut_buf + XVM_V6_HDR_BYTES, &d, sizeof d);
        if (xvm_v6_inspect_prefix(mut_buf, bank_len, (uint64_t)bank_len, &info) != XVM_INSPECT_BAD_TILE) { rc = 29; goto done; }
        if (write_bytes(torn_path, mut_buf, bank_len) != 0) { rc = 30; goto done; }
        XvmV6Bank bad_bank;
        if (xvm_v6_bank_open(&bad_bank, torn_path) == 0) {
            xvm_v6_bank_close(&bad_bank);
            rc = 31; goto done;
        }
        adversarial_checks += 2;
    }

    /* Truncated file_size */
    if (xvm_v6_inspect_prefix(bank_bytes, (size_t)hdr_table_bytes, (uint64_t)bank_len - 1ULL, &info) != XVM_INSPECT_TRUNCATED) {
        rc = 32; goto done;
    }
    adversarial_checks++;

    /* 3. SimDisk torn-write truncation suite (8 offsets) on xvm_v6_bank_open */
    {
        size_t truncs[8] = {
            0u,
            16u,
            32u,
            (size_t)(hdr_table_bytes / 2u),
            (size_t)(hdr_table_bytes - 1u),
            (size_t)hdr_table_bytes,
            bank_len / 2u,
            bank_len - 1u
        };
        for (size_t i = 0u; i < 8u; ++i) {
            if (write_bytes(torn_path, bank_bytes, truncs[i]) != 0) { rc = 40; goto done; }
            XvmV6Bank bad_bank;
            if (xvm_v6_bank_open(&bad_bank, torn_path) == 0) {
                fprintf(stderr, "FAIL: torn file len=%zu opened successfully\n", truncs[i]);
                xvm_v6_bank_close(&bad_bank);
                rc = 41; goto done;
            }
            torn_checks++;
        }
    }

#ifdef XVM_TEST_WRAP_ALLOC
    if (g_alloc_calls != 0u) {
        fprintf(stderr, "FAIL: expected 0 heap allocs on hot path, got %" PRIu64 "\n", g_alloc_calls);
        rc = 50; goto done;
    }
    uint64_t alloc_calls = g_alloc_calls;
    int wrap_enabled = 1;
#else
    uint64_t alloc_calls = 0u;
    int wrap_enabled = 0;
#endif

    if (receipt_path) {
        if (write_receipt(receipt_path, prefix_checks, adversarial_checks, torn_checks,
                          burst_heals, alloc_calls, wrap_enabled) != 0) {
            fprintf(stderr, "FAIL: write_receipt %s\n", receipt_path);
            rc = 51; goto done;
        }
    }

    printf("PASS XVM-V6-HARDENING: prefix_checks=%d adversarial=%d torn=%d heals=%d wrap_alloc=%d hot_path_heap_allocs=%" PRIu64 "\n",
           prefix_checks, adversarial_checks, torn_checks, burst_heals, wrap_enabled, alloc_calls);

done_gate:
#ifdef XVM_TEST_WRAP_ALLOC
    g_alloc_gate = 0;
#endif
done:
    free(mut_buf);
    xvm_v6_bank_close(&bank);
    free(bank_bytes);
    remove(raw_path);
    remove(xv6b_path);
    remove(torn_path);
    return rc;
}
