// xenofs_win.c - XENO-OS: transparent VFS layer for Windows (IAT hooks: CreateFileW/A,
// GetFileAttributesW/A/Ex, CreateFileMappingW/A, ReadFile, CloseHandle).
// If <path> does not exist but <path>.xn27 (or <path>.xeno) does, hand back a temp file
// handle. XN27 is decompressed eagerly; XNF2 (v7) is lazy: the container is mapped and
// ReadFile decodes only the requested blocks into a mapped temp file (or materializes on
// CreateFileMapping so mmap.mmap / MapViewOfFile works bit-identically).
// Build: gcc -O2 -mavx2 -mbmi2 -mfma -shared -I..\..\core -o xenofs.dll xenofs_win.c -lpsapi
// Test:  xenofs.exe <program> [args]   (see osfs/win/test_xenofs.ps1)
#include <windows.h>
#include <psapi.h>
#include <stdio.h>
#include <string.h>
#include "xeno_core.h"

typedef HANDLE (WINAPI *pCreateFileW)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
typedef HANDLE (WINAPI *pCreateFileA)(LPCSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
typedef BOOL (WINAPI *pReadFile)(HANDLE, LPVOID, DWORD, LPDWORD, LPOVERLAPPED);
typedef BOOL (WINAPI *pCloseHandle)(HANDLE);
typedef DWORD (WINAPI *pGetFileAttributesW)(LPCWSTR);
typedef DWORD (WINAPI *pGetFileAttributesA)(LPCSTR);
typedef BOOL (WINAPI *pGetFileAttributesExW)(LPCWSTR, GET_FILEEX_INFO_LEVELS, LPVOID);
typedef BOOL (WINAPI *pGetFileAttributesExA)(LPCSTR, GET_FILEEX_INFO_LEVELS, LPVOID);
typedef HANDLE (WINAPI *pCreateFileMappingW)(HANDLE, LPSECURITY_ATTRIBUTES, DWORD, DWORD, DWORD, LPCWSTR);
typedef HANDLE (WINAPI *pCreateFileMappingA)(HANDLE, LPSECURITY_ATTRIBUTES, DWORD, DWORD, DWORD, LPCSTR);

static pCreateFileW real_cfw;
static pCreateFileA real_cfa;
static pReadFile real_rf;
static pCloseHandle real_ch;
static pGetFileAttributesW real_gfaw;
static pGetFileAttributesA real_gfaa;
static pGetFileAttributesExW real_gfaew;
static pGetFileAttributesExA real_gfaea;
static pCreateFileMappingW real_cfmw;
static pCreateFileMappingA real_cfma;

// lazy XNF2 entries: container mapped read-only, decoded blocks written on demand
// into a mapped temp file; ReadFile only materializes the requested blocks.
typedef struct xent {
    struct xent *next;
    HANDLE h;                 // temp file handle handed to the app
    const uint8_t *xbuf;      // mapped container
    uint64_t xsz, orig, nblk, shift;
    uint8_t *done;            // one bit per decoded block
    uint8_t *view;            // mapped temp file (orig bytes)
    LONG refs;                // protected by g_elock (list holds 1 ref)
    CRITICAL_SECTION cs;
} xent;
static xent *g_ents;
static CRITICAL_SECTION g_elock;

static xent *ent_acquire(HANDLE h)
{
    xent *e;
    EnterCriticalSection(&g_elock);
    for (e = g_ents; e; e = e->next) {
        if (e->h == h) { e->refs++; break; }
    }
    LeaveCriticalSection(&g_elock);
    return e;
}

static void ent_release(xent *e)
{
    if (!e) return;
    int destroy = 0;
    EnterCriticalSection(&g_elock);
    if (--e->refs == 0) destroy = 1;
    LeaveCriticalSection(&g_elock);
    if (destroy) {
        UnmapViewOfFile(e->view);
        UnmapViewOfFile((void *)e->xbuf);
        DeleteCriticalSection(&e->cs);
        free(e->done); free(e);
    }
}

static int v7_blk_safe_win(const uint8_t *xbuf, uint64_t o, uint64_t xsz)
{
    const uint64_t min_blk = (uint64_t)sizeof(XenoV7Hdr) + (XENO_V7_BLK / 2) + XENO_V7_BLK;
    if (o > xsz || xsz - o < min_blk) return 0;
    const XenoV7Hdr *h = (const XenoV7Hdr *)(xbuf + o);
    if (h->n_exc > XENO_V7_BLK) return 0;
    if (h->n_exc > 0) {
        if ((uint64_t)h->exc_off < min_blk) return 0;
        uint64_t end = o + (uint64_t)h->exc_off + (uint64_t)h->n_exc * sizeof(XenoV7Exc);
        if (end < o || end > xsz) return 0;
        const XenoV7Exc *exc = (const XenoV7Exc *)(xbuf + o + h->exc_off);
        for (uint32_t k = 0; k < h->n_exc; k++) {
            if (exc[k].idx >= XENO_V7_BLK) return 0;
        }
    }
    return 1;
}

static void lazy_fill(xent *e, uint64_t off, uint64_t n)
{
    const uint64_t B = (uint64_t)XENO_V7_BLK * 2; // decoded bytes per block
    if (!n || off >= e->orig) return;
    if (n > e->orig - off) n = e->orig - off;
    uint64_t first = off > e->shift ? (off - e->shift) / B : 0;
    uint64_t last = (off + n - 1) > e->shift ? (off + n - 1 - e->shift) / B : 0;
    if (last >= e->nblk) last = e->nblk - 1;
    EnterCriticalSection(&e->cs);
    for (uint64_t b = first; b <= last; b++) {
        if (e->done[b >> 3] & (1u << (b & 7))) continue;
        uint64_t o; memcpy(&o, e->xbuf + 24 + b * 8, 8);
        if (!v7_blk_safe_win(e->xbuf, o, e->xsz)) break; // corrupt: stop cleanly without OOB read/write
        uint16_t tmp[XENO_V7_BLK];
        xeno_v7_dec_blk(e->xbuf + o, tmp);
        uint64_t at = e->shift + b * B;
        if (at >= e->orig) break;
        size_t wn = (size_t)((e->orig - at) / 2); if (wn > XENO_V7_BLK) wn = XENO_V7_BLK;
        memcpy(e->view + at, tmp, wn * 2);
        e->done[b >> 3] |= (uint8_t)(1u << (b & 7));
    }
    LeaveCriticalSection(&e->cs);
}
static HANDLE WINAPI hook_CreateFileW(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
static HANDLE WINAPI hook_CreateFileA(LPCSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);

static HANDLE logh;
static void logtxt(const char *s)
{
    if (!getenv("XENOFS_LOG")) return;
    if (logh == NULL) logh = real_cfa("xenofs.log", GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (logh == NULL || logh == INVALID_HANDLE_VALUE) return;
    DWORD wr; SetFilePointer(logh, 0, NULL, FILE_END);
    WriteFile(logh, s, (DWORD)strlen(s), &wr, NULL);
}
static void logw(const char *what, LPCWSTR name, DWORD acc, DWORD disp, DWORD err, int served)
{
    if (!getenv("XENOFS_LOG")) return;
    char nb[MAX_PATH * 2] = "?";
    if (name) WideCharToMultiByte(CP_ACP, 0, name, -1, nb, sizeof(nb), NULL, NULL);
    char line[1200]; int n = snprintf(line, sizeof(line), "%s acc=%08lx disp=%lu err=%lu served=%d %s\r\n", what, acc, disp, err, served, nb);
    if (n <= 0) return;
    if ((size_t)n >= sizeof(line)) n = (int)(sizeof(line) - 1);
    if (logh == NULL) logh = real_cfa("xenofs.log", GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (logh == NULL || logh == INVALID_HANDLE_VALUE) return;
    DWORD wr; SetFilePointer(logh, 0, NULL, FILE_END);
    WriteFile(logh, line, (DWORD)n, &wr, NULL);
}

// Header-only size check for <path>.xn27 / <path>.xeno (no decode).
static int xeno_stat_w(LPCWSTR path, uint64_t *orig_out, wchar_t *xp_out, size_t xp_cap)
{
    static const wchar_t *suf[] = { L".xn27", L".xeno" };
    if (!path || !path[0]) return 0;
    size_t plen = wcslen(path);
    if (plen >= 5 && (!_wcsicmp(path + plen - 5, L".xn27") || !_wcsicmp(path + plen - 5, L".xeno"))) return 0;
    for (int s = 0; s < 2; s++) {
        wchar_t xp[MAX_PATH * 2];
        int n = _snwprintf(xp, MAX_PATH * 2 - 1, L"%s%s", path, suf[s]);
        if (n <= 0 || n >= MAX_PATH * 2 - 1) continue;
        HANDLE h = real_cfw(xp, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) continue;
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 9 || sz.QuadPart > (63LL << 30)) { real_ch(h); continue; }
        uint8_t hdr[24]; DWORD rd = 0;
        SetFilePointer(h, 0, NULL, FILE_BEGIN);
        BOOL ok_rd = real_rf(h, hdr, 24, &rd, NULL);
        real_ch(h);
        if (!ok_rd || rd < 9) continue;
        uint64_t orig = 0;
        if (!memcmp(hdr, "XNF2", 4) && rd >= 24) {
            uint8_t ver = hdr[4], shift = hdr[5];
            uint64_t nblk = 0; memcpy(&orig, hdr + 8, 8); memcpy(&nblk, hdr + 16, 8);
            uint64_t xsz = (uint64_t)sz.QuadPart, tab = 24 + nblk * 8;
            if (!(ver == 2 && shift <= 1 && nblk > 0 && nblk <= (xsz - 24) / 8 && xsz >= tab + 1 &&
                  ((orig - shift) & 1) == 0 &&
                  orig > shift + (nblk - 1) * ((uint64_t)XENO_V7_BLK * 2) &&
                  orig <= shift + nblk * ((uint64_t)XENO_V7_BLK * 2) && orig <= (63ULL << 30)))
                continue;
        } else if (!memcmp(hdr, "XN27", 4)) {
            if (hdr[4] & 0x80) {
                if (rd < 13) continue;
                memcpy(&orig, hdr + 5, 8);
            } else {
                uint32_t o32 = 0; memcpy(&o32, hdr + 5, 4); orig = o32;
            }
            if (orig == 0 || orig > (63ULL << 30)) continue;
        } else {
            continue;
        }
        if (orig_out) *orig_out = orig;
        if (xp_out && xp_cap) { wcsncpy(xp_out, xp, xp_cap - 1); xp_out[xp_cap - 1] = 0; }
        return 1;
    }
    return 0;
}

// Decompress <path>.xn27 / <path>.xeno (XN27 or XNF2 v7). Returns a read handle or INVALID_HANDLE_VALUE.
static HANDLE try_xeno_w(LPCWSTR path)
{
    static const wchar_t *suf[] = { L".xn27", L".xeno" };
    for (int s = 0; s < 2; s++) {
        wchar_t xp[MAX_PATH * 2];
        int n = _snwprintf(xp, MAX_PATH * 2 - 1, L"%s%s", path, suf[s]);
        if (n <= 0 || n >= MAX_PATH * 2 - 1) continue;
        HANDLE h = real_cfw(xp, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) continue;
        LARGE_INTEGER sz; if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 9 || sz.QuadPart > (63LL << 30)) { real_ch(h); continue; }
        uint8_t hdr[24]; DWORD rd = 0;
        SetFilePointer(h, 0, NULL, FILE_BEGIN);
        if (!real_rf(h, hdr, 24, &rd, NULL) || rd < 9) { real_ch(h); continue; }
        if (!memcmp(hdr, "XNF2", 4) && rd >= 24) {
            // lazy: map the container, decode blocks on demand into a mapped temp file
            HANDLE cm = real_cfma(h, NULL, PAGE_READONLY, 0, 0, NULL);
            const uint8_t *xb = cm ? (const uint8_t *)MapViewOfFile(cm, FILE_MAP_READ, 0, 0, 0) : NULL;
            real_ch(h);
            uint64_t xsz = (uint64_t)sz.QuadPart, orig = 0, nblk = 0, tab = 0;
            uint8_t ver = 0, shift = 0;
            if (xb) {
                ver = xb[4]; shift = xb[5];
                memcpy(&orig, xb + 8, 8); memcpy(&nblk, xb + 16, 8);
                tab = 24 + nblk * 8;
            }
            if (cm) real_ch(cm);
            if (!xb || !(ver == 2 && shift <= 1 && nblk > 0 && nblk <= (xsz - 24) / 8 && xsz >= tab + 1 &&
                  ((orig - shift) & 1) == 0 &&
                  orig > shift + (nblk - 1) * ((uint64_t)XENO_V7_BLK * 2) &&
                  orig <= shift + nblk * ((uint64_t)XENO_V7_BLK * 2) && orig <= (63ULL << 30))) {
                if (xb) UnmapViewOfFile((void *)xb); continue;
            }
            wchar_t tmpdir[MAX_PATH], tmppath[MAX_PATH];
            if (!GetTempPathW(MAX_PATH, tmpdir) || !GetTempFileNameW(tmpdir, L"xfs", 0, tmppath)) { UnmapViewOfFile((void *)xb); continue; }
            HANDLE th = real_cfw(tmppath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
            LARGE_INTEGER li; li.QuadPart = (LONGLONG)orig;
            HANDLE tm = INVALID_HANDLE_VALUE; uint8_t *tv = NULL;
            if (th != INVALID_HANDLE_VALUE && SetFilePointerEx(th, li, NULL, FILE_BEGIN) && SetEndOfFile(th)) {
                tm = real_cfma(th, NULL, PAGE_READWRITE, (DWORD)(orig >> 32), (DWORD)orig, NULL);
                tv = tm ? (uint8_t *)MapViewOfFile(tm, FILE_MAP_ALL_ACCESS, 0, 0, 0) : NULL;
            }
            if (tm != INVALID_HANDLE_VALUE && tm != NULL) real_ch(tm);
            xent *e = tv ? calloc(1, sizeof *e) : NULL;
            if (e) { e->done = calloc((size_t)(nblk / 8 + 1), 1); if (!e->done) { free(e); e = NULL; } }
            if (e) {
                e->h = th; e->xbuf = xb; e->xsz = xsz; e->orig = orig; e->nblk = nblk; e->shift = shift;
                e->view = tv; e->refs = 1; InitializeCriticalSection(&e->cs);
                if (shift) tv[0] = xb[tab];
                EnterCriticalSection(&g_elock); e->next = g_ents; g_ents = e; LeaveCriticalSection(&g_elock);
                SetFilePointer(th, 0, NULL, FILE_BEGIN);
                return th;
            }
            if (tv) UnmapViewOfFile(tv);
            if (th != INVALID_HANDLE_VALUE) real_ch(th);
            UnmapViewOfFile((void *)xb);
            continue;
        }
        // XN27 eager path uses single DWORD ReadFile/WriteFile calls: guard against >4 GiB truncation
        if ((uint64_t)sz.QuadPart > 0xFFFFFFFFULL) { real_ch(h); continue; }
        uint8_t *in = malloc((size_t)sz.QuadPart); DWORD rd2 = 0;
        SetFilePointer(h, 0, NULL, FILE_BEGIN);
        if (!in || !real_rf(h, in, (DWORD)sz.QuadPart, &rd2, NULL) || rd2 != (DWORD)sz.QuadPart) { free(in); real_ch(h); continue; }
        rd = rd2;
        real_ch(h);
        uint64_t on = 0; uint8_t *out = NULL;
        if (!memcmp(in, "XN27", 4)) {
            uint8_t mb = in[4] & 0x7F;
            if (in[4] & 0x80) {
                if (rd < 13) { free(in); continue; }
                memcpy(&on, in + 5, 8);
            } else {
                uint32_t o32; memcpy(&o32, in + 5, 4); on = o32;
            }
            if ((mb == 0 && on > rd) || on == 0 || on > 0xFFFFFFFFULL) { free(in); continue; }
            out = malloc((size_t)on + 64);
            size_t got = out ? xeno_decompress_auto(in, rd, out) : 0;
            if (!out || got != on) { free(in); free(out); continue; }
        } else { free(in); continue; }
        free(in);

        wchar_t tmpdir[MAX_PATH], tmppath[MAX_PATH];
        if (!GetTempPathW(MAX_PATH, tmpdir) || !GetTempFileNameW(tmpdir, L"xfs", 0, tmppath)) { free(out); continue; }
        HANDLE th = real_cfw(tmppath, GENERIC_WRITE | GENERIC_READ, FILE_SHARE_READ, NULL, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (th == INVALID_HANDLE_VALUE) { free(out); DeleteFileW(tmppath); continue; }
        DWORD wr = 0; BOOL ok = WriteFile(th, out, (DWORD)on, &wr, NULL);
        free(out);
        if (!ok || wr != (DWORD)on) { real_ch(th); continue; }
        SetFilePointer(th, 0, NULL, FILE_BEGIN);
        return th; // DELETE_ON_CLOSE: disappears when the client closes it
    }
    return INVALID_HANDLE_VALUE;
}

static HANDLE WINAPI hook_CreateFileW(LPCWSTR name, DWORD acc, DWORD share, LPSECURITY_ATTRIBUTES sa,
                                      DWORD disp, DWORD flags, HANDLE tmpl)
{
    logw("E", name, acc, disp, 0, 0);
    HANDLE h = real_cfw(name, acc, share, sa, disp, flags, tmpl);
    DWORD err = GetLastError();
    logw("R", name, acc, disp, err, 0);
    DWORD wr_bits = GENERIC_WRITE | GENERIC_ALL | FILE_WRITE_DATA | FILE_APPEND_DATA | DELETE;
    if (h == INVALID_HANDLE_VALUE && err == ERROR_FILE_NOT_FOUND && name && !(acc & wr_bits) && disp == OPEN_EXISTING) {
        HANDLE t = try_xeno_w(name);
        if (t != INVALID_HANDLE_VALUE) { logw("W", name, acc, disp, 0, 1); SetLastError(ERROR_SUCCESS); return t; }
    }
    SetLastError(err);
    logw("W", name, acc, disp, err, 0);
    return h;
}

static HANDLE WINAPI hook_CreateFileA(LPCSTR name, DWORD acc, DWORD share, LPSECURITY_ATTRIBUTES sa,
                                      DWORD disp, DWORD flags, HANDLE tmpl)
{
    HANDLE h = real_cfa(name, acc, share, sa, disp, flags, tmpl);
    DWORD err = GetLastError();
    DWORD wr_bits = GENERIC_WRITE | GENERIC_ALL | FILE_WRITE_DATA | FILE_APPEND_DATA | DELETE;
    if (h == INVALID_HANDLE_VALUE && err == ERROR_FILE_NOT_FOUND && name && !(acc & wr_bits) && disp == OPEN_EXISTING) {
        wchar_t w[MAX_PATH * 2];
        if (MultiByteToWideChar(CP_ACP, 0, name, -1, w, MAX_PATH * 2) > 0) {
            HANDLE t = try_xeno_w(w);
            if (t != INVALID_HANDLE_VALUE) { SetLastError(ERROR_SUCCESS); return t; }
        }
    }
    SetLastError(err);
    return h;
}

static DWORD WINAPI hook_GetFileAttributesW(LPCWSTR name)
{
    DWORD a = real_gfaw(name);
    DWORD err = GetLastError();
    if (a == INVALID_FILE_ATTRIBUTES && err == ERROR_FILE_NOT_FOUND && xeno_stat_w(name, NULL, NULL, 0)) {
        SetLastError(ERROR_SUCCESS);
        return FILE_ATTRIBUTE_NORMAL;
    }
    SetLastError(err);
    return a;
}

static DWORD WINAPI hook_GetFileAttributesA(LPCSTR name)
{
    DWORD a = real_gfaa(name);
    DWORD err = GetLastError();
    if (a == INVALID_FILE_ATTRIBUTES && err == ERROR_FILE_NOT_FOUND && name) {
        wchar_t w[MAX_PATH * 2];
        if (MultiByteToWideChar(CP_ACP, 0, name, -1, w, MAX_PATH * 2) > 0 && xeno_stat_w(w, NULL, NULL, 0)) {
            SetLastError(ERROR_SUCCESS);
            return FILE_ATTRIBUTE_NORMAL;
        }
    }
    SetLastError(err);
    return a;
}

static BOOL WINAPI hook_GetFileAttributesExW(LPCWSTR name, GET_FILEEX_INFO_LEVELS level, LPVOID info)
{
    if (real_gfaew(name, level, info)) return TRUE;
    DWORD err = GetLastError();
    uint64_t orig = 0; wchar_t xp[MAX_PATH * 2];
    if (err == ERROR_FILE_NOT_FOUND && level == GetFileExInfoStandard && info && xeno_stat_w(name, &orig, xp, MAX_PATH * 2)) {
        WIN32_FILE_ATTRIBUTE_DATA *fad = (WIN32_FILE_ATTRIBUTE_DATA *)info;
        if (!real_gfaew(xp, GetFileExInfoStandard, fad)) memset(fad, 0, sizeof *fad);
        fad->dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
        fad->nFileSizeHigh = (DWORD)(orig >> 32);
        fad->nFileSizeLow = (DWORD)orig;
        SetLastError(ERROR_SUCCESS);
        return TRUE;
    }
    SetLastError(err);
    return FALSE;
}

static BOOL WINAPI hook_GetFileAttributesExA(LPCSTR name, GET_FILEEX_INFO_LEVELS level, LPVOID info)
{
    if (real_gfaea(name, level, info)) return TRUE;
    DWORD err = GetLastError();
    if (err == ERROR_FILE_NOT_FOUND && level == GetFileExInfoStandard && info && name) {
        wchar_t w[MAX_PATH * 2];
        if (MultiByteToWideChar(CP_ACP, 0, name, -1, w, MAX_PATH * 2) > 0)
            return hook_GetFileAttributesExW(w, level, info);
    }
    SetLastError(err);
    return FALSE;
}

static HANDLE WINAPI hook_CreateFileMappingW(HANDLE hFile, LPSECURITY_ATTRIBUTES sa, DWORD flProtect,
                                             DWORD maxHi, DWORD maxLo, LPCWSTR name)
{
    xent *e = ent_acquire(hFile);
    if (e) {
        uint64_t req = ((uint64_t)maxHi << 32) | (uint64_t)maxLo;
        uint64_t len = (req && req < e->orig) ? req : e->orig;
        lazy_fill(e, 0, len);
        ent_release(e);
    }
    return real_cfmw(hFile, sa, flProtect, maxHi, maxLo, name);
}

static HANDLE WINAPI hook_CreateFileMappingA(HANDLE hFile, LPSECURITY_ATTRIBUTES sa, DWORD flProtect,
                                             DWORD maxHi, DWORD maxLo, LPCSTR name)
{
    xent *e = ent_acquire(hFile);
    if (e) {
        uint64_t req = ((uint64_t)maxHi << 32) | (uint64_t)maxLo;
        uint64_t len = (req && req < e->orig) ? req : e->orig;
        lazy_fill(e, 0, len);
        ent_release(e);
    }
    return real_cfma(hFile, sa, flProtect, maxHi, maxLo, name);
}

static BOOL WINAPI hook_ReadFile(HANDLE h, LPVOID buf, DWORD n, LPDWORD rd, LPOVERLAPPED ov)
{
    xent *e = ent_acquire(h);
    if (e) {
        if (n) {
            LARGE_INTEGER li; li.QuadPart = 0;
            uint64_t off;
            if (ov) off = (uint64_t)ov->Offset | ((uint64_t)ov->OffsetHigh << 32);
            else { SetFilePointerEx(h, li, &li, FILE_CURRENT); off = (uint64_t)li.QuadPart; }
            lazy_fill(e, off, n);
        }
        ent_release(e);
    }
    return real_rf(h, buf, n, rd, ov);
}

static BOOL WINAPI hook_CloseHandle(HANDLE h)
{
    xent *e = NULL;
    EnterCriticalSection(&g_elock);
    xent **p = &g_ents;
    while (*p) { if ((*p)->h == h) { e = *p; *p = e->next; break; } p = &(*p)->next; }
    LeaveCriticalSection(&g_elock);
    BOOL r = real_ch(h);
    if (e) ent_release(e);
    return r;
}

static void patch_iat(HMODULE m)
{
    char mn[MAX_PATH]; if (!GetModuleFileNameA(m, mn, MAX_PATH)) return;
    const char *bn = strrchr(mn, '\\'); bn = bn ? bn + 1 : mn;
    // never hook the DLLs that implement the file API itself
    if (!_stricmp(bn, "kernel32.dll") || !_stricmp(bn, "kernelbase.dll") || !_stricmp(bn, "ntdll.dll")) return;
    uint8_t *base = (uint8_t *)m;
    IMAGE_DOS_HEADER *dos = (IMAGE_DOS_HEADER *)base;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
    IMAGE_NT_HEADERS *nt = (IMAGE_NT_HEADERS *)(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return;
    IMAGE_DATA_DIRECTORY dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dd.VirtualAddress) return;
    for (IMAGE_IMPORT_DESCRIPTOR *imp = (IMAGE_IMPORT_DESCRIPTOR *)(base + dd.VirtualAddress); imp->Name; imp++) {
        const char *dll = (const char *)(base + imp->Name);
        // match by import name: the IAT slot may point at kernelbase, not the kernel32 thunk
        IMAGE_THUNK_DATA *oft = imp->OriginalFirstThunk ? (IMAGE_THUNK_DATA *)(base + imp->OriginalFirstThunk) : NULL;
        for (IMAGE_THUNK_DATA *th = (IMAGE_THUNK_DATA *)(base + imp->FirstThunk); th->u1.Function; th++, oft = oft ? oft + 1 : NULL) {
            void **slot = (void **)&th->u1.Function;
            void *repl = NULL;
            const char *nm = NULL;
            if (oft) {
                uintptr_t off = (uintptr_t)oft->u1.AddressOfData;
                if (off >= 2 && off + 2 < nt->OptionalHeader.SizeOfImage) nm = (const char *)(base + off) + 2;
            }
            if (nm) {
                if (!strncmp(nm, "CreateFileW", 12)) repl = (void *)hook_CreateFileW;
                else if (!strncmp(nm, "CreateFileA", 12)) repl = (void *)hook_CreateFileA;
                else if (!strcmp(nm, "ReadFile")) repl = (void *)hook_ReadFile;
                else if (!strcmp(nm, "CloseHandle")) repl = (void *)hook_CloseHandle;
                else if (!strcmp(nm, "GetFileAttributesW")) repl = (void *)hook_GetFileAttributesW;
                else if (!strcmp(nm, "GetFileAttributesA")) repl = (void *)hook_GetFileAttributesA;
                else if (!strcmp(nm, "GetFileAttributesExW")) repl = (void *)hook_GetFileAttributesExW;
                else if (!strcmp(nm, "GetFileAttributesExA")) repl = (void *)hook_GetFileAttributesExA;
                else if (!strcmp(nm, "CreateFileMappingW")) repl = (void *)hook_CreateFileMappingW;
                else if (!strcmp(nm, "CreateFileMappingA")) repl = (void *)hook_CreateFileMappingA;
            } else {
                if (*slot == (void *)real_cfw) repl = (void *)hook_CreateFileW;
                else if (*slot == (void *)real_cfa) repl = (void *)hook_CreateFileA;
                else if (*slot == (void *)real_rf) repl = (void *)hook_ReadFile;
                else if (*slot == (void *)real_ch) repl = (void *)hook_CloseHandle;
                else if (*slot == (void *)real_gfaw) repl = (void *)hook_GetFileAttributesW;
                else if (*slot == (void *)real_gfaa) repl = (void *)hook_GetFileAttributesA;
                else if (*slot == (void *)real_gfaew) repl = (void *)hook_GetFileAttributesExW;
                else if (*slot == (void *)real_gfaea) repl = (void *)hook_GetFileAttributesExA;
                else if (*slot == (void *)real_cfmw) repl = (void *)hook_CreateFileMappingW;
                else if (*slot == (void *)real_cfma) repl = (void *)hook_CreateFileMappingA;
            }
            if (!repl) continue;
            if (getenv("XENOFS_LOG")) {
                char mn[64] = "?", ln[256] = "?";
                GetModuleFileNameA(m, mn, sizeof(mn));
                if (oft && oft->u1.AddressOfData) strncpy(ln, (char *)(base + oft->u1.AddressOfData) + 2, sizeof(ln) - 1);
                char line[400]; snprintf(line, sizeof(line), "PATCH %s :: %s :: %s\r\n", mn, dll, ln);
                logtxt(line);
            }
            DWORD old;
            if (VirtualProtect(slot, sizeof(void *), PAGE_READWRITE, &old)) {
                *slot = repl;
                VirtualProtect(slot, sizeof(void *), old, &old);
            }
        }
    }
}

typedef BOOL (WINAPI *pSPVCT)(HANDLE, PVOID, SIZE_T, ULONG, PCFG_CALL_TARGET_INFO);
static void allow_cfg(void *fn)
{
    // a hooked IAT slot is an indirect call: CFG-enabled apps (certutil, powershell, ...)
    // must be told our function is a valid target, or the call is killed.
    static pSPVCT spvct;
    if (!spvct) spvct = (pSPVCT)GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetProcessValidCallTargets");
    if (!spvct) return;
    uintptr_t p = (uintptr_t)fn, base = p & ~(uintptr_t)0xFFF;
    CFG_CALL_TARGET_INFO info = { p - base, CFG_CALL_TARGET_VALID };
    spvct(GetCurrentProcess(), (PVOID)base, 0x1000, 1, &info);
}

static void install_hooks(void)
{
    if (getenv("XENOFS_OFF")) return; // debug: inject the DLL without hooking anything
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    real_cfw = (pCreateFileW)GetProcAddress(k32, "CreateFileW");
    real_cfa = (pCreateFileA)GetProcAddress(k32, "CreateFileA");
    real_rf = (pReadFile)GetProcAddress(k32, "ReadFile");
    real_ch = (pCloseHandle)GetProcAddress(k32, "CloseHandle");
    real_gfaw = (pGetFileAttributesW)GetProcAddress(k32, "GetFileAttributesW");
    real_gfaa = (pGetFileAttributesA)GetProcAddress(k32, "GetFileAttributesA");
    real_gfaew = (pGetFileAttributesExW)GetProcAddress(k32, "GetFileAttributesExW");
    real_gfaea = (pGetFileAttributesExA)GetProcAddress(k32, "GetFileAttributesExA");
    real_cfmw = (pCreateFileMappingW)GetProcAddress(k32, "CreateFileMappingW");
    real_cfma = (pCreateFileMappingA)GetProcAddress(k32, "CreateFileMappingA");
    if (!real_cfw || !real_cfa || !real_rf || !real_ch || !real_gfaw || !real_gfaa ||
        !real_gfaew || !real_gfaea || !real_cfmw || !real_cfma) return;
    allow_cfg((void *)hook_CreateFileW);
    allow_cfg((void *)hook_CreateFileA);
    allow_cfg((void *)hook_ReadFile);
    allow_cfg((void *)hook_CloseHandle);
    allow_cfg((void *)hook_GetFileAttributesW);
    allow_cfg((void *)hook_GetFileAttributesA);
    allow_cfg((void *)hook_GetFileAttributesExW);
    allow_cfg((void *)hook_GetFileAttributesExA);
    allow_cfg((void *)hook_CreateFileMappingW);
    allow_cfg((void *)hook_CreateFileMappingA);
    HMODULE mods[512]; DWORD need = 0;
    if (!EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &need)) return;
    DWORD n = need / sizeof(HMODULE); if (n > 512) n = 512;
    for (DWORD i = 0; i < n; i++) patch_iat(mods[i]);
}

BOOL WINAPI DllMain(HINSTANCE self, DWORD reason, LPVOID reserved)
{
    (void)self; (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) { DisableThreadLibraryCalls(self); InitializeCriticalSection(&g_elock); install_hooks(); }
    return TRUE;
}
