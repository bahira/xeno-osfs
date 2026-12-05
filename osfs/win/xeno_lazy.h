// xeno_lazy.h - lazy paged store for .xeno payloads (Windows user-mode, no admin).
// Pages are decoded only when first touched; the container keeps a page index.
#ifndef XENO_LAZY_H
#define XENO_LAZY_H
#include <stddef.h>

typedef struct XenoLazy XenoLazy;

// pack <in> into a paged container <out>; returns 0 on success.
int xl_pack(const char *in, const char *out, unsigned page_size);
XenoLazy *xl_open(const char *path);
void xl_close(XenoLazy *f);
// random access read; returns bytes read.
size_t xl_read(XenoLazy *f, void *buf, size_t n, long long off);
unsigned long long xl_pages_decoded(const XenoLazy *f);
size_t xl_size(const XenoLazy *f);
unsigned xl_page_count(const XenoLazy *f);

#endif
