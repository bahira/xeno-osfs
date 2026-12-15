// xeno_uffd.h - Linux userfaultfd lazy VFS for XENO .xeno (XLP1) containers.
//
// The app mmaps a virtual view of the packed file; every page fault inside the
// view is intercepted by a userfaultfd handler thread that decodes the matching
// XENO page (xeno_decompress_auto) and UFFDIO_COPYs it in. Decoding is therefore
// strictly on-demand: bytes are produced only when first touched, in access order.
//
// Residency is bounded by an LRU window: when the resident decoded budget is
// exceeded the least-recently-used XENO page is evicted with MADV_DONTNEED (which
// re-faults on next touch) and its decoded buffer freed. A file larger than RAM can
// thus be served with a flat, bounded decoded footprint.
//
// Container format is XLP1, byte-identical to osfs/win/xeno_lazy.c, so the same
// .xeno files work on Windows and Linux. Linux-only (userfaultfd, kernel >= 4.3;
// unprivileged use needs vm.unprivileged_userfaultfd=1 or root + /dev/userfaultfd).
//
// Build (from repo root):
//   gcc -O2 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -Icore -shared -fPIC \
//       osfs/linux/xeno_uffd.c -o osfs/linux/libxeno_uffd.so -lm -lpthread
#ifndef XENO_UFFD_H
#define XENO_UFFD_H
#include <stddef.h>

typedef struct XenoUffd XenoUffd;

// Pack <in> into a paged XLP1 container <out>; returns 0 on success.
// page_size must be a multiple of the system page size (e.g. 32768).
int xlf_pack(const char *in, const char *out, unsigned page_size);

// Open a XLP1 container (mmap read-only; the container is never fully decoded).
// Returns NULL on error / bad magic.
XenoUffd *xlf_open(const char *path);
void xlf_close(XenoUffd *x);

// Map a lazy virtual view of size xlf_size(x). Registers a userfaultfd and starts
// the handler thread; pages decode on first touch. window_bytes is the max resident
// decoded bytes (0 = unbounded). Returns the view pointer, or MAP_FAILED.
// The view is PROT_READ|PROT_WRITE but intended for reading: writes are not
// persisted across eviction.
void *xlf_view(XenoUffd *x, size_t window_bytes);

// Stats (handler-thread counters; read-only snapshots).
unsigned long long xlf_faults(const XenoUffd *x);    // uffd page-fault events handled
unsigned long long xlf_decodes(const XenoUffd *x);   // XENO pages actually decoded
unsigned long long xlf_evictions(const XenoUffd *x); // XENO pages evicted (MADV_DONTNEED)
size_t xlf_size(const XenoUffd *x);                  // original (unpacked) file size
unsigned xlf_page_count(const XenoUffd *x);          // number of XENO pages
unsigned xlf_page_size(const XenoUffd *x);           // XENO page size in bytes

#endif // XENO_UFFD_H
