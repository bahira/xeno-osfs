# RESULTS — Linux userfaultfd lazy VFS (issue #18)

**Deliverable:** a Linux-only lazy VFS that decodes XENO `.xeno` (XLP1) containers
**on demand** using `userfaultfd`, ported from the Windows lazy page store
(`osfs/win/xeno_lazy.c` + `osfs/win/xenofs_win.c`). Code lives in `osfs/linux/`.

Status: **implemented, built, and validated bit-exact in WSL (Alpine).** Not committed.

---

## 1. What was built

| File | Role |
|---|---|
| `osfs/linux/xeno_uffd.h` | public API (`xlf_pack/open/close/view`, stats) |
| `osfs/linux/xeno_uffd.c` | the lazy VFS: userfaultfd handler + bounded-residency page store |
| `osfs/linux/test_xeno_uffd.c` | deterministic validation harness (bit-exact + fault rate) |
| `osfs/linux/build.sh` | build + run script |

The container format is **XLP1, byte-identical to the Windows `xl_pack`**, so the same
`.xeno` files work on Windows and Linux. Decoding reuses the shared core codec
(`xeno_decompress_auto` from `core/xeno_core.h`) — no new codec.

### Mechanism

1. `xlf_open` `mmap`s the container **read-only** (never fully decoded; works for
   containers larger than RAM) and copies the page-offset table into host order.
2. `xlf_view` `mmap`s an anonymous `PROT_READ|PROT_WRITE` view of the *original* size and
   registers it with a `userfaultfd` (`UFFDIO_REGISTER_MODE_MISSING`), then starts a
   handler thread.
3. On every `UFFD_EVENT_PAGEFAULT` the handler computes the enclosing XENO page, decodes
   it once (`xeno_decompress_auto`) into a cache, and `UFFDIO_COPY`s the faulting 4 KiB
   slice into the view. XENO pages are 32 KiB = 8 system pages, so the first fault decodes
   the page and the next 7 are cache hits.
4. **Bounded residency:** an LRU window caps resident decoded bytes. Eviction =
   `MADV_DONTNEED` on the victim's view pages (verified to re-fault on next touch) + free
   the decoded buffer. A file larger than RAM is served with a flat, bounded footprint.

### Build

```sh
gcc -O2 -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp -Icore \
    -shared -fPIC osfs/linux/xeno_uffd.c -o osfs/linux/libxeno_uffd.so -lm -lpthread
# or:  sh osfs/linux/build.sh [original_file] [window_mb] [gen_mb]
```

(`-mavx2 -mbmi2 -mfma -fopenmp` are required by `core/xeno_core.h`, same as the existing
`libxenofs.so` / `xeno_lazy.c` builds.)

---

## 2. Environment

- **WSL2 Alpine**, kernel `6.18.58.1-microsoft-standard-WSL2`, `gcc (Alpine) 15.2.0`, musl.
- **userfaultfd: available.** `vm.unprivileged_userfaultfd` defaults to `0` on this kernel;
  set to `1` (as root) or use `/dev/userfaultfd` (root-only). Both WSL distros run as root
  here, so the syscall works after `echo 1 > /proc/sys/vm/unprivileged_userfaultfd`.
- No blocker: the full path (syscall → `UFFDIO_API` → `UFFDIO_REGISTER` → fault →
  `UFFDIO_COPY`) was smoke-tested before writing the VFS.

---

## 3. Results (WSL Alpine, measured)

Test data: deterministic pseudo-random (xorshift64) bytes — **incompressible**, so each
32 KiB page is stored by the auto-router (mode 0). This exercises the decode path and the
uffd mechanics; compressed-mode throughput is covered by the existing `libxenofs` suite.
Window = 1 MiB (32 resident XENO pages). Faults are 4 KiB system pages.

| Phase | File | Result | faults | decodes | evictions | cache hit | fault rate |
|---|---|---|---|---|---|---|---|
| sequential | 1 MiB | **BIT-EXACT** (0 mismatch) | 256 | 32 | 0 | 87.5% | 256 /MiB |
| random (4096×4 KiB) | 1 MiB | **BIT-EXACT** (0 mismatch) | 256 | 32 | 0 | 87.5% | 256 /MiB |
| sequential | 8 MiB | **BIT-EXACT** (0 mismatch) | 2048 | 256 | 224 | 87.5% | 256 /MiB |
| random (4096×4 KiB) | 8 MiB | **BIT-EXACT** (0 mismatch) | 7918 | 4016 | 3984 | 49.3% | 989.8 /MiB |

Reading the table (deterministic evidence first):

- **Page-in correctness / bit-exact decode (primary):** every phase returns the original
  bytes exactly — 0 mismatches over 1 MiB and 8 MiB, sequential and random access.
- **Lazy page-in works:** pages are decoded only when first touched. Sequential 8 MiB
  decodes each of the 256 XENO pages exactly once (`decodes=256`) while evicting 224 of
  them as the scan moves forward — residency never exceeds the 1 MiB window.
- **Bounded residency under pressure:** random 8 MiB with the same 1 MiB window thrashes —
  `decodes=4016` (≫ 256 pages) and `evictions=3984`, cache hit drops to 49.3%. This is the
  expected cost of random access against a small window, and it confirms eviction +
  re-fault + re-decode all work.
- **Fault rate (secondary):** 256 faults/MiB is the structural floor (one 4 KiB fault per
  4 KiB read). Cache hit is 87.5% sequential = 7/8, exactly the 32 KiB-page : 4 KiB-page
  ratio. Random access raises the effective fault rate to ~990/MiB via eviction re-faults.

Decode throughput (decoded bytes / phase wall-time, includes uffd round-trip overhead on
this VM): 5–23 MiB/s. This is dominated by per-fault handler latency in WSL, not the codec;
the existing eager `libxenofs` path measures 338 MiB/s–1.7 GiB/s for the codec itself.

---

## 4. Cross-platform interop

`osfs/win/_lazy.xlp` (1 MiB, packed by the **Windows** `xl_pack`, page_size=32768, 32
pages) was opened by the **Linux** `xlf_open` + served through the uffd view (unbounded
window) and compared against `osfs/win/_lazy.raw`:

```
interop: osfs/win/_lazy.xlp vs osfs/win/_lazy.raw
  size=1048576 pages=32 page_size=32768
  faults=256 decodes=32 evictions=0
  BIT-EXACT (Windows container read by Linux uffd VFS)
```

**Bit-exact.** The XLP1 container format is therefore truly cross-platform: a file packed
on Windows is decoded on demand by the Linux userfaultfd VFS with no conversion.

---

## 5. Bug found and fixed during validation

**Hang on close (spurious poll wakeup).** The first version used a *blocking* uffd fd with
`poll(fd, 100ms)`. On WSL, `poll` occasionally reported the fd readable when no message was
queued; the subsequent `read` then blocked forever, so `pthread_join` in `xlf_close` never
returned (observed: handler stuck at `iter=257 poll pr=1` → `read` never returned).
**Fix:** open the uffd fd `O_NONBLOCK` and treat `read` returning `EAGAIN`/`EINTR` as
"no data, keep polling"; also check `revents & POLLIN` before reading. After the fix all
phases complete and shut down cleanly.

---

## 6. Known limits

- **Read-oriented view.** The view is `PROT_READ|PROT_WRITE` but writes are not persisted
  across eviction (`MADV_DONTNEED` discards them). Fine for model/file loading; not a
  writable store.
- **XENO page size must be a multiple of the system page size** (32 KiB containers are the
  norm; enforced in `xlf_view`).
- **LRU eviction is an O(n_pages) scan** per eviction — fine for the tested sizes; a
  clock/heap queue would scale to very large page counts.
- **Container is mmap'd but the offset table is copied to RAM** (4 bytes × n_pages+1);
  negligible, but a 4 GiB/32 KiB container has ~131 k entries (~0.5 MiB).
- **LD_PRELOAD integration not wired.** This delivers the userfaultfd page-in engine + a
  standalone view. Hooking it into `libxenofs.so` (replacing the `PROT_NONE`+`SIGSEGV`
  lazy path of `docs/XENO_OS_lazy.md`) is the natural follow-up; the SIGSEGV path remains
  the no-privilege fallback for kernels with `userfaultfd` disabled.

---

## 7. Reproduce

```sh
echo 1 > /proc/sys/vm/unprivileged_userfaultfd   # or run as root
sh osfs/linux/build.sh                            # builds + runs the 8 MiB test
sh osfs/linux/build.sh - 1 1                      # 1 MiB test, 1 MiB window
sh osfs/linux/build.sh osfs/win/_lazy.raw 1       # against an existing file
```

Exit code 0 iff every byte matched (bit-exact) in both phases.
