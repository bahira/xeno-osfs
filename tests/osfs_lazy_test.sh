#!/usr/bin/env bash
# osfs_lazy_test.sh — batterie XENO-OS v3 « LAZY » : modèles plus gros que la RAM.
#
# Les modèles sont générés DIRECTEMENT en .xeno par tests/xenofs_genpack.c (l'original
# n'est jamais matérialisé) ; le manifeste donne le sha256 du flux virtuel complet +
# des plages échantillons. On lit ensuite le fichier virtuel via LD_PRELOAD avec des
# apps tierces qui utilisent chacune un chemin d'E/S différent :
#   sha256sum (fopen + fread_unlocked) · cat (read) · dd (dup2(fd,0) + close(fd) puis read)
#   python os.pread (__pread64_chk) · python mmap (PROT_NONE + SIGSEGV, fautes à la demande)
# et on vérifie : bit-exact, mémoire bornée (fenêtre punchée), échec bruyant (EIO, jamais
# de zéros silencieux ni de crash) sur conteneur corrompu, errno intact sur fichier absent.
#
#   bash tests/osfs_lazy_test.sh            # petit (CI, ~200 Mo virtuels, < 1 min)
#   BIG=1 bash tests/osfs_lazy_test.sh      # > RAM : XN2G 4180 Mio + XNF2 4400 Mio
#                                           # (≈ 7 Go de disque libre requis)
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
TD=$(mktemp -d)
trap 'rm -rf "$TD"' EXIT
XP="$ROOT/osfs/libxenofs.so"
GP="$TD/genpack"
PASS=0; FAIL=0
# CI : chaque échec devient aussi une annotation GitHub (lisible via l'API, sans le log brut)
gha(){ [ -n "${GITHUB_ACTIONS:-}" ] && printf '::error title=%s::%s\n' "$(basename "$0")" "$(printf '%s' "$*" | head -c 900 | sed 's/%/%25/g' | tr '\n' ' ')"; return 0; }
chk(){ if [ "$1" = "$2" ]; then PASS=$((PASS+1)); echo "  ✅ $3"; else FAIL=$((FAIL+1)); echo "  ❌ $3 (attendu=$1 obtenu=$2)"; gha "$3 (attendu=$1 obtenu=$2)"; fi }

if [ "${BIG:-0}" = 1 ]; then G_MIB=100; Z_MIB=4080; V_MIB=4400; else G_MIB=24; Z_MIB=104; V_MIB=64; fi

echo "== build =="
ARCH="$(uname -m)"
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    ARCH_FLAGS="-O3 -mcpu=native"
    PTE_SIMD=""
else
    ARCH_FLAGS="-O2 -mavx2 -mbmi2 -mfma"
    PTE_SIMD="-mavx2 -mfma"
fi
gcc $ARCH_FLAGS -fopenmp -shared -fPIC osfs/libxenofs.c -o "$XP" -ldl -lm || { echo "❌ build libxenofs.so"; exit 1; }
gcc $ARCH_FLAGS tests/xenofs_genpack.c -o "$GP" -lm || { echo "❌ build genpack"; exit 1; }

echo "== génération (sans matérialiser l'original) =="
"$GP" xn2g-mix "$TD/m.bin.xeno" "$TD/m.man" "$G_MIB" "$Z_MIB" >/dev/null || { echo "❌ genpack xn2g"; exit 1; }
"$GP" xnf2-gauss "$TD/v.gguf.xeno" "$TD/v.man" "$V_MIB" >/dev/null || { echo "❌ genpack xnf2"; exit 1; }
MT=$(awk '/^TOTAL/{print $2}' "$TD/m.man"); VT=$(awk '/^TOTAL/{print $2}' "$TD/v.man")
echo "  XN2G : $((G_MIB+Z_MIB)) Mio virtuels -> $(stat -c %s "$TD/m.bin.xeno") o ; XNF2 : $V_MIB Mio virtuels -> $(stat -c %s "$TD/v.gguf.xeno") o"
export XENO_OS_LAZY_MIN=0       # force le mode lazy quelle que soit la taille
export XENO_OS_LAZY_WINDOW_MB=8 # budget de résidence par fichier (défaut 64) : petit pour vérifier la borne
cat > "$TD/stdio_getc.c" <<'EOF'
// lit le fichier OCTET PAR OCTET via getc (stdio pur), avec un aller-retour fseek/ftell
#include <stdio.h>
#include <stdint.h>
#include "sha256mini.h"
int main(int c, char **v) {
    (void)c; FILE *f = fopen(v[1], "rb"); if (!f) { perror("fopen"); return 1; }
    if (fseek(f, 12345, SEEK_SET) || ftell(f) != 12345 || getc(f) == EOF) return 2;
    rewind(f);
    sha256_ctx h; sha256_init(&h); int ch; uint8_t b;
    while ((ch = getc(f)) != EOF) { b = (uint8_t)ch; sha256_update(&h, &b, 1); }
    if (ferror(f)) return 3;
    uint8_t d[32]; char x[65]; sha256_final(&h, d); sha256_hex(d, x); puts(x); fclose(f); return 0;
}
EOF
gcc -O2 -I tests "$TD/stdio_getc.c" -o "$TD/stdio_getc" || { echo "❌ build stdio_getc"; exit 1; }
cat > "$TD/kcopy.c" <<'EOF'
// copies côté noyau depuis le fichier : splice (uutils cat), copy_file_range (GNU cat), sendfile
// mode s|c|f : splice->pipe | copy_file_range->fichier | sendfile avec offset explicite
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/sendfile.h>
#include "sha256mini.h"
int main(int c, char **v) {
    (void)c; int in = open(v[1], O_RDONLY); if (in < 0) { perror("open"); return 1; }
    char m = v[2][0]; sha256_ctx h; sha256_init(&h); static uint8_t b[1 << 16]; ssize_t r;
    if (m == 's') {                       // splice fd -> pipe, puis lecture du pipe
        int p[2]; if (pipe(p)) return 2;
        while ((r = splice(in, NULL, p[1], NULL, 1 << 16, 0)) > 0)
            for (ssize_t got = 0; got < r; ) { ssize_t k = read(p[0], b, (size_t)(r - got)); if (k <= 0) return 3; sha256_update(&h, b, (size_t)k); got += k; }
        if (r < 0) { perror("splice"); return 4; }
    } else if (m == 'c' || m == 'f') {    // copy_file_range / sendfile(offset) -> fichier temporaire
        char t[] = "/tmp/kcopyXXXXXX"; int o = mkstemp(t); unlink(t); off_t off = 0;
        while ((r = (m == 'c') ? copy_file_range(in, NULL, o, NULL, 1 << 20, 0) : sendfile(o, in, &off, 1 << 20)) > 0) {}
        if (r < 0) { perror("copy"); return 4; }
        if (m == 'f' && lseek(in, 0, SEEK_CUR) != 0) return 5;   // offset explicite : position de in intacte
        lseek(o, 0, SEEK_SET); while ((r = read(o, b, sizeof b)) > 0) sha256_update(&h, b, (size_t)r);
    } else return 9;
    uint8_t d[32]; char x[65]; sha256_final(&h, d); sha256_hex(d, x); puts(x); return 0;
}
EOF
gcc -O2 -I tests "$TD/kcopy.c" -o "$TD/kcopy" || { echo "❌ build kcopy"; exit 1; }

echo "== XN2G : lecture séquentielle par des apps tierces =="
chk "$MT" "$(LD_PRELOAD=$XP sha256sum "$TD/m.bin" | cut -d' ' -f1)" "sha256sum (fopen -> flux fopencookie)"
chk "$MT" "$(LD_PRELOAD=$XP cat "$TD/m.bin" | sha256sum | cut -d' ' -f1)" "cat (read)"
chk "$MT" "$(LD_PRELOAD=$XP dd if="$TD/m.bin" bs=131072 2>/dev/null | sha256sum | cut -d' ' -f1)" "dd (dup2 + close du fd d'origine)"
chk "$MT" "$(LD_PRELOAD=$XP "$TD/stdio_getc" "$TD/m.bin")" "stdio octet par octet (getc + fseek/ftell)"
chk "$MT" "$(LD_PRELOAD=$XP "$TD/kcopy" "$TD/m.bin" s)" "splice -> pipe (uutils cat)"
chk "$MT" "$(LD_PRELOAD=$XP "$TD/kcopy" "$TD/m.bin" c)" "copy_file_range -> fichier (GNU cat récent)"
chk "$MT" "$(LD_PRELOAD=$XP "$TD/kcopy" "$TD/m.bin" f)" "sendfile (offset explicite, position intacte)"
if [ "${BIG:-0}" = 1 ]; then echo "  ⏭  eager (XENO_OS_LAZY=0) non testé en BIG : matérialiser > RAM est impossible par construction"
else chk "$MT" "$(XENO_OS_LAZY=0 LD_PRELOAD=$XP sha256sum "$TD/m.bin" | cut -d' ' -f1)" "eager (XENO_OS_LAZY=0) identique"; fi

echo "== XN2G : pread aléatoire + mémoire bornée =="
R=$(LD_PRELOAD=$XP python3 - "$TD/m.bin" "$TD/m.man" <<'EOF'
import os, sys, hashlib
f = os.open(sys.argv[1], os.O_RDONLY)
man = [l.split() for l in open(sys.argv[2])]
ok = all(hashlib.sha256(os.pread(f, int(n), int(o))).hexdigest() == h for t, o, n, h in (m for m in man if m[0] == 'RANGE'))
# lecture complète par pas de 1 Mio, en relevant l'espace réellement alloué dans le memfd
h = hashlib.sha256(); pos = 0; peak = 0
while True:
    d = os.pread(f, 1 << 20, pos)
    if not d: break
    h.update(d); pos += len(d)
    peak = max(peak, os.fstat(f).st_blocks * 512)
tot = [m[1] for m in man if m[0] == 'TOTAL'][0]
print("ok" if ok else "ranges-ko", "ok" if h.hexdigest() == tot else "total-ko", peak >> 20)
EOF
)
set -- $R
chk ok "${1:-}" "pread : plages échantillons du manifeste"
chk ok "${2:-}" "pread : flux complet bit-exact"
[ "${3:-999}" -le 16 ] && chk ok ok "memfd borné : pic alloué ${3} Mio pour $((G_MIB+Z_MIB)) Mio lus (budget 8 Mio)" \
                       || chk "<=16" "${3:-?}" "memfd borné (Mio alloués)"

echo "== XN2G : 4 threads concurrents (même fd, pread) =="
chk ok "$(LD_PRELOAD=$XP python3 - "$TD/m.bin" "$TD/m.man" <<'EOF'
import os, sys, hashlib, threading
f = os.open(sys.argv[1], os.O_RDONLY)
rng = [l.split() for l in open(sys.argv[2]) if l.startswith('RANGE')]
bad = []
def w(k):
    for i in range(20):
        _, o, n, h = rng[(i + k) % len(rng)]
        if hashlib.sha256(os.pread(f, int(n), int(o))).hexdigest() != h: bad.append(k)
ts = [threading.Thread(target=w, args=(k,)) for k in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
print("ok" if not bad else "ko")
EOF
)" "4 lecteurs concurrents bit-exact"

echo "== XNF2 (v7 BF16) : mmap paresseux (PROT_NONE + SIGSEGV) =="
R=$(LD_PRELOAD=$XP python3 - "$TD/v.gguf" "$TD/v.man" <<'EOF'
import os, sys, mmap, hashlib
f = os.open(sys.argv[1], os.O_RDONLY); n = os.fstat(f).st_size
m = mmap.mmap(f, n, prot=mmap.PROT_READ)
man = [l.split() for l in open(sys.argv[2])]
ok = all(hashlib.sha256(m[int(o):int(o)+int(L)]).hexdigest() == h for t, o, L, h in (x for x in man if x[0] == 'RANGE'))
h = hashlib.sha256(); C = 1 << 20; peak = 0
for i in range(0, n, C):
    h.update(m[i:i+C])
    if (i >> 20) % 4 == 0: peak = max(peak, os.fstat(f).st_blocks * 512)
tot = [x[1] for x in man if x[0] == 'TOTAL'][0]
print("ok" if ok else "ranges-ko", "ok" if h.hexdigest() == tot else "total-ko", peak >> 20)
EOF
)
set -- $R
chk ok "${1:-}" "mmap : plages échantillons"
chk ok "${2:-}" "mmap : $V_MIB Mio complets bit-exact"
[ "${3:-999}" -le 16 ] && chk ok ok "memfd borné sous mmap : pic ${3} Mio pour $V_MIB Mio balayés (budget 8 Mio)" || chk "<=16" "${3:-?}" "memfd borné sous mmap (Mio)"
chk "$VT" "$(LD_PRELOAD=$XP sha256sum "$TD/v.gguf" | cut -d' ' -f1)" "XNF2 sha256sum (read lazy)"

echo "== XNF2 shift=1 (BF16 désaligné, frontières d'unités hors pages) : mmap + évictions =="
gcc $ARCH_FLAGS -fopenmp osfs/xenofs_pack.c -o "$TD/xenofs_pack" -lm || { echo "❌ build xenofs_pack"; exit 1; }
python3 - "$TD/odd.bin" <<'EOF'
import random, array, sys
random.seed(7); n = 3 * 1024 * 1024 + 777                  # ~6 Mio de BF16 gaussien sigma=0.02
f32 = array.array('f', (random.gauss(0, 0.02) for _ in range(n))).tobytes()
bf = bytearray(2 * n); bf[0::2] = f32[2::4]; bf[1::2] = f32[3::4]
open(sys.argv[1], 'wb').write(b'\x5a' + bf)                 # 1 octet d'en-tête -> flux BF16 impair
EOF
OT=$(sha256sum "$TD/odd.bin" | cut -d' ' -f1)
"$TD/xenofs_pack" "$TD/odd.bin" "$TD/odd.bin.xeno" >/dev/null && rm "$TD/odd.bin"
chk "XNF2 shift=1" "$(python3 -c "import sys; d=open(sys.argv[1],'rb').read(6); print(d[:4].decode(), 'shift=%d' % d[5])" "$TD/odd.bin.xeno")" "packer : conteneur XNF2 shift=1"
chk ok "$(XENO_OS_LAZY_WINDOW_MB=1 LD_PRELOAD=$XP python3 - "$TD/odd.bin" "$OT" <<'EOF'
import os, sys, mmap, hashlib, random
f = os.open(sys.argv[1], os.O_RDONLY); n = os.fstat(f).st_size
m = mmap.mmap(f, n, prot=mmap.PROT_READ)
ref = os.pread(f, n, 0)                                   # lecture complète (chemin read)
random.seed(3); ok = hashlib.sha256(ref).hexdigest() == sys.argv[2]
for _ in range(3000):                                     # accès aléatoires à cheval sur unités/pages
    o = random.randrange(0, n - 70000); L = random.choice((1, 7, 4095, 4097, 32769, 65537))
    ok &= m[o:o+L] == ref[o:o+L]
h = hashlib.sha256()
for i in range(0, n, 1 << 20): h.update(m[i:i + (1 << 20)])
print("ok" if ok and h.hexdigest() == sys.argv[2] else "ko")
EOF
)" "mmap lazy shift=1 : 3000 accès aléatoires + balayage complet bit-exact (budget 1 Mio)"
chk "$OT" "$(XENO_OS_LAZY_WINDOW_MB=1 LD_PRELOAD=$XP "$TD/stdio_getc" "$TD/odd.bin")" "stdio getc shift=1"

echo "== échec bruyant : conteneur corrompu =="
python3 - "$TD/m.bin.xeno" "$TD/c.bin.xeno" <<'EOF'
import struct, sys
d = bytearray(open(sys.argv[1], 'rb').read())
n = struct.unpack_from('<I', d, 16)[0]
o = struct.unpack_from('<Q', d, 20 + 8 * 5)[0] + 40       # chunk 5 (gaussien) : 64 octets brouillés
for i in range(64): d[o + i] ^= 0xA5
open(sys.argv[2], 'wb').write(d)
EOF
R=$(LD_PRELOAD=$XP python3 - "$TD/c.bin" <<'EOF'
import os, sys, errno
f = os.open(sys.argv[1], os.O_RDONLY)
a = len(os.pread(f, 4096, 0)) == 4096
try: os.pread(f, 4096, 5 * 2 * 1024 * 1024); b = "pas-d-erreur"
except OSError as e: b = "EIO" if e.errno == errno.EIO else e.strerror
c = len(os.pread(f, 4096, 7 * 2 * 1024 * 1024)) == 4096
print("ok" if a else "ko", b, "ok" if c else "ko")
EOF
)
set -- $R
chk "ok EIO ok" "$*" "lazy : chunk corrompu -> EIO, chunks sains toujours lisibles, pas de crash"
LD_PRELOAD=$XP sha256sum "$TD/c.bin" >/dev/null 2>&1; rc=$?
chk 1 "$rc" "sha256sum sur conteneur corrompu : erreur propre (exit 1, pas de segfault)"
chk EIO "$(XENO_OS_LAZY=0 LD_PRELOAD=$XP python3 -c "
import os, errno, sys
try: os.open(sys.argv[1], os.O_RDONLY); print('ouvert')
except OSError as e: print('EIO' if e.errno == errno.EIO else e.strerror)" "$TD/c.bin")" "eager : open d'un conteneur XN2G corrompu -> EIO"
python3 - "$TD/v.gguf.xeno" "$TD/cv.gguf.xeno" <<'EOF'
import struct, sys
d = bytearray(open(sys.argv[1], 'rb').read())
o = struct.unpack_from('<Q', d, 24 + 8)[0]                 # bloc 1 de XNF2
struct.pack_into('<III', d, o + 16, 12, 24604, 0)         # n_exc=12 valide, on brouille le 1er index d'exception
struct.pack_into('<H', d, o + 24604, 65000)               # idx >= 16384 -> doit échouer en EIO sans stack smash
open(sys.argv[2], 'wb').write(d)
EOF
chk EIO "$(XENO_OS_LAZY=0 LD_PRELOAD=$XP python3 -c "
import os, errno, sys
try: os.open(sys.argv[1], os.O_RDONLY); print('ouvert')
except OSError as e: print('EIO' if e.errno == errno.EIO else e.strerror)" "$TD/cv.gguf")" "eager OpenMP : XNF2 corrompu -> EIO (sans segfault)"
timeout 60 env LD_PRELOAD=$XP python3 -c "
import os, mmap, sys
f = os.open(sys.argv[1], os.O_RDONLY); m = mmap.mmap(f, os.fstat(f).st_size, prot=mmap.PROT_READ)
m[0]; m[5 * 2 * 1024 * 1024 + 100]" "$TD/c.bin" 2>/dev/null; rc=$?
chk 135 "$rc" "mmap sur chunk corrompu : SIGBUS immédiat (pas de boucle de fautes)"
chk ENOENT "$(LD_PRELOAD=$XP python3 -c "
import os, errno
try: os.open('$TD/absent.bin', os.O_RDONLY); print('ouvert')
except OSError as e: print('ENOENT' if e.errno == errno.ENOENT else e.strerror)")" "fichier absent : errno ENOENT préservé"

echo "== XENO-PTE (M1) : adaptateurs mmap zéro-copie =="
if gcc -O2 -Wall -Wextra -Werror $PTE_SIMD -I osfs tests/test_xeno_pte_adapter.c -o "$TD/test_xeno_pte" 2>"$TD/pte.err" && "$TD/test_xeno_pte" >"$TD/pte.out" 2>&1; then
    cat "$TD/pte.out"
    chk ok ok "XENO-PTE : 0-bit diff + Private_Dirty=0 kB + CRC32C guards"
else
    cat "$TD/pte.err" "$TD/pte.out" 2>/dev/null
    chk ok ko "XENO-PTE : 0-bit diff + Private_Dirty=0 kB + CRC32C guards"
fi

echo "== XENO-LAZARUS (M2) : réparation CRC-32C GF(2) + MITM + XENO_OS_HEAL=1 =="
if gcc -O2 -Wall -Wextra -Werror -I core tests/test_xeno_crc32c_heal.c -o "$TD/test_xeno_heal" 2>"$TD/heal.err" && "$TD/test_xeno_heal" >"$TD/heal.out" 2>&1; then
    cat "$TD/heal.out"
    chk ok ok "XENO-LAZARUS : Gauss 4B + MITM 256^4 bit-exact"
else
    cat "$TD/heal.err" "$TD/heal.out" 2>/dev/null
    chk ok ko "XENO-LAZARUS : Gauss 4B + MITM 256^4 bit-exact"
fi

python3 - <<'PY' "$TD/heal_raw.bin"
import sys
n = 128 * 1024
buf = bytearray(((i * 73) ^ (i >> 5) ^ 0x5A) & 0xFF for i in range(n))
with open(sys.argv[1], "wb") as f:
    f.write(buf)
PY
HEAL_SHA=$(sha256sum "$TD/heal_raw.bin" | cut -d' ' -f1)
"$TD/xenofs_pack" "$TD/heal_raw.bin" "$TD/heal_raw.bin.xeno" >/dev/null && rm -f "$TD/heal_raw.bin"
python3 - <<'PY' "$TD/heal_raw.bin.xeno" "$TD/heal_raw.bin.xeno.crc32c"
import sys
src, side = sys.argv[1], sys.argv[2]
data = bytearray(open(src, "rb").read())
def crc32c(b):
    c = 0xFFFFFFFF
    for byte in b:
        c ^= byte
        for _ in range(8):
            c = (c >> 1) ^ (0x82F63B78 if (c & 1) else 0)
    return c ^ 0xFFFFFFFF
orig_crc = crc32c(data)
off = 128
if len(data) > off + 16:
    data[off:off+4] = b"\x00\x00\x00\x00"
open(src, "wb").write(data)
open(side, "w").write(f"{orig_crc:08x} {off} {off+1} {off+2} {off+3}\n")
PY
chk "$HEAL_SHA" "$(LD_PRELOAD=$XP XENO_OS_HEAL=1 XENO_OS_LAZY=0 sha256sum "$TD/heal_raw.bin" 2>/dev/null | cut -d' ' -f1)" "XENO-LAZARUS E2E : LD_PRELOAD XENO_OS_HEAL=1 restaure SHA-256 exact"

echo
echo "== BILAN LAZY : $PASS ✅ / $FAIL ❌ =="
[ "$FAIL" = 0 ]
