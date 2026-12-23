#!/usr/bin/env bash
# osfs_test.sh — batterie XENO-OS v2 : pack -> rm -> lecture transparente par des
# apps tierces, bit-exact (memcmp/sha256), tous conteneurs (v7 XNF2, XN2G, XN27).
#
# Pré-requis : gcc (AVX2), python3. Exécution : bash tests/osfs_test.sh
# Sortie : 0 si tout passe. Build les outils si absents.
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"
TD=$(mktemp -d)
trap 'rm -rf "$TD"' EXIT
XP="$ROOT/osfs/libxenofs.so"
PK="$ROOT/osfs/xenofs_pack"
PASS=0; FAIL=0
# CI : chaque échec devient aussi une annotation GitHub (lisible via l'API, sans le log brut)
gha(){ [ -n "${GITHUB_ACTIONS:-}" ] && printf '::error title=%s::%s\n' "$(basename "$0")" "$(printf '%s' "$*" | head -c 900 | sed 's/%/%25/g' | tr '\n' ' ')"; return 0; }
chk(){ if [ "$1" = "$2" ]; then PASS=$((PASS+1)); echo "  ✅ $3"; else FAIL=$((FAIL+1)); echo "  ❌ $3 (attendu=$1 obtenu=$2)"; gha "$3 (attendu=$1 obtenu=$2)"; fi }

echo "== build =="
ARCH="$(uname -m)"
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    ARCH_FLAGS="-O3 -mcpu=native"
else
    ARCH_FLAGS="-O2 -mavx2 -mbmi2 -mfma"
fi
gcc $ARCH_FLAGS -fopenmp -shared -fPIC osfs/libxenofs.c -o "$XP" -ldl -lm 2>"$TD/cc.err" || { echo "❌ build libxenofs.so"; cat "$TD/cc.err"; gha "build libxenofs.so: $(grep -m3 error "$TD/cc.err")"; exit 1; }
gcc $ARCH_FLAGS -fopenmp osfs/xenofs_pack.c -o "$PK" -lm 2>"$TD/cc.err" || { echo "❌ build xenofs_pack"; cat "$TD/cc.err"; gha "build xenofs_pack: $(grep -m3 error "$TD/cc.err")"; exit 1; }
cat > "$TD/probe.c" <<'EOF'
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <string.h>
int main(int c,char**v){int fd=open(v[1],O_RDONLY); if(fd<0){perror("open");return 1;}
 struct stat st; if(fstat(fd,&st)!=0)return 2; unsigned char*m=mmap(0,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
 if(m==MAP_FAILED)return 3; unsigned long h=0; for(long i=0;i<st.st_size;i++)h=h*31+m[i];
 printf("%ld %08lx\n",(long)st.st_size,h); return 0;}
EOF
gcc -O2 "$TD/probe.c" -o "$TD/probe" || { echo "❌ build probe"; exit 1; }

echo "== fixtures =="
# GGUF synthétique conforme (magic GGUF, données alignées 32, tenseur BF16 gaussien)
python3 - "$TD/gguf_bf16.bin" <<'EOF'
import struct, math, sys
st=999
def rnd():
    global st
    st^=(st<<13)&0xFFFFFFFF; st^=st>>17; st^=(st<<5)&0xFFFFFFFF; return st
def grn():
    u=(rnd()+1)/4294967296; v=(rnd()+1)/4294967296
    return math.sqrt(-2*math.log(u))*math.cos(6.2831853*v)
h=b'GGUF'+struct.pack('<I',3)+struct.pack('<Q',1)+struct.pack('<Q',1)
h+=struct.pack('<I',10)+b'general.arch'+struct.pack('<I',4)+struct.pack('<f',1.0)
h+=struct.pack('<Q',1)+struct.pack('<I',9)+b'weights.u16'+struct.pack('<I',4)+struct.pack('<Q',4*1024*1024*2)
h+=b'\x00'*((32-len(h)%32)%32)
d=bytearray(4*1024*1024*2)
for i in range(4*1024*1024):
    x=grn()*0.02; u=struct.unpack('<I',struct.pack('<f',x))[0]
    w=((u+(rnd()&1))>>16)&0xFFFF; d[2*i]=w&0xFF; d[2*i+1]=w>>8
open(sys.argv[1],'wb').write(h+bytes(d))
EOF
head -c 2097152 /dev/urandom > "$TD/rnd.bin"
cp README.md "$TD/doc.md"

echo "== v7 (XNF2) : GGUF BF16 =="
HB=$(sha256sum "$TD/gguf_bf16.bin"|cut -d' ' -f1)
MB=$("$TD/probe" "$TD/gguf_bf16.bin")
"$PK" "$TD/gguf_bf16.bin" "$TD/gguf_bf16.bin.xeno" >/dev/null && rm "$TD/gguf_bf16.bin"
chk "$HB" "$(LD_PRELOAD=$XP sha256sum "$TD/gguf_bf16.bin"|cut -d' ' -f1)" "sha256 après rm (fichier virtuel)"
chk "$(echo "$MB"|awk '{print $1}')" "$(LD_PRELOAD=$XP "$TD/probe" "$TD/gguf_bf16.bin"|awk '{print $1}')" "taille vue par app C (mmap)"
chk "$(echo "$MB"|awk '{print $2}')" "$(LD_PRELOAD=$XP "$TD/probe" "$TD/gguf_bf16.bin"|awk '{print $2}')" "checksum mmap C"
chk "OK" "$(LD_PRELOAD=$XP python3 -c "
import mmap, hashlib, sys
g=open('$TD/gguf_bf16.bin','rb'); m=mmap.mmap(g.fileno(),0,access=mmap.ACCESS_READ)
print('OK' if hashlib.sha256(m).hexdigest()=='$HB' else 'KO')")" "python mmap bit-exact"
chk "OK" "$(LD_PRELOAD=$XP python3 -c "
import os, hashlib
d=os.open('$TD', os.O_RDONLY); f=os.open('gguf_bf16.bin', os.O_RDONLY, dir_fd=d)
print('OK' if hashlib.sha256(os.pread(f, 8420000, 0)).hexdigest()=='$HB' else 'KO')")" "openat(dirfd) bit-exact"
chk "8388704" "$(LD_PRELOAD=$XP stat -c %s "$TD/gguf_bf16.bin")" "statx (stat)"
chk "8388704" "$(LD_PRELOAD=$XP ls -l "$TD/gguf_bf16.bin"|awk '{print $5}')" "statx (ls -l)"
chk "OK" "$(diff -q <(LD_PRELOAD=$XP cat "$TD/gguf_bf16.bin") <(LD_PRELOAD=$XP python3 -c "
import sys; sys.stdout.buffer.write(open('$TD/gguf_bf16.bin','rb').read())") >/dev/null 2>&1 && echo OK || echo KO)" "cat pipe"
H4=$(for i in 1 2 3 4; do LD_PRELOAD=$XP sha256sum "$TD/gguf_bf16.bin" 2>/dev/null & done; wait)
[ "$(echo "$H4"|grep -c "$HB")" = 4 ] && chk ok ok "4 lecteurs concurrents" || chk ok ko "4 lecteurs concurrents"

echo "== v7 (XNF2) : fichier .bf16 brut =="
head -c 8388608 /dev/urandom > "$TD/w.bf16"   # aléatoire -> v7 refusé -> XN2G ; fixture v7 dédiée :
python3 - "$TD/weights.bf16" <<'EOF'
import struct, math, sys
st=7
def rnd():
    global st
    st^=(st<<13)&0xFFFFFFFF; st^=st>>17; st^=(st<<5)&0xFFFFFFFF; return st
def grn():
    u=(rnd()+1)/4294967296; v=(rnd()+1)/4294967296
    return math.sqrt(-2*math.log(u))*math.cos(6.2831853*v)
d=bytearray(4*1024*1024*2)
for i in range(4*1024*1024):
    x=grn()*0.02; u=struct.unpack('<I',struct.pack('<f',x))[0]
    w=((u+(rnd()&1))>>16)&0xFFFF; d[2*i]=w&0xFF; d[2*i+1]=w>>8
open(sys.argv[1],'wb').write(bytes(d))
EOF
HW=$(sha256sum "$TD/weights.bf16"|cut -d' ' -f1)
"$PK" "$TD/weights.bf16" "$TD/weights.bf16.xeno" >/dev/null && rm "$TD/weights.bf16"
chk "$HW" "$(LD_PRELOAD=$XP sha256sum "$TD/weights.bf16"|cut -d' ' -f1)" "v7 bf16 sha256 après rm"

echo "== XN2G générique : aléatoire incompressible =="
HR=$(sha256sum "$TD/rnd.bin"|cut -d' ' -f1)
"$PK" "$TD/rnd.bin" "$TD/rnd.bin.xeno" >/dev/null && rm "$TD/rnd.bin"
chk "$HR" "$(LD_PRELOAD=$XP sha256sum "$TD/rnd.bin"|cut -d' ' -f1)" "XN2G random sha256 après rm"
chk "2097152" "$(LD_PRELOAD=$XP stat -c %s "$TD/rnd.bin")" "XN2G statx"

echo "== XN27 monolithique =="
if [ -f cli/xeno.c ]; then
    gcc $ARCH_FLAGS cli/xeno.c cli/xeno_bf16.c cli/miniz/miniz.c cli/miniz/miniz_tdef.c cli/miniz/miniz_tinfl.c usecases/part3/external/unified4k_selfspec.c -DUNIFIED4K_LIB -o "$TD/xeno" -lm
else
    gcc $ARCH_FLAGS -Icore tests/xn27_pack.c -o "$TD/xeno" -lm
fi
HL=$(sha256sum README.md|cut -d' ' -f1)
"$TD/xeno" c "$TD/doc.md" "$TD/doc.md.xeno" >/dev/null && rm "$TD/doc.md"
chk "$HL" "$(LD_PRELOAD=$XP sha256sum "$TD/doc.md"|cut -d' ' -f1)" "XN27 mono sha256 après rm"

echo "== XNF2 : taille paire décalée d'un octet (régression : dernier octet perdu) =="
python3 - "$TD/even.bin" <<'PY'
import struct, random, sys
r = random.Random(3); n = 2_200_000
# BF16 réalistes précédés d'un octet : l'alignement impair est le meilleur, mais la taille est PAIRE
ws = b''.join(struct.pack('<H', (0x3c00 + int(r.gauss(0, 40))) & 0xffff) for _ in range(n))
open(sys.argv[1], 'wb').write(b'\x07' + ws + b'\x99')
PY
HE=$(sha256sum "$TD/even.bin"|cut -d' ' -f1)
"$PK" "$TD/even.bin" "$TD/even.bin.xeno" >/dev/null && mv "$TD/even.bin" "$TD/even.orig"
chk "$HE" "$(LD_PRELOAD=$XP sha256sum "$TD/even.bin"|cut -d' ' -f1)" "taille paire : bit-exact (dernier octet conservé)"
# conteneur d'un ancien packer : shift=1 + (orig - shift) impair -> refusé (EIO), jamais une donnée tronquée
python3 - "$TD/even.bin.xeno" "$TD/old.bin.xeno" <<'PY'
import struct, sys
d = bytearray(open(sys.argv[1], 'rb').read())
if d[:4] == b'XNF2': d[5] = 1 - d[5]          # inverse le shift -> parité (orig - shift) invalide
else:                                         # XN2G : fabrique un entête XNF2 incohérent minimal
    d = bytearray(b'XNF2' + bytes([2, 1, 0, 0]) + struct.pack('<QQ', 65536, 2) + bytes(64))
open(sys.argv[2], 'wb').write(d)
PY
LD_PRELOAD=$XP cat "$TD/old.bin" >/dev/null 2>"$TD/old.err"; RC=$?
chk "1:EIO" "$RC:$(grep -o 'Input/output error' "$TD/old.err" | head -1 | sed 's/Input\/output error/EIO/')" "XNF2 (orig-shift) impair -> EIO"

echo "== sondes d'API (Rust std / uutils coreutils) =="
cat > "$TD/statx_probe.c" <<'EOF'
// Rust std détecte statx par statx(0, NULL, 0, STATX_ALL, NULL) et attend EFAULT (pas un crash)
#define _GNU_SOURCE
#include <fcntl.h>
#include <errno.h>
#include <stdio.h>
#include <sys/stat.h>
int main(void) {
    int r = statx(0, NULL, 0, STATX_ALL, NULL); int e = errno;
    struct statx sx; int r2 = statx(0, "", AT_EMPTY_PATH, STATX_SIZE, &sx);   // stdin, chemin vide
    printf("%d:%s:%d\n", r, e == EFAULT ? "EFAULT" : "autre", r2);
    return 0;
}
EOF
gcc -O2 "$TD/statx_probe.c" -o "$TD/statx_probe" 2>/dev/null
chk "-1:EFAULT:0" "$(LD_PRELOAD=$XP "$TD/statx_probe" < /dev/null)" "statx(0, NULL) -> EFAULT ; statx(fd, \"\", AT_EMPTY_PATH) ok"

echo "== passthrough écriture =="
LD_PRELOAD=$XP bash -c "echo probe > $TD/w.txt && cat $TD/w.txt" | grep -q probe && chk ok ok "O_CREAT/écriture intactes" || chk ok ko "O_CREAT/écriture intactes"

echo ""
echo "== BILAN : $PASS ✅ / $FAIL ❌ =="
[ "$FAIL" = 0 ]
