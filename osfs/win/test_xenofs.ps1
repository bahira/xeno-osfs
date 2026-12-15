# test_xenofs.ps1 - build + end-to-end test of the Windows transparent VFS.
# Needs MinGW gcc on PATH (or $env:MINGW), and Python for the read/stat/mmap tests.
$ErrorActionPreference = 'Stop'
$gcc = if ($env:MINGW) { $env:MINGW } else { 'gcc' }
Set-Location $PSScriptRoot
$py = if ($env:pythonLocation -and (Test-Path "$env:pythonLocation\python.exe")) {
    "$env:pythonLocation\python.exe"
} else {
    $c = Get-Command python -ErrorAction SilentlyContinue
    if ($c -and $c.Source -notlike '*WindowsApps*') { $c.Source } else { 'C:\Python310\python.exe' }
}
if (-not (Test-Path $py)) { throw "Python executable not found: $py" }

# build DLL, launcher, and CLI packers if absent
& $gcc -O2 -mavx2 -mbmi2 -mfma -shared -I..\..\core -o xenofs.dll xenofs_win.c -lpsapi
if ($LASTEXITCODE) { throw 'dll build failed' }
& $gcc -O2 -o xenofs.exe xenofs_launcher.c
if ($LASTEXITCODE) { throw 'launcher build failed' }

New-Item -ItemType Directory -Force ..\..\bin | Out-Null
if (-not (Test-Path ..\..\bin\xeno.exe)) {
    & $gcc -O2 -mavx2 -mbmi2 -mfma -I..\..\core ..\..\tests\xn27_pack.c -o ..\..\bin\xeno.exe -lm
    if ($LASTEXITCODE) { throw 'xeno.exe (xn27_pack) build failed' }
}
if (-not (Test-Path ..\..\bin\xenofs_pack.exe)) {
    & $gcc -O2 -mavx2 -mbmi2 -mfma ..\xenofs_pack.c -o ..\..\bin\xenofs_pack.exe -lm
    if ($LASTEXITCODE) { throw 'xenofs_pack.exe build failed' }
}

# 1. XN27 fixture: compress, remove original, verify stat + read through hook
New-Item -ItemType Directory -Force _t | Out-Null
Set-Content -Path _t\a.txt -Value 'hello xeno vfs - transparent read through CreateFileW' -NoNewline
$want = (Get-FileHash _t\a.txt -Algorithm SHA256).Hash
& ..\..\bin\xeno.exe c _t\a.txt | Out-Null
Remove-Item _t\a.txt

$out = & .\xenofs.exe $py -c "import os,hashlib;print(os.path.exists('_t/a.txt'),os.stat('_t/a.txt').st_size,hashlib.sha256(open('_t/a.txt','rb').read()).hexdigest().upper())"
$got = ($out | Select-Object -Last 1).Trim()
$exp = "True 53 $want"
"want $exp"
"got  $got"
if ($got -ne $exp) { Remove-Item _t -Recurse -Force; throw 'MISMATCH (XN27 stat/read)' }

# 2. XNF2 (v7 BF16): verify stat + read + mmap.mmap + certutil through the hook
$z = New-Object byte[] (4MB)
[IO.File]::WriteAllBytes("$PSScriptRoot\_t\z.bin", $z)
$want = (Get-FileHash _t\z.bin -Algorithm SHA256).Hash
& ..\..\bin\xenofs_pack.exe _t\z.bin _t\z.bin.xeno -v7 | Out-Null
Remove-Item _t\z.bin

$out = & .\xenofs.exe $py -c "import os,mmap,hashlib;f=open('_t/z.bin','rb');m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ);h=hashlib.sha256(m).hexdigest().upper();m.close();f.close();print(os.path.exists('_t/z.bin'),os.stat('_t/z.bin').st_size,h)"
$got = ($out | Select-Object -Last 1).Trim()
$exp = "True 4194304 $want"
"want $exp"
"got  $got"
if ($got -ne $exp) { Remove-Item _t -Recurse -Force; throw 'MISMATCH (XNF2 stat/mmap)' }

$cu = (& .\xenofs.exe certutil -hashfile _t\z.bin SHA256 | Out-String)
if ($LASTEXITCODE -ne 0 -or $cu.ToUpper() -notmatch $want) {
    Remove-Item _t -Recurse -Force
    throw "MISMATCH (certutil): $cu"
}

# 3. Genuine XL-compiled BF16 kernel running inside Windows XENO-OS (stdio + Win32 mmap)
& $gcc -O2 -Wall -Wextra -I..\xl_bridge ..\xl_bridge\xl_xenos_host.c ..\xl_bridge\xl_bf16_kernel.c -o _t\xl_xenos_host.exe -lm
if ($LASTEXITCODE) { Remove-Item _t -Recurse -Force; throw 'xl_xenos_host build failed' }
& $py -c "import math,struct;st=1337
def rnd():
 global st; st^=(st<<13)&0xFFFFFFFF; st^=(st>>17); st^=(st<<5)&0xFFFFFFFF; return st
def grn():
 u=(rnd()+1)/4294967296.0; v=(rnd()+1)/4294967296.0
 return math.sqrt(-2.0*math.log(u))*math.cos(6.28318530718*v)
n=16*256*1024; d=bytearray(n*2)
for i in range(n):
 u=struct.unpack('<I',struct.pack('<f',grn()*0.02))[0]; w=((u+(rnd()&1))>>16)&0xFFFF
 d[2*i]=w&0xFF; d[2*i+1]=w>>8
open('_t/weights_bf16.bin','wb').write(d)"
$rawStdio = (& .\_t\xl_xenos_host.exe _t\weights_bf16.bin | Select-Object -Last 1).Trim()
$rawMmap  = (& .\_t\xl_xenos_host.exe _t\weights_bf16.bin --mmap | Select-Object -Last 1).Trim()
& ..\..\bin\xenofs_pack.exe _t\weights_bf16.bin _t\weights_bf16.bin.xeno -v7 | Out-Null
Remove-Item _t\weights_bf16.bin
$xenoStdio = (& .\xenofs.exe .\_t\xl_xenos_host.exe _t\weights_bf16.bin | Select-Object -Last 1).Trim()
$xenoMmap  = (& .\xenofs.exe .\_t\xl_xenos_host.exe _t\weights_bf16.bin --mmap | Select-Object -Last 1).Trim()
"xl raw   : $rawStdio"
"xl xenos : $xenoStdio"
if ($rawStdio -ne $xenoStdio -or $rawMmap -ne $xenoMmap) {
    Remove-Item _t -Recurse -Force
    throw "MISMATCH (XL in XENO-OS): raw=[$rawStdio | $rawMmap] xeno=[$xenoStdio | $xenoMmap]"
}

Remove-Item _t -Recurse -Force
'PASS: transparent stat + read + mmap + certutil + XL-in-XENO-OS bit-exact (XN27 + XNF2)'
