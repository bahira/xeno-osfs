# test_xenofs.ps1 - build + end-to-end test of the Windows transparent VFS.
# Needs MinGW gcc on PATH (or $env:MINGW), and Python for the read test.
$ErrorActionPreference = 'Stop'
$gcc = if ($env:MINGW) { $env:MINGW } else { 'gcc' }
Set-Location $PSScriptRoot

# build
& $gcc -O2 -mavx2 -mbmi2 -mfma -shared -I..\..\core -o xenofs.dll xenofs_win.c -lpsapi
if ($LASTEXITCODE) { throw 'dll build failed' }
& $gcc -O2 -o xenofs.exe xenofs_launcher.c
if ($LASTEXITCODE) { throw 'launcher build failed' }

# fixture: compress, then hide the original
New-Item -ItemType Directory -Force _t | Out-Null
Set-Content -Path _t\a.txt -Value 'hello xeno vfs - transparent read through CreateFileW' -NoNewline
$want = (Get-FileHash _t\a.txt -Algorithm SHA256).Hash
& ..\..\bin\xeno.exe c _t\a.txt | Out-Null
Remove-Item _t\a.txt

# read it back through the hook
$out = & .\xenofs.exe C:\Python310\python.exe -c "import hashlib;print(hashlib.sha256(open('_t/a.txt','rb').read()).hexdigest().upper())"
$got = ($out | Select-Object -Last 1).Trim()
"want $want"
"got  $got"
if ($got -ne $want) { Remove-Item _t -Recurse -Force; throw 'MISMATCH' }

# XNF2 (v7 BF16): same transparent read through the hook
$z = New-Object byte[] (4MB)
[IO.File]::WriteAllBytes("$PSScriptRoot\_t\z.bin", $z)
$want = (Get-FileHash _t\z.bin -Algorithm SHA256).Hash
& ..\..\bin\xenofs_pack.exe _t\z.bin _t\z.bin.xeno -v7 | Out-Null
Remove-Item _t\z.bin
$out = & .\xenofs.exe C:\Python310\python.exe -c "import hashlib;print(hashlib.sha256(open('_t/z.bin','rb').read()).hexdigest().upper())"
$got = ($out | Select-Object -Last 1).Trim()
"want $want"
"got  $got"
if ($got -ne $want) { Remove-Item _t -Recurse -Force; throw 'MISMATCH (XNF2)' }
Remove-Item _t -Recurse -Force
'PASS: transparent read bit-exact through CreateFileW (XN27 + XNF2)'
