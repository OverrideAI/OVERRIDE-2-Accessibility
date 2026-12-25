# OVERRIDE-2 Internal Build Script (Pure 7-bit ASCII)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$src  = Join-Path $PSScriptRoot "src"
$outExe = Join-Path $root "Override.exe"

$gcc   = Get-Command gcc   -ErrorAction SilentlyContinue
$clang = Get-Command clang -ErrorAction SilentlyContinue
$cl    = Get-Command cl    -ErrorAction SilentlyContinue

if ($gcc) {
    Write-Host "Building Override.exe with GCC (AVX2)..." -ForegroundColor Cyan
    & gcc -O3 -std=gnu11 -mavx2 -mfma -mwindows -Wall -Wextra `
        (Join-Path $src "mellisuga_core.c") (Join-Path $src "override_app.c") `
        -o $outExe -luser32 -lgdi32 -lshell32 -lwinmm -lm
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
elseif ($clang) {
    Write-Host "Building Override.exe with Clang (AVX2)..." -ForegroundColor Cyan
    & clang -O3 -std=gnu11 -mavx2 -mfma -mwindows -Wall -Wextra `
        (Join-Path $src "mellisuga_core.c") (Join-Path $src "override_app.c") `
        -o $outExe -luser32 -lgdi32 -lshell32 -lwinmm
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
elseif ($cl) {
    Write-Host "Building Override.exe with MSVC (AVX2)..." -ForegroundColor Cyan
    & cl /nologo /O2 /std:c11 /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS `
        (Join-Path $src "mellisuga_core.c") (Join-Path $src "override_app.c") `
        /Fe:$outExe user32.lib gdi32.lib shell32.lib winmm.lib /link /SUBSYSTEM:WINDOWS
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $root "*.obj")
}
else {
    Write-Error "No C compiler found (gcc / clang / cl). Install WinLibs MinGW-w64 or Visual Studio Build Tools."
    exit 1
}

Write-Host "Done: Override.exe is ready!" -ForegroundColor Green
