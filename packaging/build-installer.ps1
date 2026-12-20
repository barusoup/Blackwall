# Builds the portable exe and the per-user installer (Inno Setup) for a release.
#
# Outputs (in target\release-installer\):
#   blackwall-windows-x64.exe              portable app (also the auto-updater asset)
#   blackwall-windows-x64.exe.sha256
#   Blackwall-<version>-Setup.exe          per-user installer
#   Blackwall-<version>-Setup.exe.sha256
#
# Requires Inno Setup 6: https://jrsoftware.org/isdl.php
# Override its location with $env:INNO_SETUP_DIR.
#
# Run from anywhere:  pwsh packaging/build-installer.ps1

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

$version = (Select-String -Path (Join-Path $root 'Cargo.toml') -Pattern '^version = "([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
Write-Host "Blackwall $version"

function Find-Iscc {
    $candidates = @()
    if ($env:INNO_SETUP_DIR) { $candidates += (Join-Path $env:INNO_SETUP_DIR 'ISCC.exe') }
    $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
    $candidates += 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
    $candidates += 'C:\Program Files\Inno Setup 6\ISCC.exe'
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw 'Inno Setup 6 not found. Install it from https://jrsoftware.org/isdl.php or set INNO_SETUP_DIR.'
}
$iscc = Find-Iscc
Write-Host "ISCC: $iscc"

# 1. App binary.
cargo build --release --manifest-path (Join-Path $root 'Cargo.toml') --bin blackwall
if ($LASTEXITCODE -ne 0) { throw 'app build failed' }
$appExe = (Resolve-Path (Join-Path $root 'target\release\blackwall.exe')).Path

# 2. Stage the app where the Inno script expects it.
$stage = Join-Path $root 'packaging\stage'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item $appExe (Join-Path $stage 'blackwall.exe') -Force

# 3. Compile the installer.
& $iscc /Qp "/DVersion=$version" "/DStageDir=$stage" (Join-Path $root 'packaging\blackwall.iss')
if ($LASTEXITCODE -ne 0) { throw 'installer compile failed' }

# 4. Stage outputs with checksums.
$out = Join-Path $root 'target\release-installer'
function Stage($src, $name) {
    $dest = Join-Path $out $name
    if ([IO.Path]::GetFullPath($src) -ne [IO.Path]::GetFullPath($dest)) {
        Copy-Item $src $dest -Force
    }
    $hash = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
    [IO.File]::WriteAllText("$dest.sha256", "$hash  $name")
    Write-Host "  $name  ($hash)"
}
Stage $appExe 'blackwall-windows-x64.exe'
Stage (Join-Path $out "Blackwall-$version-Setup.exe") "Blackwall-$version-Setup.exe"
Write-Host "Done: $out"
