# Builds the portable exe and the per-user installer for a release.
#
# Outputs (in target\release-installer\):
#   blackwall-windows-x64.exe          portable app (also the auto-updater asset)
#   blackwall-windows-x64.exe.sha256
#   Blackwall-<version>-Setup.exe      per-user installer
#   Blackwall-<version>-Setup.exe.sha256
#
# Run from anywhere:  pwsh packaging/build-installer.ps1

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

$version = (Select-String -Path (Join-Path $root 'Cargo.toml') -Pattern '^version = "([^"]+)"' | Select-Object -First 1).Matches.Groups[1].Value
Write-Host "Blackwall $version"

# 1. App binary.
cargo build --release --manifest-path (Join-Path $root 'Cargo.toml') --bin blackwall
if ($LASTEXITCODE -ne 0) { throw 'app build failed' }
$appExe = (Resolve-Path (Join-Path $root 'target\release\blackwall.exe')).Path

# 2. Installer with the app binary embedded.
$env:BLACKWALL_APP_EXE = $appExe
try {
    cargo build --release --manifest-path (Join-Path $root 'Cargo.toml') -p blackwall-installer
    if ($LASTEXITCODE -ne 0) { throw 'installer build failed' }
} finally {
    Remove-Item Env:BLACKWALL_APP_EXE -ErrorAction SilentlyContinue
}

# 3. Stage outputs with checksums.
$out = Join-Path $root 'target\release-installer'
New-Item -ItemType Directory -Force $out | Out-Null

function Stage($src, $name) {
    $dest = Join-Path $out $name
    Copy-Item $src $dest -Force
    $hash = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
    [IO.File]::WriteAllText("$dest.sha256", "$hash  $name")
    Write-Host "  $name  ($hash)"
}

Stage $appExe 'blackwall-windows-x64.exe'
Stage (Join-Path $root 'target\release\blackwall-setup.exe') "Blackwall-$version-Setup.exe"
Write-Host "Done: $out"
