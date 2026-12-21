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
# Authenticode signing (required for release builds; see packaging/SIGNING.md):
#   BLACKWALL_SIGN_CERT_PFX          path to a PFX with a trusted code-signing cert
#   BLACKWALL_SIGN_CERT_PASSWORD     PFX password (optional if not protected)
#   or BLACKWALL_SIGN_CERT_THUMBPRINT for a cert already in Cert:\CurrentUser\My
#   BLACKWALL_REQUIRE_SIGNING=1      fail instead of producing unsigned assets
#   BLACKWALL_TIMESTAMP_URL          optional RFC3161 timestamp endpoint override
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

$signCert = $null
if ($env:BLACKWALL_SIGN_CERT_PFX) {
    $pfx = (Resolve-Path -LiteralPath $env:BLACKWALL_SIGN_CERT_PFX).Path
    $flags = [Security.Cryptography.X509Certificates.X509KeyStorageFlags]::EphemeralKeySet
    $signCert = [Security.Cryptography.X509Certificates.X509Certificate2]::new(
        $pfx,
        $env:BLACKWALL_SIGN_CERT_PASSWORD,
        $flags
    )
}
elseif ($env:BLACKWALL_SIGN_CERT_THUMBPRINT) {
    $signCert = Get-ChildItem Cert:\CurrentUser\My |
        Where-Object { $_.Thumbprint -eq $env:BLACKWALL_SIGN_CERT_THUMBPRINT -and $_.HasPrivateKey } |
        Select-Object -First 1
    if (-not $signCert) { throw 'Code-signing certificate thumbprint not found in CurrentUser\My.' }
}
if ($signCert) {
    if (-not $signCert.HasPrivateKey) { throw 'Signing certificate has no private key.' }
    if ($signCert.NotAfter -lt (Get-Date)) { throw "Signing certificate expired $($signCert.NotAfter)." }
    if ($signCert.EnhancedKeyUsageList.ObjectId.Value -notcontains '1.3.6.1.5.5.7.3.3') {
        throw 'Certificate is not valid for code signing (EKU 1.3.6.1.5.5.7.3.3).'
    }
    Write-Host "Signing certificate: $($signCert.Subject) (expires $($signCert.NotAfter.ToString('yyyy-MM-dd')))"
}
elseif ($env:BLACKWALL_REQUIRE_SIGNING -eq '1') {
    throw 'Signing is required but no BLACKWALL_SIGN_CERT_PFX or BLACKWALL_SIGN_CERT_THUMBPRINT is configured.'
}
else {
    Write-Warning 'No code-signing certificate configured. Building UNSIGNED assets; Windows Defender/SmartScreen will not trust them.'
}

function Invoke-CodeSign([string]$path, [string]$label) {
    if (-not $script:signCert) { return }
    $timestamp = if ($env:BLACKWALL_TIMESTAMP_URL) { $env:BLACKWALL_TIMESTAMP_URL } else { 'http://timestamp.digicert.com' }
    $sig = Set-AuthenticodeSignature -FilePath $path -Certificate $script:signCert -HashAlgorithm SHA256 -TimestampServer $timestamp
    if ($sig.Status -ne 'Valid') {
        throw "Signing $label failed: $($sig.Status) $($sig.StatusMessage)"
    }
    $verified = Get-AuthenticodeSignature -FilePath $path
    if ($verified.Status -ne 'Valid' -or -not $verified.SignerCertificate) {
        throw "Signature verification failed for $label."
    }
    Write-Host "  signed $label -> $($verified.SignerCertificate.Subject)"
}

# 1. App binary.
cargo build --release --manifest-path (Join-Path $root 'Cargo.toml') --bin blackwall
if ($LASTEXITCODE -ne 0) { throw 'app build failed' }
$appExe = (Resolve-Path (Join-Path $root 'target\release\blackwall.exe')).Path
Invoke-CodeSign $appExe 'blackwall.exe'

# 2. Stage the app where the Inno script expects it.
$stage = Join-Path $root 'packaging\stage'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item $appExe (Join-Path $stage 'blackwall.exe') -Force

# 3. Compile the installer.
& $iscc /Qp "/DVersion=$version" "/DStageDir=$stage" (Join-Path $root 'packaging\blackwall.iss')
if ($LASTEXITCODE -ne 0) { throw 'installer compile failed' }
$setupExe = Join-Path $root "target\release-installer\Blackwall-$version-Setup.exe"
Invoke-CodeSign $setupExe "Blackwall-$version-Setup.exe"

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
Stage $setupExe "Blackwall-$version-Setup.exe"
Write-Host "Done: $out"
