# Code signing and Windows Defender

Blackwall is a genuinely unsigned, freshly built Rust executable that updates itself. Microsoft Defender's machine-learning sensors flag it as `Trojan:Win32/Bearfoos.A!ml`, `Trojan:Win32/Bearfoos.B!ml`, and `Behavior:Win32/DefenseEvasion.A!ml`. Those are false positives, but no amount of installer logic makes an unsigned binary trusted.

## Why not just request administrator rights?

Elevation is not a security reputation and does not stop Defender from quarantining the executable. It also makes automatic updates harder: a per-machine install under `Program Files` cannot be replaced by the silent per-user updater without elevation every time. Blackwall's installer is intentionally per-user for that reason. Do **not** add Defender exclusions or disable real-time protection for Blackwall; that weakens the user's security and is not a stable distribution fix.

## Proper long-term fix: Authenticode signing

Sign every release with a publicly trusted code-signing certificate whose private key stays under the publisher's control:

- **Microsoft Trusted Signing (Azure)** is the lowest-friction managed option (no exportable PFX; short-lived certificates signed by Microsoft's trusted service). It requires an Azure subscription, publisher identity validation, and a signing account.
- **OV code-signing certificate** from a publicly trusted CA (for example DigiCert, Sectigo, GlobalSign) is exportable to a cloud HSM or CI secret and builds SmartScreen/Defender reputation over time.
- **EV code-signing certificate** has the fastest SmartScreen reputation and is the strongest signal, but usually uses a hardware token/HSM.

Self-signed certificates do not help: Windows does not trust them on other machines.

## Releasing signed builds

When signing secrets are configured, `packaging/build-installer.ps1` signs both `blackwall.exe` (including the portable/auto-update asset) and `Blackwall-<version>-Setup.exe` with SHA-256 plus an RFC3161 timestamp, and verifies each signature. Without signing credentials the workflow warns and publishes unsigned assets; a maintainer can set `BLACKWALL_REQUIRE_SIGNING=1` locally or in the workflow to make unsigned builds fail instead.

For a PFX-backed OV certificate, add two GitHub Actions repository secrets:

| Secret | Value |
| --- | --- |
| `BLACKWALL_SIGN_PFX_BASE64` | Base64 of the certificate PFX file, including its private key |
| `BLACKWALL_SIGN_PFX_PASSWORD` | Password protecting the PFX export |

Create the base64 locally without printing it into logs or chat:

```powershell
[Convert]::ToBase64String([IO.File]::ReadAllBytes('C:\secure\blackwall-codesign.pfx')) |
  Set-Content -NoNewline -Encoding ascii .\pfx.b64
```

Then paste the contents of `pfx.b64` into the GitHub secret and delete the local temporary copy. Keep the original PFX in a secure backup or HSM. For local signed builds, set `BLACKWALL_SIGN_CERT_PFX` (and optionally `BLACKWALL_SIGN_CERT_PASSWORD`) before running `packaging/build-installer.ps1`; alternatively set `BLACKWALL_SIGN_CERT_THUMBPRINT` to a certificate already installed in `Cert:\CurrentUser\My`.

For Microsoft Trusted Signing / an HSM, keep the private key in the service and adapt the signing step in `packaging/build-installer.ps1` to invoke that provider's signing command for `blackwall.exe` and the Setup executable. Do not export hardware-backed keys.

## Clear the existing false-positive reports

After the first signed build is published, submit it to Microsoft's false-positive portal so the ML detections are corrected for everyone:

1. Go to <https://www.microsoft.com/en-us/wdsi/filesubmission> and choose **Software developer**.
2. Submit both the signed portable `blackwall-windows-x64.exe` and the signed installer.
3. State that it is a false positive, name the detected threats (`Trojan:Win32/Bearfoos.A!ml`, `Trojan:Win32/Bearfoos.B!ml`, `Behavior:Win32/DefenseEvasion.A!ml`), and describe Blackwall as an open-source-available Rust desktop agent with a signed auto-updater. Include the version, SHA-256 from the `.sha256` release asset, and publisher name from the certificate.
4. Keep each release's signature valid and consistent (same publisher identity). Reputation takes time to accumulate, especially for OV rather than EV certificates.

Users who already have a quarantined unsigned build should install the first signed release once; after that, signed updates replace signed binaries and no installer elevation prompt is required.
