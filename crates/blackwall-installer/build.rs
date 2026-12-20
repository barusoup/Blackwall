use std::path::PathBuf;

/// The app binary embedded into the installer. `packaging/build-installer.ps1`
/// sets `BLACKWALL_APP_EXE` to the built `blackwall.exe`; plain workspace
/// builds embed `stub.txt` instead so the crate always compiles.
fn main() {
    println!("cargo:rerun-if-env-changed=BLACKWALL_APP_EXE");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let app_exe = match std::env::var("BLACKWALL_APP_EXE") {
        Ok(p) if PathBuf::from(&p).is_file() => PathBuf::from(p),
        _ => manifest_dir.join("stub.txt"),
    };
    println!("cargo:rustc-env=BLACKWALL_APP_EXE={}", app_exe.display());

    // Display version comes from the root package so releases stay in sync.
    println!("cargo:rerun-if-changed=../../Cargo.toml");
    let root_toml = std::fs::read_to_string(manifest_dir.join("../../Cargo.toml"))
        .unwrap_or_default();
    let version = root_toml
        .lines()
        .find_map(|l| {
            let l = l.trim();
            l.strip_prefix("version")
                .and_then(|r| r.trim_start().strip_prefix('='))
                .map(|v| v.trim().trim_matches('"').to_string())
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".into()));
    println!("cargo:rustc-env=BLACKWALL_VERSION={version}");
}
