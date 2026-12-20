//! Silent auto-update from GitHub releases.
//!
//! A background thread periodically asks GitHub for the latest release of
//! `barusoup/Blackwall`. Anything newer than the running version is
//! downloaded (with SHA-256 verification against the release's `.sha256`
//! asset) and staged under `<data>/updates/`. The UI then applies it by
//! writing a small handoff file (active thread, composer draft, model
//! selection, and — when a turn was streaming — which thread to resume),
//! spawning a detached helper that waits for this process to exit, copies
//! the staged binary over the installed one, and relaunches it. The new
//! process reads the handoff, restores the exact place, and auto-continues
//! an interrupted thread. No dialogs, no prompts.

use crate::config::data_dir;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const REPO: &str = "barusoup/Blackwall";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl Version {
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim().trim_start_matches('v');
        let base = s.split(['-', '+']).next()?;
        let mut parts = [0u64; 3];
        for (i, part) in base.split('.').take(3).enumerate() {
            if part.is_empty() || !part.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            parts[i] = part.parse().ok()?;
        }
        Some(Self {
            major: parts[0],
            minor: parts[1],
            patch: parts[2],
        })
    }
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

pub fn current_version() -> Version {
    Version::parse(CURRENT_VERSION).unwrap_or(Version {
        major: 0,
        minor: 0,
        patch: 0,
    })
}

/// Release asset name for this platform.
pub fn asset_name() -> &'static str {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        "blackwall-windows-x64.exe"
    }
    #[cfg(all(windows, not(target_arch = "x86_64")))]
    {
        "blackwall-windows-x64.exe"
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "blackwall-macos-arm64"
    }
    #[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
    {
        "blackwall-macos-x64"
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        "blackwall-linux-arm64"
    }
    #[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
    {
        "blackwall-linux-x64"
    }
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    {
        "blackwall-windows-x64.exe"
    }
}

pub fn updates_dir() -> PathBuf {
    data_dir().join("updates")
}

fn staged_exe_path() -> PathBuf {
    updates_dir().join("blackwall-new.exe")
}

fn handoff_path() -> PathBuf {
    data_dir().join("session-handoff.json")
}

/// Updates are on unless explicitly opted out, and never for debug builds
/// run from `target/debug` (those are the developer's own binaries).
pub fn updates_enabled() -> bool {
    if std::env::var_os("BLACKWALL_NO_UPDATE").is_some() {
        return false;
    }
    match std::env::current_exe() {
        Ok(exe) => {
            let lower = exe.to_string_lossy().to_ascii_lowercase();
            !(lower.contains("\\target\\debug\\") || lower.contains("/target/debug/"))
        }
        Err(_) => false,
    }
}

#[derive(Debug, Clone, Default)]
pub struct SharedUpdate {
    /// Version string once a newer build is downloaded and staged.
    pub staged_version: Option<String>,
}

#[derive(Debug, Clone)]
pub struct UpdateInfo {
    pub version: Version,
    pub exe_url: String,
    pub sha256_url: Option<String>,
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(120))
        .build()
}

pub fn check_latest() -> Option<UpdateInfo> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let resp = agent()
        .get(&url)
        .set("User-Agent", "Blackwall")
        .set("Accept", "application/vnd.github+json")
        .call()
        .ok()?;
    let json: serde_json::Value = resp.into_json().ok()?;
    let tag = json.get("tag_name")?.as_str()?;
    let version = Version::parse(tag)?;
    if version <= current_version() {
        return None;
    }
    let assets = json.get("assets")?.as_array()?;
    let want = asset_name();
    let want_sha = format!("{want}.sha256");
    let mut exe_url: Option<String> = None;
    let mut sha256_url: Option<String> = None;
    for a in assets {
        match a.get("name").and_then(serde_json::Value::as_str) {
            Some(n) if n == want => {
                exe_url = a.get("browser_download_url").and_then(serde_json::Value::as_str).map(str::to_string);
            }
            Some(n) if n == want_sha => {
                sha256_url = a.get("browser_download_url").and_then(serde_json::Value::as_str).map(str::to_string);
            }
            _ => {}
        }
    }
    exe_url.map(|exe_url| UpdateInfo {
        version,
        exe_url,
        sha256_url,
    })
}

fn fetch_expected_sha256(url: &str) -> Option<String> {
    let resp = agent()
        .get(url)
        .set("User-Agent", "Blackwall")
        .call()
        .ok()?;
    let mut text = String::new();
    resp.into_reader().read_to_string(&mut text).ok()?;
    let hex: String = text
        .split_whitespace()
        .next()?
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .collect();
    (hex.len() == 64).then_some(hex.to_ascii_lowercase())
}

/// Download the update to staging, verifying the SHA-256 when the release
/// carries one. Returns the staged binary path.
pub fn download_staged(info: &UpdateInfo) -> Result<PathBuf, String> {
    let dir = updates_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create updates dir: {e}"))?;
    let part = dir.join("blackwall-new.exe.part");
    let staged = staged_exe_path();

    let resp = agent()
        .get(&info.exe_url)
        .set("User-Agent", "Blackwall")
        .call()
        .map_err(|e| format!("download update: {e}"))?;
    let mut reader = resp.into_reader();
    let mut file = fs::File::create(&part).map_err(|e| format!("create staged file: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("read update: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n]).map_err(|e| format!("write update: {e}"))?;
    }
    file.flush().map_err(|e| format!("write update: {e}"))?;
    drop(file);

    if let Some(sha_url) = &info.sha256_url
        && let Some(expected) = fetch_expected_sha256(sha_url) {
            let actual = hasher.finalize_hex();
            if actual != expected {
                let _ = fs::remove_file(&part);
                return Err("update checksum mismatch".into());
            }
        }
    fs::rename(&part, &staged).map_err(|e| format!("stage update: {e}"))?;
    let _ = fs::write(
        dir.join("staged.json"),
        format!(
            "{{\"version\":\"{}\"}}",
            info.version
        ),
    );
    Ok(staged)
}

/// Background loop: check immediately at startup, then hourly. Silent: results
/// land in `shared` and the UI applies a staged update on its next frame.
pub fn spawn_background_checker(shared: Arc<Mutex<SharedUpdate>>) {
    std::thread::spawn(move || loop {
        if let Some(info) = check_latest() {
            let already = shared
                .lock()
                .map(|s| s.staged_version.as_deref() == Some(info.version.to_string().as_str()))
                .unwrap_or(false);
            if !already
                && download_staged(&info).is_ok()
                    && let Ok(mut s) = shared.lock() {
                        s.staged_version = Some(info.version.to_string());
                    }
        }
        std::thread::sleep(Duration::from_secs(3600));
    });
}

/// Remove the previous update's staging files once this build is at least as
/// new as the staged binary. Called before the checker starts, so it can never
/// race a fresh download; the short retry only covers the swap helper releasing
/// its image as it exits.
pub fn cleanup_stale_staging() {
    let dir = updates_dir();
    let staged_version = fs::read_to_string(dir.join("staged.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|value| {
            value
                .get("version")
                .and_then(serde_json::Value::as_str)
                .and_then(Version::parse)
        });
    let Some(staged_version) = staged_version else {
        return;
    };
    if staged_version > current_version() {
        return;
    }
    let staged = dir.join("blackwall-new.exe");
    for attempt in 0..20 {
        let _ = fs::remove_file(&staged);
        if !staged.exists() {
            break;
        }
        if attempt < 19 {
            std::thread::sleep(Duration::from_millis(25));
        }
    }
    if !staged.exists() {
        let _ = fs::remove_file(dir.join("staged.json"));
        let _ = fs::remove_file(dir.join("blackwall-new.exe.part"));
    }
    let _ = fs::remove_file(dir.join("apply.ps1"));
    let _ = fs::remove_file(dir.join("apply.sh"));
}

// ---------------------------------------------------------------------------
// Handoff: everything the new process needs to land exactly where the user was
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Handoff {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub active_project_id: Option<String>,
    #[serde(default)]
    pub active_thread_id: Option<String>,
    #[serde(default)]
    pub composer_text: String,
    #[serde(default)]
    pub provider_name: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub reasoning_level: Option<String>,
    #[serde(default)]
    pub sidebar_open: bool,
    /// Set when a turn was streaming at swap time: (project_id, thread_id)
    /// to auto-continue.
    #[serde(default)]
    pub resume_project_id: Option<String>,
    #[serde(default)]
    pub resume_thread_id: Option<String>,
}

pub fn write_handoff(handoff: &Handoff) -> Result<(), String> {
    let dir = data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("create data dir: {e}"))?;
    let text = serde_json::to_string_pretty(handoff).map_err(|e| format!("serialize handoff: {e}"))?;
    // Write via temp + rename so a crash mid-write can't leave a torn file.
    let tmp = dir.join("session-handoff.json.tmp");
    fs::write(&tmp, text).map_err(|e| format!("write handoff: {e}"))?;
    fs::rename(&tmp, handoff_path()).map_err(|e| format!("commit handoff: {e}"))
}

/// Read and consume a pending handoff (deleted once taken).
pub fn take_handoff() -> Option<Handoff> {
    let text = fs::read_to_string(handoff_path()).ok()?;
    let _ = fs::remove_file(handoff_path());
    serde_json::from_str::<Handoff>(&text).ok()
}

// ---------------------------------------------------------------------------
// Apply: detached helper swaps the binary and relaunches
// ---------------------------------------------------------------------------

fn hidden(mut cmd: Command) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

/// Spawn the swap helper and return. The caller must exit promptly after;
/// the helper waits for this process, copies the staged binary over the
/// installed one, and launches it. The handoff file carries session state
/// to the new process.
pub fn apply_staged_update() -> Result<(), String> {
    let staged = staged_exe_path();
    if !staged.is_file() {
        return Err("no staged update".into());
    }
    let target_exe = std::env::current_exe().map_err(|e| format!("current exe: {e}"))?;
    #[cfg(not(windows))]
    let dir = updates_dir();

    #[cfg(windows)]
    {
        // The freshly staged binary is the swap helper. It runs in its native
        // helper mode (milliseconds, no PowerShell startup), waits for this
        // process to exit, copies itself over the installed binary, and
        // relaunches it. It is safe to overwrite the installed binary while
        // the helper is running from the staged copy.
        hidden(Command::new(&staged))
            .arg("--apply-update")
            .arg(std::process::id().to_string())
            .arg(&target_exe)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn update helper: {e}"))?;
    }
    #[cfg(not(windows))]
    {
        let script = dir.join("apply.sh");
        let sh = format!(
            "#!/bin/sh\n\
             while kill -0 {pid} 2>/dev/null; do sleep 0.2; done\n\
             cp -f '{staged}' '{target}'\n\
             chmod +x '{target}'\n\
             nohup '{target}' >/dev/null 2>&1 &\n",
            pid = std::process::id(),
            staged = staged.to_string_lossy().replace('\'', "'\\''"),
            target = target_exe.to_string_lossy().replace('\'', "'\\''"),
        );
        fs::write(&script, sh).map_err(|e| format!("write apply script: {e}"))?;
        hidden(Command::new("sh"))
            .arg(&script)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn update helper: {e}"))?;
    }
    Ok(())
}

/// Handle the hidden swap-helper invocation used on Windows during a silent
/// update. Returns `None` for a normal app launch.
#[cfg(windows)]
pub fn run_apply_helper_if_requested() -> Option<i32> {
    let mut args = std::env::args_os().skip(1);
    if args.next()?.to_str()? != "--apply-update" {
        return None;
    }
    let pid = match args
        .next()
        .and_then(|s| s.to_str().and_then(|t| t.parse::<u32>().ok()))
    {
        Some(pid) => pid,
        None => return Some(2),
    };
    let target = match args.next() {
        Some(target) => PathBuf::from(target),
        None => return Some(2),
    };
    Some(match run_apply_helper(pid, &target) {
        Ok(()) => 0,
        Err(_) => 1,
    })
}

#[cfg(not(windows))]
pub fn run_apply_helper_if_requested() -> Option<i32> {
    None
}

/// Wait for a process to exit. Returns immediately if it is already gone.
#[cfg(windows)]
fn wait_for_process_exit(pid: u32, timeout: Duration) -> bool {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(desired_access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const WAIT_OBJECT_0: u32 = 0;
    unsafe {
        let handle = OpenProcess(SYNCHRONIZE, 0, pid);
        if handle.is_null() {
            return false;
        }
        let ms = timeout.as_millis().min(u32::MAX as u128) as u32;
        let result = WaitForSingleObject(handle, ms);
        CloseHandle(handle);
        result == WAIT_OBJECT_0
    }
}

/// Native swap helper: exits with the old process, replaces the installed
/// binary with this staged copy, then launches the installed binary.
#[cfg(windows)]
fn run_apply_helper(old_pid: u32, target: &std::path::Path) -> Result<(), String> {
    let staged = std::env::current_exe().map_err(|e| format!("helper exe: {e}"))?;
    // The old process exits right after spawning us; the timeout only guards
    // against a wedged shutdown.
    wait_for_process_exit(old_pid, Duration::from_secs(30));

    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        match fs::copy(&staged, target) {
            Ok(_) => break,
            Err(err) => {
                if std::time::Instant::now() >= deadline {
                    return Err(format!("replace installed binary: {err}"));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }

    let mut cmd = Command::new(target);
    if let Some(parent) = target.parent() {
        cmd.current_dir(parent);
    }
    hidden(cmd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("relaunch installed binary: {e}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal SHA-256 (FIPS 180-4), enough for release checksum verification
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let (block, rest) = data.split_at(64);
            let mut b = [0u8; 64];
            b.copy_from_slice(block);
            self.compress(&b);
            data = rest;
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0]);
        }
        // update() above advanced total_len; append the true bit length.
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = String::with_capacity(64);
        for w in self.state {
            out.push_str(&format!("{w:08x}"));
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
            self.state[0], self.state[1], self.state[2], self.state[3], self.state[4],
            self.state[5], self.state[6], self.state[7],
        );
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash_of(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize_hex()
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            hash_of(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hash_of(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hash_of(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn sha256_streaming_matches_oneshot() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        let mut h = Sha256::new();
        for chunk in data.chunks(7) {
            h.update(chunk);
        }
        assert_eq!(h.finalize_hex(), hash_of(&data));
    }

    #[test]
    fn version_parsing_and_ordering() {
        assert_eq!(Version::parse("v1.2.3"), Version::parse("1.2.3"));
        assert!(Version::parse("0.2.0").unwrap() > Version::parse("0.1.9").unwrap());
        assert!(Version::parse("1.0.0").unwrap() > Version::parse("0.99.99").unwrap());
        assert_eq!(
            Version::parse("v0.1.0"),
            Some(Version {
                major: 0,
                minor: 1,
                patch: 0
            })
        );
        assert_eq!(Version::parse(CURRENT_VERSION), Some(current_version()));
        assert!(Version::parse("not-a-version").is_none());
        assert!(Version::parse("1.2.x").is_none());
    }

}
