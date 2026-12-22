use crate::config::{data_dir, AppConfig, ModelModalities, ModelSpec, ProviderConfig};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const BUILTIN_PROVIDER_NAME: &str = "Blackwall";
pub const BUILTIN_MODEL_ID: &str = "nvidia/nemotron-3.5-bolt-e2b";
pub const BUILTIN_MODEL_NAME: &str = "Nemotron 3.5 Bolt E2B";
pub const BUILTIN_MODEL_FILE: &str = "Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf";
pub const BUILTIN_MODEL_URL: &str = "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/resolve/main/Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf";
pub const BUILTIN_PORT: u16 = 18432;
pub const BUILTIN_CTX: u32 = 65536;

#[derive(Debug, Clone)]
pub enum BuiltinStatus {
    NotInstalled,
    Downloading {
        done_bytes: u64,
        total_bytes: u64,
    },
    Ready,
    Starting,
    Running,
    Error(String),
}

struct BuiltinRuntime {
    status: BuiltinStatus,
    child: Option<Child>,
    cancel_dl: Arc<AtomicBool>,
}

fn state() -> &'static Arc<Mutex<BuiltinRuntime>> {
    static ST: OnceLock<Arc<Mutex<BuiltinRuntime>>> = OnceLock::new();
    ST.get_or_init(|| {
        let initial = if is_installed() {
            BuiltinStatus::Ready
        } else {
            BuiltinStatus::NotInstalled
        };
        Arc::new(Mutex::new(BuiltinRuntime {
            status: initial,
            child: None,
            cancel_dl: Arc::new(AtomicBool::new(false)),
        }))
    })
}

fn cancel_flag() -> Arc<AtomicBool> {
    state()
        .lock()
        .map(|g| Arc::clone(&g.cancel_dl))
        .unwrap_or_else(|_| Arc::new(AtomicBool::new(false)))
}

pub fn cancel_download() {
    if let Ok(mut g) = state().lock() {
        g.cancel_dl.store(true, Ordering::SeqCst);
        if matches!(g.status, BuiltinStatus::Downloading { .. }) {
            g.status = if is_installed() {
                BuiltinStatus::Ready
            } else {
                BuiltinStatus::NotInstalled
            };
        }
    }
}

fn is_cancelled(flag: &AtomicBool) -> bool {
    flag.load(Ordering::Relaxed)
}

pub fn builtin_dir() -> PathBuf {
    data_dir().join("builtin")
}

pub fn model_path() -> PathBuf {
    builtin_dir().join(BUILTIN_MODEL_FILE)
}

pub fn engine_exe_path() -> PathBuf {
    #[cfg(windows)]
    {
        builtin_dir().join("engine").join("llama-server.exe")
    }
    #[cfg(not(windows))]
    {
        builtin_dir().join("engine").join("llama-server")
    }
}

pub fn is_model_downloaded() -> bool {
    let p = model_path();
    fs::metadata(&p)
        .map(|m| m.is_file() && m.len() > 500 * 1024 * 1024)
        .unwrap_or(false)
}

pub fn find_engine_exe() -> Option<PathBuf> {
    let local = engine_exe_path();
    if local.is_file() {
        return Some(local);
    }
    // Fall back to system llama-server on PATH if already installed.
    #[cfg(windows)]
    let name = "llama-server.exe";
    #[cfg(not(windows))]
    let name = "llama-server";
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn is_installed() -> bool {
    is_model_downloaded() && find_engine_exe().is_some()
}

pub fn current_status() -> BuiltinStatus {
    let st = state();
    let mut guard = match st.lock() {
        Ok(g) => g,
        Err(_) => return BuiltinStatus::Error("state lock poisoned".into()),
    };
    if matches!(guard.status, BuiltinStatus::Running)
        && let Some(c) = guard.child.as_mut()
            && let Ok(Some(_)) = c.try_wait() {
                guard.child = None;
                guard.status = if is_installed() {
                    BuiltinStatus::Ready
                } else {
                    BuiltinStatus::NotInstalled
                };
            }
    guard.status.clone()
}

pub fn base_url() -> String {
    format!("http://127.0.0.1:{BUILTIN_PORT}/v1")
}

/// Default provider configuration for the built-in `Blackwall` local provider.
pub fn default_provider_config() -> ProviderConfig {
    ProviderConfig {
        display_name: BUILTIN_PROVIDER_NAME.into(),
        base_url: base_url(),
        api_key: None,
        models: vec![ModelSpec {
            id: BUILTIN_MODEL_ID.into(),
            display_name: Some(BUILTIN_MODEL_NAME.into()),
            reasoning_levels: vec!["off".into(), "high".into()],
            enabled: true,
            // The bundled Nemotron model is text-only: never offer media to it.
            modalities: Some(ModelModalities::text_only()),
            context_window: Some(BUILTIN_CTX as u64),
            max_output_tokens: Some(16_384),
        }],
        lifecycle: None,
    }
}

/// Detect whether this machine is capable of running Nemotron 3.5 Bolt E2B
/// locally at reasonable speed (>= ~6 GB dedicated VRAM, avoiding weak iGPUs).
/// Result is cached once per process so UI frames stay instant.
pub fn is_gpu_capable() -> bool {
    static CAPABLE: OnceLock<bool> = OnceLock::new();
    *CAPABLE.get_or_init(detect_gpu_capable)
}

fn detect_gpu_capable() -> bool {
    // 1. Check NVIDIA GPUs directly via nvidia-smi (most accurate VRAM reading).
    #[cfg(windows)]
    let smi_out = {
        use std::os::windows::process::CommandExt;
        Command::new("nvidia-smi")
            .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            .creation_flags(0x0800_0000)
            .output()
    };
    #[cfg(not(windows))]
    let smi_out = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output();

    if let Ok(out) = smi_out
        && out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                if let Some((_name, mem_str)) = line.rsplit_once(',')
                    && let Ok(mib) = mem_str.trim().parse::<u64>()
                        && mib >= 5800 {
                            return true;
                        }
            }
            // nvidia-smi succeeded and no NVIDIA GPU met 6 GB; keep checking other adapters below.
        }

    // 2. Fallback: Windows WMI adapter check (handles AMD / Intel Arc discrete GPUs
    //    while rejecting obvious iGPUs and software renderers).
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }",
            ])
            .creation_flags(0x0800_0000)
            .output()
            && out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    let Some((name_raw, ram_raw)) = line.rsplit_once('|') else {
                        continue;
                    };
                    let name = name_raw.trim().to_ascii_lowercase();
                    if name.is_empty()
                        || name.contains("microsoft basic")
                        || name.contains("intel(r) uhd")
                        || name.contains("intel(r) hd")
                        || name.contains("intel(r) iris")
                        || name.contains("radeon(tm) graphics")
                        || name.contains("vega 8")
                        || name.contains("vega 7")
                        || name.contains("vega 6")
                        || name.contains("vega 3")
                    {
                        continue;
                    }
                    let ram_bytes = ram_raw.trim().parse::<u64>().unwrap_or(0);
                    if ram_bytes >= 5_600_000_000 {
                        return true;
                    }
                    // WMI AdapterRAM is a 32-bit uint capped near 4 GB for modern GPUs.
                    // Recognize modern discrete GPU families >= 6 GB class.
                    if name.contains("rtx")
                        || name.contains("gtx 1660")
                        || name.contains("gtx 1060")
                        || name.contains("gtx 1070")
                        || name.contains("gtx 1080")
                        || name.contains("rx 6")
                        || name.contains("rx 7")
                        || name.contains("rx 8")
                        || name.contains("rx 9")
                        || name.contains("rx 5600")
                        || name.contains("rx 5700")
                        || name.contains("arc a5")
                        || name.contains("arc a7")
                        || name.contains("arc b5")
                    {
                        // Exclude 4GB/mobile entry SKUs known to ship below 6GB.
                        if !(name.contains("rtx 3050") && name.contains("4gb"))
                            && !name.contains("rtx 2050")
                            && !name.contains("rx 6400")
                            && !name.contains("rx 6500")
                        {
                            return true;
                        }
                    }
                }
            }
        false
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        return true;
    }

    #[cfg(not(any(windows, all(target_os = "macos", target_arch = "aarch64"))))]
    {
        false
    }
}

/// Ensure the built-in model + engine are downloaded (if missing) and running.
pub fn ensure_downloaded_and_running(
    cancel: &AtomicBool,
    mut on_status: impl FnMut(String),
) -> Result<(), String> {
    if !is_installed() {
        start_download();
        loop {
            if cancel.load(Ordering::SeqCst) {
                cancel_download();
                return Err("cancelled".into());
            }
            match current_status() {
                BuiltinStatus::Downloading {
                    done_bytes,
                    total_bytes,
                    ..
                } => {
                    if total_bytes > 0 {
                        on_status(format!(
                            "Downloading model… ({:.0} / {:.0} MB)",
                            done_bytes as f64 / (1024.0 * 1024.0),
                            total_bytes as f64 / (1024.0 * 1024.0)
                        ));
                    } else {
                        on_status("Downloading model…".into());
                    }
                }
                BuiltinStatus::Ready | BuiltinStatus::Running => break,
                BuiltinStatus::Error(e) => return Err(e),
                BuiltinStatus::NotInstalled => return Err("download cancelled".into()),
                BuiltinStatus::Starting => break,
            }
            std::thread::sleep(Duration::from_millis(180));
        }
    }
    on_status("Starting built-in model…".into());
    ensure_running()
}

/// Ensure the built-in `Blackwall` provider is registered in `config` once installed.
pub fn sync_provider(config: &mut AppConfig) -> bool {
    let installed = is_installed();
    let existing = config
        .providers
        .iter()
        .position(|p| p.display_name == BUILTIN_PROVIDER_NAME);
    if installed && existing.is_none() {
        config.providers.insert(0, default_provider_config());
        return true;
    }
    if !installed
        && let Some(idx) = existing {
            config.providers.remove(idx);
            return true;
        }
    false
}

fn set_status(status: BuiltinStatus) {
    if let Ok(mut g) = state().lock() {
        g.status = status;
    }
}

fn download_file(url: &str, dest: &PathBuf, stage: &str) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir: {e}"))?;
    }
    let tmp = dest.with_extension("part");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .build();
    let resp = agent
        .get(url)
        .set("User-Agent", "Blackwall")
        .call()
        .map_err(|e| format!("download {stage}: {e}"))?;
    let total = resp
        .header("Content-Length")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let mut reader = resp.into_reader();
    let mut file = File::create(&tmp).map_err(|e| format!("create {tmp:?}: {e}"))?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut done = 0u64;
    let mut last_report = Instant::now();
    let flag = cancel_flag();
    if is_cancelled(&flag) {
        return Err("__CANCELLED__".into());
    }
    loop {
        if is_cancelled(&flag) {
            drop(file);
            let _ = fs::remove_file(&tmp);
            return Err("__CANCELLED__".into());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("read {stage}: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("write {stage}: {e}"))?;
        done += n as u64;
        if last_report.elapsed() >= Duration::from_millis(80) && !is_cancelled(&flag) {
            set_status(BuiltinStatus::Downloading {
                done_bytes: done,
                total_bytes: total,
            });
            last_report = Instant::now();
        }
    }
    if is_cancelled(&flag) {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err("__CANCELLED__".into());
    }
    file.flush().map_err(|e| format!("flush {stage}: {e}"))?;
    drop(file);
    fs::rename(&tmp, dest).map_err(|e| format!("finalize {stage}: {e}"))?;
    Ok(())
}

#[cfg(windows)]
fn extract_zip(zip_path: &std::path::Path, out_dir: &std::path::Path) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    fs::create_dir_all(out_dir).map_err(|e| format!("create engine dir: {e}"))?;
    let status = Command::new("tar")
        .args([
            "-xf",
            &zip_path.to_string_lossy(),
            "-C",
            &out_dir.to_string_lossy(),
        ])
        .creation_flags(0x0800_0000)
        .status()
        .map_err(|e| format!("extract zip: {e}"))?;
    if !status.success() {
        return Err("failed to extract inference engine archive".into());
    }
    Ok(())
}

#[cfg(windows)]
fn download_engine() -> Result<(), String> {
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(20))
        .build();
    let rels: serde_json::Value = agent
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5")
        .set("User-Agent", "Blackwall")
        .call()
        .map_err(|e| format!("fetch llama.cpp releases: {e}"))?
        .into_json()
        .map_err(|e| format!("parse releases json: {e}"))?;

    let arr = rels
        .as_array()
        .ok_or_else(|| "unexpected releases response".to_string())?;

    // Prefer CUDA 12.4/13.5 for NVIDIA 6GB+ GPUs, falling back to Vulkan, then CPU.
    let prefs = [
        "bin-win-cuda-13.5-x64.zip",
        "bin-win-cuda-12.4-x64.zip",
        "bin-win-vulkan-x64.zip",
        "bin-win-cpu-x64.zip",
    ];
    let mut chosen: Option<(String, String, Option<String>)> = None;
    for rel in arr {
        let Some(assets) = rel.get("assets").and_then(|v| v.as_array()) else {
            continue;
        };
        for suffix in prefs {
            if let Some(a) = assets.iter().find(|a| {
                let n = a.get("name").and_then(|v| v.as_str()).unwrap_or("");
                n.ends_with(suffix) && !n.starts_with("cudart-")
            }) {
                let name = a["name"].as_str().unwrap_or("").to_string();
                let url = a["browser_download_url"].as_str().unwrap_or("").to_string();
                // Matching cudart runtime zip when using CUDA builds
                let cudart = if suffix.contains("cuda-13.5") {
                    assets.iter().find_map(|c| {
                        let cn = c.get("name").and_then(|v| v.as_str())?;
                        if cn == "cudart-llama-bin-win-cuda-13.5-x64.zip" {
                            c.get("browser_download_url")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string())
                        } else {
                            None
                        }
                    })
                } else if suffix.contains("cuda-12.4") {
                    assets.iter().find_map(|c| {
                        let cn = c.get("name").and_then(|v| v.as_str())?;
                        if cn == "cudart-llama-bin-win-cuda-12.4-x64.zip" {
                            c.get("browser_download_url")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string())
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };
                chosen = Some((name, url, cudart));
                break;
            }
        }
        if chosen.is_some() {
            break;
        }
    }

    let (_name, url, cudart_opt) =
        chosen.ok_or_else(|| "no compatible Windows llama.cpp release found".to_string())?;
    let dir = builtin_dir();
    let engine_dir = dir.join("engine");
    fs::create_dir_all(&engine_dir).map_err(|e| format!("create engine dir: {e}"))?;

    let flag = cancel_flag();
    let eng_zip = dir.join("llama-engine.zip");
    if let Err(e) = download_file(&url, &eng_zip, "Downloading engine…") {
        let _ = fs::remove_file(&eng_zip);
        return Err(e);
    }
    if is_cancelled(&flag) {
        let _ = fs::remove_file(&eng_zip);
        return Err("__CANCELLED__".into());
    }
    extract_zip(&eng_zip, &engine_dir)?;
    let _ = fs::remove_file(&eng_zip);

    if let Some(rt_url) = cudart_opt {
        if is_cancelled(&flag) {
            return Err("__CANCELLED__".into());
        }
        let rt_zip = dir.join("llama-cudart.zip");
        if let Err(e) = download_file(&rt_url, &rt_zip, "Downloading GPU runtime…") {
            let _ = fs::remove_file(&rt_zip);
            return Err(e);
        }
        if is_cancelled(&flag) {
            let _ = fs::remove_file(&rt_zip);
            return Err("__CANCELLED__".into());
        }
        extract_zip(&rt_zip, &engine_dir)?;
        let _ = fs::remove_file(&rt_zip);
    }
    Ok(())
}

/// Kick off one-click download of both the inference engine (if missing) and
/// `Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf` on a background thread.
pub fn start_download() {
    if matches!(
        current_status(),
        BuiltinStatus::Downloading { .. } | BuiltinStatus::Starting
    ) {
        return;
    }
    let flag = cancel_flag();
    flag.store(false, Ordering::SeqCst);
    set_status(BuiltinStatus::Downloading {
        done_bytes: 0,
        total_bytes: 0,
    });
    std::thread::spawn(move || {
        #[cfg(windows)]
        if find_engine_exe().is_none()
            && let Err(e) = download_engine() {
                if e != "__CANCELLED__" && !is_cancelled(&flag) {
                    set_status(BuiltinStatus::Error(e));
                }
                return;
            }
        #[cfg(not(windows))]
        if find_engine_exe().is_none() {
            set_status(BuiltinStatus::Error(
                "Please install llama-server on PATH".into(),
            ));
            return;
        }

        if is_cancelled(&flag) {
            return;
        }

        if !is_model_downloaded()
            && let Err(e) = download_file(
                BUILTIN_MODEL_URL,
                &model_path(),
                "Downloading Nemotron 3.5 Bolt E2B…",
            ) {
                if e != "__CANCELLED__" && !is_cancelled(&flag) {
                    set_status(BuiltinStatus::Error(e));
                }
                return;
            }
        if !is_cancelled(&flag) {
            set_status(BuiltinStatus::Ready);
        }
    });
}

fn health_ok() -> bool {
    let url = format!("http://127.0.0.1:{BUILTIN_PORT}/health");
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_millis(800))
        .build();
    agent.get(&url).call().map(|r| r.status() == 200).unwrap_or(false)
}

/// Start the built-in `llama-server` tuned for 6GB+ GPUs:
/// 64K (65536) full context, INT8/Q8_0 KV cache, Flash Attention, full GPU offload.
pub fn ensure_running() -> Result<(), String> {
    if health_ok() {
        set_status(BuiltinStatus::Running);
        return Ok(());
    }
    let exe = find_engine_exe()
        .ok_or_else(|| "built-in engine not installed; click Download in Settings → Providers".to_string())?;
    let model = model_path();
    if !is_model_downloaded() {
        return Err("built-in model not downloaded; click Download in Settings → Providers".into());
    }

    set_status(BuiltinStatus::Starting);
    let mut cmd = Command::new(&exe);
    cmd.args([
        "-m",
        &model.to_string_lossy(),
        "--host",
        "127.0.0.1",
        "--port",
        &BUILTIN_PORT.to_string(),
        "-c",
        &BUILTIN_CTX.to_string(),
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "-fa",
        "on",
        "-ngl",
        "99",
        "--parallel",
        "1",
        "--batch-size",
        "2048",
        "--ubatch-size",
        "512",
        "--cache-ram",
        "2048",
        "--no-warmup",
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    if let Some(parent) = exe.parent() {
        cmd.current_dir(parent);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let child = cmd
        .spawn()
        .map_err(|e| format!("failed to start llama-server: {e}"))?;
    if let Ok(mut g) = state().lock() {
        g.child = Some(child);
    }

    // Wait up to 45s for model + 64K Q8 KV cache allocation.
    let deadline = Instant::now() + Duration::from_secs(45);
    while Instant::now() < deadline {
        if health_ok() {
            set_status(BuiltinStatus::Running);
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    set_status(BuiltinStatus::Error("built-in server timed out starting".into()));
    Err("built-in server timed out starting".into())
}

pub fn stop() {
    if let Ok(mut g) = state().lock() {
        if let Some(mut c) = g.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        g.status = if is_installed() {
            BuiltinStatus::Ready
        } else {
            BuiltinStatus::NotInstalled
        };
    }
}

fn kill_orphan_engine() {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("taskkill")
            .args(["/F", "/IM", "llama-server.exe"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("pkill")
            .args(["-f", "llama-server"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

pub fn remove_files() -> Result<(), String> {
    stop();
    let dir = builtin_dir();
    let model = model_path();
    let model_part = model.with_extension("part");

    if !dir.exists() && !model.exists() && !model_part.exists() {
        set_status(BuiltinStatus::NotInstalled);
        return Ok(());
    }

    let mut last_err: Option<String> = None;
    for attempt in 0..10 {
        if attempt == 1 {
            // Clear any orphaned llama-server process holding the GGUF/DLL lock.
            kill_orphan_engine();
        }
        let mut ok = true;
        if model_part.exists()
            && let Err(e) = fs::remove_file(&model_part) {
                last_err = Some(format!("remove temp model: {e}"));
                ok = false;
            }
        if model.exists()
            && let Err(e) = fs::remove_file(&model) {
                last_err = Some(format!("remove model: {e}"));
                ok = false;
            }
        if dir.exists()
            && let Err(e) = fs::remove_dir_all(&dir) {
                last_err = Some(format!("remove builtin dir: {e}"));
                ok = false;
            }
        if ok && !model.exists() && !dir.exists() {
            set_status(BuiltinStatus::NotInstalled);
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(150));
    }

    let msg = last_err.unwrap_or_else(|| "could not delete built-in model files".into());
    set_status(BuiltinStatus::Error(msg.clone()));
    Err(msg)
}
