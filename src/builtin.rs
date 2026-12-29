use crate::config::{AppConfig, ModelModalities, ModelSpec, ProviderConfig, data_dir};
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
/// Pack of Pups (`https://huggingface.co/LoyalAI/Pack-of-Pups`) is a 35B
/// ternary Qwen4 mixture-of-experts model. Loyal ships a custom packed format
/// for vLLM; Blackwall uses the bit-exact GGUF repack with the same ternary
/// experts and Engram table so it can run through a local llama.cpp server.
pub const PACK_OF_PUPS_MODEL_ID: &str = "loyalai/pack-of-pups";
pub const PACK_OF_PUPS_MODEL_NAME: &str = "Pack of Pups";
pub const PACK_OF_PUPS_MODEL_FILE: &str = "pack-of-pups-PTQ1_S.gguf";
pub const PACK_OF_PUPS_MODEL_URL: &str = "https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF/resolve/main/pack-of-pups-PTQ1_S.gguf";
/// Practical ceiling used by the built-in runtime: about 252K tokens. The
/// model supports more on very large machines, but this is the upper end of
/// the adaptive device-memory budget (the 12GB/16GB reference setup uses it).
pub const PACK_OF_PUPS_MAX_CTX: u32 = 258_048;
pub const BUILTIN_PORT: u16 = 18432;
pub const BUILTIN_CTX: u32 = 65536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinModel {
    Nemotron,
    PackOfPups,
}

#[derive(Clone, Copy, Debug)]
pub struct BuiltinFile {
    pub name: &'static str,
    pub url: &'static str,
}

impl BuiltinModel {
    pub const ALL: [BuiltinModel; 2] = [BuiltinModel::Nemotron, BuiltinModel::PackOfPups];

    pub fn id(self) -> &'static str {
        match self {
            BuiltinModel::Nemotron => BUILTIN_MODEL_ID,
            BuiltinModel::PackOfPups => PACK_OF_PUPS_MODEL_ID,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            BuiltinModel::Nemotron => BUILTIN_MODEL_NAME,
            BuiltinModel::PackOfPups => PACK_OF_PUPS_MODEL_NAME,
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.id() == id)
    }

    pub fn files(self) -> &'static [BuiltinFile] {
        const NEMOTRON: &[BuiltinFile] = &[BuiltinFile {
            name: BUILTIN_MODEL_FILE,
            url: BUILTIN_MODEL_URL,
        }];
        const PACK: &[BuiltinFile] = &[BuiltinFile {
            name: PACK_OF_PUPS_MODEL_FILE,
            url: PACK_OF_PUPS_MODEL_URL,
        }];
        match self {
            BuiltinModel::Nemotron => NEMOTRON,
            BuiltinModel::PackOfPups => PACK,
        }
    }

    fn folder(self) -> &'static str {
        match self {
            BuiltinModel::Nemotron => "",
            BuiltinModel::PackOfPups => "pack-of-pups",
        }
    }

    pub fn model_dir(self) -> PathBuf {
        let dir = builtin_dir();
        if self.folder().is_empty() {
            dir
        } else {
            dir.join(self.folder())
        }
    }

    pub fn model_path(self) -> PathBuf {
        let f = self.files().first().expect("built-in model has files");
        self.model_dir().join(f.name)
    }

    fn min_file_bytes(self) -> u64 {
        match self {
            // Tiny files are partial/placeholder downloads; the real weights are GB-sized.
            BuiltinModel::Nemotron => 500 * 1024 * 1024,
            BuiltinModel::PackOfPups => 1024 * 1024 * 1024,
        }
    }

    pub fn is_downloaded(self) -> bool {
        self.files().iter().all(|f| {
            let p = self.model_dir().join(f.name);
            fs::metadata(&p)
                .map(|m| m.is_file() && m.len() > self.min_file_bytes())
                .unwrap_or(false)
        })
    }

    pub fn engine_dir(self) -> PathBuf {
        match self {
            BuiltinModel::Nemotron => builtin_dir().join("engine"),
            // Aidevgen's llama.cpp fork ships PTQ1_S + Qwen4exp support and
            // Qwen4-specific kernels; the stock archive cannot load PTQ1_S.
            BuiltinModel::PackOfPups => builtin_dir().join("engine-pack-of-pups"),
        }
    }

    /// Adaptive context window based on the memory this device can actually
    /// hold. On a 12 GB card + 16 GB RAM (the reference setup) the full 262k
    /// context fits; smaller devices step down instead of failing to start.
    pub fn context_tokens(self) -> u32 {
        match self {
            BuiltinModel::Nemotron => BUILTIN_CTX,
            BuiltinModel::PackOfPups => pack_of_pups_context_tokens(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum BuiltinStatus {
    NotInstalled,
    Downloading { done_bytes: u64, total_bytes: u64 },
    Ready,
    Starting,
    Running,
    Error(String),
}

struct ModelRuntime {
    status: BuiltinStatus,
    cancel_dl: Arc<AtomicBool>,
}

struct BuiltinRuntime {
    models: Vec<ModelRuntime>,
    child: Option<Child>,
    running: Option<BuiltinModel>,
}

fn model_idx(model: BuiltinModel) -> usize {
    match model {
        BuiltinModel::Nemotron => 0,
        BuiltinModel::PackOfPups => 1,
    }
}

fn state() -> &'static Arc<Mutex<BuiltinRuntime>> {
    static ST: OnceLock<Arc<Mutex<BuiltinRuntime>>> = OnceLock::new();
    ST.get_or_init(|| {
        let models = BuiltinModel::ALL
            .into_iter()
            .map(|model| ModelRuntime {
                status: if model.is_downloaded() && find_engine_exe_for(model).is_some() {
                    BuiltinStatus::Ready
                } else {
                    BuiltinStatus::NotInstalled
                },
                cancel_dl: Arc::new(AtomicBool::new(false)),
            })
            .collect();
        Arc::new(Mutex::new(BuiltinRuntime {
            models,
            child: None,
            running: None,
        }))
    })
}

fn model_flag(model: BuiltinModel) -> Arc<AtomicBool> {
    state()
        .lock()
        .map(|g| Arc::clone(&g.models[model_idx(model)].cancel_dl))
        .unwrap_or_else(|_| Arc::new(AtomicBool::new(false)))
}

pub fn cancel_download_for(model: BuiltinModel) {
    if let Ok(mut g) = state().lock() {
        let idx = model_idx(model);
        g.models[idx].cancel_dl.store(true, Ordering::SeqCst);
        if matches!(g.models[idx].status, BuiltinStatus::Downloading { .. }) {
            g.models[idx].status = if model.is_downloaded() && find_engine_exe_for(model).is_some() {
                BuiltinStatus::Ready
            } else {
                BuiltinStatus::NotInstalled
            };
        }
    }
}

#[allow(dead_code)]
pub fn cancel_download() {
    cancel_download_for(BuiltinModel::Nemotron);
}

fn is_cancelled(flag: &AtomicBool) -> bool {
    flag.load(Ordering::Relaxed)
}

pub fn builtin_dir() -> PathBuf {
    data_dir().join("builtin")
}

#[allow(dead_code)]
pub fn model_path() -> PathBuf {
    BuiltinModel::Nemotron.model_path()
}

#[allow(dead_code)]
pub fn model_path_for(model: BuiltinModel) -> PathBuf {
    model.model_path()
}

#[allow(dead_code)]
pub fn engine_exe_path() -> PathBuf {
    let name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    BuiltinModel::Nemotron.engine_dir().join(name)
}

fn find_named_file(dir: &std::path::Path, name: &str, depth: u8) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if p.file_name().and_then(|n| n.to_str()) == Some(name) {
                return Some(p);
            }
        } else if depth > 0
            && let Some(found) = find_named_file(&p, name, depth - 1)
        {
            return Some(found);
        }
    }
    None
}

pub fn find_engine_exe_for(model: BuiltinModel) -> Option<PathBuf> {
    #[cfg(windows)]
    let name = "llama-server.exe";
    #[cfg(not(windows))]
    let name = "llama-server";
    let local = find_named_file(&model.engine_dir(), name, 4)
        .or_else(|| {
            let direct = model.engine_dir().join(name);
            direct.is_file().then_some(direct)
        });
    if local.is_some() {
        return local;
    }
    // The Nemotron model works with a stock llama-server on PATH. Pack of Pups
    // needs the PTQ1_S/Qwen4-capable fork, so it does not silently fall back.
    if model != BuiltinModel::Nemotron {
        return None;
    }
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

#[allow(dead_code)]
pub fn find_engine_exe() -> Option<PathBuf> {
    find_engine_exe_for(BuiltinModel::Nemotron)
}

#[allow(dead_code)]
pub fn is_model_downloaded() -> bool {
    BuiltinModel::Nemotron.is_downloaded()
}

pub fn is_installed_model(model: BuiltinModel) -> bool {
    model.is_downloaded() && find_engine_exe_for(model).is_some()
}

#[allow(dead_code)]
pub fn is_installed() -> bool {
    is_installed_model(BuiltinModel::Nemotron)
}

pub fn status_for(model: BuiltinModel) -> BuiltinStatus {
    let st = state();
    let mut guard = match st.lock() {
        Ok(g) => g,
        Err(_) => return BuiltinStatus::Error("state lock poisoned".into()),
    };
    let idx = model_idx(model);
    if guard.running == Some(model)
        && let Some(c) = guard.child.as_mut()
        && let Ok(Some(_)) = c.try_wait()
    {
        guard.child = None;
        guard.running = None;
        guard.models[idx].status = if is_installed_model(model) {
            BuiltinStatus::Ready
        } else {
            BuiltinStatus::NotInstalled
        };
    }
    guard.models[idx].status.clone()
}

pub fn running_model() -> Option<BuiltinModel> {
    state().lock().ok().and_then(|g| g.running)
}

#[allow(dead_code)]
pub fn current_status() -> BuiltinStatus {
    status_for(running_model().unwrap_or(BuiltinModel::Nemotron))
}

pub fn base_url() -> String {
    format!("http://127.0.0.1:{BUILTIN_PORT}/v1")
}

fn gpu_vram_mib() -> u64 {
    static VRAM: OnceLock<u64> = OnceLock::new();
    *VRAM.get_or_init(|| {
        let mut best = nvidia_vram_mib();
        if best == 0 {
            // AMD/Intel cards do not answer nvidia-smi. Windows exposes each
            // display adapter's real dedicated memory in the display class
            // registry key (WMI AdapterRAM is capped at 4 GB).
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                let script = "$k=(Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | ForEach-Object { if ($_.'HardwareInformation.qwMemorySize') { [uint64]$_.'HardwareInformation.qwMemorySize' } } | Measure-Object -Maximum).Maximum; if ($k) { [math]::Round($k/1MB) }";
                if let Ok(out) = Command::new("powershell")
                    .args(["-NoProfile", "-Command", script])
                    .creation_flags(0x0800_0000)
                    .output()
                    && out.status.success()
                {
                    best = String::from_utf8_lossy(&out.stdout)
                        .trim()
                        .parse::<u64>()
                        .unwrap_or(0);
                }
            }
        }
        best
    })
}

fn nvidia_vram_mib() -> u64 {
    static VRAM: OnceLock<u64> = OnceLock::new();
    *VRAM.get_or_init(|| {
        #[cfg(windows)]
        let out = {
            use std::os::windows::process::CommandExt;
            Command::new("nvidia-smi")
                .args([
                    "--query-gpu=memory.total",
                    "--format=csv,noheader,nounits",
                ])
                .creation_flags(0x0800_0000)
                .output()
        };
        #[cfg(not(windows))]
        let out = Command::new("nvidia-smi")
            .args([
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output();
        let mut best = 0u64;
        if let Ok(out) = out
            && out.status.success()
        {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if let Ok(mib) = line.trim().parse::<u64>() {
                    best = best.max(mib);
                }
            }
        }
        best
    })
}

fn system_ram_gb() -> u64 {
    static RAM: OnceLock<u64> = OnceLock::new();
    *RAM.get_or_init(|| {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            if let Ok(out) = Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)",
                ])
                .creation_flags(0x0800_0000)
                .output()
                && out.status.success()
            {
                return String::from_utf8_lossy(&out.stdout)
                    .trim()
                    .parse::<u64>()
                    .unwrap_or(0);
            }
            0
        }
        #[cfg(target_os = "linux")]
        {
            let text = fs::read_to_string("/proc/meminfo").unwrap_or_default();
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0);
                    return kb / (1024 * 1024);
                }
            }
            0
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            0
        }
    })
}

/// Pick a practical context window from real device memory instead of asking
/// every device to allocate the model's maximum. The reference 12 GB GPU +
/// 16 GB RAM setup supports the full 262k window.
pub fn pack_of_pups_context_tokens() -> u32 {
    static CTX: OnceLock<u32> = OnceLock::new();
    *CTX.get_or_init(|| pack_of_pups_context_for(gpu_vram_mib(), system_ram_gb()))
}

fn pack_of_pups_context_for(vram_mib: u64, ram_gb: u64) -> u32 {
    if vram_mib >= 24_000 || (vram_mib >= 12_000 && ram_gb >= 16) {
        PACK_OF_PUPS_MAX_CTX
    } else if vram_mib >= 10_000 && ram_gb >= 16 {
        196_608
    } else if vram_mib >= 8_000 && ram_gb >= 16 {
        131_072
    } else if vram_mib >= 6_000 && ram_gb >= 16 {
        65_536
    } else if vram_mib >= 6_000 {
        32_768
    } else if ram_gb >= 64 {
        65_536
    } else if ram_gb >= 32 {
        32_768
    } else if ram_gb >= 16 {
        16_384
    } else {
        8_192
    }
}

/// How many MoE layers should keep experts on the CPU for the Pack of Pups
/// runtime. This leaves GPU space for shared weights, KV cache, and the
/// attention layers on smaller cards.
fn pack_of_pups_n_cpu_moe(vram_mib: u64) -> u32 {
    if vram_mib >= 24_000 {
        0
    } else if vram_mib >= 16_000 {
        3
    } else if vram_mib >= 12_000 {
        11
    } else if vram_mib >= 10_000 {
        18
    } else if vram_mib >= 8_000 {
        24
    } else if vram_mib >= 6_000 {
        32
    } else {
        40
    }
}

pub fn model_spec(model: BuiltinModel) -> ModelSpec {
    match model {
        BuiltinModel::Nemotron => ModelSpec {
            id: BUILTIN_MODEL_ID.into(),
            display_name: Some(BUILTIN_MODEL_NAME.into()),
            reasoning_levels: vec!["off".into(), "high".into()],
            enabled: true,
            // The bundled Nemotron model is text-only: never offer media to it.
            modalities: Some(ModelModalities::text_only()),
            context_window: Some(BUILTIN_CTX as u64),
            max_output_tokens: Some(16_384),
        },
        BuiltinModel::PackOfPups => ModelSpec {
            id: PACK_OF_PUPS_MODEL_ID.into(),
            display_name: Some(PACK_OF_PUPS_MODEL_NAME.into()),
            reasoning_levels: vec!["off".into(), "low".into(), "high".into(), "xhigh".into()],
            enabled: true,
            modalities: Some(ModelModalities::text_only()),
            context_window: Some(model.context_tokens() as u64),
            max_output_tokens: Some(32_768),
        },
    }
}

pub fn installed_models() -> Vec<BuiltinModel> {
    BuiltinModel::ALL
        .into_iter()
        .filter(|m| is_installed_model(*m))
        .collect()
}

/// Provider configuration containing every installed built-in model.
pub fn installed_provider_config() -> ProviderConfig {
    let models = installed_models()
        .into_iter()
        .map(model_spec)
        .collect::<Vec<_>>();
    ProviderConfig {
        display_name: BUILTIN_PROVIDER_NAME.into(),
        base_url: base_url(),
        api_key: None,
        models: if models.is_empty() {
            vec![model_spec(BuiltinModel::Nemotron)]
        } else {
            models
        },
        lifecycle: None,
        inline_tools: false,
    }
}

/// Default provider configuration for the built-in `Blackwall` local provider.
pub fn default_provider_config() -> ProviderConfig {
    ProviderConfig {
        display_name: BUILTIN_PROVIDER_NAME.into(),
        base_url: base_url(),
        api_key: None,
        models: vec![model_spec(BuiltinModel::Nemotron)],
        lifecycle: None,
        inline_tools: false,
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
            .args([
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .creation_flags(0x0800_0000)
            .output()
    };
    #[cfg(not(windows))]
    let smi_out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();

    if let Ok(out) = smi_out
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            if let Some((_name, mem_str)) = line.rsplit_once(',')
                && let Ok(mib) = mem_str.trim().parse::<u64>()
                && mib >= 5800
            {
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

/// Pinned Aidevgen engine release. Its llama.cpp fork includes PTQ1_S and
/// Qwen4exp support plus Qwen4-specific speed kernels, and ships a prebuilt
/// Windows llama-server.exe.
const AIDEVGEN_WIN_URL: &str =
    "https://github.com/aiddevgen-dev/aidevgen-engine/releases/download/v1.2.7/aidevgen-windows-x64.zip";

/// Ensure the selected built-in model + engine are downloaded (if missing) and running.
pub fn ensure_downloaded_and_running(
    model_id: &str,
    cancel: &AtomicBool,
    mut on_status: impl FnMut(String),
) -> Result<(), String> {
    let model = BuiltinModel::from_id(model_id)
        .ok_or_else(|| format!("unknown built-in model: {model_id}"))?;
    if !is_installed_model(model) {
        start_download(model);
        loop {
            if cancel.load(Ordering::SeqCst) {
                cancel_download_for(model);
                return Err("cancelled".into());
            }
            match status_for(model) {
                BuiltinStatus::Downloading {
                    done_bytes,
                    total_bytes,
                    ..
                } => {
                    if total_bytes > 0 {
                        on_status(format!(
                            "Downloading {}… ({:.0} / {:.0} MB)",
                            model.display_name(),
                            done_bytes as f64 / (1024.0 * 1024.0),
                            total_bytes as f64 / (1024.0 * 1024.0)
                        ));
                    } else {
                        on_status(format!("Downloading {}…", model.display_name()));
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
    on_status(format!("Starting {}…", model.display_name()));
    ensure_running(model)
}

fn model_specs_equal(a: &[ModelSpec], b: &[ModelSpec]) -> bool {
    serde_json::to_string(a).ok() == serde_json::to_string(b).ok()
}

/// Ensure the built-in `Blackwall` provider is registered in `config` with
/// every installed built-in model.
pub fn sync_provider(config: &mut AppConfig) -> bool {
    let installed = installed_models();
    let existing = config
        .providers
        .iter()
        .position(|p| p.display_name == BUILTIN_PROVIDER_NAME);
    if installed.is_empty() {
        if let Some(idx) = existing {
            config.providers.remove(idx);
            return true;
        }
        return false;
    }
    let desired = installed_provider_config();
    if let Some(idx) = existing {
        let p = &mut config.providers[idx];
        let changed = p.base_url != desired.base_url
            || p.api_key.is_some()
            || p.lifecycle.is_some()
            || p.inline_tools
            || !model_specs_equal(&p.models, &desired.models);
        if changed {
            *p = desired;
            return true;
        }
        return false;
    }
    config.providers.insert(0, desired);
    true
}

fn set_status(model: BuiltinModel, status: BuiltinStatus) {
    if let Ok(mut g) = state().lock() {
        g.models[model_idx(model)].status = status;
    }
}

fn download_file(
    model: BuiltinModel,
    flag: &AtomicBool,
    url: &str,
    dest: &PathBuf,
    stage: &str,
) -> Result<(), String> {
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
    if is_cancelled(flag) {
        return Err("__CANCELLED__".into());
    }
    loop {
        if is_cancelled(flag) {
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
        if last_report.elapsed() >= Duration::from_millis(80) && !is_cancelled(flag) {
            set_status(
                model,
                BuiltinStatus::Downloading {
                    done_bytes: done,
                    total_bytes: total,
                },
            );
            last_report = Instant::now();
        }
    }
    if is_cancelled(flag) {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err("__CANCELLED__".into());
    }
    file.flush().map_err(|e| format!("flush {stage}: {e}"))?;
    drop(file);
    fs::rename(&tmp, dest).map_err(|e| format!("finalize {stage}: {e}"))?;
    Ok(())
}

fn extract_archive(archive: &std::path::Path, out_dir: &std::path::Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create engine dir: {e}"))?;
    let mut cmd = Command::new("tar");
    cmd.args([
        "-xf",
        &archive.to_string_lossy(),
        "-C",
        &out_dir.to_string_lossy(),
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let status = cmd
        .status()
        .map_err(|e| format!("extract engine archive: {e}"))?;
    if !status.success() {
        return Err("failed to extract inference engine archive".into());
    }
    Ok(())
}

#[cfg(windows)]
fn download_engine_nemotron(model: BuiltinModel, flag: &AtomicBool) -> Result<(), String> {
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

    // Prefer CUDA 13.5/12.4 for NVIDIA GPUs, falling back to Vulkan, then CPU.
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
    let engine_dir = model.engine_dir();
    fs::create_dir_all(&engine_dir).map_err(|e| format!("create engine dir: {e}"))?;

    let eng_zip = dir.join("llama-engine.zip");
    if let Err(e) = download_file(model, flag, &url, &eng_zip, "Downloading engine…") {
        let _ = fs::remove_file(&eng_zip);
        return Err(e);
    }
    if is_cancelled(flag) {
        let _ = fs::remove_file(&eng_zip);
        return Err("__CANCELLED__".into());
    }
    extract_archive(&eng_zip, &engine_dir)?;
    let _ = fs::remove_file(&eng_zip);

    if let Some(rt_url) = cudart_opt {
        if is_cancelled(flag) {
            return Err("__CANCELLED__".into());
        }
        let rt_zip = dir.join("llama-cudart.zip");
        if let Err(e) = download_file(model, flag, &rt_url, &rt_zip, "Downloading GPU runtime…") {
            let _ = fs::remove_file(&rt_zip);
            return Err(e);
        }
        if is_cancelled(flag) {
            let _ = fs::remove_file(&rt_zip);
            return Err("__CANCELLED__".into());
        }
        extract_archive(&rt_zip, &engine_dir)?;
        let _ = fs::remove_file(&rt_zip);
    }
    Ok(())
}

#[cfg(windows)]
fn download_engine_pack_of_pups(model: BuiltinModel, flag: &AtomicBool) -> Result<(), String> {
    let engine_dir = model.engine_dir();
    fs::create_dir_all(&engine_dir).map_err(|e| format!("create engine dir: {e}"))?;
    let archive = builtin_dir().join("aidevgen-windows-x64.zip");
    if let Err(e) = download_file(
        model,
        flag,
        AIDEVGEN_WIN_URL,
        &archive,
        "Downloading Pack of Pups inference engine…",
    ) {
        let _ = fs::remove_file(&archive);
        return Err(e);
    }
    if is_cancelled(flag) {
        let _ = fs::remove_file(&archive);
        return Err("__CANCELLED__".into());
    }
    extract_archive(&archive, &engine_dir)?;
    let _ = fs::remove_file(&archive);
    if find_engine_exe_for(model).is_none() {
        return Err("engine archive did not contain llama-server".into());
    }
    Ok(())
}

/// Kick off one-click download of the inference engine (if missing) and the
/// selected model's GGUF files on a background thread.
pub fn start_download(model: BuiltinModel) {
    if matches!(
        status_for(model),
        BuiltinStatus::Downloading { .. } | BuiltinStatus::Starting
    ) {
        return;
    }
    let flag = model_flag(model);
    flag.store(false, Ordering::SeqCst);
    set_status(
        model,
        BuiltinStatus::Downloading {
            done_bytes: 0,
            total_bytes: 0,
        },
    );
    std::thread::spawn(move || {
        if find_engine_exe_for(model).is_none() {
            #[cfg(windows)]
            {
                let res = match model {
                    BuiltinModel::Nemotron => download_engine_nemotron(model, &flag),
                    BuiltinModel::PackOfPups => download_engine_pack_of_pups(model, &flag),
                };
                if let Err(e) = res {
                    if e != "__CANCELLED__" && !is_cancelled(&flag) {
                        set_status(model, BuiltinStatus::Error(e));
                    }
                    return;
                }
            }
            #[cfg(not(windows))]
            {
                let msg = match model {
                    BuiltinModel::Nemotron => {
                        "Please install llama-server on PATH to run Nemotron".to_string()
                    }
                    BuiltinModel::PackOfPups => {
                        "Pack of Pups needs a PTQ1_S-capable llama-server on PATH (Aidevgen/PrismML build)"
                            .to_string()
                    }
                };
                set_status(model, BuiltinStatus::Error(msg));
                return;
            }
        }
        if is_cancelled(&flag) {
            return;
        }
        for file in model.files() {
            let dest = model.model_dir().join(file.name);
            let already = fs::metadata(&dest)
                .map(|m| m.is_file() && m.len() > model.min_file_bytes())
                .unwrap_or(false);
            if already {
                continue;
            }
            let label = format!("Downloading {}…", model.display_name());
            if let Err(e) = download_file(model, &flag, file.url, &dest, &label) {
                if e != "__CANCELLED__" && !is_cancelled(&flag) {
                    set_status(model, BuiltinStatus::Error(e));
                }
                return;
            }
        }
        if !is_cancelled(&flag) {
            set_status(model, BuiltinStatus::Ready);
        }
    });
}

fn health_ok() -> bool {
    let url = format!("http://127.0.0.1:{BUILTIN_PORT}/health");
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_millis(800))
        .build();
    agent
        .get(&url)
        .call()
        .map(|r| r.status() == 200)
        .unwrap_or(false)
}

fn server_args(model: BuiltinModel) -> Vec<String> {
    let model_file = model.model_path().to_string_lossy().into_owned();
    let ctx = model.context_tokens();
    match model {
        BuiltinModel::Nemotron => vec![
            "-m".into(),
            model_file,
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            BUILTIN_PORT.to_string(),
            "-c".into(),
            ctx.to_string(),
            "--cache-type-k".into(),
            "q8_0".into(),
            "--cache-type-v".into(),
            "q8_0".into(),
            "-fa".into(),
            "on".into(),
            "-ngl".into(),
            "99".into(),
            "--parallel".into(),
            "1".into(),
            "--batch-size".into(),
            "2048".into(),
            "--ubatch-size".into(),
            "512".into(),
            "--cache-ram".into(),
            "2048".into(),
            "--no-warmup".into(),
        ],
        BuiltinModel::PackOfPups => {
            let vram = gpu_vram_mib();
            let use_gpu = vram >= 6_000;
            let mut args = vec![
                "-m".into(),
                model_file,
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                BUILTIN_PORT.to_string(),
                "-c".into(),
                ctx.to_string(),
                "--cache-type-k".into(),
                "q4_0".into(),
                "--cache-type-v".into(),
                "q4_0".into(),
                "-fa".into(),
                "on".into(),
                "--jinja".into(),
                "--reasoning".into(),
                "on".into(),
                "-ngl".into(),
                if use_gpu { "99" } else { "0" }.into(),
                "--parallel".into(),
                "1".into(),
                "--batch-size".into(),
                "2048".into(),
                "--ubatch-size".into(),
                "512".into(),
                "--cache-ram".into(),
                "2048".into(),
                "--no-warmup".into(),
                "--load-mode".into(),
                "mmap".into(),
                "--lazy-mode".into(),
                "on".into(),
                "-ot".into(),
                "per_layer_token_embd=CPU".into(),
                "--fit".into(),
                "off".into(),
                "--temp".into(),
                "1.0".into(),
                "--top-p".into(),
                "0.95".into(),
                "--top-k".into(),
                "20".into(),
                "--min-p".into(),
                "0.0".into(),
            ];
            let n_cpu_moe = pack_of_pups_n_cpu_moe(vram);
            if use_gpu && n_cpu_moe > 0 {
                args.push("--n-cpu-moe".into());
                args.push(n_cpu_moe.to_string());
            }
            args
        }
    }
}

/// Start the selected built-in model's `llama-server` tuned for the device.
pub fn ensure_running(model: BuiltinModel) -> Result<(), String> {
    // Serialize starts: the Settings button and the first harness request can
    // both ask for the same model at once. Without this, the second call would
    // stop the first call's fresh server and spawn a duplicate.
    static START_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let start_lock = START_LOCK.get_or_init(|| Mutex::new(()));
    let _start_guard = start_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if running_model() == Some(model) && health_ok() {
        set_status(model, BuiltinStatus::Running);
        return Ok(());
    }
    // Switching models uses the same port: stop the old server before starting
    // the new one. Only clear processes if the dedicated port is still held
    // (an orphan from a previous crash), never unrelated user servers.
    stop();
    if health_ok() {
        kill_orphan_engine();
        std::thread::sleep(Duration::from_millis(120));
    }

    let exe = find_engine_exe_for(model).ok_or_else(|| {
        format!(
            "{} inference engine not installed; click Download in Settings → Providers",
            model.display_name()
        )
    })?;
    if !model.is_downloaded() {
        return Err(format!(
            "{} model not downloaded; click Download in Settings → Providers",
            model.display_name()
        ));
    }

    set_status(model, BuiltinStatus::Starting);
    let mut cmd = Command::new(&exe);
    cmd.args(server_args(model))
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
        g.running = Some(model);
    }

    // Pack of Pups may mmap a 17 GB model and allocate a large KV cache.
    let wait_secs = if model == BuiltinModel::PackOfPups {
        120
    } else {
        45
    };
    let deadline = Instant::now() + Duration::from_secs(wait_secs);
    while Instant::now() < deadline {
        if health_ok() {
            set_status(model, BuiltinStatus::Running);
            return Ok(());
        }
        if let Ok(mut g) = state().lock()
            && let Some(c) = g.child.as_mut()
            && let Ok(Some(_)) = c.try_wait()
        {
            g.child = None;
            g.running = None;
            g.models[model_idx(model)].status =
                BuiltinStatus::Error("built-in server exited during startup".into());
            return Err("built-in server exited during startup".into());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let msg = format!("{} server timed out starting", model.display_name());
    stop();
    set_status(model, BuiltinStatus::Error(msg.clone()));
    Err(msg)
}

pub fn stop() {
    if let Ok(mut g) = state().lock() {
        if let Some(mut c) = g.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(model) = g.running.take() {
            let idx = model_idx(model);
            g.models[idx].status = if model.is_downloaded() && find_engine_exe_for(model).is_some() {
                BuiltinStatus::Ready
            } else {
                BuiltinStatus::NotInstalled
            };
        }
    }
}

fn kill_orphan_engine() {
    // Only clear a process that is actually holding Blackwall's dedicated
    // llama-server port. Never kill unrelated llama-server instances that a
    // user may be running on other ports.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let Ok(out) = Command::new("netstat")
            .args(["-ano", "-p", "tcp"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        else {
            return;
        };
        let port = format!(":{BUILTIN_PORT}");
        let mut pids: Vec<String> = Vec::new();
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() >= 5
                && cols[0].eq_ignore_ascii_case("TCP")
                && cols[1].ends_with(&port)
                && cols[4].chars().all(|c| c.is_ascii_digit())
                && !pids.iter().any(|p| p == cols[4])
            {
                pids.push(cols[4].to_string());
            }
        }
        for pid in pids {
            let _ = Command::new("taskkill")
                .args(["/F", "/T", "/PID", &pid])
                .creation_flags(CREATE_NO_WINDOW)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("sh")
            .args(["-c", &format!("fuser -k {BUILTIN_PORT}/tcp 2>/dev/null")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}
/// Remove one model's weight files while keeping the shared inference engine
/// and any other installed built-in model.
pub fn remove_model_files(model: BuiltinModel) -> Result<(), String> {
    if running_model() == Some(model) {
        stop();
    }
    let dir = model.model_dir();
    let mut last_err: Option<String> = None;
    for file in model.files() {
        let path = dir.join(file.name);
        let part = path.with_extension("part");
        for p in [&path, &part] {
            if p.exists()
                && let Err(e) = fs::remove_file(p)
            {
                last_err = Some(format!("remove {}: {e}", p.display()));
            }
        }
    }
    if model.folder() != "" && dir.exists() {
        if let Err(e) = fs::remove_dir_all(&dir) {
            last_err = Some(format!("remove model dir: {e}"));
        }
    }
    if let Some(e) = last_err {
        set_status(model, BuiltinStatus::Error(e.clone()));
        return Err(e);
    }
    set_status(
        model,
        if model.is_downloaded() && find_engine_exe_for(model).is_some() {
            BuiltinStatus::Ready
        } else {
            BuiltinStatus::NotInstalled
        },
    );
    Ok(())
}

/// Remove every built-in model and engine file (used when clearing the
/// built-in provider completely).
#[allow(dead_code)]
pub fn remove_files() -> Result<(), String> {
    stop();
    for model in BuiltinModel::ALL {
        remove_model_files(model)?;
    }
    let dir = builtin_dir();
    for engine in [BuiltinModel::Nemotron.engine_dir(), BuiltinModel::PackOfPups.engine_dir()] {
        if engine.exists()
            && let Err(e) = fs::remove_dir_all(&engine)
        {
            return Err(format!("remove engine dir: {e}"));
        }
    }
    let _ = dir;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_of_pups_context_scales_from_device_memory() {
        assert_eq!(pack_of_pups_context_for(12_288, 16), PACK_OF_PUPS_MAX_CTX);
        assert_eq!(pack_of_pups_context_for(24_576, 8), PACK_OF_PUPS_MAX_CTX);
        assert_eq!(pack_of_pups_context_for(10_240, 16), 196_608);
        assert_eq!(pack_of_pups_context_for(8_192, 16), 131_072);
        assert_eq!(pack_of_pups_context_for(6_144, 16), 65_536);
        assert_eq!(pack_of_pups_context_for(6_144, 8), 32_768);
        assert_eq!(pack_of_pups_context_for(0, 64), 65_536);
        assert_eq!(pack_of_pups_context_for(0, 32), 32_768);
        assert_eq!(pack_of_pups_context_for(0, 16), 16_384);
        assert_eq!(pack_of_pups_context_for(0, 8), 8_192);
        assert_eq!(pack_of_pups_n_cpu_moe(12_288), 11);
        assert_eq!(pack_of_pups_n_cpu_moe(16_384), 3);
        assert_eq!(pack_of_pups_n_cpu_moe(24_576), 0);
    }

    #[test]
    fn catalog_includes_pack_of_pups_with_device_aware_context() {
        let pack = BuiltinModel::from_id(PACK_OF_PUPS_MODEL_ID).expect("Pack of Pups registered");
        assert_eq!(pack, BuiltinModel::PackOfPups);
        assert_eq!(pack.display_name(), "Pack of Pups");
        assert_eq!(PACK_OF_PUPS_MAX_CTX, 258_048);
        let ctx = pack.context_tokens();
        assert!(
            (8_192..=PACK_OF_PUPS_MAX_CTX).contains(&ctx),
            "adaptive context out of range: {ctx}"
        );
        let spec = model_spec(pack);
        assert_eq!(spec.id, PACK_OF_PUPS_MODEL_ID);
        assert_eq!(spec.context_window, Some(ctx as u64));
        assert_eq!(spec.modalities, Some(ModelModalities::text_only()));
        assert!(spec.reasoning_levels.contains(&"xhigh".to_string()));
    }

    #[test]
    fn pack_of_pups_runtime_args_enable_long_context_and_fast_moe_streaming() {
        let model = BuiltinModel::PackOfPups;
        let rendered = server_args(model).join(" ");
        assert!(rendered.contains(&format!("-c {}", model.context_tokens())));
        assert!(rendered.contains("--cache-type-k q4_0"));
        assert!(rendered.contains("--cache-type-v q4_0"));
        assert!(rendered.contains("--jinja"));
        assert!(rendered.contains("--reasoning on"));
        assert!(rendered.contains("--lazy-mode on"));
        assert!(rendered.contains("per_layer_token_embd=CPU"));
        assert!(rendered.contains("--fit off"));
        assert!(rendered.contains("--temp 1.0"));
    }

    #[test]
    fn nemotron_remains_the_legacy_default_model() {
        let provider = default_provider_config();
        assert_eq!(provider.models.len(), 1);
        assert_eq!(provider.models[0].id, BUILTIN_MODEL_ID);
        assert_eq!(provider.models[0].context_window, Some(BUILTIN_CTX as u64));
    }
}