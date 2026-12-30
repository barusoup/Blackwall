use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

static CONFIG_FILE_LOCK: Mutex<()> = Mutex::new(());

/// Serializes read-modify-write updates to the user config between the UI and
/// live MCP management.
pub(crate) fn lock_config_file() -> MutexGuard<'static, ()> {
    CONFIG_FILE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Write config text atomically via temp file + rename. Caller holds the
/// config lock.
pub(crate) fn write_config_text(path: &std::path::Path, text: &str) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("create config dir: {e}"))?;
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, text).map_err(|e| format!("write config: {e}"))?;
    fs::rename(&tmp, path).map_err(|e| format!("commit config: {e}"))
}

/// Returns the per-user configuration directory (`%APPDATA%\Blackwall` on Windows).
pub fn data_dir() -> PathBuf {
    #[cfg(windows)]
    if let Ok(appdata) = std::env::var("APPDATA") {
        return PathBuf::from(appdata).join("Blackwall");
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        return PathBuf::from(home).join(".config").join("blackwall");
    }
    PathBuf::from(".blackwall")
}

pub fn config_path() -> PathBuf {
    data_dir().join("config.json")
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AppConfig {
    #[serde(default)]
    pub providers: Vec<ProviderConfig>,
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
    #[serde(default)]
    pub skills_dirs: Vec<String>,
    #[serde(default)]
    pub default_provider: Option<String>,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub default_reasoning_level: Option<String>,
}

/// User-defined provider configuration. No presets are built in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub display_name: String,
    pub base_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub models: Vec<ModelSpec>,
    #[serde(default)]
    pub lifecycle: Option<ServerLifecycle>,
    /// Some local OpenAI-compatible wrappers silently drop the request's
    /// `tools` array before it reaches the model. Enabling this includes the
    /// live tool names, descriptions, and parameter schemas in the static
    /// system prompt so the model can emit a real tool call in its own markup.
    #[serde(default, skip_serializing_if = "is_false")]
    pub inline_tools: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub reasoning_levels: Vec<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Input modalities auto-detected from the provider's `/models` response
    /// (silently, like `reasoning_levels`). `None` means the provider did not
    /// say, in which case [`ModelSpec::effective_modalities`] falls back to a
    /// conservative name-based inference and finally to text-only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<ModelModalities>,
    /// Total prompt+completion token window for this model. Auto-detected from
    /// `/models` metadata when the provider reports it; `None` falls back to
    /// runtime probing and model-family inference. May be set manually.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// Maximum answer/reasoning tokens for one model response. Auto-detected
    /// from `/models` when reported; otherwise the harness uses a generous
    /// bounded default and adapts if the provider rejects it. Override here if
    /// a model's output limit is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
}

/// Input modalities a chat model can consume. Mirrors the shape of
/// OpenAI-compatible `/models` metadata (`architecture.modality`,
/// `input_modalities`, `capabilities.vision`, …) across providers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelModalities {
    #[serde(default = "default_true")]
    pub text: bool,
    #[serde(default)]
    pub image: bool,
    #[serde(default)]
    pub video: bool,
    #[serde(default)]
    pub audio: bool,
}

impl Default for ModelModalities {
    fn default() -> Self {
        Self::text_only()
    }
}

impl ModelModalities {
    pub fn text_only() -> Self {
        Self {
            text: true,
            image: false,
            video: false,
            audio: false,
        }
    }

    /// Animated media (GIF/video) can be shown to this model somehow: either
    /// natively as video, or as extracted still frames via the frames tool.
    pub fn supports_animated(&self) -> bool {
        self.video || self.image
    }

    pub fn label(&self) -> String {
        let mut parts: Vec<&str> = Vec::new();
        if self.text {
            parts.push("text");
        }
        if self.image {
            parts.push("image");
        }
        if self.video {
            parts.push("video");
        }
        if self.audio {
            parts.push("audio");
        }
        if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join("+")
        }
    }
}

impl ModelSpec {
    /// Modalities to trust for gating/sending: the auto-detected value when
    /// the provider reported one, otherwise a silent name-based inference.
    pub fn effective_modalities(&self) -> ModelModalities {
        self.modalities
            .unwrap_or_else(|| infer_modalities(&self.id, self.display_name.as_deref()))
    }
}

/// Extract the model's context window from the many shapes OpenAI-compatible
/// `/models` endpoints use. Runtime/loaded context wins over training maxima.
pub fn detect_context_window_from_api(item: &serde_json::Value) -> Option<u64> {
    const KEYS: &[&str] = &[
        "loaded_context_length",
        "n_ctx",
        "context_window",
        "context_length",
        "max_model_len",
        "max_context_length",
        "model_max_length",
        "max_sequence_length",
        "max_seq_len",
        "max_position_embeddings",
        "n_ctx_train",
        "max_input_tokens",
        "input_token_limit",
        "context_size",
        "max_prompt_tokens",
        "context_tokens",
    ];
    fn positive(value: &serde_json::Value) -> Option<u64> {
        match value {
            serde_json::Value::Number(n) => n
                .as_u64()
                .or_else(|| {
                    n.as_f64()
                        .filter(|f| f.is_finite() && *f >= 1.0)
                        .map(|f| f as u64)
                })
                .filter(|n| *n >= 256),
            serde_json::Value::String(s) => s.trim().parse::<u64>().ok().filter(|n| *n >= 256),
            _ => None,
        }
    }
    fn find(value: &serde_json::Value, key: &str) -> Option<u64> {
        let serde_json::Value::Object(map) = value else {
            return None;
        };
        for (k, v) in map {
            if k.eq_ignore_ascii_case(key)
                && let Some(n) = positive(v)
            {
                return Some(n);
            }
        }
        for v in map.values() {
            if let Some(n) = find(v, key) {
                return Some(n);
            }
        }
        None
    }
    KEYS.iter().find_map(|key| find(item, key))
}

/// Extract the model's maximum output tokens from `/models` metadata, across
/// the common provider spellings. Returning `None` lets the harness choose a
/// bounded default instead of leaving the provider's small implicit limit in
/// force.
pub fn detect_max_output_from_api(item: &serde_json::Value) -> Option<u64> {
    const KEYS: &[&str] = &[
        "max_output_tokens",
        "max_completion_tokens",
        "output_token_limit",
        "outputTokenLimit",
        "output_token_limit_max",
        "max_output_length",
        "max_tokens",
    ];
    fn positive(value: &serde_json::Value) -> Option<u64> {
        match value {
            serde_json::Value::Number(n) => n
                .as_u64()
                .or_else(|| {
                    n.as_f64()
                        .filter(|f| f.is_finite() && *f >= 256.0)
                        .map(|f| f as u64)
                })
                .filter(|n| *n >= 256),
            serde_json::Value::String(s) => s.trim().parse::<u64>().ok().filter(|n| *n >= 256),
            _ => None,
        }
    }
    fn find(value: &serde_json::Value, key: &str) -> Option<u64> {
        let serde_json::Value::Object(map) = value else {
            return None;
        };
        for (k, v) in map {
            if k.eq_ignore_ascii_case(key)
                && let Some(n) = positive(v)
            {
                return Some(n);
            }
        }
        for v in map.values() {
            if let Some(n) = find(v, key) {
                return Some(n);
            }
        }
        None
    }
    KEYS.iter().find_map(|key| find(item, key))
}

fn modality_token_flags(token: &str, out: &mut ModelModalities, seen_input: &mut bool) {
    let t = token
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .to_ascii_lowercase();
    for part in t.split(|c: char| !c.is_ascii_alphanumeric()) {
        match part {
            "text" | "txt" => {
                out.text = true;
                *seen_input = true;
            }
            "image" | "images" | "img" | "vision" | "picture" | "photo" => {
                out.image = true;
                *seen_input = true;
            }
            "video" | "movie" | "motion" => {
                out.video = true;
                *seen_input = true;
            }
            "audio" | "sound" | "speech" | "voice" => {
                out.audio = true;
                *seen_input = true;
            }
            _ => {}
        }
    }
}

fn collect_modality_value(v: &serde_json::Value, out: &mut ModelModalities, seen: &mut bool) {
    match v {
        serde_json::Value::String(s) => modality_token_flags(s, out, seen),
        serde_json::Value::Array(arr) => {
            for x in arr {
                collect_modality_value(x, out, seen);
            }
        }
        serde_json::Value::Object(map) => {
            for (k, val) in map {
                let key = k.to_ascii_lowercase();
                let truthy = matches!(val, serde_json::Value::Bool(true))
                    || val.as_str().map(|s| {
                        matches!(
                            s.trim().to_ascii_lowercase().as_str(),
                            "true" | "yes" | "supported" | "input"
                        )
                    }) == Some(true);
                if !truthy {
                    continue;
                }
                match key.as_str() {
                    "vision"
                    | "image"
                    | "images"
                    | "image_input"
                    | "supports_image"
                    | "supports_vision"
                    | "supports_image_input"
                    | "imagein" => {
                        out.image = true;
                        *seen = true;
                    }
                    "video" | "video_input" | "supports_video" | "supports_video_input" => {
                        out.video = true;
                        *seen = true;
                    }
                    "audio" | "audio_input" | "supports_audio" | "supports_audio_input" => {
                        out.audio = true;
                        *seen = true;
                    }
                    "text" | "text_input" | "supports_text" => {
                        out.text = true;
                        *seen = true;
                    }
                    "multimodal" | "multimodality" => {
                        // Multimodal without detail: assume image in addition to text.
                        out.image = true;
                        *seen = true;
                    }
                    "input" | "inputs" => collect_modality_value(val, out, seen),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Parse input modalities out of one `/models` entry, across the shapes
/// providers actually emit (OpenRouter's `architecture.modality` /
/// `input_modalities`, LM Studio / llama.cpp `capabilities`, vLLM-style
/// nested maps, plain `vision: true` booleans, `supported_modalities`, …).
/// Returns `None` when the entry says nothing about modalities so the
/// caller can fall back to silent name-based inference.
pub fn detect_modalities_from_api(
    item: &serde_json::Value,
    model_id: &str,
    display_name: Option<&str>,
) -> Option<ModelModalities> {
    let mut out = ModelModalities::default();
    let mut seen = false;

    for key in [
        "input_modalities",
        "supported_modalities",
        "modalities",
        "input_modality",
        "modality",
    ] {
        if let Some(v) = item.get(key) {
            collect_modality_value(v, &mut out, &mut seen);
        }
    }
    if let Some(arch) = item.get("architecture") {
        for key in [
            "input_modalities",
            "supported_modalities",
            "modality",
            "modalities",
        ] {
            if let Some(v) = arch.get(key) {
                collect_modality_value(v, &mut out, &mut seen);
            }
        }
    }
    if let Some(caps) = item.get("capabilities") {
        collect_modality_value(caps, &mut out, &mut seen);
    }
    // Top-level boolean shorthand that may sit outside any nested map.
    collect_modality_value(item, &mut out, &mut seen);

    if seen {
        // Chat models always take text unless the entry is clearly a pure
        // audio/embedding endpoint.
        let s = model_id.to_ascii_lowercase();
        if !(s.contains("whisper")
            || s.contains("embed")
            || s.contains("tts")
            || (out.audio && !out.image && !out.text && s.contains("audio")))
        {
            out.text = true;
        }
        return Some(out);
    }

    // Ambiguous free-text hints in name/description fields.
    let mut hay = format!("{} {}", model_id, display_name.unwrap_or("")).to_ascii_lowercase();
    if let Some(d) = item.get("description").and_then(serde_json::Value::as_str) {
        hay.push(' ');
        hay.push_str(&d.to_ascii_lowercase());
    }
    if hay.contains("multimodal") || hay.contains("vision-language") {
        out.image = true;
        return Some(out);
    }
    None
}

/// Silent fallback inference from the model id when a provider reports no
/// modality metadata at all (common for local servers and manually added
/// models). Conservative: unknown models are treated as text-only so we
/// never offer an upload the model cannot consume.
pub fn infer_modalities(model_id: &str, display_name: Option<&str>) -> ModelModalities {
    let s = format!("{} {}", model_id, display_name.unwrap_or("")).to_ascii_lowercase();
    let compact: String = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect();

    let has = |needle: &str| s.contains(needle) || compact.contains(needle);

    // Non-chat endpoints first.
    if has("whisper") {
        return ModelModalities {
            text: false,
            image: false,
            video: false,
            audio: true,
        };
    }
    if has("embed") || has("rerank") || has("moderation") {
        return ModelModalities::text_only();
    }

    let mut m = ModelModalities::text_only();

    // --- Video-capable families (native video input, not just frames). ---
    let video = has("gemini-1.5")
        || has("gemini-2")
        || has("gemini-3")
        || has("gemini-2.5")
        || (has("gemini") && !has("gemma"))
        || has("qwen2-vl")
        || has("qwen2.5-vl")
        || has("qwen3-vl")
        || has("qwen-vl")
        || has("qwenvl")
        || has("minicpm-v")
        || has("video")
        || has("-omni")
        || has("omni-");
    if video {
        m.video = true;
        m.image = true;
    }

    // --- Image-capable families. ---
    let image = video
        || has("gpt-4o")
        || has("gpt-4.1")
        || has("gpt-5")
        || has("chatgpt-4o")
        || (has("claude") && !has("embed"))
        || has("gemini")
        || has("gemma3")
        || has("gemma-3")
        || has("pixtral")
        || has("llava")
        || has("bakllava")
        || has("moondream")
        || has("internvl")
        || has("cogvlm")
        || has("glm-4v")
        || has("glm-4.1v")
        || has("glm-4.5v")
        || has("step-1v")
        || has("step-2v")
        || has("minicpm-v")
        || has("deepseek-vl")
        || has("janus")
        || has("mllama")
        || has("idefics")
        || has("fuyu")
        || has("blip")
        || has("muse-ember")
        || has("grok-4")
        || has("grok-3")
        || has("vision")
        || s.contains("-vl")
        || s.contains("vl-")
        || compact.contains("vl");
    if image {
        m.image = true;
    }

    // --- Audio-capable chat variants. ---
    if has("gpt-4o-audio") || has("gpt-4o-mini-audio") || has("-audio") || has("audio-preview") {
        m.audio = true;
        if has("gpt-4o") {
            m.image = true;
        }
    }

    m
}

/// Optional lifecycle hooks allowing Blackwall to manage any local inference server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerLifecycle {
    #[serde(default)]
    pub start_cmd: Option<String>,
    #[serde(default)]
    pub start_args: Vec<String>,
    #[serde(default)]
    pub working_dir: Option<String>,
    #[serde(default)]
    pub health_url: Option<String>,
    #[serde(default)]
    pub load_url: Option<String>,
    #[serde(default)]
    pub load_body: Option<serde_json::Value>,
    #[serde(default)]
    pub unload_url: Option<String>,
    #[serde(default)]
    pub shutdown_url: Option<String>,
    #[serde(default)]
    pub auto_start: bool,
    #[serde(default)]
    pub auto_shutdown: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Extra environment variables for the server process (inherits the
    /// parent environment plus these). Usually holds API tokens or roots.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
}

fn default_true() -> bool {
    true
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl AppConfig {
    pub fn load() -> Self {
        let p = config_path();
        Self::load_from(&p).unwrap_or_default()
    }

    pub fn load_from(path: &std::path::Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read config: {e}"))?;
        serde_json::from_str::<AppConfig>(&text).map_err(|e| format!("parse config: {e}"))
    }

    /// Serialize to `path` atomically. Caller holds the config lock. Returns
    /// the text written so live-reloaders can recognize their own write.
    pub(crate) fn write_locked(&self, path: &std::path::Path) -> Result<String, String> {
        let text =
            serde_json::to_string_pretty(self).map_err(|e| format!("serialize config: {e}"))?;
        write_config_text(path, &text)?;
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn detect_openrouter_architecture_modality() {
        let item = json!({
            "id": "openai/gpt-4o",
            "architecture": { "modality": "text+image", "input_modalities": ["text", "image"] }
        });
        let m = detect_modalities_from_api(&item, "openai/gpt-4o", None).unwrap();
        assert!(m.text && m.image && !m.video && !m.audio);

        let item = json!({
            "id": "google/gemini-2.5-flash",
            "architecture": { "modality": "text+image+video+audio" }
        });
        let m = detect_modalities_from_api(&item, "google/gemini-2.5-flash", None).unwrap();
        assert!(m.text && m.image && m.video && m.audio);
    }

    #[test]
    fn detect_capabilities_and_boolean_shapes() {
        let item = json!({ "id": "x", "capabilities": { "vision": true, "video_input": false } });
        let m = detect_modalities_from_api(&item, "x", None).unwrap();
        assert!(m.image && !m.video);

        let item = json!({ "id": "y", "supports_vision": true });
        let m = detect_modalities_from_api(&item, "y", None).unwrap();
        assert!(m.image);

        let item = json!({ "id": "z", "modalities": ["text"] });
        let m = detect_modalities_from_api(&item, "z", None).unwrap();
        assert!(m.text && !m.image && !m.video);
    }

    #[test]
    fn detect_says_nothing_when_provider_is_silent() {
        let item = json!({ "id": "some-unknown-model", "object": "model" });
        assert!(detect_modalities_from_api(&item, "some-unknown-model", None).is_none());
    }

    #[test]
    fn infer_known_families_and_unknown_defaults() {
        let v = infer_modalities("openai/gpt-4o-mini", None);
        assert!(v.image && !v.video);
        let v = infer_modalities("google/gemini-2.5-pro", None);
        assert!(v.image && v.video);
        let v = infer_modalities("qwen/qwen2.5-vl-7b-instruct", None);
        assert!(v.image && v.video);
        let v = infer_modalities("anthropic/claude-sonnet-4", None);
        assert!(v.image && !v.video);
        let v = infer_modalities("deepseek-ai/DeepSeek-R1", None);
        assert_eq!(v, ModelModalities::text_only());
        let v = infer_modalities("nvidia/nemotron-3.5-bolt-e2b", None);
        assert_eq!(v, ModelModalities::text_only());
        // Meta Muse Ember accepts native image input even though its provider
        // does not advertise modalities. Verified against the live model.
        let v = infer_modalities("meta/muse-ember-1.1", Some("Muse Ember 1.1"));
        assert!(v.image && !v.video);
        let v = infer_modalities("openai/whisper-1", None);
        assert!(v.audio && !v.text);
    }

    #[test]
    fn spec_prefers_detected_over_inferred() {
        let spec = ModelSpec {
            id: "openai/gpt-4o".into(),
            display_name: None,
            reasoning_levels: vec![],
            enabled: true,
            modalities: Some(ModelModalities::text_only()),
            context_window: Some(131_072),
            max_output_tokens: Some(16_384),
        };
        assert_eq!(spec.effective_modalities(), ModelModalities::text_only());
    }

    #[test]
    fn detects_context_window_across_provider_shapes() {
        assert_eq!(
            detect_context_window_from_api(&json!({"id": "a", "context_length": 200000})),
            Some(200_000)
        );
        assert_eq!(
            detect_context_window_from_api(
                &json!({"id": "a", "top_provider": {"context_length": 1_000_000}})
            ),
            Some(1_000_000)
        );
        assert_eq!(
            detect_context_window_from_api(&json!({"id": "a", "max_model_len": 32768})),
            Some(32768)
        );
        // Loaded/runtime context is preferred over the model's trained maximum.
        assert_eq!(
            detect_context_window_from_api(
                &json!({"max_context_length": 131072, "loaded_context_length": 16384})
            ),
            Some(16384)
        );
        assert_eq!(
            detect_context_window_from_api(&json!({"meta": {"n_ctx_train": 131072}})),
            Some(131072)
        );
        assert_eq!(
            detect_context_window_from_api(&json!({"max_tokens": 4096})),
            None
        );
        assert_eq!(
            detect_context_window_from_api(&json!({"context_length": "bogus"})),
            None
        );
    }

    #[test]
    fn detects_output_limits_across_provider_shapes() {
        assert_eq!(
            detect_max_output_from_api(&json!({"id": "a", "max_output_tokens": 32768})),
            Some(32768)
        );
        assert_eq!(
            detect_max_output_from_api(
                &json!({"id": "b", "top_provider": {"max_completion_tokens": 16384}})
            ),
            Some(16384)
        );
        assert_eq!(
            detect_max_output_from_api(&json!({"id": "c", "max_tokens": 8192})),
            Some(8192)
        );
        assert_eq!(
            detect_max_output_from_api(
                &json!({"id": "d", "capabilities": {"max_output_tokens": 65000}})
            ),
            Some(65000)
        );
        // Command Code-style metadata has no per-response cap; fall back to the
        // harness's bounded default rather than reading context_length as output.
        assert_eq!(
            detect_max_output_from_api(&json!({"id": "e", "context_length": 1_000_000})),
            None
        );
        assert_eq!(
            detect_max_output_from_api(&json!({"outputTokenLimit": "4096"})),
            Some(4096)
        );
        assert_eq!(
            detect_max_output_from_api(&json!({"max_output_tokens": 12})),
            None
        );
    }
}
