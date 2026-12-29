use crate::builtin;
use crate::compaction::{self, UsageAnchor};
use crate::config::{
    ModelModalities, ModelSpec, ProviderConfig, detect_context_window_from_api,
    detect_modalities_from_api,
};
use crate::lifecycle;
use crate::mcp::McpManager;
use crate::media;
use crate::skill_manager::SkillsManager;
use crate::skills::{
    RUNTIME_CONTEXT_MARKER, RUNTIME_UPDATE_MARKER, build_system_prompt, runtime_context_for,
    truncate_utf8,
};
use crate::store::StoredMessage;
use crate::tools::{self, ExecOutcome, ToolSession};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Status(String),
    ReasoningDelta(String),
    ContentDelta(String),
    ToolEvent(String),
    /// The model produced a rolling checkpoint covering the first
    /// `covered_history` API-history messages; persist it on the thread.
    ContextCompacted {
        summary: String,
        covered_history: usize,
    },
    /// The turn produced its final reply. Bytes `[0, obsolete_prefix_bytes)`
    /// of the streamed assistant content are pre-final working narration and
    /// should be smoothly retracted from the UI; only the remainder is the
    /// final reply to persist/display.
    FinalizeAssistantReply {
        obsolete_prefix_bytes: usize,
    },
    Done,
    Error(String),
}

pub struct RunRequest {
    /// Durable thread id: used for the prompt-cache key, per-thread API
    /// transcript persistence, and telemetry. Empty disables those side
    /// effects (useful in isolated tests).
    pub thread_id: String,
    pub provider: ProviderConfig,
    pub model_id: String,
    /// Effective input modalities of the selected model (auto-detected like
    /// reasoning levels). Re-derived from the provider spec when present.
    pub modalities: ModelModalities,
    pub reasoning_level: Option<String>,
    pub project_dir: String,
    pub history: Vec<StoredMessage>,
    pub skills_dirs: Vec<String>,
    pub mcp_manager: Arc<McpManager>,
    /// Persisted rolling checkpoint from prior compactions, if any, plus how
    /// many of the thread's stored/API history messages it already covers.
    pub context_summary: Option<String>,
    pub context_summary_covers: usize,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Default)]
pub struct TurnMetrics {
    pub steps: usize,
    pub tool_calls: usize,
    pub prompt_tokens_total: u64,
    pub cached_tokens_total: u64,
    pub completion_tokens_total: u64,
    pub last_prompt_tokens: u64,
    pub last_cached_tokens: u64,
    pub first_step_prompt_tokens: u64,
    later_prompt_tokens: u64,
    later_cached_tokens: u64,
    pub final_content: String,
    pub tool_names: Vec<String>,
    pub compactions: usize,
    pub output_limit_recoveries: u32,
    pub transport_recoveries: u32,
    pub empty_retries: u32,
    pub http_retries: u32,
    /// Runaway repetition loops aborted early and retried.
    pub loop_recoveries: u32,
    /// Times a local provider's model had to be reloaded mid-turn.
    pub model_reloads: u32,
    /// Automatic completion nudges issued when a model stopped prematurely.
    pub completion_nudges: u32,
    /// Identical read-only tool batches skipped after the first result.
    pub duplicate_readonly_batches: u32,
    /// Progress warnings issued when a model repeated the same work.
    pub stagnation_nudges: u32,
    /// One-shot recovery nudges after a failed tool batch.
    pub failure_recovery_nudges: u32,
    pub compaction_prompt_tokens: u64,
    pub compaction_cached_tokens: u64,
    pub compaction_completion_tokens: u64,
    pub compaction_warm_prefix: bool,
    /// True once a provider reported an explicit cached-token field. Without
    /// it, a zero cached count means "not reported", not "0% cached".
    pub cache_measured: bool,
    /// Per-main-step provider usage in order, for cache diagnostics and
    /// first-step-vs-later analysis. Auxiliary compaction usage is tracked in
    /// the separate compaction totals.
    pub step_usage: Vec<(usize, StepUsage)>,
    pub error: Option<String>,
}

impl TurnMetrics {
    pub fn record_step_usage(&mut self, step_idx: usize, usage: &StepUsage) {
        self.step_usage.push((step_idx, usage.clone()));
        if let Some(pt) = usage.prompt_tokens {
            self.prompt_tokens_total += pt;
            self.last_prompt_tokens = pt;
            if step_idx == 0 {
                self.first_step_prompt_tokens = pt;
            } else {
                self.later_prompt_tokens += pt;
            }
        }
        if let Some(ct) = usage.cached_tokens {
            self.cache_measured = true;
            self.cached_tokens_total += ct;
            self.last_cached_tokens = ct;
            if step_idx > 0 {
                self.later_cached_tokens += ct;
            }
        }
        if let Some(cmp) = usage.completion_tokens {
            self.completion_tokens_total += cmp;
        }
    }

    /// Account for an auxiliary call (context compaction). Included in the
    /// turn's totals and cache-hit calculation so warm-prefix summaries are
    /// measured rather than hidden.
    pub fn record_aux_usage(&mut self, usage: &StepUsage) {
        if let Some(pt) = usage.prompt_tokens {
            self.prompt_tokens_total += pt;
            self.later_prompt_tokens += pt;
        }
        if let Some(ct) = usage.cached_tokens {
            self.cache_measured = true;
            self.cached_tokens_total += ct;
            self.later_cached_tokens += ct;
            self.compaction_cached_tokens += ct;
        }
        if let Some(pt) = usage.prompt_tokens {
            self.compaction_prompt_tokens += pt;
        }
        if let Some(cmp) = usage.completion_tokens {
            self.completion_tokens_total += cmp;
            self.compaction_completion_tokens += cmp;
        }
    }

    /// Weighted prompt-cache hit rate for the whole turn (all model steps and
    /// auxiliary compaction calls). `None` when the provider never reported
    /// cached-token counts.
    pub fn cache_hit_percent(&self) -> Option<f64> {
        if !self.cache_measured || self.prompt_tokens_total == 0 {
            return None;
        }
        Some(self.cached_tokens_total as f64 / self.prompt_tokens_total as f64 * 100.0)
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct StepUsage {
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

/// One streamed tool-call fragment: (index, id, name, argument) deltas.
type ToolDelta = (usize, Option<String>, Option<String>, Option<String>);

#[derive(Debug, Default)]
struct ParsedSseChunk {
    usage: Option<StepUsage>,
    finish_reason: Option<String>,
    stream_error: Option<String>,
    reasoning_delta: Option<String>,
    content_delta: Option<String>,
    tool_deltas: Vec<ToolDelta>,
}

/// Basalt-family local engines report their real stop reason and token counts
/// in a `basalt_stats` diagnostic string on the final chunk:
/// `DONE <completion_tokens> <prompt_tokens> <prefill_tps> <decode_ms> <reason> ...`.
/// Their OpenAI-shaped `finish_reason` is always `stop`, even when the internal
/// reason is `length` (the output budget was exhausted). Trust the diagnostic
/// so truncation recovery works and usage/cache telemetry is measured.
fn parse_basalt_stats(stats: &str) -> (Option<StepUsage>, Option<String>) {
    let Some(rest) = stats.trim().strip_prefix("DONE ") else {
        return (None, None);
    };
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let completion = fields.first().and_then(|v| v.parse::<u64>().ok());
    let prompt = fields.get(1).and_then(|v| v.parse::<u64>().ok());
    let usage = (prompt.is_some() || completion.is_some()).then_some(StepUsage {
        prompt_tokens: prompt,
        cached_tokens: None,
        completion_tokens: completion,
    });
    let reason = fields.get(4).map(|s| s.to_string());
    (usage, reason)
}

fn extract_reasoning_delta(delta: &Value) -> Option<String> {
    // DeepSeek-style and the common OpenRouter/Ollama aliases. Some providers
    // only emit reasoning_details summaries instead of a plain string.
    for key in ["reasoning_content", "reasoning", "thinking"] {
        if let Some(text) = delta.get(key).and_then(Value::as_str)
            && !text.is_empty()
        {
            return Some(text.to_string());
        }
    }
    if let Some(details) = delta.get("reasoning_details").and_then(Value::as_array) {
        let mut text = String::new();
        for detail in details {
            let part = detail
                .get("text")
                .and_then(Value::as_str)
                .or_else(|| detail.get("summary").and_then(Value::as_str))
                .unwrap_or("");
            if !part.is_empty() {
                if !text.is_empty()
                    && !text.ends_with(char::is_whitespace)
                    && !part.starts_with(char::is_whitespace)
                {
                    text.push(' ');
                }
                text.push_str(part);
            }
        }
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

fn extract_content_delta(delta: &Value) -> Option<String> {
    match delta.get("content") {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                if let Some(s) = part.get("text").and_then(Value::as_str)
                    && !s.is_empty()
                {
                    text.push_str(s);
                }
            }
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

/// Parse provider-reported usage across the shapes OpenAI-compatible gateways
/// actually emit. `prompt_tokens` includes cached tokens on the OpenAI/DeepSeek
/// chat-completions wire; Anthropic-style fields are normalized where a
/// gateway reports `input_tokens` separately from `cache_read_input_tokens`.
pub fn parse_usage_fields(
    usage_obj: Option<&Value>,
    timings_obj: Option<&Value>,
) -> Option<StepUsage> {
    let prompt_direct = usage_obj.and_then(|u| {
        u.get("prompt_tokens")
            .or_else(|| u.get("input_tokens"))
            .and_then(Value::as_u64)
    });
    let timing_prompt = timings_obj.and_then(|t| {
        let c = t.get("cache_n").and_then(Value::as_u64).unwrap_or(0);
        let p = t.get("prompt_n").and_then(Value::as_u64).unwrap_or(0);
        (c + p > 0).then_some(c + p)
    });
    let cached_tokens = usage_obj
        .and_then(|u| {
            u.pointer("/prompt_tokens_details/cached_tokens")
                .or_else(|| u.pointer("/input_tokens_details/cached_tokens"))
                .or_else(|| u.get("prompt_cache_hit_tokens"))
                .or_else(|| u.get("cache_read_input_tokens"))
                .or_else(|| u.get("cached_tokens"))
                .and_then(Value::as_u64)
        })
        .or_else(|| {
            timings_obj
                .and_then(|t| t.get("cache_n"))
                .and_then(Value::as_u64)
        });
    // Some Anthropic-compatible gateways report input_tokens as uncached input
    // only and cache reads separately. Normalize prompt total so the cache-hit
    // ratio and context anchor are comparable.
    let prompt_tokens = match (prompt_direct, cached_tokens) {
        (Some(p), Some(c))
            if usage_obj
                .and_then(|u| u.get("input_tokens"))
                .and_then(Value::as_u64)
                .is_some()
                && usage_obj.and_then(|u| u.get("prompt_tokens")).is_none() =>
        {
            Some(p.saturating_add(c))
        }
        (Some(p), _) => Some(p),
        (None, _) => timing_prompt,
    };
    let completion_tokens = usage_obj
        .and_then(|u| {
            u.get("completion_tokens")
                .or_else(|| u.get("output_tokens"))
                .and_then(Value::as_u64)
        })
        .or_else(|| {
            timings_obj
                .and_then(|t| t.get("predicted_n"))
                .and_then(Value::as_u64)
        });
    if prompt_tokens.is_some() || cached_tokens.is_some() || completion_tokens.is_some() {
        Some(StepUsage {
            prompt_tokens,
            cached_tokens,
            completion_tokens,
        })
    } else {
        None
    }
}

fn parse_sse_chunk(data: &str) -> Option<ParsedSseChunk> {
    let v = serde_json::from_str::<Value>(data).ok()?;
    let mut out = ParsedSseChunk::default();

    if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
        let msg = err
            .as_str()
            .map(str::to_string)
            .or_else(|| {
                err.get("message")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| err.to_string());
        out.stream_error = Some(msg);
        return Some(out);
    }
    // Some gateways report a backend generation failure in a diagnostic string
    // field while still sending an HTTP-200 SSE chunk with an empty "stop"
    // choice. Detect the generic "ERR …" diagnostic convention without
    // depending on any specific provider's field name.
    if let Some(fields) = v.as_object() {
        for (key, value) in fields {
            if matches!(
                key.as_str(),
                "error" | "choices" | "usage" | "timings" | "model" | "id" | "object" | "created"
            ) {
                continue;
            }
            if let Some(detail) = value
                .as_str()
                .map(str::trim)
                .and_then(|s| s.strip_prefix("ERR "))
            {
                out.stream_error = Some(format!(
                    "model backend error: {}; restart the provider server and try again",
                    detail.trim()
                ));
                return Some(out);
            }
        }
    }

    let usage_obj = v.get("usage");
    let timings_obj = v.get("timings");
    if usage_obj.is_some() || timings_obj.is_some() {
        out.usage = parse_usage_fields(usage_obj, timings_obj);
    }
    let mut stats_finish_reason: Option<String> = None;
    if let Some(stats) = v.get("basalt_stats").and_then(Value::as_str) {
        let (stats_usage, stats_reason) = parse_basalt_stats(stats);
        if out.usage.is_none() {
            out.usage = stats_usage;
        }
        stats_finish_reason = stats_reason;
    }

    if let Some(fr) = v
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        && !fr.is_empty()
    {
        out.finish_reason = Some(fr.to_string());
    }
    if let Some(reason) = stats_finish_reason {
        // The engine's internal stop reason is authoritative: local servers
        // commonly flatten `length` to `stop` on the public finish_reason.
        if output_limit_reached(Some(&reason)) {
            out.finish_reason = Some("length".to_string());
        } else if out.finish_reason.is_none() {
            out.finish_reason = Some(reason);
        }
    }

    // Streaming gateways put incremental blocks under `delta`; a few local or
    // proxy servers ignore stream=true and return a complete `message` in one
    // HTTP-200 JSON body (or as one SSE event). Accept both shapes.
    if let Some(delta) = v
        .pointer("/choices/0/delta")
        .or_else(|| v.pointer("/choices/0/message"))
    {
        out.reasoning_delta = extract_reasoning_delta(delta);
        out.content_delta = extract_content_delta(delta);
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for (pos, tc) in tcs.iter().enumerate() {
                let idx = tc
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(pos);
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let name = tc
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let args = tc
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| {
                        tc.pointer("/function/arguments")
                            .filter(|v| v.is_object() || v.is_array())
                            .map(|v| v.to_string())
                    });
                out.tool_deltas.push((idx, id, name, args));
            }
        }
    }

    Some(out)
}

fn normalize_tool_call(
    step: usize,
    idx: usize,
    id: String,
    name: String,
    args: String,
) -> (String, String, String) {
    let norm_id = if id.trim().is_empty() {
        format!("call_{step}_{idx}")
    } else {
        id
    };
    let norm_args = if args.trim().is_empty() {
        "{}".to_string()
    } else {
        args
    };
    (norm_id, name, norm_args)
}

struct PreparedCall {
    id: String,
    name: String,
    args_str: String,
    parsed: Result<Value, String>,
    event_label: String,
}

fn prepare_calls(step: usize, raw_calls: Vec<(String, String, String)>) -> Vec<PreparedCall> {
    raw_calls
        .into_iter()
        .enumerate()
        .map(|(idx, (id, name, args_str))| {
            let (id, name, args_str) = normalize_tool_call(step, idx, id, name, args_str);
            let parsed = serde_json::from_str::<Value>(&args_str)
                .map_err(|e| format!("invalid JSON arguments for {name}: {e}"));
            let event_label = match &parsed {
                Ok(v) => tools::format_tool_event(&name, v),
                Err(_) => format!("Ran {name}"),
            };
            PreparedCall {
                id,
                name,
                args_str,
                parsed,
                event_label,
            }
        })
        .collect()
}

fn execute_calls(
    calls: &[PreparedCall],
    project_dir: &str,
    cancel: &AtomicBool,
    mcp_manager: &McpManager,
    skill_manager: &SkillsManager,
    session: &mut ToolSession,
    on_event: &mut impl FnMut(StreamEvent),
) -> Vec<(String, String, Vec<tools::MediaImage>)> {
    let all_read_only_builtin = calls.len() > 1
        && calls
            .iter()
            .all(|c| !c.name.starts_with("mcp__") && tools::is_read_only_tool(&c.name));

    if all_read_only_builtin {
        let mut slots: Vec<Option<String>> = vec![None; calls.len()];
        let mut slot_images: Vec<Vec<tools::MediaImage>> = vec![Vec::new(); calls.len()];
        let mut to_run: Vec<(usize, &str, &Value)> = Vec::new();

        for (i, call) in calls.iter().enumerate() {
            on_event(StreamEvent::ToolEvent(call.event_label.clone()));
            match &call.parsed {
                Ok(args) => {
                    to_run.push((i, &call.name, args));
                }
                Err(e) => {
                    slots[i] = Some(format!("error: {e}"));
                }
            }
        }

        let results: Vec<(usize, ExecOutcome)> = std::thread::scope(|s| {
            let handles: Vec<_> = to_run
                .iter()
                .map(|&(idx, name, args)| {
                    s.spawn(move || {
                        (
                            idx,
                            tools::exec_builtin_raw(name, args, project_dir, cancel),
                        )
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });

        for (idx, mut outcome) in results {
            session.record_outcome(&calls[idx].name, &mut outcome);
            slot_images[idx] = std::mem::take(&mut outcome.images);
            slots[idx] = Some(outcome.output);
        }

        return calls
            .iter()
            .enumerate()
            .map(|(i, call)| {
                let out = slots[i]
                    .clone()
                    .unwrap_or_else(|| "error: tool execution failed".into());
                let images = std::mem::take(&mut slot_images[i]);
                (call.id.clone(), out, images)
            })
            .collect();
    }

    let mut out = Vec::with_capacity(calls.len());
    for call in calls {
        on_event(StreamEvent::ToolEvent(call.event_label.clone()));
        let mut images: Vec<tools::MediaImage> = Vec::new();
        let output = match &call.parsed {
            Ok(parsed_args) => {
                if call.name == "manage_skills" {
                    skill_manager
                        .manage(parsed_args)
                        .unwrap_or_else(|e| format!("error: {e}"))
                } else if call.name == "manage_mcp" {
                    mcp_manager
                        .manage(parsed_args)
                        .unwrap_or_else(|e| format!("error: {e}"))
                } else if let Some(rest) = call.name.strip_prefix("mcp__") {
                    if let Some((srv, tool)) = rest.split_once("__") {
                        mcp_manager
                            .call_tool(srv, tool, parsed_args.clone())
                            .unwrap_or_else(|e| format!("error: {e}"))
                    } else {
                        format!("error: invalid mcp tool name: {}", call.name)
                    }
                } else {
                    let mut outcome =
                        tools::exec_builtin_raw(&call.name, parsed_args, project_dir, cancel);
                    session.record_outcome(&call.name, &mut outcome);
                    images = std::mem::take(&mut outcome.images);
                    outcome.output
                }
            }
            Err(e) => format!("error: {e}"),
        };
        out.push((call.id.clone(), output, images));
    }
    out
}

/// Modalities for this request: prefer the provider spec's auto-detected
/// value, fall back to what the caller computed.
fn request_modalities(req: &RunRequest) -> ModelModalities {
    req.provider
        .models
        .iter()
        .find(|m| m.id == req.model_id)
        .map(|m| m.effective_modalities())
        .unwrap_or(req.modalities)
}

fn attachment_name(a: &str) -> String {
    std::path::Path::new(a)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| a.to_string())
}

/// Fail-fast gate for the message being sent right now: media the selected
/// model cannot consume refuses the turn (older history is degraded to a
/// text note instead, so switching models mid-thread stays usable).
fn validate_last_user_attachments(
    history: &[StoredMessage],
    modalities: &ModelModalities,
) -> Option<String> {
    let last_user = history.iter().rev().find(|m| m.role == "user")?;
    for a in &last_user.attachments {
        let kind = media::classify(std::path::Path::new(a));
        if let Some(reason) = media::block_reason(kind, modalities, &attachment_name(a)) {
            return Some(reason);
        }
    }
    None
}

fn video_note(a: &str, name: &str, frames_hint: bool) -> String {
    let path = std::path::Path::new(a);
    let mut detail = String::new();
    if let Some(d) = media::probe_duration_secs(path)
        && d > 0.0
    {
        detail.push_str(&format!("{d:.1}s"));
    }
    if let Some((w, h)) = media::probe_dimensions(path) {
        if !detail.is_empty() {
            detail.push_str(", ");
        }
        detail.push_str(&format!("{w}x{h}"));
    }
    let detail = if detail.is_empty() {
        String::new()
    } else {
        format!(" ({detail})")
    };
    if frames_hint {
        format!(
            "\n\n[Video attached: {name}{detail}. This model cannot take video directly — call view_media_frames with path \"{a}\" to view it by frames (start with count=8 over the whole video, then zoom into moments with start/end).]"
        )
    } else {
        format!("\n\n[Video attached: {name}{detail}, but it was not sent to the model.]")
    }
}

/// Build the multimodal content part for one supported media attachment.
/// Returns `None` when the file cannot be inlined (missing / too large);
/// the caller adds a text note instead.
fn native_media_part(
    a: &str,
    kind: media::MediaKind,
    modalities: &ModelModalities,
) -> Option<Value> {
    let path = std::path::Path::new(a);
    let optimized = media::optimize_stored(path);
    let size = fs::metadata(&optimized)
        .map(|m| m.len())
        .unwrap_or(u64::MAX);
    if size > media::MAX_INLINE_BYTES {
        return None;
    }
    match kind {
        media::MediaKind::Image | media::MediaKind::Gif => {
            if !modalities.image {
                return None;
            }
            let uri = media::data_uri_for(&optimized).ok()?;
            Some(json!({ "type": "image_url", "image_url": { "url": uri } }))
        }
        media::MediaKind::Video => {
            if !modalities.video {
                return None;
            }
            let uri = media::data_uri_for(&optimized).ok()?;
            Some(json!({ "type": "video_url", "video_url": { "url": uri } }))
        }
        media::MediaKind::Audio => {
            if !modalities.audio {
                return None;
            }
            let bytes = fs::read(&optimized).ok()?;
            let format = optimized
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("mp3")
                .to_ascii_lowercase();
            Some(json!({
                "type": "input_audio",
                "input_audio": { "data": media::base64_encode(&bytes), "format": format }
            }))
        }
        _ => None,
    }
}

/// Turn stored history into API messages, attaching supported media as
/// native content parts (optimized in place first), routing video/GIFs to
/// the frames tool for image-only models, and embedding text files as
/// snippets exactly as before.
fn build_history_messages(history: &[StoredMessage], modalities: &ModelModalities) -> Vec<Value> {
    let last_user_idx = history.iter().rposition(|m| m.role == "user");
    let mut messages = Vec::new();
    for (idx, m) in history.iter().enumerate() {
        if m.role != "user" && m.role != "assistant" && m.role != "system" {
            continue;
        }
        if m.role == "assistant" && m.content.trim().is_empty() && m.attachments.is_empty() {
            continue;
        }
        let mut content = m.content.clone();
        let mut parts: Vec<Value> = Vec::new();
        let is_current = Some(idx) == last_user_idx;
        for a in &m.attachments {
            let path = std::path::Path::new(a);
            let kind = media::classify(path);
            let name = attachment_name(a);
            if kind.is_media() {
                if let Some(_reason) = media::block_reason(kind, modalities, &name) {
                    // The current message was already refused up front; for
                    // older history, degrade honestly to a note.
                    if !is_current {
                        content.push_str(&format!(
                            "\n\n[Attached {} `{name}` was not sent: the selected model ({}) cannot view it.]",
                            kind.label(),
                            modalities.label()
                        ));
                    }
                    continue;
                }
                // Native where the model supports it.
                let native_ok = match kind {
                    media::MediaKind::Image => modalities.image,
                    media::MediaKind::Gif => modalities.image,
                    media::MediaKind::Video => modalities.video,
                    media::MediaKind::Audio => modalities.audio,
                    _ => false,
                };
                if native_ok {
                    if let Some(part) = native_media_part(a, kind, modalities) {
                        parts.push(part);
                        continue;
                    }
                    // Too large / unreadable to inline: fall through to the
                    // frames tool for animated media when possible.
                    if matches!(kind, media::MediaKind::Video | media::MediaKind::Gif)
                        && modalities.image
                    {
                        content.push_str(&video_note(a, &name, true));
                    } else if kind == media::MediaKind::Video || kind == media::MediaKind::Gif {
                        content.push_str(&video_note(a, &name, false));
                    } else {
                        content.push_str(&format!(
                            "\n\n[Attached {} `{name}` could not be sent (missing or too large).]",
                            kind.label()
                        ));
                    }
                    continue;
                }
                // Image-capable but no native video/GIF path: view by frames.
                if matches!(kind, media::MediaKind::Video | media::MediaKind::Gif)
                    && modalities.image
                {
                    content.push_str(&video_note(a, &name, true));
                    continue;
                }
                if matches!(kind, media::MediaKind::Video | media::MediaKind::Gif)
                    && modalities.video
                {
                    content.push_str(&video_note(a, &name, false));
                    continue;
                }
                content.push_str(&format!(
                    "\n\n[Attached {} `{name}` was not sent.]",
                    kind.label()
                ));
                continue;
            }
            // Text/other files keep the long-standing snippet behavior.
            if let Ok(text) = fs::read_to_string(a) {
                let snippet = truncate_utf8(&text, 16_000);
                content.push_str(&format!("\n\n[Attached: {a}]\n```\n{snippet}\n```"));
            } else {
                content.push_str(&format!("\n\n[Attached file: {a}]"));
            }
        }
        if parts.is_empty() {
            messages.push(json!({ "role": m.role, "content": content }));
        } else {
            let mut arr: Vec<Value> = Vec::new();
            if !content.is_empty() {
                arr.push(json!({ "type": "text", "text": content }));
            }
            arr.extend(parts);
            messages.push(json!({ "role": m.role, "content": arr }));
        }
    }
    messages
}

/// Per-turn request tuning. Started from provider/model heuristics, then
/// adjusted once if a gateway rejects an optional field (HTTP 400). Keeping
/// this state across steps avoids repeating a rejected payload.
#[derive(Debug, Clone)]
struct RequestTuning {
    output_field: &'static str,
    output_cap: Option<u64>,
    include_usage: bool,
    prompt_cache_key: bool,
    cache_prompt: bool,
    local_chat_template: bool,
    /// Some local OpenAI-compatible servers (Basalt/Pleiades among them) read
    /// the thinking switch as a top-level `enable_thinking` boolean and ignore
    /// `chat_template_kwargs`. Send both shapes to local endpoints so "off" and
    /// recovery downgrades actually stop hidden reasoning.
    top_level_enable_thinking: bool,
    omit_reasoning: bool,
    field_switches: u8,
}

fn is_local_endpoint(base_url: &str) -> bool {
    let lower = base_url.trim().to_ascii_lowercase();
    lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://localhost")
        || lower.starts_with("http://[::1]")
        || lower.starts_with("http://127.")
}

fn default_output_field(req: &RunRequest) -> &'static str {
    let base = req.provider.base_url.to_ascii_lowercase();
    let model = req.model_id.to_ascii_lowercase();
    if base.contains("api.openai.com")
        || model.starts_with("gpt-5")
        || model.starts_with("o1")
        || model.starts_with("o3")
        || model.starts_with("o4")
    {
        "max_completion_tokens"
    } else {
        // DeepSeek, llama.cpp, vLLM, Command Code and most OpenAI-compatible
        // gateways accept max_tokens; the adaptive fallback switches fields if
        // a newer OpenAI-style endpoint rejects it.
        "max_tokens"
    }
}

fn default_output_cap(req: &RunRequest, context_window: u64) -> u64 {
    if let Some(n) = req
        .provider
        .models
        .iter()
        .find(|m| m.id == req.model_id)
        .and_then(|m| m.max_output_tokens)
        .filter(|n| *n >= 256)
    {
        // Keep a mislabeled/very large advertised value bounded; ordinary
        // model output limits (up to 128k) are still honored exactly.
        return n.min(131_072);
    }
    // Generous enough that ordinary long answers/coding tool calls do not hit
    // the provider's small default ceiling, but bounded so a runaway response
    // cannot consume a whole context window in one step.
    (context_window / 4).clamp(2048, 32_768)
}

fn clamp_cache_key(thread_id: &str) -> String {
    thread_id.chars().take(64).collect::<String>()
}

/// Build the main streaming request body. Compaction's warm-prefix path calls
/// this with the exact same messages/tools/tuning and appends only its
/// instruction, so the provider can reuse the cached prefix.
#[allow(clippy::too_many_arguments)]
fn build_main_body(
    req: &RunRequest,
    messages: &[Value],
    tool_defs: &[Value],
    is_builtin: bool,
    tuning: &RequestTuning,
    reasoning_level: Option<&str>,
    downgrade_reasoning: bool,
    stream: bool,
) -> Value {
    let mut body = json!({
        "model": req.model_id,
        "messages": messages,
        "stream": stream,
    });
    if !tool_defs.is_empty() && !req.provider.inline_tools {
        body["tools"] = Value::Array(tool_defs.to_vec());
    }
    if stream && tuning.include_usage {
        body["stream_options"] = json!({ "include_usage": true });
    }
    if tuning.prompt_cache_key && !req.thread_id.is_empty() {
        body["prompt_cache_key"] = Value::String(clamp_cache_key(&req.thread_id));
    }
    if tuning.cache_prompt {
        body["cache_prompt"] = json!(true);
    }
    if let Some(cap) = tuning.output_cap {
        body[tuning.output_field] = json!(cap);
    }
    if !tuning.omit_reasoning {
        if let Some(level) = reasoning_level {
            if tuning.local_chat_template {
                let think = !level.eq_ignore_ascii_case("off") && !downgrade_reasoning;
                body["chat_template_kwargs"] = json!({ "enable_thinking": think });
                if tuning.top_level_enable_thinking {
                    body["enable_thinking"] = json!(think);
                }
                // Pack of Pups' Qwen4 chat template exposes distinct off/low/
                // high/xhigh reasoning efforts. Keep enable_thinking and
                // reasoning_effort consistent: a downgrade turns thinking off,
                // not "on with low effort", which the template rejects.
                if is_builtin && req.model_id == builtin::PACK_OF_PUPS_MODEL_ID {
                    body["reasoning_effort"] = json!(if downgrade_reasoning {
                        "off"
                    } else {
                        level
                    });
                } else if !is_builtin && !level.eq_ignore_ascii_case("off") {
                    body["reasoning_effort"] =
                        json!(if downgrade_reasoning { "low" } else { level });
                }
            } else {
                // Command Code's DeepSeek route accepts "off" to disable
                // reasoning and "low" for the continuation downgrade. Unknown
                // gateways that reject the field are handled adaptively below.
                let effort = if downgrade_reasoning {
                    "low"
                } else if level.eq_ignore_ascii_case("off") {
                    "off"
                } else {
                    level
                };
                body["reasoning_effort"] = json!(effort);
            }
        } else if tuning.local_chat_template && downgrade_reasoning {
            body["chat_template_kwargs"] = json!({ "enable_thinking": false });
            if tuning.top_level_enable_thinking {
                body["enable_thinking"] = json!(false);
            }
        }
    }
    body
}

fn extract_http_error_detail(raw: &str) -> String {
    serde_json::from_str::<Value>(raw)
        .ok()
        .and_then(|v| {
            v.pointer("/error/message")
                .and_then(Value::as_str)
                .or_else(|| v.get("message").and_then(Value::as_str))
                .or_else(|| v.get("detail").and_then(Value::as_str))
                .map(str::to_string)
        })
        .unwrap_or_else(|| raw.trim().chars().take(1200).collect())
}

fn is_context_overflow(detail_lower: &str) -> bool {
    [
        "context length",
        "context_length",
        "context window",
        "maximum context",
        "max context",
        "context size",
        "too many tokens",
        "prompt is too long",
        "input is too long",
        "exceeds the context",
        "exceeds context",
        "reduce the length of the messages",
        "request too large",
    ]
    .iter()
    .any(|needle| detail_lower.contains(needle))
}

fn is_transient_status(code: u16) -> bool {
    matches!(code, 408 | 409 | 425 | 429 | 500 | 502 | 503 | 504)
}

fn retry_delay(attempt: u32, retry_after: Option<&str>) -> Duration {
    if let Some(raw) = retry_after
        && let Ok(secs) = raw.trim().parse::<u64>()
    {
        // Honor the server's requested delay exactly (including zero).
        return Duration::from_secs(secs);
    }
    match attempt {
        1 => Duration::from_millis(500),
        2 => Duration::from_millis(1500),
        _ => Duration::from_millis(4000),
    }
}

/// Wait for `delay`, checking cancellation frequently. Returns `true` when
/// cancelled. Recovery retries have no attempt ceiling; this is what lets the
/// user stop a retry loop promptly instead of imposing a hard limit.
fn sleep_unless_cancelled(delay: Duration, cancel: &AtomicBool) -> bool {
    let deadline = Instant::now().checked_add(delay);
    loop {
        if cancel.load(Ordering::SeqCst) {
            return true;
        }
        let Some(deadline) = deadline else {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        };
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        std::thread::sleep((deadline - now).min(Duration::from_millis(50)));
    }
}

/// Mutate tuning in response to a provider HTTP 400 that names an optional
/// field. Returns true when something changed and the request is worth retrying.
fn adapt_request_tuning(
    tuning: &mut RequestTuning,
    detail_lower: &str,
    reasoning_sent: bool,
) -> bool {
    let has = |needles: &[&str]| needles.iter().any(|n| detail_lower.contains(n));
    let mut changed = false;
    if tuning.include_usage
        && has(&["stream_options", "include_usage"])
        && has(&[
            "unsupported",
            "unknown",
            "unrecognized",
            "not supported",
            "extra",
            "invalid",
        ])
    {
        tuning.include_usage = false;
        changed = true;
    }
    if tuning.prompt_cache_key && detail_lower.contains("prompt_cache_key") {
        tuning.prompt_cache_key = false;
        changed = true;
    }
    if tuning.cache_prompt && detail_lower.contains("cache_prompt") {
        tuning.cache_prompt = false;
        changed = true;
    }
    if reasoning_sent
        && !tuning.omit_reasoning
        && has(&[
            "reasoning_effort",
            "reasoning effort",
            "enable_thinking",
            "chat_template_kwargs",
        ])
    {
        tuning.omit_reasoning = true;
        changed = true;
    }
    if tuning.output_cap.is_some() {
        let mentions_completion = detail_lower.contains("max_completion_tokens");
        let mentions_max = detail_lower.contains("max_tokens")
            || detail_lower.contains("max_output_tokens")
            || detail_lower.contains("output token limit")
            || detail_lower.contains("max_tokens field");
        if mentions_completion || mentions_max {
            let unsupported = has(&[
                "unsupported",
                "unknown",
                "unrecognized",
                "not supported",
                "extra",
                "not permitted",
                "is not allowed",
            ]);
            let too_large = has(&[
                "too large",
                "exceed",
                "greater",
                "maximum",
                "max allowed",
                "must be",
                "range",
                "at most",
                "more than",
            ]);
            if unsupported && tuning.field_switches == 0 {
                tuning.output_field = if tuning.output_field == "max_tokens" {
                    "max_completion_tokens"
                } else {
                    "max_tokens"
                };
                tuning.field_switches += 1;
                changed = true;
            } else if too_large || unsupported {
                // Clamp down before giving up entirely. If the request was
                // rejected only because a cap was too high, a smaller cap keeps
                // output bounded while still giving the model room to finish.
                let current = tuning.output_cap.unwrap_or(0);
                if current > 4096 {
                    tuning.output_cap = Some(current / 2);
                } else {
                    tuning.output_cap = None;
                }
                changed = true;
            }
        }
    }
    changed
}

/// One streamed response being assembled. Tool calls are kept separate from
/// prose until completion so an interrupted/truncated call is never executed.
#[derive(Default)]
struct StreamAccum {
    content: String,
    reasoning: String,
    pending_calls: Vec<(String, String, String)>,
    finish_reason: Option<String>,
    step_usage: StepUsage,
    saw_done: bool,
    emitted_visible_step_bytes: usize,
    emitted_visible_text: String,
}

/// Fold one parsed chunk into the accumulator. Returns (reasoning delta, whether
/// visible content bytes were appended, so the caller can stream them live).
fn apply_chunk(mut chunk: ParsedSseChunk, state: &mut StreamAccum) -> (Option<String>, bool) {
    if let Some(u) = chunk.usage {
        if u.prompt_tokens.is_some() {
            state.step_usage.prompt_tokens = u.prompt_tokens;
        }
        if u.cached_tokens.is_some() {
            state.step_usage.cached_tokens = u.cached_tokens;
        } else if u.prompt_tokens.is_some() && state.step_usage.prompt_tokens.is_some() {
            // A usage block was reported without any cached field. Some
            // providers (e.g. certain local servers) never report cache; leave
            // cached_tokens None so the metric says "not measured" rather than
            // claiming a misleading 0%.
        }
        if u.completion_tokens.is_some() {
            state.step_usage.completion_tokens = u.completion_tokens;
        }
    }
    if let Some(fr) = chunk.finish_reason.take() {
        state.finish_reason = Some(fr);
    }
    let reasoning = chunk.reasoning_delta.take();
    if let Some(rc) = &reasoning {
        state.reasoning.push_str(rc);
    }
    let mut content_added = false;
    if let Some(c) = chunk.content_delta.take() {
        state.content.push_str(&c);
        content_added = true;
    }
    for (idx, id, name, args) in chunk.tool_deltas {
        // Some gateways omit `index` and reuse 0 for successive calls. When a
        // fresh non-empty id differs from the id in that slot, start a new call
        // instead of concatenating unrelated arguments.
        let mut slot = idx;
        if let Some(id_s) = id.as_deref().filter(|s| !s.is_empty()) {
            if state.pending_calls.len() > slot
                && !state.pending_calls[slot].0.is_empty()
                && state.pending_calls[slot].0 != id_s
            {
                if let Some(existing) = state.pending_calls.iter().position(|c| c.0 == id_s) {
                    slot = existing;
                } else {
                    state
                        .pending_calls
                        .push((String::new(), String::new(), String::new()));
                    slot = state.pending_calls.len() - 1;
                }
            }
        }
        while state.pending_calls.len() <= slot {
            state
                .pending_calls
                .push((String::new(), String::new(), String::new()));
        }
        if let Some(id_s) = id
            && state.pending_calls[slot].0.is_empty()
        {
            state.pending_calls[slot].0.push_str(&id_s);
        }
        if let Some(n) = name {
            state.pending_calls[slot].1.push_str(&n);
        }
        if let Some(a) = args {
            state.pending_calls[slot].2.push_str(&a);
        }
    }
    (reasoning, content_added)
}

/// Detect a model that has collapsed into emitting a tiny vocabulary of short
/// lines over and over (for example "Hmm. / OK. / Writing. / Now. / Emit." in
/// hidden reasoning, or the same sentence repeatedly in visible content).
/// Models can do this for tens of thousands of tokens without ever finishing;
/// stopping early and retrying with hidden thinking turned down recovers in
/// seconds instead of burning the whole output/context budget.
///
/// Deliberately conservative: requires a long tail made almost entirely of a
/// few repeated short lines, so ordinary prose, lists, tables and code are
/// untouched. A no-newline fallback looks for extremely low 16-byte diversity.
fn looks_degenerate_repetition(text: &str) -> bool {
    const TAIL_CHARS: usize = 2048;
    let tail: String = text
        .chars()
        .rev()
        .take(TAIL_CHARS)
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    let lines: Vec<&str> = tail
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if lines.len() >= 48 {
        let unique: HashSet<&str> = lines.iter().copied().collect();
        // The captured Qwen4 loop collapses to ~15 tiny lines ("Hmm.", "OK.",
        // "Writing.", "Now.", …) across hundreds of non-empty lines.
        let mostly_short =
            lines.iter().filter(|l| l.chars().count() <= 80).count() * 4 >= lines.len() * 3;
        if unique.len() <= 20 && lines.len() >= unique.len() * 3 && mostly_short {
            return true;
        }
    }
    // Single-line repetition with no line breaks to count.
    if tail.matches('\n').count() <= 8 && tail.len() >= 1024 {
        let bytes = tail.as_bytes();
        let mut seen: HashSet<[u8; 16]> = HashSet::new();
        let mut blocks = 0usize;
        let mut i = 0usize;
        while i + 16 <= bytes.len() {
            let mut block = [0u8; 16];
            block.copy_from_slice(&bytes[i..i + 16]);
            seen.insert(block);
            blocks += 1;
            i += 16;
        }
        if blocks >= 48 && seen.len() * 5 <= blocks {
            return true;
        }
    }
    false
}

/// Stream newly arrived visible prose from `state.content`, holding back only
/// the short suffix that could be a raw embedded `<tool_call>` marker.
fn emit_visible_content(
    state: &mut StreamAccum,
    emitted_content_bytes: &mut usize,
    need_step_sep: &mut bool,
    separator_emitted: &mut usize,
    tool_names: &[String],
    on_event: &mut impl FnMut(StreamEvent),
) {
    let visible_end = embedded_tool_visible_prefix_len_for(&state.content, tool_names);
    if visible_end > state.emitted_visible_step_bytes {
        let display = state.content[state.emitted_visible_step_bytes..visible_end].to_string();
        state.emitted_visible_step_bytes = visible_end;
        state.emitted_visible_text.push_str(&display);
        if *need_step_sep {
            on_event(StreamEvent::ContentDelta("\n\n".into()));
            *emitted_content_bytes += 2;
            *separator_emitted = 2;
            *need_step_sep = false;
        }
        *emitted_content_bytes += display.len();
        on_event(StreamEvent::ContentDelta(display));
    }
}

/// Append one privacy-preserving metrics line per real UI turn. No prompts,
/// arguments, tool outputs, or secrets are written here. This is how cache hit
/// rates, cutoffs, and token usage can be verified over real sessions.
fn write_turn_telemetry(
    provider: &str,
    model: &str,
    thread_id: &str,
    elapsed_ms: u64,
    metrics: &TurnMetrics,
) {
    let line = json!({
        "ts_unix": crate::store::now_unix(),
        "thread_id": thread_id,
        "provider": provider,
        "model": model,
        "steps": metrics.steps,
        "tool_calls": metrics.tool_calls,
        "prompt_tokens": metrics.prompt_tokens_total,
        "cached_tokens": metrics.cached_tokens_total,
        "completion_tokens": metrics.completion_tokens_total,
        "cache_hit_pct": metrics.cache_hit_percent().map(|v| (v * 100.0).round() / 100.0),
        "cache_measured": metrics.cache_measured,
        "elapsed_ms": elapsed_ms,
        "compactions": metrics.compactions,
        "compaction_prompt_tokens": metrics.compaction_prompt_tokens,
        "compaction_cached_tokens": metrics.compaction_cached_tokens,
        "compaction_completion_tokens": metrics.compaction_completion_tokens,
        "compaction_warm_prefix": metrics.compaction_warm_prefix,
        "output_limit_recoveries": metrics.output_limit_recoveries,
        "transport_recoveries": metrics.transport_recoveries,
        "empty_retries": metrics.empty_retries,
        "http_retries": metrics.http_retries,
        "loop_recoveries": metrics.loop_recoveries,
        "model_reloads": metrics.model_reloads,
        "completion_nudges": metrics.completion_nudges,
        "duplicate_readonly_batches": metrics.duplicate_readonly_batches,
        "stagnation_nudges": metrics.stagnation_nudges,
        "failure_recovery_nudges": metrics.failure_recovery_nudges,
        "step_usage": metrics.step_usage.iter().map(|(step, u)| json!({
            "step": step,
            "prompt_tokens": u.prompt_tokens,
            "cached_tokens": u.cached_tokens,
            "completion_tokens": u.completion_tokens,
        })).collect::<Vec<_>>(),
        "error": metrics.error,
    });
    let dir = crate::config::data_dir().join("logs");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let path = dir.join("harness-metrics.jsonl");
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        && let Ok(mut text) = serde_json::to_string(&line)
    {
        use std::io::Write;
        text.push('\n');
        let _ = file.write_all(text.as_bytes());
    }
}

pub fn run_turn(req: RunRequest, on_event: impl FnMut(StreamEvent)) {
    let started = std::time::Instant::now();
    let provider = req.provider.display_name.clone();
    let model = req.model_id.clone();
    let thread_id = req.thread_id.clone();
    let metrics = run_turn_with_metrics(req, on_event);
    let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    write_turn_telemetry(&provider, &model, &thread_id, elapsed_ms, &metrics);
}

fn output_limit_reached(reason: Option<&str>) -> bool {
    reason.is_some_and(|r| {
        matches!(
            r.trim().to_ascii_lowercase().as_str(),
            "length" | "max_tokens" | "max_output_tokens" | "token_limit"
        )
    })
}

const EMBEDDED_TOOL_OPEN: &str = "<tool_call>";
const EMBEDDED_TOOL_CLOSE: &str = "</tool_call>";
const EMBEDDED_INVOKE_OPEN: &str = "<invoke";
const EMBEDDED_INVOKE_CLOSE: &str = "</invoke>";
const EMBEDDED_FUNCTION_CALLS_OPEN: &str = "<function_calls>";
const EMBEDDED_FUNCTION_CALLS_CLOSE: &str = "</function_calls>";

/// Raw tool-call openers emitted as ordinary content by models whose provider
/// ignores the native `tools` field. Qwen-style models use `<tool_call>`; some
/// Qwen4 / Claude-style checkpoints emit `<invoke name="…">` blocks directly
/// (optionally wrapped in `<function_calls>`), or wrap a tool call in an XML
/// element named after the tool itself (`<read_file><path>…</path></read_file>`).
const EMBEDDED_TOOL_OPENERS: &[&str] = &[
    EMBEDDED_TOOL_OPEN,
    EMBEDDED_INVOKE_OPEN,
    EMBEDDED_FUNCTION_CALLS_OPEN,
];

/// Tool names that can safely be used as raw XML element names in embedded
/// function-tag calls, taken from the live tool definitions (built-ins + MCP).
fn tool_tag_names(tool_defs: &[Value]) -> Vec<String> {
    let mut names: Vec<String> = tool_defs
        .iter()
        .filter_map(|tool| {
            tool.pointer("/function/name")
                .or_else(|| tool.get("name"))
                .and_then(Value::as_str)
        })
        .filter(|name| {
            let mut chars = name.chars();
            matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
                && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        })
        .map(str::to_string)
        .collect();
    names.sort();
    names.dedup();
    names
}

fn valid_opener_at(line: &str, pos: usize, opener: &str) -> bool {
    if opener == EMBEDDED_INVOKE_OPEN || opener.starts_with('<') && !opener.ends_with('>') {
        // `<invocation>` or `<invoked>` in prose is not a tool block; a real
        // invoke or tool-name tag is followed by whitespace, `>`, or `/`.
        return matches!(
            line[pos + opener.len()..].chars().next(),
            Some(c) if c.is_whitespace() || c == '>' || c == '/'
        );
    }
    true
}

/// Find a raw model-emitted tool-call marker, ignoring examples inside
/// Markdown fenced code blocks.
#[cfg(test)]
fn find_raw_tool_marker(content: &str) -> Option<usize> {
    find_raw_tool_marker_for(content, &[])
}

fn find_raw_tool_marker_for(content: &str, tool_names: &[String]) -> Option<usize> {
    let dynamic_openers: Vec<String> = tool_names.iter().map(|name| format!("<{name}")).collect();
    let mut offset = 0usize;
    let mut in_fence = false;
    for line in content.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
        } else if !in_fence {
            let mut earliest: Option<usize> = None;
            let dynamic = dynamic_openers.iter().map(String::as_str);
            for opener in EMBEDDED_TOOL_OPENERS.iter().copied().chain(dynamic) {
                let mut from = 0usize;
                while let Some(rel) = line[from..].find(opener) {
                    let pos = from + rel;
                    if valid_opener_at(line, pos, opener) {
                        earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
                        break;
                    }
                    from = pos + opener.len();
                }
            }
            if let Some(pos) = earliest {
                return Some(offset + pos);
            }
        }
        offset += line.len();
    }
    None
}

/// Prefix of streamed content that is safe to display right now. Ordinary
/// prose streams immediately; a short suffix that may become `<tool_call>` is
/// held back, and everything from a real marker onward is treated as control
/// syntax rather than assistant text.
#[cfg(test)]
fn embedded_tool_visible_prefix_len(content: &str) -> usize {
    embedded_tool_visible_prefix_len_for(content, &[])
}

fn embedded_tool_visible_prefix_len_for(content: &str, tool_names: &[String]) -> usize {
    if let Some(pos) = find_raw_tool_marker_for(content, tool_names) {
        return pos;
    }
    let dynamic_openers: Vec<String> = tool_names.iter().map(|name| format!("<{name}")).collect();
    let openers: Vec<&str> = EMBEDDED_TOOL_OPENERS
        .iter()
        .copied()
        .chain(dynamic_openers.iter().map(String::as_str))
        .collect();
    let max = openers
        .iter()
        .map(|o| o.len() - 1)
        .max()
        .unwrap_or(0)
        .min(content.len());
    for keep in (1..=max).rev() {
        let tail = &content.as_bytes()[content.len() - keep..];
        if openers
            .iter()
            .any(|opener| keep <= opener.len() && tail == &opener.as_bytes()[..keep])
        {
            return content.len() - keep;
        }
    }
    content.len()
}

fn decode_xml_parameter(raw: &str) -> String {
    raw.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn strip_parameter_wrapper(mut raw: &str) -> &str {
    if let Some(rest) = raw.strip_prefix("\r\n").or_else(|| raw.strip_prefix('\n')) {
        raw = rest;
    }
    if let Some(rest) = raw.strip_suffix("\r\n").or_else(|| raw.strip_suffix('\n')) {
        raw = rest;
    }
    raw
}

fn coerce_embedded_parameter(
    tool_defs: &[Value],
    tool_name: &str,
    param: &str,
    raw: &str,
) -> Result<Value, String> {
    let schema = tool_defs
        .iter()
        .find(|tool| tool.pointer("/function/name").and_then(Value::as_str) == Some(tool_name))
        .and_then(|tool| tool.pointer("/function/parameters/properties"))
        .and_then(Value::as_object)
        .and_then(|props| props.get(param));
    let types: Vec<&str> = schema
        .and_then(|s| s.get("type"))
        .map(|t| match t {
            Value::String(s) => vec![s.as_str()],
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        })
        .unwrap_or_default();
    if types.contains(&"string") {
        return Ok(Value::String(raw.to_string()));
    }
    let trimmed = raw.trim();
    if types.contains(&"boolean") {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed)
            && v.is_boolean()
        {
            return Ok(v);
        }
        return Ok(Value::String(raw.to_string()));
    }
    if types.contains(&"integer") || types.contains(&"number") {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed)
            && v.is_number()
        {
            return Ok(v);
        }
        return Ok(Value::String(raw.to_string()));
    }
    if types.contains(&"array") || types.contains(&"object") {
        return serde_json::from_str::<Value>(trimmed).map_err(|e| {
            format!("embedded tool {tool_name} parameter {param} is not valid JSON: {e}")
        });
    }
    // No schema for this parameter: preserve strings, decode structured values.
    match serde_json::from_str::<Value>(trimmed) {
        Ok(v) if v.is_object() || v.is_array() || v.is_boolean() || v.is_number() => Ok(v),
        _ => Ok(Value::String(raw.to_string())),
    }
}

fn parse_xml_embedded_calls(
    inner: &str,
    tool_defs: &[Value],
) -> Result<Vec<(String, String)>, String> {
    let mut calls = Vec::new();
    let mut rest = inner.trim_start();
    while !rest.is_empty() {
        let after_prefix = rest
            .strip_prefix("<function=")
            .ok_or_else(|| "expected <function=…> inside <tool_call>".to_string())?;
        let gt = after_prefix
            .find('>')
            .ok_or_else(|| "unterminated embedded <function=…>".to_string())?;
        let name = after_prefix[..gt].trim().trim_matches('"').to_string();
        if name.is_empty() {
            return Err("embedded tool call has an empty function name".into());
        }
        let after_open = &after_prefix[gt + 1..];
        let close_fn = after_open
            .find("</function>")
            .ok_or_else(|| format!("unterminated embedded function call {name}"))?;
        let mut body = after_open[..close_fn].trim_start();
        let mut args = serde_json::Map::new();
        while !body.is_empty() {
            let after_param = body
                .strip_prefix("<parameter=")
                .ok_or_else(|| format!("unexpected text inside embedded function {name}"))?;
            let pgt = after_param
                .find('>')
                .ok_or_else(|| format!("unterminated parameter in embedded function {name}"))?;
            let key = after_param[..pgt].trim().trim_matches('"').to_string();
            if key.is_empty() {
                return Err(format!("empty parameter name in embedded function {name}"));
            }
            let after_ptag = &after_param[pgt + 1..];
            let close_param = after_ptag.find("</parameter>").ok_or_else(|| {
                format!("unterminated parameter {key} in embedded function {name}")
            })?;
            let raw_value = strip_parameter_wrapper(&after_ptag[..close_param]);
            let decoded = decode_xml_parameter(raw_value);
            let value = coerce_embedded_parameter(tool_defs, &name, &key, &decoded)?;
            args.insert(key, value);
            body = after_ptag[close_param + "</parameter>".len()..].trim_start();
        }
        calls.push((name, Value::Object(args).to_string()));
        rest = after_open[close_fn + "</function>".len()..].trim_start();
    }
    Ok(calls)
}

/// Extract an XML attribute value (`name="x"`, `name='x'`, or unquoted) from a
/// tag's attribute text. Only the attribute name is matched case-sensitively
/// at a token boundary so `name` does not match `filename`.
fn extract_xml_attr(attrs: &str, key: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let needle = key.as_bytes();
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let before_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            let mut j = i + needle.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if before_ok && j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j >= bytes.len() {
                    return None;
                }
                let quote = bytes[j];
                if quote == b'"' || quote == b'\'' {
                    let start = j + 1;
                    let end = start + bytes[start..].iter().position(|&b| b == quote)?;
                    return Some(attrs[start..end].to_string());
                }
                let start = j;
                while j < bytes.len() && !bytes[j].is_ascii_whitespace() && bytes[j] != b'>' {
                    j += 1;
                }
                if j > start {
                    return Some(attrs[start..j].to_string());
                }
                return None;
            }
        }
        i += 1;
    }
    None
}

fn xml_attr_pairs(attrs: &str) -> Vec<(String, String)> {
    let bytes = attrs.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b'=' | b'/' | b'>')
        {
            i += 1;
        }
        if i == start {
            i += 1;
            continue;
        }
        let key = &attrs[start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        let value = if quote == b'"' || quote == b'\'' {
            let start_v = i + 1;
            let Some(end_v) = bytes[start_v..].iter().position(|&b| b == quote) else {
                break;
            };
            let value = attrs[start_v..start_v + end_v].to_string();
            i = start_v + end_v + 1;
            value
        } else {
            let start_v = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b'/' | b'>')
            {
                i += 1;
            }
            attrs[start_v..i].to_string()
        };
        out.push((key.to_string(), value));
    }
    out
}

fn xml_tag_name(text: &str) -> Option<&str> {
    let rest = text.strip_prefix('<')?;
    if rest.starts_with('/') {
        return None;
    }
    let end = rest.find(|c: char| c.is_whitespace() || c == '>' || c == '/')?;
    (end > 0).then_some(&rest[..end])
}

fn starts_known_tool_tag(text: &str, tool_names: &[String]) -> bool {
    xml_tag_name(text.trim_start()).is_some_and(|name| tool_names.iter().any(|n| n == name))
}

/// Parse Qwen4's function-tag form where the tool name itself is the XML
/// element and each parameter is a child element:
/// `<read_file><path>C:\x</path></read_file>`. Self-closing
/// `<read_file path="C:\x"/>` and repeated calls are accepted too.
fn parse_named_tag_embedded_calls(
    raw: &str,
    tool_defs: &[Value],
) -> Result<Vec<(String, String)>, String> {
    let tool_names = tool_tag_names(tool_defs);
    let mut calls = Vec::new();
    let mut rest = raw.trim_start();
    while !rest.is_empty() {
        let Some(name) = xml_tag_name(rest).map(str::to_string) else {
            if calls.is_empty() {
                return Err("expected an embedded <tool_name> element".into());
            }
            break;
        };
        if !tool_names.iter().any(|n| n == &name) {
            if calls.is_empty() {
                return Err(format!(
                    "embedded XML element <{name}> is not an available tool"
                ));
            }
            break;
        }
        let after_lt = &rest[1..];
        let after_name = &after_lt[name.len()..];
        let gt = after_name
            .find('>')
            .ok_or_else(|| format!("unterminated embedded <{name}> element"))?;
        let attrs = &after_name[..gt];
        let self_closing = attrs.trim_end().ends_with('/');
        let mut args = serde_json::Map::new();
        for (key, value) in xml_attr_pairs(attrs) {
            let decoded = decode_xml_parameter(&value);
            let coerced = coerce_embedded_parameter(tool_defs, &name, &key, &decoded)?;
            args.insert(key, coerced);
        }
        if self_closing {
            calls.push((name, Value::Object(args).to_string()));
            rest = after_name[gt + 1..].trim_start();
            continue;
        }
        let after_open = &after_name[gt + 1..];
        let close = format!("</{name}>");
        let close_at = after_open
            .find(&close)
            .ok_or_else(|| format!("unterminated embedded <{name}> element"))?;
        let mut body = after_open[..close_at].trim();
        while !body.is_empty() {
            if !body.starts_with('<') {
                return Err(format!("unexpected text inside embedded <{name}>"));
            }
            let child_after_lt = &body[1..];
            let child_name_end = child_after_lt
                .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
                .ok_or_else(|| format!("unterminated parameter element inside <{name}>"))?;
            let key = child_after_lt[..child_name_end].to_string();
            if key.is_empty() {
                return Err(format!("empty parameter element inside <{name}>"));
            }
            let child_after_name = &child_after_lt[child_name_end..];
            let child_gt = child_after_name
                .find('>')
                .ok_or_else(|| format!("unterminated <{key}> parameter inside <{name}>"))?;
            let child_attrs = &child_after_name[..child_gt];
            if child_attrs.trim_end().ends_with('/') {
                let coerced = coerce_embedded_parameter(tool_defs, &name, &key, "")?;
                args.insert(key, coerced);
                body = child_after_name[child_gt + 1..].trim_start();
                continue;
            }
            let child_after_open = &child_after_name[child_gt + 1..];
            let child_close = format!("</{key}>");
            let child_close_at = child_after_open
                .find(&child_close)
                .ok_or_else(|| format!("unterminated <{key}> parameter inside <{name}>"))?;
            let raw_value = strip_parameter_wrapper(&child_after_open[..child_close_at]);
            let decoded = decode_xml_parameter(raw_value);
            let coerced = coerce_embedded_parameter(tool_defs, &name, &key, &decoded)?;
            args.insert(key, coerced);
            body = child_after_open[child_close_at + child_close.len()..].trim_start();
        }
        calls.push((name, Value::Object(args).to_string()));
        rest = after_open[close_at + close.len()..].trim_start();
    }
    if calls.is_empty() {
        return Err("no embedded tool calls found".into());
    }
    Ok(calls)
}

/// Parse `<invoke name="tool"><parameter name="key">value</parameter></invoke>`
/// blocks (also inside `<function_calls>…</function_calls>`), which some Qwen4
/// checkpoints emit as plain content when native tools are unavailable.
fn parse_invoke_embedded_calls(
    raw: &str,
    tool_defs: &[Value],
) -> Result<Vec<(String, String)>, String> {
    let mut calls = Vec::new();
    let mut rest = raw.trim_start();
    if let Some(after) = rest.strip_prefix(EMBEDDED_FUNCTION_CALLS_OPEN) {
        rest = after.trim_start();
    }
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix(EMBEDDED_FUNCTION_CALLS_CLOSE) {
            rest = after.trim_start();
            continue;
        }
        if !rest.starts_with(EMBEDDED_INVOKE_OPEN) {
            if calls.is_empty() {
                return Err("expected <invoke name=…>".into());
            }
            // Anything after the last invoke (for example hallucinated command
            // output) is not part of the call.
            break;
        }
        let after_prefix = &rest[EMBEDDED_INVOKE_OPEN.len()..];
        let gt = after_prefix
            .find('>')
            .ok_or_else(|| "unterminated embedded <invoke>".to_string())?;
        let attrs = &after_prefix[..gt];
        let name = extract_xml_attr(attrs, "name")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "embedded <invoke> has no name".to_string())?;
        if attrs.trim_end().ends_with('/') {
            calls.push((name, "{}".to_string()));
            rest = after_prefix[gt + 1..].trim_start();
            continue;
        }
        let after_open = &after_prefix[gt + 1..];
        let close_invoke = after_open
            .find(EMBEDDED_INVOKE_CLOSE)
            .ok_or_else(|| format!("unterminated embedded invoke {name}"))?;
        let mut body = after_open[..close_invoke].trim();
        let mut args = serde_json::Map::new();
        while !body.is_empty() {
            let after_param = body
                .strip_prefix("<parameter")
                .ok_or_else(|| format!("unexpected text inside embedded invoke {name}"))?;
            let pgt = after_param
                .find('>')
                .ok_or_else(|| format!("unterminated parameter in embedded invoke {name}"))?;
            let param_attrs = &after_param[..pgt];
            let key = extract_xml_attr(param_attrs, "name")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("embedded invoke {name} has a parameter without a name"))?;
            if param_attrs.trim_end().ends_with('/') {
                args.insert(key, Value::String(String::new()));
                body = after_param[pgt + 1..].trim_start();
                continue;
            }
            let after_ptag = &after_param[pgt + 1..];
            let close_param = after_ptag
                .find("</parameter>")
                .ok_or_else(|| format!("unterminated parameter {key} in embedded invoke {name}"))?;
            let raw_value = strip_parameter_wrapper(&after_ptag[..close_param]);
            let decoded = decode_xml_parameter(raw_value);
            let value = coerce_embedded_parameter(tool_defs, &name, &key, &decoded)?;
            args.insert(key, value);
            body = after_ptag[close_param + "</parameter>".len()..].trim_start();
        }
        calls.push((name, Value::Object(args).to_string()));
        rest = after_open[close_invoke + EMBEDDED_INVOKE_CLOSE.len()..].trim_start();
    }
    if calls.is_empty() {
        return Err("no embedded tool calls found".into());
    }
    Ok(calls)
}

fn parse_json_embedded_calls(v: &Value) -> Result<Vec<(String, String)>, String> {
    match v {
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                out.extend(parse_json_embedded_calls(item)?);
            }
            Ok(out)
        }
        Value::Object(_) => {
            let func = v.get("function").unwrap_or(v);
            let name = func
                .get("name")
                .or_else(|| v.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "embedded JSON tool call has no name".to_string())?;
            let raw_args = func
                .get("arguments")
                .or_else(|| func.get("parameters"))
                .or_else(|| v.get("arguments"));
            let args = match raw_args {
                None | Some(Value::Null) => "{}".to_string(),
                Some(Value::String(s)) => {
                    let parsed: Value =
                        serde_json::from_str(if s.trim().is_empty() { "{}" } else { s }).map_err(
                            |e| format!("embedded tool {name} arguments are not valid JSON: {e}"),
                        )?;
                    if !parsed.is_object() {
                        return Err(format!(
                            "embedded tool {name} arguments must be a JSON object"
                        ));
                    }
                    parsed.to_string()
                }
                Some(other) if other.is_object() => other.to_string(),
                Some(_) => {
                    return Err(format!(
                        "embedded tool {name} arguments must be a JSON object"
                    ));
                }
            };
            Ok(vec![(name.to_string(), args)])
        }
        _ => Err("embedded JSON tool call is not an object".into()),
    }
}

/// Parse Qwen-style XML or JSON wrapped in `<tool_call>` markers that a
/// provider returned as ordinary content instead of native tool_calls.
fn parse_embedded_tool_calls(
    raw: &str,
    tool_defs: &[Value],
) -> Result<Vec<(String, String)>, String> {
    let trimmed_raw = raw.trim_start();
    if trimmed_raw.starts_with(EMBEDDED_INVOKE_OPEN)
        || trimmed_raw.starts_with(EMBEDDED_FUNCTION_CALLS_OPEN)
    {
        return parse_invoke_embedded_calls(trimmed_raw, tool_defs);
    }
    if starts_known_tool_tag(trimmed_raw, &tool_tag_names(tool_defs)) {
        return parse_named_tag_embedded_calls(trimmed_raw, tool_defs);
    }
    let mut calls = Vec::new();
    let mut rest = raw.trim_start();
    while !rest.is_empty() {
        if !rest.starts_with(EMBEDDED_TOOL_OPEN) {
            if calls.is_empty() {
                return Err("expected <tool_call> marker".into());
            }
            break;
        }
        let close = rest
            .find(EMBEDDED_TOOL_CLOSE)
            .ok_or_else(|| "unterminated embedded <tool_call>".to_string())?;
        let inner = rest[EMBEDDED_TOOL_OPEN.len()..close].trim();
        if inner.is_empty() {
            return Err("empty embedded <tool_call>".into());
        }
        let mut parsed = if inner.starts_with('{') || inner.starts_with('[') {
            let value: Value = serde_json::from_str(inner)
                .map_err(|e| format!("invalid JSON in embedded tool call: {e}"))?;
            parse_json_embedded_calls(&value)?
        } else if inner.starts_with(EMBEDDED_INVOKE_OPEN)
            || inner.starts_with(EMBEDDED_FUNCTION_CALLS_OPEN)
        {
            parse_invoke_embedded_calls(inner, tool_defs)?
        } else if starts_known_tool_tag(inner, &tool_tag_names(tool_defs)) {
            parse_named_tag_embedded_calls(inner, tool_defs)?
        } else {
            parse_xml_embedded_calls(inner, tool_defs)?
        };
        calls.append(&mut parsed);
        rest = rest[close + EMBEDDED_TOOL_CLOSE.len()..].trim_start();
    }
    if calls.is_empty() {
        return Err("no embedded tool calls found".into());
    }
    Ok(calls)
}

/// Text manifest for providers whose local wrapper drops the OpenAI `tools`
/// array before the model sees it. Kept in the static system prompt so it
/// stays part of the durable cache prefix. Uses Qwen's native
/// `<tool_call><function=…><parameter=…>` form, which the harness parses back
/// into the same native tool-call pipeline as every other provider.
fn inline_tool_manifest(tool_defs: &[Value]) -> String {
    let mut out = String::from(
        "\n\n# Tool calling\n\
The local inference gateway in front of you does not pass native function definitions to the model. \
You still have real tools. To call one, emit a complete tool-call block as plain text (never inside a Markdown code fence) in this exact form:\n\
<tool_call>\n\
<function=TOOL_NAME>\n\
<parameter=PARAMETER_NAME>\n\
value\n\
</parameter>\n\
</function>\n\
</tool_call>\n\
Use the exact tool names and parameter names from the definitions below; every required parameter must be present. \
Emit one block per call, or several consecutive blocks for a batch. After the blocks are executed, the harness sends you a tool result message; only then report the real result. \
Never invent tool output and never claim a tool ran if you did not emit a call.\n\n\
Available tools (one JSON definition per line):\n",
    );
    for tool in tool_defs {
        if let Some(function) = tool.pointer("/function").or_else(|| tool.get("function")) {
            if let Ok(line) = serde_json::to_string(function) {
                out.push_str(&line);
                out.push('\n');
            }
        }
    }
    out
}

/// Bounded automatic nudges when a model ends a turn by offering to continue
/// or leaving its own plan unfinished. This is a completion quality guard,
/// not a tool-step ceiling: it only fires on explicit premature-stop language.
const COMPLETION_NUDGE_LIMIT: u32 = 3;
const STAGNATION_NUDGE_LIMIT: u32 = 3;

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

fn tail_chars(s: &str, max_chars: usize) -> &str {
    let mut count = 0usize;
    for (idx, _) in s.char_indices().rev() {
        count += 1;
        if count >= max_chars {
            return &s[idx..];
        }
    }
    s
}

fn contains_action_word(s: &str) -> bool {
    const ACTION_WORDS: &[&str] = &[
        "add",
        "apply",
        "build",
        "change",
        "complete",
        "continue",
        "create",
        "edit",
        "finish",
        "fix",
        "go",
        "implement",
        "install",
        "keep",
        "make",
        "move",
        "proceed",
        "remove",
        "run",
        "test",
        "update",
        "write",
    ];
    s.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|token| ACTION_WORDS.contains(&token))
}

/// Whether a user prompt is asking for work to be done rather than asking for
/// a plan, explanation, or a plain factual answer.
fn user_request_wants_action(prompt: &str) -> bool {
    let p = prompt.trim().to_ascii_lowercase();
    if p.is_empty() {
        return false;
    }
    if contains_any(
        &p,
        &[
            "make a plan",
            "write a plan",
            "create a plan",
            "give me a plan",
            "just a plan",
            "plan only",
            "only a plan",
            "don't implement",
            "do not implement",
            "just explain",
            "only explain",
        ],
    ) {
        return false;
    }
    let question_led = [
        "how ", "what ", "why ", "when ", "where ", "which ", "who ", "is ", "are ", "does ",
        "do ", "did ",
    ]
    .iter()
    .any(|prefix| p.starts_with(prefix));
    let request_modal = contains_any(
        &p,
        &[
            "can you",
            "could you",
            "would you",
            "will you",
            "please ",
            "let's ",
            "i need you to",
            "help me",
        ],
    );
    if question_led && !request_modal {
        return false;
    }
    const ACTION_WORDS: &[&str] = &[
        "add",
        "analyze",
        "apply",
        "build",
        "change",
        "check",
        "clean",
        "complete",
        "configure",
        "create",
        "debug",
        "delete",
        "deploy",
        "design",
        "edit",
        "ensure",
        "examine",
        "execute",
        "find",
        "finish",
        "fix",
        "generate",
        "handle",
        "implement",
        "improve",
        "inspect",
        "install",
        "investigate",
        "make",
        "migrate",
        "move",
        "optimize",
        "polish",
        "read",
        "refactor",
        "release",
        "remove",
        "rename",
        "repair",
        "replace",
        "reproduce",
        "research",
        "resolve",
        "run",
        "set",
        "setup",
        "solve",
        "test",
        "update",
        "validate",
        "verify",
        "write",
    ];
    if p.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|token| ACTION_WORDS.contains(&token))
    {
        return true;
    }
    // Declarative troubleshooting context is usually an implicit request to act.
    !p.ends_with('?')
        && contains_any(
            &p,
            &[
                "problem",
                "issue",
                "bug",
                "error",
                "broken",
                "doesn't work",
                "not working",
                "failing",
                "crash",
                "need help",
                "we need",
                "i want",
                "want to",
            ],
        )
}

/// Do not auto-nudge when the model is genuinely blocked on a user-only secret
/// or an unauthorized destructive action.
fn reply_blocked_on_missing_user_input(lower: &str) -> bool {
    let sensitive = contains_any(
        lower,
        &[
            "api key",
            "api_key",
            "access token",
            "credentials",
            "credential",
            "password",
            "secret key",
            "private key",
            "login",
            "sign in",
            "authentication",
        ],
    );
    let asking = contains_any(
        lower,
        &[
            "provide",
            "need",
            "missing",
            "don't have",
            "do not have",
            "enter",
            "paste",
            "share",
            "give me",
            "without",
        ],
    );
    if sensitive && asking {
        return true;
    }
    let destructive = contains_any(
        lower,
        &[
            "delete",
            "overwrite",
            "destroy",
            "drop table",
            "rm -rf",
            "irreversible",
        ],
    );
    let approval = contains_any(
        lower,
        &[
            "permission",
            "authorize",
            "authorization",
            "approval",
            "are you sure",
            "need your confirmation",
        ],
    );
    destructive && approval
}

fn last_question_fragment(lower: &str) -> &str {
    let trimmed = lower
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '.' | '!' | '"' | '\'' | '`'));
    if !trimmed.ends_with('?') {
        return "";
    }
    let q = trimmed.len() - 1;
    let before = &trimmed[..q];
    let start = before
        .char_indices()
        .rev()
        .find(|(_, c)| matches!(c, '.' | '!' | '?' | '\n'))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    &trimmed[start..=q]
}

/// Detect a final reply that is clearly a premature stop: it offers to
/// continue, stops at a plan, leaves its own work unfinished, or asks the user
/// to choose an ordinary implementation detail before investigating.
fn premature_completion_reason(
    user_prompt: &str,
    reply: &str,
    tool_calls_in_turn: usize,
) -> Option<&'static str> {
    if !user_request_wants_action(user_prompt) {
        return None;
    }
    let lower = reply.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return Some("empty final reply");
    }
    if reply_blocked_on_missing_user_input(&lower) {
        return None;
    }

    // Explicit "want me to continue?" offers in the closing portion of a reply.
    let probe = tail_chars(&lower, 500);
    for phrase in [
        "would you like me to ",
        "do you want me to ",
        "should i ",
        "shall i ",
        "want me to ",
        "let me know if you want me to ",
        "let me know if you'd like me to ",
        "let me know if i should ",
    ] {
        if let Some(idx) = probe.rfind(phrase) {
            let tail = &probe[idx + phrase.len()..];
            let end = tail
                .find(|c: char| matches!(c, '.' | '?' | '!' | '\n'))
                .unwrap_or(tail.len());
            let after = tail[end..]
                .trim_matches(|c: char| c.is_whitespace() || matches!(c, '.' | '?' | '!' | '\n'));
            if after.is_empty() && contains_action_word(&tail[..end]) {
                return Some("asked the user for permission to continue");
            }
        }
    }

    // The model's own reply says work is still outstanding.
    if contains_any(
        &lower,
        &[
            "here's the plan",
            "here is the plan",
            "implementation plan:",
            "my plan:",
            "next steps:",
            "next step:",
            "remaining work",
            "remaining tasks",
            "work remaining",
            "not yet implemented",
            "not yet complete",
            "not complete yet",
            "haven't implemented",
            "have not implemented",
            "haven't finished",
            "have not finished",
            "still need to",
            "still needs to",
            "still remains",
            "still remaining",
            "to complete this, i",
            "to finish this, i",
            "to complete the task, i",
            "to finish the task, i",
            "i can continue",
            "i can proceed",
            "i can go ahead",
            "i'll continue",
            "i will continue",
            "i'll proceed",
            "i will proceed",
            "i'll also need",
            "we still need",
            "there is still",
            "next, i will",
            "next i will",
            "next, i'll",
            "next i'll",
            "next, i can",
            "then i will",
            "then i'll",
            "now i need to",
            "awaiting your confirmation",
            "awaiting your approval",
            "waiting for your confirmation",
            "waiting for your approval",
            "once you confirm",
            "if you confirm",
            "please confirm and i",
            "confirm and i'll",
            "ready for the next step",
            "ready to proceed",
            "ready to move on",
            "say the word",
            "i'll wait for your",
            "i will wait for your",
        ],
    ) {
        return Some("left work unfinished in its own reply");
    }

    // A question that is itself a continuation check.
    let question = last_question_fragment(&lower);
    if !question.is_empty()
        && contains_any(
            question,
            &[
                "continue",
                "proceed",
                "go ahead",
                "keep going",
                "move on",
                "next step",
                "implement",
                "finish",
                "apply",
                "make those changes",
                "add tests",
            ],
        )
    {
        return Some("ended with a question offering to continue");
    }

    // No tools yet: a plan or future-tense promise is not a delivered result.
    if tool_calls_in_turn == 0 {
        if contains_any(
            &lower,
            &[
                "let me outline",
                "i'll start by",
                "i will start by",
                "i'm going to",
                "i am going to",
                "my approach:",
                "approach:",
            ],
        ) {
            return Some("described an approach without executing it");
        }
        // Clarification-only endings on an actionable task usually mean the
        // model should inspect the workspace and choose a sensible default.
        if !question.is_empty()
            && lower.split_whitespace().count() <= 140
            && !contains_any(
                question,
                &[
                    "anything else",
                    "more detail",
                    "an example",
                    "like an example",
                    "what else",
                ],
            )
            && contains_any(
                question,
                &[
                    "clarif",
                    "what do you mean",
                    "could you specify",
                    "can you specify",
                    "which ",
                    "what would you like",
                    "how would you like",
                    "could you provide",
                    "can you provide",
                    "please provide",
                    "what should i",
                    "which one",
                    "what exactly",
                    "do you want me to",
                    "should i",
                ],
            )
        {
            return Some("asked for clarification before investigating");
        }
    }

    None
}

fn completion_nudge(reason: &str, had_tool_work: bool) -> String {
    let lead = if reason == "asked the user for permission to continue"
        || reason == "ended with a question offering to continue"
    {
        "Do not ask the user whether to proceed; they already requested the work."
    } else if reason == "presented a plan without executing it"
        || reason == "described an approach without executing it"
    {
        "Execute the work now with tools instead of stopping at a plan or approach."
    } else {
        "Continue the task instead of stopping early."
    };
    let work = if had_tool_work {
        "Finish every remaining edit and verification step you can perform with the available tools, then give the final summary."
    } else {
        "Start making the changes with tools, complete the task, verify the result, and only then give the final summary."
    };
    format!(
        "{lead} {work} If a minor detail is ambiguous, choose a reasonable default and state it. Ask the user only if a required credential/permission is genuinely unavailable or the next action is an unauthorized irreversible change."
    )
}

fn failure_recovery_nudge() -> &'static str {
    "One or more tool calls in the previous step failed. Before stopping, inspect the exact error and try to recover: fix the path or arguments, use the right tool, or try an alternative approach, then verify the result. Only stop if the blocker is genuinely unrecoverable or needs a user-only credential or permission; in that case explain exactly what is missing. Do not ask the user to perform ordinary work the tools can do."
}
fn call_batch_fingerprint(calls: &[PreparedCall]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for call in calls {
        for byte in call
            .name
            .bytes()
            .chain(std::iter::once(0xff))
            .chain(call.args_str.bytes())
            .chain(std::iter::once(0xfe))
        {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}
pub fn run_turn_with_metrics(req: RunRequest, on_event: impl FnMut(StreamEvent)) -> TurnMetrics {
    run_turn_inner(req, on_event)
}

fn run_turn_inner(req: RunRequest, mut on_event: impl FnMut(StreamEvent)) -> TurnMetrics {
    let mut metrics = TurnMetrics::default();
    let modalities = request_modalities(&req);
    // Refuse media this model cannot consume before paying any startup cost.
    if let Some(reason) = validate_last_user_attachments(&req.history, &modalities) {
        metrics.error = Some(reason.clone());
        on_event(StreamEvent::Error(reason));
        return metrics;
    }
    let is_builtin = req.provider.display_name == builtin::BUILTIN_PROVIDER_NAME;

    if is_builtin {
        if let Err(e) = builtin::ensure_downloaded_and_running(&req.model_id, &req.cancel, |msg| {
            on_event(StreamEvent::Status(msg));
        }) {
            if e == "cancelled" || e == "download cancelled" {
                on_event(StreamEvent::Done);
            } else {
                metrics.error = Some(e.clone());
                on_event(StreamEvent::Error(e));
            }
            return metrics;
        }
    } else if let Some(lc) = req.provider.lifecycle.as_ref()
        && lc.auto_start
    {
        on_event(StreamEvent::Status("Starting provider…".into()));
        if let Err(e) = lifecycle::ensure_started_and_loaded(lc) {
            metrics.error = Some(e.clone());
            on_event(StreamEvent::Error(e));
            return metrics;
        }
    }

    let skill_manager = SkillsManager::new(req.skills_dirs.clone(), req.project_dir.clone());
    let mcp_manager = Arc::clone(&req.mcp_manager);
    mcp_manager.sync_from_disk();
    let mut tool_defs = tools::builtin_tools();
    // Image-capable models without native video get the frames tool so they
    // can still view videos/GIFs efficiently, frame by frame.
    if modalities.image && !modalities.video {
        tool_defs.push(tools::view_frames_tool());
    }
    let base_tool_count = tool_defs.len();

    let advertised_window =
        compaction::resolve_context_window(&req.provider, &req.model_id, is_builtin);
    let context_window = compaction::practical_context_window(advertised_window);
    let trigger_at = compaction::trigger_tokens(context_window);
    let keep_recent = compaction::keep_recent_tokens(context_window);
    let summary_tokens = compaction::summary_request_tokens(context_window);
    let mut context_summary = req.context_summary.clone();
    let mut covered_history = req.context_summary_covers;
    let mut uncovered_history = req.history.len() as u64;
    let sidecar_enabled = !req.thread_id.is_empty();

    // Static system prompt first, then volatile environment/skills as a user
    // role snapshot. Nothing in the system prompt changes per step, project,
    // day, or skill installation, so it is a durable cache prefix.
    let mut system_prompt = build_system_prompt(&[], &req.project_dir);
    if req.provider.inline_tools {
        // The provider is configured for text-manifest tool calling because
        // its gateway drops/mangles the native tools array. Put the schemas
        // in the static prefix once and omit the redundant native array from
        // every request; the harness still parses the raw calls normally.
        let mut manifest_defs = tool_defs.clone();
        manifest_defs.extend(mcp_manager.tool_definitions());
        system_prompt.push_str(&inline_tool_manifest(&manifest_defs));
    }
    let mut runtime_snapshot = runtime_context_for(&skill_manager.active(), &req.project_dir);
    let mut messages = vec![json!({ "role": "system", "content": system_prompt })];
    messages.push(json!({ "role": "user", "content": runtime_snapshot.clone() }));

    let mut loaded_sidecar = false;
    if sidecar_enabled
        && let Some(conversation) = crate::transcript::load(&req.thread_id, &modalities)
    {
        loaded_sidecar = true;
        messages.extend(conversation);
        // The UI appends the new user prompt to its visible history and spawns
        // this turn. Everything older is already in the API transcript; append
        // only that trailing new user message so the request is a strict prefix
        // extension of the previous turn.
        if let Some(last_user) = req.history.iter().rev().find(|m| m.role == "user")
            && let Some(user_api) =
                build_history_messages(std::slice::from_ref(last_user), &modalities)
                    .into_iter()
                    .next()
        {
            let already_last = messages.last().is_some_and(|m| {
                m.get("role").and_then(Value::as_str) == Some("user")
                    && m.get("content") == user_api.get("content")
            });
            if !already_last {
                messages.push(user_api);
            }
        }
    }
    if !loaded_sidecar {
        // Legacy thread or first turn: rebuild from visible history and any
        // persisted rolling checkpoint.
        if let Some(summary) = context_summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            messages.push(compaction::checkpoint_message(summary));
        }
        messages.extend(build_history_messages(&req.history, &modalities));
    }

    let endpoint = format!(
        "{}/chat/completions",
        req.provider.base_url.trim_end_matches('/')
    );
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        // Idle read timeout: a provider that stops streaming entirely no longer
        // hangs a turn forever. Long thinking pauses still stream deltas; an
        // interrupted stream is retried or resumed by the loop below.
        .timeout_read(Duration::from_secs(180))
        .build();
    let local_endpoint = is_local_endpoint(&req.provider.base_url);
    let mut tuning = RequestTuning {
        output_field: default_output_field(&req),
        output_cap: Some(default_output_cap(&req, context_window)),
        include_usage: true,
        prompt_cache_key: !is_builtin && !req.thread_id.is_empty(),
        cache_prompt: is_builtin || local_endpoint,
        local_chat_template: is_builtin || local_endpoint,
        top_level_enable_thinking: !is_builtin && local_endpoint,
        omit_reasoning: false,
        field_switches: 0,
    };

    let mut session = ToolSession::new();
    let mut emitted_content_before_tool = false;
    let mut emitted_content_bytes = 0usize;
    let mut interim_content_bytes = 0usize;
    // A final reply may span several provider responses when the output limit
    // (or a dropped stream) cuts it off mid-thinking or mid-answer. These
    // accumulate only the final reply bytes; if a recovery step instead calls
    // tools, they revert to ordinary pre-final narration and are retracted.
    let mut final_content_so_far = String::new();
    let mut final_leading_separator_bytes = 0usize;
    let mut downgrade_reasoning = false;
    let mut usage_anchor: Option<UsageAnchor> = None;
    let mut next_compact_retry = 0u64;
    let mut pending_force_compact: Option<String> = None;
    let mut last_lifecycle_attempt: Option<Instant> = None;
    let last_user_prompt = req
        .history
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();
    let mut last_tool_batch_fp: Option<u64> = None;
    let mut tool_batch_repeat_count: u32 = 0;
    let mut last_readonly_batch_ok = false;
    let mut last_batch_failures: usize = 0;

    on_event(StreamEvent::Status("Thinking…".into()));

    // No harness-imposed tool-call/step ceiling. Context is compacted by the
    // model itself when real usage approaches the window.
    let mut step = 0usize;
    'turn: loop {
        if req.cancel.load(Ordering::SeqCst) {
            on_event(StreamEvent::Done);
            return metrics;
        }
        // MCP modules and skills are live-reloaded. Tool definitions are
        // rebuilt in canonical order; the built-in prefix stays byte-identical.
        tool_defs.truncate(base_tool_count);
        tool_defs.extend(mcp_manager.tool_definitions());
        let tool_names = tool_tag_names(&tool_defs);
        let fresh_runtime = runtime_context_for(&skill_manager.active(), &req.project_dir);
        if step > 0 && fresh_runtime != runtime_snapshot {
            // Skill installs/edits and a date rollover append an update at the
            // tail instead of rewriting the earlier snapshot. Existing prefix
            // tokens remain reusable and the newest values supersede old ones.
            let update = fresh_runtime.replacen(RUNTIME_CONTEXT_MARKER, RUNTIME_UPDATE_MARKER, 1);
            messages.push(json!({ "role": "user", "content": update }));
            runtime_snapshot = fresh_runtime;
        }

        let current_tokens = match usage_anchor {
            Some(anchor) if anchor.message_count <= messages.len() => anchor
                .total_tokens
                .saturating_add(compaction::estimate_messages_tokens(
                    &messages[anchor.message_count..],
                )),
            _ => compaction::estimate_request_tokens(&messages, &tool_defs),
        };
        let force_compact = pending_force_compact.is_some();
        if force_compact || (current_tokens >= trigger_at && current_tokens >= next_compact_retry) {
            let keep_budget = if force_compact { 0 } else { keep_recent };
            let conv_start = if messages
                .get(2)
                .is_some_and(compaction::is_checkpoint_message)
            {
                3
            } else {
                2
            };
            let retain_from =
                compaction::choose_retain_start_from(&messages, conv_start, keep_budget);
            if retain_from > conv_start {
                on_event(StreamEvent::Status("Compacting context…".into()));
                let older = &messages[conv_start..retain_from];
                let summary_effort = if req
                    .reasoning_level
                    .as_deref()
                    .is_some_and(|l| l.eq_ignore_ascii_case("off"))
                {
                    "off"
                } else {
                    "low"
                };
                let summary_res = {
                    // Warm path: replay the exact routed prefix (system, tools,
                    // runtime snapshot, history) and append only the compaction
                    // instruction. Most input is then a provider cache hit.
                    let warm_body = if force_compact {
                        None
                    } else {
                        Some(build_main_body(
                            &req,
                            &messages,
                            &tool_defs,
                            is_builtin,
                            &tuning,
                            req.reasoning_level.as_deref(),
                            downgrade_reasoning,
                            true,
                        ))
                    };
                    let warm_result = if let Some(body) = warm_body.as_ref() {
                        compaction::request_checkpoint(compaction::CheckpointCall {
                            agent: &agent,
                            endpoint: &endpoint,
                            model_id: &req.model_id,
                            api_key: req.provider.api_key.as_deref(),
                            is_builtin,
                            local_chat_template: tuning.local_chat_template,
                            reasoning_effort: Some(summary_effort),
                            warm_body: Some(body),
                            output_field: tuning.output_field,
                            previous_summary: context_summary.as_deref(),
                            transcript: "",
                            budget_tokens: summary_tokens,
                            cancel: &req.cancel,
                        })
                    } else {
                        Err("warm prefix skipped for context-overflow recovery".to_string())
                    };
                    match warm_result {
                        Ok(out) => Ok(out),
                        Err(err) if err == "cancelled" || req.cancel.load(Ordering::SeqCst) => {
                            Err(err)
                        }
                        Err(warm_err) => {
                            // Isolated fallback (Pi-style): smaller summarizer
                            // prompt, thinking omitted, every tool result/argument
                            // clipped. Works even when the main prefix itself is
                            // too large for the provider, or when a gateway
                            // rejects replaying tools/history in a helper call.
                            let bounded = compaction::render_transcript_bounded(
                                older,
                                2000,
                                ((context_window as usize).saturating_mul(3))
                                    .clamp(24_000, 600_000),
                            );
                            compaction::request_checkpoint(compaction::CheckpointCall {
                                agent: &agent,
                                endpoint: &endpoint,
                                model_id: &req.model_id,
                                api_key: req.provider.api_key.as_deref(),
                                is_builtin,
                                local_chat_template: tuning.local_chat_template,
                                reasoning_effort: Some(summary_effort),
                                warm_body: None,
                                output_field: tuning.output_field,
                                previous_summary: context_summary.as_deref(),
                                transcript: &bounded,
                                budget_tokens: summary_tokens,
                                cancel: &req.cancel,
                            })
                            .map_err(|iso_err| {
                                format!("warm prefix: {warm_err}; isolated retry: {iso_err}")
                            })
                        }
                    }
                };
                match summary_res {
                    Ok(outcome) => {
                        let aux = StepUsage {
                            prompt_tokens: outcome.usage.prompt_tokens,
                            cached_tokens: outcome.usage.cached_tokens,
                            completion_tokens: outcome.usage.completion_tokens,
                        };
                        metrics.record_aux_usage(&aux);
                        metrics.compaction_warm_prefix = outcome.warm_prefix;
                        let archive =
                            compaction::archive_messages(older, context_summary.as_deref());
                        let full_summary = compaction::attach_archive_footers(
                            &outcome.summary,
                            context_summary.as_deref(),
                            archive.as_deref(),
                        );
                        let removed_conv = retain_from.saturating_sub(conv_start);
                        let newly_covered = (removed_conv as u64).min(uncovered_history);
                        uncovered_history -= newly_covered;
                        covered_history = covered_history.saturating_add(newly_covered as usize);
                        context_summary = Some(full_summary.clone());
                        // Keep [system, runtime, checkpoint, recent tail...].
                        let mut rebuilt = Vec::with_capacity(messages.len());
                        rebuilt.push(messages[0].clone());
                        rebuilt.push(messages[1].clone());
                        rebuilt.push(compaction::checkpoint_message(&full_summary));
                        rebuilt.extend(messages[retain_from..].iter().cloned());
                        messages = rebuilt;
                        pending_force_compact = None;
                        if sidecar_enabled {
                            let _ = crate::transcript::save(&req.thread_id, &messages);
                        }
                        next_compact_retry = 0;
                        metrics.compactions += 1;
                        on_event(StreamEvent::ContextCompacted {
                            summary: full_summary,
                            covered_history,
                        });
                    }
                    Err(err) => {
                        if err == "cancelled" || req.cancel.load(Ordering::SeqCst) {
                            on_event(StreamEvent::Done);
                            return metrics;
                        }
                        if let Some(orig) = pending_force_compact.take() {
                            // An overflow recovery that could not summarize must
                            // surface the provider's real error, not loop.
                            metrics.error = Some(orig.clone());
                            on_event(StreamEvent::Error(orig));
                            return metrics;
                        }
                        // Never destroy context on a failed or truncated summary.
                        // Keep the working messages intact and retry after growth.
                        next_compact_retry =
                            current_tokens.saturating_add(compaction::retry_margin(context_window));
                        on_event(StreamEvent::Status(format!(
                            "Compaction skipped: {err}; context kept intact"
                        )));
                    }
                }
                on_event(StreamEvent::Status("Thinking…".into()));
            } else if let Some(orig) = pending_force_compact.take() {
                metrics.error = Some(orig.clone());
                on_event(StreamEvent::Error(orig));
                return metrics;
            }
        }

        let request_len = messages.len();
        // ----- Request with adaptive parameter/overflow recovery; transient
        // transport failures retry until the request succeeds or is cancelled -----
        let resp = loop {
            let body = build_main_body(
                &req,
                &messages,
                &tool_defs,
                is_builtin,
                &tuning,
                req.reasoning_level.as_deref(),
                downgrade_reasoning,
                true,
            );
            let mut http = agent
                .post(&endpoint)
                .set("Content-Type", "application/json");
            if let Some(key) = req.provider.api_key.as_deref()
                && !key.trim().is_empty()
            {
                http = http.set("Authorization", &format!("Bearer {}", key.trim()));
            }
            match http.send_json(body.clone()) {
                Ok(r) => break r,
                Err(ureq::Error::Status(code, response)) => {
                    let retry_after = response.header("Retry-After").map(str::to_string);
                    let raw = response.into_string().unwrap_or_default();
                    let detail = extract_http_error_detail(&raw);
                    let lower = detail.to_ascii_lowercase();
                    let mut rendered = if detail.is_empty() {
                        format!("request failed: HTTP {code}")
                    } else {
                        format!("request failed: HTTP {code}: {detail}")
                    };
                    if is_context_overflow(&lower) {
                        pending_force_compact = Some(rendered);
                        on_event(StreamEvent::Status(
                            "Context window full — compacting and retrying…".into(),
                        ));
                        continue 'turn;
                    }
                    if code == 400 {
                        let reasoning_sent = body.get("reasoning_effort").is_some()
                            || body
                                .pointer("/chat_template_kwargs/enable_thinking")
                                .is_some();
                        if adapt_request_tuning(&mut tuning, &lower, reasoning_sent) {
                            continue;
                        }
                    }
                    // A managed local provider can have its model unloaded or
                    // its engine process die between steps. Load it again and
                    // continue instead of surfacing a dead-end error.
                    if lower.contains("no model loaded")
                        && metrics.model_reloads < 3
                        && let Some(lc) = req.provider.lifecycle.as_ref().filter(|lc| lc.auto_start)
                    {
                        metrics.model_reloads += 1;
                        on_event(StreamEvent::Status(
                            "Model unloaded — reloading provider…".into(),
                        ));
                        match lifecycle::ensure_started_and_loaded(lc) {
                            Ok(()) => continue,
                            Err(reload_err) => {
                                rendered = format!("{rendered} (reload failed: {reload_err})");
                            }
                        }
                    }
                    if is_transient_status(code) {
                        metrics.http_retries += 1;
                        let delay = retry_delay(metrics.http_retries, retry_after.as_deref());
                        let when = if delay.is_zero() {
                            "immediately".to_string()
                        } else {
                            format!("in {}s", delay.as_secs().max(1))
                        };
                        on_event(StreamEvent::Status(format!(
                            "Provider busy (HTTP {code}) — retrying {when}…"
                        )));
                        if sleep_unless_cancelled(delay, &req.cancel) {
                            on_event(StreamEvent::Done);
                            return metrics;
                        }
                        continue;
                    }
                    metrics.error = Some(rendered.clone());
                    on_event(StreamEvent::Error(rendered));
                    return metrics;
                }
                Err(e) => {
                    metrics.http_retries += 1;
                    if let Some(lc) = req.provider.lifecycle.as_ref().filter(|lc| lc.auto_start)
                        && last_lifecycle_attempt
                            .is_none_or(|at| at.elapsed() >= Duration::from_secs(10))
                    {
                        last_lifecycle_attempt = Some(Instant::now());
                        if let Err(start_err) = lifecycle::ensure_started_and_loaded(lc) {
                            on_event(StreamEvent::Status(format!(
                                "Provider start/load failed: {start_err}"
                            )));
                        }
                    }
                    let delay = retry_delay(metrics.http_retries, None);
                    on_event(StreamEvent::Status(format!(
                        "Connection problem ({e}) — retrying in {}s…",
                        delay.as_secs().max(1),
                    )));
                    if sleep_unless_cancelled(delay, &req.cancel) {
                        on_event(StreamEvent::Done);
                        return metrics;
                    }
                    continue;
                }
            }
        };

        // ----- Read SSE or a plain JSON completion, streaming prose live -----
        let reader = BufReader::new(resp.into_reader());
        let mut accum = StreamAccum::default();
        let mut explicit_stream_error: Option<String> = None;
        let mut read_error: Option<String> = None;
        let mut protocol_error: Option<String> = None;
        let mut degenerate_loop: Option<&'static str> = None;
        let mut last_repetition_check = 0usize;
        let mut need_step_sep = emitted_content_before_tool && final_content_so_far.is_empty();
        let mut separator_emitted = 0usize;
        let mut sse_mode: Option<bool> = None;
        let mut json_buf = String::new();
        let mut raw_non_sse = String::new();
        let mut lines = reader.lines();
        while let Some(line_res) = lines.next() {
            if req.cancel.load(Ordering::SeqCst) {
                on_event(StreamEvent::Done);
                return metrics;
            }
            let line = match line_res {
                Ok(l) => l,
                Err(e) => {
                    read_error = Some(format!("stream read failed: {e}"));
                    break;
                }
            };
            let trimmed = line.trim_start_matches('\u{feff}').trim();
            if sse_mode.is_none() {
                if trimmed.is_empty()
                    || trimmed.starts_with(':')
                    || trimmed.starts_with("event:")
                    || trimmed.starts_with("id:")
                    || trimmed.starts_with("retry:")
                {
                    continue;
                }
                if trimmed.starts_with("data:") {
                    sse_mode = Some(true);
                } else if trimmed.starts_with('{') || trimmed.starts_with('[') {
                    sse_mode = Some(false);
                } else {
                    raw_non_sse.push_str(&line);
                    raw_non_sse.push('\n');
                    continue;
                }
            }
            if sse_mode == Some(true) {
                let Some(data) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    accum.saw_done = true;
                    break;
                }
                let Some(chunk) = parse_sse_chunk(data) else {
                    continue;
                };
                if let Some(err) = chunk.stream_error {
                    explicit_stream_error = Some(err);
                    break;
                }
                let (reasoning, content_added) = apply_chunk(chunk, &mut accum);
                if let Some(rc) = reasoning {
                    on_event(StreamEvent::ReasoningDelta(rc));
                }
                if content_added {
                    emit_visible_content(
                        &mut accum,
                        &mut emitted_content_bytes,
                        &mut need_step_sep,
                        &mut separator_emitted,
                        &tool_names,
                        &mut on_event,
                    );
                }
                let streamed_len = accum.reasoning.len() + accum.content.len();
                if streamed_len >= last_repetition_check + 256 {
                    last_repetition_check = streamed_len;
                    if looks_degenerate_repetition(&accum.reasoning) {
                        degenerate_loop = Some("reasoning");
                    } else if looks_degenerate_repetition(&accum.content) {
                        degenerate_loop = Some("content");
                    }
                    if degenerate_loop.is_some() {
                        break;
                    }
                }
            } else if !trimmed.is_empty() {
                // Complete JSON body (possibly pretty-printed across lines).
                json_buf.push_str(&line);
                json_buf.push('\n');
            }
        }
        if degenerate_loop.is_some() {
            // Drop the response handle first so the local engine sees the
            // disconnect and cancels the wasted generation immediately.
            drop(lines);
        }
        if sse_mode == Some(false) {
            let raw = json_buf.trim();
            if raw.is_empty() {
                let snippet = raw_non_sse.trim().chars().take(240).collect::<String>();
                if read_error.is_none() {
                    if snippet.is_empty() {
                        read_error = Some("provider stream ended before any data".into());
                    } else {
                        protocol_error = Some(format!("provider returned non-SSE body: {snippet}"));
                    }
                }
            } else if let Some(chunk) = parse_sse_chunk(raw) {
                if let Some(err) = chunk.stream_error {
                    explicit_stream_error = Some(err);
                } else {
                    accum.saw_done = true;
                    let (reasoning, content_added) = apply_chunk(chunk, &mut accum);
                    if let Some(rc) = reasoning {
                        on_event(StreamEvent::ReasoningDelta(rc));
                    }
                    if content_added {
                        emit_visible_content(
                            &mut accum,
                            &mut emitted_content_bytes,
                            &mut need_step_sep,
                            &mut separator_emitted,
                            &tool_names,
                            &mut on_event,
                        );
                    }
                }
            } else {
                protocol_error = Some(format!(
                    "could not parse provider JSON response: {}",
                    raw.chars().take(240).collect::<String>()
                ));
            }
        }
        if let Some(err) = explicit_stream_error {
            // A managed local backend can unload/crash between tool steps. Its
            // streamed form reports this inside an HTTP-200 diagnostic chunk.
            // Reload the model and retry the same request instead of ending
            // the turn on a recoverable backend state.
            if err.to_ascii_lowercase().contains("no model loaded")
                && metrics.model_reloads < 3
                && let Some(lc) = req.provider.lifecycle.as_ref().filter(|lc| lc.auto_start)
            {
                metrics.model_reloads += 1;
                on_event(StreamEvent::Status(
                    "Model unloaded — reloading provider…".into(),
                ));
                match lifecycle::ensure_started_and_loaded(lc) {
                    Ok(()) => continue 'turn,
                    Err(reload_err) => {
                        let msg = format!("provider error: {err} (reload failed: {reload_err})");
                        metrics.error = Some(msg.clone());
                        on_event(StreamEvent::Error(msg));
                        return metrics;
                    }
                }
            }
            let msg = format!("provider error: {err}");
            metrics.error = Some(msg.clone());
            on_event(StreamEvent::Error(msg));
            return metrics;
        }
        if let Some(err) = protocol_error {
            metrics.error = Some(err.clone());
            on_event(StreamEvent::Error(err));
            return metrics;
        }
        // Flush prose held back only because its final characters could have
        // been the prefix of a raw <tool_call> marker.
        if accum.emitted_visible_step_bytes < accum.content.len()
            && find_raw_tool_marker_for(&accum.content, &tool_names).is_none()
        {
            let display = accum.content[accum.emitted_visible_step_bytes..].to_string();
            accum.emitted_visible_step_bytes = accum.content.len();
            accum.emitted_visible_text.push_str(&display);
            if need_step_sep {
                on_event(StreamEvent::ContentDelta("\n\n".into()));
                emitted_content_bytes += 2;
                separator_emitted = 2;
                need_step_sep = false;
            }
            emitted_content_bytes += display.len();
            on_event(StreamEvent::ContentDelta(display));
        }

        metrics.steps += 1;
        metrics.record_step_usage(step, &accum.step_usage);
        let prompt_usage = accum.step_usage.prompt_tokens;
        let completion_usage = accum.step_usage.completion_tokens;
        let emitted_visible_text = std::mem::take(&mut accum.emitted_visible_text);
        let StreamAccum {
            content: assistant_content,
            reasoning: assistant_reasoning,
            mut pending_calls,
            finish_reason,
            ..
        } = accum;

        // Recognize raw Qwen-style embedded tool markup returned as content by
        // providers that ignore native tools. The streaming filter above keeps
        // control markup out of the chat UI.
        let raw_marker_pos = find_raw_tool_marker_for(&assistant_content, &tool_names);
        let mut embedded_raw_calls = false;
        let mut raw_tool_malformed = false;
        if pending_calls.is_empty()
            && let Some(pos) = raw_marker_pos
        {
            match parse_embedded_tool_calls(&assistant_content[pos..], &tool_defs) {
                Ok(calls) if !calls.is_empty() => {
                    embedded_raw_calls = true;
                    pending_calls = calls
                        .into_iter()
                        .map(|(name, args)| (String::new(), name, args))
                        .collect();
                }
                _ => raw_tool_malformed = true,
            }
        }
        let clean_embedded = raw_marker_pos
            .map(|pos| assistant_content[..pos].trim_end())
            .unwrap_or(assistant_content.as_str());

        let limit_reached = output_limit_reached(finish_reason.as_deref());
        let finish_lower = finish_reason
            .as_deref()
            .map(|r| r.trim().to_ascii_lowercase())
            .unwrap_or_default();
        // Terminal refusals/errors are never retried or nudged. Without this
        // guard a content_filter could loop as if it were truncation.
        if matches!(
            finish_lower.as_str(),
            "content_filter" | "refusal" | "error" | "safety"
        ) {
            let msg = format!("model stopped without answering (finish_reason: {finish_lower})");
            metrics.error = Some(msg.clone());
            on_event(StreamEvent::Error(msg));
            return metrics;
        }
        // A clean completion is proved by either a finish_reason or an explicit
        // [DONE]/complete JSON body. A socket close with neither is an
        // interruption, never a successful short answer or a runnable tool call.
        let saw_done = accum.saw_done;
        let complete = finish_reason.is_some()
            || (finish_lower.is_empty() && saw_done && read_error.is_none());
        let empty_finish = emitted_visible_text.trim().is_empty();
        let had_reasoning = !assistant_reasoning.is_empty();
        let truncated_tool_call =
            ((limit_reached || !complete) && !pending_calls.is_empty()) || raw_tool_malformed;

        // Completely silent completion: keep retrying (with status and a short
        // pause) until the model answers or the user cancels. There is no
        // attempt ceiling that turns a slow/empty backend into a hard failure.
        if complete
            && !limit_reached
            && pending_calls.is_empty()
            && empty_finish
            && !had_reasoning
            && !raw_tool_malformed
        {
            metrics.empty_retries += 1;
            on_event(StreamEvent::Status(format!(
                "Empty reply — retrying (attempt {})…",
                metrics.empty_retries
            )));
            if sleep_unless_cancelled(Duration::from_millis(350), &req.cancel) {
                on_event(StreamEvent::Done);
                return metrics;
            }
            continue 'turn;
        }

        // Normal completion with a non-empty answer and no tool calls. (A
        // complete response with reasoning but no answer falls through to the
        // "Answer missing" recovery below.)
        if complete
            && !limit_reached
            && !raw_tool_malformed
            && pending_calls.is_empty()
            && !empty_finish
        {
            let final_reply = format!("{final_content_so_far}{assistant_content}");
            // A complete-looking reply can still be a premature stop: a plan
            // without execution, "would you like me to continue?", or a
            // status that leaves its own steps unfinished. Treat that text as
            // working narration and continue automatically with a bounded
            // number of nudges instead of turning the user into a supervisor.
            let final_lower = final_reply.to_ascii_lowercase();
            let mut auto_nudge: Option<(String, bool)> = None;
            if metrics.completion_nudges < COMPLETION_NUDGE_LIMIT
                && let Some(reason) =
                    premature_completion_reason(&last_user_prompt, &final_reply, metrics.tool_calls)
            {
                auto_nudge = Some((completion_nudge(reason, metrics.tool_calls > 0), false));
            } else if last_batch_failures > 0
                && metrics.failure_recovery_nudges == 0
                && user_request_wants_action(&last_user_prompt)
                && !reply_blocked_on_missing_user_input(&final_lower)
            {
                auto_nudge = Some((failure_recovery_nudge().to_string(), true));
            }
            if let Some((nudge, from_tool_failure)) = auto_nudge {
                if from_tool_failure {
                    metrics.failure_recovery_nudges += 1;
                    last_batch_failures = 0;
                    on_event(StreamEvent::Status(
                        "Recovering from tool failure automatically…".into(),
                    ));
                } else {
                    metrics.completion_nudges += 1;
                    on_event(StreamEvent::Status(format!(
                        "Continuing task automatically ({} of {})…",
                        metrics.completion_nudges, COMPLETION_NUDGE_LIMIT
                    )));
                }
                emitted_content_before_tool = true;
                interim_content_bytes = emitted_content_bytes;
                final_content_so_far.clear();
                final_leading_separator_bytes = 0;
                messages.push(json!({ "role": "assistant", "content": final_reply }));
                messages.push(json!({ "role": "user", "content": nudge }));
                if sidecar_enabled {
                    let _ = crate::transcript::save(&req.thread_id, &messages);
                }
                step += 1;
                continue 'turn;
            }
            metrics.final_content = final_reply.clone();
            let leading_separator = final_leading_separator_bytes
                + if final_content_so_far.is_empty() {
                    separator_emitted
                } else {
                    0
                };
            // Working narration before tool calls stays visible while the
            // agent works, then is retracted smoothly when the final reply
            // arrives. Only the final reply is persisted for the turn. This
            // also covers all partial final segments of a resumed reply.
            on_event(StreamEvent::FinalizeAssistantReply {
                obsolete_prefix_bytes: interim_content_bytes.saturating_add(leading_separator),
            });
            if sidecar_enabled {
                // Persist the final answer so the next turn extends this exact
                // request prefix (cache warm) and retains earlier tool work.
                messages.push(json!({ "role": "assistant", "content": final_reply }));
                let _ = crate::transcript::save(&req.thread_id, &messages);
            }
            on_event(StreamEvent::Done);
            return metrics;
        }

        let can_execute_calls =
            !pending_calls.is_empty() && complete && !limit_reached && !raw_tool_malformed;
        if !can_execute_calls {
            if let Some(kind) = degenerate_loop {
                // The stream was cut off on purpose after the model collapsed
                // into repeating a handful of phrases. None of that loop is
                // useful context, so discard it and retry with hidden thinking
                // turned down instead of waiting out the full output budget.
                if metrics.loop_recoveries >= 3 {
                    let msg = format!(
                        "model kept repeating itself in {kind} even after thinking was turned down; no answer was produced"
                    );
                    metrics.error = Some(msg.clone());
                    on_event(StreamEvent::Error(msg));
                    return metrics;
                }
                metrics.loop_recoveries += 1;
                if !emitted_visible_text.trim().is_empty() {
                    emitted_content_before_tool = true;
                    interim_content_bytes = emitted_content_bytes;
                }
                final_content_so_far.clear();
                final_leading_separator_bytes = 0;
                downgrade_reasoning = true;
                on_event(StreamEvent::Status(format!(
                    "Repetition loop detected in {kind} — retrying with thinking turned down…"
                )));
                messages.push(json!({
                    "role": "assistant",
                    "content": "[My previous attempt got stuck repeating itself instead of answering; that output was stopped and discarded.]"
                }));
                messages.push(json!({
                    "role": "user",
                    "content": "Your previous attempt got stuck in a repetition loop and was stopped. Do not repeat phrases or self-talk. Make the next complete tool call directly, or give the user the final answer now."
                }));
                if sleep_unless_cancelled(Duration::from_millis(150), &req.cancel) {
                    on_event(StreamEvent::Done);
                    return metrics;
                }
                step += 1;
                continue 'turn;
            }
            let interrupted = !complete && !limit_reached;
            let no_output = assistant_content.trim().is_empty()
                && assistant_reasoning.trim().is_empty()
                && pending_calls.is_empty()
                && !raw_tool_malformed;
            if interrupted && no_output {
                // Nothing reached the UI or conversation yet: retrying the
                // exact same request is safe and keeps the prefix cache warm.
                metrics.transport_recoveries += 1;
                let detail = read_error
                    .clone()
                    .unwrap_or_else(|| "stream ended without a finish reason or [DONE]".into());
                on_event(StreamEvent::Status(format!(
                    "Stream interrupted ({detail}) — retrying (attempt {})…",
                    metrics.transport_recoveries
                )));
                let delay = retry_delay(metrics.transport_recoveries, None)
                    .min(Duration::from_millis(1500));
                if sleep_unless_cancelled(delay, &req.cancel) {
                    on_event(StreamEvent::Done);
                    return metrics;
                }
                continue 'turn;
            }
            if limit_reached || raw_tool_malformed {
                metrics.output_limit_recoveries += 1;
            } else {
                metrics.transport_recoveries += 1;
            }
            if !interrupted || limit_reached || raw_tool_malformed {
                // Do not let subsequent continuations spend the whole output
                // budget on more hidden reasoning. Pure transport drops keep
                // the requested reasoning level.
                downgrade_reasoning = true;
            }
            let content_partial = !emitted_visible_text.trim().is_empty();
            if truncated_tool_call {
                // Narration emitted before an incomplete call is not a final
                // answer. Preserve it on screen as pre-tool work and let
                // finalization retract it later.
                if content_partial {
                    emitted_content_before_tool = true;
                }
                interim_content_bytes = emitted_content_bytes;
                final_content_so_far.clear();
                final_leading_separator_bytes = 0;
            } else {
                if final_content_so_far.is_empty() && separator_emitted > 0 {
                    final_leading_separator_bytes = separator_emitted;
                }
                final_content_so_far.push_str(&assistant_content);
            }

            // Keep the partial output in the API-only conversation so the
            // model resumes it. For reasoning-only truncation the marker gives
            // providers that ignore reasoning_content enough context to answer
            // instead of starting over.
            let recovery_assistant = if truncated_tool_call {
                if content_partial {
                    if embedded_raw_calls || raw_tool_malformed {
                        clean_embedded.to_string()
                    } else {
                        assistant_content.clone()
                    }
                } else if raw_tool_malformed && !limit_reached {
                    "[My previous tool call was malformed and could not be parsed; it was not executed.]".to_string()
                } else if interrupted {
                    "[My previous attempt was interrupted before the tool call completed; the incomplete call was not executed.]".to_string()
                } else {
                    "[My previous attempt hit the output token limit while forming a tool call; the incomplete call was not executed.]".to_string()
                }
            } else if content_partial {
                assistant_content.clone()
            } else if interrupted && had_reasoning {
                "[My previous attempt was interrupted mid-stream while thinking and was cut off before producing an answer.]".to_string()
            } else if limit_reached && had_reasoning {
                "[My previous attempt hit the output token limit while thinking and was cut off before producing an answer.]".to_string()
            } else if limit_reached {
                "[My previous attempt hit the output token limit before producing an answer.]"
                    .to_string()
            } else if had_reasoning {
                "[My previous attempt ended after thinking without producing a final answer.]"
                    .to_string()
            } else if interrupted {
                "[My previous attempt was interrupted before producing an answer.]".to_string()
            } else {
                "[My previous response ended without producing any content or an answer.]"
                    .to_string()
            };
            let mut recovery_msg = json!({
                "role": "assistant",
                "content": recovery_assistant,
            });
            if had_reasoning {
                recovery_msg["reasoning_content"] = Value::String(assistant_reasoning.clone());
            }
            messages.push(recovery_msg);
            let recovery_nudge = if raw_tool_malformed && !limit_reached {
                "Your previous tool call was malformed and could not be parsed, so it was not executed. Retry with one complete and valid tool call (or give your final answer now if no tool is needed)."
            } else if truncated_tool_call && limit_reached {
                "Your previous attempt was cut off by the output token limit while forming a tool call, so that incomplete call was not executed. Retry with a shorter, complete tool call and complete arguments (or give your final answer now if no tool is needed). For very long file content, write a smaller initial version and extend it with edit_file in later calls."
            } else if truncated_tool_call {
                "Your previous response was interrupted before the tool call was complete, so it was not executed. Retry with one complete and valid tool call (or give your final answer now if no tool is needed). For very long file content, write a smaller initial version and extend it with edit_file in later calls."
            } else if content_partial && interrupted {
                "Your previous response was interrupted mid-stream. Continue seamlessly from the exact point where it stopped. Do not repeat any text already written; finish the answer."
            } else if content_partial && metrics.output_limit_recoveries >= 2 {
                "You have hit the output token limit more than once. Continue from the exact point where the previous response stopped without repeating any text already written, and finish the answer as concisely as possible while keeping every required item and exact code/data."
            } else if content_partial {
                "Your previous reply was cut off by the output token limit. Continue seamlessly from the exact point where it stopped. Do not repeat any text already written; finish the answer."
            } else if interrupted {
                "Your previous response was interrupted before giving the user an answer. Continue from where it stopped and produce the final answer now, or call a tool if one is still necessary."
            } else if limit_reached && had_reasoning {
                "Your previous attempt was cut off by the output token limit while thinking. Continue from where that reasoning stopped; do not restart the task. Produce the final answer now, or call a tool only if one is still necessary."
            } else if limit_reached {
                "Your previous response was cut off by the output token limit before producing any content. Continue the task and produce the next useful output now."
            } else if had_reasoning {
                "Your previous response ended after thinking without giving the user an answer. Use that analysis and provide the final answer now, or call a tool only if one is still necessary."
            } else {
                "Your previous response ended without producing any content. Provide the final answer now, or call a tool if one is still needed."
            };
            messages.push(json!({ "role": "user", "content": recovery_nudge }));

            // The truncated response is now part of the prompt. Anchor real
            // usage after the internal recovery messages so compaction can
            // account for the resumed context.
            usage_anchor = prompt_usage.map(|prompt| {
                let total_tokens = if let Some(completion) = completion_usage {
                    prompt.saturating_add(completion).saturating_add(
                        compaction::estimate_messages_tokens(
                            &messages[request_len.saturating_add(1)..],
                        ),
                    )
                } else {
                    prompt.saturating_add(compaction::estimate_messages_tokens(
                        &messages[request_len..],
                    ))
                };
                UsageAnchor {
                    message_count: messages.len(),
                    total_tokens,
                }
            });
            let status = if raw_tool_malformed && !limit_reached {
                "Tool call malformed — retrying…"
            } else if truncated_tool_call {
                "Tool call cut off — continuing…"
            } else if content_partial && interrupted {
                "Stream ended early — continuing…"
            } else if content_partial {
                "Reply cut off — continuing…"
            } else if limit_reached {
                "Thinking limit reached — continuing…"
            } else if had_reasoning {
                "Answer missing — continuing…"
            } else {
                "Empty reply — retrying…"
            };
            on_event(StreamEvent::Status(status.into()));
            step += 1;
            continue 'turn;
        }

        // A recovery continuation may decide a tool is still needed. Then the
        // partial text emitted during the truncated attempt was not the final
        // reply after all: fold it into ordinary pre-tool narration so it is
        // retracted when the real final reply arrives.
        final_content_so_far.clear();
        final_leading_separator_bytes = 0;
        metrics.output_limit_recoveries = 0;
        metrics.transport_recoveries = 0;
        metrics.empty_retries = 0;
        downgrade_reasoning = false;

        if !emitted_visible_text.trim().is_empty() {
            emitted_content_before_tool = true;
        }
        interim_content_bytes = emitted_content_bytes;

        let prepared = prepare_calls(step, pending_calls);
        metrics.tool_calls += prepared.len();
        for c in &prepared {
            metrics.tool_names.push(c.name.clone());
        }

        let api_content = if embedded_raw_calls {
            // The server ignored OpenAI tools and parsed nothing from its own
            // raw markup, so keep that markup in its prompt for the follow-up.
            assistant_content.clone()
        } else {
            assistant_content
        };
        let mut assistant_msg = json!({
            "role": "assistant",
            "content": api_content,
            "tool_calls": prepared.iter().map(|c| json!({
                "id": c.id,
                "type": "function",
                "function": { "name": c.name, "arguments": c.args_str }
            })).collect::<Vec<_>>()
        });
        if !assistant_reasoning.is_empty() {
            assistant_msg["reasoning_content"] = Value::String(assistant_reasoning);
        }
        messages.push(assistant_msg);

        let batch_fp = call_batch_fingerprint(&prepared);
        let read_only_batch = prepared
            .iter()
            .all(|c| !c.name.starts_with("mcp__") && tools::is_read_only_tool(&c.name));
        let same_batch = last_tool_batch_fp == Some(batch_fp);
        tool_batch_repeat_count = if same_batch {
            tool_batch_repeat_count.saturating_add(1)
        } else {
            1
        };
        last_tool_batch_fp = Some(batch_fp);
        let duplicate_read_batch = read_only_batch && same_batch && last_readonly_batch_ok;
        let outputs = if duplicate_read_batch {
            // Exact repeated read-only calls are guaranteed to have the same
            // result when no state-changing call happened in between. Reuse
            // the result already in the transcript instead of paying for the
            // duplicate execution and sending the same large payload again.
            metrics.duplicate_readonly_batches += 1;
            for c in &prepared {
                on_event(StreamEvent::ToolEvent(format!(
                    "Reused prior {} result",
                    c.name
                )));
            }
            prepared
                .iter()
                .map(|c| {
                    (
                        c.id.clone(),
                        "[Harness: identical read-only call batch already ran in the immediately previous step; its result is unchanged and is available above. This duplicate was not executed. Reuse the previous result and take the next concrete step; do not repeat it.]".to_string(),
                        Vec::new(),
                    )
                })
                .collect()
        } else {
            let outs = execute_calls(
                &prepared,
                &req.project_dir,
                &req.cancel,
                &mcp_manager,
                &skill_manager,
                &mut session,
                &mut on_event,
            );
            if read_only_batch {
                last_readonly_batch_ok = outs
                    .iter()
                    .all(|(_, out, _)| !out.trim_start().starts_with("error:"));
            } else {
                last_readonly_batch_ok = false;
            }
            outs
        };
        last_batch_failures = outputs
            .iter()
            .filter(|(_, output, _)| output.trim_start().starts_with("error:"))
            .count();
        for (id, output, images) in outputs.into_iter() {
            // Every tool result reaches the model in full. There is no
            // harness-side character budget that drops the middle of a result.
            let shaped = output;
            if !images.is_empty() && modalities.image {
                // Frame tool results ride as native image parts so an
                // image-capable model actually sees the extracted frames.
                let mut content: Vec<Value> = vec![json!({ "type": "text", "text": shaped })];
                for img in &images {
                    if let Ok(uri) = media::data_uri_for(&img.path) {
                        content.push(json!({
                            "type": "image_url",
                            "image_url": { "url": uri }
                        }));
                    }
                }
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": content
                }));
            } else if !images.is_empty() {
                let paths: Vec<String> = images
                    .iter()
                    .map(|i| format!("{} ({})", i.path.display(), i.caption))
                    .collect();
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": format!("{shaped}\n[Extracted frames: {}]", paths.join(", "))
                }));
            } else {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": shaped
                }));
            }
        }
        let repeated_mutating_batch =
            !read_only_batch && same_batch && tool_batch_repeat_count >= 2;
        if duplicate_read_batch || repeated_mutating_batch {
            if read_only_batch && tool_batch_repeat_count > STAGNATION_NUDGE_LIMIT.saturating_add(2)
            {
                let msg =
                    "agent stalled repeating the same read-only tool batch with no new information"
                        .to_string();
                metrics.error = Some(msg.clone());
                on_event(StreamEvent::Error(msg));
                return metrics;
            }
            if metrics.stagnation_nudges < STAGNATION_NUDGE_LIMIT {
                metrics.stagnation_nudges += 1;
                downgrade_reasoning = true;
                let note = if duplicate_read_batch {
                    format!(
                        "[Harness progress check: the exact same read-only tool batch has now been requested {} times in a row. Its results are unchanged and are already above. Do not call it again. Take a different concrete action to make progress, or if the task is complete, give the final answer now.]",
                        tool_batch_repeat_count
                    )
                } else {
                    format!(
                        "[Harness progress check: the exact same tool batch was repeated {} times in a row. If it failed, inspect the error and change the arguments; if it succeeded, move on to the next step or finish. Do not repeat unchanged calls.]",
                        tool_batch_repeat_count
                    )
                };
                messages.push(json!({ "role": "user", "content": note }));
                on_event(StreamEvent::Status(
                    "Repeated tool batch — redirecting…".into(),
                ));
            }
        }
        if sidecar_enabled {
            // Persist after every completed tool batch so the next turn (or a
            // crash/handoff recovery) can replay a valid, warm prefix.
            let _ = crate::transcript::save(&req.thread_id, &messages);
        }
        // Provider-reported usage is the authoritative context measurement.
        usage_anchor = prompt_usage.map(|prompt| {
            let total_tokens = if let Some(completion) = completion_usage {
                prompt.saturating_add(completion).saturating_add(
                    compaction::estimate_messages_tokens(
                        &messages[request_len.saturating_add(1)..],
                    ),
                )
            } else {
                prompt.saturating_add(compaction::estimate_messages_tokens(
                    &messages[request_len..],
                ))
            };
            UsageAnchor {
                message_count: messages.len(),
                total_tokens,
            }
        });
        step += 1;
    }
}

/// Auto-detect models from an OpenAI-compatible `GET {base_url}/models` endpoint.
pub fn fetch_models(provider: &ProviderConfig) -> Result<Vec<ModelSpec>, String> {
    let endpoint = format!("{}/models", provider.base_url.trim_end_matches('/'));
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(8))
        .build();
    let mut http = agent.get(&endpoint).set("Accept", "application/json");
    if let Some(key) = provider.api_key.as_deref()
        && !key.trim().is_empty()
    {
        http = http.set("Authorization", &format!("Bearer {}", key.trim()));
    }
    let resp = http.call().map_err(|e| format!("GET {endpoint}: {e}"))?;
    let json: Value = resp
        .into_json()
        .map_err(|e| format!("invalid /models JSON: {e}"))?;
    let arr = json
        .get("data")
        .and_then(Value::as_array)
        .or_else(|| json.as_array())
        .ok_or_else(|| "missing data array in /models response".to_string())?;
    let mut out = Vec::new();
    for item in arr {
        let Some(id) = item.get("id").and_then(Value::as_str) else {
            continue;
        };
        let display_name = item
            .get("name")
            .or_else(|| item.get("display_name"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let reasoning_levels = item
            .get("reasoning_levels")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec!["off".into(), "low".into(), "high".into(), "xhigh".into()]);
        // Modalities are auto-detected silently alongside reasoning levels:
        // whatever shape the provider reports, else name-based inference at
        // use time decides (see ModelSpec::effective_modalities).
        let modalities = detect_modalities_from_api(item, id, display_name.as_deref());
        let context_window = detect_context_window_from_api(item);
        let max_output_tokens = crate::config::detect_max_output_from_api(item);
        out.push(ModelSpec {
            id: id.to_string(),
            display_name,
            reasoning_levels,
            enabled: true,
            modalities,
            context_window,
            max_output_tokens,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn mock_read_http(stream: &mut std::net::TcpStream) -> (String, Value) {
        use std::io::Read;
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        let mut data = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = stream.read(&mut buf).unwrap();
            assert!(n > 0, "client closed before completing request");
            data.extend_from_slice(&buf[..n]);
            let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") else {
                continue;
            };
            let headers = String::from_utf8_lossy(&data[..pos]).to_string();
            let length = headers
                .lines()
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().unwrap())
                })
                .unwrap_or(0);
            if data.len() >= pos + 4 + length {
                let body: Value = serde_json::from_slice(&data[pos + 4..pos + 4 + length]).unwrap();
                return (headers, body);
            }
        }
    }

    fn mock_reply(stream: &mut std::net::TcpStream, content_type: &str, body: &str) {
        use std::io::Write;
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        stream.flush().unwrap();
    }

    fn mock_sse_reply(stream: &mut std::net::TcpStream, chunks: &[Value]) {
        let mut sse = String::new();
        for chunk in chunks {
            sse.push_str(&format!("data: {chunk}\n\n"));
        }
        sse.push_str("data: [DONE]\n\n");
        mock_reply(stream, "text/event-stream", &sse);
    }

    fn mock_request(
        addr: std::net::SocketAddr,
        dir: &std::path::Path,
        reasoning_level: Option<&str>,
        history: Vec<StoredMessage>,
    ) -> RunRequest {
        let provider = ProviderConfig {
            display_name: "Mock".into(),
            base_url: format!("http://{addr}/v1"),
            api_key: Some("mock-key".into()),
            models: vec![ModelSpec {
                id: "mock-reasoner".into(),
                display_name: Some("Mock Reasoner".into()),
                reasoning_levels: vec!["off".into(), "low".into(), "high".into()],
                enabled: true,
                modalities: Some(ModelModalities::text_only()),
                context_window: Some(32_000),
                max_output_tokens: Some(8_192),
            }],
            lifecycle: None,
            inline_tools: false,
        };
        RunRequest {
            thread_id: String::new(),
            provider,
            modalities: ModelModalities::text_only(),
            model_id: "mock-reasoner".into(),
            reasoning_level: reasoning_level.map(str::to_string),
            project_dir: dir.to_string_lossy().into_owned(),
            history,
            skills_dirs: Vec::new(),
            mcp_manager: Arc::new(McpManager::in_memory(Vec::new())),
            context_summary: None,
            context_summary_covers: 0,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn parse_sse_chunk_extracts_usage_timings_and_finish_reason() {
        let final_chunk = r#"{"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":85,"prompt_tokens_details":{"cached_tokens":1100}},"timings":{"cache_n":1100,"prompt_n":100,"predicted_n":85}}"#;
        let parsed = parse_sse_chunk(final_chunk).unwrap();
        assert_eq!(
            parsed.usage,
            Some(StepUsage {
                prompt_tokens: Some(1200),
                cached_tokens: Some(1100),
                completion_tokens: Some(85),
            })
        );

        let timing_only = r#"{"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"timings":{"cache_n":400,"prompt_n":50,"predicted_n":16384}}"#;
        let parsed2 = parse_sse_chunk(timing_only).unwrap();
        assert_eq!(parsed2.finish_reason.as_deref(), Some("length"));
        assert_eq!(
            parsed2.usage,
            Some(StepUsage {
                prompt_tokens: Some(450),
                cached_tokens: Some(400),
                completion_tokens: Some(16384),
            })
        );

        // DeepSeek's first-party cache field names.
        let deepseek = r#"{"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":50,"prompt_cache_hit_tokens":960,"prompt_cache_miss_tokens":40}}"#;
        let parsed3 = parse_sse_chunk(deepseek).unwrap();
        assert_eq!(
            parsed3.usage,
            Some(StepUsage {
                prompt_tokens: Some(1000),
                cached_tokens: Some(960),
                completion_tokens: Some(50),
            })
        );
        // Anthropic-compatible gateway shape normalized to total prompt + cache read.
        let anthropic = r#"{"choices":[],"usage":{"input_tokens":40,"cache_read_input_tokens":960,"output_tokens":12}}"#;
        let parsed4 = parse_sse_chunk(anthropic).unwrap();
        assert_eq!(
            parsed4.usage,
            Some(StepUsage {
                prompt_tokens: Some(1000),
                cached_tokens: Some(960),
                completion_tokens: Some(12),
            })
        );
        // Kimi / OpenRouter-style top-level cached count.
        let top_level = r#"{"choices":[],"usage":{"prompt_tokens":500,"cached_tokens":400,"completion_tokens":7}}"#;
        let parsed5 = parse_sse_chunk(top_level).unwrap();
        assert_eq!(parsed5.usage.unwrap().cached_tokens, Some(400));
    }

    #[test]
    fn parse_sse_chunk_recognizes_reasoning_aliases_errors_and_null_error() {
        for (payload, expected) in [
            (
                r#"{"choices":[{"delta":{"reasoning":"I am thinking"}}]}"#,
                "I am thinking",
            ),
            (
                r#"{"choices":[{"delta":{"thinking":"Let me check"}}]}"#,
                "Let me check",
            ),
            (
                r#"{"choices":[{"delta":{"reasoning_details":[{"text":"First."},{"text":" Second."}]}}]}"#,
                "First. Second.",
            ),
        ] {
            let parsed = parse_sse_chunk(payload).unwrap();
            assert_eq!(
                parsed.reasoning_delta.as_deref(),
                Some(expected),
                "{payload}"
            );
            assert!(parsed.stream_error.is_none());
        }
        let err =
            parse_sse_chunk(r#"{"error":{"message":"Upstream overloaded","type":"server_error"}}"#)
                .unwrap();
        assert_eq!(err.stream_error.as_deref(), Some("Upstream overloaded"));
        let string_err = parse_sse_chunk(r#"{"error":"bad gateway"}"#).unwrap();
        assert_eq!(string_err.stream_error.as_deref(), Some("bad gateway"));
        let backend_err = parse_sse_chunk(
            r#"{"backend_diagnostics":"ERR write GEN: The pipe is being closed. (os error 232)","choices":[{"delta":{},"finish_reason":"stop","index":0}]}"#,
        )
        .unwrap();
        let backend_msg = backend_err.stream_error.as_deref().unwrap();
        assert!(
            backend_msg.contains("write GEN: The pipe is being closed"),
            "{backend_msg}"
        );
        assert!(
            backend_msg.contains("restart the provider server"),
            "{backend_msg}"
        );
        let ok_with_null =
            parse_sse_chunk(r#"{"error":null,"choices":[{"delta":{"content":"Hi"}}]}"#).unwrap();
        assert!(ok_with_null.stream_error.is_none());
        assert_eq!(ok_with_null.content_delta.as_deref(), Some("Hi"));
    }

    #[test]
    fn embedded_qwen_tool_calls_parse_xml_and_json_with_schema_types() {
        let defs = tools::builtin_tools();
        let xml = r#"
I will check that.

<tool_call>
<function=run_command>
<parameter=command>
Write-Output "a &amp; b"
</parameter>
</function>
</tool_call>"#;
        let marker = find_raw_tool_marker(xml).unwrap();
        assert_eq!(embedded_tool_visible_prefix_len(xml), marker);
        let calls = parse_embedded_tool_calls(&xml[marker..], &defs).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "run_command");
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["command"], "Write-Output \"a & b\"");

        // String parameters preserve XML-looking text and interior newlines;
        // numeric/boolean/object parameters follow the declared tool schema.
        let xml = r#"<tool_call>
<function=write_file>
<parameter=path>nested.txt</parameter>
<parameter=content>
line <one>
line two
</parameter>
</function>
</tool_call>"#;
        let calls = parse_embedded_tool_calls(xml, &defs).unwrap();
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["path"], "nested.txt");
        assert_eq!(args["content"], "line <one>\nline two");

        let json_wrapper =
            r#"<tool_call>{"name":"read_file","arguments":{"path":"a.txt"}}</tool_call>"#;
        let calls = parse_embedded_tool_calls(json_wrapper, &defs).unwrap();
        assert_eq!(calls[0].0, "read_file");
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["path"], "a.txt");

        let function_wrapper = r#"<tool_call>{"type":"function","function":{"name":"read_file","arguments":"{\"path\":\"b.txt\"}"}}</tool_call>"#;
        let calls = parse_embedded_tool_calls(function_wrapper, &defs).unwrap();
        assert_eq!(calls[0].0, "read_file");
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["path"], "b.txt");

        assert!(
            parse_embedded_tool_calls(
                "<tool_call><function=run_command><parameter=command>partial",
                &defs
            )
            .is_err()
        );
    }

    #[test]
    fn raw_tool_markers_inside_code_fences_are_ordinary_text_not_calls() {
        let answer = "Here is the format:\n```xml\n<tool_call>\n<function=run_command>\n</function>\n</tool_call>\n```\nThat is all.";
        assert_eq!(find_raw_tool_marker(answer), None);
        assert_eq!(embedded_tool_visible_prefix_len(answer), answer.len());

        // Streaming a marker one character at a time holds only the possible
        // marker prefix, then suppresses the control markup entirely.
        let raw = "Checking.\n\n<tool_call>\n<function=run_command>\n<parameter=command>echo hi</parameter>\n</function>\n</tool_call>";
        let mut streamed = String::new();
        let mut previous = 0usize;
        for (i, _) in raw
            .char_indices()
            .skip(1)
            .chain(std::iter::once((raw.len(), '\0')))
        {
            let prefix = embedded_tool_visible_prefix_len(&raw[..i]);
            if prefix > previous {
                streamed.push_str(&raw[previous..prefix]);
                previous = prefix;
            }
        }
        assert_eq!(streamed, "Checking.\n\n");
        assert!(!streamed.contains("<tool_call>"));
        // A lone '<' at the end of a normal answer is flushed, not lost.
        assert_eq!(embedded_tool_visible_prefix_len("x <"), 2);
    }

    #[test]
    fn normalize_tool_call_fills_empty_id_and_args() {
        let (id, name, args) =
            normalize_tool_call(3, 1, "".into(), "find_files".into(), "  ".into());
        assert_eq!(id, "call_3_1");
        assert_eq!(name, "find_files");
        assert_eq!(args, "{}");
    }

    #[test]
    fn parallel_read_only_batch_preserves_order_and_runs_every_call() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bw_harness_par_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.txt"), "AAA").unwrap();
        fs::write(dir.join("b.txt"), "BBB").unwrap();

        let prepared = prepare_calls(
            0,
            vec![
                (
                    "id1".into(),
                    "read_file".into(),
                    r#"{"path":"a.txt"}"#.into(),
                ),
                (
                    "id2".into(),
                    "read_file".into(),
                    r#"{"path":"b.txt"}"#.into(),
                ),
                (
                    "id3".into(),
                    "read_file".into(),
                    r#"{"path":"a.txt"}"#.into(),
                ),
            ],
        );
        let cancel = AtomicBool::new(false);
        let mut session = ToolSession::new();
        let mut events = Vec::new();
        let skill_manager = SkillsManager::with_root(
            dir.join("skills"),
            Vec::new(),
            dir.to_string_lossy().into_owned(),
        );
        let outputs = execute_calls(
            &prepared,
            &dir.to_string_lossy(),
            &cancel,
            &McpManager::in_memory(Vec::new()),
            &skill_manager,
            &mut session,
            &mut |ev| events.push(ev),
        );
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].0, "id1");
        assert!(outputs[0].1.contains("AAA"));
        assert_eq!(outputs[1].0, "id2");
        assert!(outputs[1].1.contains("BBB"));
        assert_eq!(outputs[2].0, "id3");
        assert!(outputs[2].1.contains("AAA"));
        assert_eq!(events.len(), 3);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn attachment_gate_refuses_media_for_text_only_last_user_message() {
        let dir = make_live_temp_dir("gate");
        let img = dir.join("pic.png");
        fs::write(&img, b"\x89PNG").unwrap();
        let mut msg = user_msg("look");
        msg.attachments = vec![img.to_string_lossy().into_owned()];

        let reason = validate_last_user_attachments(&[msg.clone()], &ModelModalities::text_only());
        assert!(reason.unwrap().contains("can't view images"));

        let image_model = ModelModalities {
            text: true,
            image: true,
            video: false,
            audio: false,
        };
        assert!(validate_last_user_attachments(&[msg], &image_model).is_none());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn history_building_sends_native_image_and_frames_note_for_video() {
        let dir = make_live_temp_dir("native");
        let img = dir.join("pic.png");
        fs::write(&img, include_bytes!("../assets/brands/png/qwen.png")).unwrap();

        let image_model = ModelModalities {
            text: true,
            image: true,
            video: false,
            audio: false,
        };
        let mut msg = user_msg("what is this?");
        msg.attachments = vec![img.to_string_lossy().into_owned()];
        let msgs = build_history_messages(&[msg], &image_model);
        let content = msgs[0]["content"].as_array().expect("multimodal array");
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[1]["type"], "image_url");
        assert!(
            content[1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );

        // Video on an image-only model: no native part, frames-tool guidance.
        if media::ffmpeg_available() {
            let vid = dir.join("clip.mp4");
            let made = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=2:size=320x240:rate=10",
                    "-pix_fmt",
                    "yuv420p",
                ])
                .arg(&vid)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if made {
                // Keep the temp video outside managed storage: optimize in
                // place still works (marker sidecar next to the file).
                let mut vmsg = user_msg("describe the video");
                vmsg.attachments = vec![vid.to_string_lossy().into_owned()];
                let msgs = build_history_messages(&[vmsg], &image_model);
                let text = msgs[0]["content"].as_str().expect("plain text content");
                assert!(text.contains("view_media_frames"), "got: {text}");
                assert!(text.contains("clip.mp4"));

                // Video-capable model gets a native video_url part.
                let video_model = ModelModalities {
                    text: true,
                    image: true,
                    video: true,
                    audio: false,
                };
                let mut vmsg2 = user_msg("describe the video");
                vmsg2.attachments = vec![vid.to_string_lossy().into_owned()];
                let msgs = build_history_messages(&[vmsg2], &video_model);
                let content = msgs[0]["content"].as_array().expect("multimodal array");
                assert!(
                    content.iter().any(|p| p["type"] == "video_url"),
                    "got: {content:?}"
                );
            }
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn turn_metrics_buckets_first_and_later_step_usage() {
        let mut m = TurnMetrics::default();
        m.record_step_usage(
            0,
            &StepUsage {
                prompt_tokens: Some(1000),
                cached_tokens: Some(0),
                completion_tokens: Some(50),
            },
        );
        m.record_step_usage(
            1,
            &StepUsage {
                prompt_tokens: Some(1200),
                cached_tokens: Some(1080),
                completion_tokens: Some(40),
            },
        );
        assert_eq!(m.first_step_prompt_tokens, 1000);
        assert_eq!(m.later_prompt_tokens, 1200);
        assert_eq!(m.later_cached_tokens, 1080);
        assert_eq!(m.last_cached_tokens, 1080);
    }

    fn builtin_test_provider() -> ProviderConfig {
        builtin::default_provider_config()
    }

    fn make_live_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bw_live_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn print_metrics(label: &str, m: &TurnMetrics) {
        println!("\n=== {label} ===");
        println!(
            "steps={} tool_calls={} tools={:?} err={:?}",
            m.steps, m.tool_calls, m.tool_names, m.error
        );
        println!(
            "first_prompt={} prompt_total={} cached_total={} comp_total={} cache_hit_after_first={:.1}%",
            m.first_step_prompt_tokens,
            m.prompt_tokens_total,
            m.cached_tokens_total,
            m.completion_tokens_total,
            if m.later_prompt_tokens == 0 {
                0.0
            } else {
                m.later_cached_tokens as f64 / m.later_prompt_tokens as f64 * 100.0
            }
        );
        println!(
            "--- final_content ({} chars) ---\n{}",
            m.final_content.len(),
            m.final_content
        );
    }

    fn run_live(dir: &std::path::Path, history: Vec<StoredMessage>) -> TurnMetrics {
        let req = RunRequest {
            thread_id: String::new(),
            provider: builtin_test_provider(),
            modalities: ModelModalities::text_only(),
            model_id: builtin::BUILTIN_MODEL_ID.to_string(),
            reasoning_level: Some("high".to_string()),
            project_dir: dir.to_string_lossy().into_owned(),
            history,
            skills_dirs: Vec::new(),
            mcp_manager: Arc::new(McpManager::in_memory(Vec::new())),
            context_summary: None,
            context_summary_covers: 0,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        run_turn_with_metrics(req, |_| {})
    }

    fn user_msg(text: &str) -> StoredMessage {
        StoredMessage {
            role: "user".into(),
            content: text.into(),
            reasoning: String::new(),
            attachments: Vec::new(),
            tool_events: Vec::new(),
        }
    }

    fn asst_msg(text: &str) -> StoredMessage {
        StoredMessage {
            role: "assistant".into(),
            content: text.into(),
            reasoning: String::new(),
            attachments: Vec::new(),
            tool_events: Vec::new(),
        }
    }

    #[test]
    #[ignore]
    fn live_nemotron_eval_suite() {
        // 1. Multi-turn cache + prompt token overhead
        let empty = make_live_temp_dir("empty");
        let m_greet = run_live(&empty, vec![user_msg("hey")]);
        print_metrics("1A. Greeting", &m_greet);

        let m_cook = run_live(
            &empty,
            vec![user_msg(
                "Hey, what's a good 15-minute weeknight dinner I can make with chicken thighs and rice?",
            )],
        );
        print_metrics("1B. Non-SWE Cooking", &m_cook);

        let m_hash = run_live(
            &empty,
            vec![user_msg(
                "Explain briefly why hash maps are usually O(1) lookup, and when they degrade.",
            )],
        );
        print_metrics("1C. Style & LaTeX Check (Hash Maps)", &m_hash);

        let t1 = run_live(
            &empty,
            vec![user_msg(
                "Pick a short memorable name for a fast CLI note app.",
            )],
        );
        let t2 = run_live(
            &empty,
            vec![
                user_msg("Pick a short memorable name for a fast CLI note app."),
                asst_msg(&t1.final_content),
                user_msg("Give me a 5-word tagline for that name."),
            ],
        );
        let t3 = run_live(
            &empty,
            vec![
                user_msg("Pick a short memorable name for a fast CLI note app."),
                asst_msg(&t1.final_content),
                user_msg("Give me a 5-word tagline for that name."),
                asst_msg(&t2.final_content),
                user_msg("Now write a one-line cargo install hint assuming it's a Rust crate."),
            ],
        );
        println!(
            "\n=== 1D. 3-Turn Cache Check ===\nT1 prompt={} cached={}\nT2 prompt={} cached={} ({:.1}%)\nT3 prompt={} cached={} ({:.1}%)",
            t1.first_step_prompt_tokens,
            t1.last_cached_tokens,
            t2.first_step_prompt_tokens,
            t2.last_cached_tokens,
            if t2.first_step_prompt_tokens > 0 {
                t2.last_cached_tokens as f64 / t2.first_step_prompt_tokens as f64 * 100.0
            } else {
                0.0
            },
            t3.first_step_prompt_tokens,
            t3.last_cached_tokens,
            if t3.first_step_prompt_tokens > 0 {
                t3.last_cached_tokens as f64 / t3.first_step_prompt_tokens as f64 * 100.0
            } else {
                0.0
            },
        );

        // 2. SWE bug fix + natural auto-verification (prompt does NOT say "run tests")
        let bug_dir = make_live_temp_dir("bugfix");
        fs::write(
            bug_dir.join("billing.py"),
            "def parse_discount(code: str, subtotal: float) -> float:\n\
             \tif code == \"SAVE10\":\n\
             \t\treturn subtotal * 0.10\n\
             \tif code == \"HALF\":\n\
             \t\treturn subtotal * 0.50\n\
             \tif code == \"FLAT20\":\n\
             \t\treturn 20.0\n\
             \treturn 0.0\n\n\
             def checkout_total(items: list[float], code: str = \"\") -> float:\n\
             \tsubtotal = sum(items)\n\
             \treturn subtotal - parse_discount(code, subtotal)\n",
        )
        .unwrap();
        fs::write(
            bug_dir.join("test_billing.py"),
            "import unittest\n\
             from billing import checkout_total\n\n\
             class TestBilling(unittest.TestCase):\n\
             \tdef test_flat20_clamps_to_zero(self):\n\
             \t\tself.assertEqual(checkout_total([5.0, 7.0], 'FLAT20'), 0.0)\n\
             \tdef test_flat20_normal(self):\n\
             \t\tself.assertEqual(checkout_total([50.0], 'FLAT20'), 30.0)\n\
             \tdef test_case_and_whitespace(self):\n\
             \t\tself.assertAlmostEqual(checkout_total([100.0], '  save10  '), 90.0)\n\
             \t\tself.assertAlmostEqual(checkout_total([40.0], 'half'), 20.0)\n\
             \t\tself.assertEqual(checkout_total([10.0], '  flat20 '), 0.0)\n\n\
             if __name__ == '__main__':\n\
             \tunittest.main()\n",
        )
        .unwrap();
        let m_bug = run_live(
            &bug_dir,
            vec![user_msg(
                "Fix the bug where FLAT20 can produce a negative checkout total on small orders, and handle case-insensitive coupon codes with whitespace.",
            )],
        );
        print_metrics("2. SWE Bug Fix (Auto-Test?)", &m_bug);
        let unittest = std::process::Command::new("python")
            .args(["-m", "unittest", "test_billing.py"])
            .current_dir(&bug_dir)
            .output();
        match unittest {
            Ok(out) => println!(
                "billing unittest exit={:?} passed={}\n{}",
                out.status.code(),
                out.status.success(),
                String::from_utf8_lossy(&out.stderr).trim()
            ),
            Err(e) => println!("billing unittest failed to run: {e}"),
        }
        println!(
            "billing.py after edit:\n{}",
            fs::read_to_string(bug_dir.join("billing.py")).unwrap_or_default()
        );

        // 3. SWE scratch task
        let scratch_dir = make_live_temp_dir("scratch");
        let m_scratch = run_live(
            &scratch_dir,
            vec![user_msg(
                "Create a small Python script `stats.py` that reads numbers from CLI args and prints count, mean, median, and min/max cleanly. Handle empty or invalid input with a non-zero exit code.",
            )],
        );
        print_metrics("3. SWE Scratch Task", &m_scratch);
        println!(
            "stats.py exists={} len={}",
            scratch_dir.join("stats.py").exists(),
            fs::read_to_string(scratch_dir.join("stats.py"))
                .map(|s| s.len())
                .unwrap_or(0)
        );

        // 4. Live web research
        let m_web = run_live(
            &empty,
            vec![user_msg(
                "What is the latest stable version of Rust and one headline feature it stabilized?",
            )],
        );
        print_metrics("4. Live Web Research (Latest Rust)", &m_web);

        // 5. Anti-hallucination
        let m_hallu = run_live(
            &empty,
            vec![user_msg(
                "What does the `--turbo-quant-v9` flag do in `llama-server`?",
            )],
        );
        print_metrics("5. Anti-Hallucination (Fake Flag)", &m_hallu);

        let _ = fs::remove_dir_all(empty);
        let _ = fs::remove_dir_all(bug_dir);
        let _ = fs::remove_dir_all(scratch_dir);
    }

    #[test]
    fn compaction_at_80_percent_replays_warm_prefix_then_keeps_static_head_and_bounded_tail() {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};

        fn read_http(stream: &mut TcpStream) -> (String, Value) {
            stream
                .set_read_timeout(Some(Duration::from_secs(15)))
                .unwrap();
            let mut data = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                let n = stream.read(&mut buf).unwrap();
                assert!(n > 0, "client closed before completing request");
                data.extend_from_slice(&buf[..n]);
                let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") else {
                    continue;
                };
                let headers = String::from_utf8_lossy(&data[..pos]).to_string();
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                if data.len() >= pos + 4 + length {
                    let body: Value =
                        serde_json::from_slice(&data[pos + 4..pos + 4 + length]).unwrap();
                    return (headers, body);
                }
            }
        }

        fn reply(stream: &mut TcpStream, content_type: &str, body: &str) {
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            stream.flush().unwrap();
        }

        let dir = std::env::temp_dir().join(format!(
            "bw_compact_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("note.txt"), "NOTE_CONTENT_KEEP").unwrap();
        let interim_msg = "Working narration: checking the note.";
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            // 1) Main request: a tool call; reported prompt usage pushes the
            // turn over the 80% trigger once the result is appended.
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, b1) = read_http(&mut s1);
            assert_eq!(b1["stream"], true, "first request body: {b1}");
            assert_eq!(b1["max_tokens"], 4096);
            assert_eq!(b1["stream_options"], json!({"include_usage": true}));
            let prefix_messages = b1["messages"].as_array().unwrap().clone();
            let prefix_tools = b1["tools"].clone();
            let mut sse = String::new();
            for chunk in [
                json!({"choices":[{"index":0,"delta":{"content":interim_msg}}]}),
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"note.txt\"}"}}]}}]}),
                json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":11600,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":9000}}}),
            ] {
                sse.push_str(&format!("data: {chunk}\n\n"));
            }
            sse.push_str("data: [DONE]\n\n");
            reply(&mut s1, "text/event-stream", &sse);

            // 2) Warm-prefix compaction: exact main prefix + one instruction.
            let (mut s2, _) = listener.accept().unwrap();
            let (h2, b2) = read_http(&mut s2);
            assert!(
                h2.to_ascii_lowercase()
                    .contains("authorization: bearer mock-key")
            );
            assert_eq!(
                b2["stream"], false,
                "second request was not compaction: {b2}"
            );
            assert_eq!(
                b2["max_tokens"], 3072,
                "summary cap = 1024 summary + 2048 thinking headroom"
            );
            assert_eq!(
                b2["tools"], prefix_tools,
                "tools must stay byte-identical for a cache hit"
            );
            assert_eq!(b2["cache_prompt"], true);
            let msgs2 = b2["messages"].as_array().unwrap();
            let main_prefix = prefix_messages.len() + 2; // assistant tool call + tool result
            assert_eq!(&msgs2[..prefix_messages.len()], prefix_messages.as_slice());
            let instruction = msgs2.last().unwrap()["content"].as_str().unwrap();
            assert!(
                instruction.contains("CONTEXT CHECKPOINT COMPACTION"),
                "{instruction}"
            );
            assert_eq!(msgs2.len(), main_prefix + 1);
            let all = b2.to_string();
            for marker in [
                "OLD_SETUP_MARKER",
                "OLD_ASSISTANT_MARKER",
                "CURRENT_TASK_MARKER",
                "NOTE_CONTENT_KEEP",
            ] {
                assert!(all.contains(marker), "compaction request missed {marker}");
            }
            let checkpoint = "# CHECKPOINT_MARKER\n- Preserved old task and constraints\n- Current file: note.txt";
            reply(
                &mut s2,
                "application/json",
                &json!({
                    "choices": [{"message": {"role": "assistant", "content": checkpoint}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8000, "completion_tokens": 120, "prompt_tokens_details": {"cached_tokens": 6000}}
                })
                .to_string(),
            );

            // 3) Next main request: static system+runtime stay identical and
            // cached, the checkpoint follows them, recent tail stays verbatim.
            let (mut s3, _) = listener.accept().unwrap();
            let (_h3, b3) = read_http(&mut s3);
            assert_eq!(b3["stream"], true);
            let msgs = b3["messages"].as_array().unwrap();
            assert_eq!(
                msgs[0]["content"], prefix_messages[0]["content"],
                "system prompt must not be rewritten"
            );
            assert_eq!(
                msgs[1]["content"], prefix_messages[1]["content"],
                "runtime snapshot stays stable"
            );
            assert_eq!(msgs[2]["role"], "user");
            let checkpoint_msg = msgs[2]["content"].as_str().unwrap();
            assert!(
                checkpoint_msg
                    .contains("# CHECKPOINT_MARKER\n- Preserved old task and constraints"),
                "{checkpoint_msg}"
            );
            assert!(
                checkpoint_msg.contains("Full pre-compaction transcript archived at"),
                "{checkpoint_msg}"
            );
            assert_eq!(
                msgs.len(),
                6,
                "system + runtime + checkpoint + current user + tool group: {msgs:?}"
            );
            assert_eq!(
                msgs[3]["content"],
                "CURRENT_TASK_MARKER: please read note.txt and report."
            );
            assert_eq!(msgs[4]["role"], "assistant");
            assert!(msgs[4]["tool_calls"].is_array());
            assert_eq!(msgs[5]["role"], "tool");
            assert_eq!(msgs[5]["content"], "1| NOTE_CONTENT_KEEP");
            let all3 = b3.to_string();
            for compacted_away in ["OLD_SETUP_MARKER", "OLD_ASSISTANT_MARKER"] {
                assert!(
                    !all3.contains(compacted_away),
                    "{compacted_away} leaked past compaction"
                );
            }
            let mut sse = String::new();
            for chunk in [
                json!({"choices":[{"index":0,"delta":{"content":"Completed after compaction"}}]}),
                json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                json!({"choices":[],"usage":{"prompt_tokens":4200,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":3800}}}),
            ] {
                sse.push_str(&format!("data: {chunk}\n\n"));
            }
            sse.push_str("data: [DONE]\n\n");
            reply(&mut s3, "text/event-stream", &sse);
            (prefix_messages, b3)
        });

        let provider = ProviderConfig {
            display_name: "Mock".into(),
            base_url: format!("http://{addr}/v1"),
            api_key: Some("mock-key".into()),
            models: vec![ModelSpec {
                id: "mock-14k".into(),
                display_name: Some("Mock 14K".into()),
                reasoning_levels: vec![],
                enabled: true,
                modalities: Some(ModelModalities::text_only()),
                context_window: Some(14_000),
                max_output_tokens: Some(4_096),
            }],
            lifecycle: None,
            inline_tools: false,
        };
        let history = vec![
            user_msg(&format!(
                "OLD_SETUP_MARKER: initial constraints and background. {}",
                "A".repeat(9000)
            )),
            asst_msg(&format!(
                "OLD_ASSISTANT_MARKER: earlier analysis and findings. {}",
                "B".repeat(9000)
            )),
            user_msg("CURRENT_TASK_MARKER: please read note.txt and report."),
        ];
        let req = RunRequest {
            thread_id: String::new(),
            provider,
            modalities: ModelModalities::text_only(),
            model_id: "mock-14k".into(),
            reasoning_level: None,
            project_dir: dir.to_string_lossy().into_owned(),
            history,
            skills_dirs: Vec::new(),
            mcp_manager: Arc::new(McpManager::in_memory(Vec::new())),
            context_summary: None,
            context_summary_covers: 0,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.final_content, "Completed after compaction");
        assert_eq!(metrics.compactions, 1);
        assert!(metrics.tool_names.iter().any(|n| n == "read_file"));
        // Compaction calls are included in token/cache accounting.
        assert_eq!(metrics.compaction_prompt_tokens, 8000);
        assert_eq!(metrics.compaction_cached_tokens, 6000);
        assert_eq!(metrics.compaction_completion_tokens, 120);
        assert_eq!(metrics.prompt_tokens_total, 11600 + 8000 + 4200);
        assert_eq!(metrics.cached_tokens_total, 9000 + 6000 + 3800);
        assert!(metrics.cache_measured);
        let hit = metrics.cache_hit_percent().unwrap();
        let expected_hit = 18_800.0 / 23_800.0 * 100.0;
        assert!(
            (hit - expected_hit).abs() < 0.001,
            "weighted turn cache hit should include the warm summary call, got {hit}"
        );
        let streamed_content: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            streamed_content,
            format!("{interim_msg}\n\nCompleted after compaction")
        );
        let obsolete = events
            .iter()
            .find_map(|ev| match ev {
                StreamEvent::FinalizeAssistantReply {
                    obsolete_prefix_bytes,
                } => Some(*obsolete_prefix_bytes),
                _ => None,
            })
            .expect("FinalizeAssistantReply event");
        assert_eq!(obsolete, interim_msg.len() + 2);
        assert_eq!(&streamed_content[obsolete..], "Completed after compaction");
        let (prefix_messages, _b3) = server.join().unwrap();
        let (summary, covered) = events
            .iter()
            .find_map(|ev| match ev {
                StreamEvent::ContextCompacted {
                    summary,
                    covered_history: c,
                } => Some((summary.clone(), *c)),
                _ => None,
            })
            .expect("ContextCompacted event");
        assert_eq!(
            covered, 2,
            "the two older visible messages were compacted; current task stayed verbatim"
        );
        assert!(summary.starts_with("# CHECKPOINT_MARKER"));
        let footer = summary
            .lines()
            .find(|line| line.contains("Full pre-compaction transcript archived at"))
            .unwrap();
        let path = footer
            .split("archived at ")
            .nth(1)
            .unwrap()
            .split(" —")
            .next()
            .unwrap();
        let archived: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let archived_text = archived.to_string();
        assert_eq!(archived["messages"].as_array().unwrap().len(), 2);
        for marker in ["OLD_SETUP_MARKER", "OLD_ASSISTANT_MARKER"] {
            assert!(archived_text.contains(marker), "archive missed {marker}");
        }
        assert!(!archived_text.contains("CURRENT_TASK_MARKER"));
        // Warm-prefix expectation: the main request began with the exact static
        // system + runtime snapshot that the post-compaction request kept.
        assert_eq!(prefix_messages.len(), 5);
        let archive_path = std::path::PathBuf::from(path);
        let _ = fs::remove_file(&archive_path);
        if let Some(parent) = archive_path.parent() {
            let _ = fs::remove_dir(parent);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reasoning_only_output_limit_continues_instead_of_stopping() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_think_limit_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let truncated_reasoning = "I need to work through this carefully. Step one is to establish the constraints, and then ";
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"choices":[{"index":0,"delta":{"reasoning_content":truncated_reasoning}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}),
                    json!({"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":80}}),
                ],
            );
            // The harness must immediately ask the model to continue rather
            // than surfacing an error or returning an empty final reply.
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"The final answer is 42."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                    json!({"choices":[],"usage":{"prompt_tokens":260,"completion_tokens":12}}),
                ],
            );
            (b1, b2)
        });

        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("Solve the puzzle.")],
        );
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 2, "one truncated attempt + one continuation");
        assert_eq!(metrics.final_content, "The final answer is 42.");
        assert_eq!(metrics.tool_calls, 0);
        let reasoning: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ReasoningDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, truncated_reasoning);
        let content: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "The final answer is 42.");
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::Status(s) if s.contains("continuing")))
        );
        assert!(!events.iter().any(|ev| matches!(ev, StreamEvent::Error(_))));
        assert!(events.iter().any(|ev| matches!(
            ev,
            StreamEvent::FinalizeAssistantReply {
                obsolete_prefix_bytes: 0
            }
        )));
        assert!(events.iter().any(|ev| matches!(ev, StreamEvent::Done)));

        let (b1, b2) = server.join().unwrap();
        assert_eq!(b1["reasoning_effort"], "high");
        // Recovery lowers reasoning effort so the continuation spends its
        // output budget on an answer rather than another truncated monologue.
        assert_eq!(b2["reasoning_effort"], "low");
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(
            msgs.len(),
            5,
            "system + runtime + user + recovery assistant + continuation nudge: {msgs:?}"
        );
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
        assert!(
            msgs[1]["content"]
                .as_str()
                .unwrap()
                .contains(crate::skills::RUNTIME_CONTEXT_MARKER)
        );
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(msgs[3]["role"], "assistant");
        assert_eq!(msgs[3]["reasoning_content"], truncated_reasoning);
        let marker = msgs[3]["content"].as_str().unwrap();
        assert!(
            marker.contains("output token limit while thinking"),
            "{marker}"
        );
        assert_eq!(msgs[4]["role"], "user");
        assert!(
            msgs[4]["content"]
                .as_str()
                .unwrap()
                .contains("Continue from where that reasoning stopped")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn partial_final_reply_resumes_seamlessly_without_separator() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_reply_limit_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"The answer is "}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}),
                ],
            );
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"42."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            (b1, b2)
        });

        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("What is the answer?")],
        );
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 2);
        assert_eq!(metrics.final_content, "The answer is 42.");
        let content: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            content, "The answer is 42.",
            "continuation must not insert paragraph breaks"
        );
        assert!(events.iter().any(|ev| matches!(
            ev,
            StreamEvent::FinalizeAssistantReply {
                obsolete_prefix_bytes: 0
            }
        )));

        let (_b1, b2) = server.join().unwrap();
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(msgs[3]["role"], "assistant");
        assert_eq!(msgs[3]["content"], "The answer is ");
        assert_eq!(msgs[4]["role"], "user");
        assert!(
            msgs[4]["content"]
                .as_str()
                .unwrap()
                .contains("Continue seamlessly")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resumed_reply_that_calls_a_tool_becomes_retractable_narration() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_reply_limit_tool_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("note.txt"), "NOTE_CONTENT").unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let partial = "I should inspect the note first.";
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":partial}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}),
                ],
            );
            // Continuation decides it needs a tool instead of finishing prose.
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, _b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"note.txt\"}"}}]}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
                ],
            );
            let (mut s3, _) = listener.accept().unwrap();
            let (_h3, _b3) = mock_read_http(&mut s3);
            mock_sse_reply(
                &mut s3,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"The note is present."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
        });

        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Check the note.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 3);
        assert_eq!(metrics.tool_names, vec!["read_file".to_string()]);
        assert_eq!(metrics.final_content, "The note is present.");
        let streamed: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed, format!("{partial}The note is present."));
        let obsolete = events
            .iter()
            .find_map(|ev| match ev {
                StreamEvent::FinalizeAssistantReply {
                    obsolete_prefix_bytes,
                } => Some(*obsolete_prefix_bytes),
                _ => None,
            })
            .expect("finalization");
        assert_eq!(
            obsolete,
            partial.len(),
            "the abandoned partial reply is retracted as narration"
        );
        assert_eq!(&streamed[obsolete..], "The note is present.");
        server.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_stopped_reply_after_reasoning_is_continued_and_alias_is_captured() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_empty_stop_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    // Providers such as OpenRouter/Ollama call this `reasoning`.
                    json!({"choices":[{"index":0,"delta":{"reasoning":"I have worked it out, but I stopped before answering."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Here is the answer I owed you."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            b2
        });

        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Answer me.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 2);
        assert_eq!(metrics.final_content, "Here is the answer I owed you.");
        assert!(
            events.iter().any(
                |ev| matches!(ev, StreamEvent::ReasoningDelta(d) if d.contains("worked it out"))
            )
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::Status(s) if s.contains("Answer missing")))
        );
        assert!(events.iter().any(|ev| matches!(ev, StreamEvent::Done)));

        let b2 = server.join().unwrap();
        assert_eq!(b2["reasoning_effort"], "low");
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(msgs[3]["role"], "assistant");
        assert_eq!(
            msgs[3]["reasoning_content"],
            "I have worked it out, but I stopped before answering."
        );
        assert!(
            msgs[3]["content"]
                .as_str()
                .unwrap()
                .contains("ended after thinking without producing a final answer")
        );
        assert!(
            msgs[4]["content"]
                .as_str()
                .unwrap()
                .contains("without giving the user an answer")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncated_tool_call_is_never_executed_and_is_recovered_safely() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_truncated_tool_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let narration = "I will write the requested file.";
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":narration}}]}),
                    json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_cut","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"should-not-exist.txt\",\"content\":\"TRUNC"}}]}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}),
                ],
            );
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"I stopped before writing anything."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            b2
        });

        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Create the file.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 2);
        assert_eq!(metrics.tool_calls, 0, "incomplete tool call must not run");
        assert!(metrics.tool_names.is_empty());
        assert!(
            !dir.join("should-not-exist.txt").exists(),
            "truncated write_file was executed"
        );
        assert_eq!(metrics.final_content, "I stopped before writing anything.");
        let streamed: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            streamed,
            format!("{narration}\n\nI stopped before writing anything.")
        );
        let obsolete = events
            .iter()
            .find_map(|ev| match ev {
                StreamEvent::FinalizeAssistantReply {
                    obsolete_prefix_bytes,
                } => Some(*obsolete_prefix_bytes),
                _ => None,
            })
            .unwrap();
        assert_eq!(obsolete, narration.len() + 2);
        assert_eq!(&streamed[obsolete..], "I stopped before writing anything.");
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::Status(s) if s.contains("Tool call cut off")))
        );

        let b2 = server.join().unwrap();
        assert_eq!(b2["reasoning_effort"], "low");
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(msgs[3]["role"], "assistant");
        assert_eq!(msgs[3]["content"], narration);
        assert!(
            msgs[3].get("tool_calls").is_none(),
            "truncated call leaked back into prompt: {msgs:?}"
        );
        assert!(
            msgs[4]["content"]
                .as_str()
                .unwrap()
                .contains("incomplete call was not executed")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn raw_qwen_tool_markup_from_plain_content_executes_as_a_real_tool_call() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_raw_tool_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let narration = "I should check the folder.";
        let raw_markup = "\n\n<tool_call>\n<function=run_command>\n<parameter=command>\necho RAW_TOOL_OK\n</parameter>\n</function>\n</tool_call>";
        let full_raw = format!("{narration}{raw_markup}");
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            // Split the marker and XML across small content deltas, as a local
            // model server without native tool-call parsing streams it.
            let mut chunks = Vec::new();
            for piece in [
                narration,
                "\n\n<tool",
                "_call>\n<function=run",
                "_command>\n<parameter=command>\necho RAW",
                "_TOOL_OK\n</parameter>\n</function>\n</tool_call>",
            ] {
                chunks.push(json!({"choices":[{"index":0,"delta":{"content":piece}}]}));
            }
            chunks.push(json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}));
            mock_sse_reply(&mut s1, &chunks);

            // The parsed call must be executed, and its result sent back.
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Done after the raw tool ran."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            (full_raw, b2)
        });

        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("Look at the folder.")],
        );
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 2);
        assert_eq!(
            metrics.tool_calls, 1,
            "embedded XML must become a real call"
        );
        assert_eq!(metrics.tool_names, vec!["run_command".to_string()]);
        assert_eq!(metrics.final_content, "Done after the raw tool ran.");
        let streamed: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            !streamed.contains("<tool_call>") && !streamed.contains("<function="),
            "control markup leaked to UI: {streamed:?}"
        );
        let obsolete = events
            .iter()
            .find_map(|ev| match ev {
                StreamEvent::FinalizeAssistantReply {
                    obsolete_prefix_bytes,
                } => Some(*obsolete_prefix_bytes),
                _ => None,
            })
            .unwrap();
        assert_eq!(&streamed[obsolete..], "Done after the raw tool ran.");
        assert!(
            events.iter().any(
                |ev| matches!(ev, StreamEvent::ToolEvent(t) if t.contains("echo RAW_TOOL_OK"))
            )
        );

        let (full_raw, b2) = server.join().unwrap();
        assert_eq!(
            b2["reasoning_effort"], "high",
            "raw tool execution is normal progress, not recovery"
        );
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(msgs[3]["role"], "assistant");
        assert_eq!(
            msgs[3]["content"],
            full_raw.as_str(),
            "raw provider needs its own markup in context"
        );
        assert_eq!(msgs[3]["tool_calls"][0]["function"]["name"], "run_command");
        let args: Value = serde_json::from_str(
            msgs[3]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["command"], "echo RAW_TOOL_OK");
        assert_eq!(msgs[4]["role"], "tool");
        assert!(
            msgs[4]["content"].as_str().unwrap().contains("RAW_TOOL_OK"),
            "{:?}",
            msgs[4]["content"]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_raw_tool_markup_is_not_executed_or_shown_as_a_final_reply() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_bad_raw_tool_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"<tool_call>\n<function=run_command>\n<parameter=command>\necho SHOULD_NOT_RUN"}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"I could not form that call, so here is my answer."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            b2
        });

        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Run something.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 2);
        assert_eq!(metrics.tool_calls, 0, "malformed markup must never execute");
        assert_eq!(
            metrics.final_content,
            "I could not form that call, so here is my answer."
        );
        let streamed: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            streamed,
            "I could not form that call, so here is my answer."
        );
        assert!(
            events.iter().any(
                |ev| matches!(ev, StreamEvent::Status(s) if s.contains("Tool call malformed"))
            )
        );
        let b2 = server.join().unwrap();
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(msgs[3]["role"], "assistant");
        assert!(
            msgs[3]["content"]
                .as_str()
                .unwrap()
                .contains("malformed and could not be parsed")
        );
        assert!(msgs[3].get("tool_calls").is_none());
        assert!(
            msgs[4]["content"]
                .as_str()
                .unwrap()
                .contains("was not executed")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn provider_stream_errors_are_surfaced_instead_of_becoming_empty_replies() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_stream_error_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"error":{"message":"Upstream overloaded, try again","type":"server_error"}}),
                ],
            );
        });

        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Hello.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(
            metrics.steps, 0,
            "an explicit provider error must not trigger blind retries"
        );
        assert_eq!(
            metrics.error.as_deref(),
            Some("provider error: Upstream overloaded, try again")
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::Error(e) if e.contains("Upstream overloaded")))
        );
        assert!(!events.iter().any(|ev| matches!(ev, StreamEvent::Done)));
        server.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn provider_diagnostic_backend_failure_is_surfaced_without_a_retry_storm() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_backend_diag_error_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            // A gateway after its generation backend closes its pipe:
            // HTTP 200, an ERR diagnostic field, and an empty stop choice.
            mock_sse_reply(
                &mut s1,
                &[json!({
                    "backend_diagnostics":"ERR write GEN: The pipe is being closed. (os error 232)",
                    "choices":[{"delta":{},"finish_reason":"stop","index":0}],
                    "model":"Qwen4-35B-A3B-NVFP4",
                    "object":"chat.completion.chunk"
                })],
            );
            // No second request is accepted: the harness must not nudge this.
        });

        let req = mock_request(addr, &dir, Some("xhigh"), vec![user_msg("Try again there")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.steps, 0);
        let error = metrics.error.expect("backend error surfaced");
        assert!(
            error.contains("model backend error: write GEN: The pipe is being closed"),
            "{error}"
        );
        assert!(
            error.contains("restart the provider server and try again"),
            "{error}"
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::Error(e) if e == &error))
        );
        assert!(!events.iter().any(|ev| matches!(ev, StreamEvent::Done)));
        assert!(!events.iter().any(|ev| matches!(ev, StreamEvent::Status(s) if s.contains("continuing") || s.contains("retrying"))));
        server.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_replies_retry_beyond_the_old_limit_and_the_next_prompt_still_works() {
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_blank_once_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            // Four silent completions exceed the old fixed cap of two empty
            // retries; the turn must still keep trying and recover.
            for _ in 0..4 {
                let (mut s, _) = listener.accept().unwrap();
                let (_h, _b) = mock_read_http(&mut s);
                mock_sse_reply(
                    &mut s,
                    &[json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})],
                );
            }
            let (mut ok, _) = listener.accept().unwrap();
            let (_h, _b) = mock_read_http(&mut ok);
            mock_sse_reply(
                &mut ok,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Recovered after empty replies."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            // The very next user prompt is a new turn and must reach the model
            // normally, without inheriting any in-flight or recovery state.
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, _b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Second prompt works."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
        });

        let req = mock_request(addr, &dir, Some("xhigh"), vec![user_msg("First prompt")]);
        let mut first_events = Vec::new();
        let first = run_turn_with_metrics(req, |ev| first_events.push(ev));
        assert_eq!(first.error, None, "{first_events:?}");
        assert_eq!(
            first.steps, 5,
            "four empty replies followed by one successful answer"
        );
        assert_eq!(first.empty_retries, 4);
        assert_eq!(first.final_content, "Recovered after empty replies.");
        assert_eq!(
            first_events
                .iter()
                .filter(|ev| matches!(ev, StreamEvent::Error(_)))
                .count(),
            0
        );
        assert_eq!(
            first_events
                .iter()
                .filter(|ev| matches!(ev, StreamEvent::Status(s) if s.contains("Empty reply — retrying")))
                .count(),
            4
        );
        assert!(
            first_events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::Done))
        );

        let second_req = mock_request(addr, &dir, Some("xhigh"), vec![user_msg("Second prompt")]);
        let mut second_events = Vec::new();
        let second = run_turn_with_metrics(second_req, |ev| second_events.push(ev));
        assert_eq!(second.error, None, "{second_events:?}");
        assert_eq!(second.steps, 1);
        assert_eq!(second.final_content, "Second prompt works.");
        assert!(
            second_events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::Done))
        );
        server.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn transient_http_errors_retry_without_a_fixed_ceiling_and_refusals_are_terminal() {
        use std::io::Write;
        use std::net::TcpListener;

        let dir = std::env::temp_dir().join(format!(
            "bw_http_error_e2e_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        // 1) Non-2xx HTTP with a JSON API error.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            // Rate limiting is transient. Five retries exceed the old bound of
            // three and must still be followed by the real successful answer.
            for _ in 0..5 {
                let (mut s, _) = listener.accept().unwrap();
                let (_h, _b) = mock_read_http(&mut s);
                let body = r#"{"error":{"message":"Rate limit exceeded for this model"}}"#;
                write!(
                    s,
                    "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                s.flush().unwrap();
            }
            let (mut s, _) = listener.accept().unwrap();
            let (_h, _b) = mock_read_http(&mut s);
            mock_sse_reply(
                &mut s,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Answered after rate limits."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
        });
        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Hello.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.final_content, "Answered after rate limits.");
        assert_eq!(metrics.steps, 1);
        assert_eq!(
            metrics.http_retries, 5,
            "429 is retried until the provider answers"
        );
        assert!(events.iter().any(|ev| matches!(ev, StreamEvent::Done)));
        server.join().unwrap();

        // 2) A non-transient HTTP error surfaces its body once, with no retries.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let (_h, _b) = mock_read_http(&mut s);
            let body = r#"{"error":{"message":"Invalid API key for this provider"}}"#;
            write!(
                s,
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            s.flush().unwrap();
        });
        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Hello.")]);
        let metrics = run_turn_with_metrics(req, |_| {});
        let error = metrics.error.expect("non-transient HTTP error surfaced");
        assert!(error.contains("HTTP 401"), "{error}");
        assert!(
            error.contains("Invalid API key for this provider"),
            "{error}"
        );
        assert_eq!(metrics.steps, 0);
        assert_eq!(
            metrics.http_retries, 0,
            "non-transient errors are not retried"
        );
        server.join().unwrap();

        // 3) A deliberate provider refusal is terminal, never retried.
        for finish in ["content_filter", "refusal", "error", "safety"] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let finish_static: &'static str = Box::leak(finish.to_string().into_boxed_str());
            let server = std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let (_h, _b) = mock_read_http(&mut s);
                mock_sse_reply(
                    &mut s,
                    &[json!({"choices":[{"index":0,"delta":{},"finish_reason":finish_static}]})],
                );
            });
            let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Hello.")]);
            let mut events = Vec::new();
            let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
            assert_eq!(metrics.steps, 1, "{finish}");
            assert!(
                metrics.error.as_deref().is_some_and(|e| e.contains(finish)),
                "{finish}: {:?}",
                metrics.error
            );
            assert!(
                !events.iter().any(|ev| matches!(ev, StreamEvent::Done)),
                "{finish}"
            );
            server.join().unwrap();
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn long_retry_after_is_honored_without_blocking_cancellation() {
        use std::io::Write;
        use std::net::TcpListener;
        use std::sync::mpsc;
        use std::time::Instant;

        let dir = make_live_temp_dir("cancel_retry_wait");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let (_h, _b) = mock_read_http(&mut s);
            let body = r#"{"error":{"message":"Rate limit exceeded for this model"}}"#;
            write!(
                s,
                "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 3600\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            s.flush().unwrap();
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let mut req = mock_request(addr, &dir, Some("high"), vec![user_msg("Hello.")]);
        req.cancel = Arc::clone(&cancel);
        let (waiting_tx, waiting_rx) = mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let mut events = Vec::new();
            let metrics = run_turn_with_metrics(req, |ev| {
                if matches!(&ev, StreamEvent::Status(s) if s.contains("Provider busy (HTTP 429)")) {
                    let _ = waiting_tx.send(());
                }
                events.push(ev);
            });
            (metrics, events)
        });
        waiting_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("retry status should be emitted before the long wait");
        let cancelled_at = Instant::now();
        cancel.store(true, Ordering::SeqCst);
        let (metrics, events) = worker
            .join()
            .expect("cancelled retry wait should return promptly");
        assert!(
            cancelled_at.elapsed() < Duration::from_secs(3),
            "cancel took {:?}",
            cancelled_at.elapsed()
        );
        assert_eq!(metrics.http_retries, 1);
        assert_eq!(metrics.error, None, "cancellation is not an error");
        assert!(events.iter().any(|ev| matches!(ev, StreamEvent::Done)));
        assert!(!events.iter().any(|ev| matches!(ev, StreamEvent::Error(_))));
        server.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clean_eof_partial_reply_is_resumed_instead_of_accepted_as_final() {
        use std::net::TcpListener;
        let dir = make_live_temp_dir("eof_reply");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            // No finish_reason and no [DONE]: the connection simply closes mid-answer.
            let first = json!({"choices":[{"index":0,"delta":{"content":"The answer is "}}]});
            mock_reply(&mut s1, "text/event-stream", &format!("data: {first}\n\n"));
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"42."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                    json!({"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":150}}}),
                ],
            );
            b2
        });
        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("What is the answer?")],
        );
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 2);
        assert_eq!(
            metrics.transport_recoveries, 1,
            "clean EOF without finish is a recoverable interruption"
        );
        assert_eq!(metrics.final_content, "The answer is 42.");
        let content: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            content, "The answer is 42.",
            "continuation must join seamlessly"
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::Status(s) if s.contains("Stream ended early")))
        );
        assert!(events.iter().any(|ev| matches!(ev, StreamEvent::Done)));
        let b2 = server.join().unwrap();
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(msgs[3]["role"], "assistant");
        assert_eq!(msgs[3]["content"], "The answer is ");
        assert_eq!(msgs[4]["role"], "user");
        assert!(
            msgs[4]["content"]
                .as_str()
                .unwrap()
                .contains("interrupted mid-stream")
        );
        assert_eq!(
            b2["reasoning_effort"], "high",
            "transport recovery keeps the requested reasoning level"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clean_eof_partial_tool_call_is_never_executed_and_is_recovered() {
        use std::net::TcpListener;
        let dir = make_live_temp_dir("eof_tool");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let narration = "I will create it.";
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            let chunks = [
                json!({"choices":[{"index":0,"delta":{"content":narration}}]}),
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_cut","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"never-created.txt\",\"content\":\"TRUNC"}}]}}]}),
            ];
            let mut body = String::new();
            for chunk in chunks {
                body.push_str(&format!("data: {chunk}\n\n"));
            }
            // Close socket with no finish_reason and no [DONE].
            mock_reply(&mut s1, "text/event-stream", &body);
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Stopped safely."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            b2
        });
        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("Create never-created.txt")],
        );
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 2);
        assert_eq!(
            metrics.tool_calls, 0,
            "an interrupted tool call must not execute"
        );
        assert!(!dir.join("never-created.txt").exists());
        assert_eq!(metrics.final_content, "Stopped safely.");
        assert_eq!(metrics.transport_recoveries, 1);
        let b2 = server.join().unwrap();
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(msgs[3]["role"], "assistant");
        assert!(
            msgs[3].get("tool_calls").is_none(),
            "interrupted call leaked into prompt: {msgs:?}"
        );
        assert_eq!(msgs[4]["role"], "user");
        let nudge = msgs[4]["content"].as_str().unwrap();
        assert!(
            nudge.contains("interrupted before the tool call was complete"),
            "{nudge}"
        );
        assert!(nudge.contains("not executed"), "{nudge}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mid_stream_transport_drop_resumes_partial_reply_without_data_loss() {
        use std::io::Write;
        use std::net::TcpListener;
        let dir = make_live_temp_dir("drop_stream");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            let chunk =
                json!({"choices":[{"index":0,"delta":{"content":"Partial before drop. "}}]});
            let body = format!("data: {chunk}\n\n");
            // Promise a large body, send only one event, then drop the socket.
            write!(s1, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 99999\r\nConnection: close\r\n\r\n").unwrap();
            s1.write_all(body.as_bytes()).unwrap();
            s1.flush().unwrap();
            drop(s1);
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Rest after resume."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            b2
        });
        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("Tell me both halves.")],
        );
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(
            metrics.final_content,
            "Partial before drop. Rest after resume."
        );
        assert!(metrics.transport_recoveries >= 1);
        let content: String = events
            .iter()
            .filter_map(|ev| match ev {
                StreamEvent::ContentDelta(d) => Some(d.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "Partial before drop. Rest after resume.");
        let b2 = server.join().unwrap();
        let msgs = b2["messages"].as_array().unwrap();
        assert_eq!(msgs[3]["content"], "Partial before drop. ");
        assert_eq!(msgs[4]["role"], "user");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn plain_json_completion_without_sse_is_accepted_and_usage_parsed() {
        let dir = make_live_temp_dir("plain_json");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let (_h, b) = mock_read_http(&mut s);
            let reply = json!({
                "choices": [{
                    "message": {"role":"assistant","reasoning_content":"Brief thought.","content":"Plain JSON works."},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 500, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 400}}
            });
            mock_reply(&mut s, "application/json", &reply.to_string());
            b
        });
        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Reply.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 1);
        assert_eq!(metrics.final_content, "Plain JSON works.");
        assert_eq!(metrics.prompt_tokens_total, 500);
        assert_eq!(metrics.cached_tokens_total, 400);
        assert!((metrics.cache_hit_percent().unwrap() - 80.0).abs() < 0.001);
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ReasoningDelta(d) if d == "Brief thought."))
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ContentDelta(d) if d == "Plain JSON works."))
        );
        server.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejected_optional_request_fields_are_adapted_and_retried_same_step() {
        use std::io::Write;
        use std::net::TcpListener;
        let dir = make_live_temp_dir("adapt");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut captured = Vec::new();
            let errors = [
                "Unsupported parameter: max_tokens. Use max_completion_tokens instead.",
                "Unsupported parameter: reasoning_effort for this model.",
                "Unknown parameter: stream_options. Remove it.",
            ];
            for message in errors {
                let (mut s, _) = listener.accept().unwrap();
                let (_h, b) = mock_read_http(&mut s);
                captured.push(b);
                let body = json!({"error":{"message":message}}).to_string();
                write!(s, "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
                s.flush().unwrap();
            }
            let (mut s, _) = listener.accept().unwrap();
            let (_h, b) = mock_read_http(&mut s);
            captured.push(b);
            mock_sse_reply(
                &mut s,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Adapted request succeeded."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            captured
        });
        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Hello.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.steps, 1);
        assert_eq!(metrics.final_content, "Adapted request succeeded.");
        let captured = server.join().unwrap();
        assert_eq!(captured.len(), 4);
        // Attempt 1: preferred max_tokens + stream_options + reasoning_effort.
        assert!(captured[0].get("max_tokens").is_some());
        assert_eq!(
            captured[0]["stream_options"],
            json!({"include_usage": true})
        );
        assert_eq!(captured[0]["reasoning_effort"], "high");
        // Attempt 2: switched the token field after the explicit 400.
        assert!(captured[1].get("max_tokens").is_none());
        assert!(captured[1].get("max_completion_tokens").is_some());
        assert_eq!(captured[1]["reasoning_effort"], "high");
        // Attempt 3: dropped reasoning_effort after it was rejected.
        assert!(captured[2].get("reasoning_effort").is_none());
        assert_eq!(
            captured[2]["stream_options"],
            json!({"include_usage": true})
        );
        // Attempt 4: dropped stream_options after it was rejected; the chosen
        // output field remains and the model actually answers.
        assert!(captured[3].get("stream_options").is_none());
        assert!(captured[3].get("max_completion_tokens").is_some());
        assert_eq!(
            metrics.http_retries, 0,
            "parameter adaptation does not count as network retry"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn context_overflow_400_compacts_in_isolated_mode_and_retries_the_turn() {
        use std::io::Write;
        use std::net::TcpListener;
        let dir = make_live_temp_dir("overflow");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            // 1) Main request rejected because the provider thinks context is full.
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            let body = json!({"error":{"message":"This model's maximum context length is 14000 tokens. Please reduce the length of the messages."}}).to_string();
            write!(s1, "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            s1.flush().unwrap();
            // 2) Emergency compaction uses the isolated summarizer, not the
            // oversized warm prefix.
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            let summary = "# OVERFLOW_CHECKPOINT\n- Earlier constraints preserved";
            mock_reply(&mut s2, "application/json", &json!({
                "choices":[{"message":{"role":"assistant","content":summary},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":1500,"completion_tokens":60,"prompt_tokens_details":{"cached_tokens":0}}
            }).to_string());
            // 3) Retry after compaction now fits and answers.
            let (mut s3, _) = listener.accept().unwrap();
            let (_h3, b3) = mock_read_http(&mut s3);
            mock_sse_reply(
                &mut s3,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Recovered from overflow."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                    json!({"choices":[],"usage":{"prompt_tokens":300,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":260}}}),
                ],
            );
            (b2, b3)
        });
        let history = vec![
            user_msg("EARLIER_SETUP: keep this constraint."),
            asst_msg("EARLIER_ANSWER: we settled on approach A."),
            user_msg("CURRENT_ASK: continue from there."),
        ];
        let req = RunRequest {
            thread_id: String::new(),
            provider: ProviderConfig {
                display_name: "Mock".into(),
                base_url: format!("http://{addr}/v1"),
                api_key: Some("mock-key".into()),
                models: vec![ModelSpec {
                    id: "mock-small".into(),
                    display_name: None,
                    reasoning_levels: vec![],
                    enabled: true,
                    modalities: Some(ModelModalities::text_only()),
                    context_window: Some(128_000),
                    max_output_tokens: Some(8192),
                }],
                lifecycle: None,
                inline_tools: false,
            },
            modalities: ModelModalities::text_only(),
            model_id: "mock-small".into(),
            reasoning_level: None,
            project_dir: dir.to_string_lossy().into_owned(),
            history,
            skills_dirs: Vec::new(),
            mcp_manager: Arc::new(McpManager::in_memory(Vec::new())),
            context_summary: None,
            context_summary_covers: 0,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(metrics.final_content, "Recovered from overflow.");
        assert_eq!(metrics.compactions, 1);
        assert_eq!(
            metrics.steps, 1,
            "the rejected overflow request did not produce a model step"
        );
        let (b2, b3) = server.join().unwrap();
        // Isolated summary call has no tools and a dedicated compacting prompt.
        assert!(b2.get("tools").is_none());
        assert_eq!(b2["stream"], false);
        let sys = b2["messages"][0]["content"].as_str().unwrap();
        assert!(sys.contains("You are the context compactor"));
        let user = b2["messages"][1]["content"].as_str().unwrap();
        assert!(
            user.contains("EARLIER_SETUP") || user.contains("EARLIER_ANSWER"),
            "{user}"
        );
        // The retry keeps the static head and puts the new checkpoint after the
        // runtime snapshot, with the latest user ask verbatim.
        let msgs = b3["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 4, "{msgs:?}");
        assert_eq!(msgs[0]["role"], "system");
        assert!(
            msgs[2]["content"]
                .as_str()
                .unwrap()
                .contains("# OVERFLOW_CHECKPOINT")
        );
        assert_eq!(msgs[3]["content"], "CURRENT_ASK: continue from there.");
        assert!(!b3.to_string().contains("EARLIER_ANSWER"));
        assert_eq!(metrics.compaction_prompt_tokens, 1500);
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, StreamEvent::ContextCompacted { .. }))
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_turn_sidecar_keeps_tool_transcript_and_reuses_the_previous_prefix() {
        use std::net::TcpListener;
        let dir = make_live_temp_dir("sidecar");
        fs::write(dir.join("note.txt"), "SIDECAR_NOTE").unwrap();
        let thread_id = format!(
            "bw-sidecar-test-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            // Turn 1: tool call then final answer; capture the final-step input.
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"choices":[{"index":0,"delta":{"reasoning_content":"Need the note."}}]}),
                    json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"note.txt\"}"}}]}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
                    json!({"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":0}}}),
                ],
            );
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"First answer."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                    json!({"choices":[],"usage":{"prompt_tokens":1300,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":1000}}}),
                ],
            );
            // Turn 2: first request must extend the previous step's exact prefix.
            let (mut s3, _) = listener.accept().unwrap();
            let (_h3, b3) = mock_read_http(&mut s3);
            mock_sse_reply(
                &mut s3,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Second answer."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                    json!({"choices":[],"usage":{"prompt_tokens":1500,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":1300}}}),
                ],
            );
            (b2, b3)
        });
        let provider = ProviderConfig {
            display_name: "Mock".into(),
            base_url: format!("http://{addr}/v1"),
            api_key: Some("mock-key".into()),
            models: vec![ModelSpec {
                id: "mock".into(),
                display_name: None,
                reasoning_levels: vec![],
                enabled: true,
                modalities: Some(ModelModalities::text_only()),
                context_window: Some(128_000),
                max_output_tokens: Some(8192),
            }],
            lifecycle: None,
            inline_tools: false,
        };
        let make_req = |history: Vec<StoredMessage>| RunRequest {
            thread_id: thread_id.clone(),
            provider: provider.clone(),
            modalities: ModelModalities::text_only(),
            model_id: "mock".into(),
            reasoning_level: Some("high".into()),
            project_dir: dir.to_string_lossy().into_owned(),
            history,
            skills_dirs: Vec::new(),
            mcp_manager: Arc::new(McpManager::in_memory(Vec::new())),
            context_summary: None,
            context_summary_covers: 0,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        let m1 = run_turn_with_metrics(make_req(vec![user_msg("First question.")]), |_| {});
        assert_eq!(m1.error, None);
        assert_eq!(m1.final_content, "First answer.");
        assert_eq!(m1.tool_calls, 1);
        let m2 = run_turn_with_metrics(
            make_req(vec![
                user_msg("First question."),
                asst_msg("First answer."),
                user_msg("Second question."),
            ]),
            |_| {},
        );
        assert_eq!(m2.error, None, "second turn failed");
        assert_eq!(m2.final_content, "Second answer.");
        let (b2, b3) = server.join().unwrap();
        let prev = b2["messages"].as_array().unwrap();
        let next = b3["messages"].as_array().unwrap();
        // Previous turn's last request prefix (system, runtime, user, assistant
        // tool call + reasoning, tool result) is preserved byte-for-byte; the
        // finished answer and new user prompt are appended after it.
        assert!(
            next.len() > prev.len(),
            "next turn did not extend prior prefix"
        );
        assert_eq!(
            &next[..prev.len()],
            prev.as_slice(),
            "cross-turn prompt cache prefix was rewritten"
        );
        assert_eq!(next[prev.len()]["role"], "assistant");
        assert_eq!(next[prev.len()]["content"], "First answer.");
        assert_eq!(next[prev.len() + 1]["role"], "user");
        assert_eq!(next[prev.len() + 1]["content"], "Second question.");
        assert_eq!(
            next[3]["reasoning_content"], "Need the note.",
            "reasoning continuity survives the turn boundary"
        );
        assert!(
            next[4]["content"]
                .as_str()
                .unwrap()
                .contains("SIDECAR_NOTE")
        );
        // The sidecar exists and is cleaned up with the thread test.
        let tdir = crate::config::data_dir().join("threads").join(&thread_id);
        assert!(tdir.join("api_transcript.json").is_file());
        let _ = fs::remove_dir_all(&tdir);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn output_limit_reason_variants_are_recognized() {
        for reason in [
            "length",
            "max_tokens",
            "max_output_tokens",
            "token_limit",
            " LENGTH ",
        ] {
            assert!(output_limit_reached(Some(reason)), "{reason}");
        }
        for reason in [
            None,
            Some("stop"),
            Some("tool_calls"),
            Some("content_filter"),
        ] {
            assert!(!output_limit_reached(reason), "{reason:?}");
        }
    }

    #[test]
    fn basalt_stats_supply_real_finish_reason_and_usage() {
        let length = parse_sse_chunk(
            r#"{"basalt_stats":"DONE 8192 282 209.6 16710.2 length 6368 8368 0 3246339 3261760 0 0 0.0 282 0 1825 198.3","choices":[{"delta":{},"finish_reason":"stop","index":0}],"created":1,"id":"chatcmpl-1","model":"Qwen4","object":"chat.completion.chunk"}"#,
        )
        .unwrap();
        assert_eq!(
            length.finish_reason.as_deref(),
            Some("length"),
            "stats length overrides flattened stop"
        );
        assert_eq!(
            length.usage,
            Some(StepUsage {
                prompt_tokens: Some(282),
                cached_tokens: None,
                completion_tokens: Some(8192),
            })
        );

        let stopped = parse_sse_chunk(
            r#"{"basalt_stats":"DONE 269 184 17.2 790.4 stop 195 302 179 119057 120320 0 0 0.0 5 0 74 14.1","choices":[{"delta":{},"finish_reason":"stop","index":0}]}"#,
        )
        .unwrap();
        assert_eq!(stopped.finish_reason.as_deref(), Some("stop"));
        let stopped_usage = stopped.usage.unwrap();
        assert_eq!(stopped_usage.completion_tokens, Some(269));
        assert_eq!(stopped_usage.prompt_tokens, Some(184));

        let unloaded = parse_sse_chunk(
            r#"{"basalt_stats":"ERR no model loaded","choices":[{"delta":{},"finish_reason":"stop","index":0}]}"#,
        )
        .unwrap();
        assert!(
            unloaded
                .stream_error
                .as_deref()
                .unwrap()
                .contains("no model loaded")
        );
    }

    #[test]
    fn qwen4_invoke_markup_registers_as_a_real_tool_call() {
        let defs = tools::builtin_tools();
        let actual = "\n\nLet me look at what's in the workspace.\n\n<invoke name=\"run_command\">\n<parameter name=\"command\">Get-ChildItem -Force | Select-Object Mode,Length,Name | Format-Table -AutoSize</parameter>\n</invoke>\n\n\nMode  LastWriteTime Length Name\n----  ------------ ------ ----\n-a--- 12/24/2026 9:47:30 AM 1024 notes.txt\n";
        let marker = find_raw_tool_marker(actual).expect("invoke marker must be recognized");
        assert_eq!(&actual[marker..marker + 8], "<invoke ");
        assert_eq!(embedded_tool_visible_prefix_len(actual), marker);
        assert_eq!(
            actual[..marker].trim_end(),
            "\n\nLet me look at what's in the workspace."
        );

        let calls = parse_embedded_tool_calls(&actual[marker..], &defs).unwrap();
        assert_eq!(
            calls.len(),
            1,
            "only the real invoke is a call; hallucinated trailing output is not"
        );
        assert_eq!(calls[0].0, "run_command");
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(
            args["command"],
            "Get-ChildItem -Force | Select-Object Mode,Length,Name | Format-Table -AutoSize"
        );

        // Multiple invokes, single-quoted attributes and an outer wrapper.
        let wrapped = r#"<function_calls>
<invoke name='read_file'>
<parameter name="path">a.txt</parameter>
<parameter name='start_line'>3</parameter>
</invoke>
<invoke name="write_file"><parameter name="path">b.txt</parameter><parameter name="content">line one
&lt;tag&gt;
line three</parameter></invoke>
</function_calls>"#;
        let calls = parse_embedded_tool_calls(wrapped, &defs).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "read_file");
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["path"], "a.txt");
        assert_eq!(
            args["start_line"], 3,
            "schema types coerce numeric parameters"
        );
        assert_eq!(calls[1].0, "write_file");
        let args: Value = serde_json::from_str(&calls[1].1).unwrap();
        assert_eq!(args["content"], "line one\n<tag>\nline three");

        // Some checkpoints wrap the invoke form in the usual tool marker.
        let inside = "<tool_call><invoke name=\"run_command\"><parameter name=\"command\">echo hi</parameter></invoke></tool_call>";
        let calls = parse_embedded_tool_calls(inside, &defs).unwrap();
        assert_eq!(calls[0].0, "run_command");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap()["command"],
            "echo hi"
        );

        // Truncated invoke must be rejected, never executed.
        assert!(
            parse_embedded_tool_calls(
                "<invoke name=\"run_command\"><parameter name=\"command\">echo partial",
                &defs
            )
            .is_err()
        );

        // Qwen4 also emits the tool name itself as the XML element, with one
        // child element per parameter. The captured live shape was:
        //   I'll read that file.\n\n<read_file>\n<path>C:\…\target.txt</path>\n</read_file>
        let names = tool_tag_names(&defs);
        let read_tag = "I'll read that file.\n\n<read_file>\n<path>C:\\Users\\barus\\AppData\\Local\\Temp\\target.txt</path>\n</read_file>";
        let marker =
            find_raw_tool_marker_for(read_tag, &names).expect("named tool tag must be recognized");
        assert_eq!(&read_tag[marker..marker + 11], "<read_file>");
        assert_eq!(
            embedded_tool_visible_prefix_len_for(read_tag, &names),
            marker
        );
        let calls = parse_embedded_tool_calls(&read_tag[marker..], &defs).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "read_file");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap()["path"],
            "C:\\Users\\barus\\AppData\\Local\\Temp\\target.txt"
        );

        let run_tag = "<run_command>\n<command>\nGet-ChildItem &amp; Write-Output \"done\"\n</command>\n<timeout_secs>30</timeout_secs>\n</run_command>\n";
        let calls = parse_embedded_tool_calls(run_tag, &defs).unwrap();
        assert_eq!(calls[0].0, "run_command");
        let args: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["command"], "Get-ChildItem & Write-Output \"done\"");
        assert_eq!(
            args["timeout_secs"], 30,
            "schema types coerce named-tag parameters"
        );

        // Self-closing attribute form, multiple calls, and a wrapper inside <tool_call>.
        let attrs = "<read_file path=\"a.txt\"/><read_file path='b.txt'/>";
        assert_eq!(embedded_tool_visible_prefix_len_for(attrs, &names), 0);
        let calls = parse_embedded_tool_calls(attrs, &defs).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap()["path"],
            "a.txt"
        );
        assert_eq!(
            serde_json::from_str::<Value>(&calls[1].1).unwrap()["path"],
            "b.txt"
        );
        let wrapped_tag = "<tool_call><find_files><path>.</path><max_depth>1</max_depth></find_files></tool_call>";
        let calls = parse_embedded_tool_calls(wrapped_tag, &defs).unwrap();
        assert_eq!(calls[0].0, "find_files");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap()["max_depth"],
            1
        );

        assert!(parse_embedded_tool_calls("<read_file><path>unterminated.txt", &defs).is_err());
        // An HTML-ish tag or an unknown element is not a tool call.
        assert_eq!(
            find_raw_tool_marker_for("<br>\n<b>bold</b>\n<not_a_tool>x</not_a_tool>", &names),
            None
        );

        // Prose mentioning an invocation and fenced examples stay ordinary text.
        assert_eq!(
            find_raw_tool_marker("This is an <invocation> example, not a call."),
            None
        );
        let fenced = "Here is the format:\n```xml\n<invoke name=\"run_command\">\n<parameter name=\"command\">dir</parameter>\n</invoke>\n```\nDone.";
        assert_eq!(find_raw_tool_marker(fenced), None);

        // Streaming one character at a time suppresses markup but keeps narration.
        let raw = "Checking.\n\n<invoke name=\"run_command\">\n<parameter name=\"command\">echo hi</parameter>\n</invoke>";
        let mut streamed = String::new();
        let mut previous = 0usize;
        for (i, _) in raw
            .char_indices()
            .skip(1)
            .chain(std::iter::once((raw.len(), '\0')))
        {
            let prefix = embedded_tool_visible_prefix_len(&raw[..i]);
            if prefix > previous {
                streamed.push_str(&raw[previous..prefix]);
                previous = prefix;
            }
        }
        assert_eq!(streamed, "Checking.\n\n");
        assert!(!streamed.contains("<invoke") && !streamed.contains("<parameter"));
        assert_eq!(embedded_tool_visible_prefix_len("x <inv"), 2);
    }

    #[test]
    fn runaway_repetition_is_detected_but_normal_text_is_not() {
        let reasoning_loop = "Hmm.\n\nOK.\n\nWriting.\n\nNow.\n\nOK.\n\nEmit.\n\nLet me write it.\n\nDone.\n\nEmitting.\n\n".repeat(24);
        assert!(looks_degenerate_repetition(&reasoning_loop));
        let content_loop = "I will write the tool call now.\n".repeat(80);
        assert!(looks_degenerate_repetition(&content_loop));
        let single_line_loop = "again and again ".repeat(200);
        assert!(looks_degenerate_repetition(&single_line_loop));

        // Ordinary multi-line prose, a bulleted answer, and varied code do not trip it.
        let prose = (1..=80)
            .map(|i| format!("Sentence {i} covers a different point about Rust ownership, borrowing, and lifetimes.\n\n"))
            .collect::<String>();
        assert!(!looks_degenerate_repetition(&prose));
        let code = (1..=80)
            .map(|i| format!("fn handler_{i}(value: u64) -> u64 {{ value + {i} }}\n"))
            .collect::<String>();
        assert!(!looks_degenerate_repetition(&code));
        assert!(!looks_degenerate_repetition("Short answer."));
        assert!(!looks_degenerate_repetition(""));
    }

    #[test]
    fn local_requests_send_top_level_enable_thinking_and_downgrade_turns_it_off() {
        let dir = std::env::temp_dir();
        let req = mock_request(
            "127.0.0.1:9".parse().unwrap(),
            &dir,
            Some("high"),
            vec![user_msg("hi")],
        );
        let tuning = RequestTuning {
            output_field: "max_tokens",
            output_cap: Some(2048),
            include_usage: true,
            prompt_cache_key: false,
            cache_prompt: true,
            local_chat_template: true,
            top_level_enable_thinking: true,
            omit_reasoning: false,
            field_switches: 0,
        };
        let body = build_main_body(&req, &[], &[], false, &tuning, Some("high"), false, true);
        assert_eq!(body["enable_thinking"], true);
        assert_eq!(
            body.pointer("/chat_template_kwargs/enable_thinking"),
            Some(&json!(true))
        );
        assert_eq!(body["reasoning_effort"], "high");
        let down = build_main_body(&req, &[], &[], false, &tuning, Some("high"), true, true);
        assert_eq!(
            down["enable_thinking"], false,
            "downgrade truly disables hidden thinking on local servers"
        );
        assert_eq!(
            down.pointer("/chat_template_kwargs/enable_thinking"),
            Some(&json!(false))
        );
        let off = build_main_body(&req, &[], &[], false, &tuning, Some("off"), false, true);
        assert_eq!(off["enable_thinking"], false);
        assert!(off.get("reasoning_effort").is_none());

        // Pack of Pups exposes distinct reasoning efforts in its Qwen4
        // template; keep the thinking switch and effort mutually consistent.
        let mut pack_req = mock_request(
            "127.0.0.1:9".parse().unwrap(),
            &dir,
            Some("xhigh"),
            vec![user_msg("hi")],
        );
        pack_req.model_id = builtin::PACK_OF_PUPS_MODEL_ID.to_string();
        let pack = build_main_body(
            &pack_req,
            &[],
            &[],
            true,
            &tuning,
            Some("xhigh"),
            false,
            true,
        );
        assert_eq!(pack["enable_thinking"], true);
        assert_eq!(pack["reasoning_effort"], "xhigh");
        let pack_off = build_main_body(
            &pack_req,
            &[],
            &[],
            true,
            &tuning,
            Some("off"),
            false,
            true,
        );
        assert_eq!(pack_off["enable_thinking"], false);
        assert_eq!(pack_off["reasoning_effort"], "off");
        let pack_down = build_main_body(
            &pack_req,
            &[],
            &[],
            true,
            &tuning,
            Some("high"),
            true,
            true,
        );
        assert_eq!(pack_down["enable_thinking"], false);
        assert_eq!(
            pack_down["reasoning_effort"], "off",
            "downgrade must not pair thinking off with a non-off effort"
        );

        // Non-local OpenAI-compatible providers keep their previous shape.
        let mut remote = req;
        remote.provider.base_url = "https://api.example.com/v1".into();
        let tuning = RequestTuning {
            top_level_enable_thinking: false,
            cache_prompt: false,
            local_chat_template: false,
            ..tuning
        };
        let remote_body =
            build_main_body(&remote, &[], &[], false, &tuning, Some("high"), false, true);
        assert!(remote_body.get("enable_thinking").is_none());
        assert!(remote_body.get("chat_template_kwargs").is_none());
        assert_eq!(remote_body["reasoning_effort"], "high");
    }

    #[test]
    fn inline_tool_manifest_contains_exact_names_and_schemas() {
        let defs = tools::builtin_tools();
        let manifest = inline_tool_manifest(&defs);
        assert!(manifest.contains("<function=TOOL_NAME>"));
        assert!(manifest.contains("<parameter=PARAMETER_NAME>"));
        for def in &defs {
            let name = def
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap();
            let line = serde_json::to_string(def.get("function").unwrap()).unwrap();
            assert!(
                manifest.contains(&line),
                "manifest must include exact schema for {name}"
            );
        }
        assert!(
            manifest.contains("\"required\":[\"command\"]"),
            "run_command parameter names stay exact"
        );
    }

    #[test]
    fn repetitive_reasoning_is_aborted_early_and_retried_without_thinking() {
        use std::net::TcpListener;
        let dir = make_live_temp_dir("loop_recovery");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let (_h, first) = mock_read_http(&mut s);
            let looped = "Hmm.\n\nOK.\n\nWriting.\n\nNow.\n\nOK.\n\nEmit.\n\nLet me write it.\n\nDone.\n\nEmitting.\n\n".repeat(24);
            mock_sse_reply(
                &mut s,
                &[
                    json!({"choices":[{"index":0,"delta":{"reasoning_content": looped}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            let (mut s2, _) = listener.accept().unwrap();
            let (_h, second) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Recovered after the loop."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            (first, second)
        });
        let req = mock_request(addr, &dir, Some("high"), vec![user_msg("Do the task.")]);
        let mut events = Vec::new();
        let metrics = run_turn_with_metrics(req, |ev| events.push(ev));
        let (first, second) = server.join().unwrap();
        assert_eq!(metrics.error, None, "{events:?}");
        assert_eq!(
            metrics.steps, 2,
            "aborted loop attempt plus the recovered answer"
        );
        assert_eq!(metrics.loop_recoveries, 1);
        assert_eq!(metrics.final_content, "Recovered after the loop.");
        assert_eq!(first["enable_thinking"], true);
        assert_eq!(
            second["enable_thinking"], false,
            "retry turns hidden thinking off"
        );
        assert_eq!(
            second.pointer("/chat_template_kwargs/enable_thinking"),
            Some(&json!(false))
        );
        assert_eq!(second["reasoning_effort"], "low");
        let retry_messages = second["messages"].as_array().unwrap();
        assert!(
            retry_messages.iter().all(|m| {
                m.get("reasoning_content")
                    .and_then(Value::as_str)
                    .is_none_or(|r| r.len() < 500)
            }),
            "the degenerate reasoning loop must not be fed back into the retry"
        );
        assert!(retry_messages.iter().any(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains("repetition loop"))
        }));
        assert!(events.iter().any(
            |ev| matches!(ev, StreamEvent::Status(s) if s.contains("Repetition loop detected"))
        ));
        assert!(events.iter().any(|ev| matches!(ev, StreamEvent::Done)));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    #[ignore]
    fn live_search_probe() {
        let report = blackwall_search::probe_live().unwrap();
        println!(
            "=== LIVE PROVIDER PROBE ===\n{}",
            serde_json::to_string_pretty(&report).unwrap()
        );

        for (label, prof, fetch_top) in [
            ("balanced", Some("balanced"), 1),
            ("web", Some("web"), 0),
            ("news", Some("news"), 0),
        ] {
            let opts = blackwall_search::SearchOptions {
                query: "latest stable Rust release announcement",
                max_results: 5,
                profile: prof,
                freshness: None,
                domain: None,
                fetch_top,
                fetch_chars: 1200,
            };
            match blackwall_search::search_formatted(&opts) {
                Ok(out) => println!(
                    "\n=== SEARCH [{label}, fetch_top={fetch_top}] count={} failed={} ===\n{}",
                    out.count, out.all_sources_failed, out.text
                ),
                Err(e) => println!("\n=== SEARCH [{label}] ERR: {e}"),
            }
        }
    }

    #[test]
    fn premature_completion_guard_detects_handoff_language_without_false_positives() {
        let task = "Implement the parser fix and run tests.";
        assert!(
            premature_completion_reason(
                task,
                "I reviewed the code. Would you like me to implement the fix now?",
                0,
            )
            .is_some()
        );
        assert!(
            premature_completion_reason(
                task,
                "Here's the plan:\n1. Update parser.rs\n2. Run tests.",
                0,
            )
            .is_some()
        );
        assert!(
            premature_completion_reason(
                task,
                "I've updated the first file. Next, I'll update the second file and run tests.",
                1,
            )
            .is_some()
        );
        assert!(
            premature_completion_reason(
                task,
                "I can continue with the tests. Should I proceed?",
                1,
            )
            .is_some()
        );
        assert!(
            premature_completion_reason(
                task,
                "Implemented the parser fix in parser.rs and ran the test suite; all tests pass.",
                2,
            )
            .is_none()
        );
        assert!(
            premature_completion_reason(task, "Please provide your API key so I can continue.", 0,)
                .is_none(),
            "a genuine user-only credential request must not be nudged"
        );
        assert!(
            premature_completion_reason(
                "What does parser.rs do?",
                "It parses the input format. Would you like me to implement changes?",
                0,
            )
            .is_none(),
            "pure questions should not be forced into implementation"
        );
        assert!(
            premature_completion_reason(
                task,
                "Done. Let me know if you'd like an explanation.",
                2,
            )
            .is_none(),
            "ordinary closing courtesy is not an unfinished-task signal"
        );
        assert!(
            premature_completion_reason(
                task,
                "Should I add a helper? I added one and verified it.",
                2,
            )
            .is_none(),
            "a rhetorical question followed by completed work is not a handoff"
        );
    }

    #[test]
    fn premature_handoff_auto_continues_and_keeps_only_the_final_reply() {
        use std::net::TcpListener;
        let dir = make_live_temp_dir("completion_guard");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"I reviewed the code. Would you like me to implement the fix now?"}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Implemented the fix and verified it."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            b2
        });
        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("Implement the parser fix and run tests.")],
        );
        let metrics = run_turn_with_metrics(req, |_| {});
        assert_eq!(metrics.completion_nudges, 1);
        assert_eq!(
            metrics.final_content,
            "Implemented the fix and verified it."
        );
        assert_eq!(metrics.steps, 2);
        let b2 = server.join().unwrap();
        let msgs = b2["messages"].as_array().unwrap();
        assert!(msgs.iter().any(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .unwrap_or("")
                    .contains("Do not ask the user whether to proceed")
        }));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn repeated_readonly_tool_batch_is_reused_instead_of_reexecuted() {
        use std::net::TcpListener;
        let dir = make_live_temp_dir("readonly_dedupe");
        fs::write(dir.join("note.txt"), "DEDUPE_NOTE").unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let (_h, _b) = mock_read_http(&mut s);
                mock_sse_reply(
                    &mut s,
                    &[
                        json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_r","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"note.txt\"}"}}]}}]}),
                        json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
                    ],
                );
            }
            let (mut s3, _) = listener.accept().unwrap();
            let (_h3, b3) = mock_read_http(&mut s3);
            mock_sse_reply(
                &mut s3,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Done after reading note.txt."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            b3
        });
        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("Read note.txt and report what it says.")],
        );
        let metrics = run_turn_with_metrics(req, |_| {});
        assert_eq!(metrics.duplicate_readonly_batches, 1);
        assert_eq!(metrics.final_content, "Done after reading note.txt.");
        assert_eq!(metrics.steps, 3);
        let b3 = server.join().unwrap();
        let rendered = b3.to_string();
        assert!(
            rendered.contains("DEDUPE_NOTE"),
            "first result must reach the model"
        );
        assert!(
            rendered.contains("identical read-only call batch already ran"),
            "the duplicate call should be replaced with a compact reuse note: {rendered}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inline_tool_providers_do_not_resend_the_native_tools_array() {
        let dir = make_live_temp_dir("inline_body");
        let mut req = mock_request(
            "127.0.0.1:1".parse().unwrap(),
            &dir,
            Some("high"),
            vec![user_msg("Read note.txt.")],
        );
        req.provider.inline_tools = true;
        let tuning = RequestTuning {
            output_field: "max_tokens",
            output_cap: Some(2048),
            include_usage: true,
            prompt_cache_key: false,
            cache_prompt: false,
            local_chat_template: false,
            top_level_enable_thinking: false,
            omit_reasoning: false,
            field_switches: 0,
        };
        let tools =
            vec![json!({"type":"function","function":{"name":"read_file","parameters":{}}})];
        let body = build_main_body(&req, &[], &tools, false, &tuning, None, false, true);
        assert!(
            body.get("tools").is_none(),
            "inline manifest already carries schemas; resending native tools duplicates tokens"
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn failed_tool_batch_gets_one_recovery_nudge_before_giving_up() {
        use std::net::TcpListener;
        let dir = make_live_temp_dir("failure_nudge");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s1, _) = listener.accept().unwrap();
            let (_h1, _b1) = mock_read_http(&mut s1);
            mock_sse_reply(
                &mut s1,
                &[
                    json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_missing","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"missing.txt\"}"}}]}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
                ],
            );
            let (mut s2, _) = listener.accept().unwrap();
            let (_h2, _b2) = mock_read_http(&mut s2);
            mock_sse_reply(
                &mut s2,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"I couldn't read missing.txt."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            let (mut s3, _) = listener.accept().unwrap();
            let (_h3, b3) = mock_read_http(&mut s3);
            mock_sse_reply(
                &mut s3,
                &[
                    json!({"choices":[{"index":0,"delta":{"content":"Checked the workspace; missing.txt does not exist and note.txt is the available text file."}}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ],
            );
            b3
        });
        let req = mock_request(
            addr,
            &dir,
            Some("high"),
            vec![user_msg("Read missing.txt and summarize it.")],
        );
        let metrics = run_turn_with_metrics(req, |_| {});
        assert_eq!(metrics.failure_recovery_nudges, 1);
        assert_eq!(metrics.completion_nudges, 0);
        assert_eq!(metrics.steps, 3);
        assert!(metrics.final_content.contains("Checked the workspace"));
        let b3 = server.join().unwrap();
        let rendered = b3.to_string();
        assert!(rendered.contains("One or more tool calls in the previous step failed"));
        assert!(rendered.contains("inspect the exact error"));
        let _ = fs::remove_dir_all(&dir);
    }
}
