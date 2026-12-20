//! Real, model-authored context compaction.
//!
//! At ~75% of the model's context window the harness asks the *same* model to
//! merge the previous rolling checkpoint with the older transcript into one
//! dense, continuation-ready checkpoint. The newest material is retained
//! verbatim (at protocol-safe boundaries); older material becomes the
//! checkpoint, and the exact pre-compaction transcript is archived to disk so
//! no source detail is destroyed.

use crate::config::{ProviderConfig, detect_context_window_from_api};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const COMPACT_TRIGGER_PERCENT: u64 = 75;
pub const COMPACT_TARGET_PERCENT: u64 = 45;
const SUMMARY_MIN_TOKENS: u64 = 1024;
const SUMMARY_MAX_TOKENS: u64 = 8192;
const DEFAULT_CONTEXT_WINDOW: u64 = 128_000;

#[derive(Debug, Clone, Copy)]
pub struct UsageAnchor {
    pub message_count: usize,
    pub total_tokens: u64,
}

pub fn trigger_tokens(context_window: u64) -> u64 {
    context_window.saturating_mul(COMPACT_TRIGGER_PERCENT) / 100
}

pub fn target_tokens(context_window: u64) -> u64 {
    context_window.saturating_mul(COMPACT_TARGET_PERCENT) / 100
}

pub fn summary_budget(context_window: u64) -> u64 {
    (context_window / 8).clamp(SUMMARY_MIN_TOKENS, SUMMARY_MAX_TOKENS)
}

pub fn retry_margin(context_window: u64) -> u64 {
    (context_window / 20).max(1)
}

fn chars_to_tokens(chars: u64) -> u64 {
    chars.saturating_add(2) / 3
}

fn estimate_content_tokens(content: &Value) -> u64 {
    match content {
        Value::String(s) => chars_to_tokens(s.chars().count() as u64),
        Value::Array(parts) => parts
            .iter()
            .map(
                |part| match part.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => part
                        .get("text")
                        .and_then(Value::as_str)
                        .map(|s| chars_to_tokens(s.chars().count() as u64))
                        .unwrap_or(0),
                    "image_url" => 1024,
                    "video_url" => 2048,
                    "input_audio" => 1500,
                    _ => part
                        .get("text")
                        .and_then(Value::as_str)
                        .map(|s| chars_to_tokens(s.chars().count() as u64))
                        .unwrap_or(32),
                },
            )
            .sum(),
        Value::Null => 0,
        other => chars_to_tokens(other.to_string().chars().count() as u64),
    }
}

pub fn estimate_message_tokens(msg: &Value) -> u64 {
    let mut tokens = 8u64; // role + framing
    tokens += estimate_content_tokens(msg.get("content").unwrap_or(&Value::Null));
    if let Some(reasoning) = msg.get("reasoning_content").and_then(Value::as_str) {
        tokens += chars_to_tokens(reasoning.chars().count() as u64);
    }
    if let Some(calls) = msg.get("tool_calls") {
        tokens += chars_to_tokens(calls.to_string().chars().count() as u64);
    }
    tokens
}

pub fn estimate_messages_tokens(messages: &[Value]) -> u64 {
    messages.iter().map(estimate_message_tokens).sum()
}

pub fn estimate_tool_tokens(tool_defs: &[Value]) -> u64 {
    if tool_defs.is_empty() {
        return 0;
    }
    let json = serde_json::to_string(tool_defs).unwrap_or_default();
    chars_to_tokens(json.chars().count() as u64)
}

pub fn estimate_request_tokens(messages: &[Value], tool_defs: &[Value]) -> u64 {
    estimate_messages_tokens(messages).saturating_add(estimate_tool_tokens(tool_defs))
}

pub fn estimate_text_tokens(text: &str) -> u64 {
    chars_to_tokens(text.chars().count() as u64)
}

fn message_role(msg: &Value) -> &str {
    msg.get("role").and_then(Value::as_str).unwrap_or("")
}

fn is_tool_call_assistant(msg: &Value) -> bool {
    message_role(msg) == "assistant"
        && msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|calls| !calls.is_empty())
}

/// Choose a protocol-safe split point for the retained verbatim tail. An
/// assistant tool-call message and all of its tool results are one atomic unit,
/// so a retained tail can never start with an orphaned `tool` message. The
/// newest unit is always kept; older units are kept newest-first while they fit
/// in `tail_budget`.
pub fn choose_retain_start(messages: &[Value], tail_budget: u64) -> usize {
    if messages.len() <= 1 {
        return 1;
    }
    let mut units: Vec<(usize, u64)> = Vec::new();
    let mut i = 1usize;
    while i < messages.len() {
        let start = i;
        let tool_group = is_tool_call_assistant(&messages[i]);
        i += 1;
        if tool_group {
            while i < messages.len() && message_role(&messages[i]) == "tool" {
                i += 1;
            }
        }
        units.push((start, estimate_messages_tokens(&messages[start..i])));
    }
    let Some(&(last_start, last_tokens)) = units.last() else {
        return messages.len();
    };
    let mut keep_tokens = last_tokens;
    let mut retain_start = last_start;
    for &(start, tokens) in units.iter().rev().skip(1) {
        if keep_tokens.saturating_add(tokens) > tail_budget {
            break;
        }
        keep_tokens = keep_tokens.saturating_add(tokens);
        retain_start = start;
    }
    retain_start
}

fn push_content_for_summary(out: &mut String, content: &Value) {
    match content {
        Value::String(s) => out.push_str(s),
        Value::Array(parts) => {
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("part");
                match kind {
                    "text" => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            out.push_str(text);
                            out.push('\n');
                        }
                    }
                    "image_url" => out
                        .push_str("[image attached — binary data omitted from text transcript]\n"),
                    "video_url" => out
                        .push_str("[video attached — binary data omitted from text transcript]\n"),
                    "input_audio" => out
                        .push_str("[audio attached — binary data omitted from text transcript]\n"),
                    _ => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            out.push_str(text);
                            out.push('\n');
                        }
                    }
                }
            }
        }
        Value::Null => {}
        other => out.push_str(&other.to_string()),
    }
}

pub fn render_transcript(messages: &[Value]) -> String {
    let mut out = String::new();
    for (idx, msg) in messages.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        let role = message_role(msg);
        match role {
            "assistant" => out.push_str("### Assistant\n"),
            "user" => out.push_str("### User\n"),
            "tool" => {
                let id = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                out.push_str(&format!("### Tool result ({id})\n"));
            }
            other => out.push_str(&format!("### {other}\n")),
        }
        if let Some(reasoning) = msg.get("reasoning_content").and_then(Value::as_str)
            && !reasoning.trim().is_empty()
        {
            out.push_str("[Assistant reasoning]\n");
            out.push_str(reasoning);
            out.push('\n');
        }
        push_content_for_summary(&mut out, msg.get("content").unwrap_or(&Value::Null));
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let name = call
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or("?");
                let args = call
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                out.push_str(&format!("\n[Tool call: {name}]\nArguments: {args}\n"));
            }
        }
    }
    out
}

pub fn compose_system_prompt(base_prompt: &str, checkpoint: Option<&str>) -> String {
    match checkpoint {
        Some(summary) if !summary.trim().is_empty() => format!(
            "{base_prompt}\n\n---\n# Compacted context checkpoint\nEarlier conversation and tool activity was compacted by you into this checkpoint. Treat it as established context, keep using its preserved details, and continue the work seamlessly. If exact details from before compaction are needed, read the archived transcript path listed below with read_file.\n\n{summary}"
        ),
        _ => base_prompt.to_string(),
    }
}

pub fn archive_messages(messages: &[Value], previous_summary: Option<&str>) -> Option<PathBuf> {
    let dir = crate::config::data_dir().join("context-archives");
    fs::create_dir_all(&dir).ok()?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos();
    let path = dir.join(format!("context-{nanos}.json"));
    let record = json!({
        "kind": "blackwall-context-archive",
        "note": "Full pre-compaction messages retained for recovery. The model's rolling checkpoint is in previous_checkpoint.",
        "previous_checkpoint": previous_summary,
        "messages": messages,
    });
    let bytes = serde_json::to_vec(&record).ok()?;
    fs::write(&path, bytes).ok()?;
    Some(path)
}

fn archive_footers(summary: &str) -> Vec<String> {
    summary
        .lines()
        .filter(|line| line.contains("Full pre-compaction transcript archived at"))
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect()
}

pub fn attach_archive_footers(
    summary: &str,
    previous_summary: Option<&str>,
    archive: Option<&Path>,
) -> String {
    let mut full = summary.trim().to_string();
    let mut seen = HashSet::new();
    if let Some(previous) = previous_summary {
        for footer in archive_footers(previous) {
            if seen.insert(footer.clone()) {
                full.push_str("\n\n");
                full.push_str(&footer);
            }
        }
    }
    if let Some(path) = archive {
        let footer = format!(
            "[Full pre-compaction transcript archived at {} — use read_file if exact earlier details are needed.]",
            path.display()
        );
        if seen.insert(footer.clone()) {
            full.push_str("\n\n");
            full.push_str(&footer);
        }
    }
    full
}

fn extract_completion_text(message: &Value) -> Option<String> {
    match message.get("content") {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(Value::Array(parts)) => {
            let text: String = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("");
            (!text.trim().is_empty()).then_some(text)
        }
        _ => None,
    }
}

const COMPACTION_SYSTEM_PROMPT: &str = "\
You are the context compactor for Blackwall, an autonomous coding and knowledge-work agent. Merge the previous checkpoint (if any) and the transcript of the older conversation/tool activity into ONE dense, accurate, continuation-ready checkpoint. This is not a reply to the user and must not contain conversational framing.

Preservation requirements:
- Preserve every user request, instruction, correction, preference, constraint and acceptance criterion. Quote the active task and any exact required wording faithfully.
- Preserve decisions and rationale, hypotheses and what was tried, findings, file paths and symbols, commands and their meaningful results, test/build outcomes, exact errors and stack-trace identifiers, versions, numbers, URLs, APIs, schemas, configuration names, and references to secrets (never invent or repeat raw secret values).
- Preserve what is completed, what is in progress, what failed, what remains, and the immediate next steps. Distinguish confirmed facts from assumptions; never invent details.
- For tool calls and outputs, keep the information needed to act and cite exact identifiers/excerpts for critical evidence. Omit boilerplate, redundant raw logs, repeated dumps, base64/media payloads and other noise. Do not discard a unique useful fact just because it is verbose.
- Carry forward all still-relevant details from the previous checkpoint; merge updates and mark superseded facts instead of keeping contradictions. Keep archive transcript paths so exact evidence remains recoverable.
- Be compact but information-dense. Prefer short headings and bullets. No preamble, no conclusion, output only the updated Markdown checkpoint.";

pub struct CheckpointCall<'a> {
    pub agent: &'a ureq::Agent,
    pub endpoint: &'a str,
    pub model_id: &'a str,
    pub api_key: Option<&'a str>,
    pub is_builtin: bool,
    pub previous_summary: Option<&'a str>,
    pub transcript: &'a str,
    pub budget_tokens: u64,
    pub cancel: &'a AtomicBool,
}

pub fn request_checkpoint(call: CheckpointCall<'_>) -> Result<String, String> {
    if call.cancel.load(Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    let previous = call
        .previous_summary
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("(no previous checkpoint)");
    let user_payload = format!(
        "<previous_checkpoint>\n{previous}\n</previous_checkpoint>\n\n<transcript_to_compact>\n{}\n</transcript_to_compact>\n\nProduce the updated checkpoint now.",
        call.transcript
    );
    let mut body = json!({
        "model": call.model_id,
        "messages": [
            { "role": "system", "content": COMPACTION_SYSTEM_PROMPT },
            { "role": "user", "content": user_payload }
        ],
        "stream": false,
        "max_tokens": call.budget_tokens,
    });
    if call.is_builtin {
        body["chat_template_kwargs"] = json!({ "enable_thinking": false });
        body["cache_prompt"] = json!(true);
    }
    let mut http = call
        .agent
        .post(call.endpoint)
        .set("Content-Type", "application/json");
    if let Some(key) = call.api_key
        && !key.trim().is_empty()
    {
        http = http.set("Authorization", &format!("Bearer {}", key.trim()));
    }
    let resp = http
        .send_json(body)
        .map_err(|e| format!("compaction request failed: {e}"))?;
    let json: Value = resp
        .into_json()
        .map_err(|e| format!("compaction response was not JSON: {e}"))?;
    let message = json
        .pointer("/choices/0/message")
        .ok_or("compaction response had no choices[0].message")?;
    let text = extract_completion_text(message).ok_or_else(|| {
        let reason = json
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        format!("compaction model returned no text (finish_reason={reason})")
    })?;
    let mut cleaned = text.trim().to_string();
    // Some models wrap the entire checkpoint in one fenced block; unwrap it.
    if cleaned.starts_with("```")
        && let Some(newline) = cleaned.find('\n')
    {
        let fence = cleaned[..newline].trim();
        if fence == "```" || fence.starts_with("```markdown") || fence.starts_with("```md") {
            let inner = &cleaned[newline + 1..];
            cleaned = inner
                .strip_suffix("```")
                .unwrap_or(inner)
                .trim()
                .to_string();
        }
    }
    if cleaned.is_empty() {
        return Err("compaction model returned an empty checkpoint".into());
    }
    Ok(cleaned)
}

fn context_window_cache() -> &'static Mutex<HashMap<String, u64>> {
    static CACHE: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn infer_context_window(model_id: &str, display_name: Option<&str>) -> Option<u64> {
    let s = format!("{model_id} {}", display_name.unwrap_or("")).to_ascii_lowercase();
    let has = |needle: &str| s.contains(needle);
    if has("gemini") {
        return Some(1_000_000);
    }
    if has("claude") {
        return Some(200_000);
    }
    if has("gpt-4o")
        || has("gpt-4.1")
        || has("gpt-5")
        || has("gpt-6")
        || has("o1")
        || has("o3")
        || has("o4")
    {
        return Some(128_000);
    }
    if has("qwen")
        || has("deepseek")
        || has("grok")
        || has("kimi")
        || has("glm")
        || has("mistral")
        || has("minimax")
        || has("nemotron")
        || has("llama")
        || has("mimo")
    {
        return Some(128_000);
    }
    None
}

/// llama.cpp and similar local servers expose their actual loaded runtime
/// context at `/props` (the `/models` value is often only the training max).
fn probe_local_runtime_context(base_url: &str) -> Option<u64> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    if !(lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://localhost")
        || lower.starts_with("http://[::1]"))
    {
        return None;
    }
    let root = trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(3))
        .build();
    let json: Value = agent
        .get(&format!("{root}/props"))
        .call()
        .ok()?
        .into_json()
        .ok()?;
    detect_context_window_from_api(&json)
}

pub fn resolve_context_window(provider: &ProviderConfig, model_id: &str, is_builtin: bool) -> u64 {
    let spec = provider.models.iter().find(|m| m.id == model_id);
    if let Some(n) = spec.and_then(|m| m.context_window).filter(|n| *n >= 256) {
        return n;
    }
    if is_builtin {
        return crate::builtin::BUILTIN_CTX as u64;
    }
    let key = format!("{}::{}", provider.base_url.trim_end_matches('/'), model_id);
    if let Some(n) = context_window_cache()
        .lock()
        .ok()
        .and_then(|c| c.get(&key).copied())
    {
        return n;
    }
    let mut detected = None;
    if let Ok(models) = crate::harness::fetch_models(provider)
        && let Some(m) = models.into_iter().find(|m| m.id == model_id)
    {
        detected = m.context_window;
    }
    if detected.is_none() {
        detected = probe_local_runtime_context(&provider.base_url);
    }
    if detected.is_none() {
        detected = infer_context_window(model_id, spec.and_then(|m| m.display_name.as_deref()));
    }
    let window = detected.unwrap_or(DEFAULT_CONTEXT_WINDOW).max(2048);
    if let Ok(mut cache) = context_window_cache().lock() {
        cache.insert(key, window);
    }
    window
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_msg(role: &str, text: &str) -> Value {
        json!({"role": role, "content": text})
    }

    #[test]
    fn budgets_trigger_at_75_and_target_45_percent() {
        assert_eq!(trigger_tokens(65_536), 49_152);
        assert_eq!(target_tokens(65_536), 29_491);
        assert_eq!(summary_budget(65_536), 8192);
        assert_eq!(summary_budget(128_000), 8192);
        assert_eq!(summary_budget(8_000), 1024);
    }

    #[test]
    fn retain_boundary_keeps_newest_units_and_never_splits_tool_groups() {
        let messages = vec![
            text_msg("system", "system"),
            text_msg("user", &"u".repeat(3000)), // ~1000 tokens
            json!({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}}]}),
            json!({"role":"tool","tool_call_id":"c1","content":"x".repeat(3000)}), // ~1000
            text_msg("assistant", &"a".repeat(1500)),                              // ~500
            json!({"role":"assistant","content":"","tool_calls":[{"id":"c2","type":"function","function":{"name":"run_command","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"c2","content":"y".repeat(3000)}), // newest group ~1000
        ];
        // Budget fits newest tool group + preceding assistant only, not the older tool group.
        let cut = choose_retain_start(&messages, 1700);
        assert_eq!(
            cut, 4,
            "should retain [assistant plain, assistant tool_call, tool result]"
        );
        assert_eq!(message_role(&messages[cut]), "assistant");
        assert!(!message_role(&messages[cut]).is_empty());
        // Keeping only newest group still lands on the assistant tool-call boundary.
        assert_eq!(choose_retain_start(&messages, 0), 5);
        assert!(is_tool_call_assistant(&messages[5]));
        // Huge budget keeps everything, so there is nothing old to compact.
        assert_eq!(choose_retain_start(&messages, 1_000_000), 1);
    }

    #[test]
    fn transcript_includes_roles_tool_outputs_arguments_and_skips_binary_payloads() {
        let messages = vec![
            text_msg("user", "Find the bug"),
            json!({"role":"assistant","reasoning_content":"I should inspect main.rs","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"main.rs\"}"}}]}),
            json!({"role":"assistant","content":[{"type":"text","text":"Here is the image"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}),
            json!({"role":"tool","tool_call_id":"c1","content":"fn main() { panic!(\"boom\") }"}),
        ];
        let rendered = render_transcript(&messages);
        assert!(rendered.contains("### User\nFind the bug"));
        for needle in [
            "I should inspect main.rs",
            "[Tool call: read_file]",
            "{\"path\":\"main.rs\"}",
            "Here is the image",
            "binary data omitted",
            "### Tool result (c1)",
            "panic!(\"boom\")",
        ] {
            assert!(
                rendered.contains(needle),
                "missing {needle:?} in:\n{rendered}"
            );
        }
        assert!(!rendered.contains("AAAA"));
    }

    #[test]
    fn archive_footers_roll_forward_without_duplicates_and_system_prompt_injects_checkpoint() {
        let first =
            attach_archive_footers("Checkpoint one", None, Some(Path::new("/archives/a.json")));
        assert!(first.contains("Checkpoint one"));
        assert!(first.contains("/archives/a.json"));
        let second = attach_archive_footers(
            "Checkpoint two",
            Some(&first),
            Some(Path::new("/archives/b.json")),
        );
        assert!(second.starts_with("Checkpoint two"));
        assert!(second.contains("/archives/a.json"));
        assert!(second.contains("/archives/b.json"));
        assert_eq!(second.matches("/archives/a.json").count(), 1);
        let prompt = compose_system_prompt("BASE", Some(&second));
        assert!(prompt.starts_with("BASE"));
        assert!(prompt.contains("Compacted context checkpoint"));
        assert!(prompt.contains("Checkpoint two"));
        assert_eq!(compose_system_prompt("BASE", None), "BASE");
    }

    #[test]
    fn checkpoint_request_is_nonstreaming_carries_auth_and_unwraps_fenced_markdown() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let mut data = Vec::new();
            let mut buf = [0u8; 8192];
            let (headers, body) = loop {
                let n = stream.read(&mut buf).unwrap();
                assert!(n > 0, "client closed before sending request");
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
                    break (headers, body);
                }
            };
            let reply = json!({
                "choices": [{
                    "message": {"role": "assistant", "content": "```markdown\n# Checkpoint\n- Active task: finish the migration.\n- Important path: src/main.rs\n```"},
                    "finish_reason": "stop"
                }]
            });
            let reply = serde_json::to_string(&reply).unwrap();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                reply.len(),
                reply
            )
            .unwrap();
            stream.flush().unwrap();
            (headers, body)
        });
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .build();
        let cancel = AtomicBool::new(false);
        let endpoint = format!("http://{addr}/v1/chat/completions");
        let summary = request_checkpoint(CheckpointCall {
            agent: &agent,
            endpoint: &endpoint,
            model_id: "test-model",
            api_key: Some("top-secret-key"),
            is_builtin: false,
            previous_summary: Some("Previous checkpoint: SECRET_OLD_FACT_42"),
            transcript: "### User\nRefactor the parser at src/parser.rs\n### Tool result (c1)\nall 17 tests passed",
            budget_tokens: 2048,
            cancel: &cancel,
        })
        .unwrap();
        assert_eq!(
            summary,
            "# Checkpoint\n- Active task: finish the migration.\n- Important path: src/main.rs"
        );
        let (headers, body) = server.join().unwrap();
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("authorization: bearer top-secret-key")
        );
        assert!(headers.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert_eq!(body["model"], "test-model");
        assert_eq!(body["stream"], false);
        assert_eq!(body["max_tokens"], 2048);
        assert!(body.get("tools").is_none());
        let system = body["messages"][0]["content"].as_str().unwrap();
        let user = body["messages"][1]["content"].as_str().unwrap();
        assert!(system.contains("Preserve every user request"));
        assert!(user.contains("SECRET_OLD_FACT_42"));
        assert!(user.contains("src/parser.rs"));
        assert!(user.contains("all 17 tests passed"));
    }
}
