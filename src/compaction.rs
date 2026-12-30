//! Real, model-authored context compaction.
//!
//! At ~75% of the model's context window the harness asks the *same* model to
//! merge the previous rolling checkpoint with the older transcript into one
//! dense, continuation-ready checkpoint. The newest material is retained
//! verbatim (at protocol-safe boundaries); older material becomes the
//! checkpoint, and the exact pre-compaction transcript is archived to disk so
//! no source detail is destroyed.

use crate::config::{ProviderConfig, detect_context_window_from_api};
use crate::skills::truncate_utf8;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Compact before the provider window is at risk, but keep enough recent
/// working memory to avoid repeated re-reads. Provider-reported usage anchors
/// the estimate; the 20% headroom absorbs heuristic error and output tokens.
pub const COMPACT_TRIGGER_PERCENT: u64 = 80;
/// Retain a bounded recent tail (Pi keeps 20k tokens; DSH keeps ~16% of the
/// available window). Keeping 45% of a 128k/1M window was needlessly expensive
/// and diluted attention with stale tool output.
const KEEP_RECENT_PERCENT: u64 = 16;
const KEEP_RECENT_MIN_TOKENS: u64 = 2048;
const KEEP_RECENT_MAX_TOKENS: u64 = 24_000;
const SUMMARY_MIN_TOKENS: u64 = 1024;
const SUMMARY_MAX_TOKENS: u64 = 8192;
const SUMMARY_THINKING_HEADROOM: u64 = 4096;
const DEFAULT_CONTEXT_WINDOW: u64 = 128_000;
/// Practical working-context ceiling for huge advertised model windows.
/// Compacting at 80% of a 1M-token window lets a single agent turn grow into
/// hundreds of thousands of prompt tokens per step, which is dramatically
/// slower and noisier even when most of it is cache hits. A 300k working
/// window keeps a large, useful recent context without that runaway cost on
/// million-token models.
const PRACTICAL_CONTEXT_CEILING: u64 = 300_000;

pub const CHECKPOINT_PREAMBLE: &str = "[Compacted context checkpoint — earlier conversation and tool activity was compacted by you into the summary below. Treat it as established context and continue the work seamlessly without acknowledging this checkpoint. If exact earlier details are needed, read the archived transcript path listed in the summary.]";

#[derive(Debug, Clone, Copy)]
pub struct UsageAnchor {
    pub message_count: usize,
    pub total_tokens: u64,
}

/// The context budget the harness actually lets a turn grow to before
/// compacting. Advertised model windows above this ceiling are still honored
/// for overflow safety, but daily agent work stays bounded for latency, cost,
/// and attention quality.
pub fn practical_context_window(context_window: u64) -> u64 {
    context_window.min(PRACTICAL_CONTEXT_CEILING).max(2048)
}

pub fn trigger_tokens(context_window: u64) -> u64 {
    context_window.saturating_mul(COMPACT_TRIGGER_PERCENT) / 100
}

/// Verbatim tail budget after compaction. Bounded so even million-token
/// windows keep a compact, high-signal working set.
pub fn keep_recent_tokens(context_window: u64) -> u64 {
    (context_window.saturating_mul(KEEP_RECENT_PERCENT) / 100)
        .clamp(KEEP_RECENT_MIN_TOKENS, KEEP_RECENT_MAX_TOKENS)
}

pub fn summary_budget(context_window: u64) -> u64 {
    (context_window / 32).clamp(SUMMARY_MIN_TOKENS, SUMMARY_MAX_TOKENS)
}

/// Output-token ceiling for a compaction call: enough for a concise summary
/// plus a little low-effort thinking, never the full main-answer budget.
pub fn summary_request_tokens(context_window: u64) -> u64 {
    summary_budget(context_window).saturating_add(SUMMARY_THINKING_HEADROOM)
}

pub fn retry_margin(context_window: u64) -> u64 {
    (context_window / 20).max(1)
}

fn chars_to_tokens(chars: u64) -> u64 {
    chars.saturating_add(2) / 3
}

/// Token estimate for one text payload. Ordinary prose/code tokenizes at
/// roughly three characters per token. Long dense base64/blob payloads (for
/// example an MCP screenshot returned as JSON text) tokenize far worse, often
/// one token per 1–2 characters. Treating those as prose made the compaction
/// trigger miss multi-hundred-thousand-token jumps until the provider itself
/// rejected the request. Detect dense encoded strings and charge three
/// quarters of a token per character instead.
fn estimate_string_tokens(s: &str) -> u64 {
    let bytes = s.as_bytes();
    if bytes.len() >= 4096 {
        let mut dense = 0usize;
        let mut counts = [0usize; 256];
        let mut distinct = 0usize;
        for &b in bytes {
            if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_') {
                dense += 1;
                counts[b as usize] += 1;
                if counts[b as usize] == 1 {
                    distinct += 1;
                }
            }
        }
        let max_run = counts.iter().copied().max().unwrap_or(0);
        // Encoded blobs are both dense and diverse. Repeated filler text has
        // plenty of distinct letters in its prefix but one character dominates
        // the actual payload, so it must stay on the normal prose estimate.
        if dense * 10 >= bytes.len() * 8 && distinct >= 12 && max_run * 4 < bytes.len() {
            // Include the + rounding bias so short dense chunks do not round
            // down to zero extra tokens.
            return (s.chars().count() as u64 * 3).saturating_add(3) / 4;
        }
    }
    chars_to_tokens(s.chars().count() as u64)
}

fn estimate_content_tokens(content: &Value) -> u64 {
    match content {
        Value::String(s) => estimate_string_tokens(s),
        Value::Array(parts) => parts
            .iter()
            .map(
                |part| match part.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => part
                        .get("text")
                        .and_then(Value::as_str)
                        .map(|s| estimate_string_tokens(s))
                        .unwrap_or(0),
                    "image_url" => 1024,
                    "video_url" => 2048,
                    "input_audio" => 1500,
                    _ => part
                        .get("text")
                        .and_then(Value::as_str)
                        .map(|s| estimate_string_tokens(s))
                        .unwrap_or(32),
                },
            )
            .sum(),
        Value::Null => 0,
        other => estimate_string_tokens(&other.to_string()),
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

const TOOL_CLIP_NOTE: &str = "\n\n…[Blackwall clipped this oversized tool result to keep the request inside the context window. Re-run with a narrower filter/range if more detail is needed.]…\n\n";
const CONTENT_CLIP_NOTE: &str = "\n\n…[Blackwall clipped this oversized message to keep the context inside the window.]…\n\n";

fn clip_text_head_tail(s: &str, max_chars: usize, note: &str) -> String {
    if s.len() <= max_chars {
        return s.to_string();
    }
    let budget = max_chars.max(256);
    let reserve = note.len().min(budget / 3);
    let available = budget.saturating_sub(reserve);
    let head_budget = (available / 2).max(32);
    let head = truncate_utf8(s, head_budget);
    let mut tail_start = s
        .len()
        .saturating_sub(available.saturating_sub(head.len()));
    while tail_start < s.len() && !s.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    format!("{head}{note}{}", &s[tail_start..])
}

fn clip_content_value(content: &mut Value, max_chars: usize, note: &str) -> bool {
    match content {
        Value::String(s) => {
            if s.len() > max_chars {
                *s = clip_text_head_tail(s, max_chars, note);
                true
            } else {
                false
            }
        }
        Value::Array(parts) => {
            let text_parts = parts
                .iter()
                .filter(|p| p.get("text").and_then(Value::as_str).is_some())
                .count()
                .max(1);
            let per_part = max_chars / text_parts;
            let mut changed = false;
            for part in parts.iter_mut() {
                if let Some(text) = part.get_mut("text").and_then(|v| v.as_str()) {
                    let s = text.to_string();
                    if s.len() > per_part {
                        part["text"] = Value::String(clip_text_head_tail(&s, per_part, note));
                        changed = true;
                    }
                }
            }
            changed
        }
        _ => false,
    }
}

/// Keep any one tool result from swallowing the entire window. Applied before
/// the token estimate and before a main/compaction request is built, so a
/// giant command dump or MCP payload cannot jump past the compaction trigger
/// and trigger a provider context-overflow error.
pub fn clip_oversized_tool_results(
    messages: &mut [Value],
    start_index: usize,
    max_message_tokens: u64,
) -> bool {
    let max_chars = (max_message_tokens.max(128) * 3).min(320_000) as usize;
    let mut changed = false;
    for msg in messages.iter_mut().skip(start_index) {
        if message_role(msg) == "tool"
            && let Some(content) = msg.get_mut("content")
        {
            changed |= clip_content_value(content, max_chars, TOOL_CLIP_NOTE);
        }
    }
    changed
}

fn clip_message_to_tokens(msg: &mut Value, max_tokens: u64) -> bool {
    let max_chars = (max_tokens.max(64) * 3).min(320_000) as usize;
    let mut changed = false;
    if let Some(content) = msg.get_mut("content") {
        changed |= clip_content_value(content, max_chars, CONTENT_CLIP_NOTE);
    }
    if let Some(reasoning) = msg.get_mut("reasoning_content").and_then(|v| v.as_str()) {
        if reasoning.len() > max_chars {
            let clipped = clip_text_head_tail(reasoning, max_chars, CONTENT_CLIP_NOTE);
            msg["reasoning_content"] = Value::String(clipped);
            changed = true;
        }
    }
    changed
}

/// Force the retained verbatim tail to fit its token budget by shrinking the
/// largest oversized messages. The newest protocol unit is still kept, but a
/// single giant tool output inside it can no longer survive compaction and
/// make the very next request overflow.
pub fn fit_tail_to_budget(messages: &mut [Value], start_index: usize, budget_tokens: u64) -> bool {
    let start = start_index.min(messages.len());
    let mut changed = false;
    for _ in 0..24 {
        let mut total = 0u64;
        let mut largest: Option<(usize, u64)> = None;
        for (offset, msg) in messages[start..].iter().enumerate() {
            let tokens = estimate_message_tokens(msg);
            total = total.saturating_add(tokens);
            if largest.is_none_or(|(_, n)| tokens > n) {
                largest = Some((start + offset, tokens));
            }
        }
        if total <= budget_tokens {
            break;
        }
        let Some((idx, largest_tokens)) = largest else {
            break;
        };
        let excess = total.saturating_sub(budget_tokens);
        let target = largest_tokens
            .saturating_sub(excess)
            .max(128)
            .min(largest_tokens.saturating_sub(1).max(64));
        if !clip_message_to_tokens(&mut messages[idx], target) {
            break;
        }
        changed = true;
    }
    changed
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
#[cfg_attr(not(test), allow(dead_code))]
pub fn choose_retain_start(messages: &[Value], tail_budget: u64) -> usize {
    choose_retain_start_from(messages, 1, tail_budget)
}

/// Like [`choose_retain_start`] but only considers conversation units from
/// `start_index` onward. Messages before `start_index` (the static system
/// prompt and runtime snapshot) are always retained untouched.
pub fn choose_retain_start_from(messages: &[Value], start_index: usize, tail_budget: u64) -> usize {
    if messages.len() <= start_index {
        return messages.len();
    }
    let mut units: Vec<(usize, u64)> = Vec::new();
    let mut i = start_index.max(1);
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

#[cfg_attr(not(test), allow(dead_code))]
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

#[cfg_attr(not(test), allow(dead_code))]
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

/// Compact, thinking-free, bounded transcript used by the isolated fallback
/// summarizer (and when a warm-prefix summary call is rejected). Each tool
/// result and tool argument is clipped so a single giant log or file write
/// cannot blow up the fallback request; the complete raw messages stay in the
/// archive on disk.
pub fn render_transcript_bounded(messages: &[Value], per_part_chars: usize, max_chars: usize) -> String {
    fn clip_head_tail(s: &str, max_chars: usize) -> String {
        if s.len() <= max_chars {
            return s.to_string();
        }
        let budget = max_chars.max(64);
        let head_budget = (budget * 2 / 3).max(32);
        let head = truncate_utf8(s, head_budget);
        let mut tail_start = s.len().saturating_sub(budget.saturating_sub(head.len()));
        while tail_start < s.len() && !s.is_char_boundary(tail_start) {
            tail_start += 1;
        }
        let omitted = tail_start.saturating_sub(head.len());
        format!("{head} …[{omitted} chars omitted]… {}", &s[tail_start..])
    }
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
        // Thinking is intentionally omitted from the fallback summary input:
        // decisions, findings, and exact evidence are what must survive.
        let content = msg.get("content").unwrap_or(&Value::Null);
        match content {
            Value::String(s) => {
                out.push_str(&clip_head_tail(s, per_part_chars));
            }
            Value::Array(parts) => {
                for part in parts {
                    match part.get("type").and_then(Value::as_str).unwrap_or("") {
                        "text" => {
                            if let Some(s) = part.get("text").and_then(Value::as_str) {
                                out.push_str(&clip_head_tail(s, per_part_chars));
                                out.push('\n');
                            }
                        }
                        "image_url" => out.push_str("[image attachment omitted from text summary]\n"),
                        "video_url" => out.push_str("[video attachment omitted from text summary]\n"),
                        _ => {}
                    }
                }
            }
            Value::Null => {}
            other => out.push_str(&truncate_utf8(&other.to_string(), per_part_chars)),
        }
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
                out.push_str(&format!("\n[Tool call: {name}] "));
                out.push_str(&clip_head_tail(args, per_part_chars));
                out.push('\n');
            }
        }
    }
    if out.len() <= max_chars {
        return out;
    }
    let head_budget = (max_chars / 3).max(256);
    let notice_reserve = 160usize;
    let head = truncate_utf8(&out, head_budget);
    let tail_budget = max_chars.saturating_sub(head.len() + notice_reserve);
    let mut tail_start = out.len().saturating_sub(tail_budget);
    while tail_start < out.len() && !out.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let tail = &out[tail_start..];
    let omitted = tail_start.saturating_sub(head.len());
    format!(
        "{head}\n\n[... {omitted} chars of the older transcript omitted for the summary budget; the newest portion follows ...]\n\n{tail}"
    )
}

/// The rolling checkpoint is a normal conversation message placed after the
/// static system prompt and runtime snapshot, never injected into the system
/// prompt itself. That keeps the system + tool prefix warm across compaction.
pub fn checkpoint_message(summary: &str) -> Value {
    json!({
        "role": "user",
        "content": format!("{CHECKPOINT_PREAMBLE}\n\n{}", summary.trim()),
    })
}

pub fn is_checkpoint_message(msg: &Value) -> bool {
    message_role(msg) == "user"
        && msg
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("[Compacted context checkpoint — earlier conversation"))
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

const COMPACTION_INSTRUCTION: &str = "\
CONTEXT CHECKPOINT COMPACTION: The conversation above (or the transcript in this message) is the older working context that is about to leave the window. Write ONE dense, accurate handoff checkpoint for another LLM that will resume this exact task. Do not call any tools and do not answer the user; output only the checkpoint text.

Preserve every user request, instruction, correction, preference, constraint and acceptance criterion; quote the active task and any exact required wording faithfully. Preserve decisions and rationale, hypotheses and what was tried, findings, file paths and symbols, commands and meaningful results, test/build outcomes, exact errors and identifiers, versions, numbers, URLs, APIs, schemas and configuration names. Never invent or repeat raw secret values. Preserve what is completed, in progress, failed, and the immediate next steps, separating confirmed facts from assumptions. Carry forward still-relevant details from any previous checkpoint, marking superseded facts. Keep archive transcript paths. Omit boilerplate, repeated dumps, base64/media payloads and other noise while keeping unique useful evidence. Use compact headings/bullets: Goal, Constraints, Progress (Done/In Progress/Blocked), Key Decisions, Critical Context/Evidence, Next Steps.";

/// Usage reported for a compaction call, so it is included in the turn's
/// token and cache accounting instead of disappearing.
#[derive(Debug, Clone, Copy, Default)]
pub struct CheckpointUsage {
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct CheckpointOutcome {
    pub summary: String,
    pub usage: CheckpointUsage,
    pub warm_prefix: bool,
}

pub struct CheckpointCall<'a> {
    pub agent: &'a ureq::Agent,
    pub endpoint: &'a str,
    pub model_id: &'a str,
    pub api_key: Option<&'a str>,
    pub is_builtin: bool,
    /// Whether the main route is a local/llama.cpp-style server that honors
    /// chat_template_kwargs (used by isolated fallback calls).
    pub local_chat_template: bool,
    /// Summary reasoning effort for isolated fallback calls ("low" / "off").
    pub reasoning_effort: Option<&'a str>,
    /// Complete main-request body for the warm-prefix path: its system prompt,
    /// tools, cache fields and messages are replayed byte-for-byte, with only
    /// the compaction instruction appended. `None` selects the isolated Pi-style
    /// summarizer used as a fallback or after a context-overflow error.
    pub warm_body: Option<&'a Value>,
    pub output_field: &'a str,
    pub previous_summary: Option<&'a str>,
    pub transcript: &'a str,
    pub budget_tokens: u64,
    /// Stable provider conversation session header value when required
    /// (Command Code); `None` for providers that do not need one.
    pub session_id: Option<&'a str>,
    pub cancel: &'a AtomicBool,
}

fn checkpoint_usage(usage: Option<&Value>) -> CheckpointUsage {
    let Some(u) = usage else {
        return CheckpointUsage::default();
    };
    let prompt_tokens = u
        .get("prompt_tokens")
        .or_else(|| u.get("input_tokens"))
        .and_then(Value::as_u64);
    let cached_tokens = u
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| u.pointer("/input_tokens_details/cached_tokens"))
        .or_else(|| u.get("prompt_cache_hit_tokens"))
        .or_else(|| u.get("cache_read_input_tokens"))
        .or_else(|| u.get("cached_tokens"))
        .and_then(Value::as_u64);
    let completion_tokens = u
        .get("completion_tokens")
        .or_else(|| u.get("output_tokens"))
        .and_then(Value::as_u64);
    CheckpointUsage {
        prompt_tokens,
        cached_tokens,
        completion_tokens,
    }
}

pub fn request_checkpoint(call: CheckpointCall<'_>) -> Result<CheckpointOutcome, String> {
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
    let warm_prefix = call.warm_body.is_some();
    let mut body = if let Some(base) = call.warm_body {
        // Replay the exact routed prefix: same system prompt, tools, cache
        // fields and messages. Only the trailing instruction and the summary
        // output are new, so a warm provider cache serves almost all input.
        let mut b = base.clone();
        b["stream"] = json!(false);
        // stream_options is only legal for streaming requests. It also is not
        // part of the cached prompt prefix.
        if let Some(obj) = b.as_object_mut() {
            obj.remove("stream_options");
        }
        if let Some(messages) = b.get_mut("messages").and_then(Value::as_array_mut) {
            messages.push(json!({ "role": "user", "content": COMPACTION_INSTRUCTION }));
        }
        // Keep the reasoning phase short so the output cap is spent on the
        // checkpoint itself rather than on a second full reasoning pass.
        if call.is_builtin || call.local_chat_template {
            let kwargs = b
                .as_object_mut()
                .map(|o| {
                    o.entry("chat_template_kwargs".to_string())
                        .or_insert_with(|| json!({}))
                })
                .and_then(Value::as_object_mut);
            if let Some(kwargs) = kwargs {
                kwargs.insert("enable_thinking".into(), json!(false));
            }
            // Qwen4's template rejects enable_thinking=false alongside a
            // non-off reasoning_effort. The warm body carries the main call's
            // effort; switch it off with the thinking switch.
            if call.model_id == crate::builtin::PACK_OF_PUPS_MODEL_ID {
                b["reasoning_effort"] = json!("off");
            }
        } else {
            // Compaction is transcription, not problem-solving: keep the
            // summary call thinking-free so the output budget is spent on the
            // checkpoint instead of hidden reasoning. Providers that reject
            // "off" retry without the field below.
            b["reasoning_effort"] = json!("off");
        }
        b
    } else {
        let mut b = json!({
            "model": call.model_id,
            "messages": [
                { "role": "system", "content": COMPACTION_SYSTEM_PROMPT },
                { "role": "user", "content": format!("{user_payload}\n\n{COMPACTION_INSTRUCTION}") }
            ],
            "stream": false,
        });
        if call.is_builtin || call.local_chat_template {
            b["chat_template_kwargs"] = json!({ "enable_thinking": false });
        }
        if call.model_id == crate::builtin::PACK_OF_PUPS_MODEL_ID {
            b["reasoning_effort"] = json!("off");
        }
        if call.is_builtin {
            b["cache_prompt"] = json!(true);
        }
        if !call.is_builtin
            && !call.local_chat_template
            && let Some(effort) = call.reasoning_effort
        {
            b["reasoning_effort"] = json!(effort);
        }
        b
    };
    // In warm mode the body may arrive with the main answer's large output
    // cap. Both modes use the dedicated summary cap and the provider-adapted
    // token field.
    for field in ["max_tokens", "max_completion_tokens", "max_output_tokens"] {
        body.as_object_mut().map(|o| o.remove(field));
    }
    body[call.output_field] = json!(call.budget_tokens);

    let json: Value = {
        let mut attempts = 0u8;
        loop {
            let mut http = call
                .agent
                .post(call.endpoint)
                .set("Content-Type", "application/json");
            if let Some(key) = call.api_key
                && !key.trim().is_empty()
            {
                http = http.set("Authorization", &format!("Bearer {}", key.trim()));
            }
            if let Some(session) = call.session_id.map(str::trim).filter(|s| !s.is_empty())
                && call.endpoint.to_ascii_lowercase().contains("commandcode")
            {
                http = http.set("CommandCode-Session-Id", session);
            }
            let resp = match http.send_json(body.clone()) {
                Ok(r) => r,
                Err(ureq::Error::Status(code, response)) => {
                    let raw = response.into_string().unwrap_or_default();
                    let detail = serde_json::from_str::<Value>(&raw)
                        .ok()
                        .and_then(|v| {
                            v.pointer("/error/message")
                                .and_then(Value::as_str)
                                .or_else(|| v.get("message").and_then(Value::as_str))
                                .or_else(|| v.get("detail").and_then(Value::as_str))
                                .map(str::to_string)
                        })
                        .unwrap_or_else(|| raw.trim().chars().take(800).collect());
                    let lower = detail.to_ascii_lowercase();
                    if code == 400 && attempts < 2 {
                        if lower.contains("reasoning") && body.get("reasoning_effort").is_some() {
                            body.as_object_mut().map(|o| o.remove("reasoning_effort"));
                            attempts += 1;
                            continue;
                        }
                        if (lower.contains("max_tokens")
                            || lower.contains("max_completion_tokens")
                            || lower.contains("max_output_tokens"))
                            && body.get(call.output_field).is_some()
                        {
                            // Field mismatch or unsupported cap: retry once
                            // without the explicit cap rather than dropping the
                            // whole compaction.
                            body.as_object_mut().map(|o| o.remove(call.output_field));
                            attempts += 1;
                            continue;
                        }
                    }
                    return Err(format!(
                        "compaction request failed: HTTP {code}{}",
                        if detail.is_empty() { String::new() } else { format!(": {detail}") }
                    ));
                }
                Err(e) => return Err(format!("compaction request failed: {e}")),
            };
            break resp
                .into_json::<Value>()
                .map_err(|e| format!("compaction response was not JSON: {e}"))?;
        }
    };
    let message = json
        .pointer("/choices/0/message")
        .ok_or("compaction response had no choices[0].message")?
        .clone();
    let finish_reason = json
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .trim()
        .to_ascii_lowercase();
    if matches!(
        finish_reason.as_str(),
        "length" | "max_tokens" | "max_output_tokens" | "token_limit"
    ) {
        return Err(format!(
            "compaction summary was cut off by the output token limit (finish_reason={finish_reason}); previous context kept"
        ));
    }
    if matches!(
        finish_reason.as_str(),
        "content_filter" | "refusal" | "error" | "safety"
    ) {
        return Err(format!(
            "compaction model stopped without a usable summary (finish_reason={finish_reason})"
        ));
    }
    if message
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty())
    {
        return Err("compaction model tried to call a tool instead of writing the checkpoint".into());
    }
    let text = extract_completion_text(&message).ok_or_else(|| {
        format!("compaction model returned no text (finish_reason={finish_reason})")
    })?;
    let usage = checkpoint_usage(json.get("usage"));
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
    Ok(CheckpointOutcome {
        summary: cleaned,
        usage,
        warm_prefix,
    })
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
        return crate::builtin::BuiltinModel::from_id(model_id)
            .map(|m| m.context_tokens() as u64)
            .unwrap_or(crate::builtin::BUILTIN_CTX as u64);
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
    fn budgets_trigger_at_80_percent_keep_bounded_tail_and_cap_summary() {
        assert_eq!(practical_context_window(1_000_000), 300_000);
        assert_eq!(practical_context_window(32_000), 32_000);
        assert_eq!(trigger_tokens(65_536), 52_428);
        assert_eq!(keep_recent_tokens(65_536), 10_485);
        assert_eq!(keep_recent_tokens(128_000), 20_480);
        assert_eq!(keep_recent_tokens(1_000_000), 24_000, "million-token windows keep a bounded tail");
        assert_eq!(keep_recent_tokens(8_000), 2_048);
        assert_eq!(summary_budget(65_536), 2048);
        assert_eq!(summary_budget(128_000), 4000);
        assert_eq!(summary_budget(1_000_000), 8192);
        assert_eq!(summary_budget(8_000), 1024);
        assert_eq!(summary_request_tokens(128_000), 8096);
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
        let checkpoint = checkpoint_message(&second);
        assert_eq!(checkpoint["role"], "user");
        assert!(is_checkpoint_message(&checkpoint));
        let content = checkpoint["content"].as_str().unwrap();
        assert!(content.starts_with("[Compacted context checkpoint"));
        assert!(content.contains("Checkpoint two"));
        assert!(!is_checkpoint_message(&text_msg("user", "ordinary request")));
        assert!(!is_checkpoint_message(&text_msg("assistant", content)));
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
        let outcome = request_checkpoint(CheckpointCall {
            agent: &agent,
            endpoint: &endpoint,
            model_id: "test-model",
            api_key: Some("top-secret-key"),
            is_builtin: false,
            local_chat_template: false,
            reasoning_effort: Some("low"),
            warm_body: None,
            output_field: "max_tokens",
            previous_summary: Some("Previous checkpoint: SECRET_OLD_FACT_42"),
            transcript: "### User\nRefactor the parser at src/parser.rs\n### Tool result (c1)\nall 17 tests passed",
            budget_tokens: 2048,
            session_id: None,
            cancel: &cancel,
        })
        .unwrap();
        assert_eq!(
            outcome.summary,
            "# Checkpoint\n- Active task: finish the migration.\n- Important path: src/main.rs"
        );
        assert!(!outcome.warm_prefix);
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
        assert_eq!(body["reasoning_effort"], "low");
        assert!(body.get("tools").is_none());
        let system = body["messages"][0]["content"].as_str().unwrap();
        let user = body["messages"][1]["content"].as_str().unwrap();
        assert!(system.contains("Preserve every user request"));
        assert!(user.contains("SECRET_OLD_FACT_42"));
        assert!(user.contains("src/parser.rs"));
        assert!(user.contains("all 17 tests passed"));
        assert!(user.contains("output only the checkpoint text"));
    }

    #[test]
    fn warm_prefix_summary_replays_exact_main_body_and_can_be_rejected_when_cut_off() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut captured = Vec::new();
            // First compaction attempt: output is cut off -> must be rejected.
            // Second attempt: valid complete checkpoint.
            for response in [
                json!({
                    "choices": [{
                        "message": {"role": "assistant", "content": "# Partial checkpoint that was cut"},
                        "finish_reason": "length"
                    }],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 4096, "prompt_tokens_details": {"cached_tokens": 700}}
                }),
                json!({
                    "choices": [{
                        "message": {"role": "assistant", "content": "# Warm checkpoint\n- everything preserved"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 42, "prompt_tokens_details": {"cached_tokens": 860}}
                }),
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                let mut data = Vec::new();
                let mut buf = [0u8; 8192];
                let (headers, body) = loop {
                    let n = stream.read(&mut buf).unwrap();
                    assert!(n > 0);
                    data.extend_from_slice(&buf[..n]);
                    let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") else { continue; };
                    let headers = String::from_utf8_lossy(&data[..pos]).to_string();
                    let length = headers.lines().find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse::<usize>().unwrap())
                    }).unwrap_or(0);
                    if data.len() >= pos + 4 + length {
                        let body: Value = serde_json::from_slice(&data[pos + 4..pos + 4 + length]).unwrap();
                        break (headers, body);
                    }
                };
                captured.push(body);
                let reply = response.to_string();
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", reply.len(), reply).unwrap();
                stream.flush().unwrap();
                let _ = headers;
            }
            captured
        });
        let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).build();
        let cancel = AtomicBool::new(false);
        let endpoint = format!("http://{addr}/v1/chat/completions");
        // This is the exact body that would be sent to the main model: same
        // system prompt, tools, cache keys and prefix messages.
        let prefix = vec![
            json!({"role":"system","content":"STATIC SYSTEM HEAD"}),
            json!({"role":"user","content":"RUNTIME SNAPSHOT"}),
            json!({"role":"user","content":"Fix the failing test"}),
            json!({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a.rs\"}"}}]}),
            json!({"role":"tool","tool_call_id":"c1","content":"fn test() { assert!(false); }"}),
        ];
        let tools = vec![json!({"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}})];
        let base_body = json!({
            "model":"deepseek/deepseek-v4.1-flash",
            "messages": prefix,
            "tools": tools,
            "stream": true,
            "stream_options": {"include_usage": true},
            "prompt_cache_key": "thr-abc",
            "max_completion_tokens": 32000,
            "reasoning_effort": "high"
        });
        let make_call = || CheckpointCall {
            agent: &agent,
            endpoint: &endpoint,
            model_id: "deepseek/deepseek-v4.1-flash",
            api_key: None,
            is_builtin: false,
            local_chat_template: false,
            reasoning_effort: Some("low"),
            warm_body: Some(&base_body),
            output_field: "max_completion_tokens",
            previous_summary: None,
            transcript: "",
            budget_tokens: 4096,
            session_id: None,
            cancel: &cancel,
        };
        let first = request_checkpoint(make_call()).unwrap_err();
        assert!(first.contains("cut off by the output token limit"), "{first}");
        let second = request_checkpoint(make_call()).unwrap();
        assert_eq!(second.summary, "# Warm checkpoint\n- everything preserved");
        assert!(second.warm_prefix);
        assert_eq!(second.usage.cached_tokens, Some(860));
        let captured = server.join().unwrap();
        assert_eq!(captured.len(), 2);
        let body = &captured[1];
        assert_eq!(body["stream"], false);
        assert_eq!(body["max_completion_tokens"], 4096);
        assert!(body.get("max_tokens").is_none());
        assert_eq!(body["prompt_cache_key"], "thr-abc");
        // The prefix (system, tools, cache fields, messages) is byte-identical
        // to the main request; only the compaction instruction is appended.
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), prefix.len() + 1);
        assert_eq!(&msgs[..prefix.len()], prefix.as_slice());
        let instruction = msgs.last().unwrap()["content"].as_str().unwrap();
        assert!(instruction.contains("CONTEXT CHECKPOINT COMPACTION"));
        assert_eq!(body["tools"], Value::Array(tools.clone()));
        assert_eq!(body["reasoning_effort"], "off", "summary does not spend reasoning tokens");
        assert!(body.get("stream_options").is_none(), "stream_options must be omitted for a non-streaming summary call");
    }

    #[test]
    fn bounded_transcript_clips_tools_thinking_and_total_size() {
        let big = "x".repeat(20_000);
        let messages = vec![
            text_msg("user", "Keep the exact constraint: no paywalls."),
            json!({"role":"assistant","reasoning_content":"SECRET_REASONING_TRACE","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"write_file","arguments":format!("{{\"content\":\"{big}\"}}")}}]}),
            json!({"role":"tool","tool_call_id":"c1","content":format!("HEAD_MARKER {big} TAIL_MARKER")}),
            text_msg("assistant", "Most recent finding: tests pass."),
        ];
        let out = render_transcript_bounded(&messages, 2000, 5000);
        assert!(out.len() <= 5000 + 300, "bounded output was {} bytes", out.len());
        assert!(!out.contains("SECRET_REASONING_TRACE"), "thinking must not bloat the fallback summary");
        assert!(out.contains("Keep the exact constraint"));
        assert!(out.contains("HEAD_MARKER"));
        assert!(out.contains("TAIL_MARKER"));
        assert!(out.contains("Most recent finding"));
        assert!(out.contains("omitted") || out.contains("truncated"));
    }

    #[test]
    fn dense_blobs_are_charged_conservatively_but_repeated_text_is_not() {
        let filler = format!("OLD_SETUP_MARKER: {}", "A".repeat(20_000));
        let filler_tokens = estimate_string_tokens(&filler);
        assert!(
            filler_tokens < filler.chars().count() as u64 / 2,
            "ordinary repeated prose must stay near the normal estimate: {filler_tokens}"
        );
        let base64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
            .repeat(200);
        let blob_tokens = estimate_string_tokens(&base64);
        assert!(
            blob_tokens > base64.chars().count() as u64 / 2,
            "dense encoded payloads must get a conservative token charge: {blob_tokens}"
        );
    }

    #[test]
    fn oversized_tool_results_are_clipped_before_estimation() {
        let big = format!(
            "{{\"content\":[{{\"text\":\"Captured the view\",\"type\":\"text\"}},{{\"data\":\"{}\"}}]}}",
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".repeat(2000)
        );
        let mut messages = vec![
            text_msg("user", "check the view"),
            json!({"role": "tool", "tool_call_id": "c1", "content": big.clone()}),
        ];
        let before = estimate_messages_tokens(&messages);
        assert!(clip_oversized_tool_results(&mut messages, 1, 2_048));
        let after = estimate_messages_tokens(&messages);
        let clipped = messages[1]["content"].as_str().unwrap();
        assert!(clipped.len() < big.len());
        assert!(clipped.contains("clipped"));
        assert!(after < before);
    }

    #[test]
    fn retained_tail_fitter_shrinks_an_oversized_newest_tool_group() {
        let huge = "DATA_HEAD ".to_string() + &"Z".repeat(200_000) + " DATA_TAIL";
        let mut messages = vec![
            text_msg("user", "keep this task"),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id":"c1","type":"function","function":{"name":"run_command","arguments":"{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": huge}),
        ];
        let before = estimate_messages_tokens(&messages);
        assert!(fit_tail_to_budget(&mut messages, 1, 4_000));
        let after = estimate_messages_tokens(&messages[1..]);
        assert!(after < before / 4, "tail should shrink sharply: {before} -> {after}");
        assert!(after <= 4_800, "fitted tail should respect the budget: {after}");
        let tail = messages[2]["content"].as_str().unwrap();
        assert!(tail.contains("DATA_HEAD"));
        assert!(tail.contains("DATA_TAIL"));
    }
}
