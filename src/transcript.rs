//! Cross-turn API transcript persistence for prompt-cache and continuity.
//!
//! The UI history (`store.json`) is a rendering log, not the exact wire format
//! sent to the provider. This module persists the per-thread API conversation
//! as it was actually replayed: assistant `reasoning_content`, `tool_calls`,
//! `tool` results, rolling checkpoint messages, and ordered multimodal content.
//! Replaying that transcript verbatim on the next turn lets providers reuse
//! their prompt cache instead of re-prefilling a rebuilt conversation.
//!
//! Invariants:
//! - Only conversation messages are stored. The system prompt and the volatile
//!   runtime-context snapshot/update messages are regenerated for every request
//!   and are filtered out before writing (and again on read, defensively).
//! - Unsupported binary attachments are never sent to a model that cannot view
//!   them. [`normalize_for_modalities`] strips them on load and leaves a short
//!   text note in their place, while the canonical file keeps the original
//!   parts so a later vision/video/audio-capable model can still see them.
//! - Tool output is stored verbatim; like the compaction archive, this is a
//!   local continuity record and performs no secret redaction.
//! - Writes are atomic (sibling temp file + rename) so a crash can never leave
//!   a half-written transcript that would later fail to parse.
//!
//! File: `<data_dir>/threads/<sanitized-thread-id>/api_transcript.json` with
//! shape `{"version":1,"messages":[<OpenAI chat messages>]}`.

use crate::config::{ModelModalities, data_dir};
use crate::skills::{RUNTIME_CONTEXT_MARKER, RUNTIME_UPDATE_MARKER};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const TRANSCRIPT_VERSION: u64 = 1;
const TRANSCRIPT_FILE_NAME: &str = "api_transcript.json";

/// Text inserted in place of binary attachments the selected model cannot see.
const OMITTED_MEDIA_NOTE: &str =
    "[Earlier image/video/audio attachment omitted: the selected model cannot view it.]";
/// Joins text parts when a parts array is flattened back to a plain string.
const TEXT_PART_JOINER: &str = "\n\n";

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Load the persisted API transcript for `thread_id`, normalized for the
/// selected model's input [`ModelModalities`].
///
/// Returns `None` when the thread id is empty, the file is missing or corrupt,
/// the version/shape is not recognized, or no persisted messages remain after
/// filtering and normalization. Never mutates the file on disk.
pub fn load(thread_id: &str, modalities: &ModelModalities) -> Option<Vec<Value>> {
    if thread_id.is_empty() {
        return None;
    }
    load_from(&transcript_path_for(thread_id), modalities)
}

/// Persist the API transcript for `thread_id`, replacing any previous file
/// atomically.
///
/// System and runtime-context messages are filtered out; every other message
/// is written exactly as given. An empty `thread_id` is a no-op that returns
/// `Ok(())` without touching the filesystem.
pub fn save(thread_id: &str, messages: &[Value]) -> Result<(), String> {
    if thread_id.is_empty() {
        return Ok(());
    }
    save_to(&transcript_path_for(thread_id), messages)
}

/// True when `msg` must never be persisted or replayed from a transcript.
///
/// This covers every `role == "system"` message (the system prompt is rebuilt
/// on each request) and any message whose string content starts with
/// [`RUNTIME_CONTEXT_MARKER`] or [`RUNTIME_UPDATE_MARKER`]. Only a leading
/// marker counts: ordinary conversation that merely quotes a marker later is
/// preserved. User, assistant, tool, checkpoint and other messages are kept.
pub fn is_runtime_message(msg: &Value) -> bool {
    if msg.get("role").and_then(Value::as_str) == Some("system") {
        return true;
    }
    match msg.get("content") {
        Some(Value::String(text)) => starts_with_runtime_marker(text),
        // Runtime snapshots are sent as plain strings today. Also recognize a
        // text-parts form so a future layout cannot leak them to disk.
        Some(Value::Array(parts)) => parts.iter().any(|part| {
            part.get("type").and_then(Value::as_str) == Some("text")
                && part
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(starts_with_runtime_marker)
        }),
        _ => false,
    }
}

/// Adapt persisted messages to the selected model's input capabilities.
///
/// Only messages whose `content` is an array of multimodal parts are touched;
/// every other message, and every other field on a touched message (`role`,
/// `tool_calls`, `tool_call_id`, `reasoning_content`, …), is preserved as-is.
///
/// - `text` parts are kept.
/// - `image_url` parts survive only when `modalities.image` is set; likewise
///   `video_url` needs `modalities.video` and `input_audio` needs
///   `modalities.audio`.
/// - Unknown/provider-specific part types are kept untouched rather than
///   silently discarded, and they prevent flattening the array.
/// - If any binary part was dropped, one [`OMITTED_MEDIA_NOTE`] is appended to
///   the first text part (or a new leading text part is added when the message
///   had none), so the model knows something was elided instead of silently
///   seeing a gap in the conversation.
/// - When no structured (non-text) parts remain, the array collapses to a
///   plain string joining its text parts, so text-only providers never receive
///   a parts array. When all attachments are supported, the array is left
///   byte-for-byte unchanged.
pub fn normalize_for_modalities(messages: Vec<Value>, modalities: &ModelModalities) -> Vec<Value> {
    messages
        .into_iter()
        .map(|message| normalize_message_for_modalities(message, modalities))
        .collect()
}

// ---------------------------------------------------------------------------
// Paths and sanitization
// ---------------------------------------------------------------------------

/// Map a thread id to one safe directory component. ASCII alphanumerics plus
/// `-`, `_` and `.` are kept; every other character becomes `_`.
///
/// Empty and all-dot names (`.`, `..`, `...`) map to `unknown`, so no thread id
/// can ever name the threads directory itself or a parent of it. Trailing dots
/// are rewritten to `_` because Windows strips them from path components,
/// which would otherwise let two different ids alias the same directory.
fn sanitize_thread_id(thread_id: &str) -> String {
    let cleaned: String = thread_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() || cleaned.chars().all(|c| c == '.') {
        return "unknown".to_string();
    }
    let trimmed = cleaned.trim_end_matches('.');
    if trimmed.len() == cleaned.len() {
        return cleaned;
    }
    let mut safe = trimmed.to_string();
    for _ in trimmed.len()..cleaned.len() {
        safe.push('_');
    }
    safe
}

fn transcript_path_for(thread_id: &str) -> PathBuf {
    data_dir()
        .join("threads")
        .join(sanitize_thread_id(thread_id))
        .join(TRANSCRIPT_FILE_NAME)
}

// ---------------------------------------------------------------------------
// Internal helpers (path-based so tests never touch the process environment)
// ---------------------------------------------------------------------------

fn starts_with_runtime_marker(text: &str) -> bool {
    text.starts_with(RUNTIME_CONTEXT_MARKER) || text.starts_with(RUNTIME_UPDATE_MARKER)
}

/// Read and normalize a transcript at an explicit path. Accepts the canonical
/// `{"version":1,"messages":[...]}` object and, gracefully, a bare array.
fn load_from(path: &Path, modalities: &ModelModalities) -> Option<Vec<Value>> {
    let text = fs::read_to_string(path).ok()?;
    let root: Value = serde_json::from_str(&text).ok()?;
    let messages = match root {
        Value::Array(messages) => messages,
        Value::Object(mut object) => {
            if object.get("version").and_then(Value::as_u64) != Some(TRANSCRIPT_VERSION) {
                return None;
            }
            object.remove("messages")?.as_array()?.clone()
        }
        _ => return None,
    };

    // Defense in depth: a hand-edited or legacy file must not replay a stale
    // system prompt or runtime snapshot even if one was somehow written.
    let persisted: Vec<Value> = messages
        .into_iter()
        .filter(|message| !is_runtime_message(message))
        .collect();
    if persisted.is_empty() {
        return None;
    }
    Some(normalize_for_modalities(persisted, modalities))
}

/// Filter and atomically write a transcript to an explicit path.
fn save_to(path: &Path, messages: &[Value]) -> Result<(), String> {
    let persisted: Vec<&Value> = messages
        .iter()
        .filter(|message| !is_runtime_message(message))
        .collect();
    let document = json!({
        "version": TRANSCRIPT_VERSION,
        "messages": persisted,
    });
    let text = serde_json::to_string_pretty(&document)
        .map_err(|e| format!("serialize transcript: {e}"))?;
    write_atomic(path, &text)
}

/// Write `text` to a unique sibling temp file, then rename it over `path`.
/// Creates missing parent directories first. The rename is the single publish
/// point: readers see either the old complete file or the new complete file.
fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)
        .map_err(|e| format!("create transcript directory {}: {e}", parent.display()))?;

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(TRANSCRIPT_FILE_NAME);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // Unique sibling temp name: concurrent saves of one thread never stage to
    // the same path, and same-directory renames are atomic on rename(2) and
    // MoveFileEx(MOVEFILE_REPLACE_EXISTING) on Windows.
    let temp = parent.join(format!(".{file_name}.{}.{nanos}.tmp", std::process::id()));
    if let Err(e) = fs::write(&temp, text.as_bytes()) {
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "write transcript temp file {}: {e}",
            temp.display()
        ));
    }
    if let Err(e) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(format!("commit transcript {}: {e}", path.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Modality normalization
// ---------------------------------------------------------------------------

fn normalize_message_for_modalities(mut message: Value, modalities: &ModelModalities) -> Value {
    let Some(Value::Array(parts)) = message.get("content").cloned() else {
        return message;
    };

    let mut kept: Vec<Value> = Vec::with_capacity(parts.len());
    // Index into `kept` of the first text part, if the message has one.
    let mut first_text: Option<usize> = None;
    let mut dropped_any = false;
    // True when at least one non-text part survives: a supported attachment or
    // an unknown provider-specific part. Such content must stay an array.
    let mut kept_non_text = false;

    for part in &parts {
        match part.get("type").and_then(Value::as_str) {
            Some("text") => {
                if first_text.is_none() {
                    first_text = Some(kept.len());
                }
                kept.push(part.clone());
            }
            Some(kind @ ("image_url" | "video_url" | "input_audio")) => {
                let supported = match kind {
                    "image_url" => modalities.image,
                    "video_url" => modalities.video,
                    "input_audio" => modalities.audio,
                    _ => false,
                };
                if supported {
                    kept_non_text = true;
                    kept.push(part.clone());
                } else {
                    dropped_any = true;
                }
            }
            _ => {
                // Unknown/provider-specific parts are never silently dropped:
                // keep them untouched and don't flatten around them.
                kept_non_text = true;
                kept.push(part.clone());
            }
        }
    }

    if !dropped_any {
        if kept_non_text {
            // Everything is viewable: leave the parts array exactly as stored
            // so the prompt prefix stays stable.
            return message;
        }
        // Pure text parts: flatten for providers that dislike arrays.
        set_content(&mut message, Value::String(join_text_parts(&kept)));
        return message;
    }

    // At least one attachment was omitted. Record that once in text so the
    // model isn't left wondering what the missing part referred to.
    match first_text {
        Some(index) => {
            if let Some(object) = kept[index].as_object_mut() {
                let existing = object
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                object.insert(
                    "text".to_string(),
                    Value::String(append_omission_note(&existing)),
                );
            }
        }
        None => {
            kept.insert(0, json!({ "type": "text", "text": OMITTED_MEDIA_NOTE }));
        }
    }

    if kept_non_text {
        set_content(&mut message, Value::Array(kept));
    } else {
        set_content(&mut message, Value::String(join_text_parts(&kept)));
    }
    message
}

fn append_omission_note(existing: &str) -> String {
    if existing.is_empty() {
        OMITTED_MEDIA_NOTE.to_string()
    } else {
        format!("{existing}{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
    }
}

fn join_text_parts(parts: &[Value]) -> String {
    parts
        .iter()
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join(TEXT_PART_JOINER)
}

fn set_content(message: &mut Value, content: Value) {
    if let Some(object) = message.as_object_mut() {
        object.insert("content".to_string(), content);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Unique temp file inside its own directory; the directory is removed on
    /// drop. Tests never mutate process environment variables.
    struct TempTranscript {
        dir: PathBuf,
        path: PathBuf,
    }

    impl TempTranscript {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "blackwall-transcript-test-{}-{}-{}-{}",
                std::process::id(),
                nanos,
                NEXT.fetch_add(1, Ordering::Relaxed),
                tag
            ));
            fs::create_dir_all(&dir).expect("create temp transcript dir");
            let path = dir.join(TRANSCRIPT_FILE_NAME);
            Self { dir, path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn read_raw(&self) -> String {
            fs::read_to_string(&self.path).expect("read transcript file")
        }
    }

    impl Drop for TempTranscript {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn text_only() -> ModelModalities {
        ModelModalities::text_only()
    }

    fn modalities(image: bool, video: bool, audio: bool) -> ModelModalities {
        ModelModalities {
            text: true,
            image,
            video,
            audio,
        }
    }

    fn image_attachment() -> Value {
        json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})
    }

    fn video_attachment() -> Value {
        json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,BBBB"}})
    }

    fn audio_attachment() -> Value {
        json!({"type": "input_audio", "input_audio": {"data": "CCCC", "format": "wav"}})
    }

    // -- save/load roundtrip -------------------------------------------------

    #[test]
    fn roundtrip_preserves_tool_calls_tool_results_and_reasoning() {
        let temp = TempTranscript::new("roundtrip");
        let messages = vec![
            json!({"role": "user", "content": "Refactor the parser and run its tests."}),
            json!({
                "role": "assistant",
                "content": Value::Null,
                "reasoning_content": "I should read the parser before editing it.",
                "tool_calls": [
                    {"id": "call_read_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/parser.rs\"}"}},
                    {"id": "call_test_2", "type": "function", "function": {"name": "run_command", "arguments": "{\"command\":\"cargo test parser\"}"}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "call_read_1", "content": "fn parse() {}"}),
            json!({"role": "tool", "tool_call_id": "call_test_2", "content": "3 passed"}),
            json!({
                "role": "assistant",
                "content": "The parser is refactored and all three tests pass.",
                "reasoning_content": "The tool result confirms it."
            }),
        ];

        save_to(temp.path(), &messages).expect("save transcript");
        let loaded = load_from(temp.path(), &text_only()).expect("load transcript");

        assert_eq!(loaded, messages, "roundtrip must be lossless");
        assert_eq!(loaded[1]["tool_calls"][0]["id"], "call_read_1");
        assert_eq!(
            loaded[1]["tool_calls"][1]["function"]["name"],
            "run_command"
        );
        assert_eq!(loaded[2]["tool_call_id"], "call_read_1");
        assert_eq!(loaded[3]["tool_call_id"], "call_test_2");
        assert_eq!(
            loaded[1]["reasoning_content"],
            "I should read the parser before editing it."
        );
        assert_eq!(
            loaded[4]["reasoning_content"],
            "The tool result confirms it."
        );
        assert!(loaded[1]["content"].is_null());

        let raw: Value = serde_json::from_str(&temp.read_raw()).unwrap();
        assert_eq!(raw["version"], 1);
        let object = raw.as_object().unwrap();
        assert_eq!(object.len(), 2, "file shape is exactly version + messages");
        assert_eq!(object["messages"].as_array().unwrap().len(), messages.len());
    }

    #[test]
    fn roundtrip_does_not_redact_tool_output_or_reasoning() {
        let temp = TempTranscript::new("no-redaction");
        let secret_like = "Authorization: Bearer sk-test-0123456789abcdef";
        let messages = vec![
            json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": format!("The header looked like {secret_like}"),
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "run_command", "arguments": "{\"command\":\"curl -H 'X-Test: 1' https://example.invalid\"}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": format!("request headers:\n{secret_like}")}),
        ];

        save_to(temp.path(), &messages).expect("save transcript");
        let loaded = load_from(temp.path(), &text_only()).expect("load transcript");
        assert_eq!(loaded, messages);
        assert_eq!(
            loaded[1]["content"],
            format!("request headers:\n{secret_like}")
        );
    }

    #[test]
    fn save_overwrites_previous_transcript_and_leaves_no_temp_file() {
        let temp = TempTranscript::new("overwrite");
        save_to(temp.path(), &[json!({"role": "user", "content": "first"})]).unwrap();
        save_to(temp.path(), &[json!({"role": "user", "content": "second"})]).unwrap();

        let loaded = load_from(temp.path(), &text_only()).unwrap();
        assert_eq!(loaded, vec![json!({"role": "user", "content": "second"})]);

        let names: Vec<String> = fs::read_dir(&temp.dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![TRANSCRIPT_FILE_NAME.to_string()],
            "temp file must be gone"
        );
    }

    #[test]
    fn save_creates_missing_parent_directories() {
        let temp = TempTranscript::new("mkdir");
        let nested = temp
            .dir
            .join("threads")
            .join("thr_nested")
            .join("api_transcript.json");

        save_to(&nested, &[json!({"role": "user", "content": "hello"})]).unwrap();

        assert!(nested.is_file());
        assert_eq!(
            load_from(&nested, &text_only()).unwrap(),
            vec![json!({"role": "user", "content": "hello"})]
        );
    }

    // -- runtime/system filtering -------------------------------------------

    #[test]
    fn is_runtime_message_flags_system_and_marker_prefixed_content_only() {
        assert!(is_runtime_message(
            &json!({"role": "system", "content": "anything"})
        ));
        assert!(is_runtime_message(
            &json!({"role": "system", "content": [{"type": "text", "text": "parts"}]})
        ));
        assert!(is_runtime_message(
            &json!({"role": "system", "tool_calls": []})
        ));
        assert!(is_runtime_message(&json!({
            "role": "user",
            "content": format!("{RUNTIME_CONTEXT_MARKER}\nThis snapshot describes the environment.")
        })));
        assert!(is_runtime_message(&json!({
            "role": "user",
            "content": format!("{RUNTIME_UPDATE_MARKER}\nWorkspace: C:\\work")
        })));
        // The marker rule applies regardless of role.
        assert!(is_runtime_message(&json!({
            "role": "assistant",
            "content": RUNTIME_UPDATE_MARKER
        })));
        // A parts-array snapshot is recognized too.
        assert!(is_runtime_message(&json!({
            "role": "user",
            "content": [{"type": "text", "text": format!("{RUNTIME_CONTEXT_MARKER}\nparts form")}]
        })));

        // Ordinary conversation, including quoted markers and the checkpoint.
        assert!(!is_runtime_message(
            &json!({"role": "user", "content": "hello"})
        ));
        assert!(!is_runtime_message(
            &json!({"role": "user", "content": format!("Please quote {RUNTIME_CONTEXT_MARKER} exactly.")})
        ));
        assert!(!is_runtime_message(
            &json!({"role": "assistant", "content": Value::Null})
        ));
        assert!(!is_runtime_message(
            &json!({"role": "assistant", "reasoning_content": "only thinking"})
        ));
        assert!(!is_runtime_message(&json!({
            "role": "user",
            "content": "[Compacted context checkpoint — earlier conversation and tool activity was compacted into the summary below.]\n\n# Summary\n- kept"
        })));
        assert!(!is_runtime_message(&json!({
            "role": "user",
            "content": [{"type": "text", "text": "hi"}, image_attachment()]
        })));
        assert!(!is_runtime_message(
            &json!({"role": "tool", "tool_call_id": "c", "content": "result"})
        ));
    }

    #[test]
    fn save_strips_system_and_runtime_context_but_keeps_checkpoint_and_tool_messages() {
        let temp = TempTranscript::new("strip");
        let runtime = format!("{RUNTIME_CONTEXT_MARKER}\nThis snapshot describes the environment.");
        let update = format!("{RUNTIME_UPDATE_MARKER}\nUpdated workspace values.");
        let quoted = format!("The log quoted {RUNTIME_CONTEXT_MARKER} in the middle.");
        let checkpoint = "[Compacted context checkpoint — earlier conversation and tool activity was compacted into the summary below.]\n\n# Summary\n- kept";
        let messages = vec![
            json!({"role": "system", "content": "You are Blackwall."}),
            json!({"role": "user", "content": "Fix the failing test."}),
            json!({"role": "user", "content": runtime}),
            json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": "Inspect first.",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"}}]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "test output"}),
            json!({"role": "user", "content": checkpoint}),
            json!({"role": "assistant", "content": "Fixed."}),
            json!({"role": "user", "content": update}),
            json!({"role": "user", "content": quoted}),
        ];

        save_to(temp.path(), &messages).unwrap();
        let raw = temp.read_raw();
        assert!(!raw.contains("You are Blackwall."));
        assert!(!raw.contains("This snapshot describes the environment."));
        assert!(!raw.contains("Updated workspace values."));

        let raw_json: Value = serde_json::from_str(&raw).unwrap();
        let persisted = raw_json["messages"].as_array().unwrap();
        assert_eq!(persisted.len(), 6, "3 of 9 messages are runtime/system");
        assert!(persisted.iter().all(|m| m["role"] != "system"));
        for message in persisted {
            let text = message["content"].as_str().unwrap_or("");
            assert!(
                !text.starts_with(RUNTIME_CONTEXT_MARKER),
                "runtime context leaked: {message}"
            );
            assert!(
                !text.starts_with(RUNTIME_UPDATE_MARKER),
                "runtime update leaked: {message}"
            );
        }

        let loaded = load_from(temp.path(), &text_only()).unwrap();
        let expected: Vec<Value> = [1usize, 3, 4, 5, 6, 8]
            .into_iter()
            .map(|index| messages[index].clone())
            .collect();
        assert_eq!(loaded, expected);
        assert_eq!(loaded[0]["content"], "Fix the failing test.");
        assert_eq!(loaded[1]["reasoning_content"], "Inspect first.");
        assert_eq!(loaded[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(loaded[2]["tool_call_id"], "call_1");
        assert_eq!(loaded[2]["content"], "test output");
        assert_eq!(loaded[3]["content"], checkpoint);
        assert_eq!(loaded[4]["content"], "Fixed.");
        assert_eq!(
            loaded[5]["content"], quoted,
            "marker quoted mid-message is ordinary text"
        );
    }

    #[test]
    fn save_with_only_system_and_runtime_messages_writes_empty_transcript_that_loads_as_none() {
        let temp = TempTranscript::new("empty");
        let messages = vec![
            json!({"role": "system", "content": "system prompt"}),
            json!({"role": "user", "content": format!("{RUNTIME_CONTEXT_MARKER}\nsnapshot")}),
            json!({"role": "user", "content": format!("{RUNTIME_UPDATE_MARKER}\nupdate")}),
        ];

        save_to(temp.path(), &messages).unwrap();
        let raw: Value = serde_json::from_str(&temp.read_raw()).unwrap();
        assert_eq!(raw["version"], 1);
        assert_eq!(raw["messages"].as_array().unwrap().len(), 0);
        assert!(load_from(temp.path(), &text_only()).is_none());

        save_to(temp.path(), &[]).unwrap();
        assert!(load_from(temp.path(), &text_only()).is_none());
    }

    #[test]
    fn load_filters_system_and_runtime_messages_from_hand_edited_files() {
        let temp = TempTranscript::new("legacy");
        let file = json!({
            "version": 1,
            "messages": [
                {"role": "system", "content": "old system prompt"},
                {"role": "user", "content": format!("{RUNTIME_CONTEXT_MARKER}\nold workspace")},
                {"role": "user", "content": "real user message"},
                {"role": "user", "content": format!("{RUNTIME_UPDATE_MARKER}\nolder update")},
                {"role": "assistant", "content": "real answer"}
            ]
        });
        fs::write(temp.path(), serde_json::to_string(&file).unwrap()).unwrap();

        let loaded = load_from(temp.path(), &text_only()).unwrap();
        assert_eq!(
            loaded,
            vec![
                json!({"role": "user", "content": "real user message"}),
                json!({"role": "assistant", "content": "real answer"}),
            ]
        );

        // A file left with nothing but runtime/system messages is not a transcript.
        let only_runtime = json!({
            "version": 1,
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": format!("{RUNTIME_CONTEXT_MARKER}\nx")}
            ]
        });
        fs::write(temp.path(), serde_json::to_string(&only_runtime).unwrap()).unwrap();
        assert!(load_from(temp.path(), &text_only()).is_none());
    }

    // -- corrupt / missing / alternate shapes --------------------------------

    #[test]
    fn missing_corrupt_and_wrong_shape_files_return_none() {
        let temp = TempTranscript::new("corrupt");
        assert!(
            load_from(temp.path(), &text_only()).is_none(),
            "missing file"
        );

        let wrong_shapes = [
            "",
            "{not json",
            "null",
            "42",
            "\"string\"",
            "[]",
            "{}",
            r#"{"version":1}"#,
            r#"{"version":1,"messages":"nope"}"#,
            r#"{"version":1,"messages":{}}"#,
            r#"{"version":1,"messages":[]}"#,
            r#"{"version":2,"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"version":0,"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"version":"1","messages":[{"role":"user","content":"x"}]}"#,
            r#"{"messages":[{"role":"user","content":"x"}]}"#,
            r#"[{"role":"system","content":"only system"}]"#,
        ];
        for raw in wrong_shapes {
            fs::write(temp.path(), raw).unwrap();
            assert!(
                load_from(temp.path(), &text_only()).is_none(),
                "expected None for {raw:?}"
            );
        }

        // Invalid UTF-8 is treated as corruption, not a panic.
        fs::write(temp.path(), [0xff, 0xfe, 0x00, 0x7b]).unwrap();
        assert!(load_from(temp.path(), &text_only()).is_none());

        // Sanity: a valid minimal canonical file really does load from this path.
        fs::write(
            temp.path(),
            r#"{"version":1,"messages":[{"role":"user","content":"ok"}]}"#,
        )
        .unwrap();
        assert_eq!(
            load_from(temp.path(), &text_only()).unwrap(),
            vec![json!({"role": "user", "content": "ok"})]
        );
    }

    #[test]
    fn load_accepts_bare_array_and_normalizes_for_modalities() {
        let temp = TempTranscript::new("bare");
        let bare = json!([
            {"role": "user", "content": [{"type": "text", "text": "Look"}, image_attachment()]},
            {"role": "assistant", "content": "I see it."}
        ]);
        fs::write(temp.path(), serde_json::to_string(&bare).unwrap()).unwrap();

        let text = load_from(temp.path(), &text_only()).unwrap();
        assert_eq!(text.len(), 2);
        assert_eq!(
            text[0]["content"],
            format!("Look{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
        );
        assert_eq!(text[1]["content"], "I see it.");

        let vision = load_from(temp.path(), &modalities(true, false, false)).unwrap();
        assert_eq!(
            vision[0]["content"], bare[0]["content"],
            "supported image array unchanged"
        );
    }

    // -- modality normalization ----------------------------------------------

    #[test]
    fn normalize_drops_unsupported_binary_parts_and_notes_it() {
        let messages = vec![
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    image_attachment()
                ],
                "name": "alice",
                "extra": {"keep": true}
            }),
            json!({"role": "user", "content": [video_attachment()]}),
            json!({
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I can hear the tone."},
                    audio_attachment()
                ],
                "reasoning_content": "thinking",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]
            }),
        ];

        let normalized = normalize_for_modalities(messages, &text_only());

        // First text part gets the note appended; other fields are untouched.
        assert_eq!(
            normalized[0]["content"],
            format!("What is in this picture?{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
        );
        assert_eq!(normalized[0]["role"], "user");
        assert_eq!(normalized[0]["name"], "alice");
        assert_eq!(normalized[0]["extra"]["keep"], true);
        assert!(
            normalized[0]["content"].is_string(),
            "text-only collapses to a plain string"
        );

        // A message with no text part gets one containing just the note.
        assert_eq!(normalized[1]["content"], OMITTED_MEDIA_NOTE);
        assert!(normalized[1]["content"].is_string());

        // Assistant tool_calls / reasoning survive while binary content is noted.
        assert_eq!(
            normalized[2]["content"],
            format!("I can hear the tone.{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
        );
        assert_eq!(normalized[2]["reasoning_content"], "thinking");
        assert_eq!(normalized[2]["tool_calls"][0]["id"], "call_1");

        let rendered = Value::Array(normalized.clone()).to_string();
        assert!(
            !rendered.contains("data:image"),
            "image payload leaked: {rendered}"
        );
        assert!(
            !rendered.contains("data:video"),
            "video payload leaked: {rendered}"
        );
        assert!(
            !rendered.contains("\"input_audio\""),
            "audio payload leaked: {rendered}"
        );
        assert!(!rendered.contains("\"image_url\""));
        assert!(!rendered.contains("\"video_url\""));
    }

    #[test]
    fn normalize_keeps_supported_image_arrays_unchanged() {
        let original = json!({
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Here is the diagram."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}}
            ],
            "reasoning_content": "Draw it.",
            "tool_calls": [{"id": "call_draw", "type": "function", "function": {"name": "draw", "arguments": "{}"}}]
        });

        let vision =
            normalize_for_modalities(vec![original.clone()], &modalities(true, false, false));
        assert_eq!(
            vision[0], original,
            "image-capable model sees the array byte-for-byte"
        );
        assert!(vision[0]["content"].is_array());
        assert_eq!(vision[0]["content"].as_array().unwrap().len(), 2);
        assert_eq!(vision[0]["content"][0]["text"], "Here is the diagram.");
        assert_eq!(
            vision[0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AAAA"
        );
        assert_eq!(vision[0]["tool_calls"], original["tool_calls"]);
        assert_eq!(vision[0]["reasoning_content"], "Draw it.");

        // The same message on a text-only model is flattened and noted while
        // every non-content field is preserved.
        let blind = normalize_for_modalities(vec![original.clone()], &text_only());
        assert_eq!(
            blind[0]["content"],
            format!("Here is the diagram.{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
        );
        assert_eq!(blind[0]["role"], "assistant");
        assert_eq!(blind[0]["tool_calls"], original["tool_calls"]);
        assert_eq!(blind[0]["reasoning_content"], "Draw it.");
    }

    #[test]
    fn normalize_supports_video_and_audio_modalities_independently() {
        let source = json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these."},
                image_attachment(),
                video_attachment(),
                audio_attachment()
            ]
        });

        // Image only: array remains, video/audio dropped and noted once.
        let image_only =
            normalize_for_modalities(vec![source.clone()], &modalities(true, false, false));
        let parts = image_only[0]["content"]
            .as_array()
            .expect("image keeps array");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(
            parts[0]["text"],
            format!("Compare these.{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
        );
        assert_eq!(parts[1]["type"], "image_url");
        assert!(!image_only[0]["content"].to_string().contains("video_url"));
        assert!(!image_only[0]["content"].to_string().contains("input_audio"));

        // Video only: video survives, image/audio dropped and noted once.
        let video_only =
            normalize_for_modalities(vec![source.clone()], &modalities(false, true, false));
        let parts = video_only[0]["content"]
            .as_array()
            .expect("video keeps array");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1]["type"], "video_url");
        assert_eq!(
            parts[0]["text"],
            format!("Compare these.{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
        );
        assert_eq!(
            parts[0]["text"]
                .as_str()
                .unwrap()
                .matches(OMITTED_MEDIA_NOTE)
                .count(),
            1,
            "one note even when two attachments were dropped"
        );

        // Audio only: audio survives, image/video dropped and noted.
        let audio_only =
            normalize_for_modalities(vec![source.clone()], &modalities(false, false, true));
        let parts = audio_only[0]["content"]
            .as_array()
            .expect("audio keeps array");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1]["type"], "input_audio");
        assert_eq!(parts[1]["input_audio"]["format"], "wav");
        assert!(!audio_only[0]["content"].to_string().contains("image_url"));
        assert!(!audio_only[0]["content"].to_string().contains("video_url"));

        // Everything supported: untouched, no note.
        let all = normalize_for_modalities(vec![source.clone()], &modalities(true, true, true));
        assert_eq!(all[0], source);
        assert_eq!(all[0]["content"].as_array().unwrap().len(), 4);
        assert!(!all[0]["content"].to_string().contains("omitted"));
    }

    #[test]
    fn normalize_without_any_text_part_adds_note_and_keeps_supported_attachment() {
        let source = json!({
            "role": "user",
            "content": [image_attachment(), audio_attachment()]
        });
        let image_only = normalize_for_modalities(vec![source], &modalities(true, false, false));
        let parts = image_only[0]["content"]
            .as_array()
            .expect("image keeps array");
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts[0],
            json!({"type": "text", "text": OMITTED_MEDIA_NOTE})
        );
        assert_eq!(parts[1]["type"], "image_url");
    }

    #[test]
    fn normalize_collapses_text_only_arrays_to_plain_strings() {
        let multi = json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "first line"},
                {"type": "text", "text": "second line"}
            ]
        });
        let single = json!({
            "role": "assistant",
            "content": [{"type": "text", "text": "Only text."}],
            "reasoning_content": "keep me",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]
        });

        for cap in [text_only(), modalities(true, true, true)] {
            let out = normalize_for_modalities(vec![multi.clone(), single.clone()], &cap);
            assert_eq!(out[0]["content"], "first line\n\nsecond line");
            assert!(out[0]["content"].is_string());
            assert_eq!(out[1]["content"], "Only text.");
            assert!(out[1]["content"].is_string());
            assert_eq!(out[1]["reasoning_content"], "keep me");
            assert_eq!(out[1]["tool_calls"][0]["id"], "call_1");
        }

        // An empty parts array has no structured parts and flattens to "".
        let empty_parts = json!({"role": "user", "content": []});
        let out = normalize_for_modalities(vec![empty_parts], &text_only());
        assert_eq!(out[0]["content"], "");
        assert!(out[0]["content"].is_string());
    }

    #[test]
    fn normalize_leaves_non_array_content_and_unknown_parts_alone() {
        let untouched = vec![
            json!({"role": "system", "content": "plain system"}),
            json!({"role": "user", "content": "plain user"}),
            json!({"role": "assistant", "content": Value::Null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "plain tool output"}),
            json!({"role": "assistant", "reasoning_content": "no content field at all"}),
            json!({"role": "user", "content": {"unexpected": ["object", "shape"]}}),
        ];
        for cap in [text_only(), modalities(true, true, true)] {
            let out = normalize_for_modalities(untouched.clone(), &cap);
            assert_eq!(out, untouched);
        }

        // Unknown/provider-specific parts are preserved rather than dropped or
        // flattened away, even on a text-only model.
        let custom = json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "attached custom data"},
                {"type": "custom_attachment", "payload": {"x": 1}}
            ]
        });
        let out = normalize_for_modalities(vec![custom.clone()], &text_only());
        assert_eq!(out[0], custom);
        assert!(out[0]["content"].is_array());
    }

    // -- cross-turn replay ---------------------------------------------------

    #[test]
    fn saved_multimodal_history_is_replayed_without_unsupported_media() {
        let temp = TempTranscript::new("cross-turn");
        let messages = vec![
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "What does this chart show?"},
                    image_attachment(),
                    audio_attachment()
                ]
            }),
            json!({"role": "assistant", "content": "It shows revenue rising."}),
        ];

        save_to(temp.path(), &messages).unwrap();
        let saved_raw = fs::read_to_string(temp.path()).unwrap();
        assert!(
            saved_raw.contains("data:image/png;base64,AAAA"),
            "save keeps the original attachment"
        );
        assert!(
            saved_raw.contains("\"input_audio\""),
            "save keeps the original audio part"
        );

        // Text-only model: unsupported attachments are dropped and noted.
        let blind = load_from(temp.path(), &ModelModalities::text_only()).unwrap();
        assert_eq!(
            blind[0]["content"],
            format!("What does this chart show?{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
        );
        assert_eq!(blind[1], messages[1]);

        // Image-capable model: the image survives as an array part, audio is noted.
        let vision = load_from(temp.path(), &modalities(true, false, false)).unwrap();
        let parts = vision[0]["content"]
            .as_array()
            .expect("image kept in array");
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts[0]["text"],
            format!("What does this chart show?{TEXT_PART_JOINER}{OMITTED_MEDIA_NOTE}")
        );
        assert_eq!(parts[1]["type"], "image_url");

        // Loading never rewrites the canonical transcript, so a later model that
        // accepts every modality still gets the original untouched history.
        assert_eq!(fs::read_to_string(temp.path()).unwrap(), saved_raw);
        let everything = load_from(temp.path(), &modalities(true, true, true)).unwrap();
        assert_eq!(everything, messages);
    }

    // -- sanitizer / paths ---------------------------------------------------

    #[test]
    fn sanitizer_keeps_safe_thread_ids_and_neutralizes_path_tricks() {
        assert_eq!(sanitize_thread_id("thr-abc_12"), "thr-abc_12");
        assert_eq!(sanitize_thread_id("thr-abc_12.v2"), "thr-abc_12.v2");
        assert_eq!(sanitize_thread_id("thread.with.dots"), "thread.with.dots");
        assert_eq!(sanitize_thread_id(".hidden"), ".hidden");
        assert_eq!(sanitize_thread_id("../x"), ".._x");
        assert_eq!(sanitize_thread_id("..\\..\\x"), ".._.._x");
        assert_eq!(
            sanitize_thread_id("a/b\\c:d*e?f\"g<h>i|j k"),
            "a_b_c_d_e_f_g_h_i_j_k"
        );
        assert_eq!(
            sanitize_thread_id("thr-\u{00e9}"),
            "thr-_",
            "non-ASCII maps to _"
        );
        assert_eq!(sanitize_thread_id("line\nbreak"), "line_break");

        // Empty or all-dot ids never stay as a special path component.
        for bad in ["", ".", "..", "...", "...."] {
            let safe = sanitize_thread_id(bad);
            assert_eq!(safe, "unknown", "{bad:?} must map to the fallback name");
            assert!(!safe.is_empty());
            assert!(!safe.chars().all(|c| c == '.'));
            assert!(!safe.contains('/') && !safe.contains('\\'));
        }

        // Windows strips trailing dots from path components; rewrite them so
        // distinct ids cannot alias the same directory.
        assert_eq!(sanitize_thread_id("abc."), "abc_");
        assert_eq!(sanitize_thread_id("abc.."), "abc__");
    }

    #[test]
    fn transcript_paths_stay_inside_the_threads_directory() {
        let root = data_dir().join("threads");
        for id in [
            "thr-abc_12",
            "../x",
            "..\\..\\x",
            "..",
            ".",
            "",
            "a/b",
            "a\\b",
            "abc.",
        ] {
            let path = transcript_path_for(id);
            assert!(
                path.starts_with(&root),
                "{id:?} escaped the threads dir: {}",
                path.display()
            );
            assert_eq!(
                path.file_name().and_then(|name| name.to_str()),
                Some(TRANSCRIPT_FILE_NAME)
            );
            let component = path
                .parent()
                .and_then(|parent| parent.file_name())
                .and_then(|name| name.to_str())
                .expect("thread directory component");
            assert!(!component.is_empty());
            assert!(component != "." && component != "..");
            assert!(!component.contains('/') && !component.contains('\\'));
            assert!(
                path.components()
                    .all(|c| !matches!(c, std::path::Component::ParentDir)),
                "ParentDir in {}",
                path.display()
            );
        }
        // A traversal-looking id becomes a harmless child of threads/.
        assert_eq!(
            transcript_path_for("../x"),
            root.join(".._x").join(TRANSCRIPT_FILE_NAME)
        );
        assert_eq!(
            transcript_path_for(".."),
            root.join("unknown").join(TRANSCRIPT_FILE_NAME)
        );
    }

    #[test]
    fn empty_thread_id_saves_nothing_and_loads_nothing() {
        let messages = vec![json!({"role": "user", "content": "must not be written"})];
        assert!(load("", &text_only()).is_none());
        assert!(save("", &messages).is_ok());
        assert!(load("", &modalities(true, true, true)).is_none());
    }
}
