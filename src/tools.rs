use crate::skills::truncate_utf8;
use serde_json::{json, Value};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const MAX_READ_LINES: usize = 250;
const MAX_READ_BYTES: usize = 16_000;
const MAX_READ_FILE_BYTES: u64 = 10 * 1024 * 1024;
const MAX_SEARCH_FILE_BYTES: u64 = 2 * 1024 * 1024;

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "__pycache__",
    ".next",
    ".cache",
    ".idea",
    ".vscode",
];

/// Canonical built-in tool schema kept compact to minimize per-turn input
/// tokens and preserve KV prefix caching.
pub fn builtin_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 file with line numbers. Use start_line/end_line for large files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer", "description": "1-based" },
                        "end_line": { "type": "integer", "description": "1-based inclusive" }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact text in an existing file. Prefer over write_file for edits.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "old_text": { "type": "string", "description": "Unique text to replace" },
                        "new_text": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    },
                    "required": ["path", "old_text", "new_text"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a full file (creates parent dirs).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search text across workspace files, returning path:line matches.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string" },
                        "glob": { "type": "string", "description": "e.g. *.rs" },
                        "case_sensitive": { "type": "boolean" },
                        "max_results": { "type": "integer" }
                    },
                    "required": ["pattern"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "find_files",
                "description": "List or find workspace files (max_depth=1 acts like list_dir).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "pattern": { "type": "string", "description": "Name or glob filter" },
                        "max_depth": { "type": "integer" },
                        "max_results": { "type": "integer" }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Run a shell command in the workspace and return exit code and output. Large output is capped inline; the full text is saved to a file named in the notice.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "cwd": { "type": "string" },
                        "timeout_secs": { "type": "integer", "description": "Optional wall-clock timeout in seconds; omit for no timeout (cancel to stop)." }
                    },
                    "required": ["command"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search web/docs/code/science/news; auto-reads top page (fetch_top: 0-2, default 1).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "profile": { "type": "string", "enum": ["balanced", "web", "code", "science", "news", "reference"] },
                        "freshness": { "type": "string", "enum": ["day", "week", "month", "year"] },
                        "domain": { "type": "string" },
                        "max_results": { "type": "integer" },
                        "fetch_top": { "type": "integer" }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch a URL as readable text (cached; supports query focus and offset).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" },
                        "query": { "type": "string" },
                        "offset": { "type": "integer" },
                        "max_chars": { "type": "integer" }
                    },
                    "required": ["url"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_mcp",
                "description": "Manage Blackwall's own MCP servers live, with no restart. list; add/update (name, command, args, enabled); remove; enable/disable; reload (name optional, force-restarts a server to pick up changes). Changes persist to Blackwall's config and the registry reloads immediately, so newly added mcp__server__tool tools are callable on your next step.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "add", "update", "remove", "enable", "disable", "reload"] },
                        "name": { "type": "string", "description": "Server name: 1-48 letters/digits/_/-/. (no __)" },
                        "command": { "type": "string", "description": "Executable only, e.g. npx.cmd, uvx, node, python (not a full shell command line)" },
                        "args": { "type": "array", "items": { "type": "string" }, "description": "One argument per element, e.g. [\"-y\", \"@playwright/mcp@latest\"]" },
                        "env": { "type": "object", "additionalProperties": { "type": "string" }, "description": "Extra environment variables for the server process, e.g. {\"GITHUB_TOKEN\":\"...\"}. On update this replaces the server's env map." },
                        "enabled": { "type": "boolean", "description": "Whether the server runs (default true on add)" }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_skills",
                "description": "Manage Blackwall's own persistent skills live, no restart. Skills are listed in a compact runtime catalog; full instructions load on demand via action=get. list all skills (builtin/project/configured/managed with enabled/path/description/source); get content; add a skill from Markdown `content` or a GitHub/raw `url`; update it; remove it; enable/disable it; reload rescans. Only origin=managed skills are writable. Prefer concise self-contained SKILL.md under 6000 bytes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "get", "add", "update", "remove", "enable", "disable", "reload"] },
                        "name": { "type": "string", "description": "Skill name: 1-64 ASCII letters/digits/_/-/.; for add can be derived from content frontmatter or URL" },
                        "content": { "type": "string", "description": "Full SKILL.md Markdown (YAML frontmatter with name/description recommended). Use for add/update." },
                        "url": { "type": "string", "description": "HTTP(S) URL to a raw Markdown SKILL.md; github.com/.../blob/... URLs are converted to raw automatically. Use instead of content for add/update." },
                        "source": { "type": "string", "description": "Optional attribution URL stored with the skill (does not fetch)." },
                        "enabled": { "type": "boolean", "description": "Whether the managed skill is enabled (default true on add)." }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "model3d",
                "description": "Native 3D modeling/rendering/animation engine. action=spec (topic?) returns the compact DSL spec; eval (source or path, vars, out, render, preview, last, frames, fps) builds parts, returns per-part checks (WT=watertight, vol, bbox) and writes GLB/STL/OBJ/PNG/GIF; batch (scripts{name:source}, sets[vars], out_dir, ext) builds many variants in one call; inspect (path) reports a mesh file; texture (kind, out, size, seed) bakes color+normal+roughness PNGs. Call spec first if unsure of the DSL.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["spec", "eval", "batch", "inspect", "texture"] },
                        "topic": { "type": "string", "description": "spec topic: core|materials|anim|scene|ops" },
                        "source": { "type": "string", "description": "DSL script (eval/batch)" },
                        "path": { "type": "string", "description": "script or mesh path (eval/inspect)" },
                        "vars": { "type": "object", "description": "top-level var overrides {name: value}" },
                        "out": { "type": "string", "description": "output file .glb/.stl/.obj (eval)" },
                        "render": { "type": ["string", "boolean"], "description": "PNG/GIF output path, or true for a preview next to out/script" },
                        "preview": { "type": "boolean", "description": "fast low-res render (480px, 8 spp)" },
                        "last": { "type": "boolean", "description": "export only the last part (default: whole scene)" },
                        "frames": { "type": "integer", "description": "animation frames (re-runs script with t/frame set)" },
                        "fps": { "type": "integer" },
                        "scripts": { "type": "object", "description": "batch: {name: source}" },
                        "sets": { "type": "array", "description": "batch: list of vars objects" },
                        "out_dir": { "type": "string" },
                        "ext": { "type": "string", "description": "batch export extension: glb|stl|obj" },
                        "kind": { "type": "string", "description": "texture shader kind (wood, marble, brick, noise...)" },
                        "size": { "type": "integer", "description": "texture/render size" },
                        "seed": { "type": "number" }
                    },
                    "required": ["action"]
                }
            }
        }),
    ]
}

pub fn is_read_only_tool(name: &str) -> bool {
    matches!(
        name,
        "read_file"
            | "search_files"
            | "find_files"
            | "list_dir"
            | "web_search"
            | "web_fetch"
            | "view_media_frames"
    )
}

/// Tool definition for the frames tool, only offered to models that can see
/// images but cannot take video natively (kept out of [`builtin_tools`] so
/// other models never pay its schema tokens).
pub fn view_frames_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "view_media_frames",
            "description": "View a video or animated GIF by extracting still frames (uniform over [start,end) seconds, default whole file). Returns the frames as images in order with their timestamps. Use this to understand video content when you cannot take video input directly, then call again with a narrower start/end window for detail.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to the video/GIF attachment (as given in the message)" },
                    "count": { "type": "integer", "description": "Frames to extract, 1-24 (default 8)" },
                    "start": { "type": "number", "description": "Window start in seconds (default 0)" },
                    "end": { "type": "number", "description": "Window end in seconds (default: duration)" }
                },
                "required": ["path"]
            }
        }
    })
}

pub fn format_tool_event(name: &str, args: &Value) -> String {
    let short_path = |key: &str| {
        args.get(key)
            .and_then(Value::as_str)
            .map(basename_or_short)
            .unwrap_or(".")
    };
    match name {
        "read_file" => {
            let p = short_path("path");
            match (
                args.get("start_line").and_then(Value::as_u64),
                args.get("end_line").and_then(Value::as_u64),
            ) {
                (Some(s), Some(e)) => format!("Read {p} ({s}-{e})"),
                (Some(s), None) => format!("Read {p} ({s}+)"),
                _ => format!("Read {p}"),
            }
        }
        "edit_file" => format!("Edited {}", short_path("path")),
        "write_file" => format!("Wrote {}", short_path("path")),
        "find_files" | "list_dir" => match args.get("pattern").and_then(Value::as_str) {
            Some(pat) if !pat.trim().is_empty() => format!("Found files ({pat})"),
            _ => format!("Listed {}", short_path("path")),
        },
        "search_files" => {
            let pat = args.get("pattern").and_then(Value::as_str).unwrap_or("");
            format!("Searched: {}", clip_label(pat, 36))
        }
        "run_command" => {
            let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
            format!("Ran: {}", clip_label(cmd, 42))
        }
        "web_search" => {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("");
            format!("Searched web: {}", clip_label(q, 38))
        }
        "view_media_frames" => {
            let p = short_path("path");
            match args.get("count").and_then(Value::as_u64) {
                Some(c) => format!("Viewed {p} frames ({c})"),
                None => format!("Viewed {p} frames"),
            }
        }
        "web_fetch" => {
            let u = args.get("url").and_then(Value::as_str).unwrap_or("");
            let trimmed = u
                .strip_prefix("https://")
                .or_else(|| u.strip_prefix("http://"))
                .unwrap_or(u);
            format!("Fetched: {}", clip_label(trimmed, 42))
        }
        "manage_mcp" => {
            let act = args.get("action").and_then(Value::as_str).unwrap_or("list");
            match args.get("name").and_then(Value::as_str) {
                Some(n) if !n.trim().is_empty() => format!("MCP {act}: {}", clip_label(n, 32)),
                _ => format!("MCP {act}"),
            }
        }
        "manage_skills" => {
            let act = args.get("action").and_then(Value::as_str).unwrap_or("list");
            match args.get("name").and_then(Value::as_str) {
                Some(n) if !n.trim().is_empty() => format!("Skill {act}: {}", clip_label(n, 32)),
                _ => format!("Skills {act}"),
            }
        }
        "model3d" => {
            let act = args.get("action").and_then(Value::as_str).unwrap_or("spec");
            match act {
                "spec" => "3D spec".to_string(),
                "inspect" => format!("Inspected {}", short_path("path")),
                "texture" => "Baked 3D texture".to_string(),
                "batch" => "Built 3D batch".to_string(),
                _ => {
                    let o = args.get("out").and_then(Value::as_str).unwrap_or("");
                    if o.is_empty() {
                        "Built 3D model".to_string()
                    } else {
                        format!("Built {}", basename_or_short(o))
                    }
                }
            }
        }
        other => format!("Ran {other}"),
    }
}

fn basename_or_short(p: &str) -> &str {
    Path::new(p)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(p)
}

fn clip_label(s: &str, max_chars: usize) -> String {
    let one_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.chars().count() <= max_chars {
        return one_line;
    }
    let mut out: String = one_line.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// Per-turn state for the empty-web-search hint. Repeated tool calls are never
/// deduplicated or blocked: every call the model makes is honored.
#[derive(Debug, Default)]
pub struct ToolSession {
    consecutive_empty_searches: usize,
}

impl ToolSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_outcome(&mut self, name: &str, outcome: &mut ExecOutcome) {
        if !outcome.ok {
            return;
        }
        if name == "web_search"
            && let Some(count) = outcome.search_count {
                if count == 0 && !outcome.search_all_failed {
                    self.consecutive_empty_searches += 1;
                    let note = if self.consecutive_empty_searches == 1 {
                        "\n[No results. Try one broader query or check local files; do not guess.]"
                    } else {
                        "\n[Still 0 results. Stop searching for this term and tell the user clearly that no verified source was found—do not guess or fabricate details.]"
                    };
                    outcome.output.push_str(note);
                } else if count > 0 {
                    self.consecutive_empty_searches = 0;
                }
            }
    }
}

/// A still image produced by a tool (e.g. an extracted video frame) for the
/// harness to attach to the tool-result message when the model can see.
#[derive(Debug, Clone)]
pub struct MediaImage {
    pub path: PathBuf,
    pub caption: String,
}

#[derive(Debug, Clone)]
pub struct ExecOutcome {
    pub ok: bool,
    pub output: String,
    pub read_range: Option<(usize, usize)>,
    pub search_count: Option<usize>,
    pub search_all_failed: bool,
    pub images: Vec<MediaImage>,
}

impl ExecOutcome {
    fn ok(output: String) -> Self {
        Self {
            ok: true,
            output,
            read_range: None,
            search_count: None,
            search_all_failed: false,
            images: Vec::new(),
        }
    }

    fn err(msg: String) -> Self {
        Self {
            ok: false,
            output: format!("error: {msg}"),
            read_range: None,
            search_count: None,
            search_all_failed: false,
            images: Vec::new(),
        }
    }
}

fn resolve_path(project_dir: &str, p: &str) -> PathBuf {
    let path = Path::new(p);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        Path::new(project_dir).join(path)
    }
}

/// Execute a built-in tool without per-turn bookkeeping (safe for parallel read-only calls).
pub fn exec_builtin_raw(
    name: &str,
    args: &Value,
    project_dir: &str,
    cancel: &AtomicBool,
) -> ExecOutcome {
    let res = match name {
        "read_file" => return tool_read_file(args, project_dir),
        "edit_file" => tool_edit_file(args, project_dir),
        "write_file" => tool_write_file(args, project_dir),
        "search_files" => tool_search_files(args, project_dir),
        "find_files" => tool_find_files(args, project_dir, false),
        "list_dir" => tool_find_files(args, project_dir, true),
        "run_command" => tool_run_command(args, project_dir, cancel),
        "web_search" => return tool_web_search(args),
        "view_media_frames" => return tool_view_media_frames(args, project_dir, cancel),
        "web_fetch" => tool_web_fetch(args),
        "model3d" => return tool_model3d(args, project_dir, cancel),
        other => Err(format!("unknown tool: {other}")),
    };
    match res {
        Ok(out) => ExecOutcome::ok(out),
        Err(e) => ExecOutcome::err(e),
    }
}

fn tool_view_media_frames(args: &Value, project_dir: &str, cancel: &AtomicBool) -> ExecOutcome {
    let Some(p) = args.get("path").and_then(Value::as_str) else {
        return ExecOutcome::err("missing path".into());
    };
    let full = resolve_path(project_dir, p);
    if !full.is_file() {
        return ExecOutcome::err(format!("view_media_frames: file not found: {p}"));
    }
    let kind = crate::media::classify(&full);
    if !matches!(kind, crate::media::MediaKind::Video | crate::media::MediaKind::Gif) {
        return ExecOutcome::err(format!(
            "view_media_frames: `{p}` is a {} file; this tool extracts frames from video/GIF attachments",
            kind.label()
        ));
    }
    if cancel.load(Ordering::SeqCst) {
        return ExecOutcome::err("cancelled".into());
    }
    let full = crate::media::optimize_stored(&full);
    let duration = crate::media::probe_duration_secs(&full).unwrap_or(0.0);
    let count = args
        .get("count")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 24))
        .unwrap_or(8);
    let start = args.get("start").and_then(Value::as_f64).unwrap_or(0.0).max(0.0);
    let end = args.get("end").and_then(Value::as_f64);
    if duration <= 0.0 && end.is_none() {
        return ExecOutcome::err(format!(
            "view_media_frames: could not determine the duration of `{p}`"
        ));
    }
    let effective_end = end.unwrap_or(duration);
    let times = crate::media::frame_times(duration, start, end, count);
    match crate::media::extract_frames(&full, &times, start, effective_end, count) {
        Ok(frames) => {
            let stamps: Vec<String> = frames.iter().map(|f| format!("{:.1}s", f.time_secs)).collect();
            let label = if kind == crate::media::MediaKind::Gif { "GIF" } else { "video" };
            let output = format!(
                "[{} frames from {} — {} frame(s) at {} in order. Treat this sequence as the {}'s content; call view_media_frames again with a narrower start/end window and higher count for detail on a moment.]",
                label,
                basename_or_short(p),
                frames.len(),
                stamps.join(", "),
                label
            );
            let mut outcome = ExecOutcome::ok(output);
            outcome.images = frames
                .into_iter()
                .map(|f| MediaImage {
                    caption: format!("t={:.1}s", f.time_secs),
                    path: f.path,
                })
                .collect();
            outcome
        }
        Err(e) => ExecOutcome::err(e),
    }
}

/// Execute a built-in tool with per-turn session bookkeeping.
#[allow(dead_code)]
pub fn exec_builtin(
    name: &str,
    args: &Value,
    project_dir: &str,
    cancel: &AtomicBool,
    session: &mut ToolSession,
) -> String {
    let mut outcome = exec_builtin_raw(name, args, project_dir, cancel);
    session.record_outcome(name, &mut outcome);
    outcome.output
}

fn tool_read_file(args: &Value, project_dir: &str) -> ExecOutcome {
    let Some(p) = args.get("path").and_then(Value::as_str) else {
        return ExecOutcome::err("missing path".into());
    };
    let full = resolve_path(project_dir, p);
    let meta = match fs::metadata(&full) {
        Ok(m) => m,
        Err(e) => return ExecOutcome::err(format!("read_file: {e}")),
    };
    if meta.is_dir() {
        return ExecOutcome::err(format!(
            "read_file: `{p}` is a directory; use find_files with max_depth=1"
        ));
    }
    if meta.len() > MAX_READ_FILE_BYTES {
        return ExecOutcome::err(format!(
            "read_file: `{p}` is too large ({} bytes); use search_files or run_command",
            meta.len()
        ));
    }
    let bytes = match fs::read(&full) {
        Ok(b) => b,
        Err(e) => return ExecOutcome::err(format!("read_file: {e}")),
    };
    let probe = &bytes[..bytes.len().min(1024)];
    if probe.contains(&0) {
        return ExecOutcome::err(format!("read_file: `{p}` appears to be a binary file"));
    }
    let text = match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return ExecOutcome::err(format!("read_file: `{p}` is not valid UTF-8")),
    };

    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if total == 0 {
        let mut out = ExecOutcome::ok("[empty file]".into());
        out.read_range = Some((1, 0));
        return out;
    }

    let start = args
        .get("start_line")
        .and_then(Value::as_u64)
        .map(|n| n.max(1) as usize)
        .unwrap_or(1);
    if start > total {
        return ExecOutcome::ok(format!("[empty range: {p} has {total} lines]"));
    }
    let requested_end = args
        .get("end_line")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(start, total))
        .unwrap_or(total);
    let cap_end = requested_end.min(start.saturating_add(MAX_READ_LINES - 1));

    let mut out = String::new();
    let mut last_line = start - 1;
    for (idx, line) in lines.iter().enumerate().take(cap_end).skip(start - 1) {
        let line_no = idx + 1;
        let row = format!("{line_no}| {line}");
        let extra = if out.is_empty() { 0 } else { 1 };
        if !out.is_empty() && out.len() + extra + row.len() > MAX_READ_BYTES {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        if row.len() > MAX_READ_BYTES {
            out.push_str(truncate_utf8(&row, MAX_READ_BYTES));
            out.push_str("...[line truncated]");
            last_line = line_no;
            break;
        }
        out.push_str(&row);
        last_line = line_no;
    }

    if last_line < total || start > 1 {
        if last_line < total {
            out.push_str(&format!(
                "\n[lines {start}-{last_line} of {total}; pass start_line/end_line to read more]"
            ));
        } else {
            out.push_str(&format!("\n[lines {start}-{last_line} of {total}]"));
        }
    }

    let mut outcome = ExecOutcome::ok(out);
    outcome.read_range = Some((start, last_line));
    outcome
}

fn tool_edit_file(args: &Value, project_dir: &str) -> Result<String, String> {
    let p = args.get("path").and_then(Value::as_str).ok_or("missing path")?;
    let old_text = args
        .get("old_text")
        .and_then(Value::as_str)
        .ok_or("missing old_text")?;
    let new_text = args
        .get("new_text")
        .and_then(Value::as_str)
        .ok_or("missing new_text")?;
    if old_text.is_empty() {
        return Err("edit_file: old_text must not be empty".into());
    }
    let replace_all = args
        .get("replace_all")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let full = resolve_path(project_dir, p);
    let raw = fs::read_to_string(&full).map_err(|e| format!("edit_file: {e}"))?;

    let (work, needle, replacement, used_crlf) = if raw.contains(old_text) {
        (raw.as_str(), old_text, new_text.to_string(), false)
    } else if raw.contains("\r\n") || old_text.contains("\r\n") {
        let norm_raw = raw.replace("\r\n", "\n");
        let norm_old = old_text.replace("\r\n", "\n");
        let norm_new = new_text.replace("\r\n", "\n");
        let crlf = raw.contains("\r\n");
        return apply_edit(
            &full,
            p,
            &norm_raw,
            &norm_old,
            &norm_new,
            replace_all,
            crlf,
        )
        .map(|res| format!("{res}{}", code_verify_hint(project_dir, p)));
    } else {
        return Err(edit_not_found_msg(p, &raw, old_text));
    };

    let res = apply_edit(&full, p, work, needle, &replacement, replace_all, used_crlf)?;
    Ok(format!("{res}{}", code_verify_hint(project_dir, p)))
}

fn apply_edit(
    full: &Path,
    display_path: &str,
    content: &str,
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    restore_crlf: bool,
) -> Result<String, String> {
    let matches: Vec<usize> = content.match_indices(old_text).map(|(i, _)| i).collect();
    if matches.is_empty() {
        return Err(edit_not_found_msg(display_path, content, old_text));
    }
    if matches.len() > 1 && !replace_all {
        let lines: Vec<String> = matches
            .iter()
            .take(10)
            .map(|&idx| line_number_at(content, idx).to_string())
            .collect();
        let more = if matches.len() > 10 { ", ..." } else { "" };
        return Err(format!(
            "edit_file: old_text matched {} places in {display_path} (lines {}{more}); include 1-2 surrounding lines or set replace_all=true",
            matches.len(),
            lines.join(", ")
        ));
    }

    let updated = if replace_all {
        content.replace(old_text, new_text)
    } else {
        let pos = matches[0];
        let mut out = String::with_capacity(content.len() + new_text.len());
        out.push_str(&content[..pos]);
        out.push_str(new_text);
        out.push_str(&content[pos + old_text.len()..]);
        out
    };

    let final_bytes = if restore_crlf {
        updated.replace('\n', "\r\n")
    } else {
        updated
    };
    fs::write(full, final_bytes).map_err(|e| format!("edit_file: {e}"))?;

    if replace_all && matches.len() > 1 {
        return Ok(format!(
            "edited {display_path} ({} replacements)",
            matches.len()
        ));
    }
    let start_line = line_number_at(content, matches[0]);
    let removed = old_text.lines().count().max(1);
    let added = new_text.lines().count().max(1);
    let end_line = start_line + removed.saturating_sub(1);
    Ok(format!(
        "edited {display_path} (lines {start_line}-{end_line}, +{added}/-{removed})"
    ))
}

fn line_number_at(content: &str, byte_offset: usize) -> usize {
    content[..byte_offset].bytes().filter(|&b| b == b'\n').count() + 1
}

fn edit_not_found_msg(display_path: &str, content: &str, old_text: &str) -> String {
    let target = old_text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !target.is_empty() {
        let hints: Vec<String> = content
            .lines()
            .enumerate()
            .filter(|(_, line)| {
                let t = line.trim().to_ascii_lowercase();
                !t.is_empty() && (t.contains(&target) || target.contains(&t))
            })
            .take(5)
            .map(|(i, line)| format!("  {}| {}", i + 1, clip_label(line, 120)))
            .collect();
        if !hints.is_empty() {
            return format!(
                "edit_file: old_text not found in {display_path}. Closest lines:\n{}",
                hints.join("\n")
            );
        }
    }
    format!(
        "edit_file: old_text not found in {display_path}; check the file with read_file and match whitespace exactly"
    )
}

fn tool_write_file(args: &Value, project_dir: &str) -> Result<String, String> {
    let p = args.get("path").and_then(Value::as_str).ok_or("missing path")?;
    let content = args
        .get("content")
        .and_then(Value::as_str)
        .ok_or("missing content")?;
    let full = resolve_path(project_dir, p);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("write_file: {e}"))?;
    }
    fs::write(&full, content).map_err(|e| format!("write_file: {e}"))?;
    let lines = content.lines().count();
    Ok(format!(
        "wrote {p} ({lines} lines, {} bytes){}",
        content.len(),
        code_verify_hint(project_dir, p)
    ))
}

fn code_verify_hint(project_dir: &str, path: &str) -> String {
    let full = resolve_path(project_dir, path);
    let ext = full
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !matches!(
        ext.as_str(),
        "rs" | "py"
            | "js"
            | "mjs"
            | "cjs"
            | "ts"
            | "tsx"
            | "jsx"
            | "go"
            | "c"
            | "cc"
            | "cpp"
            | "h"
            | "hpp"
            | "java"
            | "rb"
            | "sh"
            | "ps1"
            | "html"
    ) {
        return String::new();
    }
    let stem = full
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    if stem.is_empty()
        || stem.starts_with("test_")
        || stem.ends_with("_test")
        || stem.ends_with(".test")
        || stem.ends_with(".spec")
    {
        return String::new();
    }

    let candidates = [
        format!("test_{stem}.{ext}"),
        format!("{stem}_test.{ext}"),
        format!("{stem}.test.{ext}"),
        format!("{stem}.spec.{ext}"),
    ];
    let mut dirs = Vec::new();
    if let Some(parent) = full.parent() {
        dirs.push(parent.to_path_buf());
    }
    let tests_dir = Path::new(project_dir).join("tests");
    if !dirs.iter().any(|d| d == &tests_dir) {
        dirs.push(tests_dir);
    }

    let root = Path::new(project_dir);
    for dir in dirs {
        for cand in &candidates {
            let p = dir.join(cand);
            if p.is_file() {
                let rel = rel_display(root, &p);
                return format!(" [tests: {rel} — run to verify]");
            }
        }
    }
    " [verify with run_command]".to_string()
}

fn is_ignored_dir(name: &str) -> bool {
    IGNORED_DIRS.contains(&name)
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let pat = pattern.to_ascii_lowercase();
    let txt = text.to_ascii_lowercase();
    let p = pat.as_bytes();
    let t = txt.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut mark = 0usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star = Some(pi);
            pi += 1;
            mark = ti;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn matches_name_pattern(pattern: &str, rel_path: &str, file_name: &str) -> bool {
    if pattern.contains('*') || pattern.contains('?') {
        glob_match(pattern, file_name) || glob_match(pattern, rel_path)
    } else {
        let needle = pattern.to_ascii_lowercase();
        file_name.to_ascii_lowercase().contains(&needle)
            || rel_path.to_ascii_lowercase().contains(&needle)
    }
}

fn rel_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn collect_sorted_entries(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    paths.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    paths
}

fn tool_find_files(args: &Value, project_dir: &str, force_depth_one: bool) -> Result<String, String> {
    let p = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let root = resolve_path(project_dir, p);
    if !root.exists() {
        return Err(format!("find_files: path not found: {p}"));
    }
    if root.is_file() {
        return Ok(rel_display(Path::new(project_dir), &root));
    }

    let max_depth = if force_depth_one {
        1
    } else {
        args.get("max_depth")
            .and_then(Value::as_u64)
            .map(|n| n.clamp(1, 8) as usize)
            .unwrap_or(4)
    };
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, 250) as usize)
        .unwrap_or(100);
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut out = Vec::new();
    let mut truncated = 0usize;
    let base = if root == Path::new(project_dir) {
        root.as_path()
    } else {
        Path::new(project_dir)
    };
    walk_find(
        &root,
        base,
        1,
        max_depth,
        pattern,
        max_results,
        &mut out,
        &mut truncated,
    );

    if out.is_empty() {
        return Ok(if let Some(pat) = pattern {
            format!("[no files matching `{pat}` in {p}]")
        } else {
            format!("[empty directory: {p}]")
        });
    }
    let mut text = out.join("\n");
    if truncated > 0 {
        text.push_str(&format!("\n[... +{truncated} more entries]"));
    }
    Ok(text)
}

#[allow(clippy::too_many_arguments)]
fn walk_find(
    dir: &Path,
    base: &Path,
    depth: usize,
    max_depth: usize,
    pattern: Option<&str>,
    max_results: usize,
    out: &mut Vec<String>,
    truncated: &mut usize,
) {
    for entry in collect_sorted_entries(dir) {
        let name = entry
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let is_dir = entry.is_dir();
        if is_dir && depth > 1 && is_ignored_dir(name) {
            continue;
        }
        let rel = rel_display(base, &entry);
        let matched = match pattern {
            Some(pat) => matches_name_pattern(pat, &rel, name),
            None => true,
        };

        if is_dir {
            if is_ignored_dir(name) && depth == 1 && max_depth == 1 {
                if matched {
                    push_entry(out, truncated, max_results, format!("{rel}/"));
                }
                continue;
            }
            if is_ignored_dir(name) {
                continue;
            }
            let children_exist = fs::read_dir(&entry)
                .ok()
                .and_then(|mut r| r.next())
                .is_some();
            if (max_depth == 1 || !children_exist) && matched {
                push_entry(out, truncated, max_results, format!("{rel}/"));
            }
            if depth < max_depth {
                walk_find(
                    &entry,
                    base,
                    depth + 1,
                    max_depth,
                    pattern,
                    max_results,
                    out,
                    truncated,
                );
            }
        } else if matched {
            push_entry(out, truncated, max_results, rel);
        }
    }
}

fn push_entry(out: &mut Vec<String>, truncated: &mut usize, max_results: usize, item: String) {
    if out.len() < max_results {
        out.push(item);
    } else {
        *truncated += 1;
    }
}

fn tool_search_files(args: &Value, project_dir: &str) -> Result<String, String> {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .ok_or("missing pattern")?;
    if pattern.is_empty() {
        return Err("search_files: pattern must not be empty".into());
    }
    let p = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let root = resolve_path(project_dir, p);
    if !root.exists() {
        return Err(format!("search_files: path not found: {p}"));
    }
    let glob = args
        .get("glob")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let case_sensitive = args
        .get("case_sensitive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, 100) as usize)
        .unwrap_or(40);
    let needle = if case_sensitive {
        pattern.to_string()
    } else {
        pattern.to_ascii_lowercase()
    };

    let base = Path::new(project_dir);
    let mut matches = Vec::new();
    let mut more = 0usize;
    if root.is_file() {
        search_one_file(
            &root,
            base,
            &needle,
            case_sensitive,
            max_results,
            &mut matches,
            &mut more,
        );
    } else {
        walk_search(
            &root,
            base,
            glob,
            &needle,
            case_sensitive,
            max_results,
            &mut matches,
            &mut more,
        );
    }

    if matches.is_empty() {
        return Ok(format!("[no matches for `{pattern}`]"));
    }
    let mut text = matches.join("\n");
    if more > 0 {
        text.push_str(&format!("\n[... +{more} more matches]"));
    }
    Ok(text)
}

#[allow(clippy::too_many_arguments)]
fn walk_search(
    dir: &Path,
    base: &Path,
    glob: Option<&str>,
    needle: &str,
    case_sensitive: bool,
    max_results: usize,
    matches: &mut Vec<String>,
    more: &mut usize,
) {
    for entry in collect_sorted_entries(dir) {
        let name = entry.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if entry.is_dir() {
            if is_ignored_dir(name) {
                continue;
            }
            walk_search(
                &entry,
                base,
                glob,
                needle,
                case_sensitive,
                max_results,
                matches,
                more,
            );
        } else {
            let rel = rel_display(base, &entry);
            if let Some(g) = glob
                && !glob_match(g, name) && !glob_match(g, &rel) {
                    continue;
                }
            search_one_file(&entry, base, needle, case_sensitive, max_results, matches, more);
        }
    }
}

fn search_one_file(
    file: &Path,
    base: &Path,
    needle: &str,
    case_sensitive: bool,
    max_results: usize,
    matches: &mut Vec<String>,
    more: &mut usize,
) {
    let Ok(meta) = fs::metadata(file) else {
        return;
    };
    if meta.len() > MAX_SEARCH_FILE_BYTES {
        return;
    }
    let Ok(bytes) = fs::read(file) else {
        return;
    };
    if bytes[..bytes.len().min(1024)].contains(&0) {
        return;
    }
    let Ok(text) = String::from_utf8(bytes) else {
        return;
    };
    let rel = rel_display(base, file);
    for (idx, line) in text.lines().enumerate() {
        let hit = if case_sensitive {
            line.contains(needle)
        } else {
            line.to_ascii_lowercase().contains(needle)
        };
        if hit {
            if matches.len() < max_results {
                matches.push(format!("{rel}:{}: {}", idx + 1, clip_label(line, 160)));
            } else {
                *more += 1;
            }
        }
    }
}

fn read_stream(mut stream: impl Read) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = stream.read_to_end(&mut out);
    out
}

/// Strip ANSI CSI and OSC escape sequences from shell output.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Byte budget for a tool result handed to the model. Results longer than this
/// are represented by a bounded head + omission notice + bounded tail, with the
/// complete raw text spilled to a file.
pub const MAX_TOOL_RESULT_CHARS: usize = 20_000;
/// Byte budget for the head of a truncated tool result. Counted in UTF-8 bytes,
/// like [`MAX_TOOL_RESULT_CHARS`], so Unicode never pushes the result over budget.
pub const TOOL_RESULT_HEAD_CHARS: usize = 5_000;

/// Shape a tool result for the model.
///
/// If `raw` fits within [`MAX_TOOL_RESULT_CHARS`] bytes it is returned unchanged
/// and nothing is written. Otherwise the complete raw text is written to
/// `spill_dir/<file_stem>.txt` (creating `spill_dir` as needed) and the returned
/// string is a bounded head (up to [`TOOL_RESULT_HEAD_CHARS`] bytes), an
/// omission notice naming the absolute spill path plus byte/line counts, and a
/// bounded tail. All slicing is UTF-8-safe, and the shaped result stays within
/// [`MAX_TOOL_RESULT_CHARS`] bytes whenever the notice fits in the budget. If
/// the spill write fails, the head and tail are still returned with a notice
/// that the spill failed.
pub fn shape_tool_output(raw: &str, spill_dir: &std::path::Path, file_stem: &str) -> String {
    shape_tool_output_with_limits(
        raw,
        spill_dir,
        file_stem,
        MAX_TOOL_RESULT_CHARS,
        TOOL_RESULT_HEAD_CHARS,
    )
}

/// Byte-bounded core of [`shape_tool_output`], parameterized so tests can probe
/// tiny/odd limits without panicking. When `max_bytes` is too small to hold the
/// notice, the notice is still emitted (the result may then exceed `max_bytes`).
fn shape_tool_output_with_limits(
    raw: &str,
    spill_dir: &Path,
    file_stem: &str,
    max_bytes: usize,
    head_bytes: usize,
) -> String {
    if raw.len() <= max_bytes {
        return raw.to_string();
    }

    let total_bytes = raw.len();
    let total_lines = raw.lines().count();
    let stem = if file_stem.trim().is_empty() {
        "tool_output"
    } else {
        file_stem
    };
    let spill_path = spill_dir.join(format!("{stem}.txt"));

    // Only truncated output touches the filesystem.
    let spill_result: Result<(), String> = (|| {
        fs::create_dir_all(spill_dir).map_err(|e| e.to_string())?;
        fs::write(&spill_path, raw.as_bytes()).map_err(|e| e.to_string())
    })();
    let display_path = display_abs_path(&spill_path);
    let spill_error = spill_result.err();

    let notice = |omitted: usize| -> String {
        if let Some(err) = &spill_error {
            format!(
                "\n\n[... output trimmed for context: {total_bytes} bytes / {total_lines} lines total; omitted {omitted} bytes. Full-output spill failed: {err} (path: {display_path}). Inspect earlier output or rerun a narrower command. ...]\n\n"
            )
        } else {
            format!(
                "\n\n[... output trimmed for context: {total_bytes} bytes / {total_lines} lines total; omitted {omitted} bytes. Full output saved at {display_path}. Use read_file with start_line/end_line or search_files on that path to inspect omitted parts. ...]\n\n"
            )
        }
    };

    // Budget in bytes: head + notice + tail <= max_bytes whenever it fits.
    // Size the notice pessimistically first (omitted <= total_bytes, so the
    // actual notice can only be shorter); this keeps the final string bounded.
    let estimate = notice(total_bytes).len();
    let head = truncate_utf8(raw, head_bytes.min(max_bytes));
    let tail_budget = max_bytes.saturating_sub(head.len().saturating_add(estimate));
    let tail = utf8_suffix(raw, tail_budget);
    let omitted = total_bytes.saturating_sub(head.len().saturating_add(tail.len()));
    let notice = notice(omitted);

    let mut shaped = String::with_capacity(head.len() + notice.len() + tail.len());
    shaped.push_str(head);
    shaped.push_str(&notice);
    shaped.push_str(tail);
    shaped
}

/// Absolute path for display in notices. Prefers the canonical path (resolving
/// `..`/symlinks) and strips the Windows `\\?\` verbatim prefix so the path is
/// usable with `read_file`.
fn display_abs_path(path: &Path) -> String {
    let abs = fs::canonicalize(path).unwrap_or_else(|_| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        }
    });
    let text = abs.to_string_lossy().into_owned();
    #[cfg(windows)]
    {
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return format!(r"\\{rest}");
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return rest.to_string();
        }
    }
    text
}

/// Last at most `max_bytes` bytes of `s`, never splitting a UTF-8 code point.
fn utf8_suffix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

#[cfg(windows)]
fn kill_process_tree(pid: u32) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let pid_arg = pid.to_string();
    // taskkill runs invisibly with null stdio; ignore its exit status and let
    // the caller's child.kill()/wait() handle the direct process either way.
    let _ = Command::new("taskkill")
        .args(["/PID", pid_arg.as_str(), "/T", "/F"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status();
}

fn tool_run_command(
    args: &Value,
    project_dir: &str,
    cancel: &AtomicBool,
) -> Result<String, String> {
    let cmd_str = args
        .get("command")
        .and_then(Value::as_str)
        .ok_or("missing command")?;
    let work_dir = match args.get("cwd").and_then(Value::as_str).map(str::trim) {
        Some(c) if !c.is_empty() => resolve_path(project_dir, c),
        _ => PathBuf::from(project_dir),
    };
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .map(|n| n.max(1));

    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut c = Command::new("powershell");
        c.args(["-NoProfile", "-Command", cmd_str])
            .creation_flags(CREATE_NO_WINDOW);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("sh");
        c.args(["-c", cmd_str]);
        c
    };

    let mut child = cmd
        .current_dir(&work_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("run_command: {e}"))?;
    #[cfg(windows)]
    let child_pid = child.id();

    // Drain stdout and stderr concurrently before waiting so >4KB pipes never deadlock on Windows.
    let stdout_handle = child
        .stdout
        .take()
        .map(|s| std::thread::spawn(move || read_stream(s)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|s| std::thread::spawn(move || read_stream(s)));

    let start = Instant::now();
    let deadline = timeout_secs.and_then(|secs| start.checked_add(Duration::from_secs(secs)));
    let mut exit_code: Option<i32> = None;
    let mut killed_reason: Option<String> = None;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code();
                break;
            }
            Ok(None) => {
                if cancel.load(Ordering::SeqCst) {
                    // On Windows PowerShell grandchildren can hold the stdout/stderr pipes
                    // open; kill the whole tree before reaping the direct child so the
                    // reader threads finish promptly.
                    #[cfg(windows)]
                    kill_process_tree(child_pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    killed_reason = Some("[cancelled]".into());
                    break;
                }
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    #[cfg(windows)]
                    kill_process_tree(child_pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    killed_reason = Some(format!("[timed out after {}s]", timeout_secs.unwrap_or(0)));
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                killed_reason = Some(format!("[wait failed: {e}]"));
                break;
            }
        }
    }

    let out_bytes = stdout_handle.and_then(|h| h.join().ok()).unwrap_or_default();
    let err_bytes = stderr_handle.and_then(|h| h.join().ok()).unwrap_or_default();

    let mut combined = String::new();
    let stdout_str = strip_ansi(&String::from_utf8_lossy(&out_bytes));
    let stderr_str = strip_ansi(&String::from_utf8_lossy(&err_bytes));
    if !stdout_str.is_empty() {
        combined.push_str(&stdout_str);
    }
    if !stderr_str.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&stderr_str);
    }

    let body = if combined.trim().is_empty() {
        "(no output)".to_string()
    } else {
        combined
    };

    if let Some(reason) = killed_reason {
        Ok(format!("{reason}\n{body}"))
    } else {
        let code = exit_code.unwrap_or(-1);
        Ok(format!("exit_code: {code}\n{body}"))
    }
}

fn tool_web_search(args: &Value) -> ExecOutcome {
    let Some(query) = args.get("query").and_then(Value::as_str) else {
        return ExecOutcome::err("missing query".into());
    };
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(5);
    let fetch_top = args
        .get("fetch_top")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(1);
    let opts = blackwall_search::SearchOptions {
        query,
        max_results,
        profile: args.get("profile").and_then(Value::as_str),
        freshness: args.get("freshness").and_then(Value::as_str),
        domain: args.get("domain").and_then(Value::as_str),
        fetch_top,
        fetch_chars: 1600,
    };
    match blackwall_search::search_formatted(&opts) {
        Ok(res) => ExecOutcome {
            ok: true,
            output: res.text,
            read_range: None,
            search_count: Some(res.count),
            search_all_failed: res.all_sources_failed,
            images: Vec::new(),
        },
        Err(e) => ExecOutcome::err(e),
    }
}

fn tool_web_fetch(args: &Value) -> Result<String, String> {
    let url = args.get("url").and_then(Value::as_str).ok_or("missing url")?;
    let query = args.get("query").and_then(Value::as_str);
    let offset = args
        .get("offset")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(0);
    let max_chars = args
        .get("max_chars")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(4000);
    blackwall_search::web_fetch_window(url, query, offset, max_chars)
}


fn model3d_vars(args: &Value) -> std::collections::HashMap<String, blackwall_3d::dsl::Value> {
    let mut out = std::collections::HashMap::new();
    if let Some(obj) = args.get("vars").and_then(Value::as_object) {
        for (k, v) in obj {
            let val = match v {
                Value::Number(n) => blackwall_3d::dsl::Value::Num(n.as_f64().unwrap_or(0.0)),
                Value::String(s) => blackwall_3d::dsl::Value::Str(s.clone()),
                Value::Bool(b) => blackwall_3d::dsl::Value::Bool(*b),
                _ => continue,
            };
            out.insert(k.clone(), val);
        }
    }
    out
}

fn tool_model3d(args: &Value, project_dir: &str, cancel: &AtomicBool) -> ExecOutcome {
    use blackwall_3d::dsl::{eval_script, EvalOpts};
    use blackwall_3d::render::RenderOpts;
    let action = args.get("action").and_then(Value::as_str).unwrap_or("spec");
    match action {
        "spec" => {
            let topic = args.get("topic").and_then(Value::as_str);
            ExecOutcome::ok(blackwall_3d::spec::spec_text(topic))
        }
        "inspect" => {
            let Some(p) = args.get("path").and_then(Value::as_str) else {
                return ExecOutcome::err("model3d inspect: missing path".into());
            };
            match blackwall_3d::inspect_file(&resolve_path(project_dir, p)) {
                Ok(r) => ExecOutcome::ok(r),
                Err(e) => ExecOutcome::err(e),
            }
        }
        "texture" => {
            let kind = args.get("kind").and_then(Value::as_str).unwrap_or("wood");
            let out_dir_s = args.get("out").and_then(Value::as_str).unwrap_or("textures");
            let out_dir = resolve_path(project_dir, out_dir_s);
            let size = args.get("size").and_then(Value::as_u64).unwrap_or(512) as u32;
            let seed = args.get("seed").and_then(Value::as_f64).unwrap_or(1.0);
            match blackwall_3d::texture::bake_texture(kind, &out_dir, kind, size, [0.62, 0.47, 0.32], seed) {
                Ok(set) => ExecOutcome::ok(format!(
                    "baked {kind} texture set:\ncolor={}\nnormal={}\nrough={}",
                    rel_display(Path::new(project_dir), &set.color),
                    rel_display(Path::new(project_dir), &set.normal),
                    rel_display(Path::new(project_dir), &set.roughness)
                )),
                Err(e) => ExecOutcome::err(e),
            }
        }
        "eval" | "render" => {
            // source or path
            let (source, script_path): (String, Option<PathBuf>) =
                match args.get("source").and_then(Value::as_str) {
                    Some(src) => (src.to_string(), None),
                    None => match args.get("path").and_then(Value::as_str) {
                        Some(pth) => {
                            let full = resolve_path(project_dir, pth);
                            match fs::read_to_string(&full) {
                                Ok(t) => (t, Some(full)),
                                Err(e) => {
                                    return ExecOutcome::err(format!("model3d eval: read {pth}: {e}"))
                                }
                            }
                        }
                        None => {
                            return ExecOutcome::err(
                                "model3d eval: needs source or path (call action=spec first if unsure)"
                                    .into(),
                            )
                        }
                    },
                };
            let base_dir: PathBuf = script_path
                .as_ref()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
                .unwrap_or_else(|| PathBuf::from(project_dir));
            let vars = model3d_vars(args);
            let frames_req = args.get("frames").and_then(Value::as_u64).unwrap_or(0) as usize;
            let fps = args.get("fps").and_then(Value::as_u64).unwrap_or(24) as f64;
            let preview = args.get("preview").and_then(Value::as_bool).unwrap_or(false);
            let out_arg = args.get("out").and_then(Value::as_str).map(|s| s.to_string());
            let render_arg = args.get("render").cloned();
            let last_only = args.get("last").and_then(Value::as_bool).unwrap_or(false);

            // helper to eval for a given frame context
            let eval_one = |t: f64, frame: i64, frames: i64| -> Result<blackwall_3d::dsl::EvalResult, String> {
                let mut opts = EvalOpts {
                    vars: vars.clone(),
                    t,
                    frame,
                    frames,
                    fps,
                    base_dir: base_dir.clone(),
                };
                let _ = &mut opts;
                eval_script(&source, opts).map_err(|e| e.to_string())
            };

            let total_frames = if frames_req > 0 { frames_req } else { 1 };
            // first eval to learn scene/render settings + checks
            let first = match eval_one(0.0, 0, total_frames as i64) {
                Ok(r) => r,
                Err(e) => return ExecOutcome::err(e),
            };
            let frames_eff = if frames_req > 0 {
                total_frames
            } else {
                first.render_frames.max(1) as usize
            };
            let fps_eff = if args.get("fps").is_some() { fps } else { first.render_fps };
            let base = base_dir.clone();

            let mut lines: Vec<String> = Vec::new();
            lines.push(blackwall_3d::check_report(&first.scene));

            // persist the script next to outputs when source was inline (editable artifact)
            if script_path.is_none() {
                let stem = out_arg
                    .as_ref()
                    .map(|o| {
                        Path::new(o)
                            .file_stem()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "model".into())
                    })
                    .unwrap_or_else(|| "model".to_string());
                let pipe_path = base.join(format!("{stem}.pipe"));
                let _ = fs::write(&pipe_path, &source);
            }

            // export
            if let Some(out_s) = &out_arg {
                let out_path = resolve_path(project_dir, out_s);
                let mut sc = first.scene.clone();
                if last_only {
                    if let Some(last) = sc.parts.last() {
                        let l = last.clone();
                        sc.parts = vec![l];
                    }
                }
                let ext = out_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("glb")
                    .to_ascii_lowercase();
                let res = match ext.as_str() {
                    "stl" => blackwall_3d::export::export_stl(&sc, &out_path),
                    "obj" => blackwall_3d::export::export_obj(&sc, &out_path),
                    _ => blackwall_3d::export::export_glb(&sc, &out_path),
                };
                match res {
                    Ok(n) => lines.push(format!(
                        "wrote {} ({n} bytes)",
                        rel_display(Path::new(project_dir), &out_path)
                    )),
                    Err(e) => return ExecOutcome::err(e),
                }
            }

            // render path resolution
            let render_path: Option<PathBuf> = match &render_arg {
                Some(Value::String(s)) if !s.trim().is_empty() => {
                    Some(resolve_path(project_dir, s))
                }
                Some(Value::Bool(true)) => {
                    let stem = out_arg
                        .as_ref()
                        .map(|o| {
                            Path::new(o)
                                .file_stem()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or_else(|| "preview".into())
                        })
                        .unwrap_or_else(|| "preview".to_string());
                    Some(base.join(format!("{stem}_preview.png")))
                }
                _ => None,
            };

            let mut images: Vec<MediaImage> = Vec::new();
            if frames_eff > 1 {
                if cancel.load(Ordering::SeqCst) {
                    return ExecOutcome::err("cancelled".into());
                }
                // animation frames
                let (rw, rh) = if preview {
                    (480, 360)
                } else {
                    (
                        (first.scene.render_size.0).min(960),
                        (first.scene.render_size.1).min(720),
                    )
                };
                let spp: u32 = if preview { 8 } else { 16 };
                let mut frame_imgs: Vec<blackwall_3d::pngio::Image> = Vec::new();
                let mut frame_paths: Vec<PathBuf> = Vec::new();
                for f in 0..frames_eff {
                    if cancel.load(Ordering::SeqCst) {
                        return ExecOutcome::err("cancelled".into());
                    }
                    let t = f as f64 / fps_eff.max(1.0);
                    let r = match eval_one(t, f as i64, frames_eff as i64) {
                        Ok(r) => r,
                        Err(e) => return ExecOutcome::err(e),
                    };
                    let img = blackwall_3d::render::render_scene(
                        &r.scene,
                        &RenderOpts {
                            width: rw,
                            height: rh,
                            spp,
                            ..Default::default()
                        },
                        &base,
                    );
                    frame_imgs.push(img);
                    frame_paths.push(base.join(format!("frame_{f:03}.png")));
                }
                // write outputs
                let gif_path = render_path.clone().filter(|p| {
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("gif"))
                        .unwrap_or(false)
                });
                if let Some(gp) = &gif_path {
                    match blackwall_3d::gif::write_gif(&frame_imgs, fps_eff as u32, &gp) {
                        Ok(n) => lines.push(format!(
                            "wrote {} ({n} bytes, {} frames @ {}fps)",
                            rel_display(Path::new(project_dir), &gp),
                            frames_eff,
                            fps_eff as u32
                        )),
                        Err(e) => return ExecOutcome::err(e),
                    }
                } else {
                    // numbered PNG frames next to requested render path or in out dir
                    let dir = render_path
                        .as_ref()
                        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
                        .unwrap_or_else(|| base.clone());
                    let _ = fs::create_dir_all(&dir);
                    for (i, img) in frame_imgs.iter().enumerate() {
                        let fp = dir.join(format!("frame_{i:03}.png"));
                        let _ = blackwall_3d::pngio::write_png(img, &fp);
                        frame_paths[i] = fp;
                    }
                    lines.push(format!(
                        "wrote {} PNG frames to {}",
                        frames_eff,
                        rel_display(Path::new(project_dir), &dir)
                    ));
                }
                // attach first/middle/last stills for vision models
                for (idx, label) in [
                    (0usize, "first"),
                    (frames_eff / 2, "middle"),
                    (frames_eff - 1, "last"),
                ] {
                    let fp = base.join(format!("frame_{idx:03}.png"));
                    let _ = label;
                    // frame PNGs may live in gif case only in memory; write stills for attachment
                    if !fp.exists() {
                        let _ = blackwall_3d::pngio::write_png(&frame_imgs[idx], &fp);
                    }
                    images.push(MediaImage {
                        path: fp,
                        caption: format!("frame {idx}/{frames_eff}"),
                    });
                }
                if gif_path.is_none() && render_path.is_none() {
                    lines.push("note: pass render=\"clip.gif\" for a looping GIF".into());
                }
            } else if let Some(rp) = render_path {
                if cancel.load(Ordering::SeqCst) {
                    return ExecOutcome::err("cancelled".into());
                }
                let (rw, rh, spp) = if preview {
                    (480, 360, 8)
                } else {
                    (
                        first.scene.render_size.0,
                        first.scene.render_size.1,
                        first.scene.render_spp.min(64),
                    )
                };
                let img = blackwall_3d::render::render_scene(
                    &first.scene,
                    &RenderOpts {
                        width: rw,
                        height: rh,
                        spp,
                        ..Default::default()
                    },
                    &base,
                );
                match blackwall_3d::pngio::write_png(&img, &rp) {
                    Ok(n) => {
                        lines.push(format!(
                            "rendered {} ({n} bytes, {rw}x{rh} spp={spp})",
                            rel_display(Path::new(project_dir), &rp)
                        ));
                        images.push(MediaImage {
                            path: rp,
                            caption: "render".into(),
                        });
                    }
                    Err(e) => return ExecOutcome::err(e),
                }
            }

            let mut outcome = ExecOutcome::ok(lines.join("\n"));
            outcome.images = images;
            outcome
        }
        "batch" => {
            use blackwall_3d::dsl::{eval_script, EvalOpts};
            let Some(scripts) = args.get("scripts").and_then(Value::as_object) else {
                return ExecOutcome::err("model3d batch: missing scripts {name: source}".into());
            };
            let out_dir_s = args.get("out_dir").and_then(Value::as_str).unwrap_or(".");
            let out_dir = resolve_path(project_dir, out_dir_s);
            let ext = args.get("ext").and_then(Value::as_str).unwrap_or("glb");
            let sets: Vec<Value> = args
                .get("sets")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_else(|| vec![json!({})]);
            if let Err(e) = fs::create_dir_all(&out_dir) {
                return ExecOutcome::err(format!("model3d batch: {e}"));
            }
            let base = PathBuf::from(project_dir);
            let mut lines: Vec<String> = Vec::new();
            let mut total = 0usize;
            for (name, src_v) in scripts {
                let Some(source) = src_v.as_str() else {
                    lines.push(format!("{name}: error: source must be a string"));
                    continue;
                };
                for (si, set) in sets.iter().enumerate() {
                    if cancel.load(Ordering::SeqCst) {
                        return ExecOutcome::err("cancelled".into());
                    }
                    total += 1;
                    if total > 64 {
                        lines.push("... stopped at 64 models".into());
                        break;
                    }
                    let label = if sets.len() > 1 {
                        format!("{name}_{si}")
                    } else {
                        name.clone()
                    };
                    let mut vars: std::collections::HashMap<String, blackwall_3d::dsl::Value> =
                        std::collections::HashMap::new();
                    if let Some(obj) = set.as_object() {
                        for (k, v) in obj {
                            let val = match v {
                                Value::Number(n) => {
                                    blackwall_3d::dsl::Value::Num(n.as_f64().unwrap_or(0.0))
                                }
                                Value::String(s) => blackwall_3d::dsl::Value::Str(s.clone()),
                                Value::Bool(b) => blackwall_3d::dsl::Value::Bool(*b),
                                _ => continue,
                            };
                            vars.insert(k.clone(), val);
                        }
                    }
                    // also merge top-level vars
                    for (k, v) in model3d_vars(args) {
                        vars.entry(k).or_insert(v);
                    }
                    let opts = EvalOpts {
                        vars,
                        base_dir: base.clone(),
                        ..Default::default()
                    };
                    match eval_script(source, opts) {
                        Err(e) => lines.push(format!("{label}: error {e}")),
                        Ok(r) => {
                            let out_path = out_dir.join(format!("{label}.{ext}"));
                            let res = match ext {
                                "stl" => blackwall_3d::export::export_stl(&r.scene, &out_path),
                                "obj" => blackwall_3d::export::export_obj(&r.scene, &out_path),
                                _ => blackwall_3d::export::export_glb(&r.scene, &out_path),
                            };
                            let report = blackwall_3d::check_report(&r.scene);
                            let first_line = report.lines().next().unwrap_or("").trim_start_matches("- ");
                            match res {
                                Ok(n) => lines.push(format!(
                                    "{label}: ok {first_line} -> {} ({n} bytes)",
                                    out_path.file_name().unwrap_or_default().to_string_lossy()
                                )),
                                Err(e) => lines.push(format!("{label}: error {e}")),
                            }
                            for w in &r.scene.warnings {
                                lines.push(format!("{label}: warning {w}"));
                            }
                        }
                    }
                }
            }
            ExecOutcome::ok(lines.join("\n"))
        }
        other => ExecOutcome::err(format!(
            "model3d: unknown action '{other}' (use spec|eval|batch|inspect|texture)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bw_tools_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn model3d_spec_eval_and_inspect() {
        let dir = make_temp_dir("model3d");
        let pdir = dir.to_string_lossy().into_owned();
        let cancel = AtomicBool::new(false);
        let spec = exec_builtin(
            "model3d",
            &json!({"action": "spec"}),
            &pdir,
            &cancel,
            &mut ToolSession::new(),
        );
        assert!(spec.contains("box(") && spec.contains("bevel"), "spec: {spec}");
        let src = "plate = box(4.0, 2.0, 0.4, z0=0) | cut(cyl(0.5, 0.6, segs=32, at=(0,0,0.2))) | mat(\"steel\")\ncamera((3,-4,2.5),(0,0,0),fov=38)\nlight(\"area\", at=(-3,-4,5), look=(0,0,0), power=800, size=3)\nrender(size=(480,360), spp=8)\n";
        let out = exec_builtin(
            "model3d",
            &json!({"action": "eval", "source": src, "out": "plate.glb", "render": "plate.png"}),
            &pdir,
            &cancel,
            &mut ToolSession::new(),
        );
        assert!(out.contains("plate:"), "eval: {out}");
        assert!(out.contains("WT=ok") || out.contains("WT=near"), "eval checks: {out}");
        assert!(dir.join("plate.glb").is_file(), "glb written");
        assert!(dir.join("plate.png").is_file(), "png written");
        assert!(dir.join("plate.pipe").is_file(), "script persisted");
        let insp = exec_builtin(
            "model3d",
            &json!({"action": "inspect", "path": "plate.glb"}),
            &pdir,
            &cancel,
            &mut ToolSession::new(),
        );
        assert!(insp.contains("GLB"), "inspect: {insp}");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn read_file_lines_and_repeated_reads_are_always_honored() {
        let dir = make_temp_dir("read");
        let content: String = (1..=300)
            .map(|i| format!("line-{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.join("big.txt"), content).unwrap();

        let pdir = dir.to_string_lossy().into_owned();
        let cancel = AtomicBool::new(false);
        let mut session = ToolSession::new();

        let first = exec_builtin("read_file", &json!({"path": "big.txt"}), &pdir, &cancel, &mut session);
        assert!(first.starts_with("1| line-1\n"));
        assert!(first.contains("250| line-250"));
        assert!(first.contains("lines 1-250 of 300"));

        // Repeated reads are never replaced by a duplicate-call stub.
        let again = exec_builtin("read_file", &json!({"path": "./big.txt"}), &pdir, &cancel, &mut session);
        assert!(again.starts_with("1| line-1\n"));
        assert!(again.contains("250| line-250"));

        let tail = exec_builtin(
            "read_file",
            &json!({"path": "big.txt", "start_line": 251, "end_line": 300}),
            &pdir,
            &cancel,
            &mut session,
        );
        assert!(tail.starts_with("251| line-251"));
        assert!(tail.contains("300| line-300"));

        // An edit is immediately visible to the next read.
        let edited = exec_builtin(
            "edit_file",
            &json!({"path": "big.txt", "old_text": "line-1\n", "new_text": "LINE-ONE\n"}),
            &pdir,
            &cancel,
            &mut session,
        );
        assert!(edited.contains("edited big.txt"));

        let reread = exec_builtin("read_file", &json!({"path": "big.txt"}), &pdir, &cancel, &mut session);
        assert!(reread.starts_with("1| LINE-ONE"));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn edit_file_handles_crlf_ambiguity_and_closest_line_hint() {
        let dir = make_temp_dir("edit");
        fs::write(dir.join("crlf.txt"), "alpha\r\nbeta\r\ngamma\r\nbeta\r\n").unwrap();
        let pdir = dir.to_string_lossy().into_owned();
        let cancel = AtomicBool::new(false);
        let mut session = ToolSession::new();

        // Ambiguous match refused with line numbers.
        let amb = exec_builtin(
            "edit_file",
            &json!({"path": "crlf.txt", "old_text": "beta", "new_text": "BETA"}),
            &pdir,
            &cancel,
            &mut session,
        );
        assert!(amb.contains("matched 2 places"));
        assert!(amb.contains("2, 4"));

        // CRLF preserved when matching with LF context.
        let ok = exec_builtin(
            "edit_file",
            &json!({"path": "crlf.txt", "old_text": "alpha\nbeta", "new_text": "alpha\nBETA"}),
            &pdir,
            &cancel,
            &mut session,
        );
        assert!(ok.contains("edited crlf.txt"));
        let disk = fs::read_to_string(dir.join("crlf.txt")).unwrap();
        assert_eq!(disk, "alpha\r\nBETA\r\ngamma\r\nbeta\r\n");

        // Closest-line hint on miss.
        let miss = exec_builtin(
            "edit_file",
            &json!({"path": "crlf.txt", "old_text": "gamma_missing", "new_text": "x"}),
            &pdir,
            &cancel,
            &mut session,
        );
        assert!(miss.contains("Closest lines:"));
        assert!(miss.contains("3| gamma"));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn find_and_search_files_ignore_build_dirs_and_binaries() {
        let dir = make_temp_dir("find");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("target")).unwrap();
        fs::write(dir.join("src").join("app.rs"), "fn main() { println!(\"HelloNeedle\"); }\n").unwrap();
        fs::write(dir.join("src").join("bin.dat"), b"\x00\x01HelloNeedle").unwrap();
        fs::write(dir.join("target").join("junk.rs"), "HelloNeedle").unwrap();

        let pdir = dir.to_string_lossy().into_owned();
        let cancel = AtomicBool::new(false);
        let mut session = ToolSession::new();

        let found = exec_builtin("find_files", &json!({"pattern": "*.rs"}), &pdir, &cancel, &mut session);
        assert_eq!(found, "src/app.rs");

        let hits = exec_builtin(
            "search_files",
            &json!({"pattern": "helloneedle", "glob": "*.rs"}),
            &pdir,
            &cancel,
            &mut session,
        );
        assert!(hits.contains("src/app.rs:1:"));
        assert!(!hits.contains("target/"));
        assert!(!hits.contains("bin.dat"));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn strip_ansi_removes_terminal_control_sequences() {
        let colored = "\x1b[31merror\x1b[0m: \x1b]0;title\x07boom";
        assert_eq!(strip_ansi(colored), "error: boom");
    }

    #[test]
    fn run_command_reports_exit_code_and_timeout() {
        let dir = make_temp_dir("cmd");
        let pdir = dir.to_string_lossy().into_owned();
        let cancel = AtomicBool::new(false);
        let mut session = ToolSession::new();

        #[cfg(windows)]
        let fail_cmd = "Write-Output 'boom'; exit 7";
        #[cfg(not(windows))]
        let fail_cmd = "echo boom; exit 7";

        let res = exec_builtin("run_command", &json!({"command": fail_cmd}), &pdir, &cancel, &mut session);
        assert!(res.starts_with("exit_code: 7\n"), "got: {res}");
        assert!(res.contains("boom"));

        #[cfg(windows)]
        let sleep_cmd = "Start-Sleep -Seconds 5";
        #[cfg(not(windows))]
        let sleep_cmd = "sleep 5";

        let timed = exec_builtin(
            "run_command",
            &json!({"command": sleep_cmd, "timeout_secs": 1}),
            &pdir,
            &cancel,
            &mut session,
        );
        assert!(timed.starts_with("[timed out after 1s]"), "got: {timed}");

        #[cfg(windows)]
        let large_cmd = "1..2000 | ForEach-Object { \"line-$_\" }";
        #[cfg(not(windows))]
        let large_cmd = "i=1; while [ $i -le 2000 ]; do echo line-$i; i=$((i+1)); done";
        let full = exec_builtin(
            "run_command",
            &json!({"command": large_cmd}),
            &pdir,
            &cancel,
            &mut session,
        );
        assert!(
            full.lines().any(|l| l == "line-1")
                && full.lines().any(|l| l == "line-1000")
                && full.lines().any(|l| l == "line-2000"),
            "command output was truncated"
        );
        assert!(!full.contains("omitted") && !full.contains("capped"), "command output was truncated");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn consecutive_empty_search_nudges_escalate() {
        let mut session = ToolSession::new();
        let mut o1 = ExecOutcome {
            ok: true,
            output: "Search \"x\" (0 results):".into(),
            read_range: None,
            search_count: Some(0),
            search_all_failed: false,
            images: Vec::new(),
        };
        session.record_outcome("web_search", &mut o1);
        assert!(o1.output.contains("Try one broader query"));

        let mut o2 = ExecOutcome {
            ok: true,
            output: "Search \"y\" (0 results):".into(),
            read_range: None,
            search_count: Some(0),
            search_all_failed: false,
            images: Vec::new(),
        };
        session.record_outcome("web_search", &mut o2);
        assert!(o2.output.contains("Stop searching"));
    }

    #[test]
    fn code_verify_hint_detects_sibling_tests_and_skips_non_code() {
        let dir = make_temp_dir("hints");
        fs::write(dir.join("billing.py"), "def f(): pass\n").unwrap();
        fs::write(dir.join("test_billing.py"), "import unittest\n").unwrap();
        fs::write(dir.join("stats.py"), "print(1)\n").unwrap();
        fs::write(dir.join("notes.md"), "# notes\n").unwrap();

        let pdir = dir.to_string_lossy().into_owned();
        assert_eq!(
            code_verify_hint(&pdir, "billing.py"),
            " [tests: test_billing.py — run to verify]"
        );
        assert_eq!(
            code_verify_hint(&pdir, "stats.py"),
            " [verify with run_command]"
        );
        assert_eq!(code_verify_hint(&pdir, "notes.md"), "");
        assert_eq!(code_verify_hint(&pdir, "test_billing.py"), "");

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn shape_tool_output_short_output_is_unchanged_and_writes_no_file() {
        let base = make_temp_dir("shape_short");
        let spill_dir = base.join("spill");
        let raw = "short output\nwith two lines — ünicode 🙂";
        let shaped = shape_tool_output(raw, &spill_dir, "short");
        assert_eq!(shaped, raw);
        assert!(!spill_dir.exists(), "short output must not create the spill dir");

        // Exactly at the budget is still a pass-through.
        let at_limit = "x".repeat(MAX_TOOL_RESULT_CHARS);
        let shaped_at_limit = shape_tool_output(&at_limit, &spill_dir, "at_limit");
        assert_eq!(shaped_at_limit, at_limit);
        assert!(!spill_dir.exists(), "output at the budget must not spill");

        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn shape_tool_output_large_ascii_is_bounded_with_head_tail_notice_and_spill() {
        let base = make_temp_dir("shape_large");
        let spill_dir = base.join("nested").join("spill");
        let mut raw = String::from("HEAD-MARKER-START\n");
        for i in 0..1000 {
            raw.push_str(&format!("row {i:04} abcdefghijklmnopqrstuvwxyz\n"));
        }
        raw.push_str("MIDDLE-OMITTED-MARKER\n");
        for i in 1000..2000 {
            raw.push_str(&format!("row {i:04} abcdefghijklmnopqrstuvwxyz\n"));
        }
        raw.push_str("TAIL-MARKER-END\n");
        assert!(raw.len() > MAX_TOOL_RESULT_CHARS);

        let spill_path = spill_dir.join("big_ascii.txt");
        let shaped = shape_tool_output(&raw, &spill_dir, "big_ascii");

        // Bounded, with the head marker at the start and the tail marker at the end.
        assert!(
            shaped.len() <= MAX_TOOL_RESULT_CHARS,
            "shaped length {} exceeds budget {}",
            shaped.len(),
            MAX_TOOL_RESULT_CHARS
        );
        assert!(shaped.starts_with("HEAD-MARKER-START\n"));
        assert!(shaped.ends_with("TAIL-MARKER-END\n"));
        assert!(!shaped.contains("MIDDLE-OMITTED-MARKER"), "middle should be omitted from inline output");
        assert!(shaped.contains("[... output trimmed for context:"));
        assert!(shaped.contains("Full output saved at "));
        assert!(shaped.contains("Use read_file with start_line/end_line or search_files on that path"));

        // Split the shaped string into head, notice, and tail.
        let notice_start = shaped.find("\n\n[... output trimmed").expect("notice start");
        let end_marker = " ...]\n\n";
        let notice_end =
            notice_start + shaped[notice_start..].find(end_marker).expect("notice end") + end_marker.len();
        let notice = &shaped[notice_start..notice_end];
        let head = &shaped[..notice_start];
        let tail = &shaped[notice_end..];
        assert_eq!(head.len(), TOOL_RESULT_HEAD_CHARS, "ASCII head should use the full head budget");
        assert!(raw.starts_with(head));
        assert!(tail.len() > MAX_TOOL_RESULT_CHARS / 2, "tail should carry a substantial remainder");
        assert!(raw.ends_with(tail));
        let omitted = raw.len() - head.len() - tail.len();
        assert!(omitted > 0);

        // Notice carries byte/line counts, omitted bytes, and the absolute spill path.
        assert!(notice.contains(&format!("{} bytes / {} lines total", raw.len(), raw.lines().count())));
        assert!(notice.contains(&format!("omitted {omitted} bytes")));
        let abs_path = display_abs_path(&spill_path);
        assert!(Path::new(&abs_path).is_absolute(), "spill path should be absolute: {abs_path}");
        assert!(notice.contains(&format!("Full output saved at {abs_path}.")), "notice: {notice}");
        assert!(!abs_path.starts_with(r"\\?\"), "verbatim prefix should be stripped: {abs_path}");

        // The spilled file is complete and byte-identical to the raw output.
        assert!(spill_path.is_file(), "spilled file should exist at {abs_path}");
        assert_eq!(fs::read(&spill_path).unwrap(), raw.as_bytes());

        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn shape_tool_output_is_utf8_safe_at_head_and_tail_boundaries() {
        let base = make_temp_dir("shape_unicode");
        let spill_dir = base.join("spill");
        // 3-byte and 4-byte code points guarantee the byte budgets fall mid-character.
        let raw = format!("HEAD-é-日\n{}\n-TAIL-🙂\n", "日🦀".repeat(3000));
        assert!(raw.len() > MAX_TOOL_RESULT_CHARS);

        let shaped = shape_tool_output(&raw, &spill_dir, "unicode_大");
        assert!(shaped.len() <= MAX_TOOL_RESULT_CHARS, "shaped {} bytes", shaped.len());
        assert!(!shaped.contains('\u{FFFD}'), "no replacement characters from a bad slice");
        assert!(shaped.starts_with("HEAD-é-日\n"));
        assert!(shaped.ends_with("\n-TAIL-🙂\n"));
        assert!(shaped.contains(&format!("{} bytes / 3 lines total", raw.len())));
        assert!(shaped.contains("[... output trimmed for context:"));

        let notice_start = shaped.find("\n\n[... output trimmed").unwrap();
        let end_marker = " ...]\n\n";
        let notice_end =
            notice_start + shaped[notice_start..].find(end_marker).unwrap() + end_marker.len();
        let head = &shaped[..notice_start];
        let tail = &shaped[notice_end..];
        assert!(head.len() <= TOOL_RESULT_HEAD_CHARS);
        assert!(!head.is_empty() && !tail.is_empty());
        assert!(raw.starts_with(head));
        assert!(raw.ends_with(tail));
        let omitted = raw.len() - head.len() - tail.len();
        assert!(omitted > 0);
        assert!(shaped.contains(&format!("omitted {omitted} bytes")));

        let spill_path = spill_dir.join("unicode_大.txt");
        assert_eq!(fs::read(&spill_path).unwrap(), raw.as_bytes());
        assert!(shaped.contains(&display_abs_path(&spill_path)));

        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn shape_tool_output_auto_creates_spill_dir() {
        let base = make_temp_dir("shape_dir");
        let spill_dir = base.join("deeply").join("nested").join("spill");
        assert!(!spill_dir.exists());
        let raw = "nested spill line\n".repeat(2000);
        assert!(raw.len() > MAX_TOOL_RESULT_CHARS);

        let shaped = shape_tool_output(&raw, &spill_dir, "nested");
        assert!(spill_dir.is_dir(), "spill dir should be created automatically");
        let spill_path = spill_dir.join("nested.txt");
        assert!(spill_path.is_file());
        assert_eq!(fs::read(&spill_path).unwrap(), raw.as_bytes());
        assert!(shaped.contains(&display_abs_path(&spill_path)));

        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn shape_tool_output_survives_tiny_limits_and_spill_write_failure() {
        let base = make_temp_dir("shape_limits");
        let end_marker = " ...]\n\n";

        // A spill "directory" that is actually a regular file makes the write fail.
        let blocker = base.join("not_a_dir");
        fs::write(&blocker, "x").unwrap();
        let raw = "alpha-é-日-🦀\n".repeat(1500);
        assert!(raw.len() > MAX_TOOL_RESULT_CHARS);
        let shaped = shape_tool_output(&raw, &blocker, "odd-name");
        assert!(shaped.len() <= MAX_TOOL_RESULT_CHARS, "shaped {} bytes", shaped.len());
        assert!(shaped.contains("[... output trimmed for context:"));
        assert!(shaped.contains("Full-output spill failed:"), "notice should report failed spill");
        assert!(shaped.contains("not_a_dir"));
        assert!(!blocker.join("odd-name.txt").exists());
        let notice_start = shaped.find("\n\n[... output trimmed").unwrap();
        let notice_end =
            notice_start + shaped[notice_start..].find(end_marker).unwrap() + end_marker.len();
        let head = &shaped[..notice_start];
        let tail = &shaped[notice_end..];
        assert!(head.len() <= TOOL_RESULT_HEAD_CHARS);
        assert!(raw.starts_with(head));
        assert!(!tail.is_empty(), "tail should still be shown when the spill fails");
        assert!(raw.ends_with(tail));
        let omitted = raw.len() - head.len() - tail.len();
        assert!(omitted > 0);
        assert!(shaped.contains(&format!("omitted {omitted} bytes")));

        // Tiny/odd limits over multibyte text never panic and always slice on char boundaries.
        let odd = "aé日🦀\n".repeat(40);
        for (max, head_budget) in [
            (0usize, 0usize),
            (1, 1),
            (2, 7),
            (3, 2),
            (5, 3),
            (11, 4),
            (31, 16),
            (100, 1),
            (100, 99),
            (440, 100),
            (1000, 500),
        ] {
            let dir = base.join(format!("limits_{max}_{head_budget}"));
            let out = shape_tool_output_with_limits(&odd, &dir, "odd", max, head_budget);
            if odd.len() <= max {
                assert_eq!(out, odd);
                assert!(!dir.exists());
                continue;
            }
            assert!(dir.join("odd.txt").is_file(), "max={max} head={head_budget}");
            assert_eq!(fs::read(dir.join("odd.txt")).unwrap(), odd.as_bytes());
            assert!(out.contains("[... output trimmed for context:"), "max={max} head={head_budget}");
            let ns = out.find("\n\n[... output trimmed").unwrap();
            let ne = ns + out[ns..].find(end_marker).unwrap() + end_marker.len();
            let head = &out[..ns];
            let tail = &out[ne..];
            assert!(head.len() <= head_budget, "head exceeded budget for max={max} head={head_budget}");
            assert!(odd.starts_with(head), "head is not a raw prefix for max={max} head={head_budget}");
            assert!(odd.ends_with(tail), "tail is not a raw suffix for max={max} head={head_budget}");
            let omitted = odd.len() - head.len() - tail.len();
            assert!(out.contains(&format!("omitted {omitted} bytes")));
        }

        let _ = fs::remove_dir_all(base);
    }

    #[cfg(windows)]
    #[test]
    fn kill_process_tree_terminates_spawned_process() {
        use std::os::windows::process::CommandExt;
        use std::process::{Command, Stdio};
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut child = Command::new("powershell")
            .args(["-NoProfile", "-Command", "Start-Sleep -Seconds 30"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .expect("spawn helper powershell");
        let pid = child.id();
        kill_process_tree(pid);
        let start = Instant::now();
        let mut exited = false;
        while start.elapsed() < Duration::from_secs(10) {
            match child.try_wait() {
                Ok(Some(_)) => {
                    exited = true;
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(25)),
                Err(_) => break,
            }
        }
        if !exited {
            let _ = child.kill();
            let _ = child.wait();
        }
        assert!(exited, "taskkill /PID <pid> /T /F did not terminate the spawned process");
    }
}
