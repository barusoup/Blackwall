//! Desktop computer-use backend for Chat mode (`computer` tool).
//!
//! One compact `computer` tool exposes screen capture plus real mouse/keyboard
//! automation on Windows, and file/folder/URL/app launching on every desktop
//! OS. Windows is the primary target: screenshots and input automation run
//! through Windows PowerShell with hidden windows and DPI-aware screen
//! coordinates. macOS/Linux support `open`, best-effort screenshots via common
//! tools, and return clear "unsupported on this OS" errors for input.
//!
//! Model-supplied text, open targets, and screenshot paths are passed to
//! PowerShell through environment variables, never interpolated into script
//! text; scripts are base64-encoded UTF-16LE (`-EncodedCommand`) and the only
//! values formatted into script bodies are integers validated here first. No
//! shell is ever invoked on model-supplied strings.

use crate::tools::{ExecOutcome, MediaImage};
use serde_json::{Value, json};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf, absolute};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SUPPORTED_ACTIONS: &[&str] = &[
    "screenshot",
    "open",
    "click",
    "move",
    "drag",
    "type",
    "key",
    "scroll",
    "wait",
];
const MIN_COORD: i64 = -100_000;
const MAX_COORD: i64 = 100_000;
const MIN_WAIT_MS: i64 = 100;
const MAX_WAIT_MS: i64 = 5_000;
const MAX_SCROLL_NOTCHES: i64 = 50;
const MAX_TEXT_CHARS: usize = 4_000;
const SCREENSHOT_TIMEOUT: Duration = Duration::from_secs(20);
#[cfg(windows)]
const INPUT_TIMEOUT: Duration = Duration::from_secs(12);
#[cfg(windows)]
const OPEN_TIMEOUT: Duration = Duration::from_secs(20);

/// OpenAI function-tool schema for the single `computer` tool.
pub fn tool_definition() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "computer",
            "description": "Use the user's real desktop. Coordinates are global screen pixels on the primary display (origin 0,0 at its top-left); screenshot images are captured in those same pixels, so take a screenshot first to locate targets and take another afterwards to verify the result. Actions: screenshot (capture the primary display as a PNG image), open (launch a file, folder, http(s) URL, or application), click, move, drag, scroll (mouse), type (text into the focused window), key (a key or chord such as enter, ctrl+l, alt+tab, shift+tab, escape, win+r), and wait. Use action=open (or send_file) to show user-facing artifacts such as reports, images, or folders instead of automating an editor. Routine desktop actions are pre-approved: route them directly without asking permission, but avoid destructive or harmful actions (deleting user files, purchases, sending messages, changing system settings) unless the user clearly asked for them.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["screenshot", "open", "click", "move", "drag", "type", "key", "scroll", "wait"], "description": "Which desktop action to run." },
                    "target": { "type": "string", "description": "open: file or folder path (relative paths resolve against the project dir), http(s) URL, or application name such as \"notepad\"." },
                    "path": { "type": "string", "description": "screenshot: optional output path, relative to the project dir (default screenshots/screen-<timestamp>.png). Always saved as PNG." },
                    "x": { "type": "integer", "description": "Screen x pixel coordinate (click, move; optional for scroll)." },
                    "y": { "type": "integer", "description": "Screen y pixel coordinate (click, move; optional for scroll)." },
                    "button": { "type": "string", "enum": ["left", "right", "middle"], "description": "click/drag mouse button (default left)." },
                    "count": { "type": "integer", "enum": [1, 2], "description": "click: 1 (default) or 2 for a double-click." },
                    "from_x": { "type": "integer", "description": "drag: start screen x pixel." },
                    "from_y": { "type": "integer", "description": "drag: start screen y pixel." },
                    "to_x": { "type": "integer", "description": "drag: end screen x pixel." },
                    "to_y": { "type": "integer", "description": "drag: end screen y pixel." },
                    "text": { "type": "string", "description": "type: text to type into the focused window; newline presses Enter and tab presses Tab." },
                    "combo": { "type": "string", "description": "key: a key or chord, e.g. enter, ctrl+l, alt+tab, shift+tab, escape, win+r, ctrl+shift+esc." },
                    "key": { "type": "string", "description": "key: alias of combo." },
                    "delta": { "type": "integer", "description": "scroll: vertical wheel notches, positive = up, negative = down (-50..50)." },
                    "horizontal": { "type": "integer", "description": "scroll: optional horizontal wheel notches, positive = right, negative = left (-50..50)." },
                    "ms": { "type": "integer", "description": "wait: milliseconds, 100-5000 (out-of-range values are clamped)." }
                },
                "required": ["action"]
            }
        }
    })
}

fn done(output: String) -> ExecOutcome {
    ExecOutcome {
        ok: true,
        output,
        read_range: None,
        search_count: None,
        search_all_failed: false,
        images: Vec::new(),
    }
}

fn failed(msg: impl AsRef<str>) -> ExecOutcome {
    ExecOutcome {
        ok: false,
        output: format!("error: {}", msg.as_ref()),
        read_range: None,
        search_count: None,
        search_all_failed: false,
        images: Vec::new(),
    }
}

/// Execute one `computer` tool call. The cancel token is checked before any
/// action is permitted to touch the desktop, between steps, and while child
/// automation processes are running.
pub fn execute(args: &Value, project_dir: &str, cancel: &AtomicBool) -> ExecOutcome {
    if cancel.load(Ordering::SeqCst) {
        return failed("cancelled");
    }
    match run_action(args, project_dir, cancel) {
        Ok(out) => out,
        Err(msg) => failed(msg),
    }
}

fn run_action(args: &Value, project_dir: &str, cancel: &AtomicBool) -> Result<ExecOutcome, String> {
    let Some(action) = args.get("action").and_then(Value::as_str) else {
        return Err(format!(
            "missing action (string); expected one of: {}",
            SUPPORTED_ACTIONS.join(", ")
        ));
    };
    match action {
        "screenshot" => {
            if let Some(v) = args.get("path") {
                if !v.is_null() && !v.is_string() {
                    return Err("path must be a string".into());
                }
            }
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0);
            let resolved = resolve_screenshot_path(
                project_dir,
                args.get("path").and_then(Value::as_str),
                now_ms,
            );
            let path = absolute(&resolved).unwrap_or(resolved);
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!("create screenshot directory {}: {e}", parent.display())
                    })?;
                }
            }
            let (w, h) = capture_screenshot(&path, cancel)?;
            if cancel.load(Ordering::SeqCst) {
                let _ = fs::remove_file(&path);
                return Err("cancelled".into());
            }
            let shown = display_path(&path, project_dir);
            let mut out = done(format!(
                "Captured the primary display ({w}x{h}) to {shown}. The PNG is attached as an image; its pixels are global screen coordinates (top-left origin), ready for click/move/scroll. Take another screenshot after changing the screen to verify the result."
            ));
            out.images.push(MediaImage {
                path,
                caption: "Screen".to_string(),
            });
            Ok(out)
        }
        "open" => {
            let Some(target) = args.get("target").and_then(Value::as_str) else {
                return Err("missing target (string) for action=open".into());
            };
            let plan = plan_open(target, project_dir)?;
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            let msg = match plan {
                OpenPlan::Url(u) => open_target(&u)?,
                OpenPlan::ExistingPath(p) => open_target(&p.to_string_lossy())?,
                OpenPlan::App(a) => open_target(&a)?,
            };
            Ok(done(msg))
        }
        "click" => {
            let x = coord_arg(args, "x")?;
            let y = coord_arg(args, "y")?;
            let button = button_arg(args)?;
            let count = count_arg(args)?;
            let label = if count == 1 {
                format!(
                    "Clicked {} button at screen ({x}, {y}).",
                    button_name(button)
                )
            } else {
                format!(
                    "Double-clicked {} button at screen ({x}, {y}).",
                    button_name(button)
                )
            };
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            #[cfg(windows)]
            {
                let call = format!("[BwInput]::Click({x}, {y}, {button}, {count})");
                run_input(&call, &[], INPUT_TIMEOUT, cancel)?;
                Ok(done(label))
            }
            #[cfg(not(windows))]
            {
                let _ = (&label, button);
                Err(unsupported_input("click"))
            }
        }
        "move" => {
            let x = coord_arg(args, "x")?;
            let y = coord_arg(args, "y")?;
            let label = format!("Moved cursor to screen ({x}, {y}).");
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            #[cfg(windows)]
            {
                let call = format!("[BwInput]::Move({x}, {y})");
                run_input(&call, &[], INPUT_TIMEOUT, cancel)?;
                Ok(done(label))
            }
            #[cfg(not(windows))]
            {
                let _ = &label;
                Err(unsupported_input("move"))
            }
        }
        "drag" => {
            let from_x = coord_arg(args, "from_x")?;
            let from_y = coord_arg(args, "from_y")?;
            let to_x = coord_arg(args, "to_x")?;
            let to_y = coord_arg(args, "to_y")?;
            let button = button_arg(args)?;
            let label = format!(
                "Dragged {} button from screen ({from_x}, {from_y}) to ({to_x}, {to_y}).",
                button_name(button)
            );
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            #[cfg(windows)]
            {
                let call = format!("[BwInput]::Drag({from_x}, {from_y}, {to_x}, {to_y}, {button})");
                run_input(&call, &[], INPUT_TIMEOUT, cancel)?;
                Ok(done(label))
            }
            #[cfg(not(windows))]
            {
                let _ = (&label, button);
                Err(unsupported_input("drag"))
            }
        }
        "scroll" => {
            let delta = scroll_arg(args, "delta")?;
            let horizontal = match args.get("horizontal") {
                None | Some(Value::Null) => 0,
                Some(_) => scroll_arg(args, "horizontal")?,
            };
            let xv = match args.get("x") {
                None | Some(Value::Null) => None,
                Some(_) => Some(coord_arg(args, "x")?),
            };
            let yv = match args.get("y") {
                None | Some(Value::Null) => None,
                Some(_) => Some(coord_arg(args, "y")?),
            };
            let (x, y, has_pos) = match (xv, yv) {
                (Some(x), Some(y)) => (x, y, true),
                (None, None) => (0, 0, false),
                _ => return Err("x and y must be provided together for action=scroll".into()),
            };
            if delta == 0 && horizontal == 0 {
                return Err("scroll needs a non-zero delta or horizontal".into());
            }
            let phrase = scroll_phrase(delta, horizontal);
            let at = if has_pos {
                format!(" at screen ({x}, {y})")
            } else {
                String::new()
            };
            let label = format!("Scrolled {phrase}{at}.");
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            #[cfg(windows)]
            {
                let call = format!(
                    "[BwInput]::Scroll({x}, {y}, {}, {delta}, {horizontal})",
                    if has_pos { 1 } else { 0 }
                );
                run_input(&call, &[], INPUT_TIMEOUT, cancel)?;
                Ok(done(label))
            }
            #[cfg(not(windows))]
            {
                let _ = &label;
                Err(unsupported_input("scroll"))
            }
        }
        "type" => {
            let Some(text) = args.get("text").and_then(Value::as_str) else {
                return Err("missing text (string) for action=type".into());
            };
            validate_text(text)?;
            if text.is_empty() {
                return Ok(done("Typed nothing (empty text).".into()));
            }
            let count = text.chars().count();
            let label = format!(
                "Typed {count} character{} into the focused window.",
                if count == 1 { "" } else { "s" }
            );
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            #[cfg(windows)]
            {
                type_text_ps(text, cancel)?;
                Ok(done(label))
            }
            #[cfg(not(windows))]
            {
                let _ = (&label, text);
                Err(unsupported_input("type"))
            }
        }
        "key" => {
            let combo_val = args.get("combo").or_else(|| args.get("key"));
            let Some(combo) = combo_val.and_then(Value::as_str) else {
                return Err(
                    "missing combo: provide a key or chord such as \"enter\", \"ctrl+l\", \"alt+tab\", or \"win+r\""
                        .into(),
                );
            };
            let stroke = parse_key_combo(combo)?;
            let label = format!("Pressed key `{}`.", clip(combo.trim(), 40));
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            match stroke {
                KeyStroke::Text(t) => {
                    #[cfg(windows)]
                    {
                        type_text_ps(&t, cancel)?;
                        Ok(done(label))
                    }
                    #[cfg(not(windows))]
                    {
                        let _ = (&t, &label);
                        Err(unsupported_input("key"))
                    }
                }
                KeyStroke::Chord { modifiers, key } => {
                    #[cfg(windows)]
                    {
                        let call = chord_call(&modifiers, key);
                        run_input(&call, &[], INPUT_TIMEOUT, cancel)?;
                        Ok(done(label))
                    }
                    #[cfg(not(windows))]
                    {
                        let _ = (&modifiers, &key, &label);
                        Err(unsupported_input("key"))
                    }
                }
            }
        }
        "wait" => {
            let ms = int_arg(args, "ms")?;
            let clamped = clamp_wait_ms(ms);
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            if !wait_respecting_cancel(clamped, cancel) {
                return Err("cancelled".into());
            }
            Ok(done(format!("Waited {clamped} ms.")))
        }
        other => Err(format!(
            "unknown action `{other}`; expected one of: {}",
            SUPPORTED_ACTIONS.join(", ")
        )),
    }
}

// ---------------------------------------------------------------------------
// Argument validation
// ---------------------------------------------------------------------------

fn int_arg(args: &Value, name: &str) -> Result<i64, String> {
    match args.get(name) {
        None | Some(Value::Null) => Err(format!("missing {name}")),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                Ok(i)
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u).map_err(|_| format!("{name} is out of range"))
            } else if let Some(f) = n.as_f64() {
                if f.is_finite() && f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64
                {
                    Ok(f as i64)
                } else {
                    Err(format!("{name} must be an integer"))
                }
            } else {
                Err(format!("{name} must be an integer"))
            }
        }
        Some(_) => Err(format!("{name} must be an integer")),
    }
}

fn coord_arg(args: &Value, name: &str) -> Result<i64, String> {
    let v = int_arg(args, name)?;
    if !(MIN_COORD..=MAX_COORD).contains(&v) {
        return Err(format!(
            "{name} must be between {MIN_COORD} and {MAX_COORD} screen pixels (got {v})"
        ));
    }
    Ok(v)
}

/// Mouse button id: 0 = left (default), 1 = right, 2 = middle.
fn button_arg(args: &Value) -> Result<i64, String> {
    match args.get("button") {
        None | Some(Value::Null) => Ok(0),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "left" => Ok(0),
            "right" => Ok(1),
            "middle" => Ok(2),
            other => Err(format!(
                "invalid button `{other}`: expected \"left\", \"right\", or \"middle\""
            )),
        },
        Some(_) => Err("button must be a string: \"left\", \"right\", or \"middle\"".into()),
    }
}

fn count_arg(args: &Value) -> Result<i64, String> {
    match args.get("count") {
        None | Some(Value::Null) => Ok(1),
        Some(_) => {
            let c = int_arg(args, "count")?;
            if c != 1 && c != 2 {
                return Err(format!("count must be 1 or 2 for click (got {c})"));
            }
            Ok(c)
        }
    }
}

fn scroll_arg(args: &Value, name: &str) -> Result<i64, String> {
    let v = int_arg(args, name)?;
    if !(-MAX_SCROLL_NOTCHES..=MAX_SCROLL_NOTCHES).contains(&v) {
        return Err(format!(
            "{name} must be between -{MAX_SCROLL_NOTCHES} and {MAX_SCROLL_NOTCHES} wheel notches (got {v})"
        ));
    }
    Ok(v)
}

fn button_name(button: i64) -> &'static str {
    match button {
        0 => "left",
        1 => "right",
        _ => "middle",
    }
}

fn scroll_phrase(delta: i64, horizontal: i64) -> String {
    fn part(n: i64, positive: &str, negative: &str) -> Option<String> {
        if n == 0 {
            return None;
        }
        let unit = if n.abs() == 1 { "notch" } else { "notches" };
        Some(format!(
            "{} {} {unit}",
            if n > 0 { positive } else { negative },
            n.abs()
        ))
    }
    let parts: Vec<String> = [part(delta, "up", "down"), part(horizontal, "right", "left")]
        .into_iter()
        .flatten()
        .collect();
    parts.join(" and ")
}

fn clamp_wait_ms(ms: i64) -> u64 {
    ms.clamp(MIN_WAIT_MS, MAX_WAIT_MS) as u64
}

fn validate_text(text: &str) -> Result<(), String> {
    let count = text.chars().count();
    if count > MAX_TEXT_CHARS {
        return Err(format!(
            "text is too long to type ({count} characters; maximum is {MAX_TEXT_CHARS})"
        ));
    }
    if let Some(bad) = text
        .chars()
        .find(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        return Err(format!(
            "text contains an unsupported control character (U+{:04X}); only newline, carriage return, and tab are allowed",
            bad as u32
        ));
    }
    Ok(())
}

/// Sleep for `ms`, waking at least every 25 ms to observe cancellation.
/// Returns `false` when cancelled early.
fn wait_respecting_cancel(ms: u64, cancel: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_millis(ms);
    loop {
        if cancel.load(Ordering::SeqCst) {
            return false;
        }
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        std::thread::sleep((deadline - now).min(Duration::from_millis(25)));
    }
}

// ---------------------------------------------------------------------------
// Keyboard chords (parsed in Rust, sent natively on Windows via SendInput)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KeyDef {
    vk: u16,
    extended: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum KeyStroke {
    /// A plain character (no modifiers): typed as Unicode so it works with any
    /// keyboard layout.
    Text(String),
    /// Modifiers held around one virtual-key tap.
    Chord {
        /// Modifier virtual keys in press order, with their extended flag.
        modifiers: Vec<(u16, bool)>,
        key: KeyDef,
    },
}

#[derive(Debug, Default, Clone, Copy)]
struct ModSet {
    ctrl: bool,
    shift: bool,
    alt: bool,
    win: bool,
}

impl ModSet {
    fn is_empty(self) -> bool {
        !self.ctrl && !self.shift && !self.alt && !self.win
    }
}

/// Map a named key (already lowercased) to its Windows virtual-key code.
fn named_key(name: &str) -> Option<KeyDef> {
    if let Some(n) = name.strip_prefix('f').and_then(|r| r.parse::<u16>().ok()) {
        if (1..=24).contains(&n) {
            return Some(KeyDef {
                vk: 0x6F + n,
                extended: false,
            });
        }
    }
    let k = |vk: u16, extended: bool| KeyDef { vk, extended };
    Some(match name {
        "enter" | "return" => k(0x0D, false),
        "tab" => k(0x09, false),
        "escape" | "esc" => k(0x1B, false),
        "space" | "spacebar" => k(0x20, false),
        "backspace" | "back" | "bksp" | "bs" => k(0x08, false),
        "delete" | "del" => k(0x2E, true),
        "insert" | "ins" => k(0x2D, true),
        "home" => k(0x24, true),
        "end" => k(0x23, true),
        "pageup" | "pgup" | "prior" => k(0x21, true),
        "pagedown" | "pgdn" | "next" => k(0x22, true),
        "up" | "arrowup" => k(0x26, true),
        "down" | "arrowdown" => k(0x28, true),
        "left" | "arrowleft" => k(0x25, true),
        "right" | "arrowright" => k(0x27, true),
        "capslock" | "caps" => k(0x14, false),
        "numlock" => k(0x90, true),
        "scrolllock" => k(0x91, false),
        "printscreen" | "prtsc" | "prtscn" | "print" => k(0x2C, true),
        "pause" | "break" => k(0x13, false),
        "apps" | "menu" | "contextmenu" => k(0x5D, true),
        "ctrl" | "control" => k(0x11, false),
        "shift" => k(0x10, false),
        "alt" => k(0x12, false),
        "win" | "windows" | "meta" | "super" | "cmd" | "command" => k(0x5B, true),
        "plus" => k(0xBB, false),
        "minus" => k(0xBD, false),
        "comma" => k(0xBC, false),
        "period" | "dot" => k(0xBE, false),
        "slash" => k(0xBF, false),
        "backslash" => k(0xDC, false),
        "semicolon" => k(0xBA, false),
        "quote" | "apostrophe" => k(0xDE, false),
        "grave" | "backtick" | "backquote" | "tilde" => k(0xC0, false),
        "leftbracket" | "bracketleft" | "openbracket" => k(0xDB, false),
        "rightbracket" | "bracketright" | "closebracket" => k(0xDD, false),
        _ => return None,
    })
}

/// Map a single character used inside a chord to (key, needs implicit Shift).
/// Letters/digits use their virtual key; punctuation follows the US layout.
fn char_key(ch: char) -> Option<(KeyDef, bool)> {
    let plain = |vk: u16| {
        (
            KeyDef {
                vk,
                extended: false,
            },
            false,
        )
    };
    let shifted = |vk: u16| {
        (
            KeyDef {
                vk,
                extended: false,
            },
            true,
        )
    };
    if ch.is_ascii_lowercase() {
        return Some(plain(ch.to_ascii_uppercase() as u16));
    }
    if ch.is_ascii_uppercase() {
        return Some((
            KeyDef {
                vk: ch as u16,
                extended: false,
            },
            true,
        ));
    }
    if ch.is_ascii_digit() {
        return Some(plain(ch as u16));
    }
    match ch {
        ' ' => Some(plain(0x20)),
        '-' => Some(plain(0xBD)),
        '_' => Some(shifted(0xBD)),
        '=' => Some(plain(0xBB)),
        '+' => Some(shifted(0xBB)),
        '[' => Some(plain(0xDB)),
        '{' => Some(shifted(0xDB)),
        ']' => Some(plain(0xDD)),
        '}' => Some(shifted(0xDD)),
        '\\' => Some(plain(0xDC)),
        '|' => Some(shifted(0xDC)),
        ';' => Some(plain(0xBA)),
        ':' => Some(shifted(0xBA)),
        '\'' => Some(plain(0xDE)),
        '"' => Some(shifted(0xDE)),
        ',' => Some(plain(0xBC)),
        '<' => Some(shifted(0xBC)),
        '.' => Some(plain(0xBE)),
        '>' => Some(shifted(0xBE)),
        '/' => Some(plain(0xBF)),
        '?' => Some(shifted(0xBF)),
        '`' => Some(plain(0xC0)),
        '~' => Some(shifted(0xC0)),
        _ => None,
    }
}

/// Parse a key or chord such as `enter`, `ctrl+l`, `alt+tab`, `win+r`, or
/// `ctrl++`. Plain single characters become Unicode text; chords become
/// native virtual-key combos (Win and all common chords work, unlike SendKeys).
fn parse_key_combo(input: &str) -> Result<KeyStroke, String> {
    let raw = input.trim();
    if raw.is_empty() {
        return Err("key combo is empty".into());
    }
    let chars: Vec<char> = raw.chars().collect();
    if chars.len() == 1 {
        let ch = chars[0];
        if ch.is_control() {
            return Err(format!(
                "key `{}` is a control character; use a named key such as enter or tab",
                clip(raw, 20)
            ));
        }
        return Ok(KeyStroke::Text(raw.to_string()));
    }
    // A chord ending in "++" uses '+' itself as the final key (e.g. ctrl++).
    let (mod_part, key_part) = if raw.ends_with("++") {
        (&raw[..raw.len() - 2], "+")
    } else {
        match raw.rfind('+') {
            Some(i) => (&raw[..i], &raw[i + 1..]),
            None => ("", raw),
        }
    };
    let mut flags = ModSet::default();
    if !mod_part.trim().is_empty() {
        for tok in mod_part.split('+') {
            let t = tok.trim();
            if t.is_empty() {
                return Err(format!("invalid key combo `{raw}`: empty modifier"));
            }
            match t.to_ascii_lowercase().as_str() {
                "ctrl" | "control" => flags.ctrl = true,
                "shift" => flags.shift = true,
                "alt" => flags.alt = true,
                "win" | "windows" | "meta" | "super" | "cmd" | "command" => flags.win = true,
                other => {
                    return Err(format!(
                        "unknown modifier `{other}` in key combo `{raw}` (supported: ctrl, shift, alt, win)"
                    ));
                }
            }
        }
    }
    let key_text = key_part.trim();
    if key_text.is_empty() {
        return Err(format!("invalid key combo `{raw}`: missing key after `+`"));
    }
    let key_chars: Vec<char> = key_text.chars().collect();
    let mut implicit_shift = false;
    let key = if key_chars.len() == 1 {
        let ch = key_chars[0];
        if flags.is_empty() {
            if ch.is_control() {
                return Err(format!(
                    "key `{}` is a control character; use a named key such as enter or tab",
                    clip(key_text, 20)
                ));
            }
            return Ok(KeyStroke::Text(ch.to_string()));
        }
        match char_key(ch) {
            Some((def, shift)) => {
                implicit_shift = shift;
                def
            }
            None => {
                return Err(format!(
                    "unsupported key `{key_text}` in combo `{raw}`: non-ASCII characters can only be typed without modifiers"
                ));
            }
        }
    } else {
        let lower = key_text.to_ascii_lowercase();
        match named_key(&lower) {
            Some(def) => def,
            None => return Err(format!("unknown key `{key_text}` in combo `{raw}`")),
        }
    };
    if key.vk == 0x2E && flags.ctrl && flags.alt && !flags.shift && !flags.win {
        return Err(
            "ctrl+alt+delete is reserved by Windows and cannot be simulated; ask the user to press it"
                .into(),
        );
    }
    if implicit_shift {
        flags.shift = true;
    }
    let mut modifiers = Vec::new();
    if flags.win {
        modifiers.push((0x5B, true));
    }
    if flags.ctrl {
        modifiers.push((0x11, false));
    }
    if flags.shift {
        modifiers.push((0x10, false));
    }
    if flags.alt {
        modifiers.push((0x12, false));
    }
    Ok(KeyStroke::Chord { modifiers, key })
}

// ---------------------------------------------------------------------------
// Opening files, folders, URLs, and apps
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
enum OpenPlan {
    Url(String),
    ExistingPath(PathBuf),
    App(String),
}

fn validate_target_text(target: &str) -> Result<(), String> {
    if target.trim().is_empty() {
        return Err(
            "empty target: provide a file, folder, http(s) URL, or application name".into(),
        );
    }
    if target.chars().any(char::is_control) {
        return Err(
            "target contains control characters (newlines, tabs, and NUL are not allowed)".into(),
        );
    }
    Ok(())
}

/// The remainder of an http(s) URL, or `None` when the target is not one.
fn http_rest(target: &str) -> Option<&str> {
    let lower = target.to_ascii_lowercase();
    if lower.starts_with("https://") {
        Some(&target[8..])
    } else if lower.starts_with("http://") {
        Some(&target[7..])
    } else {
        None
    }
}

fn looks_like_url(target: &str) -> bool {
    http_rest(target).is_some()
}

fn validate_http_url(target: &str) -> Result<(), String> {
    let Some(rest) = http_rest(target) else {
        return Err(format!(
            "invalid URL `{}`: only http:// and https:// URLs are supported",
            clip(target, 80)
        ));
    };
    if target.chars().any(char::is_whitespace) {
        return Err("URL contains whitespace".into());
    }
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host.is_empty() {
        return Err("URL is missing a host".into());
    }
    Ok(())
}

/// Something shaped like a filesystem path rather than an application name.
fn looks_like_path(target: &str) -> bool {
    let bytes = target.as_bytes();
    target.contains('/')
        || target.contains('\\')
        || target.starts_with('.')
        || target.starts_with('~')
        || (bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic())
}

/// A non-http(s) URI scheme such as `javascript:` or `ms-settings:`, if any.
/// Windows drive paths (`C:\...`) are paths, not schemes.
fn unsupported_scheme(target: &str) -> Option<String> {
    let bytes = target.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return None;
    }
    let colon = target.find(':')?;
    let scheme = &target[..colon];
    if scheme.is_empty() {
        return None;
    }
    let mut chars = scheme.chars();
    let first = chars.next()?;
    if !first.is_ascii_alphabetic() {
        return None;
    }
    if chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) {
        Some(scheme.to_ascii_lowercase())
    } else {
        None
    }
}

/// Decide how `action=open` should launch `target`, resolving relative paths
/// against `project_dir`. Pure: performs no I/O beyond `exists()` checks.
fn plan_open(target: &str, project_dir: &str) -> Result<OpenPlan, String> {
    validate_target_text(target)?;
    if looks_like_url(target) {
        validate_http_url(target)?;
        return Ok(OpenPlan::Url(target.to_string()));
    }
    let raw = Path::new(target);
    let candidate = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        Path::new(project_dir).join(raw)
    };
    if candidate.exists() {
        let abs = absolute(&candidate).unwrap_or(candidate);
        return Ok(OpenPlan::ExistingPath(abs));
    }
    if looks_like_path(target) || raw.is_absolute() {
        return Err(format!(
            "path not found: `{}` (resolved to {})",
            clip(target, 120),
            candidate.display()
        ));
    }
    if let Some(scheme) = unsupported_scheme(target) {
        return Err(format!(
            "unsupported URL scheme `{scheme}:` in `{}`: only http/https URLs, existing files or folders, and application names can be opened",
            clip(target, 80)
        ));
    }
    Ok(OpenPlan::App(target.to_string()))
}

/// Open a file, folder, http(s) URL, or application target with the OS.
/// Reusable by UI code (e.g. file cards) with an absolute path or URL.
/// Launches detached and returns once the launcher has accepted the request;
/// it never waits for the opened application to close.
pub fn open_target(target: &str) -> Result<String, String> {
    validate_target_text(target)?;
    if looks_like_url(target) {
        validate_http_url(target)?;
        return launch_open(target);
    }
    let path = Path::new(target);
    if path.exists() {
        let abs = absolute(path).unwrap_or_else(|_| path.to_path_buf());
        return launch_open(&abs.to_string_lossy());
    }
    if looks_like_path(target) {
        return Err(format!("path not found: {}", clip(target, 160)));
    }
    if let Some(scheme) = unsupported_scheme(target) {
        return Err(format!(
            "unsupported URL scheme `{scheme}:` in `{}`: only http/https URLs, existing files or folders, and application names can be opened",
            clip(target, 80)
        ));
    }
    launch_open(target)
}

fn launch_open(target: &str) -> Result<String, String> {
    #[cfg(windows)]
    {
        let (success, stdout, stderr) =
            run_ps(PS_OPEN, &[("BW_OPEN_TARGET", target)], OPEN_TIMEOUT, None)?;
        if !success {
            return Err(format!(
                "could not open `{}`: {}",
                clip(target, 120),
                summarize_ps_error(&stderr, &stdout)
            ));
        }
        Ok(format!("Opened {}.", clip(target, 200)))
    }
    #[cfg(not(windows))]
    {
        let program = if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        let mut cmd = Command::new(program);
        cmd.arg(target)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        match cmd.spawn() {
            Ok(_) => Ok(format!("Opened {}.", clip(target, 200))),
            Err(e) => Err(format!(
                "could not open `{}` with `{program}`: {e}",
                clip(target, 120)
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Screenshot paths and PNG inspection
// ---------------------------------------------------------------------------

fn default_screenshot_path(project_dir: &str, now_ms: u128) -> PathBuf {
    let dir = Path::new(project_dir).join("screenshots");
    let base = format!("screen-{now_ms}");
    let mut candidate = dir.join(format!("{base}.png"));
    let mut n = 1u32;
    while candidate.exists() && n < 10_000 {
        candidate = dir.join(format!("{base}-{n}.png"));
        n += 1;
    }
    candidate
}

/// Resolve the output PNG for `action=screenshot`. Pure apart from existence
/// checks: defaults to `<project_dir>/screenshots/screen-<ms>.png`, otherwise
/// resolves the provided path (relative to `project_dir`), treating an
/// existing directory or trailing slash as a directory and forcing `.png`.
fn resolve_screenshot_path(project_dir: &str, provided: Option<&str>, now_ms: u128) -> PathBuf {
    let Some(raw) = provided.map(str::trim).filter(|s| !s.is_empty()) else {
        return default_screenshot_path(project_dir, now_ms);
    };
    let p = Path::new(raw);
    let mut full = if p.is_absolute() {
        p.to_path_buf()
    } else {
        Path::new(project_dir).join(p)
    };
    let wants_dir = raw.ends_with('/') || raw.ends_with('\\') || full.is_dir();
    if wants_dir {
        full.push(format!("screen-{now_ms}.png"));
        return full;
    }
    let is_png = full
        .extension()
        .map(|e| e.eq_ignore_ascii_case("png"))
        .unwrap_or(false);
    if !is_png {
        full.set_extension("png");
    }
    full
}

fn display_path(path: &Path, project_dir: &str) -> String {
    if let Ok(rel) = path.strip_prefix(Path::new(project_dir)) {
        let s = rel.to_string_lossy();
        if !s.is_empty() {
            return s.into_owned();
        }
    }
    path.display().to_string()
}

/// Read width/height from a PNG's IHDR chunk (first 24 bytes).
fn png_dimensions(path: &Path) -> Result<(u32, u32), String> {
    let mut f = fs::File::open(path).map_err(|e| format!("open PNG: {e}"))?;
    let mut head = [0u8; 24];
    f.read_exact(&mut head)
        .map_err(|_| "not a valid PNG (file is too short)".to_string())?;
    if &head[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("not a valid PNG (bad signature)".into());
    }
    let w = u32::from_be_bytes([head[16], head[17], head[18], head[19]]);
    let h = u32::from_be_bytes([head[20], head[21], head[22], head[23]]);
    if w == 0 || h == 0 {
        return Err("PNG has zero dimensions".into());
    }
    Ok((w, h))
}

fn summarize_ps_error(stderr: &str, stdout: &str) -> String {
    let text = if !stderr.trim().is_empty() {
        stderr
    } else {
        stdout
    };
    let joined: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(4)
        .collect();
    if joined.is_empty() {
        return "unknown PowerShell error".into();
    }
    clip(&joined.join(" | "), 400)
}

fn clip(s: &str, max_chars: usize) -> String {
    let one_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.chars().count() <= max_chars {
        return one_line;
    }
    let mut out: String = one_line.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

// ---------------------------------------------------------------------------
// Process helpers (hidden child, timeout, cancel, drained pipes)
// ---------------------------------------------------------------------------

enum ProcResult {
    Exited {
        success: bool,
        stdout: String,
        stderr: String,
    },
    SpawnFailed(std::io::Error),
    TimedOut,
    Cancelled,
}

fn read_pipe(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = pipe.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    })
}

fn join_reader(handle: Option<std::thread::JoinHandle<String>>) -> String {
    handle.and_then(|h| h.join().ok()).unwrap_or_default()
}

/// Spawn `cmd` with null stdin and piped stdout/stderr, wait up to `timeout`
/// while draining both pipes on reader threads (no pipe-buffer deadlock), and
/// kill the child on timeout or cancellation.
fn run_process(cmd: &mut Command, timeout: Duration, cancel: Option<&AtomicBool>) -> ProcResult {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return ProcResult::SpawnFailed(e),
    };
    let out_reader = child.stdout.take().map(|p| read_pipe(p));
    let err_reader = child.stderr.take().map(|p| read_pipe(p));
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = join_reader(out_reader);
                let stderr = join_reader(err_reader);
                return ProcResult::Exited {
                    success: status.success(),
                    stdout,
                    stderr,
                };
            }
            Ok(None) => {}
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = join_reader(out_reader);
                let _ = join_reader(err_reader);
                return ProcResult::Exited {
                    success: false,
                    stdout: String::new(),
                    stderr: format!("failed to wait for process: {e}"),
                };
            }
        }
        if cancel.map(|c| c.load(Ordering::SeqCst)).unwrap_or(false) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = join_reader(out_reader);
            let _ = join_reader(err_reader);
            return ProcResult::Cancelled;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let _ = join_reader(out_reader);
            let _ = join_reader(err_reader);
            return ProcResult::TimedOut;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(windows)]
fn hide_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

/// Base64 of the UTF-16LE bytes PowerShell's `-EncodedCommand` expects.
#[cfg(windows)]
fn ps_encode(script: &str) -> String {
    let mut bytes = Vec::with_capacity(script.len() * 2);
    for unit in script.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    crate::media::base64_encode(&bytes)
}

/// Run a PowerShell script with a hidden window, trying Windows PowerShell
/// first and falling back to `pwsh`. Extra inputs travel via environment
/// variables. Returns `(success, stdout, stderr)`; `Err` covers
/// launch/timeout/cancel failures.
#[cfg(windows)]
fn run_ps(
    script: &str,
    envs: &[(&str, &str)],
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<(bool, String, String), String> {
    let encoded = ps_encode(script);
    let mut last_spawn: Option<std::io::Error> = None;
    for exe in ["powershell", "pwsh"] {
        let mut cmd = Command::new(exe);
        cmd.arg("-NoLogo")
            .arg("-NoProfile")
            .arg("-NonInteractive")
            .arg("-ExecutionPolicy")
            .arg("Bypass")
            .arg("-EncodedCommand")
            .arg(&encoded);
        for &(k, v) in envs {
            cmd.env(k, v);
        }
        hide_window(&mut cmd);
        match run_process(&mut cmd, timeout, cancel) {
            ProcResult::Exited {
                success,
                stdout,
                stderr,
            } => return Ok((success, stdout, stderr)),
            ProcResult::SpawnFailed(e) => last_spawn = Some(e),
            ProcResult::TimedOut => {
                return Err(format!("PowerShell timed out after {}s", timeout.as_secs()));
            }
            ProcResult::Cancelled => return Err("cancelled".into()),
        }
    }
    Err(format!(
        "could not start PowerShell (tried 'powershell' and 'pwsh'): {}",
        last_spawn
            .map(|e| e.to_string())
            .unwrap_or_else(|| "not found".into())
    ))
}

// ---------------------------------------------------------------------------
// Windows PowerShell / P/Invoke scripts
// ---------------------------------------------------------------------------

/// C# input helper compiled in-memory by Add-Type. Keyboard input uses
/// SendInput (virtual keys for chords, KEYEVENTF_UNICODE for text — no
/// clipboard use); mouse input uses SetCursorPos + mouse_event.
#[cfg(windows)]
const PS_INPUT_CS: &str = r#"using System;
using System.Runtime.InteropServices;
using System.Threading;

public static class BwInput
{
    [StructLayout(LayoutKind.Sequential)]
    struct KEYBDINPUT
    {
        public ushort wVk;
        public ushort wScan;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct MOUSEINPUT
    {
        public int dx;
        public int dy;
        public uint mouseData;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [StructLayout(LayoutKind.Explicit)]
    struct INPUTUNION
    {
        [FieldOffset(0)]
        public MOUSEINPUT mi;
        [FieldOffset(0)]
        public KEYBDINPUT ki;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct INPUT
    {
        public uint type;
        public INPUTUNION u;
    }

    [DllImport("user32.dll", SetLastError = true)]
    static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);

    [DllImport("user32.dll", SetLastError = true)]
    static extern bool SetCursorPos(int X, int Y);

    [DllImport("user32.dll", SetLastError = true)]
    static extern void mouse_event(uint dwFlags, uint dx, uint dy, uint dwData, UIntPtr dwExtraInfo);

    const uint KEYUP = 0x0002;
    const uint EXTENDED = 0x0001;
    const uint UNICODE = 0x0004;
    const uint LEFTDOWN = 0x0002;
    const uint LEFTUP = 0x0004;
    const uint RIGHTDOWN = 0x0008;
    const uint RIGHTUP = 0x0010;
    const uint MIDDLEDOWN = 0x0020;
    const uint MIDDLEUP = 0x0040;
    const uint WHEEL = 0x0800;
    const uint HWHEEL = 0x1000;

    static void SendKey(ushort vk, bool extended, bool up)
    {
        INPUT[] inputs = new INPUT[1];
        inputs[0].type = 1;
        inputs[0].u.ki.wVk = vk;
        inputs[0].u.ki.wScan = 0;
        inputs[0].u.ki.dwFlags = (uint)((up ? KEYUP : 0) | (extended ? EXTENDED : 0));
        inputs[0].u.ki.time = 0;
        inputs[0].u.ki.dwExtraInfo = IntPtr.Zero;
        uint sent = SendInput(1, inputs, Marshal.SizeOf(typeof(INPUT)));
        if (sent != 1)
            throw new Exception("SendInput failed with Win32 error " + Marshal.GetLastWin32Error());
    }

    static void SendUnicode(char ch, bool up)
    {
        INPUT[] inputs = new INPUT[1];
        inputs[0].type = 1;
        inputs[0].u.ki.wVk = 0;
        inputs[0].u.ki.wScan = (ushort)ch;
        inputs[0].u.ki.dwFlags = UNICODE | (up ? KEYUP : 0);
        inputs[0].u.ki.time = 0;
        inputs[0].u.ki.dwExtraInfo = IntPtr.Zero;
        uint sent = SendInput(1, inputs, Marshal.SizeOf(typeof(INPUT)));
        if (sent != 1)
            throw new Exception("SendInput failed with Win32 error " + Marshal.GetLastWin32Error());
    }

    public static void Down(int vk, int extended)
    {
        SendKey((ushort)vk, extended != 0, false);
        Thread.Sleep(15);
    }

    public static void Up(int vk, int extended)
    {
        SendKey((ushort)vk, extended != 0, true);
        Thread.Sleep(10);
    }

    public static void Tap(int vk, int extended)
    {
        SendKey((ushort)vk, extended != 0, false);
        Thread.Sleep(18);
        SendKey((ushort)vk, extended != 0, true);
        Thread.Sleep(10);
    }

    public static void Move(int x, int y)
    {
        if (!SetCursorPos(x, y))
            throw new Exception("SetCursorPos failed with Win32 error " + Marshal.GetLastWin32Error());
        Thread.Sleep(15);
    }

    static void Button(int button, bool down)
    {
        uint flags;
        if (button == 0) flags = down ? LEFTDOWN : LEFTUP;
        else if (button == 1) flags = down ? RIGHTDOWN : RIGHTUP;
        else if (button == 2) flags = down ? MIDDLEDOWN : MIDDLEUP;
        else throw new Exception("invalid mouse button id " + button);
        mouse_event(flags, 0, 0, 0, UIntPtr.Zero);
    }

    public static void Click(int x, int y, int button, int count)
    {
        Move(x, y);
        for (int i = 0; i < count; i++)
        {
            Button(button, true);
            Thread.Sleep(20);
            Button(button, false);
            if (i + 1 < count) Thread.Sleep(90);
        }
    }

    public static void Drag(int fromX, int fromY, int toX, int toY, int button)
    {
        Move(fromX, fromY);
        Thread.Sleep(40);
        Button(button, true);
        try
        {
            int steps = 18;
            for (int i = 1; i <= steps; i++)
            {
                int x = fromX + (int)Math.Round((toX - fromX) * (double)i / steps);
                int y = fromY + (int)Math.Round((toY - fromY) * (double)i / steps);
                SetCursorPos(x, y);
                Thread.Sleep(14);
            }
            SetCursorPos(toX, toY);
            Thread.Sleep(60);
        }
        finally
        {
            Button(button, false);
        }
    }

    public static void Scroll(int x, int y, int hasPos, int vertical, int horizontal)
    {
        if (hasPos != 0) Move(x, y);
        int i;
        for (i = 0; i < Math.Abs(vertical); i++)
        {
            mouse_event(WHEEL, 0, 0, (uint)(vertical > 0 ? 120 : -120), UIntPtr.Zero);
            Thread.Sleep(20);
        }
        for (i = 0; i < Math.Abs(horizontal); i++)
        {
            mouse_event(HWHEEL, 0, 0, (uint)(horizontal > 0 ? 120 : -120), UIntPtr.Zero);
            Thread.Sleep(20);
        }
    }

    public static void TypeText(string text)
    {
        for (int i = 0; i < text.Length; i++)
        {
            char ch = text[i];
            if (ch == '\r')
            {
                if (i + 1 < text.Length && text[i + 1] == '\n') continue;
                ch = '\n';
            }
            if (ch == '\n')
            {
                SendKey(0x0D, false, false);
                Thread.Sleep(12);
                SendKey(0x0D, false, true);
                Thread.Sleep(10);
            }
            else if (ch == '\t')
            {
                SendKey(0x09, false, false);
                Thread.Sleep(12);
                SendKey(0x09, false, true);
                Thread.Sleep(10);
            }
            else
            {
                SendUnicode(ch, false);
                SendUnicode(ch, true);
                Thread.Sleep(2);
            }
        }
    }
}
"#;

#[cfg(windows)]
const PS_SCREENSHOT: &str = r#"$ErrorActionPreference = 'Stop'
Add-Type -Namespace BwNative -Name Dpi -MemberDefinition '[DllImport("user32.dll")] public static extern bool SetProcessDPIAware();'
[void][BwNative.Dpi]::SetProcessDPIAware()
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
if ($b.Width -le 0 -or $b.Height -le 0) { throw 'primary display has no usable bounds' }
$bmp = New-Object System.Drawing.Bitmap -ArgumentList $b.Width, $b.Height
$g = [System.Drawing.Graphics]::FromImage($bmp)
try {
  $g.CopyFromScreen($b.X, $b.Y, 0, 0, $b.Size)
} finally {
  $g.Dispose()
}
try {
  $bmp.Save($env:BW_SCREENSHOT_PATH, [System.Drawing.Imaging.ImageFormat]::Png)
} finally {
  $bmp.Dispose()
}
"#;

#[cfg(windows)]
const PS_OPEN: &str = r#"$ErrorActionPreference = 'Stop'
try {
  Start-Process -FilePath $env:BW_OPEN_TARGET | Out-Null
  Write-Output 'ok'
} catch {
  [Console]::Error.WriteLine($_.Exception.Message)
  exit 1
}
"#;

#[cfg(windows)]
fn capture_screenshot(out: &Path, cancel: &AtomicBool) -> Result<(u32, u32), String> {
    let out_str = out.to_string_lossy().into_owned();
    let result = run_ps(
        PS_SCREENSHOT,
        &[("BW_SCREENSHOT_PATH", &out_str)],
        SCREENSHOT_TIMEOUT,
        Some(cancel),
    );
    let (success, stdout, stderr) = match result {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_file(out);
            return Err(e);
        }
    };
    if !success {
        let _ = fs::remove_file(out);
        return Err(format!(
            "screenshot failed: {}",
            summarize_ps_error(&stderr, &stdout)
        ));
    }
    if cancel.load(Ordering::SeqCst) {
        let _ = fs::remove_file(out);
        return Err("cancelled".into());
    }
    if !out.is_file() {
        return Err(format!(
            "screenshot failed: no image was written to {}",
            clip(&out_str, 160)
        ));
    }
    png_dimensions(out).map_err(|e| format!("screenshot failed: {e}"))
}

#[cfg(not(windows))]
fn capture_screenshot(out: &Path, cancel: &AtomicBool) -> Result<(u32, u32), String> {
    // Best-effort: common CLI capture tools, first one that writes a PNG wins.
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
        &[("screencapture", &["-x"])]
    } else {
        &[
            ("gnome-screenshot", &["-f"]),
            ("scrot", &[]),
            ("grim", &[]),
            ("import", &["-window", "root"]),
            ("spectacle", &["-b", "-n", "-o"]),
        ]
    };
    let mut tried: Vec<String> = Vec::new();
    for (program, prefix) in candidates {
        let mut cmd = Command::new(program);
        cmd.args(*prefix).arg(out);
        let _ = fs::remove_file(out);
        match run_process(&mut cmd, SCREENSHOT_TIMEOUT, Some(cancel)) {
            ProcResult::SpawnFailed(e) => tried.push(format!("{program}: {e}")),
            ProcResult::Cancelled => return Err("cancelled".into()),
            ProcResult::TimedOut => tried.push(format!("{program}: timed out")),
            ProcResult::Exited {
                success,
                stdout,
                stderr,
            } => {
                if success && out.is_file() {
                    return png_dimensions(out).map_err(|e| {
                        format!("screenshot tool `{program}` did not write a usable PNG: {e}")
                    });
                }
                let detail = summarize_ps_error(&stderr, &stdout);
                tried.push(if detail.is_empty() {
                    format!("{program}: failed")
                } else {
                    format!("{program}: {detail}")
                });
            }
        }
    }
    Err(format!(
        "action `screenshot` is unsupported on this OS: no working screenshot tool found (tried {}). Install gnome-screenshot, grim, scrot, ImageMagick `import`, or spectacle on Linux; macOS uses `screencapture`.",
        clip(&tried.join("; "), 240)
    ))
}

#[cfg(windows)]
fn input_script(call: &str) -> String {
    format!(
        "$ErrorActionPreference = 'Stop'\ntry {{\n  Add-Type -TypeDefinition $env:BW_INPUT_CS\n  {call}\n}} catch {{\n  [Console]::Error.WriteLine($_.Exception.Message)\n  exit 1\n}}\n"
    )
}

/// Run one generated BwInput call in a hidden PowerShell process.
#[cfg(windows)]
fn run_input(
    call: &str,
    extra_env: &[(&str, &str)],
    timeout: Duration,
    cancel: &AtomicBool,
) -> Result<(), String> {
    if cancel.load(Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    let script = input_script(call);
    let mut envs: Vec<(&str, &str)> = vec![("BW_INPUT_CS", PS_INPUT_CS)];
    envs.extend_from_slice(extra_env);
    let (success, stdout, stderr) = run_ps(&script, &envs, timeout, Some(cancel))?;
    if success {
        Ok(())
    } else {
        Err(format!(
            "input automation failed: {}",
            summarize_ps_error(&stderr, &stdout)
        ))
    }
}

#[cfg(windows)]
fn type_text_ps(text: &str, cancel: &AtomicBool) -> Result<(), String> {
    let b64 = crate::media::base64_encode(text.as_bytes());
    let secs = (15 + (b64.len() / 4000) as u64).min(60);
    let timeout = Duration::from_secs(secs);
    const CALL: &str = "[BwInput]::TypeText([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($env:BW_TEXT_B64)))";
    run_input(CALL, &[("BW_TEXT_B64", &b64)], timeout, cancel)
}

/// PowerShell lines implementing one chord: hold modifiers, tap the key,
/// release modifiers in reverse order. All values are validated integers.
#[cfg(windows)]
fn chord_call(modifiers: &[(u16, bool)], key: KeyDef) -> String {
    let vks: Vec<String> = modifiers.iter().map(|(vk, _)| vk.to_string()).collect();
    let exts: Vec<String> = modifiers
        .iter()
        .map(|(_, ext)| {
            if *ext {
                "1".to_string()
            } else {
                "0".to_string()
            }
        })
        .collect();
    format!(
        "$mods = @({vks})\n$modExt = @({exts})\nfor ($i = 0; $i -lt $mods.Count; $i++) {{ [BwInput]::Down($mods[$i], $modExt[$i]) }}\n[BwInput]::Tap({vk}, {ext})\nfor ($i = $mods.Count - 1; $i -ge 0; $i--) {{ [BwInput]::Up($mods[$i], $modExt[$i]) }}\n",
        vks = vks.join(", "),
        exts = exts.join(", "),
        vk = key.vk,
        ext = if key.extended { 1 } else { 0 },
    )
}

#[cfg(not(windows))]
fn unsupported_input(action: &str) -> String {
    format!(
        "action `{action}` is unsupported on this OS: desktop input automation is currently Windows-only (screenshot and open are still available)"
    )
}

// ---------------------------------------------------------------------------
// Tests: schema, validation, path resolution, pure helpers. Deliberately no
// real clicks, typing, key presses, screenshots, file launches, or URL opens.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;

    fn temp_project(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bw_desktop_{tag}_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn dir_str(dir: &Path) -> String {
        dir.to_str().unwrap().to_string()
    }

    #[test]
    fn tool_definition_exposes_computer_schema() {
        let def = tool_definition();
        assert_eq!(def["type"], "function");
        assert_eq!(def["function"]["name"], "computer");
        let params = &def["function"]["parameters"];
        assert_eq!(params["type"], "object");
        assert_eq!(params["required"], json!(["action"]));
        let actions: Vec<&str> = params["properties"]["action"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(actions.as_slice(), SUPPORTED_ACTIONS);
        for prop in [
            "target",
            "path",
            "x",
            "y",
            "button",
            "count",
            "from_x",
            "from_y",
            "to_x",
            "to_y",
            "text",
            "combo",
            "key",
            "delta",
            "horizontal",
            "ms",
        ] {
            assert!(
                params["properties"][prop].is_object(),
                "missing property {prop}"
            );
            assert!(
                params["properties"][prop]["description"].is_string(),
                "missing description for {prop}"
            );
        }
        let desc = def["function"]["description"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase();
        for needle in [
            "global screen pixels",
            "take a screenshot first",
            "send_file",
            "without asking permission",
            "destructive or harmful",
        ] {
            assert!(
                desc.contains(needle),
                "description should mention {needle:?}"
            );
        }
    }

    #[test]
    fn pre_cancelled_token_blocks_every_action() {
        let dir = temp_project("cancel");
        let d = dir_str(&dir);
        let cancel = AtomicBool::new(true);
        for args in [
            json!({"action": "screenshot"}),
            json!({"action": "screenshot", "path": "x/y.png"}),
            json!({"action": "click", "x": 1, "y": 2}),
            json!({"action": "move", "x": 1, "y": 2}),
            json!({"action": "drag", "from_x": 1, "from_y": 2, "to_x": 3, "to_y": 4}),
            json!({"action": "type", "text": "hi"}),
            json!({"action": "key", "combo": "everything"}),
            json!({"action": "scroll", "delta": 1}),
            json!({"action": "wait", "ms": 5000}),
            json!({"action": "open", "target": "https://example.com"}),
            json!({"action": "open", "target": "notepad"}),
            json!({"action": "open", "target": "."}),
        ] {
            let out = execute(&args, &d, &cancel);
            assert!(!out.ok, "cancel must block {args}");
            assert_eq!(out.output, "error: cancelled", "cancel output for {args}");
            assert!(out.images.is_empty());
        }
        assert!(!dir.join("screenshots").exists());
        assert!(!dir.join("x").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_arguments_error_before_any_side_effect() {
        let dir = temp_project("validate");
        let d = dir_str(&dir);
        let cancel = AtomicBool::new(false);
        let cases: Vec<(Value, &str)> = vec![
            (json!({}), "missing action"),
            (json!({"action": 7}), "missing action"),
            (json!({"action": "launch_missiles"}), "unknown action"),
            (json!({"action": "click"}), "missing x"),
            (json!({"action": "click", "x": 10}), "missing y"),
            (
                json!({"action": "click", "x": "10", "y": 20}),
                "x must be an integer",
            ),
            (
                json!({"action": "click", "x": 10.5, "y": 20}),
                "x must be an integer",
            ),
            (
                json!({"action": "click", "x": 999_999, "y": 20}),
                "x must be between",
            ),
            (
                json!({"action": "click", "x": 10, "y": 20, "button": "banana"}),
                "invalid button",
            ),
            (
                json!({"action": "click", "x": 10, "y": 20, "button": 1}),
                "button must be a string",
            ),
            (
                json!({"action": "click", "x": 10, "y": 20, "count": 3}),
                "count must be 1 or 2",
            ),
            (
                json!({"action": "click", "x": 10, "y": 20, "count": 0}),
                "count must be 1 or 2",
            ),
            (json!({"action": "move", "x": 10}), "missing y"),
            (json!({"action": "move", "y": 10}), "missing x"),
            (
                json!({"action": "drag", "from_x": 1, "from_y": 2, "to_x": 3}),
                "missing to_y",
            ),
            (
                json!({"action": "drag", "from_x": 1, "from_y": 2, "to_x": 3, "to_y": 4, "button": "side"}),
                "invalid button",
            ),
            (json!({"action": "scroll"}), "missing delta"),
            (
                json!({"action": "scroll", "delta": 100}),
                "delta must be between",
            ),
            (
                json!({"action": "scroll", "delta": 1, "horizontal": -100}),
                "horizontal must be between",
            ),
            (
                json!({"action": "scroll", "delta": 1, "x": 10}),
                "x and y must be provided together",
            ),
            (json!({"action": "scroll", "delta": 0}), "non-zero"),
            (json!({"action": "type"}), "missing text"),
            (json!({"action": "type", "text": 42}), "missing text"),
            (
                json!({"action": "type", "text": "a\u{0007}b"}),
                "control character",
            ),
            (
                json!({"action": "type", "text": "x".repeat(MAX_TEXT_CHARS + 1)}),
                "too long",
            ),
            (json!({"action": "key"}), "missing combo"),
            (
                json!({"action": "key", "combo": "ctrl+nosuchkey"}),
                "unknown key",
            ),
            (
                json!({"action": "key", "key": "hyper+a"}),
                "unknown modifier",
            ),
            (
                json!({"action": "key", "key": "ctrl+alt+delete"}),
                "reserved",
            ),
            (json!({"action": "open"}), "missing target"),
            (json!({"action": "open", "target": ""}), "empty target"),
            (
                json!({"action": "open", "target": "https://"}),
                "missing a host",
            ),
            (
                json!({"action": "open", "target": "https://example.com/a b"}),
                "whitespace",
            ),
            (
                json!({"action": "open", "target": "javascript:alert(1)"}),
                "unsupported URL scheme",
            ),
            (
                json!({"action": "open", "target": "../definitely-missing-bw.txt"}),
                "path not found",
            ),
            (
                json!({"action": "open", "target": "a\nb"}),
                "control characters",
            ),
            (
                json!({"action": "screenshot", "path": 42}),
                "path must be a string",
            ),
        ];
        for (args, needle) in cases {
            let out = execute(&args, &d, &cancel);
            assert!(
                !out.ok,
                "expected error for {args}, got ok output {:?}",
                out.output
            );
            assert!(
                out.output.starts_with("error: "),
                "error output should carry the prefix, got {:?} for {args}",
                out.output
            );
            assert!(
                out.output.contains(needle),
                "expected {needle:?} in {:?} for {args}",
                out.output
            );
            assert!(out.images.is_empty());
        }
        assert!(!dir.join("screenshots").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_type_and_short_wait_are_safe() {
        let dir = temp_project("wait");
        let d = dir_str(&dir);
        let cancel = AtomicBool::new(false);
        let out = execute(&json!({"action": "type", "text": ""}), &d, &cancel);
        assert!(out.ok);
        assert!(out.output.contains("Typed nothing"));

        let started = Instant::now();
        let out = execute(&json!({"action": "wait", "ms": 100}), &d, &cancel);
        let elapsed = started.elapsed();
        assert!(out.ok);
        assert_eq!(out.output, "Waited 100 ms.");
        assert!(
            elapsed >= Duration::from_millis(90),
            "wait returned too fast: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "wait took too long: {elapsed:?}"
        );

        // Out-of-range durations are clamped: 999999 -> 5000 is too slow to
        // wait out here, so check the clamp helper and a minimal request.
        assert_eq!(clamp_wait_ms(-5), 100);
        assert_eq!(clamp_wait_ms(0), 100);
        assert_eq!(clamp_wait_ms(50), 100);
        assert_eq!(clamp_wait_ms(250), 250);
        assert_eq!(clamp_wait_ms(5_000), 5_000);
        assert_eq!(clamp_wait_ms(999_999), 5_000);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wait_stops_promptly_when_cancelled() {
        let dir = temp_project("wait_cancel");
        let d = dir_str(&dir);
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let setter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            flag.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        let out = execute(&json!({"action": "wait", "ms": 5000}), &d, cancel.as_ref());
        let elapsed = started.elapsed();
        setter.join().unwrap();
        assert!(!out.ok);
        assert_eq!(out.output, "error: cancelled");
        assert!(
            elapsed >= Duration::from_millis(100),
            "returned too fast: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "cancel was not prompt: {elapsed:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn integer_arguments_accept_integral_numbers() {
        assert_eq!(int_arg(&json!({"x": 10}), "x").unwrap(), 10);
        assert_eq!(int_arg(&json!({"x": -10}), "x").unwrap(), -10);
        assert_eq!(int_arg(&json!({"x": 100.0}), "x").unwrap(), 100);
        assert!(int_arg(&json!({"x": 1.5}), "x").is_err());
        assert!(int_arg(&json!({"x": "5"}), "x").is_err());
        assert!(int_arg(&json!({"x": true}), "x").is_err());
        assert!(int_arg(&json!({}), "x").is_err());
        assert!(int_arg(&json!({"x": 1e30}), "x").is_err());
        assert!(coord_arg(&json!({"x": -100_001}), "x").is_err());
        assert!(coord_arg(&json!({"x": 100_001}), "x").is_err());
        assert_eq!(coord_arg(&json!({"x": -100_000}), "x").unwrap(), -100_000);
        assert_eq!(coord_arg(&json!({"x": 100_000}), "x").unwrap(), 100_000);
    }

    #[test]
    fn key_combo_parsing_maps_common_keys_and_chords() {
        fn chord(mods: &[(u16, bool)], vk: u16, extended: bool) -> KeyStroke {
            KeyStroke::Chord {
                modifiers: mods.to_vec(),
                key: KeyDef { vk, extended },
            }
        }
        // Plain named keys and examples from the task.
        assert_eq!(parse_key_combo("enter").unwrap(), chord(&[], 0x0D, false));
        assert_eq!(parse_key_combo("return").unwrap(), chord(&[], 0x0D, false));
        assert_eq!(parse_key_combo("escape").unwrap(), chord(&[], 0x1B, false));
        assert_eq!(parse_key_combo("esc").unwrap(), chord(&[], 0x1B, false));
        assert_eq!(parse_key_combo("tab").unwrap(), chord(&[], 0x09, false));
        assert_eq!(parse_key_combo("space").unwrap(), chord(&[], 0x20, false));
        assert_eq!(
            parse_key_combo("backspace").unwrap(),
            chord(&[], 0x08, false)
        );
        assert_eq!(parse_key_combo("delete").unwrap(), chord(&[], 0x2E, true));
        assert_eq!(parse_key_combo("up").unwrap(), chord(&[], 0x26, true));
        assert_eq!(parse_key_combo("down").unwrap(), chord(&[], 0x28, true));
        assert_eq!(parse_key_combo("left").unwrap(), chord(&[], 0x25, true));
        assert_eq!(parse_key_combo("right").unwrap(), chord(&[], 0x27, true));
        assert_eq!(parse_key_combo("home").unwrap(), chord(&[], 0x24, true));
        assert_eq!(parse_key_combo("end").unwrap(), chord(&[], 0x23, true));
        assert_eq!(parse_key_combo("pageup").unwrap(), chord(&[], 0x21, true));
        assert_eq!(parse_key_combo("pagedown").unwrap(), chord(&[], 0x22, true));
        assert_eq!(parse_key_combo("f1").unwrap(), chord(&[], 0x70, false));
        assert_eq!(parse_key_combo("f12").unwrap(), chord(&[], 0x7B, false));
        assert_eq!(parse_key_combo("f24").unwrap(), chord(&[], 0x87, false));
        assert_eq!(
            parse_key_combo("ctrl+l").unwrap(),
            chord(&[(0x11, false)], 0x4C, false)
        );
        assert_eq!(
            parse_key_combo("alt+tab").unwrap(),
            chord(&[(0x12, false)], 0x09, false)
        );
        assert_eq!(
            parse_key_combo("shift+tab").unwrap(),
            chord(&[(0x10, false)], 0x09, false)
        );
        assert_eq!(
            parse_key_combo("win+r").unwrap(),
            chord(&[(0x5B, true)], 0x52, false)
        );
        assert_eq!(
            parse_key_combo("ctrl+shift+escape").unwrap(),
            chord(&[(0x11, false), (0x10, false)], 0x1B, false)
        );
        assert_eq!(
            parse_key_combo("alt+f4").unwrap(),
            chord(&[(0x12, false)], 0x73, false)
        );
        // Single characters in chords use virtual keys; implicit Shift for
        // uppercase letters / shifted punctuation.
        assert_eq!(
            parse_key_combo("ctrl+a").unwrap(),
            chord(&[(0x11, false)], 0x41, false)
        );
        assert_eq!(
            parse_key_combo("shift+a").unwrap(),
            chord(&[(0x10, false)], 0x41, false)
        );
        assert_eq!(
            parse_key_combo("ctrl+A").unwrap(),
            chord(&[(0x11, false), (0x10, false)], 0x41, false)
        );
        assert_eq!(
            parse_key_combo("ctrl+shift+t").unwrap(),
            chord(&[(0x11, false), (0x10, false)], 0x54, false)
        );
        assert_eq!(
            parse_key_combo("ctrl+/").unwrap(),
            chord(&[(0x11, false)], 0xBF, false)
        );
        assert_eq!(
            parse_key_combo("ctrl+?").unwrap(),
            chord(&[(0x11, false), (0x10, false)], 0xBF, false)
        );
        assert_eq!(
            parse_key_combo("  ctrl + l  ").unwrap(),
            chord(&[(0x11, false)], 0x4C, false)
        );
        assert_eq!(
            parse_key_combo("ctrl++").unwrap(),
            chord(&[(0x11, false), (0x10, false)], 0xBB, false)
        );
        assert_eq!(
            parse_key_combo("ctrl+alt+del")
                .unwrap_err()
                .contains("reserved"),
            true
        );
        // Plain single characters are typed as Unicode text, layout-independent.
        assert_eq!(parse_key_combo("a").unwrap(), KeyStroke::Text("a".into()));
        assert_eq!(parse_key_combo("A").unwrap(), KeyStroke::Text("A".into()));
        assert_eq!(parse_key_combo("+").unwrap(), KeyStroke::Text("+".into()));
        assert_eq!(parse_key_combo("é").unwrap(), KeyStroke::Text("é".into()));
        // Errors.
        for (bad, needle) in [
            ("", "empty"),
            ("   ", "empty"),
            ("ctrl+", "missing key"),
            ("ctrl+shift+", "missing key"),
            ("ctrl+nosuchkey", "unknown key"),
            ("f25", "unknown key"),
            ("hyper+a", "unknown modifier"),
            ("ctrl+alt+delete", "reserved"),
            ("ab", "unknown key"),
        ] {
            let err = parse_key_combo(bad).expect_err("must reject combo");
            assert!(
                err.contains(needle),
                "expected {needle:?} in {err:?} for {bad:?}"
            );
        }
    }

    #[test]
    fn screenshot_path_resolution_defaults_and_overrides() {
        let dir = temp_project("shotpath");
        let d = dir_str(&dir);
        assert_eq!(
            resolve_screenshot_path(&d, None, 1234),
            dir.join("screenshots").join("screen-1234.png")
        );
        assert_eq!(
            resolve_screenshot_path(&d, Some("   "), 1234),
            dir.join("screenshots").join("screen-1234.png")
        );
        assert_eq!(
            resolve_screenshot_path(&d, Some("shots/out.png"), 1234),
            dir.join("shots").join("out.png")
        );
        assert_eq!(
            resolve_screenshot_path(&d, Some("shots/out"), 1234),
            dir.join("shots").join("out.png")
        );
        assert_eq!(
            resolve_screenshot_path(&d, Some("shots/out.jpg"), 1234),
            dir.join("shots").join("out.png")
        );
        assert_eq!(
            resolve_screenshot_path(&d, Some("shots/out.PNG"), 1234),
            dir.join("shots").join("out.PNG")
        );
        let abs = dir.join("abs-shot.png");
        let abs_s = abs.to_string_lossy().into_owned();
        assert_eq!(resolve_screenshot_path(&d, Some(&abs_s), 9), abs);
        let abs_noext = dir.join("abs-shot-noext");
        let abs_noext_s = abs_noext.to_string_lossy().into_owned();
        assert_eq!(
            resolve_screenshot_path(&d, Some(&abs_noext_s), 9),
            dir.join("abs-shot-noext.png")
        );
        fs::create_dir_all(dir.join("existing")).unwrap();
        assert_eq!(
            resolve_screenshot_path(&d, Some("existing"), 55),
            dir.join("existing").join("screen-55.png")
        );
        assert_eq!(
            resolve_screenshot_path(&d, Some("newdir/"), 55),
            dir.join("newdir").join("screen-55.png")
        );
        // Colliding default timestamps get a numeric suffix instead of overwriting.
        fs::create_dir_all(dir.join("screenshots")).unwrap();
        fs::write(dir.join("screenshots").join("screen-777.png"), b"x").unwrap();
        assert_eq!(
            resolve_screenshot_path(&d, None, 777),
            dir.join("screenshots").join("screen-777-1.png")
        );
        assert_eq!(
            display_path(&dir.join("screenshots").join("screen-777.png"), &d),
            format!("screenshots{}screen-777.png", std::path::MAIN_SEPARATOR)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn png_dimensions_reads_ihdr_and_rejects_garbage() {
        let dir = temp_project("png");
        let p = dir.join("fake.png");
        let mut bytes: Vec<u8> = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(&[0, 0, 0, 13]);
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&1920u32.to_be_bytes());
        bytes.extend_from_slice(&1080u32.to_be_bytes());
        fs::write(&p, &bytes).unwrap();
        assert_eq!(png_dimensions(&p).unwrap(), (1920, 1080));
        fs::write(&p, b"not a png file at all, definitely not one").unwrap();
        assert!(png_dimensions(&p).is_err());
        fs::write(&p, b"\x89PNG\r\n\x1a\nshort").unwrap();
        assert!(png_dimensions(&p).is_err());
        assert!(png_dimensions(&dir.join("missing.png")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_plans_resolve_paths_urls_and_apps() {
        let dir = temp_project("openplan");
        fs::write(dir.join("notes.txt"), b"hi").unwrap();
        fs::create_dir_all(dir.join("sub")).unwrap();
        let d = dir_str(&dir);
        let notes = absolute(dir.join("notes.txt")).unwrap();
        assert_eq!(
            plan_open("notes.txt", &d).unwrap(),
            OpenPlan::ExistingPath(notes)
        );
        let sub = absolute(dir.join("sub")).unwrap();
        assert_eq!(plan_open("sub", &d).unwrap(), OpenPlan::ExistingPath(sub));
        assert_eq!(
            plan_open("https://example.com/a?b=1&c=2", &d).unwrap(),
            OpenPlan::Url("https://example.com/a?b=1&c=2".into())
        );
        assert_eq!(
            plan_open("HTTP://example.com", &d).unwrap(),
            OpenPlan::Url("HTTP://example.com".into())
        );
        assert_eq!(
            plan_open("notepad", &d).unwrap(),
            OpenPlan::App("notepad".into())
        );
        assert_eq!(
            plan_open("calc.exe", &d).unwrap(),
            OpenPlan::App("calc.exe".into())
        );
        assert!(
            plan_open("missing/sub.txt", &d)
                .unwrap_err()
                .contains("path not found")
        );
        assert!(
            plan_open("../missing.txt", &d)
                .unwrap_err()
                .contains("path not found")
        );
        assert!(plan_open("", &d).unwrap_err().contains("empty target"));
        assert!(plan_open("https://", &d).unwrap_err().contains("host"));
        assert!(
            plan_open("https://example.com/a b", &d)
                .unwrap_err()
                .contains("whitespace")
        );
        assert!(
            plan_open("javascript:alert(1)", &d)
                .unwrap_err()
                .contains("unsupported URL scheme")
        );
        assert!(
            plan_open("ms-settings:display", &d)
                .unwrap_err()
                .contains("unsupported URL scheme")
        );
        assert_eq!(
            unsupported_scheme("javascript:alert(1)").as_deref(),
            Some("javascript")
        );
        assert_eq!(
            unsupported_scheme("ms-settings:display").as_deref(),
            Some("ms-settings")
        );
        assert_eq!(unsupported_scheme("C:\\Users\\someone"), None);
        assert_eq!(unsupported_scheme("notepad"), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_target_rejects_bad_targets_without_launching() {
        // Every target here fails validation/resolution before any process is
        // spawned, so nothing is opened.
        for target in [
            "",
            "   ",
            "https://",
            "http://exa mple.com",
            "javascript:alert(1)",
            "ms-settings:display",
            "a\nb",
            "C:\\definitely-missing-bw-dir\\x.txt",
            "/definitely-missing-bw-dir/x.txt",
        ] {
            let err = open_target(target).expect_err("must reject");
            assert!(!err.is_empty(), "empty error for {target:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn ps_encoding_is_utf16le_base64() {
        assert_eq!(ps_encode(""), "");
        assert_eq!(ps_encode("A"), "QQA=");
        assert_eq!(ps_encode("Ab"), "QQBiAA==");
        assert_eq!(ps_encode("A\nB"), "QQAKAEIA");
    }
}
