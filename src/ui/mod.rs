pub mod icons;
mod markdown;

use crate::config::{AppConfig, ModelModalities, ModelSpec, ProviderConfig};
use crate::harness::{self, RunRequest, StreamEvent};
use crate::lifecycle;
use crate::media;
use crate::store::{CHAT_PROJECT_ID, ChatAttachment, SidebarTab, Store, StoredMessage};
use dream::ui::app::{AppContext, UiApp};
use dream::ui::font::FontId;
use dream::ui::icons::Icon;
use dream::ui::layout::{Justify, LayoutAlign as Align, Style};
use dream::ui::tokens::TypeRole;
use dream::ui::widgets::adapters::{ButtonVariant, Text};
use dream::ui::widgets::{AutoScroll, ButtonStyle, IconFit, TextFieldStyle, Ui, UiCursor};
use dream::ui::{Color, Rect};
use icons::{BrandIcons, ModelBrand};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// Pure neutral black & grey palette (R == G == B) — unified matte surface across chrome and main pane.
const BG_MAIN: Color = Color::rgba(17, 17, 17, 255);
const BG_CHROME: Color = Color::rgba(17, 17, 17, 255);
const BG_SIDEBAR: Color = Color::rgba(17, 17, 17, 255);
const BG_COMPOSER: Color = Color::rgba(25, 25, 25, 255);
const BG_USER_MSG: Color = Color::rgba(32, 32, 32, 255);
const BG_ACTIVE_ROW: Color = Color::rgba(30, 30, 30, 255);
const BG_HOVER: Color = Color::rgba(34, 34, 34, 255);
const BG_CODE: Color = Color::rgba(23, 23, 23, 255);
const BG_TEXT_SELECTION: Color = Color::rgba(242, 242, 242, 64);
const BORDER_SUBTLE: Color = Color::rgba(40, 40, 40, 255);
const BORDER_DIV: Color = Color::rgba(28, 28, 28, 255);

const FG_TEXT: Color = Color::rgba(237, 237, 237, 255);
const FG_DIM: Color = Color::rgba(163, 163, 163, 255);
const FG_MUTED: Color = Color::rgba(108, 108, 108, 255);
const ACCENT_WHITE: Color = Color::rgba(242, 242, 242, 255);
const ACCENT_INK: Color = Color::rgba(10, 10, 10, 255);
const COLOR_ERR: Color = Color::rgba(196, 43, 28, 255);
const COLOR_ERR_TEXT: Color = Color::rgba(235, 92, 82, 255);
const TRANSPARENT: Color = Color::rgba(0, 0, 0, 0);

const SIDEBAR_WIDTH: f32 = 248.0;
const HEADER_HEIGHT: f32 = 38.0;
const WIN_BTN_W: f32 = 44.0;

/// Models fetched in the background, awaiting drain into config:
/// (provider base_url, detected models).
type PendingModels = Arc<Mutex<Vec<(String, Vec<ModelSpec>)>>>;
/// One row in the model selector popup: (provider idx, model idx, label, origin brand).
type ModelMenuItem = (usize, usize, String, Option<ModelBrand>);
/// Immutable sidebar snapshot of a project: (id, name, pinned, expanded,
/// has-empty-new-thread, [(thread id, title, pinned, unread, finished)]).
type ProjectSnap = (
    String,
    String,
    bool,
    bool,
    bool,
    Vec<(String, String, bool, bool, bool)>,
);
/// One row in the settings model list: (index, label, origin brand, enabled).
type ModelRow = (usize, String, Option<ModelBrand>, bool);

/// How an inline chat attachment is presented in a conversation message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InlineKind {
    /// Still image or animated GIF, shown full-aspect and click-to-preview.
    Image,
    /// Video card with a play affordance that opens the media preview.
    Video,
    /// Audio/text/document card with a type tile and filename.
    File,
}

fn inline_kind(path: &str) -> InlineKind {
    match media::classify(std::path::Path::new(path)) {
        media::MediaKind::Image | media::MediaKind::Gif => InlineKind::Image,
        media::MediaKind::Video => InlineKind::Video,
        _ => InlineKind::File,
    }
}

fn inline_file_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string())
}

fn format_inline_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b < KB {
        format!("{bytes} B")
    } else if b < MB {
        format!("{:.0} KB", b / KB)
    } else if b < GB {
        format!("{:.1} MB", b / MB)
    } else {
        format!("{:.1} GB", b / GB)
    }
}

/// Fit an image into the inline media box while preserving aspect ratio.
fn inline_image_fit(iw: u32, ih: u32, max_w: f32, max_h: f32) -> (f32, f32) {
    let iw = iw.max(1) as f32;
    let ih = ih.max(1) as f32;
    let scale = (max_w / iw).min(max_h / ih).min(1.0);
    // Keep ultra-wide or ultra-tall images legible: clamp the short edge to a
    // sensible minimum while never exceeding the box.
    let min_edge = 28.0f32;
    let w = (iw * scale).max(min_edge.min(max_w)).min(max_w);
    let h = (ih * scale).max(min_edge.min(max_h)).min(max_h);
    (w.round().max(1.0), h.round().max(1.0))
}

/// Short uppercase type mark shown in a file card's tile (`PDF`, `MD`, `MP3`).
fn inline_file_tile_label(path: &str) -> String {
    let p = std::path::Path::new(path);
    if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
        let ext = ext.trim_matches('.').to_ascii_uppercase();
        if !ext.is_empty() {
            return ext.chars().take(4).collect();
        }
    }
    match media::classify(p) {
        media::MediaKind::Image | media::MediaKind::Gif => "IMG".into(),
        media::MediaKind::Video => "VID".into(),
        media::MediaKind::Audio => "AUD".into(),
        media::MediaKind::Text => "TXT".into(),
        media::MediaKind::Other => "FILE".into(),
    }
}

/// Long-form type + size meta line for file/video cards.
fn inline_meta_line(path: &str, bytes: Option<u64>) -> String {
    let p = std::path::Path::new(path);
    let kind = match media::classify(p) {
        media::MediaKind::Video => "Video",
        media::MediaKind::Audio => "Audio",
        media::MediaKind::Image | media::MediaKind::Gif => "Image",
        media::MediaKind::Text => "Text",
        media::MediaKind::Other => "File",
    };
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_uppercase())
        .filter(|e| !e.is_empty());
    match (ext, bytes) {
        (Some(ext), Some(n)) => format!("{kind} · {ext} · {}", format_inline_file_size(n)),
        (Some(ext), None) => format!("{kind} · {ext}"),
        (None, Some(n)) => format!("{kind} · {}", format_inline_file_size(n)),
        (None, None) => kind.to_string(),
    }
}

/// Inline items shown for an assistant message: agent-shared attachments in
/// order, followed by any legacy media directly attached to the assistant
/// message (never user uploads, and never duplicated paths).
fn assistant_inline_items(m: &StoredMessage) -> Vec<(String, Option<String>)> {
    let mut items: Vec<(String, Option<String>)> = m
        .chat_attachments
        .iter()
        .map(|a| {
            let caption = a
                .caption
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            (a.path.clone(), caption)
        })
        .collect();
    for p in &m.attachments {
        if matches!(inline_kind(p), InlineKind::Image | InlineKind::Video)
            && !items.iter().any(|(existing, _)| existing == p)
        {
            items.push((p.clone(), None));
        }
    }
    items
}

/// GPU textures and on-disk metadata for inline chat attachments. Decoding is
/// lazy and cached per path: header-only image dimensions are probed once so
/// off-screen images keep a stable layout, pixel decoding happens only when a
/// card is actually near the viewport, and misses are sentinel-cached (`None`)
/// so a missing or undecodable file is never retried every frame.
#[derive(Default)]
struct ChatMediaCache {
    /// Header-probed intrinsic dimensions (no pixel decode); `None` = unknown.
    sizes: HashMap<String, Option<(u32, u32)>>,
    /// Decoded textures keyed by path; outer `None` = never attempted, inner
    /// `None` = failed decode (sentinel).
    textures: HashMap<String, Option<(Arc<dream::texture::GpuTexture>, u32, u32)>>,
    /// Cached `(exists, byte_len)` metadata; `None` = missing/unreadable file.
    files: HashMap<String, Option<u64>>,
}

impl ChatMediaCache {
    fn intrinsic_size(&mut self, path: &str) -> Option<(u32, u32)> {
        if let Some(cached) = self.sizes.get(path) {
            return *cached;
        }
        let probed = icons::probe_image_size(path);
        self.sizes.insert(path.to_string(), probed);
        probed
    }

    fn file_size(&mut self, path: &str) -> Option<u64> {
        if let Some(cached) = self.files.get(path) {
            return *cached;
        }
        let meta = std::fs::metadata(path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());
        self.files.insert(path.to_string(), meta);
        meta
    }

    fn texture(
        &mut self,
        ctx: &Arc<dream::gfx::GpuContext>,
        path: &str,
    ) -> Option<(Arc<dream::texture::GpuTexture>, u32, u32)> {
        if !self.textures.contains_key(path) {
            let loaded = icons::load_preview_tex(ctx, path);
            // A successful decode is also the authoritative intrinsic size
            // for encodings the header probe doesn't understand.
            if let Some((_, w, h)) = loaded.as_ref() {
                self.sizes.insert(path.to_string(), Some((*w, *h)));
            }
            self.textures.insert(path.to_string(), loaded);
        }
        self.textures.get(path).and_then(|t| t.clone())
    }
}

/// Open a file with the OS default handler (used by non-media file cards).
fn open_inline_file_externally(path: &str) {
    // Route through the same validated launcher as the `computer` tool so
    // file-card clicks cannot pass shell metacharacters to cmd.exe.
    let _ = crate::desktop::open_target(path);
}

#[derive(Default)]
struct SharedStream {
    events: Vec<TurnEvent>,
}

struct TurnEvent {
    turn_id: u64,
    event: StreamEvent,
}

/// One independent in-flight turn, owned by exactly one thread. Events,
/// cancellation, status and streaming buffers never mix between turns.
struct TurnState {
    project_id: String,
    thread_id: String,
    cancel: Arc<AtomicBool>,
    status_text: String,
    pending_content: String,
    pending_reasoning: String,
    reasoning_reset_after_tool: bool,
    last_flush: Instant,
    stream_cps_ewma: f32,
    force_flush: bool,
    pending_finalize: Option<usize>,
    pending_error: Option<String>,
    finished: bool,
}

/// A block of pre-final working narration that is smoothly fading/collapsing
/// out now that the assistant's real final reply has arrived.
#[derive(Clone)]
struct RetractingInterim {
    text: String,
    started: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TextPoint {
    line: usize,
    byte: usize,
}

/// Mouse text selection over rendered thread text. Anchors and focuses are
/// caret positions in the selectable-line geometry captured during painting.
struct ChatTextSelection {
    thread_id: String,
    anchor: TextPoint,
    focus: TextPoint,
    dragging: bool,
}

fn floor_text_boundary(text: &str, byte: usize) -> usize {
    let mut b = byte.min(text.len());
    while b > 0 && !text.is_char_boundary(b) {
        b -= 1;
    }
    b
}

fn selection_text_between(
    lines: &[markdown::SelectableLine],
    a: TextPoint,
    b: TextPoint,
) -> String {
    let (start, end) = if a <= b { (a, b) } else { (b, a) };
    if start == end {
        return String::new();
    }
    let mut out = String::new();
    for li in start.line..=end.line.min(lines.len().saturating_sub(1)) {
        let Some(line) = lines.get(li) else {
            continue;
        };
        let from = if li == start.line {
            floor_text_boundary(&line.text, start.byte)
        } else {
            0
        };
        let to = if li == end.line {
            floor_text_boundary(&line.text, end.byte)
        } else {
            line.text.len()
        };
        if to > from {
            out.push_str(&line.text[from..to]);
        }
        if li < end.line {
            out.push('\n');
        }
    }
    out
}

/// Split streamed assistant content into (working narration, final reply).
/// Returns `None` when there was no pre-final narration to retract.
fn split_retracted_reply(combined: &str, obsolete_prefix_bytes: usize) -> Option<(String, String)> {
    let mut drop_bytes = obsolete_prefix_bytes.min(combined.len());
    while drop_bytes > 0 && !combined.is_char_boundary(drop_bytes) {
        drop_bytes -= 1;
    }
    if drop_bytes == 0 {
        return None;
    }
    let interim = combined[..drop_bytes].trim().to_string();
    let final_reply = combined[drop_bytes..].trim_start_matches('\n').to_string();
    Some((interim, final_reply))
}

/// Compact live preview shown beneath a collapsed activity header while it is
/// still working: the last few words of the newest text, on one line.
fn activity_tail_preview(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() > 8 {
        format!("…{}", words[words.len() - 8..].join(" "))
    } else {
        words.join(" ")
    }
}

/// Type-anywhere-to-focus only applies in the conversation pane, with a live
/// thread, no modal owning the keyboard, and actual text being entered.
fn pane_typing_should_focus_composer(
    composer_focused: bool,
    main_pane_focused: bool,
    modal_open: bool,
    typing: bool,
    has_active_thread: bool,
) -> bool {
    !composer_focused && main_pane_focused && !modal_open && typing && has_active_thread
}

#[derive(Clone, Copy)]
struct HitState {
    hovered: bool,
    clicked: bool,
}

#[inline]
fn rect_contains(r: Rect, p: (f32, f32)) -> bool {
    p.0 >= r.x && p.0 < r.x + r.w && p.1 >= r.y && p.1 < r.y + r.h
}

#[inline]
fn hit_rect(ui: &Ui, r: Rect) -> HitState {
    let hovered = ui.hit_rect(r);
    HitState {
        hovered,
        clicked: hovered && ui.input().mouse_pressed,
    }
}

#[inline]
fn lerp_color(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    Color::rgba(
        (a.r as f32 + (b.r as f32 - a.r as f32) * t).round() as u8,
        (a.g as f32 + (b.g as f32 - a.g as f32) * t).round() as u8,
        (a.b as f32 + (b.b as f32 - a.b as f32) * t).round() as u8,
        (a.a as f32 + (b.a as f32 - a.a as f32) * t).round() as u8,
    )
}

#[inline]
fn with_alpha(c: Color, a: f32) -> Color {
    // Scale the existing alpha instead of replacing it. Seamless text fields
    // use fully transparent fills, and nested fades compose (e.g. a color
    // already at modal opacity then multiplied by a row alpha). Replacing
    // alpha turned TRANSPARENT black into an opaque black rectangle.
    let base = f32::from(c.a) / 255.0;
    Color::rgba(
        c.r,
        c.g,
        c.b,
        (base * a.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

/// Resolve a thread's saved provider/model/reasoning selection to live config
/// indices. Missing or stale saved values fall back to the app defaults (or
/// the first available entry) without mutating the thread or config.
fn resolve_thread_selection(
    config: &AppConfig,
    provider_name: Option<&str>,
    model_id: Option<&str>,
    reasoning_level: Option<&str>,
) -> (usize, usize, usize) {
    let default_provider = config
        .default_provider
        .as_deref()
        .and_then(|name| config.providers.iter().position(|p| p.display_name == name))
        .unwrap_or(0);
    let provider_idx = provider_name
        .and_then(|name| config.providers.iter().position(|p| p.display_name == name))
        .unwrap_or(default_provider);
    let Some(provider) = config.providers.get(provider_idx) else {
        return (0, 0, 0);
    };
    let default_model = config
        .default_model
        .as_deref()
        .and_then(|id| provider.models.iter().position(|m| m.id == id))
        .unwrap_or(0);
    let model_idx = model_id
        .and_then(|id| provider.models.iter().position(|m| m.id == id))
        .unwrap_or(default_model);
    let Some(model) = provider.models.get(model_idx) else {
        return (provider_idx, 0, 0);
    };
    let default_reasoning = config
        .default_reasoning_level
        .as_deref()
        .and_then(|level| {
            model
                .reasoning_levels
                .iter()
                .position(|l| l.eq_ignore_ascii_case(level))
        })
        .unwrap_or(0);
    let reasoning_idx = reasoning_level
        .and_then(|level| {
            model
                .reasoning_levels
                .iter()
                .position(|l| l.eq_ignore_ascii_case(level))
        })
        .unwrap_or(default_reasoning);
    (provider_idx, model_idx, reasoning_idx)
}

/// Advance one modal/popup fade toward its visible target. Reversing mid-fade
/// starts from the current opacity (never a second, desynced timer), and the
/// timestamps/durations stay frame-rate independent.
fn advance_fade(
    value: &mut f32,
    visible: bool,
    dt: f32,
    fade_in: f32,
    fade_out: f32,
    animating: &mut bool,
) {
    let target = if visible { 1.0 } else { 0.0 };
    if (*value - target).abs() <= 0.001 {
        *value = target;
        return;
    }
    let duration = if visible { fade_in } else { fade_out }.max(0.001);
    let step = dt.max(0.0) / duration;
    if *value < target {
        *value = (*value + step).min(target);
    } else {
        *value = (*value - step).max(target);
    }
    if (*value - target).abs() <= 0.001 {
        *value = target;
    } else {
        *animating = true;
    }
}

/// Keep modal content aligned with its animated visibility: input is blocked
/// until the fade-out is completely gone, and nothing can interact underneath
/// a modal that is still fading in or out.
#[inline]
fn modal_layer_active(visible: bool, t: f32) -> bool {
    visible || t > 0.001
}

#[derive(Clone, Debug)]
struct ExitingThread {
    pid: String,
    title: String,
    pinned: bool,
    y: f32,
    started: Instant,
}

#[derive(Clone)]
enum ConfirmDelete {
    Project {
        id: String,
        name: String,
    },
    Thread {
        pid: String,
        tid: String,
        title: String,
    },
}

#[derive(Clone, Debug)]
enum ContextTarget {
    Project {
        id: String,
        name: String,
        pinned: bool,
    },
    Thread {
        pid: String,
        tid: String,
        title: String,
        pinned: bool,
    },
}

#[derive(Clone, Debug)]
struct ContextMenu {
    pos: (f32, f32),
    target: ContextTarget,
}

pub struct BlackwallApp {
    config: AppConfig,
    store: Store,
    brands: Option<BrandIcons>,
    hovers: HashMap<String, (bool, Instant, f32, f32)>,
    sidebar_open: bool,
    sidebar_t: f32,
    sidebar_anim: Option<(Instant, f32, f32)>,
    /// Carousel position for the sidebar tab selector: 0.0 = Work, 1.0 = Chat.
    sidebar_tab_t: f32,
    show_settings: bool,
    settings_t: f32,
    settings_tab: usize,
    settings_prov_sel: Option<usize>,
    show_add_provider: bool,
    add_prov_t: f32,
    expanded_thinking: HashSet<usize>,
    think_expand_t: HashMap<usize, (bool, Instant, f32, f32)>,
    proj_expand_t: HashMap<String, (bool, Instant, f32, f32)>,
    thr_y_anim: HashMap<String, f32>,
    thr_appear: HashMap<String, Instant>,
    thr_exiting: Vec<ExitingThread>,
    confirm_delete: Option<ConfirmDelete>,
    confirm_delete_ghost: Option<ConfirmDelete>,
    confirm_delete_t: f32,
    context_menu: Option<ContextMenu>,
    context_menu_ghost: Option<ContextMenu>,
    context_menu_t: f32,
    turns: HashMap<u64, TurnState>,
    next_turn_id: u64,
    expanded_working: HashSet<usize>,
    work_expand_t: HashMap<usize, (bool, Instant, f32, f32)>,
    builtin_dl_frac: f32,
    msg_appear: HashMap<String, Instant>,
    text_selection: Option<ChatTextSelection>,
    chat_scroll: f32,
    chat_scroll_target: f32,
    chat_content_h: f32,
    chat_follow_bottom: bool,
    chat_scroll_thread: Option<String>,
    chat_sb_alpha: f32,
    chat_sb_last_scroll: Instant,
    chat_sb_dragging: bool,
    chat_sb_drag_offset: f32,
    chat_autoscroll: AutoScroll,
    retracting_interim: HashMap<String, RetractingInterim>,
    composer_text: String,
    composer_focused: bool,
    /// True when the most recent pointer focus landed in the chat/main pane
    /// (outside the composer), enabling type-anywhere-to-focus behavior.
    main_pane_focused: bool,
    composer_cursor: usize,
    /// Selection anchor for the prompt field. Equal to `composer_cursor` when
    /// there is no selection; otherwise the two bytes order the selection.
    composer_anchor: usize,
    /// True while a pointer drag is choosing a prompt-field selection.
    composer_selecting: bool,
    /// Preferred x while moving vertically through wrapped prompt lines.
    composer_desired_x: Option<f32>,
    composer_scroll: f32,
    composer_input_h: f32,
    attachments: Vec<String>,
    att_thumbs: HashMap<String, Option<Arc<dream::texture::GpuTexture>>>,
    att_strip_h: f32,
    /// Lazy decoded textures/metadata for inline chat attachment cards.
    chat_media: ChatMediaCache,
    preview_media: Option<String>,
    preview_media_ghost: Option<String>,
    preview_media_t: f32,
    preview_tex: Option<(String, Arc<dream::texture::GpuTexture>, u32, u32)>,
    preview_player: Option<(
        String,
        icons::VideoPlayer,
        Arc<dream::texture::GpuTexture>,
        u32,
        u32,
    )>,
    selected_provider: usize,
    selected_model: usize,
    selected_reasoning: usize,
    /// Set when a selector change updates the active thread; the store is
    /// written once at the end of the frame instead of on every drag tick.
    thread_selection_dirty: bool,
    model_menu_open: bool,
    model_menu_t: f32,
    model_menu_tab: usize,
    model_menu_provider_scroll: f32,
    model_menu_model_scroll: f32,
    reasoning_menu_open: bool,
    reasoning_menu_t: f32,
    reasoning_slider_t: f32,
    reasoning_dragging: bool,
    smooth_reas_w: f32,
    status_text: String,
    stream: Arc<Mutex<SharedStream>>,
    pending_models: PendingModels,
    last_frame: Instant,
    pulse_phase: f32,
    mcp_manager: Arc<crate::mcp::McpManager>,
    update_state: Arc<Mutex<crate::updater::SharedUpdate>>,
    update_apply_tried: bool,
    handoff_applied: bool,
    draft_prov_name: String,
    draft_prov_url: String,
    draft_prov_key: String,
    draft_model_id: String,
    model_search: String,
    model_search_provider: Option<usize>,
    settings_note: String,
    window_maximized: bool,
}

impl BlackwallApp {
    pub fn new() -> Self {
        let config = AppConfig::load();
        let store = Store::load();
        // Attachment storage belongs to threads: drop anything whose thread
        // no longer exists (and stale draft staging from a previous session).
        let live_thread_ids: HashSet<String> = store
            .projects
            .iter()
            .flat_map(|p| p.threads.iter().map(|t| t.id.clone()))
            .chain(store.chats.iter().map(|t| t.id.clone()))
            .collect();
        media::prune_orphans(&live_thread_ids);
        let mut selected_provider = 0usize;
        let mut selected_model = 0usize;
        if let Some(dp) = config.default_provider.as_deref()
            && let Some(idx) = config.providers.iter().position(|p| p.display_name == dp)
        {
            selected_provider = idx;
            if let Some(dm) = config.default_model.as_deref()
                && let Some(mi) = config.providers[idx].models.iter().position(|m| m.id == dm)
            {
                selected_model = mi;
            }
        }
        let mut selected_reasoning = 0usize;
        if let Some(dr) = config.default_reasoning_level.as_deref()
            && let Some(p) = config.providers.get(selected_provider)
            && let Some(m) = p.models.get(selected_model)
            && let Some(ri) = m
                .reasoning_levels
                .iter()
                .position(|l| l.eq_ignore_ascii_case(dr))
        {
            selected_reasoning = ri;
        }
        let settings_prov_sel = config
            .providers
            .get(selected_provider)
            .filter(|p| p.display_name != crate::builtin::BUILTIN_PROVIDER_NAME)
            .map(|_| selected_provider);
        // Silent updates: background checker stages newer releases; the
        // frame loop applies them via handoff (see maybe_apply_update).
        let update_state = Arc::new(Mutex::new(crate::updater::SharedUpdate::default()));
        crate::updater::cleanup_stale_staging();
        if crate::updater::updates_enabled() {
            crate::updater::spawn_background_checker(Arc::clone(&update_state));
        }
        // One persistent live registry for Blackwall's own MCP servers. The
        // watcher picks up external config edits; agent edits go through the
        // same reconcile path immediately.
        let mcp_manager = Arc::new(crate::mcp::McpManager::new(config.mcp_servers.clone()));
        mcp_manager.spawn_config_watcher();
        let initial_tab_t = if store.is_chat_mode() { 1.0 } else { 0.0 };
        let mut app = Self {
            config,
            store,
            brands: None,
            hovers: HashMap::new(),
            sidebar_open: true,
            sidebar_t: 1.0,
            sidebar_anim: None,
            sidebar_tab_t: initial_tab_t,
            show_settings: false,
            settings_t: 0.0,
            settings_tab: 1,
            settings_prov_sel,
            show_add_provider: false,
            add_prov_t: 0.0,
            expanded_thinking: HashSet::new(),
            think_expand_t: HashMap::new(),
            proj_expand_t: HashMap::new(),
            thr_y_anim: HashMap::new(),
            thr_appear: HashMap::new(),
            thr_exiting: Vec::new(),
            confirm_delete: None,
            confirm_delete_ghost: None,
            confirm_delete_t: 0.0,
            context_menu: None,
            context_menu_ghost: None,
            context_menu_t: 0.0,
            turns: HashMap::new(),
            next_turn_id: 1,
            expanded_working: HashSet::new(),
            work_expand_t: HashMap::new(),
            builtin_dl_frac: 0.0,
            msg_appear: HashMap::new(),
            text_selection: None,
            chat_scroll: 0.0,
            chat_scroll_target: 0.0,
            chat_content_h: 0.0,
            chat_follow_bottom: true,
            chat_scroll_thread: None,
            chat_sb_alpha: 0.0,
            chat_sb_last_scroll: Instant::now() - std::time::Duration::from_secs(5),
            chat_sb_dragging: false,
            chat_sb_drag_offset: 0.0,
            chat_autoscroll: AutoScroll::default(),
            retracting_interim: HashMap::new(),
            composer_text: String::new(),
            composer_focused: true,
            main_pane_focused: false,
            composer_cursor: 0,
            composer_anchor: 0,
            composer_selecting: false,
            composer_desired_x: None,
            composer_scroll: 0.0,
            composer_input_h: 0.0,
            attachments: Vec::new(),
            att_thumbs: HashMap::new(),
            att_strip_h: 0.0,
            chat_media: ChatMediaCache::default(),
            preview_media: None,
            preview_media_ghost: None,
            preview_media_t: 0.0,
            preview_tex: None,
            preview_player: None,
            selected_provider,
            selected_model,
            selected_reasoning,
            thread_selection_dirty: false,
            model_menu_open: false,
            model_menu_t: 0.0,
            model_menu_tab: selected_provider,
            model_menu_provider_scroll: 0.0,
            model_menu_model_scroll: 0.0,
            reasoning_menu_open: false,
            reasoning_menu_t: 0.0,
            reasoning_slider_t: selected_reasoning as f32,
            reasoning_dragging: false,
            smooth_reas_w: 0.0,
            status_text: String::new(),
            stream: Arc::new(Mutex::new(SharedStream::default())),
            pending_models: Arc::new(Mutex::new(Vec::new())),
            last_frame: Instant::now(),
            pulse_phase: 0.0,
            mcp_manager: Arc::clone(&mcp_manager),
            update_state: update_state.clone(),
            update_apply_tried: false,
            handoff_applied: false,
            draft_prov_name: String::new(),
            draft_prov_url: String::new(),
            draft_prov_key: String::new(),
            draft_model_id: String::new(),
            model_search: String::new(),
            model_search_provider: None,
            settings_note: String::new(),
            window_maximized: false,
        };
        // The active thread owns its model/provider/reasoning selection. Fall
        // back to config defaults only for threads that have not chosen yet.
        app.sync_selectors_from_active_thread();
        app
    }

    fn anim_hover(&mut self, key: &str, hovered: bool, _dt: f32, animating: &mut bool) -> f32 {
        let now = Instant::now();
        let entry = self.hovers.entry(key.to_string()).or_insert_with(|| {
            let v = if hovered { 1.0 } else { 0.0 };
            (hovered, now, v, v)
        });
        let eval = |e: &(bool, Instant, f32, f32)| -> (f32, f32) {
            let dur = if e.0 { 0.055 } else { 0.085 };
            let p = (now.duration_since(e.1).as_secs_f32() / dur).clamp(0.0, 1.0);
            let eased = 1.0 - (1.0 - p).powi(2);
            (e.2 + (e.3 - e.2) * eased, p)
        };
        let (cur_val, p) = eval(entry);
        if entry.0 != hovered {
            *entry = (hovered, now, cur_val, if hovered { 1.0 } else { 0.0 });
            *animating = true;
            cur_val
        } else if p < 1.0 {
            *animating = true;
            cur_val
        } else {
            entry.3
        }
    }

    fn current_provider(&self) -> Option<&ProviderConfig> {
        self.config.providers.get(self.selected_provider)
    }

    fn current_model(&self) -> Option<&ModelSpec> {
        self.current_provider()?.models.get(self.selected_model)
    }

    fn available_reasoning_levels(&self) -> Vec<String> {
        self.current_model()
            .map(|m| m.reasoning_levels.clone())
            .unwrap_or_default()
    }

    /// Effective (auto-detected) input modalities of the selected model.
    fn current_modalities(&self) -> ModelModalities {
        if let Some(m) = self.current_model() {
            m.effective_modalities()
        } else {
            // Built-in fallback model is text-only.
            ModelModalities::text_only()
        }
    }

    fn attachment_block_reason(&self, path: &str) -> Option<String> {
        let p = std::path::Path::new(path);
        let kind = media::classify(p);
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string());
        media::block_reason(kind, &self.current_modalities(), &name)
    }

    /// Drop pending composer attachments the currently selected model cannot
    /// consume (e.g. after switching models), deleting their stored copies.
    fn validate_pending_attachments(&mut self) {
        if self.attachments.is_empty() || self.is_streaming() {
            return;
        }
        let modalities = self.current_modalities();
        let mut dropped: Option<String> = None;
        let mut kept: Vec<String> = Vec::new();
        for att in std::mem::take(&mut self.attachments) {
            let p = std::path::Path::new(&att);
            let kind = media::classify(p);
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| att.clone());
            if let Some(reason) = media::block_reason(kind, &modalities, &name) {
                media::remove_managed_file(p);
                self.att_thumbs.remove(&att);
                if dropped.is_none() {
                    dropped = Some(reason);
                }
            } else {
                kept.push(att);
            }
        }
        self.attachments = kept;
        if let Some(reason) = dropped {
            self.status_text = reason;
        }
    }

    fn current_reasoning_label(&self) -> Option<String> {
        let levels = self.available_reasoning_levels();
        if levels.is_empty() {
            return None;
        }
        Some(levels[self.selected_reasoning.min(levels.len() - 1)].clone())
    }

    /// Mirror the active thread's saved selection back into the composer
    /// selectors. Called on startup, thread switches, and after deletions.
    fn sync_selectors_from_active_thread(&mut self) {
        let (provider_name, model_id, reasoning_level) = self
            .store
            .active_thread()
            .map(|t| {
                (
                    t.provider_name.clone(),
                    t.model_id.clone(),
                    t.reasoning_level.clone(),
                )
            })
            .unwrap_or((None, None, None));
        let (provider_idx, model_idx, reasoning_idx) = resolve_thread_selection(
            &self.config,
            provider_name.as_deref(),
            model_id.as_deref(),
            reasoning_level.as_deref(),
        );
        self.selected_provider = provider_idx;
        self.selected_model = model_idx;
        self.selected_reasoning = reasoning_idx;
        self.model_menu_tab = provider_idx;
        self.model_menu_provider_scroll = 0.0;
        self.model_menu_model_scroll = 0.0;
        self.model_menu_open = false;
        self.reasoning_menu_open = false;
        self.reasoning_dragging = false;
        self.reasoning_slider_t = reasoning_idx as f32;
        self.smooth_reas_w = 0.0;
    }

    /// Write the current provider/model/reasoning selectors onto the active
    /// thread. This is what makes changing a model affect only one thread.
    fn persist_thread_selection(&mut self) {
        let provider_name = self.current_provider().map(|p| p.display_name.clone());
        let model_id = self.current_model().map(|m| m.id.clone());
        let reasoning_level = self.current_reasoning_label();
        if let Some(t) = self.store.active_thread_mut()
            && (t.provider_name != provider_name
                || t.model_id != model_id
                || t.reasoning_level != reasoning_level)
        {
            t.provider_name = provider_name;
            t.model_id = model_id;
            t.reasoning_level = reasoning_level;
            self.thread_selection_dirty = true;
        }
    }

    fn format_reasoning_display(raw: &str) -> &'static str {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => "Off",
            "low" => "Low",
            "high" => "High",
            "xhigh" => "XHigh",
            _ => "High",
        }
    }

    fn active_turn(&self) -> Option<&TurnState> {
        let pid = self.store.active_scope_id()?;
        let tid = self.store.active_item_id()?;
        self.turns
            .values()
            .find(|t| !t.finished && t.project_id == pid && t.thread_id == tid)
    }

    fn is_streaming(&self) -> bool {
        self.active_turn().is_some()
    }

    fn any_streaming(&self) -> bool {
        self.turns.values().any(|t| !t.finished)
    }

    fn is_thread_streaming(&self, project_id: &str, thread_id: &str) -> bool {
        self.turns
            .values()
            .any(|t| !t.finished && t.project_id == project_id && t.thread_id == thread_id)
    }

    fn active_status(&self) -> &str {
        self.active_turn()
            .map(|t| t.status_text.as_str())
            .unwrap_or("")
    }

    fn drain_stream(&mut self) -> bool {
        let mut events = Vec::new();
        if let Ok(mut inbox) = self.stream.lock()
            && !inbox.events.is_empty()
        {
            events.append(&mut inbox.events);
        }
        let now = Instant::now();
        let mut dirty = false;

        // Route every event to the exact turn/thread that produced it, even
        // when the user is currently viewing or generating in another thread.
        for TurnEvent { turn_id, event } in events {
            let Some(turn) = self.turns.get_mut(&turn_id) else {
                continue;
            };
            let pid = turn.project_id.clone();
            let tid = turn.thread_id.clone();
            let is_active = self.store.active_scope_id() == Some(pid.as_str())
                && self.store.active_item_id() == Some(tid.as_str());
            let mut new_chars = 0usize;
            match event {
                StreamEvent::Status(msg) => {
                    if is_active {
                        self.status_text = msg.clone();
                    }
                    turn.status_text = msg;
                }
                StreamEvent::ReasoningDelta(d) => {
                    if turn.reasoning_reset_after_tool {
                        turn.pending_reasoning.clear();
                        if let Some(t) = self.store.thread_mut(&pid, &tid)
                            && let Some(last) = t.messages.last_mut()
                            && last.role == "assistant"
                        {
                            last.reasoning.clear();
                        }
                        turn.reasoning_reset_after_tool = false;
                    }
                    new_chars += d.len();
                    turn.pending_reasoning.push_str(&d);
                    turn.status_text = "Thinking".into();
                    if is_active {
                        self.status_text = "Thinking".into();
                    }
                }
                StreamEvent::ContentDelta(d) => {
                    new_chars += d.len();
                    turn.pending_content.push_str(&d);
                    turn.status_text = "Writing".into();
                    if is_active {
                        self.status_text = "Writing".into();
                    }
                }
                StreamEvent::ToolEvent(info) => {
                    if let Some(t) = self.store.thread_mut(&pid, &tid)
                        && let Some(last) = t.messages.last_mut()
                        && last.role == "assistant"
                    {
                        last.tool_events.push(info.clone());
                    }
                    turn.status_text = info.clone();
                    if is_active {
                        self.status_text = info;
                    }
                    turn.reasoning_reset_after_tool = true;
                }
                StreamEvent::ChatAttachment { path, caption } => {
                    // Attachments belong to the originating thread's current
                    // assistant turn, even while the user is viewing another
                    // thread. They may arrive before any content text.
                    let mut attached_idx: Option<usize> = None;
                    if let Some(t) = self.store.thread_mut(&pid, &tid) {
                        let mi = match t.messages.iter().rposition(|m| m.role == "assistant") {
                            Some(i) => i,
                            None => {
                                t.messages.push(StoredMessage {
                                    role: "assistant".into(),
                                    content: String::new(),
                                    reasoning: String::new(),
                                    attachments: Vec::new(),
                                    tool_events: Vec::new(),
                                    chat_attachments: Vec::new(),
                                });
                                t.messages.len() - 1
                            }
                        };
                        if let Some(assistant) = t.messages.get_mut(mi) {
                            assistant
                                .chat_attachments
                                .push(ChatAttachment { path, caption });
                        }
                        attached_idx = Some(mi);
                    }
                    if let Some(mi) = attached_idx {
                        let ai = self
                            .store
                            .thread_mut(&pid, &tid)
                            .and_then(|t| t.messages.get(mi))
                            .map(|m| m.chat_attachments.len().saturating_sub(1))
                            .unwrap_or(0);
                        self.msg_appear.insert(format!("{tid}:{mi}:att:{ai}"), now);
                    }
                    // Commit any buffered content now so the attachment and the
                    // text it accompanies land in the same frame, and keep an
                    // active chat pinned to the newly grown bottom.
                    turn.force_flush = true;
                    if is_active {
                        self.chat_follow_bottom = true;
                    }
                    dirty = true;
                }
                StreamEvent::ContextCompacted {
                    summary,
                    covered_history,
                } => {
                    if self
                        .store
                        .set_context_summary(&pid, &tid, summary, covered_history)
                    {
                        dirty = true;
                    }
                    turn.status_text = "Context compacted".into();
                    if is_active {
                        self.status_text = "Context compacted".into();
                    }
                }
                StreamEvent::FinalizeAssistantReply {
                    obsolete_prefix_bytes,
                } => {
                    turn.pending_finalize = Some(obsolete_prefix_bytes);
                    turn.force_flush = true;
                }
                StreamEvent::Done => {
                    turn.force_flush = true;
                    turn.finished = true;
                    turn.status_text.clear();
                    if is_active {
                        self.status_text.clear();
                    }
                    let viewing = self.store.active_scope_id() == Some(pid.as_str())
                        && self.store.active_item_id() == Some(tid.as_str());
                    self.store.mark_thread_finished(&pid, &tid, viewing);
                    dirty = true;
                }
                StreamEvent::Error(e) => {
                    turn.force_flush = true;
                    turn.finished = true;
                    turn.status_text.clear();
                    turn.pending_error = Some(e);
                    if is_active {
                        self.status_text.clear();
                    }
                    let viewing = self.store.active_scope_id() == Some(pid.as_str())
                        && self.store.active_item_id() == Some(tid.as_str());
                    self.store.mark_thread_finished(&pid, &tid, viewing);
                    dirty = true;
                }
            }
            if new_chars > 0 {
                let elapsed = now.duration_since(turn.last_flush).as_secs_f32();
                if elapsed > 0.001 {
                    let inst_cps = new_chars as f32 / elapsed;
                    turn.stream_cps_ewma = if turn.stream_cps_ewma <= 1.0 {
                        inst_cps
                    } else {
                        turn.stream_cps_ewma * 0.75 + inst_cps * 0.25
                    };
                }
            }
        }

        // Flush each turn's own pending buffers (adaptive batching per turn).
        let turn_ids: Vec<u64> = self.turns.keys().copied().collect();
        for id in turn_ids {
            let Some(turn) = self.turns.get_mut(&id) else {
                continue;
            };
            let elapsed = now.duration_since(turn.last_flush).as_secs_f32();
            let flush_interval = if turn.stream_cps_ewma > 250.0 {
                0.055
            } else if turn.stream_cps_ewma > 80.0 {
                0.036
            } else {
                0.022
            };
            let has_pending =
                !turn.pending_content.is_empty() || !turn.pending_reasoning.is_empty();
            if has_pending && (turn.force_flush || elapsed >= flush_interval) {
                let r_chunk = std::mem::take(&mut turn.pending_reasoning);
                let c_chunk = std::mem::take(&mut turn.pending_content);
                let mut animate_asst_key: Option<String> = None;
                if let Some(t) = self.store.thread_mut(&turn.project_id, &turn.thread_id) {
                    if t.messages.last().map(|m| m.role.as_str()) != Some("assistant") {
                        t.messages.push(StoredMessage {
                            role: "assistant".into(),
                            content: String::new(),
                            reasoning: String::new(),
                            attachments: Vec::new(),
                            tool_events: Vec::new(),
                            chat_attachments: Vec::new(),
                        });
                    }
                    let asst_idx = t.messages.len().saturating_sub(1);
                    if let Some(last) = t.messages.last_mut() {
                        if !r_chunk.is_empty() {
                            last.reasoning.push_str(&r_chunk);
                        }
                        if !c_chunk.is_empty() {
                            if last.content.is_empty() {
                                animate_asst_key = Some(format!("{}:{asst_idx}", turn.thread_id));
                            }
                            last.content.push_str(&c_chunk);
                        }
                    }
                }
                if let Some(k) = animate_asst_key {
                    self.msg_appear.insert(k, now);
                }
                turn.last_flush = now;
            }
        }

        // Final-reply retraction happens after the originating turn's final
        // buffered content is committed, on its own thread and index.
        let finalize_jobs: Vec<(String, String, usize)> = self
            .turns
            .values_mut()
            .filter_map(|t| {
                t.pending_finalize
                    .take()
                    .map(|n| (t.project_id.clone(), t.thread_id.clone(), n))
            })
            .collect();
        for (pid, tid, obsolete) in finalize_jobs {
            if self.finalize_assistant_reply(&pid, &tid, obsolete, now) {
                dirty = true;
            }
        }
        // Errors are appended after any partial streamed content was flushed.
        let error_jobs: Vec<(String, String, String)> = self
            .turns
            .values_mut()
            .filter_map(|t| {
                t.pending_error
                    .take()
                    .map(|e| (t.project_id.clone(), t.thread_id.clone(), e))
            })
            .collect();
        for (pid, tid, error) in error_jobs {
            if let Some(t) = self.store.thread_mut(&pid, &tid) {
                t.messages.push(StoredMessage {
                    role: "error".into(),
                    content: error,
                    reasoning: String::new(),
                    attachments: Vec::new(),
                    tool_events: Vec::new(),
                    chat_attachments: Vec::new(),
                });
                dirty = true;
            }
        }
        self.turns.retain(|_, t| !t.finished);

        if dirty {
            let _ = self.store.save();
        }
        self.any_streaming()
    }

    /// Commit only the final reply of a turn to the stored assistant message.
    /// Earlier working narration is moved into a transient ghost that fades and
    /// collapses smoothly in the chat UI instead of remaining in the transcript.
    fn finalize_assistant_reply(
        &mut self,
        project_id: &str,
        thread_id: &str,
        obsolete_prefix_bytes: usize,
        now: Instant,
    ) -> bool {
        let Some(t) = self.store.thread_mut(project_id, thread_id) else {
            return false;
        };
        let Some((mi, last)) = t
            .messages
            .iter_mut()
            .enumerate()
            .rev()
            .find(|(_, m)| m.role == "assistant")
        else {
            return false;
        };
        let combined = std::mem::take(&mut last.content);
        let Some((interim, final_reply)) = split_retracted_reply(&combined, obsolete_prefix_bytes)
        else {
            last.content = combined;
            return false;
        };
        last.content = final_reply;
        if !interim.is_empty() {
            self.retracting_interim.insert(
                format!("{thread_id}:{mi}"),
                RetractingInterim {
                    text: interim,
                    started: now,
                },
            );
        }
        true
    }

    fn chunk_x_at(ui: &mut Ui, chunk: &markdown::SelectableChunk, local_byte: usize) -> f32 {
        let b = floor_text_boundary(&chunk.text, local_byte);
        if b == 0 {
            chunk.x
        } else if b >= chunk.text.len() {
            chunk.x + chunk.w
        } else {
            chunk.x
                + ui.measure(&chunk.text[..b], chunk.font, chunk.px)
                    .0
                    .clamp(0.0, chunk.w)
        }
    }

    fn selection_point_in_line(
        ui: &mut Ui,
        lines: &[markdown::SelectableLine],
        line_idx: usize,
        x: f32,
    ) -> TextPoint {
        let line = &lines[line_idx];
        let mut best_byte = 0usize;
        let mut best_dist = f32::INFINITY;
        for chunk in &line.chunks {
            let mut bounds = Vec::with_capacity(chunk.text.len() + 1);
            bounds.push(0usize);
            for (i, _) in chunk.text.char_indices().skip(1) {
                bounds.push(i);
            }
            if !chunk.text.is_empty() {
                bounds.push(chunk.text.len());
            }
            for b in bounds {
                let cx = Self::chunk_x_at(ui, chunk, b);
                let dist = (x - cx).abs();
                if dist < best_dist - 0.01 {
                    best_dist = dist;
                    best_byte = chunk.byte_start + b;
                }
            }
        }
        TextPoint {
            line: line_idx,
            byte: best_byte,
        }
    }

    fn selection_line_hit(lines: &[markdown::SelectableLine], x: f32, y: f32) -> Option<usize> {
        lines
            .iter()
            .enumerate()
            .filter(|(_, l)| {
                !l.chunks.is_empty()
                    && y >= l.y
                    && y <= l.y + l.h
                    && x >= l.x - 6.0
                    && x <= l.x + l.w + 6.0
            })
            .min_by(|(_, a), (_, b)| {
                let da = (x - (a.x + a.w * 0.5)).abs();
                let db = (x - (b.x + b.w * 0.5)).abs();
                da.total_cmp(&db)
            })
            .map(|(i, _)| i)
    }

    fn selection_nearest_point(
        ui: &mut Ui,
        lines: &[markdown::SelectableLine],
        x: f32,
        y: f32,
    ) -> Option<TextPoint> {
        if lines.is_empty() {
            return None;
        }
        if let Some(idx) = Self::selection_line_hit(lines, x, y) {
            return Some(Self::selection_point_in_line(ui, lines, idx, x));
        }
        let mut best = 0usize;
        let mut best_dist = f32::INFINITY;
        for (idx, line) in lines.iter().enumerate() {
            let dx = if x < line.x {
                line.x - x
            } else if x > line.x + line.w {
                x - (line.x + line.w)
            } else {
                0.0
            };
            let dy = if y < line.y {
                line.y - y
            } else if y > line.y + line.h {
                y - (line.y + line.h)
            } else {
                0.0
            };
            let dist = dx * dx + dy * dy;
            if dist < best_dist {
                best_dist = dist;
                best = idx;
            }
        }
        let clamped_x = x.clamp(lines[best].x, lines[best].x + lines[best].w);
        Some(Self::selection_point_in_line(ui, lines, best, clamped_x))
    }

    fn update_text_selection(
        &mut self,
        ui: &mut Ui,
        lines: &[markdown::SelectableLine],
        thread_id: &str,
        msg_rect: Rect,
        blocked: bool,
    ) {
        if blocked {
            if let Some(sel) = self.text_selection.as_mut() {
                sel.dragging = false;
            }
            return;
        }
        let inp = ui.input().clone();
        let (mx, my) = inp.mouse;
        if inp.mouse_pressed && !self.chat_sb_dragging {
            let hit = if rect_contains(msg_rect, (mx, my)) {
                Self::selection_line_hit(lines, mx, my)
            } else {
                None
            };
            if let Some(idx) = hit {
                let point = Self::selection_point_in_line(ui, lines, idx, mx);
                self.text_selection = Some(ChatTextSelection {
                    thread_id: thread_id.to_string(),
                    anchor: point,
                    focus: point,
                    dragging: true,
                });
            } else if self.text_selection.is_some() {
                self.text_selection = None;
            }
        }
        if inp.mouse_down
            && let Some(sel) = self.text_selection.as_mut()
            && sel.dragging
            && sel.thread_id == thread_id
            && let Some(point) = Self::selection_nearest_point(ui, lines, mx, my)
        {
            sel.focus = point;
        }
        if inp.mouse_released
            && let Some(sel) = self.text_selection.as_mut()
        {
            sel.dragging = false;
        }
        // While the main pane owns keyboard focus, Ctrl/Cmd+A selects all
        // rendered conversation text and Ctrl/Cmd+C copies the selection.
        if self.main_pane_focused && !self.composer_focused && !lines.is_empty() {
            if inp.nav.select_all {
                let first = TextPoint { line: 0, byte: 0 };
                let last_idx = lines.len() - 1;
                let last = TextPoint {
                    line: last_idx,
                    byte: lines[last_idx].text.len(),
                };
                self.text_selection = Some(ChatTextSelection {
                    thread_id: thread_id.to_string(),
                    anchor: first,
                    focus: last,
                    dragging: false,
                });
            }
            if inp.nav.copy
                && let Some(sel) = self.text_selection.as_ref()
                && sel.thread_id == thread_id
            {
                let text = selection_text_between(lines, sel.anchor, sel.focus);
                if !text.is_empty() {
                    dream::ui::clipboard::set_text(&text);
                }
            }
        }
    }

    fn paint_text_selection(&self, ui: &mut Ui, lines: &[markdown::SelectableLine]) {
        let Some(sel) = self.text_selection.as_ref() else {
            return;
        };
        if sel.anchor == sel.focus {
            return;
        }
        let (start, end) = if sel.anchor <= sel.focus {
            (sel.anchor, sel.focus)
        } else {
            (sel.focus, sel.anchor)
        };
        let mut rects = Vec::new();
        for li in start.line..=end.line.min(lines.len().saturating_sub(1)) {
            let Some(line) = lines.get(li) else {
                continue;
            };
            let from = if li == start.line {
                floor_text_boundary(&line.text, start.byte)
            } else {
                0
            };
            let to = if li == end.line {
                floor_text_boundary(&line.text, end.byte)
            } else {
                line.text.len()
            };
            if to <= from {
                continue;
            }
            // One continuous highlight per visual line, spanning inline code
            // padding and style changes instead of leaving broken blue slabs.
            let mut sx = line.x;
            let mut ex = line.x + line.w;
            if from > 0 || to < line.text.len() {
                let mut found_start = false;
                let mut found_end = false;
                for chunk in &line.chunks {
                    let cs = chunk.byte_start;
                    let ce = cs + chunk.text.len();
                    if !found_start && from < ce && to > cs {
                        sx = Self::chunk_x_at(ui, chunk, from.saturating_sub(cs));
                        found_start = true;
                    }
                    if found_start && to > cs && from < ce {
                        ex = Self::chunk_x_at(ui, chunk, to.saturating_sub(cs));
                        found_end = true;
                        if to <= ce {
                            break;
                        }
                    }
                }
                if !found_end {
                    ex = sx.max(ex);
                }
            }
            if ex > sx + 0.05 {
                rects.push(Rect::new(
                    sx,
                    line.y + 1.0,
                    (ex - sx).max(1.0),
                    (line.h - 2.0).max(2.0),
                ));
            }
        }
        let dl = ui.draw_list_mut();
        for rect in rects {
            dl.round_rect(rect, 2.0, BG_TEXT_SELECTION);
        }
    }

    fn strip_thinking_header(s: &str) -> &str {
        let mut t = s.trim_start();
        for prefix in ["**thinking process:**", "thinking process:"] {
            if t.len() >= prefix.len()
                && t.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
            {
                t = t[prefix.len()..].trim_start();
                break;
            }
        }
        t
    }

    fn clamp_char_boundary(s: &str, idx: usize) -> usize {
        let mut i = idx.min(s.len());
        while i > 0 && !s.is_char_boundary(i) {
            i -= 1;
        }
        i
    }

    fn prev_char_boundary(s: &str, idx: usize) -> usize {
        let i = Self::clamp_char_boundary(s, idx);
        if i == 0 {
            return 0;
        }
        s[..i]
            .char_indices()
            .next_back()
            .map(|(bi, _)| bi)
            .unwrap_or(0)
    }

    fn next_char_boundary(s: &str, idx: usize) -> usize {
        let i = Self::clamp_char_boundary(s, idx);
        if i >= s.len() {
            return s.len();
        }
        s[i..]
            .chars()
            .next()
            .map(|c| i + c.len_utf8())
            .unwrap_or(s.len())
    }

    fn composer_selection(&self) -> Option<(usize, usize)> {
        let a = Self::clamp_char_boundary(&self.composer_text, self.composer_anchor);
        let b = Self::clamp_char_boundary(&self.composer_text, self.composer_cursor);
        (a != b).then_some((a.min(b), a.max(b)))
    }

    fn composer_selection_text(&self) -> Option<String> {
        self.composer_selection()
            .map(|(start, end)| self.composer_text[start..end].to_string())
    }

    fn composer_insert(&mut self, insert: &str) {
        if insert.is_empty() {
            return;
        }
        let at = if let Some((start, end)) = self.composer_selection() {
            self.composer_text.replace_range(start..end, insert);
            start + insert.len()
        } else {
            let at = Self::clamp_char_boundary(&self.composer_text, self.composer_cursor);
            self.composer_text.insert_str(at, insert);
            at + insert.len()
        };
        self.composer_cursor = at;
        self.composer_anchor = at;
        self.composer_desired_x = None;
    }

    fn composer_delete_selection(&mut self) -> bool {
        let Some((start, end)) = self.composer_selection() else {
            return false;
        };
        self.composer_text.drain(start..end);
        self.composer_cursor = start;
        self.composer_anchor = start;
        self.composer_desired_x = None;
        true
    }

    fn composer_backspace(&mut self, word: bool) -> bool {
        if self.composer_delete_selection() {
            return true;
        }
        if self.composer_cursor == 0 {
            return false;
        }
        let target = if word {
            Self::prev_word_boundary(&self.composer_text, self.composer_cursor)
        } else {
            Self::prev_char_boundary(&self.composer_text, self.composer_cursor)
        };
        self.composer_text.drain(target..self.composer_cursor);
        self.composer_cursor = target;
        self.composer_anchor = target;
        self.composer_desired_x = None;
        true
    }

    fn composer_delete_forward(&mut self) -> bool {
        if self.composer_delete_selection() {
            return true;
        }
        if self.composer_cursor >= self.composer_text.len() {
            return false;
        }
        let next = Self::next_char_boundary(&self.composer_text, self.composer_cursor);
        self.composer_text.drain(self.composer_cursor..next);
        self.composer_anchor = self.composer_cursor;
        self.composer_desired_x = None;
        true
    }

    fn composer_move_horizontal(&mut self, left: bool, word: bool, extend: bool) {
        if !extend {
            if let Some((start, end)) = self.composer_selection() {
                let byte = if left { start } else { end };
                self.composer_cursor = byte;
                self.composer_anchor = byte;
                self.composer_desired_x = None;
                return;
            }
        }
        let target = match (left, word) {
            (true, true) => Self::prev_word_boundary(&self.composer_text, self.composer_cursor),
            (true, false) => Self::prev_char_boundary(&self.composer_text, self.composer_cursor),
            (false, true) => Self::next_word_boundary(&self.composer_text, self.composer_cursor),
            (false, false) => Self::next_char_boundary(&self.composer_text, self.composer_cursor),
        };
        self.composer_cursor = target;
        if !extend {
            self.composer_anchor = target;
        }
        self.composer_desired_x = None;
    }

    #[allow(clippy::too_many_arguments)]
    fn composer_move_vertical(
        &mut self,
        ui: &mut Ui,
        up: bool,
        extend: bool,
        font: FontId,
        size: f32,
        width: f32,
        line_height: f32,
    ) {
        let byte = Self::clamp_char_boundary(&self.composer_text, self.composer_cursor);
        let (cx, cy, line) =
            ui.wrapped_caret(&self.composer_text, byte, font, size, width, line_height);
        let last_line = ui
            .wrapped_caret(
                &self.composer_text,
                self.composer_text.len(),
                font,
                size,
                width,
                line_height,
            )
            .2;
        if (up && line == 0) || (!up && line >= last_line) {
            return;
        }
        let advance = ui.wrapped_line_advance(font, size, line_height).max(1.0);
        let desired_x = self.composer_desired_x.unwrap_or(cx);
        let target_y = if up { cy - advance } else { cy + advance };
        let target = ui.wrapped_byte_at(
            &self.composer_text,
            font,
            size,
            width,
            line_height,
            desired_x,
            target_y.max(0.0),
        );
        self.composer_cursor = target;
        if !extend {
            self.composer_anchor = target;
        }
        self.composer_desired_x = Some(desired_x);
    }

    #[allow(clippy::too_many_arguments)]
    fn composer_move_line_edge(
        &mut self,
        ui: &mut Ui,
        end: bool,
        document: bool,
        extend: bool,
        font: FontId,
        size: f32,
        width: f32,
        line_height: f32,
    ) {
        let target = if document {
            if end { self.composer_text.len() } else { 0 }
        } else {
            let byte = Self::clamp_char_boundary(&self.composer_text, self.composer_cursor);
            let (_, _, line) =
                ui.wrapped_caret(&self.composer_text, byte, font, size, width, line_height);
            let advance = ui.wrapped_line_advance(font, size, line_height).max(1.0);
            ui.wrapped_byte_at(
                &self.composer_text,
                font,
                size,
                width,
                line_height,
                if end { width + 4096.0 } else { 0.0 },
                line as f32 * advance,
            )
        };
        self.composer_cursor = target;
        if !extend {
            self.composer_anchor = target;
        }
        self.composer_desired_x = None;
    }
    #[allow(clippy::too_many_arguments)]
    fn paint_composer_selection(
        &self,
        ui: &mut Ui,
        input_rect: Rect,
        scroll: f32,
        font: FontId,
        size: f32,
        width: f32,
        line_height: f32,
    ) {
        let Some((start, end)) = self.composer_selection() else {
            return;
        };
        if start >= end || width <= 0.0 {
            return;
        }
        let advance = ui.wrapped_line_advance(font, size, line_height).max(1.0);
        let rect_h = (advance - 3.0).max(10.0);
        let mut rects: Vec<Rect> = Vec::new();
        let (mut run_x, mut run_y, mut run_line) =
            ui.wrapped_caret(&self.composer_text, start, font, size, width, line_height);
        let mut run_min_x = run_x;
        let mut run_max_x = run_x;
        let mut byte = start;
        while byte < end {
            let next = Self::next_char_boundary(&self.composer_text, byte).min(end);
            let (nx, _ny, nline) =
                ui.wrapped_caret(&self.composer_text, next, font, size, width, line_height);
            if nline == run_line {
                run_min_x = run_min_x.min(nx);
                run_max_x = run_max_x.max(nx);
            } else {
                // The selection crosses a soft wrap or a newline. Fill the
                // rest of the old visual line, then start the next one at x=0.
                if width > run_min_x + 0.05 {
                    rects.push(Rect::new(
                        input_rect.x + run_min_x,
                        input_rect.y + run_y - scroll + 1.0,
                        (width - run_min_x).max(1.0),
                        rect_h,
                    ));
                }
                for line in (run_line + 1)..nline {
                    rects.push(Rect::new(
                        input_rect.x,
                        input_rect.y + line as f32 * advance - scroll + 1.0,
                        width.max(1.0),
                        rect_h,
                    ));
                }
                run_line = nline;
                run_y = nline as f32 * advance;
                run_min_x = 0.0;
                run_max_x = nx;
                run_x = nx;
            }
            byte = next;
        }
        if run_max_x > run_min_x + 0.05 {
            let _ = run_x;
            rects.push(Rect::new(
                input_rect.x + run_min_x,
                input_rect.y + run_y - scroll + 1.0,
                (run_max_x - run_min_x).max(1.0),
                rect_h,
            ));
        }
        let dl = ui.draw_list_mut();
        for rect in rects {
            dl.round_rect(rect, 2.0, BG_TEXT_SELECTION);
        }
    }

    fn prev_word_boundary(s: &str, idx: usize) -> usize {
        let mut i = Self::clamp_char_boundary(s, idx);
        while i > 0 {
            let p = Self::prev_char_boundary(s, i);
            let ch = s[p..i].chars().next().unwrap_or(' ');
            if !ch.is_whitespace() {
                break;
            }
            i = p;
        }
        while i > 0 {
            let p = Self::prev_char_boundary(s, i);
            let ch = s[p..i].chars().next().unwrap_or(' ');
            if ch.is_whitespace() {
                break;
            }
            i = p;
        }
        i
    }

    fn next_word_boundary(s: &str, idx: usize) -> usize {
        let mut i = Self::clamp_char_boundary(s, idx);
        while i < s.len() {
            let n = Self::next_char_boundary(s, i);
            let ch = s[i..n].chars().next().unwrap_or(' ');
            if ch.is_whitespace() {
                break;
            }
            i = n;
        }
        while i < s.len() {
            let n = Self::next_char_boundary(s, i);
            let ch = s[i..n].chars().next().unwrap_or(' ');
            if !ch.is_whitespace() {
                break;
            }
            i = n;
        }
        i
    }

    fn submit_prompt(&mut self, cx: &mut AppContext<'_>) {
        if let Some(turn) = self.active_turn() {
            turn.cancel.store(true, Ordering::SeqCst);
            return;
        }
        let text = self.composer_text.trim().to_string();
        if text.is_empty() && self.attachments.is_empty() {
            return;
        }
        // Final gate at send time: the model may have changed since picking.
        for att in self.attachments.clone() {
            if let Some(reason) = self.attachment_block_reason(&att) {
                self.status_text = reason;
                return;
            }
        }
        let (provider, model_id, reasoning_level, modalities) =
            if let Some(p) = self.current_provider().cloned() {
                let mid = self
                    .current_model()
                    .map(|m| m.id.clone())
                    .unwrap_or_else(|| "default".into());
                (
                    p,
                    mid,
                    self.current_reasoning_label(),
                    self.current_modalities(),
                )
            } else if crate::builtin::is_gpu_capable() {
                (
                    crate::builtin::default_provider_config(),
                    crate::builtin::BUILTIN_MODEL_ID.into(),
                    Some("high".into()),
                    ModelModalities::text_only(),
                )
            } else {
                self.status_text = "Add a provider in settings".into();
                self.show_settings = true;
                return;
            };

        if self.store.active_thread().is_none() {
            let title: String = text.chars().take(36).collect();
            if self.store.is_chat_mode() {
                let title = if title.is_empty() {
                    "New chat".into()
                } else {
                    title
                };
                let new_cid = self.store.create_chat(title);
                self.thr_appear.insert(new_cid, Instant::now());
            } else if let Some(pid) = self.store.active_project_id.clone() {
                let title = if title.is_empty() {
                    "New thread".into()
                } else {
                    title
                };
                if let Some(new_tid) = self.store.create_thread(&pid, title) {
                    self.thr_appear.insert(new_tid, Instant::now());
                }
            }
        }
        let active_tid = self.store.active_item_id().unwrap_or_default().to_string();
        // Attachments live as copies inside this thread's storage from now
        // on, so deleting/moving the user's original file cannot matter.
        let attached: Vec<String> = std::mem::take(&mut self.attachments)
            .into_iter()
            .map(|p| {
                if active_tid.is_empty() {
                    p
                } else {
                    media::adopt_into_thread(&active_tid, std::path::Path::new(&p))
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or(p)
                }
            })
            .collect();
        let mut user_anim_key: Option<String> = None;
        let is_chat = self.store.is_chat_mode();
        if let Some(t) = self.store.active_thread_mut() {
            if t.messages.is_empty()
                && ((is_chat && t.title == "New chat") || (!is_chat && t.title == "New thread"))
            {
                let title: String = text.chars().take(36).collect();
                if !title.is_empty() {
                    t.title = title;
                }
            }
            t.provider_name = Some(provider.display_name.clone());
            t.model_id = Some(model_id.clone());
            t.reasoning_level = reasoning_level.clone();
            let user_idx = t.messages.len();
            user_anim_key = Some(format!("{active_tid}:{user_idx}"));
            t.messages.push(StoredMessage {
                role: "user".into(),
                content: text,
                reasoning: String::new(),
                attachments: attached,
                tool_events: Vec::new(),
                chat_attachments: Vec::new(),
            });
            t.messages.push(StoredMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning: String::new(),
                attachments: Vec::new(),
                tool_events: Vec::new(),
                chat_attachments: Vec::new(),
            });
        }
        let active_pid = self.store.active_scope_id().unwrap_or_default().to_string();
        let _ = self.store.clear_unread(&active_pid, &active_tid);
        if let Some(k) = user_anim_key {
            self.msg_appear.insert(k, Instant::now());
        }
        self.chat_follow_bottom = true;
        self.text_selection = None;
        self.composer_text.clear();
        self.composer_cursor = 0;
        self.composer_anchor = 0;
        self.composer_selecting = false;
        self.composer_desired_x = None;
        self.composer_scroll = 0.0;
        self.spawn_turn(cx, provider, model_id, reasoning_level, modalities);
    }

    /// History sent to the API for a thread: user turns, finished assistant
    /// turns, and a synthesis line for turns that stopped after tool calls.
    /// Returns (uncovered history, rolling checkpoint, messages it covers).
    fn thread_context(
        t: Option<&crate::store::Thread>,
    ) -> (Vec<StoredMessage>, Option<String>, usize) {
        let Some(t) = t else {
            return (Vec::new(), None, 0);
        };
        let all: Vec<StoredMessage> = t
            .messages
            .iter()
            .filter_map(|m| {
                if m.role == "user" || (m.role == "assistant" && !m.content.is_empty()) {
                    Some(m.clone())
                } else if m.role == "assistant" && !m.tool_events.is_empty() {
                    let mut synth = m.clone();
                    synth.content = format!(
                        "[Previous turn stopped after actions: {}]",
                        m.tool_events.join("; ")
                    );
                    Some(synth)
                } else {
                    None
                }
            })
            .collect();
        let summary = t.context_summary.clone().filter(|s| !s.trim().is_empty());
        if summary.is_none() {
            return (all, None, 0);
        }
        let covers = t.context_summary_covers.min(all.len());
        (all.into_iter().skip(covers).collect(), summary, covers)
    }

    /// Persist the store and start one independent turn for the active
    /// thread. Each turn gets its own event stream, cancellation token and
    /// streaming buffers, so turns in other threads run concurrently and never
    /// write into one another.
    fn spawn_turn(
        &mut self,
        cx: &mut AppContext<'_>,
        provider: ProviderConfig,
        model_id: String,
        reasoning_level: Option<String>,
        modalities: ModelModalities,
    ) {
        let project_id = self.store.active_scope_id().unwrap_or_default().to_string();
        let thread_id = self.store.active_item_id().unwrap_or_default().to_string();
        let (history, context_summary, context_summary_covers) =
            Self::thread_context(self.store.active_thread());
        let project_dir = self.store.active_project_path();
        let _ = self.store.save();

        let turn_id = self.next_turn_id;
        self.next_turn_id = self.next_turn_id.wrapping_add(1).max(1);
        let cancel = Arc::new(AtomicBool::new(false));
        self.turns.insert(
            turn_id,
            TurnState {
                project_id,
                thread_id: thread_id.clone(),
                cancel: Arc::clone(&cancel),
                status_text: String::new(),
                pending_content: String::new(),
                pending_reasoning: String::new(),
                reasoning_reset_after_tool: false,
                last_flush: Instant::now(),
                stream_cps_ewma: 0.0,
                force_flush: false,
                pending_finalize: None,
                pending_error: None,
                finished: false,
            },
        );

        let stream_arc = Arc::clone(&self.stream);
        let waker = cx.waker();
        let skills_dirs = self.config.skills_dirs.clone();
        let mcp_manager = Arc::clone(&self.mcp_manager);
        let mode = if self.store.is_chat_mode() {
            SidebarTab::Chat
        } else {
            SidebarTab::Work
        };

        std::thread::spawn(move || {
            let finished = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                harness::run_turn(
                    RunRequest {
                        thread_id,
                        provider,
                        model_id,
                        mode,
                        modalities,
                        reasoning_level,
                        project_dir,
                        history,
                        skills_dirs,
                        mcp_manager,
                        context_summary,
                        context_summary_covers,
                        cancel,
                    },
                    |ev| {
                        if let Ok(mut inbox) = stream_arc.lock() {
                            inbox.events.push(TurnEvent { turn_id, event: ev });
                        }
                        waker.wake();
                    },
                );
            }));
            if finished.is_err()
                && let Ok(mut inbox) = stream_arc.lock()
            {
                inbox.events.push(TurnEvent {
                    turn_id,
                    event: StreamEvent::Error(
                        "the model harness stopped unexpectedly while handling this turn; the thread is ready to continue with a new prompt".into(),
                    ),
                });
            }
            waker.wake();
        });
    }

    /// Restore session state left by the previous process (update relaunch).
    /// Runs once, on the first frame. Also auto-continues a thread that was
    /// mid-stream when the update landed.
    fn apply_handoff(&mut self, cx: &mut AppContext<'_>) {
        let Some(h) = crate::updater::take_handoff() else {
            return;
        };
        self.sidebar_open = h.sidebar_open;
        self.sidebar_t = if h.sidebar_open { 1.0 } else { 0.0 };
        if let Some(pname) = &h.provider_name
            && let Some(pi) = self
                .config
                .providers
                .iter()
                .position(|p| &p.display_name == pname)
        {
            self.selected_provider = pi;
            self.model_menu_tab = pi;
            if let Some(mid) = &h.model_id
                && let Some(mi) = self.config.providers[pi]
                    .models
                    .iter()
                    .position(|m| &m.id == mid)
            {
                self.selected_model = mi;
            }
        }
        if let Some(level) = &h.reasoning_level {
            let levels = self.available_reasoning_levels();
            if let Some(ri) = levels.iter().position(|l| l.eq_ignore_ascii_case(level)) {
                self.selected_reasoning = ri;
            }
        }
        if let Some(pid) = &h.active_project_id
            && self.store.projects.iter().any(|p| &p.id == pid)
        {
            self.store.active_project_id = Some(pid.clone());
        }
        if let Some(tid) = &h.active_thread_id {
            let exists = self
                .store
                .projects
                .iter()
                .flat_map(|p| p.threads.iter())
                .any(|t| &t.id == tid);
            if exists {
                self.store.active_thread_id = Some(tid.clone());
            }
        }
        if !h.composer_text.is_empty() {
            self.composer_cursor = h.composer_text.len();
            self.composer_anchor = self.composer_cursor;
            self.composer_text = h.composer_text;
        }
        // The handoff carries the active thread's live selection; make sure
        // its persisted record is updated before the auto-continue reads it.
        self.persist_thread_selection();

        // Auto-continue an interrupted streaming thread.
        let (Some(rpid), Some(rtid)) = (&h.resume_project_id, &h.resume_thread_id) else {
            return;
        };
        self.store.active_project_id = Some(rpid.clone());
        self.store.active_thread_id = Some(rtid.clone());
        let Some(thread) = self.store.active_thread_mut() else {
            return;
        };
        // Drop the interrupted assistant stub so the last user turn is
        // re-answered cleanly instead of continued mid-sentence.
        while matches!(thread.messages.last(), Some(m) if m.role == "assistant") {
            thread.messages.pop();
        }
        if !matches!(thread.messages.last(), Some(m) if m.role == "user") {
            return;
        }
        let provider_name = thread.provider_name.clone();
        let model_id = thread.model_id.clone();
        let reasoning_level = thread.reasoning_level.clone();
        thread.messages.push(StoredMessage {
            role: "assistant".into(),
            content: String::new(),
            reasoning: String::new(),
            attachments: Vec::new(),
            tool_events: Vec::new(),
            chat_attachments: Vec::new(),
        });
        let Some(provider) = provider_name
            .as_deref()
            .and_then(|name| {
                self.config
                    .providers
                    .iter()
                    .find(|p| p.display_name == name)
                    .cloned()
            })
            .or_else(|| self.current_provider().cloned())
        else {
            return;
        };
        let model_id = model_id
            .filter(|mid| provider.models.iter().any(|m| &m.id == mid))
            .unwrap_or_else(|| {
                self.current_model()
                    .map(|m| m.id.clone())
                    .unwrap_or_else(|| "default".into())
            });
        let modalities = provider
            .models
            .iter()
            .find(|m| m.id == model_id)
            .map(|m| m.effective_modalities())
            .unwrap_or_else(ModelModalities::text_only);
        self.chat_follow_bottom = true;
        self.spawn_turn(cx, provider, model_id, reasoning_level, modalities);
    }

    /// Apply a staged silent update: write the handoff, hand off to the
    /// detached swap helper, and exit. The helper copies the new binary
    /// over this one and relaunches it; `apply_handoff` on the other side
    /// restores this exact place (and resumes streaming). Runs at most once.
    fn maybe_apply_update(&mut self) {
        if self.update_apply_tried {
            return;
        }
        let staged_version = self
            .update_state
            .lock()
            .ok()
            .and_then(|s| s.staged_version.clone());
        let Some(version) = staged_version else {
            return;
        };
        // Never interrupt an active turn for a silent update. A relaunch used
        // to cancel the running model, pop its partial reply, and re-answer the
        // prompt from scratch — duplicating commands and edits, and losing all
        // in-turn tool progress. Defer until every turn has finished and its
        // results (including the final transcript) are stored. The next frame
        // applies the staged update silently.
        if self.turns.values().any(|turn| !turn.finished) {
            return;
        }
        self.update_apply_tried = true;
        let handoff = crate::updater::Handoff {
            version,
            active_project_id: self.store.active_project_id.clone(),
            active_thread_id: self.store.active_thread_id.clone(),
            composer_text: self.composer_text.clone(),
            provider_name: self.current_provider().map(|p| p.display_name.clone()),
            model_id: self.current_model().map(|m| m.id.clone()),
            reasoning_level: self.current_reasoning_label(),
            sidebar_open: self.sidebar_open,
            resume_project_id: None,
            resume_thread_id: None,
        };
        if crate::updater::write_handoff(&handoff).is_err() {
            return;
        }
        let _ = self.store.save();
        for turn in self.turns.values() {
            turn.cancel.store(true, Ordering::SeqCst);
        }
        if crate::updater::apply_staged_update().is_ok() {
            // process::exit skips Drop (builtin/lifecycle shutdown): the new
            // process reuses healthy local servers, so nothing to tear down.
            std::process::exit(0);
        }
    }

    fn reasoning_accent(t: f32) -> Color {
        let t = t.clamp(0.0, 1.0);
        // Subtle app accent at lowest -> teal-cyan -> vibrant electric blue at highest
        let low = Color::rgba(110, 110, 118, 255);
        let mid1 = Color::rgba(46, 184, 172, 255);
        let mid2 = Color::rgba(22, 180, 232, 255);
        let high = Color::rgba(59, 130, 246, 255);
        if t < 0.33 {
            lerp_color(low, mid1, t / 0.33)
        } else if t < 0.67 {
            lerp_color(mid1, mid2, (t - 0.33) / 0.34)
        } else {
            lerp_color(mid2, high, (t - 0.67) / 0.33)
        }
    }

    fn seamless_field_style(ui: &Ui) -> TextFieldStyle {
        let mut st = ui.theme().text_field(FontId(0));
        st.normal = TRANSPARENT;
        st.hover = TRANSPARENT;
        st.border_width = 0.0;
        st.corner_radius = 0.0;
        st.size = ui.theme().tokens.type_style(TypeRole::Body).size;
        st.text = FG_TEXT;
        st.text_disabled = FG_MUTED;
        st.accent = FG_TEXT;
        st.caret = FG_TEXT;
        st.selection_alpha = 64;
        st.caret_inset = 4.0;
        st.text_inset = 4.0;
        st
    }

    fn with_opacity_text_field_style(mut st: TextFieldStyle, opacity: f32) -> TextFieldStyle {
        let o = opacity.clamp(0.0, 1.0);
        st.text = with_alpha(st.text, o);
        st.text_disabled = with_alpha(st.text_disabled, o);
        st.normal = with_alpha(st.normal, o);
        st.hover = with_alpha(st.hover, o);
        st.accent = with_alpha(st.accent, o);
        st.caret = with_alpha(st.caret, o);
        st.selection_alpha = (f32::from(st.selection_alpha) * o).round() as u8;
        st
    }

    fn with_opacity_button_style(mut st: ButtonStyle, opacity: f32) -> ButtonStyle {
        let o = opacity.clamp(0.0, 1.0);
        st.text = with_alpha(st.text, o);
        st.text_hover = with_alpha(st.text_hover, o);
        st.text_disabled = with_alpha(st.text_disabled, o);
        st.normal = with_alpha(st.normal, o);
        st.hover = with_alpha(st.hover, o);
        st.pressed = with_alpha(st.pressed, o);
        st.accent = with_alpha(st.accent, o);
        st.border = st.border.map(|c| with_alpha(c, o));
        st.on_icon = with_alpha(st.on_icon, o);
        st
    }

    fn builtin_action_button(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        key: &str,
        label: &str,
        primary: bool,
        dt: f32,
        opacity: f32,
        animating: &mut bool,
        pointer_cursor: &mut bool,
    ) -> bool {
        let o = opacity.clamp(0.0, 1.0);
        let hit = hit_rect(ui, rect);
        if hit.hovered {
            *pointer_cursor = true;
        }
        let hov = self.anim_hover(key, hit.hovered, dt, animating);
        let (bg, fg) = if primary {
            (
                with_alpha(
                    lerp_color(
                        Color::rgba(242, 242, 242, 255),
                        Color::rgba(218, 218, 218, 255),
                        hov,
                    ),
                    o,
                ),
                with_alpha(Color::rgba(10, 10, 10, 255), o),
            )
        } else {
            (
                with_alpha(
                    lerp_color(
                        Color::rgba(46, 46, 46, 255),
                        Color::rgba(62, 62, 62, 255),
                        hov,
                    ),
                    o,
                ),
                with_alpha(FG_TEXT, o),
            )
        };
        ui.draw_list_mut().round_rect(rect, 7.0, bg);
        ui.layout_root(
            rect,
            Style::row()
                .fill()
                .align(Align::Center)
                .justify(Justify::Center),
            |ui| {
                ui.add(Text::new(label).role(TypeRole::Body).color(fg));
            },
        );
        hit.clicked
    }

    /// One downloadable built-in model row. Returns true when the app config
    /// changed (for example after removing model weights).
    #[allow(clippy::too_many_arguments)]
    fn draw_builtin_model_card(
        &mut self,
        ui: &mut Ui,
        model: crate::builtin::BuiltinModel,
        rect: Rect,
        dt: f32,
        opacity: f32,
        animating: &mut bool,
        pointer_cursor: &mut bool,
    ) -> bool {
        let o = opacity.clamp(0.0, 1.0);
        let status = crate::builtin::status_for(model);
        let ctx_k = model.context_tokens() / 1024;
        {
            let dl = ui.draw_list_mut();
            dl.round_rect(rect, 10.0, with_alpha(Color::rgba(32, 32, 32, 255), o));
            if let Some(b) = self.brands.as_ref() {
                let icon = Rect::new(rect.x + 12.0, rect.y, 22.0, rect.h);
                match model {
                    crate::builtin::BuiltinModel::Nemotron => {
                        b.draw(dl, ModelBrand::Nvidia, icon, with_alpha(FG_TEXT, o));
                    }
                    crate::builtin::BuiltinModel::PackOfPups => {
                        b.draw_ui(dl, &b.blackwall, icon, 20.0, with_alpha(FG_TEXT, o));
                    }
                }
            }
        }
        let name_w = (rect.w - 48.0 - 124.0).max(60.0);
        ui.draw_list_mut()
            .push_clip(Rect::new(rect.x + 36.0, rect.y + 5.0, name_w, rect.h - 8.0));
        ui.layout_root(
            Rect::new(rect.x + 38.0, rect.y + 6.0, name_w, 24.0),
            Style::row().fill().align(Align::Center),
            |ui| {
                ui.add(
                    Text::new(model.display_name())
                        .role(TypeRole::Body)
                        .color(with_alpha(FG_TEXT, o)),
                );
            },
        );
        let (caption, caption_err) = match &status {
            crate::builtin::BuiltinStatus::Error(err) => {
                (err.chars().take(96).collect::<String>(), true)
            }
            crate::builtin::BuiltinStatus::Downloading {
                done_bytes,
                total_bytes,
            } => (
                if *total_bytes > 0 {
                    format!(
                        "{:.0} / {:.0} MB",
                        *done_bytes as f64 / (1024.0 * 1024.0),
                        *total_bytes as f64 / (1024.0 * 1024.0)
                    )
                } else {
                    "Downloading…".to_string()
                },
                false,
            ),
            crate::builtin::BuiltinStatus::Starting => ("Loading model…".to_string(), false),
            crate::builtin::BuiltinStatus::Running => {
                (format!("Running · {ctx_k}K context"), false)
            }
            crate::builtin::BuiltinStatus::Ready => (format!("Ready · {ctx_k}K context"), false),
            crate::builtin::BuiltinStatus::NotInstalled => (
                format!(
                    "Not downloaded · up to {ctx_k}K context{}",
                    if model == crate::builtin::BuiltinModel::PackOfPups {
                        " · device-aware"
                    } else {
                        ""
                    }
                ),
                false,
            ),
        };
        ui.layout_root(
            Rect::new(rect.x + 38.0, rect.y + 29.0, name_w, 18.0),
            Style::row().fill().align(Align::Center),
            |ui| {
                ui.add(
                    Text::new(&caption)
                        .role(TypeRole::Caption)
                        .color(with_alpha(
                            if caption_err {
                                COLOR_ERR_TEXT
                            } else {
                                FG_MUTED
                            },
                            o,
                        )),
                );
            },
        );
        ui.draw_list_mut().pop_clip();

        let mut changed = false;
        let has_trash = model.is_downloaded()
            && !matches!(
                status,
                crate::builtin::BuiltinStatus::Downloading { .. }
                    | crate::builtin::BuiltinStatus::Starting
                    | crate::builtin::BuiltinStatus::NotInstalled
            );
        let del_r = Rect::new(rect.x + rect.w - 38.0, rect.y + 13.0, 26.0, 32.0);
        let action_w = 84.0;
        let action_x = rect.x + rect.w - 12.0 - action_w - if has_trash { 30.0 } else { 0.0 };
        let action_r = Rect::new(action_x, rect.y + 13.0, action_w, 32.0);

        match &status {
            crate::builtin::BuiltinStatus::NotInstalled => {
                if self.builtin_action_button(
                    ui,
                    action_r,
                    &format!("builtin_dl_{}", model.id()),
                    "Download",
                    true,
                    dt,
                    o,
                    animating,
                    pointer_cursor,
                ) {
                    crate::builtin::start_download(model);
                    *animating = true;
                }
            }
            crate::builtin::BuiltinStatus::Downloading {
                done_bytes,
                total_bytes,
            } => {
                let frac = if *total_bytes > 0 {
                    (*done_bytes as f32 / *total_bytes as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let bar_r = Rect::new(
                    rect.x + 38.0,
                    rect.y + rect.h - 6.0,
                    (rect.w - 86.0).max(40.0),
                    4.0,
                );
                let dl = ui.draw_list_mut();
                dl.round_rect(bar_r, 2.0, with_alpha(Color::rgba(50, 50, 50, 255), o));
                if frac > 0.0 {
                    dl.round_rect(
                        Rect::new(bar_r.x, bar_r.y, (bar_r.w * frac).max(2.0), bar_r.h),
                        2.0,
                        with_alpha(ACCENT_WHITE, o),
                    );
                }
                let cancel_r = del_r;
                let hit = hit_rect(ui, cancel_r);
                if hit.hovered {
                    *pointer_cursor = true;
                }
                let cancel_hov = self.anim_hover(
                    &format!("builtin_cancel_{}", model.id()),
                    hit.hovered,
                    dt,
                    animating,
                );
                ui.icon_fit(
                    cancel_r,
                    Icon::Close,
                    13,
                    with_alpha(lerp_color(FG_MUTED, FG_TEXT, cancel_hov), o),
                    IconFit::Grid,
                );
                if hit.clicked {
                    crate::builtin::cancel_download_for(model);
                    *animating = true;
                }
            }
            crate::builtin::BuiltinStatus::Starting => {
                ui.layout_root(
                    action_r,
                    Style::row()
                        .fill()
                        .align(Align::Center)
                        .justify(Justify::End),
                    |ui| {
                        ui.add(
                            Text::new("Loading…")
                                .role(TypeRole::Caption)
                                .color(with_alpha(FG_DIM, o)),
                        );
                    },
                );
            }
            crate::builtin::BuiltinStatus::Ready => {
                if self.builtin_action_button(
                    ui,
                    action_r,
                    &format!("builtin_load_{}", model.id()),
                    "Load",
                    false,
                    dt,
                    o,
                    animating,
                    pointer_cursor,
                ) {
                    std::thread::spawn(move || {
                        let _ = crate::builtin::ensure_running(model);
                    });
                    *animating = true;
                }
            }
            crate::builtin::BuiltinStatus::Running => {
                if self.builtin_action_button(
                    ui,
                    action_r,
                    &format!("builtin_unload_{}", model.id()),
                    "Unload",
                    false,
                    dt,
                    o,
                    animating,
                    pointer_cursor,
                ) {
                    crate::builtin::stop();
                    *animating = true;
                }
            }
            crate::builtin::BuiltinStatus::Error(_) => {
                if self.builtin_action_button(
                    ui,
                    action_r,
                    &format!("builtin_retry_{}", model.id()),
                    "Retry",
                    false,
                    dt,
                    o,
                    animating,
                    pointer_cursor,
                ) {
                    crate::builtin::start_download(model);
                    *animating = true;
                }
            }
        }

        if has_trash {
            let hit = hit_rect(ui, del_r);
            if hit.hovered {
                *pointer_cursor = true;
            }
            let hov = self.anim_hover(
                &format!("builtin_del_{}", model.id()),
                hit.hovered,
                dt,
                animating,
            );
            if let Some(b) = self.brands.as_ref() {
                b.draw_ui(
                    ui.draw_list_mut(),
                    &b.trash,
                    del_r,
                    14.0,
                    with_alpha(lerp_color(FG_MUTED, COLOR_ERR_TEXT, hov), o),
                );
            }
            if hit.clicked && crate::builtin::remove_model_files(model).is_ok() {
                let _ = crate::builtin::sync_provider(&mut self.config);
                self.sync_selectors_from_active_thread();
                self.persist_thread_selection();
                self.save_config();
                changed = true;
                *animating = true;
            }
        }
        changed
    }
    /// Render one inline attachment card for an assistant or user message and
    /// return the height it consumes in the conversation layout. `anchor_x` is
    /// the left edge for left-aligned cards and the right edge for right-aligned
    /// cards. Hover/click states are resolved against the card itself; the
    /// caller's clip stack clips partial visibility.
    #[allow(clippy::too_many_arguments)]
    fn draw_inline_attachment(
        &mut self,
        ui: &mut Ui,
        gpu_ctx: &Arc<dream::gfx::GpuContext>,
        path: &str,
        caption: Option<&str>,
        anchor_x: f32,
        y: f32,
        max_w: f32,
        max_h: f32,
        align_right: bool,
        alpha: f32,
        hover_key: &str,
        clip_top: f32,
        clip_bottom: f32,
        dt: f32,
        animating: &mut bool,
        pointer_cursor: &mut bool,
    ) -> f32 {
        match inline_kind(path) {
            InlineKind::Image => {
                if self.chat_media.file_size(path).is_none() {
                    return self.draw_inline_unavailable_card(
                        ui,
                        &inline_file_name(path),
                        InlineKind::Image,
                        anchor_x,
                        y,
                        max_w,
                        align_right,
                        alpha,
                        clip_top,
                        clip_bottom,
                    );
                }
                self.draw_inline_image(
                    ui,
                    gpu_ctx,
                    path,
                    caption,
                    anchor_x,
                    y,
                    max_w,
                    max_h,
                    align_right,
                    alpha,
                    hover_key,
                    clip_top,
                    clip_bottom,
                    dt,
                    animating,
                    pointer_cursor,
                )
            }
            InlineKind::Video => {
                if let Some(bytes) = self.chat_media.file_size(path) {
                    self.draw_inline_video(
                        ui,
                        path,
                        bytes,
                        caption,
                        anchor_x,
                        y,
                        max_w,
                        align_right,
                        alpha,
                        hover_key,
                        clip_top,
                        clip_bottom,
                        dt,
                        animating,
                        pointer_cursor,
                    )
                } else {
                    self.draw_inline_unavailable_card(
                        ui,
                        &inline_file_name(path),
                        InlineKind::Video,
                        anchor_x,
                        y,
                        max_w,
                        align_right,
                        alpha,
                        clip_top,
                        clip_bottom,
                    )
                }
            }
            InlineKind::File => {
                if let Some(bytes) = self.chat_media.file_size(path) {
                    self.draw_inline_file(
                        ui,
                        path,
                        bytes,
                        caption,
                        anchor_x,
                        y,
                        max_w,
                        align_right,
                        alpha,
                        hover_key,
                        clip_top,
                        clip_bottom,
                        dt,
                        animating,
                        pointer_cursor,
                    )
                } else {
                    self.draw_inline_unavailable_card(
                        ui,
                        &inline_file_name(path),
                        InlineKind::File,
                        anchor_x,
                        y,
                        max_w,
                        align_right,
                        alpha,
                        clip_top,
                        clip_bottom,
                    )
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_inline_image(
        &mut self,
        ui: &mut Ui,
        gpu_ctx: &Arc<dream::gfx::GpuContext>,
        path: &str,
        caption: Option<&str>,
        anchor_x: f32,
        y: f32,
        max_w: f32,
        max_h: f32,
        align_right: bool,
        alpha: f32,
        hover_key: &str,
        clip_top: f32,
        clip_bottom: f32,
        dt: f32,
        animating: &mut bool,
        pointer_cursor: &mut bool,
    ) -> f32 {
        let alpha = alpha.clamp(0.0, 1.0);
        let cap_opt = caption.map(str::trim).filter(|c| !c.is_empty());
        let cap_st = ui.type_style(TypeRole::Caption);
        let cap_w_for = |w: f32| w.max(180.0).min(max_w);
        let measure_cap = |ui: &mut Ui, w: f32| -> f32 {
            cap_opt
                .map(|c| {
                    ui.measure_wrapped(
                        c,
                        cap_st.font,
                        cap_st.size,
                        cap_w_for(w),
                        cap_st.line_height,
                    )
                    .1
                    .ceil()
                })
                .unwrap_or(0.0)
        };
        // Reserve the layout from cheap header dimensions first. Unknown
        // formats use a 16:9 placeholder until they scroll into view.
        let header_dims = self.chat_media.intrinsic_size(path);
        let (est_w, est_h) = match header_dims {
            Some((iw, ih)) => inline_image_fit(iw, ih, max_w, max_h),
            None => {
                let w = max_w.min(420.0);
                (w, (w * 0.5625).min(max_h).round())
            }
        };
        let est_cap_h = measure_cap(ui, est_w);
        let est_total = est_h + cap_opt.map(|_| 6.0 + est_cap_h).unwrap_or(0.0);
        // Off-screen: never decode pixels or probe beyond the cached header.
        if y + est_total < clip_top || y > clip_bottom {
            return est_total;
        }
        // Visible: decode once (cached, failures sentinel-cached as None).
        let Some((tex, tw, th)) = self.chat_media.texture(gpu_ctx, path) else {
            return self.draw_inline_unavailable_card(
                ui,
                &inline_file_name(path),
                InlineKind::Image,
                anchor_x,
                y,
                max_w,
                align_right,
                alpha,
                clip_top,
                clip_bottom,
            );
        };
        let (card_w, card_h) = inline_image_fit(tw, th, max_w, max_h);
        let card_x = (if align_right {
            anchor_x - card_w
        } else {
            anchor_x
        })
        .round();
        let card_y = y.round();
        let img_r = Rect::new(card_x, card_y, card_w, card_h);
        let cap_w = cap_w_for(card_w);
        let cap_h = measure_cap(ui, card_w);
        let total_h = card_h + cap_opt.map(|_| 6.0 + cap_h).unwrap_or(0.0);
        let hit = hit_rect(ui, img_r);
        let hov = self.anim_hover(hover_key, hit.hovered, dt, animating);
        if hit.hovered && alpha > 0.02 {
            *pointer_cursor = true;
        }
        let ring = lerp_color(
            Color::rgba(58, 58, 58, 255),
            Color::rgba(156, 156, 156, 255),
            hov,
        );
        {
            let dl = ui.draw_list_mut();
            dl.image_rounded(
                img_r,
                &tex,
                with_alpha(Color::rgba(255, 255, 255, 255), alpha),
                12.0,
            );
            if hov > 0.004 {
                // Gentle lift on hover: a hair of white over the rounded image
                // plus a brightening hairline ring.
                dl.round_rect(
                    img_r,
                    12.0,
                    with_alpha(Color::rgba(255, 255, 255, 255), 0.055 * hov * alpha),
                );
            }
            dl.round_ring(img_r, 12.0, 1.0, with_alpha(ring, alpha * 0.85));
            if hov > 0.01 && alpha > 0.05 {
                let badge = Rect::new(img_r.x + img_r.w - 32.0, img_r.y + 8.0, 24.0, 24.0);
                dl.circle(
                    (badge.x + 12.0, badge.y + 12.0),
                    12.0,
                    with_alpha(Color::rgba(14, 14, 14, 208), hov * alpha),
                    28,
                );
            }
        }
        if hov > 0.01 && alpha > 0.05 {
            ui.icon_fit(
                Rect::new(img_r.x + img_r.w - 28.0, img_r.y + 12.0, 16.0, 16.0),
                Icon::Maximize,
                13,
                with_alpha(FG_TEXT, hov * alpha),
                IconFit::Grid,
            );
        }
        if let Some(c) = cap_opt {
            ui.label_wrapped(
                Rect::new(card_x, img_r.y + card_h + 5.0, cap_w, cap_h + 1.0),
                c,
                cap_st.color(with_alpha(FG_DIM, alpha)).vcenter(false),
            );
        }
        if hit.clicked && alpha > 0.02 {
            self.preview_media = Some(path.to_string());
            *animating = true;
        }
        total_h
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_inline_video(
        &mut self,
        ui: &mut Ui,
        path: &str,
        bytes: u64,
        caption: Option<&str>,
        anchor_x: f32,
        y: f32,
        max_w: f32,
        align_right: bool,
        alpha: f32,
        hover_key: &str,
        clip_top: f32,
        clip_bottom: f32,
        dt: f32,
        animating: &mut bool,
        pointer_cursor: &mut bool,
    ) -> f32 {
        let alpha = alpha.clamp(0.0, 1.0);
        let card_w = max_w.min(380.0).max(180.0);
        let card_h = 64.0;
        let cap_opt = caption.map(str::trim).filter(|c| !c.is_empty());
        let cap_st = ui.type_style(TypeRole::Caption);
        let cap_w = card_w.max(180.0).min(max_w);
        let cap_h = cap_opt
            .map(|c| {
                ui.measure_wrapped(c, cap_st.font, cap_st.size, cap_w, cap_st.line_height)
                    .1
                    .ceil()
            })
            .unwrap_or(0.0);
        let total_h = card_h + cap_opt.map(|_| 6.0 + cap_h).unwrap_or(0.0);
        let card_x = (if align_right {
            anchor_x - card_w
        } else {
            anchor_x
        })
        .round();
        let card_y = y.round();
        let card_r = Rect::new(card_x, card_y, card_w, card_h);
        if card_y + total_h < clip_top || card_y > clip_bottom {
            return total_h;
        }
        let hit = hit_rect(ui, card_r);
        let hov = self.anim_hover(hover_key, hit.hovered, dt, animating);
        if hit.hovered {
            *pointer_cursor = true;
        }
        let fill = lerp_color(
            Color::rgba(24, 24, 24, 255),
            Color::rgba(33, 33, 33, 255),
            hov,
        );
        let ring = lerp_color(BORDER_SUBTLE, Color::rgba(88, 88, 88, 255), hov);
        let disc = lerp_color(Color::rgba(224, 224, 224, 255), ACCENT_WHITE, hov);
        {
            let dl = ui.draw_list_mut();
            dl.shadow(
                card_r,
                12.0,
                (0.0, 2.0),
                0.0,
                12.0,
                with_alpha(Color::rgba(0, 0, 0, 70), alpha),
            );
            dl.round_rect(card_r, 12.0, with_alpha(fill, alpha));
            dl.round_ring(card_r, 12.0, 1.0, with_alpha(ring, alpha));
            dl.circle(
                (card_r.x + 28.0, card_r.y + 32.0),
                15.0,
                with_alpha(disc, alpha),
                32,
            );
        }
        ui.icon_fit(
            Rect::new(card_r.x + 20.0, card_r.y + 24.0, 16.0, 16.0),
            Icon::Play,
            12,
            with_alpha(ACCENT_INK, alpha),
            IconFit::Grid,
        );
        let text_x = card_r.x + 54.0;
        let text_w = (card_r.w - 54.0 - 36.0).max(40.0);
        let fname = inline_file_name(path);
        let meta = inline_meta_line(path, Some(bytes));
        ui.label_ellipsis(
            Rect::new(text_x, card_r.y + 11.0, text_w, 20.0),
            &fname,
            ui.type_style(TypeRole::Body)
                .color(with_alpha(FG_TEXT, alpha))
                .vcenter(true),
        );
        ui.label_ellipsis(
            Rect::new(text_x, card_r.y + 33.0, text_w, 16.0),
            &meta,
            ui.type_style(TypeRole::Caption)
                .color(with_alpha(FG_MUTED, alpha))
                .vcenter(true),
        );
        ui.icon_fit(
            Rect::new(card_r.x + card_r.w - 28.0, card_r.y + 25.0, 14.0, 14.0),
            Icon::Maximize,
            12,
            with_alpha(lerp_color(FG_MUTED, FG_TEXT, hov), alpha),
            IconFit::Grid,
        );
        if let Some(c) = cap_opt {
            ui.label_wrapped(
                Rect::new(card_x, card_r.y + card_h + 5.0, cap_w, cap_h + 1.0),
                c,
                cap_st.color(with_alpha(FG_DIM, alpha)).vcenter(false),
            );
        }
        if hit.clicked {
            self.preview_media = Some(path.to_string());
            *animating = true;
        }
        total_h
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_inline_file(
        &mut self,
        ui: &mut Ui,
        path: &str,
        bytes: u64,
        caption: Option<&str>,
        anchor_x: f32,
        y: f32,
        max_w: f32,
        align_right: bool,
        alpha: f32,
        hover_key: &str,
        clip_top: f32,
        clip_bottom: f32,
        dt: f32,
        animating: &mut bool,
        pointer_cursor: &mut bool,
    ) -> f32 {
        let alpha = alpha.clamp(0.0, 1.0);
        let card_w = max_w.min(380.0).max(180.0);
        let card_h = 58.0;
        let cap_opt = caption.map(str::trim).filter(|c| !c.is_empty());
        let cap_st = ui.type_style(TypeRole::Caption);
        let cap_w = card_w.max(180.0).min(max_w);
        let cap_h = cap_opt
            .map(|c| {
                ui.measure_wrapped(c, cap_st.font, cap_st.size, cap_w, cap_st.line_height)
                    .1
                    .ceil()
            })
            .unwrap_or(0.0);
        let total_h = card_h + cap_opt.map(|_| 6.0 + cap_h).unwrap_or(0.0);
        let card_x = (if align_right {
            anchor_x - card_w
        } else {
            anchor_x
        })
        .round();
        let card_y = y.round();
        let card_r = Rect::new(card_x, card_y, card_w, card_h);
        if card_y + total_h < clip_top || card_y > clip_bottom {
            return total_h;
        }
        let hit = hit_rect(ui, card_r);
        let hov = self.anim_hover(hover_key, hit.hovered, dt, animating);
        if hit.hovered {
            *pointer_cursor = true;
        }
        let fill = lerp_color(
            Color::rgba(24, 24, 24, 255),
            Color::rgba(33, 33, 33, 255),
            hov,
        );
        let ring = lerp_color(BORDER_SUBTLE, Color::rgba(88, 88, 88, 255), hov);
        let tile_r = Rect::new(card_r.x + 12.0, card_r.y + 11.0, 36.0, 36.0);
        let tile_fill = lerp_color(
            Color::rgba(34, 34, 34, 255),
            Color::rgba(46, 46, 46, 255),
            hov,
        );
        {
            let dl = ui.draw_list_mut();
            dl.shadow(
                card_r,
                12.0,
                (0.0, 2.0),
                0.0,
                12.0,
                with_alpha(Color::rgba(0, 0, 0, 70), alpha),
            );
            dl.round_rect(card_r, 12.0, with_alpha(fill, alpha));
            dl.round_ring(card_r, 12.0, 1.0, with_alpha(ring, alpha));
            dl.round_rect(tile_r, 9.0, with_alpha(tile_fill, alpha));
            dl.round_ring(
                tile_r,
                9.0,
                1.0,
                with_alpha(Color::rgba(48, 48, 48, 255), alpha),
            );
        }
        let tile_label = inline_file_tile_label(path);
        let tile_st = cap_st
            .size(10.5)
            .color(with_alpha(lerp_color(FG_DIM, FG_TEXT, hov), alpha))
            .align(dream::ui::font::Align::Center)
            .vcenter(true);
        ui.label(tile_r, &tile_label, tile_st);
        let text_x = card_r.x + 58.0;
        let text_w = (card_r.w - 58.0 - 36.0).max(40.0);
        let fname = inline_file_name(path);
        let meta = inline_meta_line(path, Some(bytes));
        ui.label_ellipsis(
            Rect::new(text_x, card_r.y + 10.0, text_w, 20.0),
            &fname,
            ui.type_style(TypeRole::Body)
                .color(with_alpha(FG_TEXT, alpha))
                .vcenter(true),
        );
        ui.label_ellipsis(
            Rect::new(text_x, card_r.y + 31.0, text_w, 16.0),
            &meta,
            ui.type_style(TypeRole::Caption)
                .color(with_alpha(FG_MUTED, alpha))
                .vcenter(true),
        );
        ui.icon_fit(
            Rect::new(card_r.x + card_r.w - 28.0, card_r.y + 22.0, 14.0, 14.0),
            Icon::ExternalLink,
            12,
            with_alpha(lerp_color(FG_MUTED, FG_TEXT, hov), alpha),
            IconFit::Grid,
        );
        if let Some(c) = cap_opt {
            ui.label_wrapped(
                Rect::new(card_x, card_r.y + card_h + 5.0, cap_w, cap_h + 1.0),
                c,
                cap_st.color(with_alpha(FG_DIM, alpha)).vcenter(false),
            );
        }
        if hit.clicked {
            open_inline_file_externally(path);
        }
        total_h
    }

    /// Compact placeholder for a missing/unreadable attachment file.
    #[allow(clippy::too_many_arguments)]
    fn draw_inline_unavailable_card(
        &mut self,
        ui: &mut Ui,
        fname: &str,
        kind: InlineKind,
        anchor_x: f32,
        y: f32,
        max_w: f32,
        align_right: bool,
        alpha: f32,
        clip_top: f32,
        clip_bottom: f32,
    ) -> f32 {
        let alpha = alpha.clamp(0.0, 1.0);
        let card_w = max_w.min(360.0).max(180.0);
        let card_h = 54.0;
        let card_x = (if align_right {
            anchor_x - card_w
        } else {
            anchor_x
        })
        .round();
        let card_y = y.round();
        let card_r = Rect::new(card_x, card_y, card_w, card_h);
        if card_y + card_h < clip_top || card_y > clip_bottom {
            return card_h;
        }
        let tile_r = Rect::new(card_r.x + 11.0, card_r.y + 11.0, 32.0, 32.0);
        {
            let dl = ui.draw_list_mut();
            dl.round_rect(
                card_r,
                11.0,
                with_alpha(Color::rgba(21, 21, 21, 255), alpha),
            );
            dl.round_ring(
                card_r,
                11.0,
                1.0,
                with_alpha(Color::rgba(38, 38, 38, 255), alpha),
            );
            dl.round_rect(tile_r, 8.0, with_alpha(Color::rgba(29, 29, 29, 255), alpha));
        }
        let icon = match kind {
            InlineKind::Image => Icon::Image,
            InlineKind::Video => Icon::Play,
            InlineKind::File => Icon::Folder,
        };
        ui.icon_fit(tile_r, icon, 14, with_alpha(FG_MUTED, alpha), IconFit::Grid);
        let text_x = card_r.x + 51.0;
        let text_w = (card_r.w - 51.0 - 12.0).max(40.0);
        ui.label_ellipsis(
            Rect::new(text_x, card_r.y + 9.0, text_w, 20.0),
            fname,
            ui.type_style(TypeRole::Body)
                .color(with_alpha(FG_DIM, alpha))
                .vcenter(true),
        );
        ui.label(
            Rect::new(text_x, card_r.y + 29.0, text_w, 16.0),
            "Unavailable",
            ui.type_style(TypeRole::Caption)
                .color(with_alpha(FG_MUTED, alpha))
                .vcenter(true),
        );
        card_h
    }

    /// Save settings while preserving any MCP servers the agent added or
    /// changed live in the background registry.
    fn save_config(&mut self) {
        let _config_guard = crate::config::lock_config_file();
        self.config.mcp_servers = self.mcp_manager.servers();
        let _ = self.config.write_locked(&crate::config::config_path());
    }
}

impl Drop for BlackwallApp {
    fn drop(&mut self) {
        let _ = self.store.save();
        crate::builtin::stop();
        for p in &self.config.providers {
            if let Some(lc) = &p.lifecycle
                && lc.auto_shutdown
            {
                lifecycle::request_unload(lc);
                lifecycle::request_shutdown(lc);
            }
        }
    }
}

impl UiApp for BlackwallApp {
    fn init(&mut self, _ui: &mut Ui, cx: &mut AppContext<'_>) {
        let ctx = Arc::clone(cx.renderer().context());
        self.brands = Some(BrandIcons::load(&ctx));
    }

    fn view(&mut self, ui: &mut Ui, cx: &mut AppContext<'_>) {
        let now = Instant::now();
        let dt = ui.input().dt.clamp(0.001, 0.025);
        self.last_frame = now;
        let live_mcp = self.mcp_manager.servers();
        if self.config.mcp_servers != live_mcp {
            self.config.mcp_servers = live_mcp;
        }

        let mut animating = false;
        // Keep the last visible payload while an overlay fades out so our
        // closing animation has something real to draw until opacity reaches
        // zero (instead of vanishing on the frame the bool flips).
        if self.confirm_delete.is_some() {
            self.confirm_delete_ghost = self.confirm_delete.clone();
        }
        if self.context_menu.is_some() {
            self.context_menu_ghost = self.context_menu.clone();
        }
        if self.preview_media.is_some() {
            self.preview_media_ghost = self.preview_media.clone();
        }
        const SIDEBAR_ANIM_SECS: f32 = 0.24;
        if let Some((start, from_t, to_t)) = self.sidebar_anim {
            let p = (now.duration_since(start).as_secs_f32() / SIDEBAR_ANIM_SECS).clamp(0.0, 1.0);
            if p >= 1.0 {
                self.sidebar_t = to_t;
                self.sidebar_anim = None;
            } else {
                self.sidebar_t = from_t + (to_t - from_t) * icons::ease_in_out_cubic(p);
                animating = true;
            }
        }

        self.drain_stream();
        let streaming = self.is_streaming();
        if self.any_streaming() {
            self.pulse_phase += dt * 4.5;
            animating = true;
        }

        // Subtle, fast popup opacity fades (no sliding or bouncing). Every
        // overlay shares the same current-opacity state for drawing and input
        // blocking, so closing never hands clicks to the UI underneath while
        // the old surface is still visible.
        advance_fade(
            &mut self.model_menu_t,
            self.model_menu_open,
            dt,
            0.10,
            0.08,
            &mut animating,
        );
        advance_fade(
            &mut self.reasoning_menu_t,
            self.reasoning_menu_open,
            dt,
            0.10,
            0.08,
            &mut animating,
        );
        advance_fade(
            &mut self.settings_t,
            self.show_settings,
            dt,
            0.12,
            0.09,
            &mut animating,
        );
        advance_fade(
            &mut self.add_prov_t,
            self.show_add_provider,
            dt,
            0.12,
            0.09,
            &mut animating,
        );
        advance_fade(
            &mut self.confirm_delete_t,
            self.confirm_delete.is_some(),
            dt,
            0.09,
            0.07,
            &mut animating,
        );
        advance_fade(
            &mut self.context_menu_t,
            self.context_menu.is_some(),
            dt,
            0.08,
            0.06,
            &mut animating,
        );
        advance_fade(
            &mut self.preview_media_t,
            self.preview_media.is_some(),
            dt,
            0.10,
            0.08,
            &mut animating,
        );

        // Advance shimmer phase whenever any thread is actively generating
        if self.any_streaming() {
            animating = true;
        }

        let screen = cx.screen();
        let modal_w = (screen.w - 96.0).clamp(640.0, 900.0).round();
        let modal_h = (screen.h - 88.0).clamp(420.0, 580.0).round();
        let modal_x = (screen.x + (screen.w - modal_w) * 0.5).round();
        let modal_y = (screen.y + (screen.h - modal_h) * 0.5).round();
        let modal_rect = Rect::new(modal_x, modal_y, modal_w, modal_h);
        // Auto-register the built-in Blackwall provider with every installed
        // local model, and keep frames coming while any download/start runs.
        let builtin_busy = crate::builtin::BuiltinModel::ALL.into_iter().any(|model| {
            matches!(
                crate::builtin::status_for(model),
                crate::builtin::BuiltinStatus::Downloading { .. }
                    | crate::builtin::BuiltinStatus::Starting
            )
        });
        if builtin_busy {
            animating = true;
        } else if self.builtin_dl_frac > 0.0 {
            self.builtin_dl_frac = 0.0;
        }
        if crate::builtin::sync_provider(&mut self.config) {
            self.save_config();
            self.sync_selectors_from_active_thread();
            self.persist_thread_selection();
        }

        // Drain auto-detected provider models from background /models fetch
        let mut detected_models_saved = false;
        {
            if let Ok(mut pm) = self.pending_models.lock()
                && !pm.is_empty()
            {
                let updates: Vec<(String, Vec<ModelSpec>)> = std::mem::take(&mut *pm);
                for (url, detected) in updates {
                    if let Some(p) = self
                        .config
                        .providers
                        .iter_mut()
                        .find(|p| p.base_url.trim_end_matches('/') == url.trim_end_matches('/'))
                        && p.models.is_empty()
                        && !detected.is_empty()
                    {
                        p.models = detected;
                        detected_models_saved = true;
                    }
                }
            }
        }
        if detected_models_saved {
            self.save_config();
        }
        // Pending attachments must remain attachable to the selected model.
        // One-time session restore after an update relaunch (also resumes
        // a thread that was streaming), then silently apply any staged
        // update the background checker found.
        if !self.handoff_applied {
            self.handoff_applied = true;
            self.apply_handoff(cx);
        }
        self.maybe_apply_update();
        self.validate_pending_attachments();

        let ap_w = 480.0;
        let ap_h = 246.0;
        let ap_rect = Rect::new(
            (screen.x + (screen.w - ap_w) * 0.5).round(),
            (screen.y + (screen.h - ap_h) * 0.5).round(),
            ap_w,
            ap_h,
        );
        let top_blocking = modal_layer_active(self.confirm_delete.is_some(), self.confirm_delete_t)
            || modal_layer_active(self.context_menu.is_some(), self.context_menu_t)
            || modal_layer_active(self.preview_media.is_some(), self.preview_media_t);
        let any_modal_blocking = top_blocking
            || modal_layer_active(self.show_add_provider, self.add_prov_t)
            || modal_layer_active(self.show_settings, self.settings_t);
        if any_modal_blocking {
            // Block ALL background clicks and hovers behind any open modal/popup/scrim.
            // Each topmost active modal temporarily enables its own input rect right before drawing.
            ui.set_input_rect(Some(Rect::new(-10000.0, -10000.0, 0.0, 0.0)));
        } else {
            ui.set_input_rect(None);
        }
        let sb_w = SIDEBAR_WIDTH * self.sidebar_t;
        let body_y = screen.y + HEADER_HEIGHT;
        let body_h = (screen.h - HEADER_HEIGHT).max(120.0);
        let main_x = screen.x + sb_w;
        let main_w = (screen.w - sb_w).max(240.0);

        let header_rect = Rect::new(screen.x, screen.y, screen.w, HEADER_HEIGHT);
        let sb_rect = Rect::new(screen.x, body_y, sb_w, body_h);
        let main_rect = Rect::new(main_x, body_y, main_w, body_h);

        let mut pointer_cursor = false;

        // ---------- 0. Pure neutral matte surfaces ----------
        {
            let dl = ui.draw_list_mut();
            dl.rect(screen, BG_MAIN);
            dl.rect(header_rect, BG_CHROME);
            if sb_w > 0.5 {
                dl.rect(sb_rect, BG_SIDEBAR);
            }
            dl.rect(main_rect, BG_MAIN);
            // Hairline vertical seam only when sidebar is visible
            if sb_w > 0.5 {
                dl.rect(Rect::new(sb_w - 1.0, body_y, 1.0, body_h), BORDER_DIV);
            }
            // Hairline bottom seam under title bar
            dl.rect(Rect::new(screen.x, body_y - 1.0, screen.w, 1.0), BORDER_DIV);
            // Subtle outer borderless window frame
            dl.round_ring(screen, 0.0, 1.0, BORDER_SUBTLE);
        }

        // ---------- 1. Custom borderless title bar with exact-rect controls ----------
        let toggle_rect = Rect::new(screen.x + 8.0, screen.y + 5.0, 28.0, 28.0);
        let close_rect = Rect::new(
            screen.x + screen.w - WIN_BTN_W,
            screen.y,
            WIN_BTN_W,
            HEADER_HEIGHT,
        );
        let max_rect = Rect::new(
            screen.x + screen.w - WIN_BTN_W * 2.0,
            screen.y,
            WIN_BTN_W,
            HEADER_HEIGHT,
        );
        let min_rect = Rect::new(
            screen.x + screen.w - WIN_BTN_W * 3.0,
            screen.y,
            WIN_BTN_W,
            HEADER_HEIGHT,
        );
        let drag_rect = Rect::new(
            screen.x + 120.0,
            screen.y,
            (screen.w - 120.0 - WIN_BTN_W * 3.0 - 24.0).max(0.0),
            HEADER_HEIGHT,
        );

        let toggle_hit = hit_rect(ui, toggle_rect);
        let min_hit = hit_rect(ui, min_rect);
        let max_hit = hit_rect(ui, max_rect);
        let close_hit = hit_rect(ui, close_rect);
        let drag_hit = hit_rect(ui, drag_rect);

        if toggle_hit.hovered || min_hit.hovered || max_hit.hovered || close_hit.hovered {
            pointer_cursor = true;
        }

        let toggle_hov = self.anim_hover("hdr_toggle", toggle_hit.hovered, dt, &mut animating);
        let min_hov = self.anim_hover("win_min", min_hit.hovered, dt, &mut animating);
        let max_hov = self.anim_hover("win_max", max_hit.hovered, dt, &mut animating);
        let close_hov = self.anim_hover("win_close", close_hit.hovered, dt, &mut animating);

        {
            let dl = ui.draw_list_mut();
            if toggle_hov > 0.005 {
                dl.round_rect(toggle_rect, 6.0, with_alpha(BG_HOVER, toggle_hov));
            }
            if min_hov > 0.005 {
                dl.rect(min_rect, with_alpha(BG_HOVER, min_hov));
            }
            if max_hov > 0.005 {
                dl.rect(max_rect, with_alpha(BG_HOVER, max_hov));
            }
            if close_hov > 0.005 {
                dl.rect(close_rect, with_alpha(COLOR_ERR, close_hov));
            }
        }
        // Official Lucide PanelLeft rendered via Dream's distance-field glyph atlas (single-pass min-distance, zero overlap)
        ui.icon_fit(
            toggle_rect,
            Icon::PanelLeft,
            18,
            lerp_color(FG_DIM, FG_TEXT, toggle_hov),
            IconFit::Grid,
        );
        ui.icon_fit(
            min_rect,
            Icon::Minus,
            13,
            lerp_color(FG_DIM, FG_TEXT, min_hov),
            IconFit::Grid,
        );
        ui.icon_fit(
            max_rect,
            Icon::Maximize,
            11,
            lerp_color(FG_DIM, FG_TEXT, max_hov),
            IconFit::Grid,
        );
        ui.icon_fit(
            close_rect,
            Icon::Close,
            13,
            lerp_color(FG_DIM, FG_TEXT, close_hov),
            IconFit::Grid,
        );

        // Title label positioned cleanly next to toggle button
        ui.layout_root(
            Rect::new(screen.x + 42.0, screen.y, 260.0, HEADER_HEIGHT),
            Style::row().fill().align(Align::Center).gap(8.0),
            |ui| {
                ui.add(
                    Text::new("Blackwall (Alpha)")
                        .role(TypeRole::Body)
                        .color(FG_DIM),
                );
                ui.add(
                    Text::new(concat!("v", env!("CARGO_PKG_VERSION")))
                        .role(TypeRole::Caption)
                        .color(FG_MUTED),
                );
            },
        );

        if toggle_hit.clicked {
            self.sidebar_open = !self.sidebar_open;
            let to_t = if self.sidebar_open { 1.0 } else { 0.0 };
            self.sidebar_anim = Some((Instant::now(), self.sidebar_t, to_t));
            animating = true;
        }
        if drag_hit.clicked {
            let _ = cx.window().drag_window();
        }
        if min_hit.clicked {
            cx.window().set_minimized(true);
        }
        if max_hit.clicked {
            self.window_maximized = !self.window_maximized;
            cx.window().set_maximized(self.window_maximized);
        }
        if close_hit.clicked {
            std::process::exit(0);
        }

        // ---------- 2. Clipped collapsible left sidebar (single source of truth) ----------
        if sb_w > 1.0 {
            let slide_x = screen.x + sb_w - SIDEBAR_WIDTH;
            let pad_x = 12.0;
            let inner_w = SIDEBAR_WIDTH - pad_x * 2.0;
            let mut cur_y = body_y + 12.0;

            let mut toggle_proj: Option<String> = None;
            let mut add_thread_proj: Option<String> = None;
            let mut open_ctx: Option<ContextMenu> = None;
            let mut select_thread: Option<(String, String)> = None;
            let right_clicked_pos =
                if !any_modal_blocking && ui.input().mouse_right_pressed && sb_w > 40.0 {
                    Some(ui.input().mouse)
                } else {
                    None
                };

            // Clip all sidebar drawing strictly inside `sb_rect` during open/close slide
            ui.draw_list_mut().push_clip(sb_rect);

            // ---------- 2a. Work / Chat segmented selector ----------
            let tab_target = if self.store.is_chat_mode() { 1.0 } else { 0.0 };
            let tab_diff = tab_target - self.sidebar_tab_t;
            if tab_diff.abs() > 0.002 {
                self.sidebar_tab_t += tab_diff * (1.0 - (-dt * 16.0).exp());
                animating = true;
            } else {
                self.sidebar_tab_t = tab_target;
            }
            let pill_h = 30.0;
            let pill_rect = Rect::new(slide_x + pad_x, cur_y, inner_w, pill_h);
            let tab_w = (inner_w - 4.0) * 0.5;
            let work_tab_rect =
                Rect::new(pill_rect.x + 2.0, pill_rect.y + 2.0, tab_w, pill_h - 4.0);
            let chat_tab_rect = Rect::new(
                pill_rect.x + 2.0 + tab_w,
                pill_rect.y + 2.0,
                tab_w,
                pill_h - 4.0,
            );
            let work_tab_hit = hit_rect(ui, work_tab_rect);
            let chat_tab_hit = hit_rect(ui, chat_tab_rect);
            if (work_tab_hit.hovered || chat_tab_hit.hovered) && sb_w > 40.0 {
                pointer_cursor = true;
            }
            let work_hov = self.anim_hover("sb_tab_work", work_tab_hit.hovered, dt, &mut animating);
            let chat_hov = self.anim_hover("sb_tab_chat", chat_tab_hit.hovered, dt, &mut animating);
            let thumb_x = pill_rect.x + 2.0 + tab_w * self.sidebar_tab_t;
            {
                let dl = ui.draw_list_mut();
                dl.round_rect(pill_rect, 8.0, Color::rgba(24, 24, 24, 255));
                dl.round_rect(
                    Rect::new(thumb_x, pill_rect.y + 2.0, tab_w, pill_h - 4.0),
                    6.0,
                    Color::rgba(42, 42, 42, 255),
                );
            }
            let work_fg = lerp_color(
                lerp_color(FG_MUTED, FG_DIM, work_hov),
                FG_TEXT,
                1.0 - self.sidebar_tab_t,
            );
            let chat_fg = lerp_color(
                lerp_color(FG_MUTED, FG_DIM, chat_hov),
                FG_TEXT,
                self.sidebar_tab_t,
            );
            ui.layout_root(
                work_tab_rect,
                Style::row()
                    .fill()
                    .justify(Justify::Center)
                    .align(Align::Center),
                |ui| {
                    ui.add(Text::new("Work").role(TypeRole::Caption).color(work_fg));
                },
            );
            ui.layout_root(
                chat_tab_rect,
                Style::row()
                    .fill()
                    .justify(Justify::Center)
                    .align(Align::Center),
                |ui| {
                    ui.add(Text::new("Chat").role(TypeRole::Caption).color(chat_fg));
                },
            );
            if work_tab_hit.clicked && sb_w > 40.0 && self.store.active_tab != SidebarTab::Work {
                self.store.active_tab = SidebarTab::Work;
                self.sync_selectors_from_active_thread();
                self.show_settings = false;
                animating = true;
                let _ = self.store.save();
            } else if chat_tab_hit.clicked
                && sb_w > 40.0
                && self.store.active_tab != SidebarTab::Chat
            {
                self.store.active_tab = SidebarTab::Chat;
                self.store.ensure_has_chat();
                self.sync_selectors_from_active_thread();
                self.show_settings = false;
                animating = true;
                let _ = self.store.save();
            }
            cur_y += pill_h + 10.0;

            let bottom_limit = screen.y + screen.h - 56.0;
            let carousel_top = cur_y;
            let carousel_rect = Rect::new(
                slide_x,
                carousel_top,
                SIDEBAR_WIDTH,
                (bottom_limit - carousel_top).max(0.0),
            );
            let work_visible = self.sidebar_tab_t < 0.999;
            let chat_visible = self.sidebar_tab_t > 0.001;
            let work_interactive = self.sidebar_tab_t < 0.3 && sb_w > 40.0;
            let chat_interactive = self.sidebar_tab_t > 0.7 && sb_w > 40.0;
            let work_slide_x = slide_x - SIDEBAR_WIDTH * self.sidebar_tab_t;
            let chat_slide_x = slide_x + SIDEBAR_WIDTH * (1.0 - self.sidebar_tab_t);
            let mut add_chat = false;

            ui.draw_list_mut().push_clip(carousel_rect);
            if work_visible {
                let slide_x = work_slide_x;
                let mut cur_y = carousel_top;
                let right_clicked_pos = if work_interactive {
                    right_clicked_pos
                } else {
                    None
                };

                // Projects header row
                let proj_hdr_rect = Rect::new(slide_x + pad_x, cur_y, inner_w, 26.0);
                let add_proj_rect =
                    Rect::new(proj_hdr_rect.x + inner_w - 25.0, cur_y + 2.0, 22.0, 22.0);
                let add_proj_hit = if work_interactive {
                    hit_rect(ui, add_proj_rect)
                } else {
                    HitState {
                        hovered: false,
                        clicked: false,
                    }
                };
                if add_proj_hit.hovered && sb_w > 40.0 {
                    pointer_cursor = true;
                }
                let add_proj_hov =
                    self.anim_hover("sb_add_proj", add_proj_hit.hovered, dt, &mut animating);
                {
                    let dl = ui.draw_list_mut();
                    if add_proj_hov > 0.005 {
                        dl.round_rect(add_proj_rect, 5.0, with_alpha(BG_HOVER, add_proj_hov));
                    }
                }
                ui.icon_fit(
                    add_proj_rect,
                    Icon::Plus,
                    14,
                    lerp_color(FG_MUTED, FG_TEXT, add_proj_hov),
                    IconFit::Grid,
                );
                ui.layout_root(
                    Rect::new(proj_hdr_rect.x + 4.0, cur_y, inner_w - 30.0, 26.0),
                    Style::row().fill().align(Align::Center),
                    |ui| {
                        ui.add(
                            Text::new("Projects")
                                .role(TypeRole::Caption)
                                .color(FG_MUTED),
                        );
                    },
                );
                if add_proj_hit.clicked
                    && sb_w > 40.0
                    && let Some(folder) = rfd::FileDialog::new().pick_folder()
                {
                    let path = folder.to_string_lossy().into_owned();
                    let name = folder
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.clone());
                    self.store.create_project(name, path);
                    if let Some(tid) = self.store.active_thread_id.clone() {
                        self.thr_appear.insert(tid, Instant::now());
                        animating = true;
                    }
                    // The automatically created first thread starts with the
                    // app's current pick, then owns it independently.
                    self.persist_thread_selection();
                    let _ = self.store.save();
                }
                cur_y += 30.0;

                // Collect project snapshot to avoid borrow conflicts with `anim_hover`
                let projects_snap: Vec<ProjectSnap> = self
                    .store
                    .projects
                    .iter()
                    .map(|p| {
                        let has_empty_new = p
                            .threads
                            .iter()
                            .any(|t| t.messages.is_empty() && t.title == "New thread");
                        let threads = p
                            .threads
                            .iter()
                            .map(|t| {
                                let active = self.store.active_thread_id.as_deref() == Some(&t.id);
                                (
                                    t.id.clone(),
                                    t.title.clone(),
                                    active,
                                    t.pinned,
                                    t.unread_finished,
                                )
                            })
                            .collect();
                        (
                            p.id.clone(),
                            p.name.clone(),
                            p.expanded,
                            p.pinned,
                            has_empty_new,
                            threads,
                        )
                    })
                    .collect();

                let bottom_limit = bottom_limit;
                for (pid, pname, expanded, p_pinned, has_empty_new, threads) in projects_snap {
                    if cur_y + 30.0 > bottom_limit {
                        break;
                    }
                    // Layout is sequential: a project row and its animated thread
                    // list reserve exactly the space the next project sees. The
                    // list height itself is eased below, so projects beneath move
                    // with the reveal instead of lagging through it and colliding
                    // with the fading rows.
                    let draw_py = cur_y;
                    let row_rect = Rect::new(slide_x + pad_x, draw_py, inner_w, 30.0);
                    let row_add_rect =
                        Rect::new(row_rect.x + inner_w - 22.0, draw_py + 4.0, 20.0, 22.0);
                    let row_hit = hit_rect(ui, row_rect);
                    let row_add_hit = hit_rect(ui, row_add_rect);
                    let row_hov = self.anim_hover(
                        &format!("proj_{pid}"),
                        row_hit.hovered,
                        dt,
                        &mut animating,
                    );
                    let row_main_rect =
                        Rect::new(row_rect.x, row_rect.y, inner_w - 26.0, row_rect.h);
                    let row_main_hit = hit_rect(ui, row_main_rect);
                    if (row_main_hit.hovered || (row_add_hit.hovered && !has_empty_new))
                        && sb_w > 40.0
                    {
                        pointer_cursor = true;
                    }
                    let plus_hov = self.anim_hover(
                        &format!("proj_plus_{pid}"),
                        row_add_hit.hovered && !has_empty_new,
                        dt,
                        &mut animating,
                    );
                    if let Some(rm) = right_clicked_pos
                        && rm.0 >= row_rect.x
                        && rm.0 <= row_rect.x + row_rect.w
                        && rm.1 >= row_rect.y
                        && rm.1 <= row_rect.y + row_rect.h
                    {
                        open_ctx = Some(ContextMenu {
                            pos: rm,
                            target: ContextTarget::Project {
                                id: pid.clone(),
                                name: pname.clone(),
                                pinned: p_pinned,
                            },
                        });
                    }

                    let (exp_p, exp_opening) = {
                        let entry = self.proj_expand_t.entry(pid.clone()).or_insert_with(|| {
                            let v = if expanded { 1.0 } else { 0.0 };
                            (expanded, now, v, v)
                        });
                        let cur_val = {
                            let dur = if entry.0 { 0.18 } else { 0.16 };
                            let p =
                                (now.duration_since(entry.1).as_secs_f32() / dur).clamp(0.0, 1.0);
                            let e = 1.0 - (1.0 - p).powi(3);
                            entry.2 + (entry.3 - entry.2) * e
                        };
                        if entry.0 != expanded {
                            *entry = (expanded, now, cur_val, if expanded { 1.0 } else { 0.0 });
                            animating = true;
                            (cur_val, expanded)
                        } else {
                            let dur = if entry.0 { 0.18 } else { 0.16 };
                            let p =
                                (now.duration_since(entry.1).as_secs_f32() / dur).clamp(0.0, 1.0);
                            if p < 1.0 {
                                animating = true;
                                (cur_val, entry.0)
                            } else {
                                (entry.3, entry.0)
                            }
                        }
                    };
                    {
                        let dl = ui.draw_list_mut();
                        if row_hov > 0.005 {
                            dl.round_rect(
                                row_rect,
                                7.0,
                                with_alpha(Color::rgba(28, 28, 28, 255), row_hov),
                            );
                        }
                        icons::draw_chevron(
                            dl,
                            (row_rect.x + 11.0, draw_py + 15.0),
                            14.0,
                            lerp_color(FG_MUTED, FG_DIM, row_hov),
                            exp_p,
                        );
                        if p_pinned && let Some(b) = self.brands.as_ref() {
                            b.draw_ui(
                                dl,
                                &b.pin_filled,
                                Rect::new(row_add_rect.x - 18.0, draw_py, 16.0, 30.0),
                                13.0,
                                Color::rgba(74, 222, 128, 255),
                            );
                        }
                    }
                    ui.icon_fit(
                        Rect::new(row_rect.x + 20.0, draw_py, 18.0, 30.0),
                        Icon::Folder,
                        16,
                        lerp_color(FG_DIM, FG_TEXT, row_hov),
                        IconFit::Grid,
                    );
                    ui.icon_fit(
                        row_add_rect,
                        Icon::Plus,
                        14,
                        if has_empty_new {
                            Color::rgba(72, 72, 72, 255)
                        } else {
                            lerp_color(FG_MUTED, FG_TEXT, plus_hov)
                        },
                        IconFit::Grid,
                    );
                    let pname_w = (inner_w - 68.0 - if p_pinned { 18.0 } else { 0.0 }).max(20.0);
                    ui.draw_list_mut().push_clip(Rect::new(
                        row_rect.x + 42.0,
                        draw_py,
                        pname_w,
                        30.0,
                    ));
                    ui.layout_root(
                        Rect::new(row_rect.x + 42.0, draw_py, pname_w, 30.0),
                        Style::row().fill().align(Align::Center),
                        |ui| {
                            ui.add(
                                Text::new(&pname)
                                    .role(TypeRole::Body)
                                    .color(lerp_color(FG_DIM, FG_TEXT, row_hov)),
                            );
                        },
                    );
                    ui.draw_list_mut().pop_clip();
                    if row_add_hit.clicked && sb_w > 40.0 {
                        add_thread_proj = Some(pid.clone());
                    } else if row_main_hit.clicked && sb_w > 40.0 {
                        toggle_proj = Some(pid.clone());
                    }
                    cur_y += 32.0;

                    if exp_p > 0.002 && !threads.is_empty() {
                        let full_list_h = threads.len() as f32 * 30.0;
                        let avail_h = (bottom_limit - cur_y).max(0.0);
                        let anim_h = (full_list_h * exp_p).min(avail_h);
                        let list_bottom = cur_y + anim_h;
                        // On close, fade rows out early so text disappears cleanly before the gap finishes collapsing.
                        // On open, fade rows in gently with no hard clip slicing through glyphs.
                        // Fade in across the same eased progress that opens the
                        // gap. Nothing reaches full opacity until the space below
                        // has opened for it. Closing fades rows out before the gap
                        // finishes collapsing, so text never gets sliced.
                        let base_alpha = if exp_opening {
                            exp_p.powf(1.25).clamp(0.0, 1.0)
                        } else {
                            ((exp_p - 0.45) / 0.55).clamp(0.0, 1.0)
                        };
                        let can_interact = expanded && exp_p > 0.7 && sb_w > 40.0;
                        if base_alpha > 0.01 {
                            let mut ty = cur_y;
                            for (ti, (tid, ttitle, is_active, t_pinned, t_unread)) in
                                threads.into_iter().enumerate()
                            {
                                // Never paint a row past the currently eased list
                                // height. Projects beneath start at `list_bottom`,
                                // so a row can only appear once the gap below has
                                // actually opened for its full glyph height.
                                if ty + 28.0 > list_bottom + 0.5 || ty + 24.0 > bottom_limit {
                                    break;
                                }
                                let row_a = if exp_opening {
                                    let delay = (ti as f32 * 0.06).min(0.24);
                                    ((base_alpha - delay) / (1.0 - delay).max(0.1)).clamp(0.0, 1.0)
                                } else {
                                    base_alpha
                                };
                                // Smooth appear animation for newly created threads
                                let appear_e = if let Some(&t0) = self.thr_appear.get(&tid) {
                                    let raw = (now.duration_since(t0).as_secs_f32() / 0.20)
                                        .clamp(0.0, 1.0);
                                    if raw < 1.0 {
                                        animating = true;
                                    }
                                    1.0 - (1.0 - raw).powi(3)
                                } else {
                                    1.0
                                };
                                let row_a = row_a * appear_e;
                                // While a folder is opening or closing, rows follow
                                // the exact eased list geometry so they cannot drift
                                // into the project below. Once stable, the smooth
                                // reorder position handles pin/delete/resort motion.
                                let draw_ty = if exp_p < 0.999 || !expanded {
                                    self.thr_y_anim.insert(tid.clone(), ty);
                                    ty
                                } else {
                                    let entry = self.thr_y_anim.entry(tid.clone()).or_insert(ty);
                                    let diff = ty - *entry;
                                    if diff.abs() > 0.3 {
                                        *entry += diff * (1.0 - (-dt * 18.0).exp());
                                        animating = true;
                                    } else {
                                        *entry = ty;
                                    }
                                    *entry
                                };
                                if row_a > 0.01 {
                                    let row_y = draw_ty + (1.0 - appear_e) * 4.0;
                                    let t_rect = Rect::new(slide_x + pad_x, row_y, inner_w, 28.0);
                                    let t_hit = if can_interact {
                                        hit_rect(ui, t_rect)
                                    } else {
                                        HitState {
                                            hovered: false,
                                            clicked: false,
                                        }
                                    };
                                    let t_hov = self.anim_hover(
                                        &format!("thr_{tid}"),
                                        t_hit.hovered,
                                        dt,
                                        &mut animating,
                                    );
                                    if t_hit.hovered && sb_w > 40.0 {
                                        pointer_cursor = true;
                                    }
                                    if can_interact
                                        && let Some(rm) = right_clicked_pos
                                        && rm.0 >= t_rect.x
                                        && rm.0 <= t_rect.x + t_rect.w
                                        && rm.1 >= t_rect.y
                                        && rm.1 <= t_rect.y + t_rect.h
                                    {
                                        open_ctx = Some(ContextMenu {
                                            pos: rm,
                                            target: ContextTarget::Thread {
                                                pid: pid.clone(),
                                                tid: tid.clone(),
                                                title: ttitle.clone(),
                                                pinned: t_pinned,
                                            },
                                        });
                                    }
                                    let is_streaming_here = self.is_thread_streaming(&pid, &tid);
                                    {
                                        let dl = ui.draw_list_mut();
                                        let bg = if is_active {
                                            lerp_color(BG_ACTIVE_ROW, BG_HOVER, t_hov)
                                        } else {
                                            with_alpha(Color::rgba(28, 28, 28, 255), t_hov)
                                        };
                                        if is_active || t_hov > 0.005 {
                                            dl.round_rect(t_rect, 7.0, with_alpha(bg, row_a));
                                        }
                                        if t_unread {
                                            dl.circle(
                                                (t_rect.x + t_rect.w - 10.0, row_y + 14.0),
                                                2.6,
                                                with_alpha(Color::rgba(255, 255, 255, 255), row_a),
                                                12,
                                            );
                                        }
                                        if t_pinned && let Some(b) = self.brands.as_ref() {
                                            b.draw_ui(
                                                dl,
                                                &b.pin_filled,
                                                Rect::new(t_rect.x + 8.0, row_y, 14.0, 28.0),
                                                12.5,
                                                with_alpha(Color::rgba(74, 222, 128, 255), row_a),
                                            );
                                        }
                                    }
                                    let text_left = if t_pinned { 26.0 } else { 14.0 };
                                    let label_w = (t_rect.w
                                        - text_left
                                        - 8.0
                                        - if t_unread { 14.0 } else { 0.0 })
                                    .max(20.0);
                                    let label_r = Rect::new(
                                        t_rect.x + text_left,
                                        t_rect.y,
                                        label_w,
                                        t_rect.h,
                                    );
                                    let base_label_color = if t_unread {
                                        Color::rgba(255, 255, 255, 255)
                                    } else if is_active {
                                        FG_TEXT
                                    } else {
                                        lerp_color(FG_DIM, FG_TEXT, t_hov)
                                    };
                                    ui.draw_list_mut().push_clip(label_r);
                                    if is_streaming_here {
                                        let body_st = ui.type_style(TypeRole::Body);
                                        ui.label(
                                            label_r,
                                            &ttitle,
                                            body_st
                                                .color(with_alpha(FG_MUTED, row_a))
                                                .vcenter(true),
                                        );
                                        // Smooth sweeping shimmer highlight across the working thread title
                                        let sweep_p =
                                            (self.pulse_phase * 0.28).rem_euclid(1.4) - 0.2;
                                        let band_w = 46.0;
                                        let band_x = label_r.x + sweep_p * (label_r.w + band_w)
                                            - band_w * 0.5;
                                        let shimmer_clip = Rect::new(
                                            band_x.max(label_r.x),
                                            label_r.y,
                                            ((band_x + band_w).min(label_r.x + label_r.w)
                                                - band_x.max(label_r.x))
                                            .max(0.0),
                                            label_r.h,
                                        );
                                        if shimmer_clip.w > 1.0 {
                                            ui.draw_list_mut().push_clip(shimmer_clip);
                                            ui.label(
                                                label_r,
                                                &ttitle,
                                                body_st
                                                    .color(with_alpha(FG_TEXT, row_a))
                                                    .vcenter(true),
                                            );
                                            ui.draw_list_mut().pop_clip();
                                        }
                                        animating = true;
                                    } else {
                                        ui.layout_root(
                                            label_r,
                                            Style::row().fill().align(Align::Center),
                                            |ui| {
                                                ui.add(
                                                    Text::new(&ttitle)
                                                        .role(TypeRole::Body)
                                                        .color(with_alpha(base_label_color, row_a)),
                                                );
                                            },
                                        );
                                    }
                                    ui.draw_list_mut().pop_clip();
                                    if t_hit.clicked && sb_w > 40.0 {
                                        select_thread = Some((pid.clone(), tid));
                                    }
                                }
                                ty += 30.0 * appear_e;
                            }
                        }
                        // Render exiting (recently deleted) threads fading smoothly out
                        for ex in &self.thr_exiting {
                            if ex.pid != pid {
                                continue;
                            }
                            let raw = (now.duration_since(ex.started).as_secs_f32() / 0.18)
                                .clamp(0.0, 1.0);
                            if raw >= 1.0 {
                                continue;
                            }
                            animating = true;
                            let ex_a = (1.0 - icons::ease_in_out_cubic(raw)) * base_alpha;
                            if ex_a <= 0.01
                                || ex.y + 24.0 > bottom_limit
                                || ex.y + 24.0 > list_bottom + 0.5
                            {
                                continue;
                            }
                            let row_y = ex.y - raw * 4.0;
                            let t_rect = Rect::new(slide_x + pad_x, row_y, inner_w, 28.0);
                            if ex.pinned {
                                let dl = ui.draw_list_mut();
                                if let Some(b) = self.brands.as_ref() {
                                    b.draw_ui(
                                        dl,
                                        &b.pin_filled,
                                        Rect::new(t_rect.x + 8.0, row_y, 14.0, 28.0),
                                        12.5,
                                        with_alpha(Color::rgba(74, 222, 128, 255), ex_a),
                                    );
                                }
                            }
                            let text_left = if ex.pinned { 26.0 } else { 14.0 };
                            let label_r = Rect::new(
                                t_rect.x + text_left,
                                t_rect.y,
                                (t_rect.w - text_left - 8.0).max(20.0),
                                t_rect.h,
                            );
                            ui.draw_list_mut().push_clip(label_r);
                            ui.layout_root(
                                label_r,
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(
                                        Text::new(&ex.title)
                                            .role(TypeRole::Body)
                                            .color(with_alpha(FG_DIM, ex_a)),
                                    );
                                },
                            );
                            ui.draw_list_mut().pop_clip();
                        }
                        cur_y += anim_h;
                    }
                }
            } // end work_visible carousel panel

            // ---------- 2b. Standalone Chat carousel panel ----------
            if chat_visible {
                let c_slide_x = chat_slide_x;
                let mut cy = carousel_top;
                let c_right_click = if chat_interactive {
                    right_clicked_pos
                } else {
                    None
                };
                let has_empty_chat = self
                    .store
                    .chats
                    .iter()
                    .any(|t| t.messages.is_empty() && t.title == "New chat");
                let chat_hdr_rect = Rect::new(c_slide_x + pad_x, cy, inner_w, 26.0);
                let add_chat_rect =
                    Rect::new(chat_hdr_rect.x + inner_w - 25.0, cy + 2.0, 22.0, 22.0);
                let add_chat_hit = if chat_interactive && !has_empty_chat {
                    hit_rect(ui, add_chat_rect)
                } else {
                    HitState {
                        hovered: false,
                        clicked: false,
                    }
                };
                if add_chat_hit.hovered {
                    pointer_cursor = true;
                }
                let add_chat_hov =
                    self.anim_hover("sb_add_chat", add_chat_hit.hovered, dt, &mut animating);
                {
                    let dl = ui.draw_list_mut();
                    if add_chat_hov > 0.005 {
                        dl.round_rect(add_chat_rect, 5.0, with_alpha(BG_HOVER, add_chat_hov));
                    }
                }
                ui.icon_fit(
                    add_chat_rect,
                    Icon::Plus,
                    14,
                    if has_empty_chat {
                        Color::rgba(72, 72, 72, 255)
                    } else {
                        lerp_color(FG_MUTED, FG_TEXT, add_chat_hov)
                    },
                    IconFit::Grid,
                );
                ui.layout_root(
                    Rect::new(chat_hdr_rect.x + 4.0, cy, inner_w - 30.0, 26.0),
                    Style::row().fill().align(Align::Center),
                    |ui| {
                        ui.add(Text::new("Chats").role(TypeRole::Caption).color(FG_MUTED));
                    },
                );
                if add_chat_hit.clicked {
                    add_chat = true;
                }
                cy += 30.0;

                let chats_snap: Vec<(String, String, bool, bool, bool)> = self
                    .store
                    .chats
                    .iter()
                    .map(|t| {
                        let active = self.store.active_chat_id.as_deref() == Some(&t.id);
                        (
                            t.id.clone(),
                            t.title.clone(),
                            active,
                            t.pinned,
                            t.unread_finished,
                        )
                    })
                    .collect();

                for (cid, ctitle, is_active, c_pinned, c_unread) in chats_snap {
                    if cy + 28.0 > bottom_limit {
                        break;
                    }
                    let appear_e = if let Some(&t0) = self.thr_appear.get(&cid) {
                        let raw = (now.duration_since(t0).as_secs_f32() / 0.20).clamp(0.0, 1.0);
                        if raw < 1.0 {
                            animating = true;
                        }
                        1.0 - (1.0 - raw).powi(3)
                    } else {
                        1.0
                    };
                    let entry = self.thr_y_anim.entry(cid.clone()).or_insert(cy);
                    let diff = cy - *entry;
                    let draw_cy = if diff.abs() > 0.3 {
                        *entry += diff * (1.0 - (-dt * 18.0).exp());
                        animating = true;
                        *entry
                    } else {
                        *entry = cy;
                        cy
                    };
                    let row_y = draw_cy + (1.0 - appear_e) * 4.0;
                    let c_rect = Rect::new(c_slide_x + pad_x, row_y, inner_w, 28.0);
                    let c_hit = if chat_interactive {
                        hit_rect(ui, c_rect)
                    } else {
                        HitState {
                            hovered: false,
                            clicked: false,
                        }
                    };
                    let c_hov =
                        self.anim_hover(&format!("chat_{cid}"), c_hit.hovered, dt, &mut animating);
                    if c_hit.hovered {
                        pointer_cursor = true;
                    }
                    if chat_interactive
                        && let Some(rm) = c_right_click
                        && rm.0 >= c_rect.x
                        && rm.0 <= c_rect.x + c_rect.w
                        && rm.1 >= c_rect.y
                        && rm.1 <= c_rect.y + c_rect.h
                    {
                        open_ctx = Some(ContextMenu {
                            pos: rm,
                            target: ContextTarget::Thread {
                                pid: CHAT_PROJECT_ID.to_string(),
                                tid: cid.clone(),
                                title: ctitle.clone(),
                                pinned: c_pinned,
                            },
                        });
                    }
                    let is_streaming_here = self.is_thread_streaming(CHAT_PROJECT_ID, &cid);
                    {
                        let dl = ui.draw_list_mut();
                        let bg = if is_active {
                            lerp_color(BG_ACTIVE_ROW, BG_HOVER, c_hov)
                        } else {
                            with_alpha(Color::rgba(28, 28, 28, 255), c_hov)
                        };
                        if is_active || c_hov > 0.005 {
                            dl.round_rect(c_rect, 7.0, with_alpha(bg, appear_e));
                        }
                        if c_unread {
                            dl.circle(
                                (c_rect.x + c_rect.w - 10.0, row_y + 14.0),
                                2.6,
                                with_alpha(Color::rgba(255, 255, 255, 255), appear_e),
                                12,
                            );
                        }
                        if c_pinned && let Some(b) = self.brands.as_ref() {
                            b.draw_ui(
                                dl,
                                &b.pin_filled,
                                Rect::new(c_rect.x + 8.0, row_y, 14.0, 28.0),
                                12.5,
                                with_alpha(Color::rgba(74, 222, 128, 255), appear_e),
                            );
                        }
                    }
                    let text_left = if c_pinned { 26.0 } else { 14.0 };
                    let label_w =
                        (c_rect.w - text_left - 8.0 - if c_unread { 14.0 } else { 0.0 }).max(20.0);
                    let label_r = Rect::new(c_rect.x + text_left, c_rect.y, label_w, c_rect.h);
                    let base_label_color = if c_unread {
                        Color::rgba(255, 255, 255, 255)
                    } else if is_active {
                        FG_TEXT
                    } else {
                        lerp_color(FG_DIM, FG_TEXT, c_hov)
                    };
                    ui.draw_list_mut().push_clip(label_r);
                    if is_streaming_here {
                        let body_st = ui.type_style(TypeRole::Body);
                        ui.label(
                            label_r,
                            &ctitle,
                            body_st.color(with_alpha(FG_MUTED, appear_e)).vcenter(true),
                        );
                        let sweep_p = (self.pulse_phase * 0.28).rem_euclid(1.4) - 0.2;
                        let band_w = 46.0;
                        let band_x = label_r.x + sweep_p * (label_r.w + band_w) - band_w * 0.5;
                        let shimmer_clip = Rect::new(
                            band_x.max(label_r.x),
                            label_r.y,
                            ((band_x + band_w).min(label_r.x + label_r.w) - band_x.max(label_r.x))
                                .max(0.0),
                            label_r.h,
                        );
                        if shimmer_clip.w > 1.0 {
                            ui.draw_list_mut().push_clip(shimmer_clip);
                            ui.label(
                                label_r,
                                &ctitle,
                                body_st.color(with_alpha(FG_TEXT, appear_e)).vcenter(true),
                            );
                            ui.draw_list_mut().pop_clip();
                        }
                        animating = true;
                    } else {
                        ui.layout_root(label_r, Style::row().fill().align(Align::Center), |ui| {
                            ui.add(
                                Text::new(&ctitle)
                                    .role(TypeRole::Body)
                                    .color(with_alpha(base_label_color, appear_e)),
                            );
                        });
                    }
                    ui.draw_list_mut().pop_clip();
                    if c_hit.clicked {
                        select_thread = Some((CHAT_PROJECT_ID.to_string(), cid));
                    }
                    cy += 30.0 * appear_e;
                }
            } // end chat_visible carousel panel
            ui.draw_list_mut().pop_clip();

            self.thr_appear
                .retain(|_, t0| now.duration_since(*t0).as_secs_f32() < 0.25);
            self.thr_exiting
                .retain(|ex| now.duration_since(ex.started).as_secs_f32() < 0.20);

            // Bottom Settings gateway
            let set_rect = Rect::new(slide_x + pad_x, screen.y + screen.h - 46.0, inner_w, 34.0);
            let set_hit = hit_rect(ui, set_rect);
            if set_hit.hovered && sb_w > 40.0 {
                pointer_cursor = true;
            }
            let set_hov = self.anim_hover("sb_settings", set_hit.hovered, dt, &mut animating);
            {
                let dl = ui.draw_list_mut();
                let idle_bg = with_alpha(Color::rgba(28, 28, 28, 255), set_hov);
                let active_bg = lerp_color(BG_ACTIVE_ROW, BG_HOVER, set_hov);
                let bg = lerp_color(idle_bg, active_bg, self.settings_t);
                if self.settings_t > 0.005 || set_hov > 0.005 {
                    dl.round_rect(set_rect, 8.0, bg);
                }
            }
            let set_icon_fg = lerp_color(
                lerp_color(FG_DIM, FG_TEXT, set_hov),
                FG_TEXT,
                self.settings_t,
            );
            ui.icon_fit(
                Rect::new(set_rect.x + 6.0, set_rect.y, 24.0, set_rect.h),
                Icon::Settings,
                16,
                set_icon_fg,
                IconFit::Grid,
            );
            let set_fg = lerp_color(
                lerp_color(FG_DIM, FG_TEXT, set_hov),
                FG_TEXT,
                self.settings_t,
            );
            ui.layout_root(
                Rect::new(set_rect.x + 34.0, set_rect.y, set_rect.w - 42.0, set_rect.h),
                Style::row().fill().align(Align::Center),
                |ui| {
                    ui.add(Text::new("Settings").role(TypeRole::Body).color(set_fg));
                },
            );
            if set_hit.clicked && sb_w > 40.0 && !self.show_settings {
                self.show_settings = true;
                self.model_menu_open = false;
                self.reasoning_menu_open = false;
            }

            ui.draw_list_mut().pop_clip();

            if let Some(pid) = toggle_proj
                && let Some(p) = self.store.projects.iter_mut().find(|p| p.id == pid)
            {
                p.expanded = !p.expanded;
            }
            if let Some(pid) = add_thread_proj {
                let before: HashSet<String> = self
                    .store
                    .projects
                    .iter()
                    .find(|p| p.id == pid)
                    .map(|p| p.threads.iter().map(|t| t.id.clone()).collect())
                    .unwrap_or_default();
                if let Some(new_tid) = self.store.create_thread(&pid, "New thread".into())
                    && !before.contains(&new_tid)
                {
                    self.thr_appear.insert(new_tid, Instant::now());
                    animating = true;
                }
                // Initialize the new thread from the currently visible pick,
                // instead of leaving it coupled to every other thread's later
                // selector changes.
                self.persist_thread_selection();
                self.show_settings = false;
                let _ = self.store.save();
            }
            if add_chat {
                let before: HashSet<String> =
                    self.store.chats.iter().map(|c| c.id.clone()).collect();
                let new_cid = self.store.create_chat("New chat".into());
                if !before.contains(&new_cid) {
                    self.thr_appear.insert(new_cid, Instant::now());
                    animating = true;
                }
                self.persist_thread_selection();
                self.show_settings = false;
                let _ = self.store.save();
            }
            if let Some(cm) = open_ctx {
                self.context_menu = Some(cm);
                animating = true;
            }
            if let Some((pid, tid)) = select_thread {
                let cleared = self.store.clear_unread(&pid, &tid);
                if pid == CHAT_PROJECT_ID {
                    self.store.active_chat_id = Some(tid);
                } else {
                    self.store.active_project_id = Some(pid);
                    self.store.active_thread_id = Some(tid);
                }
                self.sync_selectors_from_active_thread();
                self.show_settings = false;
                if cleared {
                    let _ = self.store.save();
                }
            }
        }

        // ---------- 3. Main pane (centered reading column + seamless composer) ----------
        let col_w = (main_w - 64.0).clamp(320.0, 760.0);
        let col_x = (main_rect.x + (main_w - col_w) * 0.5).round();
        let text_pad_x = 18.0;
        let text_w = (col_w - text_pad_x * 2.0).max(80.0);
        let body_st_composer = ui.type_style(TypeRole::Body);
        let composer_line_h = ui
            .wrapped_line_advance(
                body_st_composer.font,
                body_st_composer.size,
                body_st_composer.line_height,
            )
            .max(18.0);
        // Allow 1 base line + up to 3 newlines (4 lines total) before capping & scrolling.
        let min_input_h = composer_line_h.max(22.0);
        let max_input_h = composer_line_h * 4.0;
        let measured_composer_h = if self.composer_text.is_empty() {
            composer_line_h
        } else {
            ui.measure_wrapped(
                &self.composer_text,
                body_st_composer.font,
                body_st_composer.size,
                text_w,
                body_st_composer.line_height,
            )
            .1
        };
        let target_input_h = measured_composer_h.clamp(min_input_h, max_input_h).ceil();
        if self.composer_input_h <= 0.0 {
            self.composer_input_h = target_input_h;
        } else {
            let diff = target_input_h - self.composer_input_h;
            if diff.abs() > 0.25 {
                let k = 1.0 - (-dt * 18.0).exp();
                self.composer_input_h += diff * k;
                animating = true;
            } else {
                self.composer_input_h = target_input_h;
            }
        }
        let input_h = if (self.composer_input_h - target_input_h).abs() < 0.05 {
            self.composer_input_h.round()
        } else {
            self.composer_input_h
        };
        let target_att_h = if self.attachments.is_empty() {
            0.0
        } else {
            68.0
        };
        let att_diff = target_att_h - self.att_strip_h;
        if att_diff.abs() > 0.25 {
            self.att_strip_h += att_diff * (1.0 - (-dt * 18.0).exp());
            animating = true;
        } else {
            self.att_strip_h = target_att_h;
        }
        let att_h = if (self.att_strip_h - target_att_h).abs() < 0.05 {
            self.att_strip_h.round()
        } else {
            self.att_strip_h
        };
        let composer_h = 14.0 + att_h + input_h + 10.0 + 42.0;
        let composer_y = main_rect.y + main_rect.h - composer_h - 16.0;
        let composer_rect = Rect::new(col_x, composer_y, col_w, composer_h);

        {
            let msg_rect = Rect::new(col_x, main_rect.y, col_w, main_rect.h.max(80.0));
            let modal_blocking = modal_layer_active(self.show_settings, self.settings_t)
                || modal_layer_active(self.show_add_provider, self.add_prov_t)
                || modal_layer_active(self.confirm_delete.is_some(), self.confirm_delete_t)
                || modal_layer_active(self.preview_media.is_some(), self.preview_media_t)
                || modal_layer_active(self.context_menu.is_some(), self.context_menu_t)
                || self.model_menu_open
                || self.reasoning_menu_open;
            let active_tid_opt = self.store.active_item_id().map(|s| s.to_string());
            let thread_changed = active_tid_opt != self.chat_scroll_thread;
            if thread_changed {
                self.chat_scroll_thread = active_tid_opt;
                self.chat_follow_bottom = true;
                self.chat_sb_alpha = 0.0;
                self.chat_sb_dragging = false;
                self.chat_autoscroll.stop();
                self.chat_content_h = 0.0;
            }
            let max_chat_scroll = (self.chat_content_h - msg_rect.h).max(0.0);
            if thread_changed {
                self.chat_scroll = max_chat_scroll;
                self.chat_scroll_target = max_chat_scroll;
            }

            // Mouse wheel scrolling anywhere inside the main chat pane above the composer
            let chat_scroll_area =
                Rect::new(main_rect.x, main_rect.y, main_rect.w, main_rect.h.max(80.0));
            let mmb_dy = self.chat_autoscroll.update(
                ui.input(),
                chat_scroll_area,
                !modal_blocking && max_chat_scroll > 1.0,
            );
            if self.chat_autoscroll.is_active() {
                animating = true;
                if mmb_dy.abs() > 0.001 {
                    self.chat_scroll_target =
                        (self.chat_scroll_target + mmb_dy).clamp(0.0, max_chat_scroll);
                    self.chat_scroll = (self.chat_scroll + mmb_dy).clamp(0.0, max_chat_scroll);
                    if mmb_dy < 0.0 {
                        self.chat_follow_bottom = false;
                    } else if self.chat_scroll_target >= max_chat_scroll - 4.0 {
                        self.chat_follow_bottom = true;
                    }
                    self.chat_sb_last_scroll = Instant::now();
                }
            }

            if !modal_blocking && max_chat_scroll > 1.0 {
                let inp = ui.input().clone();
                let in_chat = inp.mouse.0 >= chat_scroll_area.x
                    && inp.mouse.0 <= chat_scroll_area.x + chat_scroll_area.w
                    && inp.mouse.1 >= chat_scroll_area.y
                    && inp.mouse.1 <= chat_scroll_area.y + chat_scroll_area.h;
                if in_chat {
                    // Dream's default line delta is 40px/notch; scale by 2.6 (~104px/notch) to match Windows/editors.
                    let notch_px = inp.wheel * 2.6;
                    let precise_px = inp.wheel_precise;
                    let total_delta = notch_px + precise_px;
                    if total_delta.abs() > 0.01 {
                        self.chat_scroll_target =
                            (self.chat_scroll_target - total_delta).clamp(0.0, max_chat_scroll);
                        if precise_px.abs() > 0.01 {
                            // Apply precision/trackpad deltas 1:1 with zero artificial lag.
                            self.chat_scroll =
                                (self.chat_scroll - precise_px).clamp(0.0, max_chat_scroll);
                        }
                        if total_delta > 0.0 {
                            self.chat_follow_bottom = false;
                        } else if self.chat_scroll_target >= max_chat_scroll - 4.0 {
                            self.chat_follow_bottom = true;
                        }
                        self.chat_sb_last_scroll = Instant::now();
                        animating = true;
                    }
                }
            }

            // Sleek single-color scrollbar drag handling
            let sb_track_x = main_rect.x + main_rect.w - 10.0;
            let sb_track_h = msg_rect.h;
            let sb_thumb_h = if self.chat_content_h > 1.0 {
                (sb_track_h * (msg_rect.h / self.chat_content_h)).clamp(28.0, sb_track_h)
            } else {
                sb_track_h
            };
            let sb_travel = (sb_track_h - sb_thumb_h).max(1.0);
            let sb_thumb_y = if max_chat_scroll > 0.5 {
                msg_rect.y + (self.chat_scroll / max_chat_scroll).clamp(0.0, 1.0) * sb_travel
            } else {
                msg_rect.y
            };
            let sb_hit_rect = Rect::new(sb_track_x - 8.0, msg_rect.y, 18.0, sb_track_h);
            let sb_hovered = {
                let m = ui.input().mouse;
                !modal_blocking
                    && max_chat_scroll > 1.0
                    && m.0 >= sb_hit_rect.x
                    && m.0 <= sb_hit_rect.x + sb_hit_rect.w
                    && m.1 >= sb_hit_rect.y
                    && m.1 <= sb_hit_rect.y + sb_hit_rect.h
            };
            if max_chat_scroll > 1.0 && !modal_blocking {
                let inp = ui.input().clone();
                if inp.mouse_pressed && sb_hovered {
                    self.chat_sb_dragging = true;
                    self.chat_sb_last_scroll = Instant::now();
                    if inp.mouse.1 >= sb_thumb_y && inp.mouse.1 <= sb_thumb_y + sb_thumb_h {
                        self.chat_sb_drag_offset = inp.mouse.1 - sb_thumb_y;
                    } else {
                        self.chat_sb_drag_offset = sb_thumb_h * 0.5;
                    }
                }
                if !inp.mouse_down {
                    self.chat_sb_dragging = false;
                }
                if self.chat_sb_dragging {
                    let ny =
                        (inp.mouse.1 - self.chat_sb_drag_offset - msg_rect.y).clamp(0.0, sb_travel);
                    let frac = ny / sb_travel;
                    self.chat_scroll_target = frac * max_chat_scroll;
                    self.chat_scroll = self.chat_scroll_target;
                    self.chat_follow_bottom = frac >= 0.99;
                    self.chat_sb_last_scroll = Instant::now();
                    pointer_cursor = true;
                    animating = true;
                } else if sb_hovered {
                    pointer_cursor = true;
                }
            } else {
                self.chat_sb_dragging = false;
            }

            if self.chat_follow_bottom {
                self.chat_scroll_target = max_chat_scroll;
            } else {
                self.chat_scroll_target = self.chat_scroll_target.clamp(0.0, max_chat_scroll);
            }
            let sc_diff = self.chat_scroll_target - self.chat_scroll;
            if sc_diff.abs() > 0.4 {
                self.chat_scroll += sc_diff * (1.0 - (-dt * 24.0).exp());
                animating = true;
            } else {
                self.chat_scroll = self.chat_scroll_target;
            }
            self.chat_scroll = self.chat_scroll.clamp(0.0, max_chat_scroll);

            let mut toggle_think: Option<usize> = None;
            let mut toggle_work: Option<usize> = None;
            let active_status = if self.active_turn().is_some() {
                self.active_status().to_string()
            } else {
                self.status_text.clone()
            };
            let pulse_a = 0.58 + 0.42 * self.pulse_phase.sin();
            let mut measured_total_h = 0.0f32;
            let mut selectable_lines: Vec<markdown::SelectableLine> = Vec::new();
            if let Some(tid_key) = self.store.active_thread().map(|t| t.id.clone()) {
                if self
                    .text_selection
                    .as_ref()
                    .is_some_and(|s| s.thread_id != tid_key)
                {
                    self.text_selection = None;
                }
                let thread_title = self
                    .store
                    .active_thread()
                    .map(|t| t.title.clone())
                    .unwrap_or_default();
                let is_chat_mode = self.store.is_chat_mode();
                let p_name = if is_chat_mode {
                    if thread_title.is_empty() {
                        "New chat".to_string()
                    } else {
                        thread_title
                    }
                } else {
                    self.store
                        .active_project_id
                        .as_deref()
                        .and_then(|pid| self.store.projects.iter().find(|p| p.id == pid))
                        .map(|p| p.name.clone())
                        .unwrap_or(thread_title)
                };
                let total = self
                    .store
                    .active_thread()
                    .map(|t| t.messages.len())
                    .unwrap_or(0);
                if total == 0 {
                    let visible_h = (composer_y - main_rect.y).max(80.0);
                    if is_chat_mode {
                        // Chat-specific welcoming empty state: a soft badge,
                        // a plain-language heading/subtitle, and suggestion
                        // chips that fill the composer (never auto-send).
                        let heading = "What can I help you with?";
                        let subtitle = "Ask anything, create something, or let me handle it on your computer. I'll remember what matters.";
                        let suggestions = ["Make an image", "Brainstorm with me", "Plan something"];
                        let h_st = ui.type_style(TypeRole::Title).size(24.0);
                        let sub_st = ui.type_style(TypeRole::Body).size(14.0);
                        let chip_st = ui.type_style(TypeRole::Caption).size(13.0);
                        let (head_w, head_h) = ui.measure(heading, h_st.font, h_st.size);
                        let head_w = head_w.ceil();
                        let head_h = head_h.ceil().max(h_st.size);
                        let sub_w = (col_w - 48.0).clamp(240.0, 460.0);
                        let (_, sub_h) = ui.measure_wrapped(
                            subtitle,
                            sub_st.font,
                            sub_st.size,
                            sub_w,
                            sub_st.line_height,
                        );
                        let sub_h = sub_h.ceil();
                        let chip_pad_x = 15.0;
                        let chip_h = 34.0;
                        let chip_gap = 8.0;
                        let chip_row_gap = 8.0;
                        let chip_ws: Vec<f32> = suggestions
                            .iter()
                            .map(|s| {
                                ui.measure(s, chip_st.font, chip_st.size).0.ceil()
                                    + chip_pad_x * 2.0
                            })
                            .collect();
                        let max_chip_w = (col_w - 32.0).clamp(240.0, 460.0);
                        // Flow chips into centered rows that fit the column.
                        let mut rows: Vec<Vec<usize>> = Vec::new();
                        let mut cur: Vec<usize> = Vec::new();
                        let mut cur_w = 0.0f32;
                        for (i, cw) in chip_ws.iter().enumerate() {
                            let add = if cur.is_empty() { *cw } else { *cw + chip_gap };
                            if !cur.is_empty() && cur_w + add > max_chip_w {
                                rows.push(std::mem::take(&mut cur));
                                cur_w = *cw;
                                cur.push(i);
                            } else {
                                cur_w += add;
                                cur.push(i);
                            }
                        }
                        if !cur.is_empty() {
                            rows.push(cur);
                        }
                        let chips_h = rows.len() as f32 * chip_h
                            + rows.len().saturating_sub(1) as f32 * chip_row_gap;
                        let badge_sz = 44.0;
                        let block_h = badge_sz + 16.0 + head_h + 10.0 + sub_h + 24.0 + chips_h;
                        let block_top = (main_rect.y + (visible_h - block_h) * 0.5)
                            .max(main_rect.y + 16.0)
                            .round();
                        let center_x = msg_rect.x + msg_rect.w * 0.5;
                        {
                            let dl = ui.draw_list_mut();
                            let bc = (center_x, block_top + badge_sz * 0.5);
                            dl.circle(bc, badge_sz * 0.5, Color::rgba(26, 26, 26, 255), 40);
                            dl.round_ring(
                                Rect::new(
                                    bc.0 - badge_sz * 0.5,
                                    bc.1 - badge_sz * 0.5,
                                    badge_sz,
                                    badge_sz,
                                ),
                                badge_sz * 0.5,
                                1.0,
                                BORDER_SUBTLE,
                            );
                            icons::draw_chat_bubble(dl, bc, 25.0, Color::rgba(196, 196, 196, 255));
                        }
                        let mut ly = block_top + badge_sz + 16.0;
                        let head_x = (center_x - head_w * 0.5).round();
                        ui.label(
                            Rect::new(head_x, ly, head_w + 4.0, head_h),
                            heading,
                            h_st.color(FG_TEXT).vcenter(true),
                        );
                        ly += head_h + 10.0;
                        let sub_x = (center_x - sub_w * 0.5).round();
                        ui.label_wrapped(
                            Rect::new(sub_x, ly, sub_w, sub_h + 1.0),
                            subtitle,
                            sub_st
                                .color(Color::rgba(150, 150, 150, 255))
                                .align(dream::ui::font::Align::Center)
                                .vcenter(false),
                        );
                        ly += sub_h + 24.0;
                        for row in &rows {
                            let row_w = row.iter().map(|i| chip_ws[*i]).sum::<f32>()
                                + chip_gap * row.len().saturating_sub(1) as f32;
                            let mut cx = (center_x - row_w * 0.5).round();
                            for &i in row {
                                let r = Rect::new(cx, ly, chip_ws[i], chip_h);
                                let mut hit = hit_rect(ui, r);
                                if modal_blocking {
                                    hit.hovered = false;
                                    hit.clicked = false;
                                }
                                if hit.hovered {
                                    pointer_cursor = true;
                                }
                                let hov = self.anim_hover(
                                    &format!("chat_sugg_{i}"),
                                    hit.hovered,
                                    dt,
                                    &mut animating,
                                );
                                let fill = lerp_color(
                                    Color::rgba(25, 25, 25, 255),
                                    Color::rgba(36, 36, 36, 255),
                                    hov,
                                );
                                let ring =
                                    lerp_color(BORDER_SUBTLE, Color::rgba(84, 84, 84, 255), hov);
                                {
                                    let dl = ui.draw_list_mut();
                                    dl.round_rect(r, chip_h * 0.5, fill);
                                    dl.round_ring(r, chip_h * 0.5, 1.0, ring);
                                }
                                ui.label(
                                    Rect::new(r.x + chip_pad_x, r.y, r.w - chip_pad_x * 2.0, r.h),
                                    suggestions[i],
                                    chip_st
                                        .color(lerp_color(
                                            Color::rgba(188, 188, 188, 255),
                                            FG_TEXT,
                                            hov,
                                        ))
                                        .vcenter(true)
                                        .align(dream::ui::font::Align::Center),
                                );
                                if hit.clicked {
                                    self.composer_text = suggestions[i].to_string();
                                    self.composer_cursor = self.composer_text.len();
                                    self.composer_anchor = self.composer_cursor;
                                    self.composer_focused = true;
                                    self.main_pane_focused = false;
                                    self.composer_selecting = false;
                                    self.composer_desired_x = None;
                                    animating = true;
                                }
                                cx += chip_ws[i] + chip_gap;
                            }
                            ly += chip_h + chip_row_gap;
                        }
                    } else {
                        let h_st = ui.type_style(TypeRole::Title).size(22.0);
                        let tw = ui.measure(&p_name, h_st.font, h_st.size).0.ceil();
                        let icon_sz = 34.0;
                        let gap = 10.0;
                        let row_h = 36.0;
                        let row_w = icon_sz + gap + tw;
                        let row_x = (msg_rect.x + (msg_rect.w - row_w) * 0.5).round();
                        let row_y = (main_rect.y + visible_h * 0.5 - row_h * 0.5).round();
                        let empty_c = Color::rgba(116, 116, 116, 255);
                        ui.icon_fit(
                            Rect::new(row_x, row_y, icon_sz, row_h),
                            Icon::Folder,
                            32,
                            empty_c,
                            IconFit::Grid,
                        );
                        ui.label(
                            Rect::new(row_x + icon_sz + gap, row_y, tw + 4.0, row_h),
                            &p_name,
                            h_st.color(empty_c).vcenter(true),
                        );
                    }
                }
                // Move the active thread's messages out for the duration of
                // the frame instead of deep-cloning every string on every
                // frame. They are restored unconditionally before leaving
                // this block, so streaming updates and persistence still see
                // the exact same Vec.
                let msgs = self
                    .store
                    .active_thread_mut()
                    .map(|t| std::mem::take(&mut t.messages))
                    .unwrap_or_default();
                let last_thinking_mi = msgs
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, m)| m.role != "user" && m.role != "error" && !m.reasoning.is_empty())
                    .map(|(mi, _)| mi);
                let last_working_mi = msgs
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, m)| {
                        m.role != "user" && m.role != "error" && !m.tool_events.is_empty()
                    })
                    .map(|(mi, _)| mi);
                let step_expand = |map: &mut HashMap<usize, (bool, Instant, f32, f32)>,
                                   key: usize,
                                   expanded: bool,
                                   now: Instant,
                                   animating: &mut bool|
                 -> f32 {
                    let entry = map.entry(key).or_insert_with(|| {
                        let v = if expanded { 1.0 } else { 0.0 };
                        (expanded, now, v, v)
                    });
                    let dur = if entry.0 { 0.22 } else { 0.18 };
                    let p = (now.duration_since(entry.1).as_secs_f32() / dur).clamp(0.0, 1.0);
                    let e = if entry.0 {
                        1.0 - (1.0 - p).powi(3)
                    } else {
                        icons::ease_in_out_cubic(p)
                    };
                    let cur_val = entry.2 + (entry.3 - entry.2) * e;
                    if entry.0 != expanded {
                        *entry = (expanded, now, cur_val, if expanded { 1.0 } else { 0.0 });
                        *animating = true;
                        cur_val
                    } else if p < 1.0 {
                        *animating = true;
                        cur_val
                    } else {
                        entry.3
                    }
                };
                let start_y = msg_rect.y + 16.0 - self.chat_scroll;
                let mut my = start_y;
                ui.draw_list_mut().push_clip(msg_rect);
                for (mi, m) in msgs.iter().enumerate() {
                    let is_last = mi + 1 == total;
                    if m.role == "user" {
                        let appear_key = format!("{tid_key}:{mi}");
                        let a_e = if let Some(&t0) = self.msg_appear.get(&appear_key) {
                            let raw = (t0.elapsed().as_secs_f32() / 0.22).clamp(0.0, 1.0);
                            if raw < 1.0 {
                                animating = true;
                            }
                            1.0 - (1.0 - raw).powi(3)
                        } else {
                            1.0
                        };
                        let y_off = (1.0 - a_e) * 10.0;
                        let body_st = ui.type_style(TypeRole::Body);
                        let text = m.content.trim();
                        let has_text = !text.is_empty();
                        let pad_x = 14.0;
                        let pad_y = 10.0;
                        let max_inner_w = (col_w * 0.78 - pad_x * 2.0).max(80.0);
                        let line_adv = ui
                            .wrapped_line_advance(body_st.font, body_st.size, body_st.line_height)
                            .max(1.0);
                        let mut bubble_h = 0.0f32;
                        if has_text {
                            let mut user_lines = markdown::plain_text_lines(
                                ui,
                                text,
                                body_st.font,
                                body_st.size,
                                body_st.line_height,
                                max_inner_w,
                                0.0,
                                0.0,
                            );
                            let inner_w =
                                user_lines.iter().map(|l| l.w).fold(1.0f32, f32::max).ceil();
                            let line_count = user_lines.len().max(1) as f32;
                            let mh = line_count * line_adv;
                            let optical_h = (line_count - 1.0) * line_adv + body_st.size;
                            let bw = (inner_w + pad_x * 2.0).round();
                            bubble_h = (optical_h + pad_y * 2.0).round();
                            let br =
                                Rect::new((col_x + col_w - bw).round(), my + y_off, bw, bubble_h);
                            let ox = br.x + pad_x;
                            let oy = br.y + (bubble_h - mh) * 0.5;
                            for line in &mut user_lines {
                                line.x += ox;
                                line.y += oy;
                                for c in &mut line.chunks {
                                    c.x += ox;
                                }
                            }
                            if br.y + br.h >= msg_rect.y - 24.0
                                && br.y <= msg_rect.y + msg_rect.h + 24.0
                            {
                                {
                                    let dl = ui.draw_list_mut();
                                    dl.round_rect(br, 12.0, with_alpha(BG_USER_MSG, a_e));
                                }
                                markdown::draw_selectable_lines(
                                    ui,
                                    &user_lines,
                                    FG_TEXT,
                                    a_e,
                                    msg_rect.y - 24.0,
                                    msg_rect.y + msg_rect.h + 24.0,
                                );
                            }
                            selectable_lines.extend(user_lines);
                        }
                        if m.attachments.is_empty() {
                            my += bubble_h + 14.0;
                        } else {
                            // User uploads appear below their bubble, aligned
                            // right. They are drawn as separate cards/media so
                            // the selectable text geometry above stays exact.
                            let base = my + bubble_h + if has_text { 8.0 } else { 0.0 };
                            let max_w = ((col_w * 0.72).min(320.0)).max(160.0);
                            let gpu_ctx = cx.renderer().context();
                            let mut ay = base;
                            for (ai, path) in m.attachments.iter().enumerate() {
                                if ai > 0 {
                                    ay += 8.0;
                                }
                                let att_key = format!("uatt_{tid_key}_{mi}_{ai}");
                                let consumed = self.draw_inline_attachment(
                                    ui,
                                    gpu_ctx,
                                    path,
                                    None,
                                    col_x + col_w,
                                    ay + y_off,
                                    max_w,
                                    260.0,
                                    true,
                                    a_e,
                                    &att_key,
                                    msg_rect.y - 24.0,
                                    msg_rect.y + msg_rect.h + 24.0,
                                    dt,
                                    &mut animating,
                                    &mut pointer_cursor,
                                );
                                ay += consumed;
                            }
                            my = ay + 14.0;
                        }
                    } else if m.role == "error" {
                        let err_r = Rect::new(col_x, my, col_w, 24.0);
                        ui.layout_root(err_r, Style::row().fill().align(Align::Center), |ui| {
                            ui.add(
                                Text::new(&m.content)
                                    .role(TypeRole::Caption)
                                    .color(COLOR_ERR_TEXT),
                            );
                        });
                        my += 30.0;
                    } else {
                        // Assistant turn: collapsible Thinking block (collapsed by default)
                        // Once a response finishes, only the most recent Thinking block remains.
                        let show_thinking = !m.reasoning.is_empty()
                            && ((is_last && streaming) || Some(mi) == last_thinking_mi);
                        if show_thinking {
                            let expanded = self.expanded_thinking.contains(&mi);
                            let is_thinking = is_last && streaming && m.content.is_empty();
                            let label = if is_thinking {
                                "Thinking…"
                            } else {
                                "Thought"
                            };
                            let body_px = ui.theme().tokens.type_style(TypeRole::Body).size;
                            let lbl_w = ui.measure(label, FontId(0), body_px).0.ceil();
                            let hdr_w = 26.0 + lbl_w + 26.0;
                            let natural_hdr_y = my;
                            let cleaned = Self::strip_thinking_header(&m.reasoning).trim();
                            let th_t = step_expand(
                                &mut self.think_expand_t,
                                mi,
                                expanded,
                                now,
                                &mut animating,
                            );
                            let mut body_bottom_y = natural_hdr_y + 26.0;
                            if th_t > 0.004 {
                                let body_y = natural_hdr_y + 26.0 + 6.0 * th_t;
                                let cap_st = ui.type_style(TypeRole::Caption);
                                let pad = 10.0;
                                let inner_w = (col_w - pad * 2.0).max(80.0);
                                let measured_h = ui
                                    .measure_wrapped(
                                        cleaned,
                                        cap_st.font,
                                        cap_st.size,
                                        inner_w,
                                        cap_st.line_height,
                                    )
                                    .1
                                    .ceil();
                                let full_bh = (measured_h + pad * 2.0).max(36.0);
                                let cur_bh = (full_bh * th_t).max(1.0);
                                let slide_y = (1.0 - th_t) * 6.0;
                                let br = Rect::new(col_x, body_y, col_w, cur_bh);
                                body_bottom_y = body_y + cur_bh;
                                if br.y + br.h >= msg_rect.y - 24.0
                                    && br.y <= msg_rect.y + msg_rect.h + 24.0
                                {
                                    {
                                        let dl = ui.draw_list_mut();
                                        dl.round_rect(
                                            br,
                                            8.0,
                                            with_alpha(Color::rgba(22, 22, 22, 255), th_t),
                                        );
                                        dl.push_clip(br);
                                    }
                                    ui.label_wrapped(
                                        Rect::new(
                                            br.x + pad,
                                            br.y + pad - slide_y,
                                            inner_w + 1.0,
                                            measured_h,
                                        ),
                                        cleaned,
                                        cap_st.color(with_alpha(FG_MUTED, th_t)).vcenter(false),
                                    );
                                    ui.draw_list_mut().pop_clip();
                                }
                                my = body_bottom_y + 8.0 + 4.0 * th_t;
                            } else if is_thinking && !cleaned.is_empty() {
                                // Subtle animated few-word preview beneath header while actively thinking
                                let prev_y = natural_hdr_y + 26.0;
                                let tail_words = activity_tail_preview(cleaned);
                                let cap_st = ui.type_style(TypeRole::Caption);
                                let prev_r =
                                    Rect::new(col_x + 26.0, prev_y, (col_w - 26.0).max(80.0), 18.0);
                                let prev_hit = hit_rect(ui, prev_r);
                                if prev_hit.hovered {
                                    pointer_cursor = true;
                                }
                                if prev_hit.clicked {
                                    toggle_think = Some(mi);
                                }
                                let prev_alpha = (0.42 + 0.30 * pulse_a).clamp(0.0, 1.0);
                                ui.label(
                                    prev_r,
                                    &tail_words,
                                    cap_st.color(with_alpha(FG_MUTED, prev_alpha)).vcenter(true),
                                );
                                animating = true;
                                my = prev_y + 24.0;
                            } else {
                                my = natural_hdr_y + 34.0;
                            }

                            // Sticky header: stays pinned at top of viewport while an expanded block covers it.
                            let is_sticky = th_t > 0.01
                                && natural_hdr_y < msg_rect.y
                                && body_bottom_y > msg_rect.y + 8.0;
                            let hdr_y = if is_sticky {
                                msg_rect.y.min(body_bottom_y - 26.0)
                            } else {
                                natural_hdr_y
                            };
                            if is_sticky
                                || (hdr_y + 26.0 >= msg_rect.y && hdr_y <= msg_rect.y + msg_rect.h)
                            {
                                let hdr_r = Rect::new(col_x, hdr_y, hdr_w, 26.0);
                                let hit = hit_rect(ui, hdr_r);
                                if hit.hovered {
                                    pointer_cursor = true;
                                }
                                let hov = self.anim_hover(
                                    &format!("th_{mi}"),
                                    hit.hovered,
                                    dt,
                                    &mut animating,
                                );
                                let fg = if is_thinking {
                                    with_alpha(FG_DIM, pulse_a)
                                } else {
                                    lerp_color(FG_MUTED, FG_TEXT, hov)
                                };
                                if hit.clicked {
                                    toggle_think = Some(mi);
                                }
                                {
                                    let dl = ui.draw_list_mut();
                                    if is_sticky {
                                        dl.rect(
                                            Rect::new(
                                                col_x - 2.0,
                                                msg_rect.y,
                                                col_w + 4.0,
                                                (hdr_y - msg_rect.y + 30.0).max(0.0),
                                            ),
                                            BG_MAIN,
                                        );
                                    }
                                    if hov > 0.005 {
                                        dl.round_rect(hdr_r, 6.0, with_alpha(BG_HOVER, hov));
                                    }
                                    if let Some(b) = self.brands.as_ref() {
                                        b.draw_ui(
                                            dl,
                                            &b.brain,
                                            Rect::new(hdr_r.x + 4.0, hdr_r.y, 18.0, hdr_r.h),
                                            14.0,
                                            fg,
                                        );
                                    }
                                    icons::draw_chevron(
                                        dl,
                                        (hdr_r.x + hdr_r.w - 13.0, hdr_r.y + hdr_r.h * 0.5),
                                        13.0,
                                        fg,
                                        th_t,
                                    );
                                }
                                ui.layout_root(
                                    Rect::new(hdr_r.x + 26.0, hdr_r.y, lbl_w + 4.0, hdr_r.h),
                                    Style::row().fill().align(Align::Center),
                                    |ui| {
                                        ui.add(Text::new(label).role(TypeRole::Body).color(fg));
                                    },
                                );
                            }
                        }

                        // Collapsible Working / Worked block for tool history.
                        // Mirrors the Thinking block: latest finished block stays,
                        // wrapped text is measured at its natural height (newlines
                        // and long lines included), expansion is animated and the
                        // header stays sticky while scrolling through its body.
                        let show_working = !m.tool_events.is_empty()
                            && ((is_last && streaming) || Some(mi) == last_working_mi);
                        if show_working {
                            let expanded = self.expanded_working.contains(&mi);
                            let is_working = is_last && streaming && m.content.is_empty();
                            // Chat reads like a conversation ("Handled"); Work
                            // keeps its established "Worked" label.
                            let label = if is_working {
                                "Working…"
                            } else if is_chat_mode {
                                "Handled"
                            } else {
                                "Worked"
                            };
                            let body_px = ui.theme().tokens.type_style(TypeRole::Body).size;
                            let lbl_w = ui.measure(label, FontId(0), body_px).0.ceil();
                            let hdr_w = 26.0 + lbl_w + 26.0;
                            let natural_hdr_y = my;
                            let cleaned = m.tool_events.join("\n");
                            let cleaned = cleaned.trim();
                            let wk_t = step_expand(
                                &mut self.work_expand_t,
                                mi,
                                expanded,
                                now,
                                &mut animating,
                            );
                            let mut body_bottom_y = natural_hdr_y + 26.0;
                            if wk_t > 0.004 {
                                let body_y = natural_hdr_y + 26.0 + 6.0 * wk_t;
                                let cap_st = ui.type_style(TypeRole::Caption);
                                let pad = 10.0;
                                let inner_w = (col_w - pad * 2.0).max(80.0);
                                let measured_h = ui
                                    .measure_wrapped(
                                        cleaned,
                                        cap_st.font,
                                        cap_st.size,
                                        inner_w,
                                        cap_st.line_height,
                                    )
                                    .1
                                    .ceil();
                                let full_bh = (measured_h + pad * 2.0).max(36.0);
                                let cur_bh = (full_bh * wk_t).max(1.0);
                                let slide_y = (1.0 - wk_t) * 6.0;
                                let br = Rect::new(col_x, body_y, col_w, cur_bh);
                                body_bottom_y = body_y + cur_bh;
                                if br.y + br.h >= msg_rect.y - 24.0
                                    && br.y <= msg_rect.y + msg_rect.h + 24.0
                                {
                                    {
                                        let dl = ui.draw_list_mut();
                                        dl.round_rect(
                                            br,
                                            8.0,
                                            with_alpha(Color::rgba(22, 22, 22, 255), wk_t),
                                        );
                                        dl.push_clip(br);
                                    }
                                    ui.label_wrapped(
                                        Rect::new(
                                            br.x + pad,
                                            br.y + pad - slide_y,
                                            inner_w + 1.0,
                                            measured_h,
                                        ),
                                        cleaned,
                                        cap_st.color(with_alpha(FG_MUTED, wk_t)).vcenter(false),
                                    );
                                    ui.draw_list_mut().pop_clip();
                                }
                                my = body_bottom_y + 8.0 + 4.0 * wk_t;
                            } else if is_working && !cleaned.is_empty() {
                                // Same subtle live preview as Thinking: the newest
                                // tool activity stays readable while collapsed.
                                let prev_y = natural_hdr_y + 26.0;
                                let tail_words = activity_tail_preview(cleaned);
                                let cap_st = ui.type_style(TypeRole::Caption);
                                let prev_r =
                                    Rect::new(col_x + 26.0, prev_y, (col_w - 26.0).max(80.0), 18.0);
                                let prev_hit = hit_rect(ui, prev_r);
                                if prev_hit.hovered {
                                    pointer_cursor = true;
                                }
                                if prev_hit.clicked {
                                    toggle_work = Some(mi);
                                }
                                let prev_alpha = (0.42 + 0.30 * pulse_a).clamp(0.0, 1.0);
                                ui.label(
                                    prev_r,
                                    &tail_words,
                                    cap_st.color(with_alpha(FG_MUTED, prev_alpha)).vcenter(true),
                                );
                                animating = true;
                                my = prev_y + 24.0;
                            } else {
                                my = natural_hdr_y + 34.0;
                            }

                            // Sticky header: stays pinned at top of viewport while
                            // an expanded Worked log extends above the fold.
                            let is_sticky = wk_t > 0.01
                                && natural_hdr_y < msg_rect.y
                                && body_bottom_y > msg_rect.y + 8.0;
                            let hdr_y = if is_sticky {
                                msg_rect.y.min(body_bottom_y - 26.0)
                            } else {
                                natural_hdr_y
                            };
                            if is_sticky
                                || (hdr_y + 26.0 >= msg_rect.y && hdr_y <= msg_rect.y + msg_rect.h)
                            {
                                let hdr_r = Rect::new(col_x, hdr_y, hdr_w, 26.0);
                                let hit = hit_rect(ui, hdr_r);
                                if hit.hovered {
                                    pointer_cursor = true;
                                }
                                let hov = self.anim_hover(
                                    &format!("wk_{mi}"),
                                    hit.hovered,
                                    dt,
                                    &mut animating,
                                );
                                let fg = if is_working {
                                    with_alpha(FG_DIM, pulse_a)
                                } else {
                                    lerp_color(FG_MUTED, FG_TEXT, hov)
                                };
                                if hit.clicked {
                                    toggle_work = Some(mi);
                                }
                                {
                                    let dl = ui.draw_list_mut();
                                    if is_sticky {
                                        dl.rect(
                                            Rect::new(
                                                col_x - 2.0,
                                                msg_rect.y,
                                                col_w + 4.0,
                                                (hdr_y - msg_rect.y + 30.0).max(0.0),
                                            ),
                                            BG_MAIN,
                                        );
                                    }
                                    if hov > 0.005 {
                                        dl.round_rect(hdr_r, 6.0, with_alpha(BG_HOVER, hov));
                                    }
                                    icons::draw_chevron(
                                        dl,
                                        (hdr_r.x + hdr_r.w - 13.0, hdr_r.y + hdr_r.h * 0.5),
                                        13.0,
                                        fg,
                                        wk_t,
                                    );
                                }
                                ui.icon_fit(
                                    Rect::new(hdr_r.x + 4.0, hdr_r.y, 18.0, hdr_r.h),
                                    Icon::Wrench,
                                    13,
                                    fg,
                                    IconFit::Grid,
                                );
                                ui.layout_root(
                                    Rect::new(hdr_r.x + 26.0, hdr_r.y, lbl_w + 4.0, hdr_r.h),
                                    Style::row().fill().align(Align::Center),
                                    |ui| {
                                        ui.add(Text::new(label).role(TypeRole::Body).color(fg));
                                    },
                                );
                            }
                        }

                        // Inline active status inside chat when starting / waiting (never beneath composer)
                        if is_last
                            && streaming
                            && m.reasoning.is_empty()
                            && m.content.is_empty()
                            && m.tool_events.is_empty()
                        {
                            let st_lbl = if active_status.is_empty() {
                                "Thinking…"
                            } else {
                                active_status.as_str()
                            };
                            let sr = Rect::new(col_x, my, col_w, 24.0);
                            {
                                let dl = ui.draw_list_mut();
                                if st_lbl.to_ascii_lowercase().contains("think") {
                                    if let Some(b) = self.brands.as_ref() {
                                        b.draw_ui(
                                            dl,
                                            &b.brain,
                                            Rect::new(sr.x, sr.y, 18.0, sr.h),
                                            14.0,
                                            with_alpha(FG_DIM, pulse_a),
                                        );
                                    }
                                } else {
                                    icons::draw_spinner(
                                        dl,
                                        (sr.x + 8.0, sr.y + sr.h * 0.5),
                                        6.0,
                                        FG_DIM,
                                        self.pulse_phase,
                                    );
                                }
                            }
                            ui.layout_root(
                                Rect::new(sr.x + 24.0, sr.y, sr.w - 24.0, sr.h),
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(
                                        Text::new(st_lbl)
                                            .role(TypeRole::Body)
                                            .color(with_alpha(FG_DIM, pulse_a)),
                                    );
                                },
                            );
                            my += 30.0;
                        }

                        // Pre-final working narration gracefully retracts once
                        // the real final reply has arrived: it fades while its
                        // height collapses, letting the final answer glide up.
                        let retract_key = format!("{tid_key}:{mi}");
                        if let Some(ghost) = self.retracting_interim.get(&retract_key).cloned() {
                            let raw = (now.duration_since(ghost.started).as_secs_f32() / 0.36)
                                .clamp(0.0, 1.0);
                            if raw >= 1.0 {
                                self.retracting_interim.remove(&retract_key);
                            } else {
                                animating = true;
                                let eased = icons::ease_in_out_cubic(raw);
                                let fade = (1.0 - eased).powf(1.15);
                                let mut ghost_cursor = false;
                                let ghost_h = markdown::render_markdown(
                                    ui,
                                    &ghost.text,
                                    col_x,
                                    my,
                                    col_w.max(80.0),
                                    0.0,
                                    FG_TEXT,
                                    FG_MUTED,
                                    BG_CODE,
                                    msg_rect.y - 24.0,
                                    msg_rect.y + msg_rect.h + 24.0,
                                    composer_rect.y,
                                    &mut ghost_cursor,
                                );
                                let shown_h = ghost_h * fade;
                                if shown_h > 0.4 {
                                    ui.draw_list_mut().push_clip(Rect::new(
                                        col_x - 2.0,
                                        my,
                                        col_w.max(80.0) + 4.0,
                                        shown_h,
                                    ));
                                    markdown::render_markdown(
                                        ui,
                                        &ghost.text,
                                        col_x,
                                        my,
                                        col_w.max(80.0),
                                        fade,
                                        FG_TEXT,
                                        FG_MUTED,
                                        BG_CODE,
                                        msg_rect.y - 24.0,
                                        msg_rect.y + msg_rect.h + 24.0,
                                        composer_rect.y,
                                        &mut ghost_cursor,
                                    );
                                    ui.draw_list_mut().pop_clip();
                                    my += shown_h;
                                }
                            }
                        }

                        // Assistant content blocks (full Markdown formatting, exact measured heights, smooth fade-in)
                        if !m.content.is_empty() {
                            let appear_key = format!("{tid_key}:{mi}");
                            let a_e = if let Some(&t0) = self.msg_appear.get(&appear_key) {
                                let raw = (t0.elapsed().as_secs_f32() / 0.24).clamp(0.0, 1.0);
                                if raw < 1.0 {
                                    animating = true;
                                }
                                1.0 - (1.0 - raw).powi(3)
                            } else {
                                1.0
                            };
                            let y_off = (1.0 - a_e) * 6.0;
                            let consumed = markdown::render_markdown_selectable(
                                ui,
                                &m.content,
                                col_x,
                                my + y_off,
                                col_w.max(80.0),
                                a_e,
                                FG_TEXT,
                                FG_MUTED,
                                BG_CODE,
                                msg_rect.y - 24.0,
                                msg_rect.y + msg_rect.h + 24.0,
                                composer_rect.y,
                                &mut pointer_cursor,
                                &mut selectable_lines,
                            );
                            my += consumed;
                        }

                        // Inline media / file cards the assistant shared into
                        // this turn (or legacy media on the assistant message).
                        // They follow the final text and participate in the
                        // measured conversation height so scrolling and
                        // follow-bottom stay exact.
                        let inline_items = assistant_inline_items(m);
                        if inline_items.is_empty() {
                            my += 12.0;
                        } else {
                            if !m.content.is_empty() {
                                my += 8.0;
                            }
                            let gpu_ctx = cx.renderer().context();
                            let max_w = col_w.min(420.0).max(80.0);
                            for (ai, (path, caption)) in inline_items.iter().enumerate() {
                                if ai > 0 {
                                    my += 8.0;
                                }
                                let att_key = format!("{tid_key}:{mi}:att:{ai}");
                                let att_a = if let Some(&t0) = self.msg_appear.get(&att_key) {
                                    let raw = (t0.elapsed().as_secs_f32() / 0.24).clamp(0.0, 1.0);
                                    if raw < 1.0 {
                                        animating = true;
                                    }
                                    1.0 - (1.0 - raw).powi(3)
                                } else {
                                    1.0
                                };
                                let y_off = (1.0 - att_a) * 8.0;
                                let consumed = self.draw_inline_attachment(
                                    ui,
                                    gpu_ctx,
                                    path,
                                    caption.as_deref(),
                                    col_x,
                                    my + y_off,
                                    max_w,
                                    320.0,
                                    false,
                                    att_a,
                                    &att_key,
                                    msg_rect.y - 24.0,
                                    msg_rect.y + msg_rect.h + 24.0,
                                    dt,
                                    &mut animating,
                                    &mut pointer_cursor,
                                );
                                my += consumed;
                            }
                            my += 12.0;
                        }
                    }
                }
                let selection_blocked = modal_layer_active(self.show_settings, self.settings_t)
                    || modal_layer_active(self.show_add_provider, self.add_prov_t)
                    || modal_layer_active(self.confirm_delete.is_some(), self.confirm_delete_t)
                    || modal_layer_active(self.preview_media.is_some(), self.preview_media_t)
                    || modal_layer_active(self.context_menu.is_some(), self.context_menu_t)
                    || self.model_menu_open
                    || self.reasoning_menu_open;
                self.update_text_selection(
                    ui,
                    &selectable_lines,
                    &tid_key,
                    msg_rect,
                    selection_blocked,
                );
                self.paint_text_selection(ui, &selectable_lines);
                if let Some(t) = self.store.active_thread_mut() {
                    t.messages = msgs;
                }
                measured_total_h = (my - start_y).max(0.0) + 16.0 + composer_h + 28.0;
                ui.draw_list_mut().pop_clip();
            }
            let prev_max = (self.chat_content_h - msg_rect.h).max(0.0);
            self.chat_content_h = measured_total_h;
            let new_max = (self.chat_content_h - msg_rect.h).max(0.0);
            if thread_changed || (self.chat_follow_bottom && new_max > prev_max) {
                self.chat_scroll_target = new_max;
                if thread_changed {
                    self.chat_scroll = new_max;
                } else {
                    animating = true;
                }
            }

            // Sleek, single-color, animated scrollbar
            let sb_recently_scrolled = self.chat_sb_last_scroll.elapsed().as_secs_f32() < 0.9;
            let sb_target_a = if new_max <= 1.0 {
                0.0
            } else if self.chat_sb_dragging || sb_hovered {
                0.55
            } else if sb_recently_scrolled {
                0.36
            } else {
                0.0
            };
            let sb_diff = sb_target_a - self.chat_sb_alpha;
            if sb_diff.abs() > 0.005 {
                let speed = if sb_diff > 0.0 { 12.0 } else { 5.0 };
                self.chat_sb_alpha += sb_diff * (1.0 - (-dt * speed).exp());
                animating = true;
            } else {
                self.chat_sb_alpha = sb_target_a;
            }
            if sb_recently_scrolled && new_max > 1.0 {
                animating = true;
            }
            if self.chat_sb_alpha > 0.01 && new_max > 1.0 {
                let draw_thumb_h =
                    (msg_rect.h * (msg_rect.h / self.chat_content_h)).clamp(28.0, msg_rect.h);
                let draw_travel = (msg_rect.h - draw_thumb_h).max(1.0);
                let draw_thumb_y =
                    msg_rect.y + (self.chat_scroll / new_max).clamp(0.0, 1.0) * draw_travel;
                let thumb_w = 4.0;
                ui.draw_list_mut().round_rect(
                    Rect::new(sb_track_x, draw_thumb_y, thumb_w, draw_thumb_h),
                    2.0,
                    with_alpha(Color::rgba(170, 170, 170, 255), self.chat_sb_alpha),
                );
            }
            if self.chat_autoscroll.is_active() {
                self.chat_autoscroll.draw_indicator(ui.draw_list_mut());
            }
            if let Some(mi) = toggle_think
                && !self.expanded_thinking.remove(&mi)
            {
                self.expanded_thinking.insert(mi);
            }
            if let Some(mi) = toggle_work
                && !self.expanded_working.remove(&mi)
            {
                self.expanded_working.insert(mi);
            }

            // ---------- 4. Seamless floating composer card (ZERO nested boxes!) ----------
            {
                let dl = ui.draw_list_mut();
                // Very faint shadow: invisible on bare #111111, subtly separates content passing underneath.
                dl.shadow(
                    composer_rect,
                    16.0,
                    (0.0, 3.0),
                    1.0,
                    18.0,
                    Color::rgba(0, 0, 0, 42),
                );
                dl.round_rect(composer_rect, 16.0, BG_COMPOSER);
                dl.round_ring(composer_rect, 16.0, 1.0, BORDER_SUBTLE);
            }

            // Attachment preview strip inside top of prompt bar (thumbnails for images, filename pills for other files)
            if att_h > 2.0 && !self.attachments.is_empty() {
                let gpu_ctx = cx.renderer().context();
                let mut remove_att_idx: Option<usize> = None;
                let strip_y = composer_rect.y + 14.0;
                let mut ax = composer_rect.x + 14.0;
                let max_ax = composer_rect.x + composer_rect.w - 14.0;
                let att_alpha = (att_h / 68.0).clamp(0.0, 1.0);
                ui.draw_list_mut().push_clip(Rect::new(
                    composer_rect.x + 10.0,
                    strip_y,
                    composer_rect.w - 20.0,
                    att_h,
                ));
                let att_paths = self.attachments.clone();
                for (ai, path) in att_paths.iter().enumerate() {
                    if ax >= max_ax - 24.0 {
                        break;
                    }
                    let thumb_opt = self
                        .att_thumbs
                        .entry(path.clone())
                        .or_insert_with(|| icons::load_thumb_tex(gpu_ctx, path))
                        .clone();
                    if let Some(tex) = thumb_opt {
                        let tr = Rect::new(ax, strip_y, 56.0, 56.0);
                        let x_r = Rect::new(tr.x + tr.w - 20.0, tr.y + 4.0, 16.0, 16.0);
                        let tr_hit = hit_rect(ui, tr);
                        let x_hit = hit_rect(ui, x_r);
                        if x_hit.hovered || tr_hit.hovered {
                            pointer_cursor = true;
                        }
                        let xh = self.anim_hover(
                            &format!("att_x_{ai}"),
                            x_hit.hovered,
                            dt,
                            &mut animating,
                        );
                        {
                            let dl = ui.draw_list_mut();
                            dl.image(
                                tr,
                                &tex,
                                with_alpha(Color::rgba(255, 255, 255, 255), att_alpha),
                            );
                            dl.round_rect(
                                x_r,
                                5.0,
                                with_alpha(
                                    lerp_color(
                                        Color::rgba(14, 14, 14, 145),
                                        Color::rgba(38, 38, 38, 195),
                                        xh,
                                    ),
                                    att_alpha,
                                ),
                            );
                        }
                        ui.icon_fit(
                            x_r,
                            Icon::Close,
                            10,
                            with_alpha(FG_TEXT, att_alpha),
                            IconFit::Grid,
                        );
                        if x_hit.clicked {
                            remove_att_idx = Some(ai);
                        } else if tr_hit.clicked {
                            self.preview_media = Some(path.clone());
                            animating = true;
                        }
                        ax += 64.0;
                    } else {
                        let fname = std::path::Path::new(path)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| path.clone());
                        let is_video = std::path::Path::new(path)
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| {
                                matches!(
                                    e.to_ascii_lowercase().as_str(),
                                    "mp4" | "webm" | "mov" | "mkv" | "avi"
                                )
                            })
                            .unwrap_or(false);
                        let cap_st = ui.type_style(TypeRole::Caption);
                        let max_fw = 180.0;
                        let measured_fw = ui.measure(&fname, cap_st.font, cap_st.size).0.ceil();
                        let display_name = if measured_fw > max_fw {
                            let mut s = fname.clone();
                            while !s.is_empty()
                                && ui.measure(&format!("{s}…"), cap_st.font, cap_st.size).0 > max_fw
                            {
                                s.pop();
                            }
                            format!("{s}…")
                        } else {
                            fname.clone()
                        };
                        let fw = ui
                            .measure(&display_name, cap_st.font, cap_st.size)
                            .0
                            .ceil()
                            .min(max_fw);
                        let text_r = Rect::new(ax, strip_y + 10.0, fw, 34.0);
                        let x_r = Rect::new(ax + fw + 6.0, strip_y + 19.0, 16.0, 16.0);
                        let x_hit = hit_rect(ui, x_r);
                        let pr_hit = hit_rect(ui, text_r);
                        if x_hit.hovered || (is_video && pr_hit.hovered) {
                            pointer_cursor = true;
                        }
                        let xh = self.anim_hover(
                            &format!("att_fx_{ai}"),
                            x_hit.hovered,
                            dt,
                            &mut animating,
                        );
                        ui.draw_list_mut().push_clip(text_r);
                        ui.label(
                            text_r,
                            &display_name,
                            cap_st.color(with_alpha(FG_DIM, att_alpha)).vcenter(true),
                        );
                        ui.draw_list_mut().pop_clip();
                        ui.icon_fit(
                            x_r,
                            Icon::Close,
                            11,
                            with_alpha(lerp_color(FG_MUTED, FG_TEXT, xh), att_alpha),
                            IconFit::Grid,
                        );
                        if x_hit.clicked {
                            remove_att_idx = Some(ai);
                        } else if is_video && pr_hit.clicked {
                            self.preview_media = Some(path.clone());
                            animating = true;
                        }
                        ax += fw + 30.0;
                    }
                }
                ui.draw_list_mut().pop_clip();
                if let Some(ri) = remove_att_idx
                    && ri < self.attachments.len()
                {
                    let removed = self.attachments.remove(ri);
                    self.att_thumbs.remove(&removed);
                    media::remove_managed_file(std::path::Path::new(&removed));
                }
            }

            let input_rect = Rect::new(
                composer_rect.x + text_pad_x,
                composer_rect.y + 14.0 + att_h,
                text_w,
                input_h,
            );
            let modal_open = modal_layer_active(self.show_settings, self.settings_t)
                || modal_layer_active(self.show_add_provider, self.add_prov_t)
                || modal_layer_active(self.confirm_delete.is_some(), self.confirm_delete_t)
                || modal_layer_active(self.preview_media.is_some(), self.preview_media_t)
                || modal_layer_active(self.context_menu.is_some(), self.context_menu_t);
            let input_hit = hit_rect(ui, input_rect);
            let composer_box_hit = hit_rect(ui, composer_rect);
            if !modal_open {
                let inp = ui.input().clone();
                let input_focus_zone = input_hit.hovered
                    || (composer_box_hit.hovered
                        && inp.mouse.1 < composer_rect.y + composer_rect.h - 42.0);
                if inp.mouse_pressed {
                    if input_hit.hovered {
                        self.composer_focused = true;
                        self.main_pane_focused = false;
                        let old_cursor =
                            Self::clamp_char_boundary(&self.composer_text, self.composer_cursor);
                        let byte = if self.composer_text.is_empty() {
                            0
                        } else {
                            ui.wrapped_byte_at(
                                &self.composer_text,
                                body_st_composer.font,
                                body_st_composer.size,
                                text_w,
                                body_st_composer.line_height,
                                inp.mouse.0 - input_rect.x,
                                inp.mouse.1 - input_rect.y + self.composer_scroll,
                            )
                        };
                        if inp.nav.shift {
                            self.composer_anchor = old_cursor;
                        } else {
                            self.composer_anchor = byte;
                        }
                        self.composer_cursor = byte;
                        self.composer_selecting = true;
                        self.composer_desired_x = None;
                    } else if input_focus_zone {
                        self.composer_focused = true;
                        self.main_pane_focused = false;
                        self.composer_cursor = self.composer_text.len();
                        self.composer_anchor = self.composer_cursor;
                        self.composer_selecting = false;
                        self.composer_desired_x = None;
                    } else if !composer_box_hit.hovered {
                        self.composer_focused = false;
                        self.composer_selecting = false;
                        self.main_pane_focused =
                            rect_contains(Rect::new(main_x, body_y, main_w, body_h), inp.mouse);
                    }
                }
                // Keep extending a prompt-field selection while the pointer is
                // held, even after it leaves the field's rectangle.
                if self.composer_focused && self.composer_selecting {
                    if inp.mouse_down {
                        let byte = ui.wrapped_byte_at(
                            &self.composer_text,
                            body_st_composer.font,
                            body_st_composer.size,
                            text_w,
                            body_st_composer.line_height,
                            inp.mouse.0 - input_rect.x,
                            inp.mouse.1 - input_rect.y + self.composer_scroll,
                        );
                        self.composer_cursor = byte;
                        self.composer_desired_x = None;
                    }
                    if inp.mouse_released || !inp.mouse_down {
                        self.composer_selecting = false;
                    }
                }
                // Type-anywhere in the conversation pane: when the main pane
                // has focus (and no modal owns the keyboard), the first typed
                // character or paste jumps into the prompt bar without losing
                // that input.
                let typing =
                    !inp.text.is_empty() || inp.paste.as_deref().is_some_and(|p| !p.is_empty());
                if pane_typing_should_focus_composer(
                    self.composer_focused,
                    self.main_pane_focused,
                    modal_open,
                    typing,
                    self.store.active_item_id().is_some(),
                ) {
                    self.composer_focused = true;
                    self.composer_cursor = self.composer_text.len();
                    self.composer_anchor = self.composer_cursor;
                    self.composer_desired_x = None;
                }
                if self.composer_focused {
                    let mut submit_now = false;
                    let mut cursor_changed = false;
                    self.composer_cursor =
                        Self::clamp_char_boundary(&self.composer_text, self.composer_cursor);
                    self.composer_anchor =
                        Self::clamp_char_boundary(&self.composer_text, self.composer_anchor);

                    // Wheel scroll inside capped multiline input
                    let wheel = if inp.wheel_precise.abs() > 0.01 {
                        inp.wheel_precise
                    } else {
                        inp.wheel
                    };
                    if wheel.abs() > 0.01 && input_hit.hovered && measured_composer_h > max_input_h
                    {
                        let max_scroll = (measured_composer_h - max_input_h).max(0.0);
                        self.composer_scroll =
                            (self.composer_scroll - wheel).clamp(0.0, max_scroll);
                    }

                    // Selection, clipboard, navigation and editing. The prompt
                    // field uses the same grapheme-aware byte model as the rest
                    // of the app, with wrapped visual-line movement for up/down.
                    if inp.nav.select_all {
                        self.composer_anchor = 0;
                        self.composer_cursor = self.composer_text.len();
                        self.composer_desired_x = None;
                        cursor_changed = true;
                    }
                    if inp.nav.copy || inp.nav.cut {
                        if let Some(text) = self.composer_selection_text() {
                            dream::ui::clipboard::set_text(&text);
                            if inp.nav.cut {
                                self.composer_delete_selection();
                                cursor_changed = true;
                            }
                        }
                    }
                    if inp.nav.left {
                        self.composer_move_horizontal(true, inp.nav.word, inp.nav.shift);
                        cursor_changed = true;
                    }
                    if inp.nav.right {
                        self.composer_move_horizontal(false, inp.nav.word, inp.nav.shift);
                        cursor_changed = true;
                    }
                    if inp.nav.up {
                        self.composer_move_vertical(
                            ui,
                            true,
                            inp.nav.shift,
                            body_st_composer.font,
                            body_st_composer.size,
                            text_w,
                            body_st_composer.line_height,
                        );
                        cursor_changed = true;
                    }
                    if inp.nav.down {
                        self.composer_move_vertical(
                            ui,
                            false,
                            inp.nav.shift,
                            body_st_composer.font,
                            body_st_composer.size,
                            text_w,
                            body_st_composer.line_height,
                        );
                        cursor_changed = true;
                    }
                    if inp.nav.home {
                        self.composer_move_line_edge(
                            ui,
                            false,
                            inp.nav.word,
                            inp.nav.shift,
                            body_st_composer.font,
                            body_st_composer.size,
                            text_w,
                            body_st_composer.line_height,
                        );
                        cursor_changed = true;
                    }
                    if inp.nav.end {
                        self.composer_move_line_edge(
                            ui,
                            true,
                            inp.nav.word,
                            inp.nav.shift,
                            body_st_composer.font,
                            body_st_composer.size,
                            text_w,
                            body_st_composer.line_height,
                        );
                        cursor_changed = true;
                    }
                    if inp.backspace > 0 {
                        for _ in 0..inp.backspace {
                            if self.composer_backspace(inp.nav.word) {
                                cursor_changed = true;
                            } else {
                                break;
                            }
                        }
                    }
                    if inp.nav.delete && self.composer_delete_forward() {
                        cursor_changed = true;
                    }
                    if let Some(paste) = inp.paste.as_deref() {
                        let mut clean = String::with_capacity(paste.len());
                        let mut chars = paste.chars().peekable();
                        while let Some(c) = chars.next() {
                            match c {
                                '\r' => {
                                    if chars.peek() == Some(&'\n') {
                                        let _ = chars.next();
                                    }
                                    clean.push('\n');
                                }
                                '\n' | '\t' => clean.push(c),
                                c if c.is_control() => {}
                                c => clean.push(c),
                            }
                        }
                        if !clean.is_empty() {
                            self.composer_insert(&clean);
                            cursor_changed = true;
                        }
                    }
                    if !inp.text.is_empty() {
                        let mut clean = String::with_capacity(inp.text.len());
                        for c in inp.text.chars() {
                            match c {
                                '\r' | '\n' => {
                                    // Handled via nav.confirm below when typed interactively
                                }
                                '\t' => clean.push('\t'),
                                c if c.is_control() => {}
                                c => clean.push(c),
                            }
                        }
                        if !clean.is_empty() {
                            self.composer_insert(&clean);
                            cursor_changed = true;
                        }
                    }
                    if inp.nav.confirm {
                        if inp.nav.shift {
                            self.composer_insert("\n");
                            cursor_changed = true;
                        } else if !self.model_menu_open && !self.reasoning_menu_open {
                            submit_now = true;
                        }
                    }

                    // Keep caret visible inside the capped scroll region
                    if cursor_changed {
                        let new_h = if self.composer_text.is_empty() {
                            composer_line_h
                        } else {
                            ui.measure_wrapped(
                                &self.composer_text,
                                body_st_composer.font,
                                body_st_composer.size,
                                text_w,
                                body_st_composer.line_height,
                            )
                            .1
                        };
                        let max_scroll = (new_h - max_input_h).max(0.0);
                        let cursor_byte =
                            Self::clamp_char_boundary(&self.composer_text, self.composer_cursor);
                        let (_, cy, _) = ui.wrapped_caret(
                            &self.composer_text,
                            cursor_byte,
                            body_st_composer.font,
                            body_st_composer.size,
                            text_w,
                            body_st_composer.line_height,
                        );
                        if cy < self.composer_scroll {
                            self.composer_scroll = cy;
                        } else if cy + composer_line_h > self.composer_scroll + max_input_h {
                            self.composer_scroll = cy + composer_line_h - max_input_h;
                        }
                        self.composer_scroll = self.composer_scroll.clamp(0.0, max_scroll);
                    }

                    if submit_now {
                        self.model_menu_open = false;
                        self.reasoning_menu_open = false;
                        self.submit_prompt(cx);
                    }
                }
            }

            // Clamp scroll if text shrank (relative to target max height so animation never clips scroll)
            let max_scroll = (measured_composer_h - max_input_h).max(0.0);
            self.composer_scroll = self.composer_scroll.clamp(0.0, max_scroll);

            // Render multiline composer text (clipped to `input_rect`, 2px left slack for negative bearings)
            ui.draw_list_mut().push_clip(Rect::new(
                input_rect.x - 2.0,
                input_rect.y,
                input_rect.w + 4.0,
                input_rect.h,
            ));
            if self.composer_focused && !modal_open {
                self.paint_composer_selection(
                    ui,
                    input_rect,
                    self.composer_scroll,
                    body_st_composer.font,
                    body_st_composer.size,
                    text_w,
                    body_st_composer.line_height,
                );
            }
            if self.composer_text.is_empty() {
                let placeholder = if self.store.is_chat_mode() {
                    "Ask anything or tell me what to make…"
                } else {
                    "Type here"
                };
                ui.label(
                    input_rect,
                    placeholder,
                    body_st_composer.color(FG_MUTED).vcenter(false),
                );
            } else {
                let text_draw_rect = Rect::new(
                    input_rect.x,
                    input_rect.y - self.composer_scroll,
                    input_rect.w,
                    measured_composer_h + composer_line_h,
                );
                ui.label_wrapped(
                    text_draw_rect,
                    &self.composer_text,
                    body_st_composer.color(FG_TEXT).vcenter(false),
                );
            }
            if self.composer_focused && !modal_open {
                let cursor_byte =
                    Self::clamp_char_boundary(&self.composer_text, self.composer_cursor);
                let (cx_off, cy_off, _) = ui.wrapped_caret(
                    &self.composer_text,
                    cursor_byte,
                    body_st_composer.font,
                    body_st_composer.size,
                    text_w,
                    body_st_composer.line_height,
                );
                let caret_x = (input_rect.x + cx_off).round();
                let caret_y = input_rect.y + cy_off - self.composer_scroll + 1.0;
                let caret_h = (composer_line_h - 3.0).max(12.0);
                ui.draw_list_mut()
                    .rect(Rect::new(caret_x, caret_y, 1.5, caret_h), FG_TEXT);
            }
            ui.draw_list_mut().pop_clip();

            // Composer bottom action bar: exact aligned rects inside `composer_rect`
            let bar_y = composer_rect.y + composer_rect.h - 42.0;
            let clip_rect = Rect::new(composer_rect.x + 12.0, bar_y, 30.0, 30.0);
            let send_rect = Rect::new(composer_rect.x + composer_rect.w - 42.0, bar_y, 30.0, 30.0);

            let has_any_models = self
                .config
                .providers
                .iter()
                .any(|p| p.models.iter().any(|m| m.enabled));
            let builtin_default_active = !has_any_models && crate::builtin::is_gpu_capable();
            let selector_active = has_any_models || builtin_default_active;
            let cur_model = if has_any_models {
                self.current_model().filter(|m| m.enabled)
            } else {
                None
            };
            let model_label = if builtin_default_active {
                crate::builtin::BUILTIN_MODEL_NAME.into()
            } else if !has_any_models {
                "No models".into()
            } else {
                cur_model
                    .map(|m| m.display_name.clone().unwrap_or_else(|| m.id.clone()))
                    .unwrap_or_else(|| "Select model".into())
            };
            // Model rows/labels show the lab of origin, never the serving
            // provider — the same model under two providers looks identical.
            let detected_brand = if builtin_default_active {
                Some(ModelBrand::Nvidia)
            } else if has_any_models {
                cur_model.and_then(|m| ModelBrand::detect(&m.id, m.display_name.as_deref()))
            } else {
                None
            };
            let reasoning_levels = self.available_reasoning_levels();
            let reasoning_opt = self
                .current_reasoning_label()
                .map(|l| Self::format_reasoning_display(&l));

            let body_px = ui.theme().tokens.type_style(TypeRole::Body).size;
            let icon_w = if selector_active && detected_brand.is_some() {
                18.0
            } else {
                0.0
            };
            let gap_after_icon = if icon_w > 0.0 { 6.0 } else { 0.0 };
            let model_text_w = ui.measure(&model_label, FontId(0), body_px).0.ceil();
            let model_btn_w = 7.0 + icon_w + gap_after_icon + model_text_w + 8.0;
            let reas_text_w = reasoning_opt
                .map(|r| ui.measure(r, FontId(0), body_px).0.ceil())
                .unwrap_or(0.0);
            let target_reas_w = if reasoning_opt.is_some() {
                reas_text_w + 14.0
            } else {
                0.0
            };
            // Smoothly animate effort button width on effort change (no bounce or flash)
            if self.smooth_reas_w <= 0.1 && target_reas_w > 0.0 {
                self.smooth_reas_w = target_reas_w;
            } else if (self.smooth_reas_w - target_reas_w).abs() > 0.2 {
                self.smooth_reas_w +=
                    (target_reas_w - self.smooth_reas_w) * (1.0 - (-14.0 * dt).exp());
                animating = true;
            } else {
                self.smooth_reas_w = target_reas_w;
            }
            let reas_btn_w = self.smooth_reas_w;
            let group_gap = if reas_btn_w > 1.0 { 2.0 } else { 0.0 };
            let group_w = model_btn_w + group_gap + reas_btn_w;
            let group_x = send_rect.x - 10.0 - group_w;
            let model_rect = Rect::new(group_x, bar_y, model_btn_w, 30.0);
            let reas_rect = Rect::new(group_x + model_btn_w + group_gap, bar_y, reas_btn_w, 30.0);
            let brand_rect = Rect::new(model_rect.x + 7.0, model_rect.y, icon_w, model_rect.h);
            let model_label_rect = Rect::new(
                model_rect.x + 7.0 + icon_w + gap_after_icon,
                model_rect.y,
                model_text_w + 2.0,
                model_rect.h,
            );

            let clip_hit = hit_rect(ui, clip_rect);
            let send_hit = hit_rect(ui, send_rect);
            let model_hit = hit_rect(ui, model_rect);
            let reas_hit = if reas_btn_w > 0.0 {
                hit_rect(ui, reas_rect)
            } else {
                HitState {
                    hovered: false,
                    clicked: false,
                }
            };

            let can_send_now =
                !self.composer_text.trim().is_empty() || !self.attachments.is_empty();
            if clip_hit.hovered
                || (send_hit.hovered && (streaming || can_send_now))
                || (model_hit.hovered && selector_active)
                || reas_hit.hovered
            {
                pointer_cursor = true;
            }

            let clip_hov = self.anim_hover("cmp_clip", clip_hit.hovered, dt, &mut animating);
            let send_hov = self.anim_hover(
                "cmp_send",
                send_hit.hovered && (streaming || can_send_now),
                dt,
                &mut animating,
            );
            let model_hov = self.anim_hover(
                "cmp_model",
                selector_active && (model_hit.hovered || self.model_menu_open),
                dt,
                &mut animating,
            );
            let reas_hov = self.anim_hover(
                "cmp_reas",
                reas_hit.hovered || self.reasoning_menu_open,
                dt,
                &mut animating,
            );

            {
                let dl = ui.draw_list_mut();

                // Attach icon button
                if clip_hov > 0.005 {
                    dl.round_rect(clip_rect, 8.0, with_alpha(BG_HOVER, clip_hov));
                }

                // Tight inline model / reasoning selectors (no chunky pill box)
                if model_hov > 0.005 {
                    dl.round_rect(model_rect, 7.0, with_alpha(BG_HOVER, model_hov));
                }
                if reas_btn_w > 0.0 && reas_hov > 0.005 {
                    dl.round_rect(reas_rect, 7.0, with_alpha(BG_HOVER, reas_hov));
                }

                // Detected model brand icon
                if let (Some(brands), Some(brand)) = (self.brands.as_ref(), detected_brand) {
                    brands.draw(
                        dl,
                        brand,
                        brand_rect,
                        lerp_color(Color::rgba(205, 205, 205, 255), FG_TEXT, model_hov),
                    );
                }

                // Circular submit / stop button
                let can_send =
                    !self.composer_text.trim().is_empty() || !self.attachments.is_empty();
                let sc = (
                    send_rect.x + send_rect.w * 0.5,
                    send_rect.y + send_rect.h * 0.5,
                );
                let send_bg = if streaming {
                    lerp_color(
                        Color::rgba(42, 42, 42, 255),
                        Color::rgba(58, 58, 58, 255),
                        send_hov,
                    )
                } else if can_send {
                    lerp_color(ACCENT_WHITE, Color::rgba(218, 218, 218, 255), send_hov)
                } else {
                    Color::rgba(48, 48, 48, 255)
                };
                dl.circle(sc, 14.5, send_bg, 32);
                if streaming {
                    dl.round_rect(
                        Rect::new(sc.0 - 5.0, sc.1 - 5.0, 10.0, 10.0),
                        2.0,
                        ACCENT_WHITE,
                    );
                }
            }
            let can_send = !self.composer_text.trim().is_empty() || !self.attachments.is_empty();
            ui.icon_fit(
                clip_rect,
                Icon::Paperclip,
                16,
                lerp_color(FG_DIM, FG_TEXT, clip_hov),
                IconFit::Grid,
            );
            if !streaming {
                ui.icon_fit(
                    send_rect,
                    Icon::ArrowUp,
                    16,
                    if can_send {
                        ACCENT_INK
                    } else {
                        Color::rgba(112, 112, 112, 255)
                    },
                    IconFit::Grid,
                );
            }

            // (Attachments now render as thumbnails/filename pills inside the top strip of the prompt bar.)

            // Inline model name (bright when enabled models exist, greyed out when none)
            ui.layout_root(
                model_label_rect,
                Style::row().fill().align(Align::Center),
                |ui| {
                    ui.add(Text::new(&model_label).role(TypeRole::Body).color(
                        if selector_active {
                            lerp_color(Color::rgba(222, 222, 222, 255), FG_TEXT, model_hov)
                        } else {
                            Color::rgba(108, 108, 108, 255)
                        },
                    ));
                },
            );
            if let Some(reas_lbl) = reasoning_opt {
                ui.layout_root(
                    reas_rect,
                    Style::row()
                        .fill()
                        .align(Align::Center)
                        .justify(Justify::Center),
                    |ui| {
                        ui.add(
                            Text::new(reas_lbl)
                                .role(TypeRole::Body)
                                .color(lerp_color(FG_MUTED, FG_TEXT, reas_hov)),
                        );
                    },
                );
            }

            // Snapshot open states before click handlers so a click that opens a popup
            // can never also trigger its click-outside dismiss on the same frame.
            let was_model_open = self.model_menu_open;
            let was_reas_open = self.reasoning_menu_open;

            // Click handlers for prompt bar buttons
            if clip_hit.clicked {
                self.model_menu_open = false;
                self.reasoning_menu_open = false;
                if let Some(files) = rfd::FileDialog::new().pick_files() {
                    let modalities = self.current_modalities();
                    let active_tid = self.store.active_thread_id.clone();
                    for f in files {
                        let picked = f.to_string_lossy().into_owned();
                        let p = std::path::Path::new(&picked);
                        if !p.is_file() || self.attachments.contains(&picked) {
                            continue;
                        }
                        let name = p
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| picked.clone());
                        if let Some(reason) =
                            media::block_reason(media::classify(p), &modalities, &name)
                        {
                            self.status_text = reason;
                            continue;
                        }
                        // Copy into Blackwall-owned storage right away (the
                        // active thread's dir, or draft staging adopted at
                        // send time) so the original file becomes irrelevant.
                        let stored = match active_tid.as_deref() {
                            Some(tid) if !tid.is_empty() => media::store_attachment(tid, p).ok(),
                            _ => media::store_draft(p).ok(),
                        };
                        match stored {
                            Some(sp) => {
                                let s = sp.to_string_lossy().into_owned();
                                if !self.attachments.contains(&s) {
                                    self.attachments.push(s);
                                }
                            }
                            None => {
                                self.status_text =
                                    "Could not copy the file into Blackwall storage; attached the original instead.".into();
                                self.attachments.push(picked);
                            }
                        }
                    }
                }
            }
            if model_hit.clicked && selector_active {
                self.model_menu_open = !self.model_menu_open;
                if self.model_menu_open {
                    self.reasoning_menu_open = false;
                }
            }
            if reas_hit.clicked && !reasoning_levels.is_empty() {
                self.reasoning_menu_open = !self.reasoning_menu_open;
                if self.reasoning_menu_open {
                    self.model_menu_open = false;
                    self.reasoning_slider_t =
                        self.selected_reasoning.min(reasoning_levels.len() - 1) as f32;
                }
            }
            if send_hit.clicked && (streaming || can_send) {
                self.model_menu_open = false;
                self.reasoning_menu_open = false;
                self.submit_prompt(cx);
            }

            // ---------- 4b. Popup Model Selector (smooth slide/fade, zero dividing lines) ----------
            if self.model_menu_t > 0.01 {
                let mm_e = self.model_menu_t;
                let mut group_labels: Vec<(String, Option<ModelBrand>)> = Vec::new();
                let mut group_items: Vec<Vec<ModelMenuItem>> = Vec::new();

                for (pi, p) in self.config.providers.iter().enumerate() {
                    let pbrand = ModelBrand::detect_provider(&p.display_name, &p.base_url);
                    let mut items = Vec::new();
                    if p.models.is_empty() {
                        items.push((pi, 0, p.display_name.clone(), pbrand));
                    } else {
                        for (mi, m) in p.models.iter().enumerate() {
                            if !m.enabled {
                                continue;
                            }
                            let lbl = m.display_name.clone().unwrap_or_else(|| m.id.clone());
                            // Origin lab only: do not substitute the
                            // provider's brand when the origin is unknown.
                            let mb = ModelBrand::detect(&m.id, m.display_name.as_deref());
                            items.push((pi, mi, lbl, mb));
                        }
                    }
                    group_labels.push((p.display_name.clone(), pbrand));
                    group_items.push(items);
                }

                if builtin_default_active && group_labels.is_empty() {
                    group_labels.push((
                        crate::builtin::BUILTIN_PROVIDER_NAME.into(),
                        Some(ModelBrand::Blackwall),
                    ));
                    group_items.push(vec![(
                        0,
                        0,
                        crate::builtin::BUILTIN_MODEL_NAME.into(),
                        Some(ModelBrand::Nvidia),
                    )]);
                }

                if !group_labels.is_empty() && self.model_menu_tab >= group_labels.len() {
                    self.model_menu_tab = 0;
                }

                let items: Vec<ModelMenuItem> = group_items
                    .get(self.model_menu_tab)
                    .cloned()
                    .unwrap_or_default();

                let popup_w = 300.0;
                let popup_h = 220.0;
                let popup_x = (model_rect.x + model_rect.w - popup_w)
                    .max(main_rect.x + 8.0)
                    .min(screen.x + screen.w - popup_w - 8.0)
                    .round();
                let popup_y = (model_rect.y - popup_h - 6.0)
                    .max(main_rect.y + 8.0)
                    .round();
                let popup_rect = Rect::new(popup_x, popup_y, popup_w, popup_h);
                let rail_w = 44.0;
                let right_x = popup_x + rail_w;
                let right_w = popup_w - rail_w;

                // Both panes scroll: the wheel goes to whichever side is
                // hovered (provider rail left, model list right).
                let pane_top = popup_y + 8.0;
                let pane_h = popup_h - 16.0;
                let max_provider_scroll = (group_labels.len() as f32 * 36.0 - pane_h).max(0.0);
                let max_model_scroll = (items.len() as f32 * 34.0 - pane_h).max(0.0);
                self.model_menu_provider_scroll = self
                    .model_menu_provider_scroll
                    .clamp(0.0, max_provider_scroll);
                self.model_menu_model_scroll =
                    self.model_menu_model_scroll.clamp(0.0, max_model_scroll);
                if self.model_menu_open {
                    let inp_s = ui.input().clone();
                    let delta = inp_s.wheel * 2.6 + inp_s.wheel_precise;
                    if delta.abs() > 0.01 && rect_contains(popup_rect, inp_s.mouse) {
                        if inp_s.mouse.0 < right_x {
                            self.model_menu_provider_scroll = (self.model_menu_provider_scroll
                                - delta)
                                .clamp(0.0, max_provider_scroll);
                        } else {
                            self.model_menu_model_scroll =
                                (self.model_menu_model_scroll - delta).clamp(0.0, max_model_scroll);
                        }
                        animating = true;
                    }
                }

                // Click outside dismisses popup (still draws the frame so fade-out never blinks)
                let inp = ui.input();
                if was_model_open
                    && self.model_menu_open
                    && inp.mouse_pressed
                    && !rect_contains(popup_rect, inp.mouse)
                    && !rect_contains(model_rect, inp.mouse)
                {
                    self.model_menu_open = false;
                }
                {
                    {
                        let dl = ui.draw_list_mut();
                        dl.round_rect(
                            popup_rect,
                            10.0,
                            with_alpha(Color::rgba(22, 22, 22, 255), mm_e),
                        );
                        dl.round_ring(
                            popup_rect,
                            10.0,
                            1.0,
                            with_alpha(Color::rgba(42, 42, 42, 255), mm_e),
                        );
                        dl.rect(
                            Rect::new(right_x, popup_y + 1.0, 1.0, popup_h - 2.0),
                            with_alpha(Color::rgba(34, 34, 34, 255), mm_e),
                        );
                    }

                    // Draw left icon rail (no side tag, no '+' button)
                    ui.draw_list_mut().push_clip(Rect::new(
                        popup_x + 1.0,
                        popup_y + 2.0,
                        rail_w - 2.0,
                        popup_h - 4.0,
                    ));
                    let mut ry = popup_y + 8.0 - self.model_menu_provider_scroll;
                    for (gi, (_gname, gbrand)) in group_labels.iter().enumerate() {
                        let btn_r = Rect::new(popup_x + 7.0, ry, rail_w - 12.0, 32.0);
                        if btn_r.y + btn_r.h < pane_top || btn_r.y > popup_y + popup_h - 8.0 {
                            ry += 36.0;
                            continue;
                        }
                        let hit = hit_rect(ui, btn_r);
                        if self.model_menu_open && hit.hovered {
                            pointer_cursor = true;
                        }
                        let active = gi == self.model_menu_tab;
                        let hov = self.anim_hover(
                            &format!("mtab_{gi}"),
                            self.model_menu_open && hit.hovered,
                            dt,
                            &mut animating,
                        );
                        {
                            let dl = ui.draw_list_mut();
                            if active {
                                dl.round_rect(
                                    btn_r,
                                    7.0,
                                    with_alpha(Color::rgba(42, 42, 42, 255), mm_e),
                                );
                            } else if hov > 0.005 {
                                dl.round_rect(btn_r, 7.0, with_alpha(BG_HOVER, hov * mm_e));
                            }
                            if let (Some(brands), Some(b)) = (self.brands.as_ref(), *gbrand) {
                                brands.draw(
                                    dl,
                                    b,
                                    btn_r,
                                    with_alpha(
                                        if active {
                                            FG_TEXT
                                        } else {
                                            lerp_color(FG_MUTED, FG_TEXT, hov)
                                        },
                                        mm_e,
                                    ),
                                );
                            }
                        }
                        if gbrand.is_none() {
                            ui.icon_fit(
                                btn_r,
                                Icon::Box,
                                15,
                                with_alpha(
                                    if active {
                                        FG_TEXT
                                    } else {
                                        lerp_color(FG_MUTED, FG_TEXT, hov)
                                    },
                                    mm_e,
                                ),
                                IconFit::Grid,
                            );
                        }
                        if self.model_menu_open && hit.clicked {
                            self.model_menu_tab = gi;
                            self.model_menu_model_scroll = 0.0;
                        }
                        ry += 36.0;
                    }
                    ui.draw_list_mut().pop_clip();

                    // Model rows for active tab
                    ui.draw_list_mut().push_clip(Rect::new(
                        right_x + 1.0,
                        popup_y + 2.0,
                        right_w - 2.0,
                        popup_h - 4.0,
                    ));
                    let mut iy = popup_y + 8.0 - self.model_menu_model_scroll;
                    if items.is_empty() {
                        ui.layout_root(
                            Rect::new(right_x + 14.0, iy, right_w - 28.0, 32.0),
                            Style::row().fill().align(Align::Center),
                            |ui| {
                                ui.add(
                                    Text::new("No models found")
                                        .role(TypeRole::Caption)
                                        .color(with_alpha(FG_MUTED, mm_e)),
                                );
                            },
                        );
                    } else {
                        for (pi, mi, mname, mbrand) in items {
                            if iy + 32.0 < pane_top || iy > popup_y + popup_h - 8.0 {
                                iy += 34.0;
                                continue;
                            }
                            let row_r = Rect::new(right_x + 6.0, iy, right_w - 12.0, 32.0);
                            let hit = hit_rect(ui, row_r);
                            if self.model_menu_open && hit.hovered {
                                pointer_cursor = true;
                            }
                            let is_sel = pi == self.selected_provider && mi == self.selected_model;
                            let hov = self.anim_hover(
                                &format!("mrow_{pi}_{mi}"),
                                self.model_menu_open && hit.hovered,
                                dt,
                                &mut animating,
                            );
                            {
                                let dl = ui.draw_list_mut();
                                if is_sel {
                                    dl.round_rect(
                                        row_r,
                                        7.0,
                                        with_alpha(
                                            lerp_color(Color::rgba(34, 34, 34, 255), BG_HOVER, hov),
                                            mm_e,
                                        ),
                                    );
                                } else if hov > 0.005 {
                                    dl.round_rect(row_r, 7.0, with_alpha(BG_HOVER, hov * mm_e));
                                }
                                let ic_r = Rect::new(row_r.x + 8.0, row_r.y, 18.0, row_r.h);
                                if let (Some(brands), Some(b)) = (self.brands.as_ref(), mbrand) {
                                    brands.draw(
                                        dl,
                                        b,
                                        ic_r,
                                        with_alpha(
                                            if is_sel {
                                                FG_TEXT
                                            } else {
                                                lerp_color(FG_DIM, FG_TEXT, hov)
                                            },
                                            mm_e,
                                        ),
                                    );
                                }
                            }
                            if mbrand.is_none() {
                                ui.icon_fit(
                                    Rect::new(row_r.x + 8.0, row_r.y, 18.0, row_r.h),
                                    Icon::Box,
                                    14,
                                    with_alpha(if is_sel { FG_TEXT } else { FG_DIM }, mm_e),
                                    IconFit::Grid,
                                );
                            }
                            ui.layout_root(
                                Rect::new(row_r.x + 32.0, row_r.y, row_r.w - 58.0, row_r.h),
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(Text::new(&mname).role(TypeRole::Body).color(
                                        with_alpha(
                                            if is_sel {
                                                FG_TEXT
                                            } else {
                                                lerp_color(FG_DIM, FG_TEXT, hov)
                                            },
                                            mm_e,
                                        ),
                                    ));
                                },
                            );
                            if is_sel {
                                ui.icon_fit(
                                    Rect::new(row_r.x + row_r.w - 24.0, row_r.y, 18.0, row_r.h),
                                    Icon::Check,
                                    14,
                                    with_alpha(FG_TEXT, mm_e),
                                    IconFit::Grid,
                                );
                            }
                            if self.model_menu_open && hit.clicked {
                                // Preserve the same named reasoning level when
                                // switching models in this thread; only fall
                                // back to clamping when the new model lacks it.
                                let previous_level = self
                                    .available_reasoning_levels()
                                    .get(self.selected_reasoning)
                                    .cloned();
                                self.selected_provider = pi;
                                self.selected_model = mi;
                                let levels = self.available_reasoning_levels();
                                let fallback =
                                    self.selected_reasoning.min(levels.len().saturating_sub(1));
                                self.selected_reasoning = previous_level
                                    .and_then(|level| {
                                        levels.iter().position(|l| l.eq_ignore_ascii_case(&level))
                                    })
                                    .unwrap_or(fallback);
                                self.persist_thread_selection();
                                self.model_menu_open = false;
                            }
                            iy += 34.0;
                        }
                    }
                    ui.draw_list_mut().pop_clip();
                    // No visible scrollbars by design: wheel scrolling is
                    // silent, rows just move under the cursor.
                }
            }

            // ---------- 4c. Popup Reasoning Slider (smooth slide/fade, concentric track) ----------
            if self.reasoning_menu_t > 0.01 && !reasoning_levels.is_empty() {
                let rm_e = self.reasoning_menu_t;
                let popup_w = 240.0;
                let popup_h = 74.0;
                let popup_x = (reas_rect.x + reas_rect.w - popup_w)
                    .max(main_rect.x + 8.0)
                    .min(screen.x + screen.w - popup_w - 8.0)
                    .round();
                let popup_y = (reas_rect.y - popup_h - 6.0).max(main_rect.y + 8.0).round();
                let popup_rect = Rect::new(popup_x, popup_y, popup_w, popup_h);

                // Click outside dismisses popup (still draws the frame so fade-out never blinks)
                let inp = ui.input();
                if was_reas_open
                    && self.reasoning_menu_open
                    && inp.mouse_pressed
                    && !rect_contains(popup_rect, inp.mouse)
                    && !rect_contains(reas_rect, inp.mouse)
                {
                    self.reasoning_menu_open = false;
                    self.reasoning_dragging = false;
                }
                {
                    let count = reasoning_levels.len();
                    let max_idx = (count.saturating_sub(1)) as f32;
                    let track_x = popup_x + 12.0;
                    let track_w = popup_w - 24.0;
                    let track_h = 28.0;
                    let track_y = popup_y + 34.0;
                    let track_rect = Rect::new(track_x, track_y, track_w, track_h);
                    let pad = 4.0;
                    let thumb_sz = track_h - pad * 2.0;
                    let usable_w = (track_w - pad * 2.0 - thumb_sz).max(1.0);

                    if self.reasoning_menu_open && rect_contains(track_rect, inp.mouse) {
                        pointer_cursor = true;
                        if inp.mouse_pressed {
                            self.reasoning_dragging = true;
                        }
                    }
                    if !inp.mouse_down || !self.reasoning_menu_open {
                        self.reasoning_dragging = false;
                    }
                    if self.reasoning_dragging && count > 1 {
                        let rel = ((inp.mouse.0 - (track_x + pad + thumb_sz * 0.5)) / usable_w)
                            .clamp(0.0, 1.0);
                        let snapped = (rel * max_idx).round() as usize;
                        let snapped = snapped.min(count - 1);
                        self.selected_reasoning = snapped;
                        self.persist_thread_selection();
                    }

                    // Smoothly glide thumb & accent color to the selected stop
                    let target_t = self.selected_reasoning.min(count - 1) as f32;
                    if (self.reasoning_slider_t - target_t).abs() > 0.004 {
                        self.reasoning_slider_t +=
                            (target_t - self.reasoning_slider_t) * (1.0 - (-18.0 * dt).exp());
                        animating = true;
                    } else {
                        self.reasoning_slider_t = target_t;
                    }
                    let frac = if max_idx > 0.0 {
                        (self.reasoning_slider_t / max_idx).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let accent = Self::reasoning_accent(frac);
                    let active_lbl = Self::format_reasoning_display(
                        &reasoning_levels[self.selected_reasoning.min(count - 1)],
                    );

                    {
                        let dl = ui.draw_list_mut();
                        dl.round_rect(
                            popup_rect,
                            10.0,
                            with_alpha(Color::rgba(21, 21, 21, 255), rm_e),
                        );
                        dl.round_ring(
                            popup_rect,
                            10.0,
                            1.0,
                            with_alpha(Color::rgba(42, 42, 42, 255), rm_e),
                        );

                        // Outer track capsule
                        dl.round_rect(
                            track_rect,
                            7.0,
                            with_alpha(Color::rgba(30, 30, 30, 255), rm_e),
                        );
                        dl.round_ring(
                            track_rect,
                            7.0,
                            1.0,
                            with_alpha(Color::rgba(48, 48, 48, 255), rm_e),
                        );

                        // Concentric active fill hugging the thumb cleanly
                        let thumb_left = track_x + pad + frac * usable_w;
                        let thumb_cx = thumb_left + thumb_sz * 0.5;
                        let fill_r = (thumb_left + thumb_sz + 3.0).min(track_x + track_w - 1.0);
                        let fill_w = (fill_r - (track_x + 1.0)).max(thumb_sz + 6.0);
                        dl.round_rect(
                            Rect::new(track_x + 1.0, track_y + 1.0, fill_w, track_h - 2.0),
                            6.0,
                            with_alpha(accent, rm_e),
                        );

                        // Discrete stop notches (hidden under the thumb so nothing peeks)
                        for i in 0..count {
                            let sx = if max_idx > 0.0 {
                                track_x + pad + thumb_sz * 0.5 + (i as f32 / max_idx) * usable_w
                            } else {
                                track_x + track_w * 0.5
                            };
                            if (sx - thumb_cx).abs() < thumb_sz * 0.6 {
                                continue;
                            }
                            let filled = sx < thumb_cx;
                            dl.round_rect(
                                Rect::new(sx - 2.0, track_y + track_h * 0.5 - 2.0, 4.0, 4.0),
                                1.5,
                                if filled {
                                    with_alpha(Color::rgba(255, 255, 255, 255), 0.78 * rm_e)
                                } else {
                                    with_alpha(Color::rgba(130, 130, 130, 255), 0.62 * rm_e)
                                },
                            );
                        }

                        // Crisp white concentric rounded-square thumb
                        dl.round_rect(
                            Rect::new(thumb_left, track_y + pad, thumb_sz, thumb_sz),
                            4.5,
                            with_alpha(ACCENT_WHITE, rm_e),
                        );
                    }

                    // Active reasoning level label tinted cleanly with accent
                    ui.layout_root(
                        Rect::new(popup_x + 13.0, popup_y + 8.0, popup_w - 26.0, 20.0),
                        Style::row().fill().align(Align::Center),
                        |ui| {
                            ui.add(
                                Text::new(active_lbl)
                                    .role(TypeRole::Body)
                                    .color(with_alpha(accent, rm_e)),
                            );
                        },
                    );
                }
            }
        }

        // ---------- 6. Settings modal popup (dimmed backdrop, tabs, headers inside containers) ----------
        if self.settings_t > 0.001 {
            if self.show_settings
                && !modal_layer_active(self.show_add_provider, self.add_prov_t)
                && !top_blocking
            {
                ui.set_input_rect(Some(modal_rect));
            }
            let st_e = self.settings_t;
            let nav_w = 188.0;
            let body_top = modal_y;
            let body_x = modal_x + nav_w;
            let body_w = modal_w - nav_w;
            let body_ht = modal_h;

            // Dimmed backdrop scrim (click outside closes)
            {
                let dl = ui.draw_list_mut();
                dl.rect(screen, with_alpha(Color::rgba(0, 0, 0, 255), 0.62 * st_e));
                // Settings sidebar surface (slightly lighter)
                dl.round_rect(
                    modal_rect,
                    12.0,
                    with_alpha(Color::rgba(24, 24, 24, 255), st_e),
                );
                // Settings main pane surface (slightly darker, no separating line)
                dl.round_rect_corners(
                    Rect::new(body_x, modal_y, body_w, modal_h),
                    [0.0, 12.0, 12.0, 0.0],
                    with_alpha(Color::rgba(16, 16, 16, 255), st_e),
                );
                dl.round_ring(
                    modal_rect,
                    12.0,
                    1.0,
                    with_alpha(Color::rgba(46, 46, 46, 255), st_e),
                );
            }

            // Click outside Settings modal closes it (only when Add provider popup is closed)
            let inp = ui.input();
            if self.show_settings
                && !modal_layer_active(self.show_add_provider, self.add_prov_t)
                && inp.mouse_pressed
                && !rect_contains(modal_rect, inp.mouse)
            {
                self.show_settings = false;
            }

            // Left tab navigation (Skills & MCP hidden from Settings until post-alpha)
            if self.settings_tab > 1 {
                self.settings_tab = 0;
            }
            let tabs: [(usize, &str, Icon); 2] =
                [(0, "General", Icon::Sliders), (1, "Providers", Icon::Grid)];
            let mut ty = modal_y + 14.0;
            for (ti, tname, ticon) in tabs {
                let tr = Rect::new(modal_x + 10.0, ty, nav_w - 20.0, 32.0);
                let hit = hit_rect(ui, tr);
                if self.show_settings && hit.hovered {
                    pointer_cursor = true;
                }
                let active = self.settings_tab == ti;
                let hov = self.anim_hover(
                    &format!("stab_{ti}"),
                    self.show_settings && hit.hovered,
                    dt,
                    &mut animating,
                );
                {
                    let dl = ui.draw_list_mut();
                    if active {
                        dl.round_rect(tr, 7.0, with_alpha(Color::rgba(36, 36, 36, 255), st_e));
                    } else if hov > 0.005 {
                        dl.round_rect(tr, 7.0, with_alpha(BG_HOVER, hov * st_e));
                    }
                }
                let fg = with_alpha(
                    if active {
                        FG_TEXT
                    } else {
                        lerp_color(FG_DIM, FG_TEXT, hov)
                    },
                    st_e,
                );
                ui.icon_fit(
                    Rect::new(tr.x + 8.0, tr.y, 18.0, tr.h),
                    ticon,
                    14,
                    fg,
                    IconFit::Grid,
                );
                ui.layout_root(
                    Rect::new(tr.x + 32.0, tr.y, tr.w - 40.0, tr.h),
                    Style::row().fill().align(Align::Center),
                    |ui| {
                        ui.add(Text::new(tname).role(TypeRole::Body).color(fg));
                    },
                );
                if self.show_settings && hit.clicked {
                    self.settings_tab = ti;
                }
                ty += 36.0;
            }

            // Tab body (no header bar or X button; click outside closes)
            if st_e > 0.004 {
                // One opacity channel for every painted piece of the tab body
                // so headings, cards, controls, text and selection highlights
                // fade as a single layer instead of popping at a threshold.
                let rgba_a = |r: u8, g: u8, b: u8, a: u8| {
                    Color::rgba(r, g, b, (a as f32 * st_e).round() as u8)
                };
                // The row colours already carry the modal opacity; fade_a only applies row hover alpha.
                let fade_a = |c: Color, a: f32| with_alpha(c, a);
                let fg_text = with_alpha(crate::ui::FG_TEXT, st_e);
                let fg_dim = with_alpha(crate::ui::FG_DIM, st_e);
                let fg_muted = with_alpha(crate::ui::FG_MUTED, st_e);
                let bg_hover = with_alpha(crate::ui::BG_HOVER, st_e);

                let color_err_text = with_alpha(crate::ui::COLOR_ERR_TEXT, st_e);
                let pad = 20.0;
                let content_rect = Rect::new(
                    body_x + pad,
                    body_top + pad,
                    body_w - pad * 2.0,
                    body_ht - pad * 2.0,
                );

                match self.settings_tab {
                    0 => {
                        // General tab (clean minimal card with header inside)
                        let card_rect =
                            Rect::new(content_rect.x, content_rect.y, content_rect.w, 86.0);
                        {
                            let dl = ui.draw_list_mut();
                            dl.round_rect(card_rect, 10.0, rgba_a(26, 26, 26, 255));
                            dl.round_ring(card_rect, 10.0, 1.0, rgba_a(40, 40, 40, 255));
                        }
                        ui.layout_root(
                            card_rect,
                            Style::column().fill().pad(16.0).gap(6.0),
                            |ui| {
                                ui.add(Text::new("General").role(TypeRole::Heading).color(fg_text));
                                ui.add(
                                    Text::new("Providers are managed under the Providers tab.")
                                        .role(TypeRole::Body)
                                        .color(fg_muted),
                                );
                            },
                        );
                    }
                    1 => {
                        // Providers tab: two-pane master/detail inside one clean card
                        let list_w = 216.0;
                        let detail_x = content_rect.x + list_w;
                        let detail_w = content_rect.w - list_w;
                        {
                            let dl = ui.draw_list_mut();
                            dl.round_rect(content_rect, 10.0, rgba_a(26, 26, 26, 255));
                            dl.round_ring(content_rect, 10.0, 1.0, rgba_a(40, 40, 40, 255));
                            dl.rect(
                                Rect::new(
                                    detail_x,
                                    content_rect.y + 1.0,
                                    1.0,
                                    content_rect.h - 2.0,
                                ),
                                rgba_a(38, 38, 38, 255),
                            );
                        }

                        // Left list inside card ("Providers" header inside)
                        ui.layout_root(
                            Rect::new(
                                content_rect.x + 14.0,
                                content_rect.y + 14.0,
                                list_w - 28.0,
                                24.0,
                            ),
                            Style::row().fill().align(Align::Center),
                            |ui| {
                                ui.add(
                                    Text::new("Providers")
                                        .role(TypeRole::Heading)
                                        .color(fg_text),
                                );
                            },
                        );

                        let mut py = content_rect.y + 46.0;
                        // Permanent built-in "Blackwall" local provider row at the top
                        {
                            let pr = Rect::new(content_rect.x + 8.0, py, list_w - 16.0, 36.0);
                            let hit = hit_rect(ui, pr);
                            if hit.hovered {
                                pointer_cursor = true;
                            }
                            let active = self.settings_prov_sel == Some(usize::MAX);
                            let hov =
                                self.anim_hover("sprov_builtin", hit.hovered, dt, &mut animating);
                            {
                                let dl = ui.draw_list_mut();
                                if active {
                                    dl.round_rect(pr, 7.0, rgba_a(38, 38, 38, 255));
                                } else if hov > 0.005 {
                                    dl.round_rect(pr, 7.0, fade_a(bg_hover, hov));
                                }
                                if let Some(b) = self.brands.as_ref() {
                                    let alpha = if active {
                                        255
                                    } else {
                                        (205.0 + 50.0 * hov).round() as u8
                                    };
                                    b.draw_ui(
                                        dl,
                                        &b.blackwall,
                                        Rect::new(pr.x + 6.0, pr.y, 22.0, pr.h),
                                        22.0,
                                        rgba_a(255, 255, 255, alpha),
                                    );
                                }
                            }
                            ui.layout_root(
                                Rect::new(pr.x + 32.0, pr.y, pr.w - 52.0, pr.h),
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(Text::new("Blackwall").role(TypeRole::Body).color(
                                        if active {
                                            fg_text
                                        } else {
                                            lerp_color(fg_dim, fg_text, hov)
                                        },
                                    ));
                                },
                            );
                            if hit.clicked {
                                self.settings_prov_sel = Some(usize::MAX);
                                self.settings_note.clear();
                            }
                            py += 40.0;
                        }

                        for i in 0..self.config.providers.len() {
                            if self.config.providers[i].display_name
                                == crate::builtin::BUILTIN_PROVIDER_NAME
                            {
                                continue;
                            }
                            if py + 38.0 > content_rect.y + content_rect.h - 46.0 {
                                break;
                            }
                            let (pname, pbrand) = {
                                let p = &self.config.providers[i];
                                (
                                    p.display_name.clone(),
                                    ModelBrand::detect_provider(&p.display_name, &p.base_url),
                                )
                            };
                            let pr = Rect::new(content_rect.x + 8.0, py, list_w - 16.0, 36.0);
                            let hit = hit_rect(ui, pr);
                            if hit.hovered {
                                pointer_cursor = true;
                            }
                            let active = self.settings_prov_sel == Some(i);
                            let hov = self.anim_hover(
                                &format!("sprov_{i}"),
                                hit.hovered,
                                dt,
                                &mut animating,
                            );
                            {
                                let dl = ui.draw_list_mut();
                                if active {
                                    dl.round_rect(pr, 7.0, rgba_a(38, 38, 38, 255));
                                } else if hov > 0.005 {
                                    dl.round_rect(pr, 7.0, fade_a(bg_hover, hov));
                                }
                                let ic_r = Rect::new(pr.x + 8.0, pr.y, 18.0, pr.h);
                                if let (Some(brands), Some(b)) = (self.brands.as_ref(), pbrand) {
                                    brands.draw(
                                        dl,
                                        b,
                                        ic_r,
                                        if active {
                                            fg_text
                                        } else {
                                            lerp_color(fg_dim, fg_text, hov)
                                        },
                                    );
                                }
                            }
                            if pbrand.is_none() {
                                ui.icon_fit(
                                    Rect::new(pr.x + 8.0, pr.y, 18.0, pr.h),
                                    Icon::Box,
                                    14,
                                    if active { fg_text } else { fg_dim },
                                    IconFit::Grid,
                                );
                            }
                            ui.layout_root(
                                Rect::new(pr.x + 32.0, pr.y, pr.w - 40.0, pr.h),
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(Text::new(&pname).role(TypeRole::Body).color(
                                        if active {
                                            fg_text
                                        } else {
                                            lerp_color(fg_dim, fg_text, hov)
                                        },
                                    ));
                                },
                            );
                            if hit.clicked {
                                self.settings_prov_sel = Some(i);
                                self.settings_note.clear();
                            }
                            py += 40.0;
                        }

                        // "+ Add provider" row at bottom of left column
                        let add_r = Rect::new(
                            content_rect.x + 8.0,
                            content_rect.y + content_rect.h - 42.0,
                            list_w - 16.0,
                            34.0,
                        );
                        let add_hit = hit_rect(ui, add_r);
                        if add_hit.hovered {
                            pointer_cursor = true;
                        }
                        let add_active = self.show_add_provider;
                        let add_hov =
                            self.anim_hover("sprov_add", add_hit.hovered, dt, &mut animating);
                        {
                            let dl = ui.draw_list_mut();
                            if add_active {
                                dl.round_rect(add_r, 7.0, rgba_a(38, 38, 38, 255));
                            } else if add_hov > 0.005 {
                                dl.round_rect(add_r, 7.0, fade_a(bg_hover, add_hov));
                            }
                        }
                        ui.icon_fit(
                            Rect::new(add_r.x + 8.0, add_r.y, 18.0, add_r.h),
                            Icon::Plus,
                            14,
                            if add_active {
                                fg_text
                            } else {
                                lerp_color(fg_dim, fg_text, add_hov)
                            },
                            IconFit::Grid,
                        );
                        ui.layout_root(
                            Rect::new(add_r.x + 32.0, add_r.y, add_r.w - 40.0, add_r.h),
                            Style::row().fill().align(Align::Center),
                            |ui| {
                                ui.add(Text::new("Add provider").role(TypeRole::Body).color(
                                    if add_active {
                                        fg_text
                                    } else {
                                        lerp_color(fg_dim, fg_text, add_hov)
                                    },
                                ));
                            },
                        );
                        if add_hit.clicked {
                            self.show_add_provider = true;
                            self.settings_note.clear();
                        }

                        // Right detail pane
                        let det_rect = Rect::new(
                            detail_x + 18.0,
                            content_rect.y + 16.0,
                            detail_w - 36.0,
                            content_rect.h - 32.0,
                        );
                        if self.settings_prov_sel == Some(usize::MAX) {
                            // Built-in "Blackwall" local provider detail view
                            let hdr_y = det_rect.y;
                            {
                                let dl = ui.draw_list_mut();
                                if let Some(b) = self.brands.as_ref() {
                                    b.draw_ui(
                                        dl,
                                        &b.blackwall,
                                        Rect::new(det_rect.x - 2.0, hdr_y, 28.0, 28.0),
                                        28.0,
                                        with_alpha(Color::WHITE, st_e),
                                    );
                                }
                            }
                            ui.layout_root(
                                Rect::new(det_rect.x + 28.0, hdr_y, det_rect.w - 28.0, 28.0),
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(
                                        Text::new("Blackwall")
                                            .role(TypeRole::Heading)
                                            .color(with_alpha(FG_TEXT, st_e)),
                                    );
                                },
                            );

                            let mut my = hdr_y + 44.0;
                            {
                                let dl = ui.draw_list_mut();
                                if let Some(b) = self.brands.as_ref() {
                                    b.draw_ui(
                                        dl,
                                        &b.cpu,
                                        Rect::new(det_rect.x, my, 14.0, 20.0),
                                        13.0,
                                        with_alpha(FG_MUTED, st_e),
                                    );
                                }
                            }
                            ui.layout_root(
                                Rect::new(det_rect.x + 20.0, my, det_rect.w - 20.0, 20.0),
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(
                                        Text::new("Models")
                                            .role(TypeRole::Caption)
                                            .color(with_alpha(FG_MUTED, st_e)),
                                    );
                                },
                            );
                            my += 26.0;

                            for model in crate::builtin::BuiltinModel::ALL {
                                let card = Rect::new(det_rect.x, my, det_rect.w, 52.0);
                                if self.draw_builtin_model_card(
                                    ui,
                                    model,
                                    card,
                                    dt,
                                    st_e,
                                    &mut animating,
                                    &mut pointer_cursor,
                                ) {
                                    self.save_config();
                                }
                                my += 58.0;
                            }
                        } else if let Some(sel) = self.settings_prov_sel.filter(|&i| {
                            self.config
                                .providers
                                .get(i)
                                .map(|p| p.display_name != crate::builtin::BUILTIN_PROVIDER_NAME)
                                .unwrap_or(false)
                        }) {
                            let p_name = self.config.providers[sel].display_name.clone();
                            let p_url_before = self.config.providers[sel].base_url.clone();
                            let p_brand = ModelBrand::detect_provider(&p_name, &p_url_before);
                            let p_models: Vec<ModelRow> = self.config.providers[sel]
                                .models
                                .iter()
                                .enumerate()
                                .map(|(mi, m)| {
                                    let lbl =
                                        m.display_name.clone().unwrap_or_else(|| m.id.clone());
                                    // Origin lab only, not the provider's brand.
                                    let mb = ModelBrand::detect(&m.id, m.display_name.as_deref());
                                    (mi, lbl, mb, m.enabled)
                                })
                                .collect();
                            let mut do_remove = false;
                            let mut toggle_model: Option<usize> = None;
                            let mut set_all_enabled: Option<bool> = None;

                            // Header row with provider brand icon + name + trash icon button
                            let hdr_y = det_rect.y;
                            let hdr_ic = Rect::new(det_rect.x, hdr_y + 2.0, 20.0, 24.0);
                            let rem_rect =
                                Rect::new(det_rect.x + det_rect.w - 28.0, hdr_y, 28.0, 28.0);
                            let rem_hit = hit_rect(ui, rem_rect);
                            if rem_hit.hovered {
                                pointer_cursor = true;
                            }
                            let rem_hov =
                                self.anim_hover("prov_rem_ic", rem_hit.hovered, dt, &mut animating);
                            {
                                let dl = ui.draw_list_mut();
                                if let (Some(brands), Some(b)) = (self.brands.as_ref(), p_brand) {
                                    brands.draw(dl, b, hdr_ic, fg_text);
                                }
                                if let Some(b) = self.brands.as_ref() {
                                    b.draw_ui(
                                        dl,
                                        &b.trash,
                                        rem_rect,
                                        15.0,
                                        lerp_color(fg_muted, color_err_text, rem_hov),
                                    );
                                }
                            }
                            if p_brand.is_none() {
                                ui.icon_fit(hdr_ic, Icon::Box, 16, fg_text, IconFit::Grid);
                            }
                            if rem_hit.clicked {
                                do_remove = true;
                            }
                            ui.layout_root(
                                Rect::new(det_rect.x + 28.0, hdr_y, det_rect.w - 64.0, 28.0),
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(
                                        Text::new(&p_name).role(TypeRole::Heading).color(fg_text),
                                    );
                                },
                            );

                            // Base URL section (editable directly in place, zero extra container visuals)
                            {
                                let dl = ui.draw_list_mut();
                                if let Some(b) = self.brands.as_ref() {
                                    b.draw_ui(
                                        dl,
                                        &b.globe,
                                        Rect::new(det_rect.x, hdr_y + 42.0, 14.0, 16.0),
                                        13.0,
                                        fg_muted,
                                    );
                                }
                            }
                            ui.layout_root(
                                Rect::new(det_rect.x + 20.0, hdr_y + 42.0, det_rect.w - 20.0, 16.0),
                                Style::row().fill().align(Align::Center),
                                |ui| {
                                    ui.add(
                                        Text::new("Base URL")
                                            .role(TypeRole::Caption)
                                            .color(fg_muted),
                                    );
                                },
                            );
                            let mut bare_url_style = Self::seamless_field_style(ui);
                            bare_url_style.text_inset = 0.0;
                            bare_url_style.caret_inset = 0.0;
                            bare_url_style.text = fg_dim;
                            bare_url_style =
                                Self::with_opacity_text_field_style(bare_url_style, st_e);
                            bare_url_style.disabled |= !self.show_settings;
                            let url_rect = Rect::new(det_rect.x, hdr_y + 62.0, det_rect.w, 22.0);
                            ui.text_field(
                                "##prov_baseurl",
                                url_rect,
                                &mut self.config.providers[sel].base_url,
                                bare_url_style,
                            );
                            if self.config.providers[sel].base_url != p_url_before {
                                self.save_config();
                            }

                            // Model search + bulk enable/disable. The search
                            // text is kept per provider so switching away and
                            // back doesn't lose your place mid-lookup.
                            if self.model_search_provider != Some(sel) {
                                self.model_search_provider = Some(sel);
                                self.model_search.clear();
                            }
                            {
                                let tb_y = hdr_y + 94.0;
                                let btn_w = 82.0;
                                let gap = 8.0;
                                let search_w = (det_rect.w - btn_w * 2.0 - gap * 2.0).max(110.0);
                                let search_rect = Rect::new(det_rect.x, tb_y, search_w, 24.0);
                                {
                                    let dl = ui.draw_list_mut();
                                    if let Some(b) = self.brands.as_ref() {
                                        b.draw_ui(
                                            dl,
                                            &b.search,
                                            Rect::new(search_rect.x + 2.0, tb_y + 5.0, 14.0, 14.0),
                                            14.0,
                                            fg_muted,
                                        );
                                    }
                                }
                                if self.model_search.is_empty() {
                                    ui.layout_root(
                                        Rect::new(
                                            search_rect.x + 20.0,
                                            tb_y,
                                            search_w - 22.0,
                                            24.0,
                                        ),
                                        Style::row().fill().align(Align::Center),
                                        |ui| {
                                            ui.add(
                                                Text::new("Search models")
                                                    .role(TypeRole::Caption)
                                                    .color(fg_muted),
                                            );
                                        },
                                    );
                                }
                                let mut search_style = Self::seamless_field_style(ui);
                                // Leave room for the magnifier at the left.
                                search_style.text_inset = 19.0;
                                search_style.caret_inset = 19.0;
                                search_style =
                                    Self::with_opacity_text_field_style(search_style, st_e);
                                search_style.disabled |= !self.show_settings;
                                ui.text_field(
                                    "##model_search",
                                    search_rect,
                                    &mut self.model_search,
                                    search_style,
                                );
                                let enable_rect =
                                    Rect::new(det_rect.x + search_w + gap, tb_y, btn_w, 24.0);
                                let disable_rect =
                                    Rect::new(enable_rect.x + btn_w + gap, tb_y, btn_w, 24.0);
                                let en_hit = hit_rect(ui, enable_rect);
                                let dis_hit = hit_rect(ui, disable_rect);
                                if en_hit.hovered || dis_hit.hovered {
                                    pointer_cursor = true;
                                }
                                let en_hov = self.anim_hover(
                                    "mod_enable_all",
                                    en_hit.hovered,
                                    dt,
                                    &mut animating,
                                );
                                let dis_hov = self.anim_hover(
                                    "mod_disable_all",
                                    dis_hit.hovered,
                                    dt,
                                    &mut animating,
                                );
                                {
                                    let dl = ui.draw_list_mut();
                                    dl.round_rect(
                                        enable_rect,
                                        7.0,
                                        lerp_color(
                                            rgba_a(38, 38, 38, 255),
                                            rgba_a(56, 56, 56, 255),
                                            en_hov,
                                        ),
                                    );
                                    dl.round_rect(
                                        disable_rect,
                                        7.0,
                                        lerp_color(
                                            rgba_a(38, 38, 38, 255),
                                            rgba_a(56, 56, 56, 255),
                                            dis_hov,
                                        ),
                                    );
                                }
                                for (rect, label) in
                                    [(enable_rect, "Enable all"), (disable_rect, "Disable all")]
                                {
                                    ui.layout_root(
                                        rect,
                                        Style::row()
                                            .fill()
                                            .align(Align::Center)
                                            .justify(Justify::Center),
                                        |ui| {
                                            ui.add(
                                                Text::new(label)
                                                    .role(TypeRole::Caption)
                                                    .color(fg_text),
                                            );
                                        },
                                    );
                                }
                                if en_hit.clicked {
                                    set_all_enabled = Some(true);
                                    animating = true;
                                } else if dis_hit.clicked {
                                    set_all_enabled = Some(false);
                                    animating = true;
                                }
                            }
                            let search_query = self.model_search.trim().to_ascii_lowercase();

                            // Models section: Enabled up top, Disabled below, each with a toggle switch
                            let mut my = hdr_y + 126.0;
                            // Search matches the visible label and the raw
                            // model id, so either name finds the model.
                            let visible_models: Vec<&ModelRow> = p_models
                                .iter()
                                .filter(|(mi, lbl, _, _)| {
                                    search_query.is_empty()
                                        || lbl.to_ascii_lowercase().contains(&search_query)
                                        || self.config.providers[sel].models[*mi]
                                            .id
                                            .to_ascii_lowercase()
                                            .contains(&search_query)
                                })
                                .collect();
                            let visible_indices: Vec<usize> =
                                visible_models.iter().map(|m| m.0).collect();
                            let enabled_models: Vec<_> =
                                visible_models.iter().copied().filter(|m| m.3).collect();
                            let disabled_models: Vec<_> =
                                visible_models.iter().copied().filter(|m| !m.3).collect();
                            if p_models.is_empty() {
                                {
                                    let dl = ui.draw_list_mut();
                                    if let Some(b) = self.brands.as_ref() {
                                        b.draw_ui(
                                            dl,
                                            &b.cpu,
                                            Rect::new(det_rect.x, my, 14.0, 20.0),
                                            13.0,
                                            fg_muted,
                                        );
                                    }
                                }
                                ui.layout_root(
                                    Rect::new(det_rect.x + 20.0, my, det_rect.w - 20.0, 20.0),
                                    Style::row().fill().align(Align::Center),
                                    |ui| {
                                        ui.add(
                                            Text::new("Models")
                                                .role(TypeRole::Caption)
                                                .color(fg_muted),
                                        );
                                    },
                                );
                                my += 26.0;
                                ui.layout_root(
                                    Rect::new(det_rect.x, my, det_rect.w, 26.0),
                                    Style::row().fill().align(Align::Center),
                                    |ui| {
                                        ui.add(
                                            Text::new("No models configured")
                                                .role(TypeRole::Body)
                                                .color(fg_muted),
                                        );
                                    },
                                );
                            } else if visible_models.is_empty() {
                                ui.layout_root(
                                    Rect::new(det_rect.x, my, det_rect.w, 26.0),
                                    Style::row().fill().align(Align::Center),
                                    |ui| {
                                        ui.add(
                                            Text::new(&format!(
                                                "No models match \"{}\"",
                                                self.model_search.trim()
                                            ))
                                            .role(TypeRole::Body)
                                            .color(fg_muted),
                                        );
                                    },
                                );
                            } else {
                                let max_my = det_rect.y + det_rect.h - 32.0;
                                let groups: [(&str, &Vec<&ModelRow>); 2] =
                                    [("Enabled", &enabled_models), ("Disabled", &disabled_models)];
                                for (g_label, list) in groups {
                                    if list.is_empty() || my > max_my {
                                        continue;
                                    }
                                    {
                                        let dl = ui.draw_list_mut();
                                        if let Some(b) = self.brands.as_ref() {
                                            b.draw_ui(
                                                dl,
                                                &b.cpu,
                                                Rect::new(det_rect.x, my, 14.0, 20.0),
                                                13.0,
                                                fg_muted,
                                            );
                                        }
                                    }
                                    ui.layout_root(
                                        Rect::new(det_rect.x + 20.0, my, det_rect.w - 20.0, 20.0),
                                        Style::row().fill().align(Align::Center),
                                        |ui| {
                                            ui.add(
                                                Text::new(g_label)
                                                    .role(TypeRole::Caption)
                                                    .color(fg_muted),
                                            );
                                        },
                                    );
                                    my += 24.0;
                                    for &(mi, ref mn, mb, is_en) in list.iter().copied() {
                                        if my > max_my {
                                            break;
                                        }
                                        let row_r = Rect::new(det_rect.x, my, det_rect.w, 30.0);
                                        let ic_r = Rect::new(row_r.x, row_r.y, 20.0, row_r.h);
                                        let sw_r = Rect::new(
                                            row_r.x + row_r.w - 32.0,
                                            row_r.y + 6.0,
                                            32.0,
                                            18.0,
                                        );
                                        let sw_hit = hit_rect(ui, sw_r);
                                        if sw_hit.hovered {
                                            pointer_cursor = true;
                                        }
                                        let sw_t = self.anim_hover(
                                            &format!("mtog_{sel}_{mi}"),
                                            is_en,
                                            dt,
                                            &mut animating,
                                        );
                                        let track_c = lerp_color(
                                            rgba_a(52, 52, 52, 255),
                                            rgba_a(232, 232, 232, 255),
                                            sw_t,
                                        );
                                        let knob_c = lerp_color(
                                            rgba_a(160, 160, 160, 255),
                                            rgba_a(18, 18, 18, 255),
                                            sw_t,
                                        );
                                        let knob_cx = sw_r.x + 9.0 + sw_t * 14.0;
                                        {
                                            let dl = ui.draw_list_mut();
                                            dl.round_rect(
                                                Rect::new(
                                                    row_r.x - 6.0,
                                                    row_r.y,
                                                    row_r.w + 12.0,
                                                    row_r.h,
                                                ),
                                                7.0,
                                                rgba_a(32, 32, 32, 255),
                                            );
                                            if let (Some(brands), Some(b)) =
                                                (self.brands.as_ref(), mb)
                                            {
                                                brands.draw(
                                                    dl,
                                                    b,
                                                    ic_r,
                                                    if is_en { fg_text } else { fg_muted },
                                                );
                                            }
                                            dl.round_rect(sw_r, 9.0, track_c);
                                            dl.circle((knob_cx, sw_r.y + 9.0), 6.5, knob_c, 16);
                                        }
                                        if mb.is_none() {
                                            ui.icon_fit(
                                                ic_r,
                                                Icon::Box,
                                                14,
                                                if is_en { fg_dim } else { fg_muted },
                                                IconFit::Grid,
                                            );
                                        }
                                        ui.layout_root(
                                            Rect::new(
                                                row_r.x + 26.0,
                                                row_r.y,
                                                row_r.w - 66.0,
                                                row_r.h,
                                            ),
                                            Style::row().fill().align(Align::Center),
                                            |ui| {
                                                ui.add(
                                                    Text::new(mn).role(TypeRole::Body).color(
                                                        if is_en { fg_text } else { fg_muted },
                                                    ),
                                                );
                                            },
                                        );
                                        if sw_hit.clicked {
                                            toggle_model = Some(mi);
                                        }
                                        my += 35.0;
                                    }
                                    my += 8.0;
                                }
                            }
                            if let Some(mi) = toggle_model
                                && let Some(m) = self.config.providers[sel].models.get_mut(mi)
                            {
                                m.enabled = !m.enabled;
                                self.save_config();
                            }
                            if let Some(en) = set_all_enabled {
                                // With a search active this applies to the
                                // visible (matching) models; otherwise all.
                                for &mi in &visible_indices {
                                    if let Some(m) = self.config.providers[sel].models.get_mut(mi) {
                                        m.enabled = en;
                                    }
                                }
                                self.save_config();
                            }
                            if do_remove {
                                self.config.providers.remove(sel);
                                self.settings_prov_sel = self
                                    .config
                                    .providers
                                    .iter()
                                    .enumerate()
                                    .find(|(_, p)| {
                                        p.display_name != crate::builtin::BUILTIN_PROVIDER_NAME
                                    })
                                    .map(|(i, _)| i);
                                self.save_config();
                                self.sync_selectors_from_active_thread();
                                self.persist_thread_selection();
                            }
                        } else {
                            ui.layout_root(
                                det_rect,
                                Style::column()
                                    .fill()
                                    .align(Align::Center)
                                    .justify(Justify::Center),
                                |ui| {
                                    ui.add(
                                        Text::new("Select or add a provider")
                                            .role(TypeRole::Body)
                                            .color(fg_muted),
                                    );
                                },
                            );
                        }
                    }
                    _ => {
                        // Skills & MCP tab: two clean cards with headers inside
                        let skills_h = 112.0;
                        let card1 =
                            Rect::new(content_rect.x, content_rect.y, content_rect.w, skills_h);
                        let card2 = Rect::new(
                            content_rect.x,
                            content_rect.y + skills_h + 14.0,
                            content_rect.w,
                            (content_rect.h - skills_h - 14.0).max(112.0),
                        );
                        {
                            let dl = ui.draw_list_mut();
                            for c in [card1, card2] {
                                dl.round_rect(c, 10.0, rgba_a(26, 26, 26, 255));
                                dl.round_ring(c, 10.0, 1.0, rgba_a(40, 40, 40, 255));
                            }
                        }
                        ui.icon_fit(
                            Rect::new(card1.x + 14.0, card1.y + 15.0, 18.0, 22.0),
                            Icon::Folder,
                            15,
                            fg_dim,
                            IconFit::Grid,
                        );
                        ui.layout_root(
                            Rect::new(card1.x + 38.0, card1.y + 14.0, card1.w - 54.0, 24.0),
                            Style::row().fill().align(Align::Center),
                            |ui| {
                                ui.add(
                                    Text::new("Skills directories")
                                        .role(TypeRole::Heading)
                                        .color(fg_text),
                                );
                            },
                        );
                        ui.layout_root(
                            Rect::new(
                                card1.x + 16.0,
                                card1.y + 46.0,
                                card1.w - 32.0,
                                card1.h - 58.0,
                            ),
                            Style::column().fill().gap(6.0),
                            |ui| {
                                if self.config.skills_dirs.is_empty() {
                                    ui.add(
                                        Text::new("None configured")
                                            .role(TypeRole::Body)
                                            .color(fg_muted),
                                    );
                                } else {
                                    for sd in &self.config.skills_dirs {
                                        ui.add(Text::new(sd).role(TypeRole::Body).color(fg_dim));
                                    }
                                }
                            },
                        );
                        ui.icon_fit(
                            Rect::new(card2.x + 14.0, card2.y + 15.0, 18.0, 22.0),
                            Icon::Wrench,
                            15,
                            fg_dim,
                            IconFit::Grid,
                        );
                        ui.layout_root(
                            Rect::new(card2.x + 38.0, card2.y + 14.0, card2.w - 54.0, 24.0),
                            Style::row().fill().align(Align::Center),
                            |ui| {
                                ui.add(
                                    Text::new("MCP servers")
                                        .role(TypeRole::Heading)
                                        .color(fg_text),
                                );
                            },
                        );
                        ui.layout_root(
                            Rect::new(
                                card2.x + 16.0,
                                card2.y + 46.0,
                                card2.w - 32.0,
                                card2.h - 58.0,
                            ),
                            Style::column().fill().gap(6.0),
                            |ui| {
                                if self.config.mcp_servers.is_empty() {
                                    ui.add(
                                        Text::new("None configured")
                                            .role(TypeRole::Body)
                                            .color(fg_muted),
                                    );
                                } else {
                                    for srv in &self.config.mcp_servers {
                                        let line = format!("{}  ·  {}", srv.name, srv.command);
                                        ui.add(
                                            Text::new(&line).role(TypeRole::Body).color(
                                                if srv.enabled { fg_text } else { fg_muted },
                                            ),
                                        );
                                    }
                                }
                            },
                        );
                    }
                }
            }
        }

        // ---------- 7. Nested Add provider popup (custom providers with live auto-detected icon) ----------
        if self.add_prov_t > 0.001 {
            if self.show_add_provider && !top_blocking {
                ui.set_input_rect(Some(ap_rect));
            }
            let ap_e = self.add_prov_t;
            let live_brand =
                ModelBrand::detect_provider(&self.draft_prov_name, &self.draft_prov_url);
            {
                let dl = ui.draw_list_mut();
                dl.rect(screen, with_alpha(Color::rgba(0, 0, 0, 255), 0.72 * ap_e));
                dl.round_rect(
                    ap_rect,
                    12.0,
                    with_alpha(Color::rgba(22, 22, 22, 255), ap_e),
                );
                dl.round_ring(
                    ap_rect,
                    12.0,
                    1.0,
                    with_alpha(Color::rgba(48, 48, 48, 255), ap_e),
                );
                if let (Some(brands), Some(b)) = (self.brands.as_ref(), live_brand) {
                    brands.draw(
                        dl,
                        b,
                        Rect::new(ap_rect.x + 24.0, ap_rect.y + 22.0, 22.0, 24.0),
                        with_alpha(FG_TEXT, ap_e),
                    );
                }
            }

            // Click outside closes only the Add provider popup
            let inp = ui.input();
            if self.show_add_provider && inp.mouse_pressed && !rect_contains(ap_rect, inp.mouse) {
                self.show_add_provider = false;
            }

            if ap_e > 0.004 {
                let fg_text = with_alpha(crate::ui::FG_TEXT, ap_e);
                let fg_dim = with_alpha(crate::ui::FG_DIM, ap_e);
                let color_err_text = with_alpha(crate::ui::COLOR_ERR_TEXT, ap_e);
                let title_x = if live_brand.is_some() {
                    ap_rect.x + 52.0
                } else {
                    ap_rect.x + 24.0
                };
                ui.layout_root(
                    Rect::new(
                        title_x,
                        ap_rect.y + 18.0,
                        ap_rect.w - (title_x - ap_rect.x) - 24.0,
                        32.0,
                    ),
                    Style::column().fill().justify(Justify::Center),
                    |ui| {
                        ui.add(
                            Text::new("Add provider")
                                .role(TypeRole::Heading)
                                .color(fg_text),
                        );
                    },
                );

                let form_rect = Rect::new(
                    ap_rect.x + 24.0,
                    ap_rect.y + 62.0,
                    ap_rect.w - 48.0,
                    ap_rect.h - 80.0,
                );
                let mut cancel_ap = false;
                let mut save_ap = false;
                let lbl_w = 104.0;
                let field_x = form_rect.x + lbl_w;
                let field_w = (form_rect.w - lbl_w).max(140.0);
                let row_h = 30.0;
                let row_step = 40.0;
                let mut ry = form_rect.y;
                let fields: [(&str, &str, &str, usize); 3] = [
                    ("Display name", "##ap_name", "e.g. OpenAI API", 0),
                    ("Base URL", "##ap_url", "https://api.openai.com/v1", 1),
                    ("API key", "##ap_key", "Optional", 2),
                ];
                for (lbl, fid, ph, idx) in fields {
                    ui.layout_root(
                        Rect::new(form_rect.x, ry, lbl_w - 8.0, row_h),
                        Style::row().fill().align(Align::Center),
                        |ui| {
                            ui.add(Text::new(lbl).role(TypeRole::Body).color(fg_dim));
                        },
                    );
                    let f_rect = Rect::new(field_x, ry, field_w, row_h);
                    let buf = match idx {
                        0 => &mut self.draft_prov_name,
                        1 => &mut self.draft_prov_url,
                        _ => &mut self.draft_prov_key,
                    };
                    let tf_style = if idx == 2 {
                        ui.theme().text_field(FontId(0)).password(true)
                    } else {
                        ui.theme().text_field(FontId(0))
                    };
                    let mut tf_style = Self::with_opacity_text_field_style(tf_style, ap_e);
                    tf_style.disabled |= !self.show_add_provider;
                    ui.text_field_with_placeholder(fid, f_rect, buf, ph, tf_style);
                    ry += row_step;
                }
                let btn_row = Rect::new(
                    form_rect.x,
                    form_rect.y + form_rect.h - 32.0,
                    form_rect.w,
                    32.0,
                );
                let body_st = ui.type_style(TypeRole::Body);
                let cancel_w = (ui.measure("Cancel", body_st.font, body_st.size).0 + 24.0)
                    .ceil()
                    .max(64.0);
                let add_w = (ui.measure("Add provider", body_st.font, body_st.size).0 + 24.0)
                    .ceil()
                    .max(96.0);
                let gap = 8.0;
                let add_rect =
                    Rect::new(btn_row.x + btn_row.w - add_w, btn_row.y, add_w, btn_row.h);
                let cancel_rect =
                    Rect::new(add_rect.x - gap - cancel_w, btn_row.y, cancel_w, btn_row.h);
                if !self.settings_note.is_empty() {
                    let note_w = (cancel_rect.x - btn_row.x - 12.0).max(0.0);
                    if note_w > 1.0 {
                        ui.draw_list_mut()
                            .push_clip(Rect::new(btn_row.x, btn_row.y, note_w, btn_row.h));
                        ui.label(
                            Rect::new(btn_row.x, btn_row.y, note_w, btn_row.h),
                            &self.settings_note,
                            ui.type_style(TypeRole::Caption)
                                .color(color_err_text)
                                .vcenter(true),
                        );
                        ui.draw_list_mut().pop_clip();
                    }
                }
                let mut cancel_style = Self::with_opacity_button_style(
                    ui.theme().button_variant(FontId(0), ButtonVariant::Ghost),
                    ap_e,
                );
                cancel_style.disabled |= !self.show_add_provider;
                if ui.button("Cancel", cancel_rect, cancel_style).clicked {
                    cancel_ap = true;
                }
                let mut add_style = Self::with_opacity_button_style(
                    ui.theme().button_variant(FontId(0), ButtonVariant::Primary),
                    ap_e,
                );
                add_style.disabled |= !self.show_add_provider;
                if ui.button("Add provider", add_rect, add_style).clicked {
                    save_ap = true;
                }

                if cancel_ap {
                    self.show_add_provider = false;
                    self.settings_note.clear();
                } else if save_ap {
                    if self.draft_prov_name.trim().is_empty()
                        || self.draft_prov_url.trim().is_empty()
                    {
                        self.settings_note = "Name and base URL required".into();
                    } else {
                        let key = if self.draft_prov_key.trim().is_empty() {
                            None
                        } else {
                            Some(self.draft_prov_key.trim().to_string())
                        };
                        let new_prov = ProviderConfig {
                            display_name: self.draft_prov_name.trim().to_string(),
                            base_url: self.draft_prov_url.trim().to_string(),
                            api_key: key,
                            models: Vec::new(),
                            lifecycle: None,
                            inline_tools: false,
                        };
                        let url_key = new_prov.base_url.clone();
                        let pm_arc = Arc::clone(&self.pending_models);
                        let waker = cx.waker();
                        let fetch_prov = new_prov.clone();
                        std::thread::spawn(move || {
                            if let Ok(detected) = harness::fetch_models(&fetch_prov)
                                && !detected.is_empty()
                            {
                                if let Ok(mut pm) = pm_arc.lock() {
                                    pm.push((url_key, detected));
                                }
                                waker.wake();
                            }
                        });
                        self.config.providers.push(new_prov);
                        self.settings_prov_sel = Some(self.config.providers.len() - 1);
                        self.draft_prov_name.clear();
                        self.draft_prov_url.clear();
                        self.draft_prov_key.clear();
                        self.draft_model_id.clear();
                        self.settings_note.clear();
                        self.save_config();
                        self.show_add_provider = false;
                    }
                }
            }
        }

        // ---------- 7. Delete confirmation popup ----------
        if self.confirm_delete_t > 0.001 {
            let cd_e = self.confirm_delete_t;
            let cd_w = 380.0;
            let cd_h = 152.0;
            let cd_rect = Rect::new(
                ((screen.w - cd_w) * 0.5).round(),
                ((screen.h - cd_h) * 0.5).round(),
                cd_w,
                cd_h,
            );
            let cd_in_rect = ui.input().mouse;
            let inside_cd = cd_in_rect.0 >= cd_rect.x
                && cd_in_rect.0 <= cd_rect.x + cd_rect.w
                && cd_in_rect.1 >= cd_rect.y
                && cd_in_rect.1 <= cd_rect.y + cd_rect.h;
            let dismiss_cd =
                self.confirm_delete.is_some() && ui.input().mouse_pressed && !inside_cd;
            {
                let dl = ui.draw_list_mut();
                dl.rect(screen, with_alpha(Color::rgba(0, 0, 0, 255), 0.68 * cd_e));
                dl.round_rect(
                    cd_rect,
                    12.0,
                    with_alpha(Color::rgba(24, 24, 24, 255), cd_e),
                );
                dl.round_ring(
                    cd_rect,
                    12.0,
                    1.0,
                    with_alpha(Color::rgba(46, 46, 46, 255), cd_e),
                );
            }
            if self.confirm_delete.is_some() {
                ui.set_input_rect(Some(cd_rect));
            }
            let (title_txt, sub_txt) = match self.confirm_delete_ghost.as_ref() {
                Some(ConfirmDelete::Project { name, .. }) => (
                    "Delete project?".to_string(),
                    format!("“{name}” and its threads will be removed."),
                ),
                Some(ConfirmDelete::Thread { title, .. }) => (
                    "Delete thread?".to_string(),
                    format!("“{title}” will be removed permanently."),
                ),
                None => (String::new(), String::new()),
            };
            ui.layout_root(
                Rect::new(cd_rect.x + 22.0, cd_rect.y + 20.0, cd_rect.w - 44.0, 24.0),
                Style::row().fill().align(Align::Center),
                |ui| {
                    ui.add(
                        Text::new(&title_txt)
                            .role(TypeRole::Heading)
                            .color(with_alpha(FG_TEXT, cd_e)),
                    );
                },
            );
            ui.layout_root(
                Rect::new(cd_rect.x + 22.0, cd_rect.y + 48.0, cd_rect.w - 44.0, 36.0),
                Style::column().fill(),
                |ui| {
                    ui.add(
                        Text::new(&sub_txt)
                            .role(TypeRole::Body)
                            .color(with_alpha(FG_DIM, cd_e))
                            .wrap(true),
                    );
                },
            );
            let cancel_r = Rect::new(
                cd_rect.x + cd_rect.w - 178.0,
                cd_rect.y + cd_rect.h - 48.0,
                74.0,
                30.0,
            );
            let delete_r = Rect::new(
                cd_rect.x + cd_rect.w - 96.0,
                cd_rect.y + cd_rect.h - 48.0,
                74.0,
                30.0,
            );
            let cancel_hit = hit_rect(ui, cancel_r);
            let delete_hit = hit_rect(ui, delete_r);
            if cancel_hit.hovered || delete_hit.hovered {
                pointer_cursor = true;
            }
            let ch = self.anim_hover("cd_cancel", cancel_hit.hovered, dt, &mut animating);
            let dh = self.anim_hover("cd_delete", delete_hit.hovered, dt, &mut animating);
            {
                let dl = ui.draw_list_mut();
                dl.round_rect(
                    cancel_r,
                    7.0,
                    with_alpha(
                        lerp_color(
                            Color::rgba(36, 36, 36, 255),
                            Color::rgba(48, 48, 48, 255),
                            ch,
                        ),
                        cd_e,
                    ),
                );
                dl.round_rect(
                    delete_r,
                    7.0,
                    with_alpha(
                        lerp_color(COLOR_ERR, Color::rgba(220, 62, 46, 255), dh),
                        cd_e,
                    ),
                );
            }
            ui.layout_root(
                cancel_r,
                Style::row()
                    .fill()
                    .align(Align::Center)
                    .justify(Justify::Center),
                |ui| {
                    ui.add(
                        Text::new("Cancel")
                            .role(TypeRole::Body)
                            .color(with_alpha(FG_TEXT, cd_e)),
                    );
                },
            );
            ui.layout_root(
                delete_r,
                Style::row()
                    .fill()
                    .align(Align::Center)
                    .justify(Justify::Center),
                |ui| {
                    ui.add(
                        Text::new("Delete")
                            .role(TypeRole::Body)
                            .color(with_alpha(FG_TEXT, cd_e)),
                    );
                },
            );
            if delete_hit.clicked {
                if let Some(cd) = self.confirm_delete.take() {
                    match cd {
                        ConfirmDelete::Project { id, .. } => {
                            for turn in self.turns.values() {
                                if turn.project_id == id {
                                    turn.cancel.store(true, Ordering::SeqCst);
                                }
                            }
                            self.store.delete_project(&id);
                        }
                        ConfirmDelete::Thread { pid, tid, title } => {
                            for turn in self.turns.values() {
                                if turn.project_id == pid && turn.thread_id == tid {
                                    turn.cancel.store(true, Ordering::SeqCst);
                                }
                            }
                            let pinned = if pid == CHAT_PROJECT_ID {
                                self.store
                                    .chats
                                    .iter()
                                    .find(|t| t.id == tid)
                                    .map(|t| t.pinned)
                                    .unwrap_or(false)
                            } else {
                                self.store
                                    .projects
                                    .iter()
                                    .find(|p| p.id == pid)
                                    .and_then(|p| p.threads.iter().find(|t| t.id == tid))
                                    .map(|t| t.pinned)
                                    .unwrap_or(false)
                            };
                            if let Some(y) = self.thr_y_anim.remove(&tid) {
                                self.thr_exiting.push(ExitingThread {
                                    pid: pid.clone(),
                                    title,
                                    pinned,
                                    y,
                                    started: Instant::now(),
                                });
                            }
                            self.thr_appear.remove(&tid);
                            self.store.delete_thread(&pid, &tid);
                            if let Some(new_tid) = self
                                .store
                                .projects
                                .iter()
                                .find(|p| p.id == pid)
                                .and_then(|p| p.threads.first())
                                .map(|t| t.id.clone())
                                .filter(|new_tid| new_tid != &tid)
                            {
                                self.thr_appear.insert(new_tid, Instant::now());
                            }
                            animating = true;
                        }
                    }
                    self.sync_selectors_from_active_thread();
                    let _ = self.store.save();
                }
            } else if cancel_hit.clicked || dismiss_cd {
                self.confirm_delete = None;
            }
            ui.set_input_rect(None);
        }

        // ---------- 8. Right-click context menu (clean text UI) ----------
        if self.context_menu_t > 0.001
            && let Some(cm) = self.context_menu_ghost.clone()
        {
            let cm_e = self.context_menu_t;
            let mw = 148.0;
            let mh = 72.0;
            let mx = cm.pos.0.clamp(8.0, (screen.w - mw - 8.0).max(8.0));
            let my = cm.pos.1.clamp(8.0, (screen.h - mh - 8.0).max(8.0));
            let mr = Rect::new(mx.round(), my.round(), mw, mh);
            let mouse = ui.input().mouse;
            let inside_cm = mouse.0 >= mr.x
                && mouse.0 <= mr.x + mr.w
                && mouse.1 >= mr.y
                && mouse.1 <= mr.y + mr.h;
            let dismiss_cm = ui.input().nav.cancel || (ui.input().mouse_pressed && !inside_cm);

            {
                let dl = ui.draw_list_mut();
                dl.round_rect(mr, 9.0, with_alpha(Color::rgba(26, 26, 26, 255), cm_e));
                dl.round_ring(mr, 9.0, 1.0, with_alpha(Color::rgba(46, 46, 46, 255), cm_e));
            }
            if self.context_menu.is_some() {
                ui.set_input_rect(Some(mr));
            }

            let pinned_now = match &cm.target {
                ContextTarget::Project { pinned, .. } => *pinned,
                ContextTarget::Thread { pinned, .. } => *pinned,
            };
            let pin_lbl = if pinned_now { "Unpin" } else { "Pin" };
            let pin_r = Rect::new(mr.x + 6.0, mr.y + 6.0, mr.w - 12.0, 28.0);
            let del_r = Rect::new(mr.x + 6.0, mr.y + 38.0, mr.w - 12.0, 28.0);
            let pin_hit = hit_rect(ui, pin_r);
            let del_hit = hit_rect(ui, del_r);
            if pin_hit.hovered || del_hit.hovered {
                pointer_cursor = true;
            }
            let ph = self.anim_hover("cm_pin", pin_hit.hovered, dt, &mut animating);
            let dh = self.anim_hover("cm_del", del_hit.hovered, dt, &mut animating);
            let pin_color = lerp_color(FG_DIM, Color::rgba(74, 222, 128, 255), ph);
            let del_color = lerp_color(FG_DIM, COLOR_ERR_TEXT, dh);
            {
                let dl = ui.draw_list_mut();
                if ph > 0.005 {
                    dl.round_rect(
                        pin_r,
                        6.0,
                        with_alpha(Color::rgba(28, 44, 34, 255), ph * cm_e),
                    );
                }
                if dh > 0.005 {
                    dl.round_rect(
                        del_r,
                        6.0,
                        with_alpha(Color::rgba(52, 24, 24, 255), dh * cm_e),
                    );
                }
                if let Some(b) = self.brands.as_ref() {
                    b.draw_ui(
                        dl,
                        if pinned_now { &b.pin_filled } else { &b.pin },
                        Rect::new(pin_r.x + 8.0, pin_r.y, 16.0, pin_r.h),
                        13.0,
                        with_alpha(pin_color, cm_e),
                    );
                    b.draw_ui(
                        dl,
                        &b.trash,
                        Rect::new(del_r.x + 8.0, del_r.y, 16.0, del_r.h),
                        13.0,
                        with_alpha(del_color, cm_e),
                    );
                }
            }
            ui.layout_root(
                Rect::new(pin_r.x + 30.0, pin_r.y, pin_r.w - 36.0, pin_r.h),
                Style::row().fill().align(Align::Center),
                |ui| {
                    ui.add(
                        Text::new(pin_lbl)
                            .role(TypeRole::Body)
                            .color(with_alpha(pin_color, cm_e)),
                    );
                },
            );
            ui.layout_root(
                Rect::new(del_r.x + 30.0, del_r.y, del_r.w - 36.0, del_r.h),
                Style::row().fill().align(Align::Center),
                |ui| {
                    ui.add(
                        Text::new("Delete")
                            .role(TypeRole::Body)
                            .color(with_alpha(del_color, cm_e)),
                    );
                },
            );
            if pin_hit.clicked {
                match cm.target {
                    ContextTarget::Project { id, .. } => self.store.toggle_pin_project(&id),
                    ContextTarget::Thread { pid, tid, .. } => {
                        self.store.toggle_pin_thread(&pid, &tid)
                    }
                }
                let _ = self.store.save();
                self.context_menu = None;
                animating = true;
            } else if del_hit.clicked {
                self.confirm_delete = Some(match cm.target {
                    ContextTarget::Project { id, name, .. } => ConfirmDelete::Project { id, name },
                    ContextTarget::Thread {
                        pid, tid, title, ..
                    } => ConfirmDelete::Thread { pid, tid, title },
                });
                self.context_menu = None;
                animating = true;
            } else if dismiss_cm {
                self.context_menu = None;
            }
            ui.set_input_rect(None);
        }

        // ---------- 9. Attachment media preview popup (images, animated GIFs, silent looping videos) ----------
        if self.preview_media_t > 0.001 {
            if let Some(mpath) = self.preview_media_ghost.clone() {
                let pm_e = self.preview_media_t;
                let animated_media = icons::is_animated_media(&mpath);
                let gpu_ctx = cx.renderer().context();
                let (box_rect, tex_opt) = if animated_media {
                    let need_start = self
                        .preview_player
                        .as_ref()
                        .map(|(p, _, _, _, _)| p != &mpath)
                        .unwrap_or(true);
                    if need_start {
                        self.preview_player = None;
                        if let Some(player) = icons::VideoPlayer::start(&mpath) {
                            let (iw, ih) = (player.width, player.height);
                            let init_tex = icons::load_preview_tex(gpu_ctx, &mpath)
                                .map(|(t, _, _)| t)
                                .unwrap_or_else(|| {
                                    let blank = vec![0u8; iw as usize * ih as usize * 4];
                                    Arc::new(dream::texture::GpuTexture::from_rgba8(
                                        gpu_ctx,
                                        "video/blank",
                                        &blank,
                                        iw,
                                        ih,
                                        dream::texture::TextureOptions {
                                            format: dream::texture::TextureFormat::Srgb,
                                            sampler: dream::texture::SamplerDesc::default(),
                                            mip_levels: Some(1),
                                        },
                                    ))
                                });
                            self.preview_player = Some((mpath.clone(), player, init_tex, iw, ih));
                        }
                    }
                    if let Some((_, ref player, ref mut tex, iw, ih)) = self.preview_player {
                        if let Some(frame) = player.take_frame() {
                            *tex = Arc::new(dream::texture::GpuTexture::from_rgba8(
                                gpu_ctx,
                                "video/frame",
                                &frame,
                                iw,
                                ih,
                                dream::texture::TextureOptions {
                                    format: dream::texture::TextureFormat::Srgb,
                                    sampler: dream::texture::SamplerDesc::default(),
                                    mip_levels: Some(1),
                                },
                            ));
                        }
                        animating = true;
                        let max_w = (screen.w - 96.0).max(240.0);
                        let max_h = (screen.h - 96.0).max(180.0);
                        let scale = (max_w / iw as f32).min(max_h / ih as f32).min(1.0);
                        let dw = (iw as f32 * scale).round();
                        let dh = (ih as f32 * scale).round();
                        let r = Rect::new(
                            ((screen.w - dw) * 0.5).round(),
                            ((screen.h - dh) * 0.5).round(),
                            dw,
                            dh,
                        );
                        (r, Some(Arc::clone(tex)))
                    } else {
                        let r = Rect::new(
                            ((screen.w - 380.0) * 0.5).round(),
                            ((screen.h - 156.0) * 0.5).round(),
                            380.0,
                            156.0,
                        );
                        (r, None)
                    }
                } else {
                    self.preview_player = None;
                    let need_load = self
                        .preview_tex
                        .as_ref()
                        .map(|(p, _, _, _)| p != &mpath)
                        .unwrap_or(true);
                    if need_load {
                        self.preview_tex = icons::load_preview_tex(gpu_ctx, &mpath)
                            .map(|(t, w, h)| (mpath.clone(), t, w, h));
                    }
                    if let Some((_, ref tex, iw, ih)) = self.preview_tex {
                        let max_w = (screen.w - 96.0).max(240.0);
                        let max_h = (screen.h - 96.0).max(180.0);
                        let scale = (max_w / iw as f32).min(max_h / ih as f32).min(1.0);
                        let dw = (iw as f32 * scale).round();
                        let dh = (ih as f32 * scale).round();
                        let r = Rect::new(
                            ((screen.w - dw) * 0.5).round(),
                            ((screen.h - dh) * 0.5).round(),
                            dw,
                            dh,
                        );
                        (r, Some(Arc::clone(tex)))
                    } else {
                        let r = Rect::new(
                            ((screen.w - 380.0) * 0.5).round(),
                            ((screen.h - 156.0) * 0.5).round(),
                            380.0,
                            156.0,
                        );
                        (r, None)
                    }
                };
                let mouse = ui.input().mouse;
                let inside = mouse.0 >= box_rect.x
                    && mouse.0 <= box_rect.x + box_rect.w
                    && mouse.1 >= box_rect.y
                    && mouse.1 <= box_rect.y + box_rect.h;
                let dismiss = ui.input().nav.cancel || (ui.input().mouse_pressed && !inside);
                {
                    let dl = ui.draw_list_mut();
                    dl.rect(screen, with_alpha(Color::rgba(0, 0, 0, 255), 0.78 * pm_e));
                }
                if self.preview_media.is_some() {
                    ui.set_input_rect(Some(box_rect));
                }
                if let Some(tex) = tex_opt {
                    let dl = ui.draw_list_mut();
                    dl.image(
                        box_rect,
                        &tex,
                        with_alpha(Color::rgba(255, 255, 255, 255), pm_e),
                    );
                } else {
                    let fname = std::path::Path::new(&mpath)
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| mpath.clone());
                    {
                        let dl = ui.draw_list_mut();
                        dl.round_rect(
                            box_rect,
                            12.0,
                            with_alpha(Color::rgba(24, 24, 24, 255), pm_e),
                        );
                        dl.round_ring(
                            box_rect,
                            12.0,
                            1.0,
                            with_alpha(Color::rgba(48, 48, 48, 255), pm_e),
                        );
                    }
                    ui.layout_root(
                        Rect::new(
                            box_rect.x + 24.0,
                            box_rect.y + 24.0,
                            box_rect.w - 48.0,
                            26.0,
                        ),
                        Style::row().fill().align(Align::Center),
                        |ui| {
                            ui.add(
                                Text::new(&fname)
                                    .role(TypeRole::Heading)
                                    .color(with_alpha(FG_TEXT, pm_e)),
                            );
                        },
                    );
                    let open_r = Rect::new(
                        box_rect.x + box_rect.w - 134.0,
                        box_rect.y + box_rect.h - 48.0,
                        110.0,
                        30.0,
                    );
                    let open_hit = hit_rect(ui, open_r);
                    if open_hit.hovered {
                        pointer_cursor = true;
                    }
                    let oh = self.anim_hover("pm_open", open_hit.hovered, dt, &mut animating);
                    {
                        let dl = ui.draw_list_mut();
                        dl.round_rect(
                            open_r,
                            7.0,
                            with_alpha(
                                lerp_color(
                                    Color::rgba(42, 42, 42, 255),
                                    Color::rgba(58, 58, 58, 255),
                                    oh,
                                ),
                                pm_e,
                            ),
                        );
                    }
                    ui.layout_root(
                        open_r,
                        Style::row()
                            .fill()
                            .align(Align::Center)
                            .justify(Justify::Center),
                        |ui| {
                            ui.add(
                                Text::new("Open video")
                                    .role(TypeRole::Body)
                                    .color(with_alpha(FG_TEXT, pm_e)),
                            );
                        },
                    );
                    if open_hit.clicked && self.preview_media.is_some() {
                        let _ = std::process::Command::new("cmd")
                            .args(["/C", "start", "", &mpath])
                            .spawn();
                        self.preview_media = None;
                    }
                }
                if dismiss && self.preview_media.is_some() {
                    self.preview_media = None;
                }
            }
        } else if self.preview_player.is_some() {
            self.preview_player = None;
        }

        if pointer_cursor {
            ui.set_cursor(UiCursor::Pointer);
        }
        ui.set_input_rect(None);

        if self.confirm_delete.is_none() && self.confirm_delete_t <= 0.001 {
            self.confirm_delete_ghost = None;
        }
        if self.context_menu.is_none() && self.context_menu_t <= 0.001 {
            self.context_menu_ghost = None;
        }
        if self.preview_media.is_none() && self.preview_media_t <= 0.001 {
            self.preview_media_ghost = None;
            self.preview_player = None;
        }

        if self.thread_selection_dirty {
            self.thread_selection_dirty = false;
            let _ = self.store.save();
        }

        if animating {
            cx.request_animation_frame();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        InlineKind, TRANSPARENT, TextPoint, activity_tail_preview, advance_fade,
        assistant_inline_items, format_inline_file_size, inline_file_tile_label, inline_image_fit,
        inline_kind, inline_meta_line, modal_layer_active, pane_typing_should_focus_composer,
        resolve_thread_selection, selection_text_between, split_retracted_reply, with_alpha,
    };
    use crate::config::{AppConfig, ProviderConfig};
    use crate::store::{ChatAttachment, StoredMessage};
    use dream::ui::Color;

    #[test]
    fn alpha_scaling_keeps_transparent_fields_transparent_and_composes_fades() {
        let clear = with_alpha(TRANSPARENT, 1.0);
        assert_eq!((clear.r, clear.g, clear.b, clear.a), (0, 0, 0, 0));
        let half = with_alpha(Color::rgba(10, 20, 30, 128), 0.5);
        assert_eq!(half.a, 64);
        assert_eq!(with_alpha(Color::rgba(10, 20, 30, 255), 0.5).a, 128);
        let nested = with_alpha(with_alpha(Color::rgba(237, 237, 237, 255), 0.5), 0.5);
        assert_eq!(nested.a, 64);
    }

    #[test]
    fn thread_selection_resolves_provider_model_and_reasoning_independently() {
        fn model(id: &str, levels: &[&str]) -> crate::config::ModelSpec {
            crate::config::ModelSpec {
                id: id.into(),
                display_name: None,
                reasoning_levels: levels.iter().map(|l| (*l).into()).collect(),
                enabled: true,
                modalities: None,
                context_window: None,
                max_output_tokens: None,
            }
        }
        fn provider(name: &str, models: Vec<crate::config::ModelSpec>) -> ProviderConfig {
            ProviderConfig {
                display_name: name.into(),
                base_url: "http://127.0.0.1:1/v1".into(),
                api_key: None,
                models,
                lifecycle: None,
                inline_tools: false,
            }
        }
        let config = AppConfig {
            providers: vec![
                provider(
                    "Alpha",
                    vec![
                        model("a1", &["off", "high"]),
                        model("a2", &["off", "low", "high", "xhigh"]),
                    ],
                ),
                provider("Beta", vec![model("b1", &["off", "low"])]),
            ],
            default_provider: Some("Beta".into()),
            default_model: Some("b1".into()),
            default_reasoning_level: Some("low".into()),
            ..AppConfig::default()
        };
        assert_eq!(
            resolve_thread_selection(&config, Some("Alpha"), Some("a2"), Some("xhigh")),
            (0, 1, 3)
        );
        assert_eq!(
            resolve_thread_selection(&config, Some("Beta"), Some("b1"), Some("low")),
            (1, 0, 1)
        );
        // Unsaved/legacy threads use defaults, not whichever thread was last viewed.
        assert_eq!(
            resolve_thread_selection(&config, None, None, None),
            (1, 0, 1)
        );
        // Stale references fall back cleanly instead of panicking.
        assert_eq!(
            resolve_thread_selection(
                &config,
                Some("Removed provider"),
                Some("missing-model"),
                Some("made-up")
            ),
            (1, 0, 1)
        );
    }

    #[test]
    fn retracts_only_pre_final_narration_and_step_separator() {
        let streamed = "Let me inspect that file first.\n\nHere is the actual answer.";
        let obsolete = "Let me inspect that file first.".len() + 2;
        let (interim, final_reply) = split_retracted_reply(streamed, obsolete).unwrap();
        assert_eq!(interim, "Let me inspect that file first.");
        assert_eq!(final_reply, "Here is the actual answer.");
        // Multiple work-in-progress notes all live in the retracted ghost.
        let streamed = "Checking A…\n\nNow checking B…\n\nDone: B was the cause.";
        let obsolete = "Checking A…\n\nNow checking B…".len() + 2;
        let (interim, final_reply) = split_retracted_reply(streamed, obsolete).unwrap();
        assert_eq!(interim, "Checking A…\n\nNow checking B…");
        assert_eq!(final_reply, "Done: B was the cause.");
    }

    #[test]
    fn no_narration_means_no_retraction_and_multibyte_safe() {
        assert_eq!(split_retracted_reply("Final only.", 0), None);
        // Even a bogus mid-codepoint offset is clamped to a char boundary.
        let text = "ééfinal";
        assert_eq!(split_retracted_reply(text, 1), None);
        let (interim, final_reply) = split_retracted_reply(text, 3).unwrap();
        assert_eq!(interim, "é");
        assert_eq!(final_reply, "éfinal");
    }

    #[test]
    fn modal_fades_reverse_continuously_and_reach_exact_ends() {
        let mut t = 0.0;
        let mut animating = false;
        advance_fade(&mut t, true, 0.03, 0.12, 0.09, &mut animating);
        assert!(t > 0.0 && t < 1.0);
        let before = t;
        advance_fade(&mut t, false, 0.03, 0.12, 0.09, &mut animating);
        assert!(
            t < before,
            "reversing mid-fade keeps moving from current opacity"
        );
        for _ in 0..30 {
            advance_fade(&mut t, false, 0.03, 0.12, 0.09, &mut animating);
        }
        assert_eq!(t, 0.0);
        for _ in 0..30 {
            advance_fade(&mut t, true, 0.03, 0.12, 0.09, &mut animating);
        }
        assert_eq!(t, 1.0);
    }

    #[test]
    fn modal_input_layers_stay_blocked_until_fade_out_finishes() {
        assert!(modal_layer_active(false, 0.2));
        assert!(!modal_layer_active(false, 0.0));
        assert!(modal_layer_active(true, 0.0));
    }

    #[test]
    fn typing_focuses_composer_only_from_an_eligible_main_pane_context() {
        // Unfocused main pane in a thread, typing -> focus.
        assert!(pane_typing_should_focus_composer(
            false, true, false, true, true
        ));
        // Already focused / no typing / no thread / focus elsewhere / modal open -> no change.
        assert!(!pane_typing_should_focus_composer(
            true, true, false, true, true
        ));
        assert!(!pane_typing_should_focus_composer(
            false, true, false, false, true
        ));
        assert!(!pane_typing_should_focus_composer(
            false, true, false, true, false
        ));
        assert!(!pane_typing_should_focus_composer(
            false, false, false, true, true
        ));
        assert!(!pane_typing_should_focus_composer(
            false, true, true, true, true
        ));
    }

    #[test]
    fn active_activity_preview_uses_only_the_latest_words() {
        assert_eq!(activity_tail_preview("Read a file"), "Read a file");
        let long = "one two three four five six seven eight nine ten\nRead report.txt";
        assert_eq!(
            activity_tail_preview(long),
            "…five six seven eight nine ten Read report.txt"
        );
        assert_eq!(activity_tail_preview(" \n \t "), "");
    }

    fn selectable_line(text: &str) -> super::markdown::SelectableLine {
        super::markdown::SelectableLine {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 20.0,
            text: text.to_string(),
            chunks: Vec::new(),
        }
    }

    #[test]
    fn text_selection_copies_exact_lines_ranges_and_handles_reverse_and_unicode() {
        let lines = vec![
            selectable_line("Hello world"),
            selectable_line("Second line"),
            selectable_line("héllo third"),
        ];
        let p = |line, byte| TextPoint { line, byte };
        // Within one line, partial words included.
        assert_eq!(selection_text_between(&lines, p(0, 0), p(0, 5)), "Hello");
        assert_eq!(selection_text_between(&lines, p(0, 6), p(0, 11)), "world");
        // Across visual lines.
        assert_eq!(
            selection_text_between(&lines, p(0, 0), p(1, 6)),
            "Hello world\nSecond"
        );
        // Reverse drag (bottom-right to top-left) yields the same text.
        assert_eq!(
            selection_text_between(&lines, p(2, 12), p(1, 7)),
            "line\nhéllo third"
        );
        // Collapsed caret copies nothing. Multibyte prefixes stay on boundaries.
        assert_eq!(selection_text_between(&lines, p(1, 3), p(1, 3)), "");
        assert_eq!(selection_text_between(&lines, p(2, 0), p(2, 2)), "h");
        assert_eq!(selection_text_between(&lines, p(2, 0), p(2, 3)), "hé");
    }

    #[test]
    fn inline_image_fit_preserves_aspect_within_the_media_box() {
        // Landscape 16:9 fills the 420px assistant width and keeps its ratio.
        let (w, h) = inline_image_fit(1200, 675, 420.0, 320.0);
        assert_eq!((w, h), (420.0, 236.0));
        // Portrait is height-limited instead of overflowing the 320px cap.
        let (w, h) = inline_image_fit(600, 900, 420.0, 320.0);
        assert_eq!(h, 320.0);
        assert!((w - 213.0).abs() <= 1.0, "portrait width {w}");
        assert!(w <= 420.0 && h <= 320.0);
        // Small images are never upscaled or blurred.
        assert_eq!(inline_image_fit(64, 48, 420.0, 320.0), (64.0, 48.0));
        // Extreme panoramas stay legible and inside the box.
        let (w, h) = inline_image_fit(4000, 100, 420.0, 320.0);
        assert_eq!((w, h), (420.0, 28.0));
        let (w, h) = inline_image_fit(100, 4000, 420.0, 320.0);
        assert_eq!((w, h), (28.0, 320.0));
        // Degenerate dimensions never produce a zero-sized/NaN rect.
        let (w, h) = inline_image_fit(0, 0, 420.0, 320.0);
        assert!(w >= 1.0 && h >= 1.0 && w <= 420.0 && h <= 320.0);
    }

    #[test]
    fn inline_attachment_kinds_map_to_images_videos_and_file_cards() {
        assert_eq!(inline_kind("/tmp/photo.png"), InlineKind::Image);
        assert_eq!(inline_kind("/tmp/photo.JPG"), InlineKind::Image);
        assert_eq!(inline_kind("/tmp/anim.gif"), InlineKind::Image);
        assert_eq!(inline_kind("/tmp/clip.mp4"), InlineKind::Video);
        assert_eq!(inline_kind("/tmp/clip.webm"), InlineKind::Video);
        assert_eq!(inline_kind("/tmp/notes.md"), InlineKind::File);
        assert_eq!(inline_kind("/tmp/report.pdf"), InlineKind::File);
        assert_eq!(inline_kind("/tmp/voice.mp3"), InlineKind::File);
        assert_eq!(inline_kind("/tmp/archive.xyz"), InlineKind::File);
    }

    #[test]
    fn assistant_inline_items_keeps_shared_order_and_skips_duplicate_or_user_files() {
        let msg = StoredMessage {
            role: "assistant".into(),
            content: "done".into(),
            reasoning: String::new(),
            attachments: vec![
                "/a/one.png".into(),
                "/a/dup.png".into(),
                "/a/notes.txt".into(),
            ],
            tool_events: Vec::new(),
            chat_attachments: vec![
                ChatAttachment {
                    path: "/a/dup.png".into(),
                    caption: Some("  shared first  ".into()),
                },
                ChatAttachment {
                    path: "/a/clip.mp4".into(),
                    caption: Some("   ".into()),
                },
            ],
        };
        let items = assistant_inline_items(&msg);
        assert_eq!(
            items,
            vec![
                ("/a/dup.png".to_string(), Some("shared first".to_string())),
                ("/a/clip.mp4".to_string(), None),
                ("/a/one.png".to_string(), None),
            ]
        );
    }

    #[test]
    fn inline_file_card_meta_and_tile_labels_are_compact() {
        assert_eq!(format_inline_file_size(512), "512 B");
        assert_eq!(format_inline_file_size(2048), "2 KB");
        assert_eq!(format_inline_file_size(5 * 1024 * 1024), "5.0 MB");
        assert_eq!(
            inline_meta_line("/tmp/report.pdf", Some(2_400_000)),
            "File · PDF · 2.3 MB"
        );
        assert_eq!(
            inline_meta_line("/tmp/voice.mp3", Some(12_000)),
            "Audio · MP3 · 12 KB"
        );
        assert_eq!(inline_file_tile_label("/tmp/report.pdf"), "PDF");
        assert_eq!(inline_file_tile_label("/tmp/voice.mp3"), "MP3");
        assert_eq!(inline_file_tile_label("/tmp/README"), "FILE");
    }
}
