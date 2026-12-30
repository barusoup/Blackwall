//! Uploaded-media handling: classification, thread-local storage, token /
//! storage optimization, video frame extraction, and data-URI encoding.
//!
//! Uploads are copied into `%APPDATA%\Blackwall\threads\<thread-id>\` so a
//! thread never depends on the user's original file still existing, and the
//! whole directory is removed when the thread (or its project) is deleted.
//! Optimization (downscaling over-large images, capping video resolution /
//! frame rate, trimming GIF frame rate) happens in place on the stored copy
//! via `ffmpeg` when available, so the copy Blackwall keeps — and sends —
//! is already the cheap one. Every optimization failure falls back to the
//! verbatim bytes: attachment handling must never fail because ffmpeg did.

use crate::config::{data_dir, ModelModalities};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Longest edge (px) an image is downscaled to before sending. Vision
/// encoders tile/crop around 512–1568px, so pixels beyond this cost tokens
/// without adding perceivable detail.
pub const MAX_IMAGE_EDGE: u32 = 1568;
/// Longest edge (px) for a video kept for native video input.
pub const MAX_VIDEO_EDGE: u32 = 1280;
/// Longest edge (px) for an animated GIF kept for sending.
pub const MAX_GIF_EDGE: u32 = 1024;
/// Longest edge (px) for a single extracted video frame.
pub const MAX_FRAME_EDGE: u32 = 1024;
/// Frame-rate caps: past these, extra frames only burn tokens.
pub const MAX_VIDEO_FPS: u32 = 24;
pub const MAX_GIF_FPS: u32 = 12;
/// Hard ceiling for inlining one file as a base64 data URI.
pub const MAX_INLINE_BYTES: u64 = 24 * 1024 * 1024;
/// Marker sidecar written next to a stored file once it has been optimized
/// (or determined to already be within caps), so later turns skip rework.
const OPT_MARKER_SUFFIX: &str = ".bw-opt";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Gif,
    Video,
    Audio,
    Text,
    Other,
}

impl MediaKind {
    pub fn is_media(self) -> bool {
        matches!(self, Self::Image | Self::Gif | Self::Video | Self::Audio)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Gif => "GIF",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Text => "text",
            Self::Other => "file",
        }
    }
}

fn extension_lower(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default()
}

/// Classify by extension first, then by magic bytes for extensionless or
/// mislabeled files.
pub fn classify(path: &Path) -> MediaKind {
    match extension_lower(path).as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff" | "avif" => {
            return MediaKind::Image
        }
        "gif" => return MediaKind::Gif,
        "mp4" | "m4v" | "webm" | "mov" | "mkv" | "avi" => return MediaKind::Video,
        "mp3" | "wav" | "ogg" | "oga" | "flac" | "m4a" | "aac" | "opus" | "aif" | "aiff" => {
            return MediaKind::Audio
        }
        "txt" | "md" | "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "json" | "toml" | "yaml"
        | "yml" | "csv" | "log" | "html" | "css" | "c" | "cpp" | "h" | "hpp" | "go" | "java"
        | "rb" | "sh" | "ps1" => return MediaKind::Text,
        _ => {}
    }
    sniff_magic(path).unwrap_or(MediaKind::Other)
}

fn sniff_magic(path: &Path) -> Option<MediaKind> {
    use std::io::Read;
    let mut head = [0u8; 16];
    let mut f = fs::File::open(path).ok()?;
    let n = f.read(&mut head).ok()?;
    let b = &head[..n];
    if b.len() >= 8 && b[..8] == [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a] {
        return Some(MediaKind::Image);
    }
    if b.len() >= 3 && b[0] == 0xff && b[1] == 0xd8 && b[2] == 0xff {
        return Some(MediaKind::Image);
    }
    if b.len() >= 6 && (&b[..6] == b"GIF87a" || &b[..6] == b"GIF89a") {
        return Some(MediaKind::Gif);
    }
    if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        return Some(MediaKind::Image);
    }
    if b.len() >= 8 && &b[4..8] == b"ftyp" {
        return Some(MediaKind::Video);
    }
    if b.len() >= 4 && b[..4] == [0x1a, 0x45, 0xdf, 0xa3] {
        return Some(MediaKind::Video);
    }
    if b.len() >= 3 && &b[..3] == b"ID3" {
        return Some(MediaKind::Audio);
    }
    None
}

pub fn mime_for(path: &Path) -> &'static str {
    match extension_lower(path).as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        "tif" | "tiff" => "image/tiff",
        "avif" => "image/avif",
        "gif" => "image/gif",
        "mp4" | "m4v" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "avi" => "video/x-msvideo",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "ogg" | "oga" => "audio/ogg",
        "flac" => "audio/flac",
        "m4a" => "audio/mp4",
        "aac" => "audio/aac",
        "opus" => "audio/opus",
        _ => match classify(path) {
            MediaKind::Image => "image/png",
            MediaKind::Gif => "image/gif",
            MediaKind::Video => "video/mp4",
            MediaKind::Audio => "audio/mpeg",
            _ => "application/octet-stream",
        },
    }
}

/// Why this attachment must be refused for a model with these modalities,
/// or `None` when it may be attached. Text/other files are always allowed
/// (they ride along as text snippets); media needs the matching input.
pub fn block_reason(kind: MediaKind, modalities: &ModelModalities, file_name: &str) -> Option<String> {
    match kind {
        MediaKind::Image if !modalities.image => Some(format!(
            "\u{201c}{file_name}\u{201d} is an image, but the selected model ({}) can't view images. Pick or enable a vision-capable model in Settings, then attach it.",
            modalities.label()
        )),
        MediaKind::Gif if !modalities.supports_animated() => Some(format!(
            "\u{201c}{file_name}\u{201d} is an animated GIF, but the selected model ({}) can't view images or video. Pick or enable a model with image or video input in Settings, then attach it.",
            modalities.label()
        )),
        MediaKind::Video if !modalities.supports_animated() => Some(format!(
            "\u{201c}{file_name}\u{201d} is a video, but the selected model ({}) can't view images or video. Pick or enable a model with image or video input in Settings, then attach it.",
            modalities.label()
        )),
        MediaKind::Audio if !modalities.audio => Some(format!(
            "\u{201c}{file_name}\u{201d} is audio, but the selected model ({}) can't take audio input. Pick or enable an audio-capable model in Settings, then attach it.",
            modalities.label()
        )),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Thread-local storage
// ---------------------------------------------------------------------------

fn sanitize_id(id: &str) -> String {
    let cleaned: String = id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        // Dots are excluded above, so "." / ".." can never survive as a
        // path component.
        .collect();
    if cleaned.is_empty() {
        "unknown".to_string()
    } else {
        cleaned
    }
}

pub fn threads_root() -> PathBuf {
    data_dir().join("threads")
}

pub fn thread_attachments_dir(thread_id: &str) -> PathBuf {
    threads_root().join(sanitize_id(thread_id)).join("attachments")
}

fn draft_dir() -> PathBuf {
    threads_root().join("_draft")
}

/// True when `path` lives somewhere Blackwall manages attachment storage.
pub fn is_managed_path(path: &Path) -> bool {
    let root = threads_root();
    path.starts_with(&root)
}

fn unique_stored_name(src: &Path) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let stem_raw = src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let stem: String = stem_raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    let stem = if stem.is_empty() { "file".to_string() } else { stem };
    let ext = extension_lower(src);
    if ext.is_empty() {
        format!("att-{nanos:x}-{stem}")
    } else {
        format!("att-{nanos:x}-{stem}.{ext}")
    }
}

fn copy_into(dir: &Path, src: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create attachment dir: {e}"))?;
    let dest = dir.join(unique_stored_name(src));
    fs::copy(src, &dest).map_err(|e| format!("store attachment copy: {e}"))?;
    Ok(dest)
}

/// Copy `src` into the given thread's managed attachment storage and return
/// the stored path. Idempotent for files already stored for this thread.
pub fn store_attachment(thread_id: &str, src: &Path) -> Result<PathBuf, String> {
    let dir = thread_attachments_dir(thread_id);
    if src.starts_with(&dir) && src.is_file() {
        return Ok(src.to_path_buf());
    }
    copy_into(&dir, src)
}

/// Copy into staging storage when no thread exists yet (the draft is adopted
/// into the real thread directory at send time).
pub fn store_draft(src: &Path) -> Result<PathBuf, String> {
    if is_managed_path(src) && src.is_file() {
        return Ok(src.to_path_buf());
    }
    copy_into(&draft_dir(), src)
}

/// Ensure `path` lives under `thread_id`'s attachment dir, moving it out of
/// draft staging when needed. Verbatim user files are copied in. Falls back
/// to the original path (with `Err`) when the move/copy fails.
pub fn adopt_into_thread(thread_id: &str, path: &Path) -> Result<PathBuf, String> {
    let dir = thread_attachments_dir(thread_id);
    if path.starts_with(&dir) {
        return Ok(path.to_path_buf());
    }
    fs::create_dir_all(&dir).map_err(|e| format!("create attachment dir: {e}"))?;
    let dest = dir.join(path.file_name().unwrap_or_default());
    let dest = if dest.exists() {
        dir.join(unique_stored_name(path))
    } else {
        dest
    };
    if is_managed_path(path) {
        // Same-volume rename is near-free; fall back to copy+delete.
        if fs::rename(path, &dest).is_ok() {
            // Move any optimization marker / frames cache along. Best effort:
            // a stale marker for a *different* file must not survive.
            let marker = sidecar(path, OPT_MARKER_SUFFIX);
            if marker.exists() {
                let _ = fs::rename(&marker, sidecar(&dest, OPT_MARKER_SUFFIX));
            }
            return Ok(dest);
        }
        fs::copy(path, &dest).map_err(|e| format!("adopt attachment: {e}"))?;
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(sidecar(path, OPT_MARKER_SUFFIX));
        Ok(dest)
    } else {
        fs::copy(path, &dest).map_err(|e| format!("adopt attachment: {e}"))?;
        Ok(dest)
    }
}

fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// Delete a managed stored file (and its marker/frames), ignoring errors.
/// Files outside managed storage are never touched.
pub fn remove_managed_file(path: &Path) {
    if !is_managed_path(path) {
        return;
    }
    let _ = fs::remove_file(path);
    let _ = fs::remove_file(sidecar(path, OPT_MARKER_SUFFIX));
    let frames = sidecar(path, ".frames");
    if frames.is_dir() {
        let _ = fs::remove_dir_all(&frames);
    }
}

/// Remove a deleted thread's whole storage directory.
pub fn delete_thread_storage(thread_id: &str) {
    let dir = threads_root().join(sanitize_id(thread_id));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
}

/// Delete storage belonging to threads that no longer exist (crash leftovers,
/// pre-cleanup deletions). Draft staging is always cleared: pending composer
/// attachments do not survive a restart.
pub fn prune_orphans(live_thread_ids: &HashSet<String>) {
    let root = threads_root();
    let Ok(entries) = fs::read_dir(&root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if (name == "_draft" || !live_thread_ids.contains(&name))
            && entry.path().is_dir() {
                let _ = fs::remove_dir_all(entry.path());
            }
    }
}

// ---------------------------------------------------------------------------
// ffmpeg helpers (best effort; absent ffmpeg degrades to verbatim copies)
// ---------------------------------------------------------------------------

fn hidden(mut cmd: Command) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

pub fn ffmpeg_available() -> bool {
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    hidden(cmd)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

pub fn probe_dimensions(path: &Path) -> Option<(u32, u32)> {
    let out = hidden(Command::new("ffprobe"))
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
        ])
        .arg(path)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut parts = text.trim().split('x');
    let w: u32 = parts.next()?.trim().parse().ok()?;
    let h: u32 = parts.next()?.trim().parse().ok()?;
    (w > 0 && h > 0).then_some((w, h))
}

pub fn probe_duration_secs(path: &Path) -> Option<f64> {
    let out = hidden(Command::new("ffprobe"))
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse::<f64>().ok()
}

fn run_ffmpeg(args: &[String]) -> bool {
    hidden(Command::new("ffmpeg"))
        .args(["-y", "-v", "error"])
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .stdin(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn has_alpha(path: &Path) -> bool {
    let out = hidden(Command::new("ffprobe"))
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=pix_fmt",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .ok();
    match out {
        Some(o) => {
            let t = String::from_utf8_lossy(&o.stdout).to_ascii_lowercase();
            t.contains("rgba") || t.contains("yuva") || t.contains("argb") || t.contains("abgr")
        }
        None => false,
    }
}

fn scale_vf(max_edge: u32) -> String {
    format!(
        "scale='min({max_edge},iw)':'min({max_edge},ih)':force_original_aspect_ratio=decrease:flags=lanczos"
    )
}

/// Optimize a stored upload in place (downscale / re-encode) the first time
/// it is sent, then leave it alone. Returns the usable path — the stored
/// path itself, optimized or verbatim. Never fails: any ffmpeg problem
/// leaves the original bytes untouched.
pub fn optimize_stored(path: &Path) -> PathBuf {
    let kind = classify(path);
    if !kind.is_media() {
        return path.to_path_buf();
    }
    // Only Blackwall-owned copies are ever rewritten. Legacy threads may
    // still point at the user's original files; those are sent verbatim
    // rather than destructively downscaled or littered with sidecars.
    if !is_managed_path(path) {
        return path.to_path_buf();
    }
    let marker = sidecar(path, OPT_MARKER_SUFFIX);
    if marker.exists() {
        return path.to_path_buf();
    }
    let finish = |kept: bool| {
        if kept {
            let _ = fs::write(&marker, b"v1");
        }
        path.to_path_buf()
    };

    let dims = probe_dimensions(path);
    let (max_edge, needs_scale) = match kind {
        MediaKind::Image => (
            MAX_IMAGE_EDGE,
            dims.map(|(w, h)| w.max(h) > MAX_IMAGE_EDGE).unwrap_or(false),
        ),
        MediaKind::Gif => (
            MAX_GIF_EDGE,
            dims.map(|(w, h)| w.max(h) > MAX_GIF_EDGE).unwrap_or(true),
        ),
        MediaKind::Video => (
            MAX_VIDEO_EDGE,
            dims.map(|(w, h)| w.max(h) > MAX_VIDEO_EDGE).unwrap_or(true),
        ),
        _ => return path.to_path_buf(),
    };
    // Stills already within caps: their pixels already cost the minimum, and
    // re-encoding would only risk quality. (Byte size is not token size.)
    if kind == MediaKind::Image && !needs_scale {
        return finish(true);
    }
    if !ffmpeg_available() {
        return finish(true);
    }

    let src = path.to_string_lossy().into_owned();
    let ext = extension_lower(path);
    let tmp = sidecar(path, &format!(".tmp.{ext}"));
    let tmp_s = tmp.to_string_lossy().into_owned();

    let (args, keep_if_not_smaller): (Vec<String>, bool) = match kind {
        MediaKind::Image => {
            let alpha = has_alpha(path);
            let mut vf = scale_vf(max_edge);
            let codec: Vec<String> = match (ext.as_str(), alpha) {
                ("png", true) => vec!["-c:v".into(), "png".into()],
                ("png", false) => vec!["-c:v".into(), "png".into()],
                ("webp", _) => vec!["-c:v".into(), "libwebp".into(), "-q:v".into(), "85".into()],
                ("bmp", _) => {
                    vf = format!("format=rgb24,{}", scale_vf(max_edge));
                    vec!["-c:v".into(), "mjpeg".into(), "-q:v".into(), "3".into()]
                }
                _ => vec!["-c:v".into(), "mjpeg".into(), "-q:v".into(), "3".into()],
            };
            (
                append_codec(
                    vec![
                        "-i".into(),
                        src.clone(),
                        "-frames:v".into(),
                        "1".into(),
                        "-vf".into(),
                        vf,
                    ],
                    codec,
                    &tmp_s,
                ),
                false,
            )
        }
        MediaKind::Gif => (
            vec![
                "-i".into(),
                src.clone(),
                "-vf".into(),
                format!("fps={MAX_GIF_FPS},{}", scale_vf(max_edge)),
                "-q:v".into(),
                "4".into(),
                tmp_s.clone(),
            ],
            false,
        ),
        MediaKind::Video => {
            let codec: Vec<String> = match ext.as_str() {
                "webm" => vec![
                    "-c:v".into(),
                    "libvpx-vp9".into(),
                    "-b:v".into(),
                    "0".into(),
                    "-crf".into(),
                    "30".into(),
                ],
                "avi" => vec![
                    "-c:v".into(),
                    "mpeg4".into(),
                    "-q:v".into(),
                    "4".into(),
                ],
                _ => vec![
                    "-c:v".into(),
                    "libx264".into(),
                    "-crf".into(),
                    "23".into(),
                    "-preset".into(),
                    "veryfast".into(),
                    "-movflags".into(),
                    "+faststart".into(),
                ],
            };
            (
                append_codec(
                    vec![
                        "-i".into(),
                        src.clone(),
                        "-an".into(),
                        "-vf".into(),
                        format!("fps={MAX_VIDEO_FPS},{}", scale_vf(max_edge)),
                    ],
                    codec,
                    &tmp_s,
                ),
                false,
            )
        }
        _ => return finish(true),
    };

    if !run_ffmpeg(&args) || !tmp.is_file() {
        let _ = fs::remove_file(&tmp);
        return finish(true);
    }
    let new_len = fs::metadata(&tmp).map(|m| m.len()).unwrap_or(u64::MAX);
    let old_len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    // Keep the optimized bytes when smaller (the normal case for over-cap
    // media). When not smaller, the original is already lean; keep it.
    let accept = new_len < old_len || keep_if_not_smaller;
    if accept {
        if fs::rename(&tmp, path).is_err() {
            // Dest may be locked (preview player); try copy over.
            let _ = fs::copy(&tmp, path);
            let _ = fs::remove_file(&tmp);
        }
    } else {
        let _ = fs::remove_file(&tmp);
    }
    finish(true)
}

fn append_codec(mut pre: Vec<String>, codec: Vec<String>, out: &str) -> Vec<String> {
    pre.extend(codec);
    pre.push(out.to_string());
    pre
}

// ---------------------------------------------------------------------------
// Video/GIF frame extraction (the "view by frame" path)
// ---------------------------------------------------------------------------

pub struct ExtractedFrame {
    pub path: PathBuf,
    pub time_secs: f64,
}

/// Evenly spaced timestamps in `[start, end)`; `end` defaults to duration.
pub fn frame_times(duration: f64, start: f64, end: Option<f64>, count: usize) -> Vec<f64> {
    let count = count.clamp(1, 24);
    let end = end.unwrap_or(duration).min(duration).max(start);
    if duration <= 0.0 || end <= start {
        return vec![start.max(0.0)];
    }
    let span = end - start;
    if count == 1 {
        return vec![start + span * 0.5];
    }
    (0..count)
        .map(|i| start + span * (i as f64 + 0.5) / count as f64)
        .collect()
}

fn frames_dir_for(media_path: &Path, start: u64, end: u64, count: usize) -> PathBuf {
    // Keyed under the stored file so it lives/dies with the thread storage.
    // Unmanaged (legacy/original) files get a temp cache instead of a
    // sidecar directory next to the user's file.
    let base = if is_managed_path(media_path) {
        sidecar(media_path, ".frames")
    } else {
        let stem = media_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("media");
        let clean: String = stem
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        std::env::temp_dir()
            .join("blackwall-frames")
            .join(format!("{clean}-{}", media_path.display().to_string().len()))
    };
    base.join(format!("{start}-{end}-{count}"))
}

/// Extract stills at `times` into a per-file cache directory (reused across
/// identical requests). Each frame is downscaled to at most
/// [`MAX_FRAME_EDGE`] and JPEG-encoded to keep token cost sane.
pub fn extract_frames(
    media_path: &Path,
    times: &[f64],
    start: f64,
    end: f64,
    count: usize,
) -> Result<Vec<ExtractedFrame>, String> {
    if !ffmpeg_available() {
        return Err("ffmpeg is not available, so video frames cannot be extracted".into());
    }
    let dir = frames_dir_for(media_path, (start * 10.0) as u64, (end * 10.0) as u64, count);
    fs::create_dir_all(&dir).map_err(|e| format!("create frames dir: {e}"))?;
    let src = media_path.to_string_lossy().into_owned();
    let mut out = Vec::new();
    for (i, &t) in times.iter().enumerate() {
        let dest = dir.join(format!("frame-{i:03}.jpg"));
        if !dest.is_file() {
            let args: Vec<String> = vec![
                "-ss".into(),
                format!("{t:.3}"),
                "-i".into(),
                src.clone(),
                "-frames:v".into(),
                "1".into(),
                "-vf".into(),
                scale_vf(MAX_FRAME_EDGE),
                "-q:v".into(),
                "3".into(),
                dest.to_string_lossy().into_owned(),
            ];
            if !run_ffmpeg(&args) {
                return Err(format!("ffmpeg failed to extract frame at {t:.1}s"));
            }
        }
        out.push(ExtractedFrame {
            path: dest,
            time_secs: t,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64[(n >> 18) as usize & 63] as char);
        out.push(B64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { B64[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64[n as usize & 63] as char } else { '=' });
    }
    out
}

pub fn data_uri_for(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(format!(
        "data:{};base64,{}",
        mime_for(path),
        base64_encode(&bytes)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelModalities;

    #[test]
    fn classify_by_extension_and_magic() {
        assert_eq!(classify(Path::new("a.PNG")), MediaKind::Image);
        assert_eq!(classify(Path::new("a.gif")), MediaKind::Gif);
        assert_eq!(classify(Path::new("a.mp4")), MediaKind::Video);
        assert_eq!(classify(Path::new("a.md")), MediaKind::Text);
        assert_eq!(classify(Path::new("a.bin")), MediaKind::Other);

        let dir = std::env::temp_dir().join(format!(
            "bw_media_magic_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("noext");
        fs::write(&p, b"\x89PNG\r\n\x1a\nxxxx").unwrap();
        assert_eq!(classify(&p), MediaKind::Image);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn block_reason_respects_modalities() {
        let text = ModelModalities::text_only();
        assert!(block_reason(MediaKind::Image, &text, "x.png").is_some());
        assert!(block_reason(MediaKind::Video, &text, "x.mp4").is_some());
        assert!(block_reason(MediaKind::Gif, &text, "x.gif").is_some());
        assert!(block_reason(MediaKind::Text, &text, "x.txt").is_none());

        let image_model = ModelModalities { text: true, image: true, video: false, audio: false };
        assert!(block_reason(MediaKind::Image, &image_model, "x.png").is_none());
        // Image models may view video via extracted frames.
        assert!(block_reason(MediaKind::Video, &image_model, "x.mp4").is_none());
        assert!(block_reason(MediaKind::Gif, &image_model, "x.gif").is_none());
    }

    #[test]
    fn base64_matches_known_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"hello world"), "aGVsbG8gd29ybGQ=");
    }

    #[test]
    fn frame_times_are_centered_and_clamped() {
        let t = frame_times(100.0, 0.0, None, 4);
        assert_eq!(t.len(), 4);
        assert!((t[0] - 12.5).abs() < 0.01);
        assert!((t[3] - 87.5).abs() < 0.01);
        assert_eq!(frame_times(10.0, 20.0, None, 3), vec![20.0]);
        assert_eq!(frame_times(0.0, 0.0, None, 8).len(), 1);
    }

    #[test]
    fn sanitize_keeps_ids_stable() {
        assert_eq!(sanitize_id("thr-abc_12"), "thr-abc_12");
        assert_eq!(sanitize_id("../evil"), "___evil");
        assert_eq!(sanitize_id(".."), "__");
    }
}
