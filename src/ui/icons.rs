use dream::gfx::GpuContext;
use dream::texture::{GpuTexture, SamplerDesc, TextureFormat, TextureOptions, decode_rgba8};
use dream::ui::draw::DrawList;
use dream::ui::{Color, Rect};
use std::sync::Arc;

/// Smooth symmetric cubic ease-in-out for balanced open/close motion.
pub fn ease_in_out_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        4.0 * t * t * t
    } else {
        1.0 - (-2.0 * t + 2.0).powi(3) * 0.5
    }
}

/// Smooth rotating segmented spinner (classic 8-spoke fading trail).
/// Crisp GPU-drawn chevron rotated smoothly from right (0.0) to down (1.0).
pub fn draw_chevron(dl: &mut DrawList, center: (f32, f32), size: f32, color: Color, progress: f32) {
    let ang = progress.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
    let (sa, ca) = ang.sin_cos();
    let arm = size * 0.24;
    let sw = 1.45;
    let rot = |x: f32, y: f32| (center.0 + x * ca - y * sa, center.1 + x * sa + y * ca);
    let a = rot(-arm * 0.5, -arm);
    let b = rot(arm * 0.5, 0.0);
    let c = rot(-arm * 0.5, arm);
    dl.line(a, b, sw, color);
    dl.line(b, c, sw, color);
    let cap_r = sw * 0.44;
    dl.circle(a, cap_r, color, 8);
    dl.circle(b, cap_r, color, 8);
    dl.circle(c, cap_r, color, 8);
}

/// Crisp vector chat bubble outline centered inside `rect`.
pub fn draw_chat_bubble(dl: &mut DrawList, center: (f32, f32), size: f32, color: Color) {
    let sw = (size * 0.085).clamp(1.2, 2.1);
    let w = size * 0.80;
    let h = size * 0.62;
    let x0 = center.0 - w * 0.5;
    let y0 = center.1 - h * 0.54;
    let x1 = x0 + w;
    let y1 = y0 + h;
    let r = (size * 0.14).max(2.0);
    // Top, right, left edges with rounded corner dots
    dl.line((x0 + r, y0), (x1 - r, y0), sw, color);
    dl.line((x1, y0 + r), (x1, y1 - r), sw, color);
    dl.line((x0, y0 + r), (x0, y1 - r), sw, color);
    // Bottom edge with small speech tail on the lower left
    let tx0 = x0 + w * 0.22;
    let tx1 = x0 + w * 0.42;
    let tip = (x0 + w * 0.18, y1 + size * 0.16);
    dl.line((x0 + r, y1), (tx0, y1), sw, color);
    dl.line((tx0, y1), tip, sw, color);
    dl.line(tip, (tx1, y1), sw, color);
    dl.line((tx1, y1), (x1 - r, y1), sw, color);
    // Smooth corner curves approximated with short segments
    let segs = 4;
    for &(cx, cy, a0) in &[
        (x0 + r, y0 + r, std::f32::consts::PI),
        (x1 - r, y0 + r, -std::f32::consts::FRAC_PI_2),
        (x1 - r, y1 - r, 0.0),
        (x0 + r, y1 - r, std::f32::consts::FRAC_PI_2),
    ] {
        let mut prev = (cx + a0.cos() * r, cy + a0.sin() * r);
        for i in 1..=segs {
            let a = a0 + (i as f32 / segs as f32) * std::f32::consts::FRAC_PI_2;
            let cur = (cx + a.cos() * r, cy + a.sin() * r);
            dl.line(prev, cur, sw, color);
            prev = cur;
        }
    }
}

pub fn draw_spinner(dl: &mut DrawList, center: (f32, f32), radius: f32, color: Color, phase: f32) {
    const SPOKES: usize = 8;
    let r_in = radius * 0.48;
    let r_out = radius;
    let sw = (radius * 0.24).max(1.25);
    for i in 0..SPOKES {
        let ang = (i as f32 / SPOKES as f32) * std::f32::consts::TAU;
        // Trail phase rotates clockwise continuously
        let rel = ((phase / std::f32::consts::TAU) * SPOKES as f32 - i as f32)
            .rem_euclid(SPOKES as f32)
            / SPOKES as f32;
        let alpha = (0.18 + 0.82 * (1.0 - rel).powf(1.6)).clamp(0.0, 1.0);
        let c = Color::rgba(
            color.r,
            color.g,
            color.b,
            (color.a as f32 * alpha).round() as u8,
        );
        let (sa, ca) = ang.sin_cos();
        let p0 = (center.0 + ca * r_in, center.1 + sa * r_in);
        let p1 = (center.0 + ca * r_out, center.1 + sa * r_out);
        dl.line(p0, p1, sw, c);
        dl.circle(p1, sw * 0.46, c, 8);
        dl.circle(p0, sw * 0.46, c, 8);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelBrand {
    Qwen,
    Meta,
    Gemini,
    Claude,
    OpenAI,
    DeepSeek,
    Mistral,
    Grok,
    OpenRouter,
    Nvidia,
    Ollama,
    HuggingFace,
    OpenCode,
    CommandCode,
    Blackwall,
}

impl ModelBrand {
    /// Lab of origin for a *model*, derived only from the model id / display
    /// name — never from the provider serving it. The same model served by
    /// two providers must show the same (origin) icon under both, and a
    /// provider's own icon (e.g. Blackwall, OpenRouter) must never stand in
    /// for a model's origin. Returns `None` when the origin has no icon in
    /// the curated set or can't be recognized.
    pub fn detect(model_id: &str, display_name: Option<&str>) -> Option<Self> {
        let mut s = model_id.to_ascii_lowercase();
        if let Some(d) = display_name {
            s.push(' ');
            s.push_str(&d.to_ascii_lowercase());
        }
        let has = |needle: &str| s.contains(needle);
        if has("nvidia") || has("nemotron") {
            Some(Self::Nvidia)
        } else if has("qwen") || has("qwq") || has("qvq") {
            Some(Self::Qwen)
        } else if has("meta") || has("llama") || has("muse") {
            Some(Self::Meta)
        } else if has("gemini") || has("gemma") {
            Some(Self::Gemini)
        } else if has("claude") || has("anthropic") {
            Some(Self::Claude)
        } else if has("gpt")
            || has("openai")
            || has("chatgpt")
            || has("codex")
            || has("/o1")
            || has("/o3")
            || has("/o4")
            || has("-o1-")
            || has("-o3-")
            || has("-o4-")
            || s.starts_with("o1-")
            || s.starts_with("o3-")
            || s.starts_with("o4-")
        {
            Some(Self::OpenAI)
        } else if has("deepseek") {
            Some(Self::DeepSeek)
        } else if has("mistral")
            || has("mixtral")
            || has("pixtral")
            || has("codestral")
            || has("devstral")
            || has("magistral")
            || has("chonk")
        {
            Some(Self::Mistral)
        } else if has("grok") || has("xai") || has("x-ai") {
            Some(Self::Grok)
        } else {
            None
        }
    }

    pub fn detect_provider(display_name: &str, base_url: &str) -> Option<Self> {
        let s = format!(
            "{} {}",
            display_name.to_ascii_lowercase(),
            base_url.to_ascii_lowercase()
        );
        if s.contains("commandcode") || s.contains("command code") {
            Some(Self::CommandCode)
        } else if s.contains("opencode") || s.contains("open code") {
            Some(Self::OpenCode)
        } else if s.contains("openrouter") {
            Some(Self::OpenRouter)
        } else if s.contains("nvidia") || s.contains("nemotron") {
            Some(Self::Nvidia)
        } else if s.contains("ollama") {
            Some(Self::Ollama)
        } else if s.contains("huggingface") || s.contains("hf.co") {
            Some(Self::HuggingFace)
        } else if s.contains("anthropic") || s.contains("claude") {
            Some(Self::Claude)
        } else if s.contains("openai") || s.contains("gpt") {
            Some(Self::OpenAI)
        } else if s.contains("google") || s.contains("gemini") || s.contains("generativelanguage") {
            Some(Self::Gemini)
        } else if s.contains("meta") || s.contains("muse") {
            Some(Self::Meta)
        } else if s.contains("deepseek") {
            Some(Self::DeepSeek)
        } else if s.contains("mistral") || s.contains("chonk") {
            Some(Self::Mistral)
        } else if s.contains("x.ai") || s.contains("xai") || s.contains("grok") {
            Some(Self::Grok)
        } else if s.contains("qwen") || s.contains("dashscope") || s.contains("alibaba") {
            Some(Self::Qwen)
        } else if s.contains("blackwall") {
            Some(Self::Blackwall)
        } else {
            None
        }
    }
}

pub fn is_animated_media(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "mp4" | "webm" | "mov" | "mkv" | "avi" | "gif"
            )
        })
        .unwrap_or(false)
}

/// Silent looping video/GIF player backed by an `ffmpeg` raw RGBA pipe.
/// Kills its child process cleanly on drop.
pub struct VideoPlayer {
    pub width: u32,
    pub height: u32,
    latest: Arc<std::sync::Mutex<Option<Vec<u8>>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    child: Option<std::process::Child>,
}

impl VideoPlayer {
    pub fn start(path: &str) -> Option<Self> {
        let mut probe = std::process::Command::new("ffprobe");
        probe.args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            path,
        ]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            probe.creation_flags(0x0800_0000);
        }
        let pout = probe.output().ok()?;
        let dim_str = String::from_utf8_lossy(&pout.stdout);
        let mut parts = dim_str.trim().split('x');
        let sw: u32 = parts.next()?.parse().ok()?;
        let sh: u32 = parts.next()?.parse().ok()?;
        if sw == 0 || sh == 0 {
            return None;
        }
        let max_dim = 1440.0f32;
        let scale = (max_dim / sw.max(sh) as f32).min(1.0);
        let dw = (((sw as f32 * scale).round() as u32).max(2) + 1) & !1;
        let dh = (((sh as f32 * scale).round() as u32).max(2) + 1) & !1;
        let frame_bytes = dw as usize * dh as usize * 4;

        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.args([
            "-v",
            "error",
            "-stream_loop",
            "-1",
            "-re",
            "-i",
            path,
            "-an",
            "-vf",
            &format!("scale={dw}:{dh}:flags=lanczos,fps=30"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd.spawn().ok()?;
        let mut stdout = child.stdout.take()?;
        let latest = Arc::new(std::sync::Mutex::new(None));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let latest_bg = Arc::clone(&latest);
        let stop_bg = Arc::clone(&stop);

        std::thread::spawn(move || {
            use std::io::Read;
            let mut buf = vec![0u8; frame_bytes];
            while !stop_bg.load(std::sync::atomic::Ordering::Relaxed) {
                if stdout.read_exact(&mut buf).is_err() {
                    break;
                }
                if let Ok(mut slot) = latest_bg.lock() {
                    *slot = Some(buf.clone());
                }
            }
        });

        Some(Self {
            width: dw,
            height: dh,
            latest,
            stop,
            child: Some(child),
        })
    }

    pub fn take_frame(&self) -> Option<Vec<u8>> {
        self.latest.lock().ok()?.take()
    }
}

impl Drop for VideoPlayer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn is_video_ext(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "mp4" | "webm" | "mov" | "mkv" | "avi"
            )
        })
        .unwrap_or(false)
}

fn read_media_bytes(path: &str) -> Option<Vec<u8>> {
    if is_video_ext(path) {
        let mut cmd = std::process::Command::new("ffmpeg");
        cmd.args([
            "-y",
            "-v",
            "error",
            "-i",
            path,
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let out = cmd.output().ok()?;
        if out.status.success() && !out.stdout.is_empty() {
            return Some(out.stdout);
        }
        return None;
    }
    let ext = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())?;
    if !matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp"
    ) {
        return None;
    }
    std::fs::read(path).ok()
}

/// Cheap header-only intrinsic dimensions for common image encodings (PNG,
/// JPEG, GIF, WebP, BMP). Inline chat media uses this to reserve the exact
/// aspect-ratio box before (and without) decoding pixels, so off-screen images
/// keep a stable layout and are never decoded just to be measured.
pub fn probe_image_size(path: &str) -> Option<(u32, u32)> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    // JPEG headers (EXIF/ICC) can be sizable; 512 KiB covers normal camera
    // files without reading whole images into memory.
    let mut buf = vec![0u8; 512 * 1024];
    let mut n = 0usize;
    loop {
        match file.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => {
                n += k;
                if n == buf.len() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    probe_image_size_bytes(&buf[..n])
}

fn probe_image_size_bytes(data: &[u8]) -> Option<(u32, u32)> {
    // PNG: 8-byte signature, then IHDR length + fourcc, width/height big-endian.
    if data.len() >= 24
        && data[..8] == [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]
        && &data[12..16] == b"IHDR"
    {
        let w = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
        let h = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
        return (w > 0 && h > 0).then_some((w, h));
    }
    // GIF: logical screen descriptor holds little-endian width/height.
    if data.len() >= 10 && (&data[..6] == b"GIF87a" || &data[..6] == b"GIF89a") {
        let w = u16::from_le_bytes([data[6], data[7]]) as u32;
        let h = u16::from_le_bytes([data[8], data[9]]) as u32;
        return (w > 0 && h > 0).then_some((w, h));
    }
    // BMP: BITMAPINFOHEADER width/height are signed 32-bit LE (height may be negative).
    if data.len() >= 26 && &data[..2] == b"BM" {
        let w = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
        let h = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
        let (w, h) = (w.unsigned_abs(), h.unsigned_abs());
        return (w > 0 && h > 0).then_some((w, h));
    }
    // WebP: RIFF container; dimensions live in the first chunk.
    if data.len() >= 16 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        return probe_webp_size(data);
    }
    // JPEG: walk segments until a Start-Of-Frame marker.
    if data.len() >= 4 && data[0] == 0xff && data[1] == 0xd8 {
        return probe_jpeg_size(data);
    }
    None
}

fn probe_jpeg_size(data: &[u8]) -> Option<(u32, u32)> {
    let mut i = 2usize;
    while i + 2 <= data.len() {
        if data[i] != 0xff {
            i += 1;
            continue;
        }
        while i < data.len() && data[i] == 0xff {
            i += 1;
        }
        if i >= data.len() {
            break;
        }
        let marker = data[i];
        i += 1;
        match marker {
            // Standalone markers without a payload length.
            0xd8 | 0x01 | 0xd0..=0xd7 => continue,
            // End of image / start of scan: no frame header ahead.
            0xd9 | 0xda => break,
            _ => {}
        }
        if i + 2 > data.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
        if seg_len < 2 {
            break;
        }
        let is_sof = matches!(
            marker,
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf
        );
        if is_sof {
            // Length (2), precision (1), height (2), width (2).
            if i + 7 <= data.len() {
                let h = u16::from_be_bytes([data[i + 3], data[i + 4]]) as u32;
                let w = u16::from_be_bytes([data[i + 5], data[i + 6]]) as u32;
                return (w > 0 && h > 0).then_some((w, h));
            }
            return None;
        }
        i += seg_len;
    }
    None
}

fn probe_webp_size(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() < 20 {
        return None;
    }
    match &data[12..16] {
        // Lossy: frame tag (3) + start code (3), then 14-bit width/height.
        b"VP8 " => {
            if data.len() >= 30 {
                let w = u16::from_le_bytes([data[26], data[27]]) as u32 & 0x3fff;
                let h = u16::from_le_bytes([data[28], data[29]]) as u32 & 0x3fff;
                return (w > 0 && h > 0).then_some((w, h));
            }
            None
        }
        // Lossless: signature byte 0x2f then packed 14-bit width-1/height-1.
        b"VP8L" => {
            if data.len() >= 25 && data[20] == 0x2f {
                let b0 = data[21] as u32;
                let b1 = data[22] as u32;
                let b2 = data[23] as u32;
                let b3 = data[24] as u32;
                let w = (b0 | ((b1 & 0x3f) << 8)) + 1;
                let h = ((b1 >> 6) | (b2 << 2) | ((b3 & 0x0f) << 10)) + 1;
                return (w > 0 && h > 0).then_some((w, h));
            }
            None
        }
        // Extended: canvas width-1 / height-1 as 24-bit little-endian.
        b"VP8X" => {
            if data.len() >= 30 {
                let w =
                    (data[24] as u32 | ((data[25] as u32) << 8) | ((data[26] as u32) << 16)) + 1;
                let h =
                    (data[27] as u32 | ((data[28] as u32) << 8) | ((data[29] as u32) << 16)) + 1;
                return (w > 0 && h > 0).then_some((w, h));
            }
            None
        }
        _ => None,
    }
}

/// Decode an image or video still-frame attachment into a square center-cropped rounded-corner thumbnail texture.
pub fn load_thumb_tex(ctx: &Arc<GpuContext>, path: &str) -> Option<Arc<GpuTexture>> {
    let bytes = read_media_bytes(path)?;
    let decoded = decode_rgba8(&bytes).ok()?;
    let sw = decoded.width as usize;
    let sh = decoded.height as usize;
    if sw == 0 || sh == 0 {
        return None;
    }
    // Center-crop to square and box-average downsample for crisp, non-blocky thumbnails
    let side = sw.min(sh);
    let ox = (sw - side) / 2;
    let oy = (sh - side) / 2;
    let out_sz = 168usize;
    let mut pixels = vec![0u8; out_sz * out_sz * 4];
    let radius = 27.0f32;
    let half = out_sz as f32 * 0.5;
    for y in 0..out_sz {
        let y0 = oy + (y * side) / out_sz;
        let y1 = (oy + ((y + 1) * side) / out_sz).max(y0 + 1).min(sh);
        for x in 0..out_sz {
            let x0 = ox + (x * side) / out_sz;
            let x1 = (ox + ((x + 1) * side) / out_sz).max(x0 + 1).min(sw);
            let (mut sr, mut sg, mut sb, mut sa, mut cnt) = (0u64, 0u64, 0u64, 0u64, 0u64);
            let step_y = ((y1 - y0) / 4).max(1);
            let step_x = ((x1 - x0) / 4).max(1);
            let mut sy = y0;
            while sy < y1 {
                let mut sx = x0;
                while sx < x1 {
                    let si = (sy * sw + sx) * 4;
                    sr += decoded.pixels[si] as u64;
                    sg += decoded.pixels[si + 1] as u64;
                    sb += decoded.pixels[si + 2] as u64;
                    sa += decoded.pixels[si + 3] as u64;
                    cnt += 1;
                    sx += step_x;
                }
                sy += step_y;
            }
            let di = (y * out_sz + x) * 4;
            let px = x as f32 + 0.5 - half;
            let py = y as f32 + 0.5 - half;
            let qx = px.abs() - (half - radius);
            let qy = py.abs() - (half - radius);
            let outside =
                (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - radius;
            let corner_a = (0.5 - outside).clamp(0.0, 1.0);
            pixels[di] = (sr / cnt) as u8;
            pixels[di + 1] = (sg / cnt) as u8;
            pixels[di + 2] = (sb / cnt) as u8;
            pixels[di + 3] = (((sa / cnt) as f32) * corner_a).round() as u8;
        }
    }
    let opts = TextureOptions {
        format: TextureFormat::Srgb,
        sampler: SamplerDesc::default(),
        mip_levels: Some(1),
    };
    Some(Arc::new(GpuTexture::from_rgba8(
        ctx,
        "att/thumb",
        &pixels,
        out_sz as u32,
        out_sz as u32,
        opts,
    )))
}

/// Decode a full aspect-ratio image/gif/video-frame preview texture (capped to 1280px max edge).
pub fn load_preview_tex(ctx: &Arc<GpuContext>, path: &str) -> Option<(Arc<GpuTexture>, u32, u32)> {
    let bytes = read_media_bytes(path)?;
    let decoded = decode_rgba8(&bytes).ok()?;
    let sw = decoded.width as usize;
    let sh = decoded.height as usize;
    if sw == 0 || sh == 0 {
        return None;
    }
    let max_dim = 1920usize;
    let (dw, dh, pixels) = if sw > max_dim || sh > max_dim {
        let scale = (max_dim as f32 / sw.max(sh) as f32).min(1.0);
        let nw = ((sw as f32 * scale).round() as usize).max(1);
        let nh = ((sh as f32 * scale).round() as usize).max(1);
        let mut out = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            let fy = y as f32 * (sh as f32 - 1.0) / (nh as f32 - 1.0).max(1.0);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let ty = fy - y0 as f32;
            for x in 0..nw {
                let fx = x as f32 * (sw as f32 - 1.0) / (nw as f32 - 1.0).max(1.0);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let tx = fx - x0 as f32;
                let di = (y * nw + x) * 4;
                for c in 0..4 {
                    let p00 = decoded.pixels[(y0 * sw + x0) * 4 + c] as f32;
                    let p10 = decoded.pixels[(y0 * sw + x1) * 4 + c] as f32;
                    let p01 = decoded.pixels[(y1 * sw + x0) * 4 + c] as f32;
                    let p11 = decoded.pixels[(y1 * sw + x1) * 4 + c] as f32;
                    let top = p00 + (p10 - p00) * tx;
                    let bot = p01 + (p11 - p01) * tx;
                    out[di + c] = (top + (bot - top) * ty).round() as u8;
                }
            }
        }
        (nw as u32, nh as u32, out)
    } else {
        (decoded.width, decoded.height, decoded.pixels)
    };
    let opts = TextureOptions {
        format: TextureFormat::Srgb,
        sampler: SamplerDesc::default(),
        mip_levels: Some(1),
    };
    let tex = Arc::new(GpuTexture::from_rgba8(
        ctx,
        "att/preview",
        &pixels,
        dw,
        dh,
        opts,
    ));
    Some((tex, dw, dh))
}

fn load_srgb_png_tex(ctx: &Arc<GpuContext>, label: &str, bytes: &[u8]) -> Arc<GpuTexture> {
    let decoded = decode_rgba8(bytes).expect("valid embedded icon PNG");
    let opts = TextureOptions {
        format: TextureFormat::Srgb,
        sampler: SamplerDesc::default(),
        mip_levels: Some(1),
    };
    Arc::new(GpuTexture::from_rgba8(
        ctx,
        label,
        &decoded.pixels,
        decoded.width,
        decoded.height,
        opts,
    ))
}

fn load_png_tex(ctx: &Arc<GpuContext>, label: &str, bytes: &[u8]) -> Arc<GpuTexture> {
    let decoded = decode_rgba8(bytes).expect("valid embedded icon PNG");
    let opts = TextureOptions {
        format: TextureFormat::Linear,
        sampler: SamplerDesc::default(),
        mip_levels: Some(1),
    };
    Arc::new(GpuTexture::from_rgba8(
        ctx,
        label,
        &decoded.pixels,
        decoded.width,
        decoded.height,
        opts,
    ))
}

fn draw_tex_centered(
    dl: &mut DrawList,
    tex: &Arc<GpuTexture>,
    container: Rect,
    size: f32,
    color: Color,
) {
    let x = (container.x + (container.w - size) * 0.5).floor();
    let y = (container.y + (container.h - size) * 0.5).floor();
    dl.image(Rect::new(x, y, size, size), tex, color);
}

pub struct BrandIcons {
    qwen: Arc<GpuTexture>,
    meta: Arc<GpuTexture>,
    gemini: Arc<GpuTexture>,
    claude: Arc<GpuTexture>,
    openai: Arc<GpuTexture>,
    deepseek: Arc<GpuTexture>,
    mistral: Arc<GpuTexture>,
    grok: Arc<GpuTexture>,
    openrouter: Arc<GpuTexture>,
    nvidia: Arc<GpuTexture>,
    ollama: Arc<GpuTexture>,
    huggingface: Arc<GpuTexture>,
    opencode: Arc<GpuTexture>,
    commandcode: Arc<GpuTexture>,
    pub blackwall: Arc<GpuTexture>,
    pub brain: Arc<GpuTexture>,
    pub globe: Arc<GpuTexture>,
    pub cpu: Arc<GpuTexture>,
    /// Lucide "search" icon (ISC licensed, see assets/icons/lucide-notice.txt).
    pub search: Arc<GpuTexture>,
    pub pin: Arc<GpuTexture>,
    pub pin_filled: Arc<GpuTexture>,
    pub trash: Arc<GpuTexture>,
}

impl BrandIcons {
    pub fn load(ctx: &Arc<GpuContext>) -> Self {
        Self {
            qwen: load_png_tex(
                ctx,
                "brand/qwen",
                include_bytes!("../../assets/brands/png/qwen.png"),
            ),
            meta: load_png_tex(
                ctx,
                "brand/meta",
                include_bytes!("../../assets/brands/png/meta.png"),
            ),
            gemini: load_png_tex(
                ctx,
                "brand/gemini",
                include_bytes!("../../assets/brands/png/gemini.png"),
            ),
            claude: load_png_tex(
                ctx,
                "brand/claude",
                include_bytes!("../../assets/brands/png/claude.png"),
            ),
            openai: load_png_tex(
                ctx,
                "brand/openai",
                include_bytes!("../../assets/brands/png/openai.png"),
            ),
            deepseek: load_png_tex(
                ctx,
                "brand/deepseek",
                include_bytes!("../../assets/brands/png/deepseek.png"),
            ),
            mistral: load_png_tex(
                ctx,
                "brand/mistral",
                include_bytes!("../../assets/brands/png/mistral.png"),
            ),
            grok: load_png_tex(
                ctx,
                "brand/grok",
                include_bytes!("../../assets/brands/png/grok.png"),
            ),
            openrouter: load_png_tex(
                ctx,
                "brand/openrouter",
                include_bytes!("../../assets/brands/png/openrouter.png"),
            ),
            nvidia: load_png_tex(
                ctx,
                "brand/nvidia",
                include_bytes!("../../assets/brands/png/nvidia.png"),
            ),
            ollama: load_png_tex(
                ctx,
                "brand/ollama",
                include_bytes!("../../assets/brands/png/ollama.png"),
            ),
            huggingface: load_png_tex(
                ctx,
                "brand/huggingface",
                include_bytes!("../../assets/brands/png/huggingface.png"),
            ),
            opencode: load_png_tex(
                ctx,
                "brand/opencode",
                include_bytes!("../../assets/brands/png/opencode.png"),
            ),
            commandcode: load_png_tex(
                ctx,
                "brand/commandcode",
                include_bytes!("../../assets/brands/png/commandcode.png"),
            ),
            blackwall: load_srgb_png_tex(
                ctx,
                "brand/blackwall",
                include_bytes!("../../assets/brands/png/blackwall.png"),
            ),
            brain: load_png_tex(
                ctx,
                "ui/brain",
                include_bytes!("../../assets/icons/png/brain.png"),
            ),
            globe: load_png_tex(
                ctx,
                "ui/globe",
                include_bytes!("../../assets/icons/png/globe.png"),
            ),
            cpu: load_png_tex(
                ctx,
                "ui/cpu",
                include_bytes!("../../assets/icons/png/cpu.png"),
            ),
            search: load_png_tex(
                ctx,
                "ui/search",
                include_bytes!("../../assets/icons/png/search.png"),
            ),
            pin: load_png_tex(
                ctx,
                "ui/pin",
                include_bytes!("../../assets/icons/png/pin.png"),
            ),
            pin_filled: load_png_tex(
                ctx,
                "ui/pin-filled",
                include_bytes!("../../assets/icons/png/pin_filled.png"),
            ),
            trash: load_png_tex(
                ctx,
                "ui/trash",
                include_bytes!("../../assets/icons/png/trash.png"),
            ),
        }
    }

    pub fn draw(&self, dl: &mut DrawList, brand: ModelBrand, container: Rect, color: Color) {
        let tex = match brand {
            ModelBrand::Qwen => &self.qwen,
            ModelBrand::Meta => &self.meta,
            ModelBrand::Gemini => &self.gemini,
            ModelBrand::Claude => &self.claude,
            ModelBrand::OpenAI => &self.openai,
            ModelBrand::DeepSeek => &self.deepseek,
            ModelBrand::Mistral => &self.mistral,
            ModelBrand::Grok => &self.grok,
            ModelBrand::OpenRouter => &self.openrouter,
            ModelBrand::Nvidia => &self.nvidia,
            ModelBrand::Ollama => &self.ollama,
            ModelBrand::HuggingFace => &self.huggingface,
            ModelBrand::OpenCode => &self.opencode,
            ModelBrand::CommandCode => &self.commandcode,
            ModelBrand::Blackwall => &self.blackwall,
        };
        let draw_color = if brand == ModelBrand::Blackwall {
            Color::rgba(255, 255, 255, color.a)
        } else {
            color
        };
        let size = if brand == ModelBrand::Blackwall {
            22.0
        } else {
            16.0
        };
        draw_tex_centered(dl, tex, container, size, draw_color);
    }

    pub fn draw_ui(
        &self,
        dl: &mut DrawList,
        tex: &Arc<GpuTexture>,
        container: Rect,
        size: f32,
        color: Color,
    ) {
        draw_tex_centered(dl, tex, container, size, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_origin_comes_from_model_identity_not_provider() {
        // The built-in Blackwall provider serves an NVIDIA model: the model
        // icon must be NVIDIA, regardless of who serves it.
        assert_eq!(
            ModelBrand::detect(
                "nvidia/nemotron-3.5-bolt-e2b",
                Some("Nemotron 3.5 Bolt E2B")
            ),
            Some(ModelBrand::Nvidia)
        );
        assert_eq!(
            ModelBrand::detect("Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf", None),
            Some(ModelBrand::Nvidia)
        );
        // Same model, different serving providers (e.g. OpenRouter-style
        // prefixed ids and bare ids) resolve to the same origin.
        assert_eq!(
            ModelBrand::detect("openai/gpt-4o", None),
            ModelBrand::detect("gpt-4o-mini", None)
        );
        assert_eq!(
            ModelBrand::detect("openai/gpt-4o", None),
            Some(ModelBrand::OpenAI)
        );
        assert_eq!(
            ModelBrand::detect("meta-llama/llama-3.3-70b-instruct", None),
            Some(ModelBrand::Meta)
        );
        assert_eq!(
            ModelBrand::detect("llama3.2-vision", Some("Llama 3.2 Vision")),
            Some(ModelBrand::Meta)
        );
        assert_eq!(
            ModelBrand::detect("anthropic/claude-sonnet-4", None),
            Some(ModelBrand::Claude)
        );
        assert_eq!(
            ModelBrand::detect("google/gemini-2.5-flash", None),
            Some(ModelBrand::Gemini)
        );
        assert_eq!(
            ModelBrand::detect("qwen/qwen3-235b-a22b", None),
            Some(ModelBrand::Qwen)
        );
        assert_eq!(
            ModelBrand::detect("deepseek-ai/deepseek-r1", None),
            Some(ModelBrand::DeepSeek)
        );
        assert_eq!(
            ModelBrand::detect("mistralai/pixtral-12b", None),
            Some(ModelBrand::Mistral)
        );
        assert_eq!(
            ModelBrand::detect("x-ai/grok-4", None),
            Some(ModelBrand::Grok)
        );
        assert_eq!(
            ModelBrand::detect("o3-mini", None),
            Some(ModelBrand::OpenAI)
        );
    }

    #[test]
    fn unknown_origin_is_none_not_a_provider_guess() {
        // No curated icon for these labs: callers must not substitute the
        // serving provider's brand (detect() never sees the provider).
        assert_eq!(
            ModelBrand::detect("moonshotai/kimi-k2-instruct", None),
            None
        );
        assert_eq!(ModelBrand::detect("microsoft/phi-4", None), None);
        assert_eq!(ModelBrand::detect("some-random-finetune-q8", None), None);
    }

    #[test]
    fn provider_detection_stays_provider_scoped() {
        assert_eq!(
            ModelBrand::detect_provider("Blackwall", "http://127.0.0.1:18432/v1"),
            Some(ModelBrand::Blackwall)
        );
        assert_eq!(
            ModelBrand::detect_provider("OpenRouter", "https://openrouter.ai/api/v1"),
            Some(ModelBrand::OpenRouter)
        );
    }

    #[test]
    fn image_headers_probe_exact_dimensions_without_decoding() {
        // PNG: signature + IHDR chunk with big-endian width/height.
        let mut png = vec![0u8; 24];
        png[..8].copy_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        png[12..16].copy_from_slice(b"IHDR");
        png[16..20].copy_from_slice(&320u32.to_be_bytes());
        png[20..24].copy_from_slice(&180u32.to_be_bytes());
        assert_eq!(probe_image_size_bytes(&png), Some((320, 180)));

        // GIF: logical screen descriptor little-endian width/height.
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&640u16.to_le_bytes());
        gif.extend_from_slice(&480u16.to_le_bytes());
        gif.extend_from_slice(&[0, 0, 0]);
        assert_eq!(probe_image_size_bytes(&gif), Some((640, 480)));

        // JPEG: SOF0 marker with segment length, precision, height, width.
        let jpeg = [
            0xff, 0xd8, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x01, 0x2c, 0x02, 0x00,
        ];
        assert_eq!(probe_image_size_bytes(&jpeg), Some((512, 300)));

        // WebP lossless: packed 14-bit (width - 1) / (height - 1).
        let mut webp_l = vec![0u8; 25];
        webp_l[..4].copy_from_slice(b"RIFF");
        webp_l[8..12].copy_from_slice(b"WEBP");
        webp_l[12..16].copy_from_slice(b"VP8L");
        webp_l[20] = 0x2f;
        webp_l[21] = 0xf3;
        webp_l[22] = 0xc1;
        webp_l[23] = 0x4a;
        webp_l[24] = 0x00;
        assert_eq!(probe_image_size_bytes(&webp_l), Some((500, 300)));

        // WebP extended: 24-bit little-endian canvas width-1 / height-1.
        let mut webp_x = vec![0u8; 30];
        webp_x[..4].copy_from_slice(b"RIFF");
        webp_x[8..12].copy_from_slice(b"WEBP");
        webp_x[12..16].copy_from_slice(b"VP8X");
        webp_x[24..27].copy_from_slice(&[0x1f, 0x03, 0x00]);
        webp_x[27..30].copy_from_slice(&[0x57, 0x02, 0x00]);
        assert_eq!(probe_image_size_bytes(&webp_x), Some((800, 600)));

        // Unknown/truncated data must fail closed, not guess.
        assert_eq!(probe_image_size_bytes(b"not an image"), None);
        assert_eq!(probe_image_size_bytes(&png[..20]), None);
    }
}
