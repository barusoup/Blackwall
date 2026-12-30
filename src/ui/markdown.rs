use dream::ui::draw::DrawList;
use dream::ui::font::FontId;
use dream::ui::tokens::TypeRole;
use dream::ui::widgets::{LabelStyle, Ui};
use dream::ui::{Color, Rect};

#[derive(Clone, Debug)]
struct Span {
    text: String,
    bold: bool,
    italic: bool,
    code: bool,
    strike: bool,
    link: Option<String>,
}

#[derive(Clone, Debug)]
enum Block {
    Heading {
        level: u8,
        text: String,
    },
    Paragraph {
        text: String,
    },
    ListItem {
        indent: usize,
        marker: ListMarker,
        text: String,
    },
    Blockquote {
        text: String,
    },
    Code {
        lang: String,
        code: String,
    },
    Rule,
    Table {
        headers: Vec<String>,
        rows: Vec<Vec<String>>,
    },
}

#[derive(Clone, Debug)]
enum ListMarker {
    Bullet,
    Ordered(String),
    Task(bool),
}

struct PlacedChunk {
    x: f32,
    w: f32,
    font: FontId,
    px: f32,
    text: String,
    italic: bool,
    code: bool,
    strike: bool,
    link: Option<String>,
}

struct WrappedLine {
    chunks: Vec<PlacedChunk>,
}

/// One selectable text fragment as actually painted on screen. The UI uses
/// these positions for caret hit-testing, highlight rectangles and copying.
#[derive(Clone, Debug)]
pub struct SelectableChunk {
    pub x: f32,
    pub w: f32,
    pub font: FontId,
    pub px: f32,
    pub text: String,
    pub byte_start: usize,
}

#[derive(Clone, Debug)]
pub struct SelectableLine {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub text: String,
    pub chunks: Vec<SelectableChunk>,
}

fn with_alpha(c: Color, a: f32) -> Color {
    Color::rgba(
        c.r,
        c.g,
        c.b,
        (c.a as f32 * a.clamp(0.0, 1.0)).round() as u8,
    )
}

fn is_rule_line(trimmed: &str) -> bool {
    if trimmed.len() < 3 {
        return false;
    }
    let mut ch_opt: Option<char> = None;
    let mut count = 0usize;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if matches!(ch, '-' | '*' | '_') {
            if let Some(prev) = ch_opt {
                if prev != ch {
                    return false;
                }
            } else {
                ch_opt = Some(ch);
            }
            count += 1;
        } else {
            return false;
        }
    }
    count >= 3
}

fn parse_heading(trimmed: &str) -> Option<(u8, String)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if rest.is_empty() || rest.starts_with(' ') || rest.starts_with('\t') {
        Some((hashes as u8, rest.trim().to_string()))
    } else {
        None
    }
}

fn parse_list_item(line: &str) -> Option<(usize, ListMarker, String)> {
    let lead_spaces = line
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .map(|b| if b == b'\t' { 2 } else { 1 })
        .sum::<usize>();
    let indent = (lead_spaces / 2).min(4);
    let trimmed = line.trim_start();

    if let Some(rest) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("+ "))
    {
        if let Some(task_rest) = rest.strip_prefix("[ ] ") {
            return Some((indent, ListMarker::Task(false), task_rest.to_string()));
        }
        if let Some(task_rest) = rest
            .strip_prefix("[x] ")
            .or_else(|| rest.strip_prefix("[X] "))
        {
            return Some((indent, ListMarker::Task(true), task_rest.to_string()));
        }
        return Some((indent, ListMarker::Bullet, rest.to_string()));
    }

    let digit_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len > 0 && digit_len <= 4 {
        let after = &trimmed[digit_len..];
        if let Some(rest) = after.strip_prefix(". ").or_else(|| after.strip_prefix(") ")) {
            let num = &trimmed[..digit_len];
            return Some((
                indent,
                ListMarker::Ordered(format!("{num}.")),
                rest.to_string(),
            ));
        }
    }
    None
}

fn is_table_sep(line: &str) -> bool {
    let t = line.trim();
    if !t.contains('-') || !t.contains('|') {
        return false;
    }
    t.chars()
        .all(|c| c == '|' || c == '-' || c == ':' || c.is_whitespace())
}

fn split_table_row(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').unwrap_or(t);
    t.split('|').map(|c| c.trim().to_string()).collect()
}

fn parse_blocks(src: &str) -> Vec<Block> {
    let lines: Vec<&str> = src.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // Fenced code block (handles unclosed fences during streaming)
        if let Some(after) = trimmed.strip_prefix("```") {
            let lang = after.trim().to_string();
            i += 1;
            let mut code_lines = Vec::new();
            while i < lines.len() {
                if lines[i].trim().starts_with("```") {
                    i += 1;
                    break;
                }
                code_lines.push(lines[i]);
                i += 1;
            }
            blocks.push(Block::Code {
                lang,
                code: code_lines.join("\n"),
            });
            continue;
        }

        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        if is_rule_line(trimmed) {
            blocks.push(Block::Rule);
            i += 1;
            continue;
        }

        if let Some((level, text)) = parse_heading(trimmed) {
            blocks.push(Block::Heading { level, text });
            i += 1;
            continue;
        }

        // GFM table
        if trimmed.contains('|') && i + 1 < lines.len() && is_table_sep(lines[i + 1]) {
            let headers = split_table_row(trimmed);
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() {
                let rt = lines[i].trim();
                if rt.is_empty() || !rt.contains('|') {
                    break;
                }
                rows.push(split_table_row(rt));
                i += 1;
            }
            blocks.push(Block::Table { headers, rows });
            continue;
        }

        if trimmed.starts_with('>') {
            let mut q_lines = Vec::new();
            while i < lines.len() {
                let qt = lines[i].trim();
                if let Some(rest) = qt.strip_prefix("> ").or_else(|| qt.strip_prefix('>')) {
                    q_lines.push(rest.to_string());
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(Block::Blockquote {
                text: q_lines.join("\n"),
            });
            continue;
        }

        if let Some((indent, marker, text)) = parse_list_item(line) {
            blocks.push(Block::ListItem {
                indent,
                marker,
                text,
            });
            i += 1;
            continue;
        }

        // Paragraph: join consecutive plain lines
        let mut p_lines = vec![trimmed.to_string()];
        i += 1;
        while i < lines.len() {
            let next_raw = lines[i];
            let nt = next_raw.trim();
            if nt.is_empty()
                || nt.starts_with("```")
                || is_rule_line(nt)
                || parse_heading(nt).is_some()
                || nt.starts_with('>')
                || parse_list_item(next_raw).is_some()
                || (nt.contains('|') && i + 1 < lines.len() && is_table_sep(lines[i + 1]))
            {
                break;
            }
            p_lines.push(nt.to_string());
            i += 1;
        }
        blocks.push(Block::Paragraph {
            text: p_lines.join("\n"),
        });
    }

    blocks
}

fn open_url(url: &str) {
    let trimmed = url.trim();
    let lower = trimmed.to_ascii_lowercase();
    if !(lower.starts_with("https://")
        || lower.starts_with("http://")
        || lower.starts_with("mailto:"))
    {
        return;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = std::process::Command::new("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", trimmed])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(trimmed).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(trimmed).spawn();
    }
}

fn push_span(
    out: &mut Vec<Span>,
    buf: &mut String,
    bold: bool,
    italic: bool,
    code: bool,
    strike: bool,
    link: Option<String>,
) {
    if !buf.is_empty() {
        out.push(Span {
            text: std::mem::take(buf),
            bold,
            italic,
            code,
            strike,
            link,
        });
    }
}

fn parse_inline(text: &str) -> Vec<Span> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut bold = false;
    let mut italic = false;
    let mut strike = false;

    while i < bytes.len() {
        // Inline code: `...`
        if bytes[i] == b'`'
            && let Some(rel_end) = text[i + 1..].find('`') {
                push_span(&mut out, &mut buf, bold, italic, false, strike, None);
                let code_txt = &text[i + 1..i + 1 + rel_end];
                out.push(Span {
                    text: code_txt.to_string(),
                    bold,
                    italic,
                    code: true,
                    strike,
                    link: None,
                });
                i += rel_end + 2;
                continue;
            }

        // Inline math/complexity: $O(1)$, $x^2 + 1$ (skip currency like "$5 and $10").
        if bytes[i] == b'$'
            && bytes.get(i + 1) != Some(&b'$')
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
            && let Some(rel_end) = text[i + 1..].find(['$', '\n']) {
                let end = i + 1 + rel_end;
                if bytes.get(end) == Some(&b'$') {
                    let inner = &text[i + 1..end];
                    let valid_len = !inner.is_empty() && inner.len() <= 80;
                    let trimmed_edges = !inner.starts_with(char::is_whitespace)
                        && !inner.ends_with(char::is_whitespace);
                    let boundary_after = !bytes
                        .get(end + 1)
                        .is_some_and(|b| b.is_ascii_alphanumeric());
                    let has_math_char = inner.chars().any(|c| {
                        c.is_ascii_alphabetic()
                            || matches!(c, '^' | '_' | '+' | '-' | '*' | '/' | '=' | '<' | '>' | '\\')
                    });
                    let not_currency = !inner
                        .chars()
                        .all(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | ' '))
                        && (!inner.bytes().next().is_some_and(|b| b.is_ascii_digit())
                            || !inner.contains(' '));
                    if valid_len && trimmed_edges && boundary_after && has_math_char && not_currency {
                        push_span(&mut out, &mut buf, bold, italic, false, strike, None);
                        out.push(Span {
                            text: inner.to_string(),
                            bold,
                            italic,
                            code: true,
                            strike,
                            link: None,
                        });
                        i = end + 1;
                        continue;
                    }
                }
            }

        // Link: [label](url)
        if bytes[i] == b'['
            && let Some(mid) = text[i + 1..].find("](") {
                let label_end = i + 1 + mid;
                let url_start = label_end + 2;
                if let Some(url_rel_end) = text[url_start..].find(')') {
                    push_span(&mut out, &mut buf, bold, italic, false, strike, None);
                    let label = &text[i + 1..label_end];
                    let url = &text[url_start..url_start + url_rel_end];
                    out.push(Span {
                        text: label.to_string(),
                        bold,
                        italic,
                        code: false,
                        strike,
                        link: Some(url.to_string()),
                    });
                    i = url_start + url_rel_end + 1;
                    continue;
                }
            }

        // Strikethrough: ~~...~~
        if text[i..].starts_with("~~") {
            let has_close = strike || text[i + 2..].contains("~~");
            if has_close {
                push_span(&mut out, &mut buf, bold, italic, false, strike, None);
                strike = !strike;
                i += 2;
                continue;
            }
        }

        // Bold+italic: ***
        if text[i..].starts_with("***") {
            let has_close = (bold && italic) || text[i + 3..].contains("***");
            if has_close {
                push_span(&mut out, &mut buf, bold, italic, false, strike, None);
                bold = !bold;
                italic = !italic;
                i += 3;
                continue;
            }
        }

        // Bold: ** or __
        if text[i..].starts_with("**") || text[i..].starts_with("__") {
            let delim = &text[i..i + 2];
            let has_close = bold || text[i + 2..].contains(delim);
            if has_close {
                push_span(&mut out, &mut buf, bold, italic, false, strike, None);
                bold = !bold;
                i += 2;
                continue;
            }
        }

        // Italic: * or _ (avoid breaking snake_case words like foo_bar)
        if bytes[i] == b'*' || bytes[i] == b'_' {
            let ch = bytes[i] as char;
            let prev_alnum = i > 0
                && text[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric());
            let next_alnum = text[i + 1..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric());
            let is_snake = ch == '_' && prev_alnum && next_alnum;
            if !is_snake {
                let has_close = italic || text[i + 1..].contains(ch);
                if has_close {
                    push_span(&mut out, &mut buf, bold, italic, false, strike, None);
                    italic = !italic;
                    i += 1;
                    continue;
                }
            }
        }

        let ch = text[i..].chars().next().unwrap();
        buf.push(ch);
        i += ch.len_utf8();
    }

    push_span(&mut out, &mut buf, bold, italic, false, strike, None);
    out
}

#[allow(clippy::too_many_arguments)]
fn layout_spans(
    ui: &mut Ui,
    spans: &[Span],
    max_w: f32,
    reg_font: FontId,
    bold_font: FontId,
    mono_font: FontId,
    base_px: f32,
    force_bold: bool,
) -> Vec<WrappedLine> {
    layout_spans_impl(ui, spans, max_w, reg_font, bold_font, mono_font, base_px, force_bold, false)
}

#[allow(clippy::too_many_arguments)]
fn layout_spans_impl(
    ui: &mut Ui,
    spans: &[Span],
    max_w: f32,
    reg_font: FontId,
    bold_font: FontId,
    mono_font: FontId,
    base_px: f32,
    force_bold: bool,
    preserve_leading_ws: bool,
) -> Vec<WrappedLine> {
    let mut lines: Vec<WrappedLine> = Vec::new();
    let mut cur: Vec<PlacedChunk> = Vec::new();
    let mut cur_x = 0.0f32;
    let code_pad_x = 4.0f32;

    let flush_line = |lines: &mut Vec<WrappedLine>, cur: &mut Vec<PlacedChunk>, cur_x: &mut f32| {
        // Trim trailing whitespace-only chunk at line break
        if let Some(last) = cur.last()
            && !last.code && last.text.trim().is_empty() {
                cur.pop();
            }
        lines.push(WrappedLine {
            chunks: std::mem::take(cur),
        });
        *cur_x = 0.0;
    };

    for span in spans {
        let is_bold = force_bold || span.bold;
        let font = if span.code {
            mono_font
        } else if is_bold {
            bold_font
        } else {
            reg_font
        };
        let px = if span.code {
            (base_px - 1.0).max(10.5)
        } else {
            base_px
        };

        for (seg_i, seg) in span.text.split('\n').enumerate() {
            if seg_i > 0 {
                flush_line(&mut lines, &mut cur, &mut cur_x);
            }
            if seg.is_empty() {
                continue;
            }

            if span.code {
                let tw = ui.measure(seg, font, px).0;
                let total_w = tw + code_pad_x * 2.0;
                if cur_x > 0.0 && cur_x + total_w > max_w {
                    flush_line(&mut lines, &mut cur, &mut cur_x);
                }
                cur.push(PlacedChunk {
                    x: cur_x,
                    w: total_w,
                    font,
                    px,
                    text: seg.to_string(),
                    italic: span.italic,
                    code: true,
                    strike: span.strike,
                    link: span.link.clone(),
                });
                cur_x += total_w;
                continue;
            }

            // Tokenize into alternating whitespace and non-whitespace words
            let mut idx = 0usize;
            while idx < seg.len() {
                let ch = seg[idx..].chars().next().unwrap();
                let is_ws = ch.is_whitespace();
                let start = idx;
                while idx < seg.len() {
                    let c = seg[idx..].chars().next().unwrap();
                    if c.is_whitespace() != is_ws {
                        break;
                    }
                    idx += c.len_utf8();
                }
                let tok = &seg[start..idx];
                let tw = ui.measure(tok, font, px).0;

                if is_ws {
                    // Don't start a wrapped line with leading whitespace
                    if cur_x == 0.0 && !preserve_leading_ws {
                        continue;
                    }
                    cur.push(PlacedChunk {
                        x: cur_x,
                        w: tw,
                        font,
                        px,
                        text: tok.to_string(),
                        italic: span.italic,
                        code: false,
                        strike: span.strike,
                        link: span.link.clone(),
                    });
                    cur_x += tw;
                } else {
                    if cur_x > 0.0 && cur_x + tw > max_w {
                        flush_line(&mut lines, &mut cur, &mut cur_x);
                    }
                    // Break ultra-long single words (e.g. URLs) across lines by character
                    if tw > max_w && max_w > 24.0 {
                        let mut part = String::new();
                        let mut part_w = 0.0f32;
                        for c in tok.chars() {
                            let cw = ui.measure(&c.to_string(), font, px).0;
                            if part_w > 0.0 && cur_x + part_w + cw > max_w {
                                cur.push(PlacedChunk {
                                    x: cur_x,
                                    w: part_w,
                                    font,
                                    px,
                                    text: std::mem::take(&mut part),
                                    italic: span.italic,
                                    code: false,
                                    strike: span.strike,
                                    link: span.link.clone(),
                                });
                                flush_line(&mut lines, &mut cur, &mut cur_x);
                                part_w = 0.0;
                            }
                            part.push(c);
                            part_w += cw;
                        }
                        if !part.is_empty() {
                            cur.push(PlacedChunk {
                                x: cur_x,
                                w: part_w,
                                font,
                                px,
                                text: part,
                                italic: span.italic,
                                code: false,
                                strike: span.strike,
                                link: span.link.clone(),
                            });
                            cur_x += part_w;
                        }
                    } else {
                        cur.push(PlacedChunk {
                            x: cur_x,
                            w: tw,
                            font,
                            px,
                            text: tok.to_string(),
                            italic: span.italic,
                            code: false,
                            strike: span.strike,
                            link: span.link.clone(),
                        });
                        cur_x += tw;
                    }
                }
            }
        }
    }

    if !cur.is_empty() || lines.is_empty() {
        flush_line(&mut lines, &mut cur, &mut cur_x);
    }

    lines
}

fn record_selectable_lines(
    lines: &[WrappedLine],
    origin_x: f32,
    origin_y: f32,
    line_h: f32,
    sink: &mut Vec<SelectableLine>,
) {
    for (li, line) in lines.iter().enumerate() {
        let ly = origin_y + li as f32 * line_h;
        let mut text = String::new();
        let mut chunks = Vec::new();
        for c in &line.chunks {
            let byte_start = text.len();
            let (x, w) = if c.code {
                (origin_x + c.x + 4.0, (c.w - 8.0).max(0.0))
            } else {
                (origin_x + c.x, c.w)
            };
            text.push_str(&c.text);
            chunks.push(SelectableChunk {
                x,
                w,
                font: c.font,
                px: c.px,
                text: c.text.clone(),
                byte_start,
            });
        }
        if let (Some(first), Some(last)) = (chunks.first(), chunks.last()) {
            sink.push(SelectableLine {
                x: first.x,
                y: ly,
                w: (last.x + last.w - first.x).max(0.0),
                h: line_h,
                text,
                chunks,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_lines(
    ui: &mut Ui,
    lines: &[WrappedLine],
    origin_x: f32,
    origin_y: f32,
    line_h: f32,
    fg: Color,
    fg_muted: Color,
    alpha: f32,
    clip_top: f32,
    clip_bottom: f32,
    link_max_y: f32,
    pointer_cursor: &mut bool,
    mut collect: Option<&mut Vec<SelectableLine>>,
) {
    let code_bg = with_alpha(Color::rgba(36, 36, 36, 255), alpha);
    let link_c = with_alpha(Color::rgba(96, 165, 250, 255), alpha);
    let link_hover_c = with_alpha(Color::rgba(147, 197, 253, 255), alpha);
    let strike_c = with_alpha(fg_muted, alpha);
    let italic_c = with_alpha(Color::rgba(206, 206, 206, 255), alpha);
    let code_fg = with_alpha(Color::rgba(232, 232, 232, 255), alpha);

    let mut hovered_url: Option<&str> = None;
    let mut clicked_url: Option<&str> = None;
    if let Some(sink) = collect.as_deref_mut() {
        record_selectable_lines(lines, origin_x, origin_y, line_h, sink);
    }
    for (li, line) in lines.iter().enumerate() {
        let ly = origin_y + li as f32 * line_h;
        if ly + line_h < clip_top || ly > clip_bottom || ly >= link_max_y {
            continue;
        }
        for c in &line.chunks {
            if let Some(url) = c.link.as_deref() {
                let hit_h = (link_max_y - ly).min(line_h).max(0.0);
                let hit_r = Rect::new(origin_x + c.x, ly, c.w, hit_h);
                if ui.hit_rect(hit_r) {
                    hovered_url = Some(url);
                    *pointer_cursor = true;
                    if ui.input().mouse_pressed {
                        clicked_url = Some(url);
                    }
                }
            }
        }
    }
    if let Some(url) = clicked_url {
        open_url(url);
    }

    for (li, line) in lines.iter().enumerate() {
        let ly = origin_y + li as f32 * line_h;
        if ly + line_h < clip_top || ly > clip_bottom {
            continue;
        }
        // Pass 1: inline code pill backgrounds
        {
            let dl = ui.draw_list_mut();
            for c in &line.chunks {
                if c.code {
                    let py = ly + (line_h - (c.px + 5.0)) * 0.5;
                    dl.round_rect(
                        Rect::new(origin_x + c.x, py, c.w, c.px + 5.0),
                        4.0,
                        code_bg,
                    );
                }
            }
        }
        // Pass 2: text chunks (entire hyperlink shares one hover state)
        for c in &line.chunks {
            let is_link_hovered = hovered_url.is_some() && c.link.as_deref() == hovered_url;
            let color = if c.code {
                code_fg
            } else if c.strike {
                strike_c
            } else if c.link.is_some() {
                if is_link_hovered {
                    link_hover_c
                } else {
                    link_c
                }
            } else if c.italic {
                italic_c
            } else {
                fg
            };
            let tx = if c.code { origin_x + c.x + 4.0 } else { origin_x + c.x };
            let st = LabelStyle::new(c.font)
                .size(c.px)
                .line_height(1.0)
                .color(color)
                .vcenter(true);
            ui.label(Rect::new(tx, ly, c.w + 4.0, line_h), &c.text, st);
        }
        // Pass 3: strikethroughs only (no underlines on hyperlinks)
        {
            let dl = ui.draw_list_mut();
            for c in &line.chunks {
                if c.strike {
                    let sy = (ly + line_h * 0.5).round();
                    dl.line((origin_x + c.x, sy), (origin_x + c.x + c.w, sy), 1.0, strike_c);
                }
            }
        }
    }
}

fn draw_checkbox(dl: &mut DrawList, r: Rect, checked: bool, fg: Color, fg_muted: Color) {
    let rad = 3.0;
    if checked {
        dl.round_rect(r, rad, fg_muted);
        let p0 = (r.x + 2.8, r.y + r.h * 0.54);
        let p1 = (r.x + r.w * 0.44, r.y + r.h - 3.2);
        let p2 = (r.x + r.w - 2.6, r.y + 3.4);
        dl.line(p0, p1, 1.4, Color::rgba(14, 14, 14, fg.a));
        dl.line(p1, p2, 1.4, Color::rgba(14, 14, 14, fg.a));
    } else {
        dl.round_rect(r, rad, fg_muted);
        dl.round_rect(
            Rect::new(r.x + 1.0, r.y + 1.0, (r.w - 2.0).max(0.0), (r.h - 2.0).max(0.0)),
            (rad - 0.8).max(0.0),
            Color::rgba(28, 28, 28, fg.a),
        );
    }
}

/// Lay out plain wrapped text and return selectable line geometry. Callers
/// should paint these same lines with [`draw_selectable_lines`] so rendered
/// glyphs, hit-testing, highlight rectangles, and clipboard copies share one
/// exact layout.
#[allow(clippy::too_many_arguments)]
pub fn plain_text_lines(
    ui: &mut Ui,
    text: &str,
    font: FontId,
    px: f32,
    line_height: f32,
    width: f32,
    origin_x: f32,
    origin_y: f32,
) -> Vec<SelectableLine> {
    // Expand tabs consistently so code blocks keep predictable indentation
    // across layout, selection, and drawing.
    let expanded = if text.contains('\t') {
        expand_tabs(text, 4)
    } else {
        text.to_string()
    };
    let spans = vec![Span {
        text: expanded,
        bold: false,
        italic: false,
        code: false,
        strike: false,
        link: None,
    }];
    let lines = layout_spans_impl(ui, &spans, width, font, font, font, px, false, true);
    let lh = ui.wrapped_line_advance(font, px, line_height).max(1.0);
    let mut out = Vec::with_capacity(lines.len());
    for (li, line) in lines.iter().enumerate() {
        let ly = origin_y + li as f32 * lh;
        let mut line_text = String::new();
        let mut chunks = Vec::new();
        for c in &line.chunks {
            let byte_start = line_text.len();
            line_text.push_str(&c.text);
            chunks.push(SelectableChunk {
                x: origin_x + c.x,
                w: c.w,
                font: c.font,
                px: c.px,
                text: c.text.clone(),
                byte_start,
            });
        }
        if let (Some(first), Some(last)) = (chunks.first(), chunks.last()) {
            out.push(SelectableLine {
                x: first.x,
                y: ly,
                w: (last.x + last.w - first.x).max(0.0),
                h: lh,
                text: line_text,
                chunks,
            });
        } else {
            // Preserve blank lines so multi-line code copies keep line breaks.
            out.push(SelectableLine {
                x: origin_x,
                y: ly,
                w: 0.0,
                h: lh,
                text: String::new(),
                chunks: Vec::new(),
            });
        }
    }
    out
}

fn expand_tabs(text: &str, tab_width: usize) -> String {
    let mut out = String::with_capacity(text.len());
    let mut col = 0usize;
    for ch in text.chars() {
        if ch == '\n' {
            out.push('\n');
            col = 0;
        } else if ch == '\t' {
            let spaces = tab_width - (col % tab_width);
            for _ in 0..spaces {
                out.push(' ');
            }
            col += spaces;
        } else {
            out.push(ch);
            col += 1;
        }
    }
    out
}

/// Draw pre-laid-out [`SelectableLine`]s at their exact recorded coordinates.
pub fn draw_selectable_lines(
    ui: &mut Ui,
    lines: &[SelectableLine],
    fg: Color,
    alpha: f32,
    clip_top: f32,
    clip_bottom: f32,
) {
    let color = with_alpha(fg, alpha);
    for line in lines {
        if line.y + line.h < clip_top || line.y > clip_bottom {
            continue;
        }
        for c in &line.chunks {
            if c.text.is_empty() {
                continue;
            }
            let st = LabelStyle::new(c.font)
                .size(c.px)
                .line_height(1.0)
                .color(color)
                .vcenter(true);
            ui.label(Rect::new(c.x, line.y, c.w + 4.0, line.h), &c.text, st);
        }
    }
}

/// Renders assistant Markdown directly into `(col_x, start_y)` with width `col_w`,
/// returning the total consumed height in logical pixels.
#[allow(clippy::too_many_arguments)]
pub fn render_markdown(
    ui: &mut Ui,
    src: &str,
    col_x: f32,
    start_y: f32,
    col_w: f32,
    alpha: f32,
    fg_text: Color,
    fg_muted: Color,
    bg_code: Color,
    clip_top: f32,
    clip_bottom: f32,
    link_max_y: f32,
    pointer_cursor: &mut bool,
) -> f32 {
    render_markdown_impl(
        ui, src, col_x, start_y, col_w, alpha, fg_text, fg_muted, bg_code, clip_top,
        clip_bottom, link_max_y, pointer_cursor, None,
    )
}

/// Markdown renderer variant that also records the exact painted text runs for
/// mouse selection and clipboard copying.
#[allow(clippy::too_many_arguments)]
pub fn render_markdown_selectable(
    ui: &mut Ui,
    src: &str,
    col_x: f32,
    start_y: f32,
    col_w: f32,
    alpha: f32,
    fg_text: Color,
    fg_muted: Color,
    bg_code: Color,
    clip_top: f32,
    clip_bottom: f32,
    link_max_y: f32,
    pointer_cursor: &mut bool,
    collect: &mut Vec<SelectableLine>,
) -> f32 {
    render_markdown_impl(
        ui,
        src,
        col_x,
        start_y,
        col_w,
        alpha,
        fg_text,
        fg_muted,
        bg_code,
        clip_top,
        clip_bottom,
        link_max_y,
        pointer_cursor,
        Some(collect),
    )
}

#[allow(clippy::too_many_arguments)]
fn render_markdown_impl(
    ui: &mut Ui,
    src: &str,
    col_x: f32,
    start_y: f32,
    col_w: f32,
    alpha: f32,
    fg_text: Color,
    fg_muted: Color,
    bg_code: Color,
    clip_top: f32,
    clip_bottom: f32,
    link_max_y: f32,
    pointer_cursor: &mut bool,
    mut collect: Option<&mut Vec<SelectableLine>>,
) -> f32 {
    let blocks = parse_blocks(src);
    let reg_font = ui.role_font(TypeRole::Body);
    let bold_font = ui.role_font(TypeRole::Heading);
    let mono_font = ui.role_font(TypeRole::Mono);
    let body_st = ui.type_style(TypeRole::Body);
    let cap_st = ui.type_style(TypeRole::Caption);

    let body_px = body_st.size;
    let body_lh = (body_st.size * 1.48).ceil();
    let fg = with_alpha(fg_text, alpha);
    let muted = with_alpha(fg_muted, alpha);
    let code_bg = with_alpha(bg_code, alpha);

    let mut y = start_y;

    for (bi, block) in blocks.iter().enumerate() {
        match block {
            Block::Heading { level, text } => {
                if bi > 0 {
                    y += 8.0;
                }
                let (px, lh) = match level {
                    1 => (18.0, 26.0),
                    2 => (15.5, 22.0),
                    3 => (14.0, 20.0),
                    _ => (13.0, 19.0),
                };
                let spans = parse_inline(text);
                let lines = layout_spans(ui, &spans, col_w, bold_font, bold_font, mono_font, px, true);
                let bh = lines.len() as f32 * lh;
                draw_lines(ui, &lines, col_x, y, lh, fg, muted, alpha, clip_top, clip_bottom, link_max_y, pointer_cursor, collect.as_deref_mut());
                y += bh + 6.0;
            }
            Block::Paragraph { text } => {
                let spans = parse_inline(text);
                let lines = layout_spans(ui, &spans, col_w, reg_font, bold_font, mono_font, body_px, false);
                let bh = lines.len() as f32 * body_lh;
                draw_lines(ui, &lines, col_x, y, body_lh, fg, muted, alpha, clip_top, clip_bottom, link_max_y, pointer_cursor, collect.as_deref_mut());
                y += bh + 10.0;
            }
            Block::ListItem {
                indent,
                marker,
                text,
            } => {
                let base_indent = 18.0 + *indent as f32 * 18.0;
                let tx = col_x + base_indent;
                let tw = (col_w - base_indent).max(60.0);
                let spans = parse_inline(text);
                let lines = layout_spans(ui, &spans, tw, reg_font, bold_font, mono_font, body_px, false);
                let bh = lines.len() as f32 * body_lh;
                if let Some(sink) = collect.as_deref_mut() {
                    record_selectable_lines(&lines, tx, y, body_lh, sink);
                }

                if y + bh >= clip_top && y <= clip_bottom {
                    match marker {
                        ListMarker::Bullet => {
                            let cx = tx - 9.0;
                            let cy = y + body_lh * 0.5;
                            let dl = ui.draw_list_mut();
                            if *indent == 0 {
                                dl.circle((cx, cy), 2.1, muted, 10);
                            } else {
                                dl.stroke_circle((cx, cy), 2.1, 1.0, muted);
                            }
                        }
                        ListMarker::Ordered(num) => {
                            let nw = ui.measure(num, reg_font, body_px).0;
                            let st = LabelStyle::new(reg_font)
                                .size(body_px)
                                .line_height(1.0)
                                .color(muted)
                                .vcenter(true);
                            ui.label(
                                Rect::new(tx - nw - 6.0, y, nw + 4.0, body_lh),
                                num,
                                st,
                            );
                        }
                        ListMarker::Task(done) => {
                            let sz = 12.0;
                            let cr = Rect::new(tx - sz - 6.0, y + (body_lh - sz) * 0.5, sz, sz);
                            let dl = ui.draw_list_mut();
                            draw_checkbox(dl, cr, *done, fg, muted);
                        }
                    }
                    let item_fg = if matches!(marker, ListMarker::Task(true)) {
                        muted
                    } else {
                        fg
                    };
                    draw_lines(ui, &lines, tx, y, body_lh, item_fg, muted, alpha, clip_top, clip_bottom, link_max_y, pointer_cursor, None);
                }

                let next_is_list = matches!(blocks.get(bi + 1), Some(Block::ListItem { .. }));
                y += bh + if next_is_list { 4.0 } else { 10.0 };
            }
            Block::Blockquote { text } => {
                let pad_left = 14.0;
                let qw = (col_w - pad_left).max(60.0);
                let spans = parse_inline(text);
                let lines = layout_spans(ui, &spans, qw, reg_font, bold_font, mono_font, body_px, false);
                let bh = lines.len() as f32 * body_lh;
                if let Some(sink) = collect.as_deref_mut() {
                    record_selectable_lines(&lines, col_x + pad_left, y, body_lh, sink);
                }
                if y + bh >= clip_top && y <= clip_bottom {
                    {
                        let dl = ui.draw_list_mut();
                        dl.round_rect(
                            Rect::new(col_x + 2.0, y + 2.0, 2.5, (bh - 4.0).max(8.0)),
                            1.25,
                            with_alpha(Color::rgba(88, 88, 88, 255), alpha),
                        );
                    }
                    draw_lines(
                        ui,
                        &lines,
                        col_x + pad_left,
                        y,
                        body_lh,
                        with_alpha(Color::rgba(196, 196, 196, 255), alpha),
                        muted,
                        alpha,
                        clip_top,
                        clip_bottom,
                        link_max_y,
                        pointer_cursor,
                        None,
                    );
                }
                y += bh + 10.0;
            }
            Block::Code { lang, code } => {
                let pad = 12.0;
                let has_lang = !lang.is_empty();
                let hdr_h = if has_lang { 24.0 } else { 0.0 };
                let inner_w = (col_w - pad * 2.0).max(80.0);
                let mono_st = ui.type_style(TypeRole::Mono);
                let content_y = y + hdr_h + pad;
                let code_lines = plain_text_lines(
                    ui,
                    code,
                    mono_st.font,
                    mono_st.size,
                    mono_st.line_height,
                    inner_w,
                    col_x + pad,
                    content_y,
                );
                let line_adv = ui
                    .wrapped_line_advance(mono_st.font, mono_st.size, mono_st.line_height)
                    .max(1.0);
                let text_h = (code_lines.len().max(1) as f32 * line_adv).ceil();
                let bh = (hdr_h + text_h + pad * 2.0).max(38.0);
                let br = Rect::new(col_x, y, col_w, bh);
                if br.y + br.h >= clip_top && br.y <= clip_bottom {
                    {
                        let dl = ui.draw_list_mut();
                        dl.round_rect(br, 10.0, code_bg);
                    }
                    if has_lang {
                        ui.label(
                            Rect::new(col_x + pad, y + 6.0, inner_w, 16.0),
                            lang,
                            cap_st.color(muted).vcenter(true),
                        );
                    }
                    draw_selectable_lines(ui, &code_lines, fg, 1.0, clip_top, clip_bottom);
                }
                if let Some(sink) = collect.as_deref_mut() {
                    sink.extend(code_lines);
                }
                y += bh + 12.0;
            }
            Block::Rule => {
                let ry = (y + 6.0).round();
                if ry >= clip_top && ry <= clip_bottom {
                    let dl = ui.draw_list_mut();
                    dl.line(
                        (col_x, ry),
                        (col_x + col_w, ry),
                        1.0,
                        with_alpha(Color::rgba(52, 52, 52, 255), alpha),
                    );
                }
                y += 14.0;
            }
            Block::Table { headers, rows } => {
                let ncols = headers
                    .len()
                    .max(rows.iter().map(|r| r.len()).max().unwrap_or(0));
                if ncols == 0 {
                    continue;
                }
                let cell_pad_x = 10.0;
                let cell_pad_y = 6.0;
                let cw = (col_w / ncols as f32).max(48.0);
                let cell_inner = (cw - cell_pad_x * 2.0).max(24.0);
                let tbl_px = 12.5;
                let tbl_lh = 18.0;

                // Header row
                let hdr_lines: Vec<Vec<WrappedLine>> = headers
                    .iter()
                    .map(|h| {
                        let s = parse_inline(h);
                        layout_spans(ui, &s, cell_inner, bold_font, bold_font, mono_font, tbl_px, true)
                    })
                    .collect();
                let hdr_h = hdr_lines
                    .iter()
                    .map(|l| l.len())
                    .max()
                    .unwrap_or(1) as f32
                    * tbl_lh
                    + cell_pad_y * 2.0;

                // Body rows
                let mut row_layouts = Vec::with_capacity(rows.len());
                let mut row_heights = Vec::with_capacity(rows.len());
                for r in rows {
                    let rl: Vec<Vec<WrappedLine>> = (0..ncols)
                        .map(|ci| {
                            let cell = r.get(ci).map(|s| s.as_str()).unwrap_or("");
                            let s = parse_inline(cell);
                            layout_spans(ui, &s, cell_inner, reg_font, bold_font, mono_font, tbl_px, false)
                        })
                        .collect();
                    let rh = rl.iter().map(|l| l.len()).max().unwrap_or(1) as f32 * tbl_lh
                        + cell_pad_y * 2.0;
                    row_layouts.push(rl);
                    row_heights.push(rh);
                }
                let total_h = hdr_h + row_heights.iter().sum::<f32>();
                let line_c = with_alpha(Color::rgba(44, 44, 44, 255), alpha);
                if let Some(sink) = collect.as_deref_mut() {
                    for (ci, lines) in hdr_lines.iter().enumerate() {
                        record_selectable_lines(
                            lines,
                            col_x + ci as f32 * cw + cell_pad_x,
                            y + cell_pad_y,
                            tbl_lh,
                            sink,
                        );
                    }
                    let mut record_ry = y + hdr_h;
                    for (ri, rl) in row_layouts.iter().enumerate() {
                        for (ci, lines) in rl.iter().enumerate() {
                            record_selectable_lines(
                                lines,
                                col_x + ci as f32 * cw + cell_pad_x,
                                record_ry + cell_pad_y,
                                tbl_lh,
                                sink,
                            );
                        }
                        record_ry += row_heights[ri];
                    }
                }

                if y + total_h >= clip_top && y <= clip_bottom {
                    {
                        let dl = ui.draw_list_mut();
                        dl.round_rect(
                            Rect::new(col_x, y, col_w, hdr_h),
                            6.0,
                            with_alpha(Color::rgba(26, 26, 26, 255), alpha),
                        );
                    }
                    for (ci, lines) in hdr_lines.iter().enumerate() {
                        draw_lines(
                            ui,
                            lines,
                            col_x + ci as f32 * cw + cell_pad_x,
                            y + cell_pad_y,
                            tbl_lh,
                            fg,
                            muted,
                            alpha,
                            clip_top,
                            clip_bottom,
                            link_max_y,
                            pointer_cursor,
                            None,
                        );
                    }
                    let mut ry = y + hdr_h;
                    {
                        let dl = ui.draw_list_mut();
                        dl.line((col_x, ry), (col_x + col_w, ry), 1.0, line_c);
                    }
                    for (ri, rl) in row_layouts.iter().enumerate() {
                        let rh = row_heights[ri];
                        for (ci, lines) in rl.iter().enumerate() {
                            draw_lines(
                                ui,
                                lines,
                                col_x + ci as f32 * cw + cell_pad_x,
                                ry + cell_pad_y,
                                tbl_lh,
                                fg,
                                muted,
                                alpha,
                                clip_top,
                                clip_bottom,
                                link_max_y,
                                pointer_cursor,
                                None,
                            );
                        }
                        ry += rh;
                        if ri + 1 < row_layouts.len() {
                            let dl = ui.draw_list_mut();
                            dl.line((col_x, ry), (col_x + col_w, ry), 1.0, line_c);
                        }
                    }
                }

                y += total_h + 12.0;
            }
        }
    }

    (y - start_y).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_math_renders_as_code_and_preserves_currency() {
        let spans = parse_inline("Hash maps are $O(1)$ average and $O(n)$ worst.");
        let code_texts: Vec<&str> = spans
            .iter()
            .filter(|s| s.code)
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(code_texts, vec!["O(1)", "O(n)"]);
        let joined: String = spans.iter().map(|s| s.text.as_str()).collect();
        assert!(!joined.contains('$'));

        let currency = parse_inline("It costs $5 and $10 total.");
        assert!(currency.iter().all(|s| !s.code));
        let currency_text: String = currency.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(currency_text, "It costs $5 and $10 total.");

        let formula = parse_inline("Formula $x^2 + 1$ works.");
        let formula_code: Vec<&str> = formula
            .iter()
            .filter(|s| s.code)
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(formula_code, vec!["x^2 + 1"]);
    }
}
