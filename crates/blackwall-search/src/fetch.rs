//! Guarded page fetch and readable-text extraction.
//!
//! The parts that matter for an agent: the body is streamed under a hard byte cap (a
//! large response cannot exhaust memory), code blocks survive extraction intact,
//! boilerplate is dropped, and the passage returned is a window that actually contains
//! the query rather than the top of a page.

use reqwest::header::CONTENT_TYPE;
use reqwest::{Client, Url};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, ToSocketAddrs};
use std::sync::Mutex;
use std::time::{Duration, Instant};

fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_v4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_public_v4(v4);
            }
            !(v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80)
        }
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    let cgnat = o[0] == 100 && (64..128).contains(&o[1]);
    let benchmark = o[0] == 198 && (o[1] == 18 || o[1] == 19);
    let reserved = o[0] >= 240;
    let this_net = o[0] == 0;
    let ietf = o[0] == 192 && o[1] == 0 && o[2] == 0;
    !(ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_unspecified()
        || ip.is_multicast()
        || ip.is_documentation()
        || cgnat
        || benchmark
        || reserved
        || this_net
        || ietf)
}

fn resolve_public(host: &str, port: u16) -> Result<SocketAddr, String> {
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("{host}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("{host}: no address"));
    }
    if addrs.iter().any(|a| !is_public(a.ip())) {
        return Err(format!("refused: {host} resolves to a non-public address"));
    }
    Ok(addrs[0])
}

fn normalize_url(raw: &str) -> Result<Url, String> {
    let u = Url::parse(raw).map_err(|e| format!("url: {e}"))?;
    if !matches!(u.scheme(), "http" | "https") {
        return Err("refused: only http and https".into());
    }
    if !u.username().is_empty() || u.password().is_some() {
        return Err("refused: credentials in URL".into());
    }
    if u.host_str().is_none() {
        return Err("url: no host".into());
    }
    Ok(u)
}

// ---------------------------------------------------------------- robots.txt

#[derive(Debug, Default, Clone)]
pub struct Rules {
    rules: Vec<(String, bool)>,
}

/// Glob match as RFC 9309 describes it: `*` matches any run, `?` one character.
fn glob(pat: &[u8], path: &[u8]) -> bool {
    let (mut p, mut t) = (0usize, 0usize);
    let (mut star, mut mark) = (None, 0usize);
    while t < path.len() {
        if p < pat.len() && (pat[p] == b'?' || pat[p] == path[t]) {
            p += 1;
            t += 1;
        } else if p < pat.len() && pat[p] == b'*' {
            star = Some(p);
            p += 1;
            mark = t;
        } else if let Some(s) = star {
            p = s + 1;
            mark += 1;
            t = mark;
        } else {
            return false;
        }
    }
    while p < pat.len() && pat[p] == b'*' {
        p += 1;
    }
    p == pat.len()
}

/// A pattern ending in `$` must match the whole path; otherwise it is a prefix rule.
fn matches_path(pattern: &str, path: &str) -> bool {
    if let Some(anchor) = pattern.strip_suffix('$') {
        return glob(anchor.as_bytes(), path.as_bytes());
    }
    let mut prefix = pattern.to_string();
    prefix.push('*');
    glob(prefix.as_bytes(), path.as_bytes())
}

impl Rules {
    fn allows(&self, path: &str) -> bool {
        let mut best: Option<(usize, bool)> = None;
        for (pattern, allow) in &self.rules {
            if matches_path(pattern, path) {
                let len = pattern.len();
                // longest pattern wins; Allow wins a tie (RFC 9309 §2.2.2)
                let better = match best {
                    None => true,
                    Some((n, a)) => len > n || (len == n && *allow && !a),
                };
                if better {
                    best = Some((len, *allow));
                }
            }
        }
        best.map(|(_, allow)| allow).unwrap_or(true)
    }
}

/// Group-aware parse. A run of `User-agent` lines opens a group, and its rules apply
/// only to those agents; our product token outranks `*`.
pub fn parse_robots(text: &str, ua: &str) -> Rules {
    let ua = ua.to_ascii_lowercase();
    let mut specific = Rules::default();
    let mut wildcard = Rules::default();
    let mut in_agents = false;
    let mut group_specific = false;
    let mut group_wildcard = false;

    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            in_agents = false;
            group_specific = false;
            group_wildcard = false;
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        match key.as_str() {
            "user-agent" => {
                if !in_agents {
                    in_agents = true;
                    group_specific = false;
                    group_wildcard = false;
                }
                let v = value.to_ascii_lowercase();
                if v == "*" {
                    group_wildcard = true;
                } else if !v.is_empty() && ua.contains(&v) {
                    group_specific = true;
                }
            }
            "disallow" | "allow" => {
                if value.is_empty() {
                    continue;
                }
                let allow = key == "allow";
                if group_specific {
                    specific.rules.push((value.to_string(), allow));
                } else if group_wildcard {
                    wildcard.rules.push((value.to_string(), allow));
                }
            }
            _ => {}
        }
    }
    if specific.rules.is_empty() {
        wildcard
    } else {
        specific
    }
}

// ---------------------------------------------------------------- extraction

fn entity_char(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" | "#39" => Some('\''),
        "nbsp" => Some(' '),
        "mdash" => Some('—'),
        "ndash" => Some('–'),
        "hellip" => Some('…'),
        "copy" => Some('©'),
        "middot" => Some('·'),
        "rsquo" => Some('’'),
        "lsquo" => Some('‘'),
        "ldquo" => Some('“'),
        "rdquo" => Some('”'),
        n if n.len() > 2 && (n.starts_with("#x") || n.starts_with("#X")) => {
            u32::from_str_radix(&n[2..], 16)
                .ok()
                .and_then(char::from_u32)
        }
        n if n.starts_with('#') && n.len() > 1 => {
            n[1..].parse::<u32>().ok().and_then(char::from_u32)
        }
        _ => None,
    }
}

fn char_len(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        _ => 1,
    }
}

fn decode_entities(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi) = s[i..].find(';') {
                if semi <= 12 {
                    if let Some(ch) = entity_char(&s[i + 1..i + semi]) {
                        out.push(ch);
                        i += semi + 1;
                        continue;
                    }
                }
            }
        }
        let n = char_len(bytes[i]).min(bytes.len() - i);
        out.push_str(&s[i..i + n]);
        i += n;
    }
    out
}

fn strip_tag_block(html: &str, tag: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}");
    let mut out = String::with_capacity(html.len());
    let mut i = 0;
    while let Some(p) = lower[i..].find(&open) {
        let p = i + p;
        out.push_str(&html[i..p]);
        match lower[p..].find(&close) {
            Some(c) => {
                let end = p + c;
                match lower[end..].find('>') {
                    Some(gt) => i = end + gt + 1,
                    None => break,
                }
            }
            None => {
                i = html.len();
                break;
            }
        }
    }
    out.push_str(&html[i.min(html.len())..]);
    out
}

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut intag = false;
    for ch in s.chars() {
        match ch {
            '<' => intag = true,
            '>' => intag = false,
            c if !intag => out.push(c),
            _ => {}
        }
    }
    out
}

/// `<pre>` bodies become placeholders, so the tag stripping and whitespace collapsing
/// below cannot reflow code. They are restored as fenced blocks after.
fn extract_pre(html: &str, blocks: &mut Vec<String>) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len());
    let mut i = 0;
    while let Some(p) = lower[i..].find("<pre") {
        let p = i + p;
        out.push_str(&html[i..p]);
        let open_end = match lower[p..].find('>') {
            Some(gt) => p + gt + 1,
            None => {
                i = html.len();
                break;
            }
        };
        let (body, next) = match lower[open_end..].find("</pre") {
            Some(c) => (&html[open_end..open_end + c], open_end + c),
            None => (&html[open_end..], html.len()),
        };
        blocks.push(decode_entities(&strip_tags(body)).trim_end().to_string());
        out.push_str(&format!("\n\n\u{0}PRE{}\u{0}\n\n", blocks.len() - 1));
        i = match lower[next..].find('>') {
            Some(gt) => next + gt + 1,
            None => html.len(),
        };
    }
    out.push_str(&html[i.min(html.len())..]);
    out
}

/// The largest `<main>`/`<article>` when one is present, else the whole document.
fn main_region(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut best: Option<&str> = None;
    for tag in ["main", "article"] {
        let open = format!("<{tag}");
        let close = format!("</{tag}>");
        let mut from = 0;
        while let Some(p) = lower[from..].find(&open) {
            let p = from + p;
            if let Some(c) = lower[p..].find(&close) {
                let end = p + c + close.len();
                let body = &html[p..end];
                if body.len() > 400 && best.map(|b| body.len() > b.len()).unwrap_or(true) {
                    best = Some(body);
                }
                from = end;
            } else {
                break;
            }
        }
    }
    best.unwrap_or(html).to_string()
}

pub fn html_to_text(html: &str) -> String {
    let mut pre_blocks: Vec<String> = Vec::new();
    let mut s = main_region(html);
    s = extract_pre(&s, &mut pre_blocks);
    for tag in [
        "script", "style", "noscript", "svg", "template", "head", "nav", "aside", "footer",
        "header", "form", "button", "select", "iframe",
    ] {
        s = strip_tag_block(&s, tag);
    }
    for (tag, rep) in [
        ("</p>", "\n\n"),
        ("</div>", "\n"),
        ("</li>", "\n"),
        ("</dt>", "\n"),
        ("</dd>", "\n\n"),
        ("</tr>", "\n"),
        ("</h1>", "\n\n"),
        ("</h2>", "\n\n"),
        ("</h3>", "\n\n"),
        ("</h4>", "\n\n"),
        ("<br>", "\n"),
        ("<br/>", "\n"),
        ("<br />", "\n"),
    ] {
        s = s.replace(tag, rep);
        s = s.replace(&tag.to_ascii_uppercase(), rep);
    }
    let text = collapse(&decode_entities(&strip_tags(&s)));

    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(at) = rest.find("\u{0}PRE") {
        out.push_str(&rest[..at]);
        let after = &rest[at + 4..];
        let end = after.find('\u{0}').unwrap_or(after.len());
        if let Ok(idx) = after[..end].trim().parse::<usize>() {
            if let Some(block) = pre_blocks.get(idx) {
                out.push_str("\n```\n");
                out.push_str(block.trim_end());
                out.push_str("\n```\n");
            }
        }
        rest = if end < after.len() {
            &after[end + 1..]
        } else {
            ""
        };
    }
    out.push_str(rest);
    out
}

fn collapse(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blank = 0;
    for line in s.lines() {
        let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if line.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out.trim().to_string()
}

pub fn extract_title(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    if let Some(start) = lower.find("<title") {
        if let Some(gt) = lower[start..].find('>') {
            let from = start + gt + 1;
            if let Some(end) = lower[from..].find("</title>") {
                return collapse(&decode_entities(&html[from..from + end]));
            }
        }
    }
    String::new()
}

// ---------------------------------------------------------------- passage

fn terms_of(q: &str) -> Vec<String> {
    q.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| t.len() > 2)
        .map(str::to_string)
        .collect()
}

fn score_window(window: &str, terms: &[String]) -> isize {
    let low = window.to_ascii_lowercase();
    let mut score: isize = 0;
    let mut covered = 0;
    for t in terms {
        let hits = low.matches(t.as_str()).count() as isize;
        if hits > 0 {
            covered += 1;
            score += hits.min(3) * 2;
        }
        for decl in [
            "fn ", "struct ", "enum ", "trait ", "impl ", "def ", "class ", "func ",
        ] {
            if low.contains(&format!("{decl}{t}")) || low.contains(&format!("{t}(")) {
                score += 8;
            }
        }
    }
    // breadth beats depth: a window naming four query terms beats one repeating a term
    score + covered * 5
}

/// Trim to `max_chars` around the most specific match, not from the start: a long
/// paragraph can carry its answer two thirds of the way in.
fn excerpt(text: &str, terms: &[String], max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }
    let lower = text.to_ascii_lowercase(); // ASCII-only folding keeps byte offsets aligned
    let mut best: Option<(usize, usize)> = None; // (count, char index)
    for t in terms {
        let count = lower.matches(t.as_str()).count();
        if count == 0 {
            continue;
        }
        if best.map(|(c, _)| count < c).unwrap_or(true) {
            if let Some(b) = lower.find(t.as_str()) {
                best = Some((count, text[..b].chars().count()));
            }
        }
    }
    let pos = best.map(|(_, i)| i).unwrap_or(0);
    let lead = max_chars / 4;
    let mut start = pos.saturating_sub(lead);
    let mut end = (start + max_chars).min(chars.len());
    if end - start < max_chars {
        start = end.saturating_sub(max_chars);
    }
    if end < start {
        end = start;
    }
    chars[start..end].iter().collect()
}

/// A window of whole sentences around the densest match. Sentence windows matter on
/// documentation pages, where a 20 KB paragraph would otherwise be cut at its start
/// before reaching the answer.
pub fn passage(text: &str, query: Option<&str>, max_chars: usize) -> String {
    let Some(q) = query else {
        return text.chars().take(max_chars).collect();
    };
    let terms = terms_of(q);
    if terms.is_empty() {
        return text.chars().take(max_chars).collect();
    }

    let mut units: Vec<String> = Vec::new();
    for para in text.split("\n\n") {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        // fenced code is one unit: splitting it would break the code
        if para.starts_with("```") {
            units.push(para.to_string());
            continue;
        }
        let mut sentence = String::new();
        for ch in para.chars() {
            sentence.push(ch);
            if ch == '.' || ch == '\n' || ch == '。' || ch == '!' || ch == '?' {
                let t = sentence.trim();
                if !t.is_empty() {
                    units.push(t.to_string());
                }
                sentence.clear();
            }
        }
        if !sentence.trim().is_empty() {
            units.push(sentence.trim().to_string());
        }
    }
    if units.is_empty() {
        return text.chars().take(max_chars).collect();
    }

    let budget = max_chars.saturating_sub(1).max(200);
    let mut best = (0usize, 0isize, 0usize);
    for i in 0..units.len() {
        let mut j = i;
        let mut window = String::new();
        while j < units.len() {
            let add = units[j].len() + if window.is_empty() { 0 } else { 2 };
            if window.len() + add > budget && j > i {
                break;
            }
            if !window.is_empty() {
                window.push_str("\n\n");
            }
            window.push_str(&units[j]);
            j += 1;
        }
        let score = score_window(&window, &terms);
        if score > best.1 {
            best = (i, score, j);
        }
    }

    let (start, _, end) = best;
    let mut out = units[start..end].join("\n\n");
    if out.is_empty() {
        return text.chars().take(max_chars).collect();
    }
    // a declaration naming a term is what an agent came for on API docs; guarantee it
    if let Some(decl) = text.lines().find(|l| {
        let low = l.to_ascii_lowercase();
        l.len() < 220
            && terms.iter().any(|t| {
                [
                    "fn ", "struct ", "enum ", "trait ", "impl ", "def ", "class ", "func ",
                ]
                .iter()
                .any(|k| low.contains(&format!("{k}{t}")))
            })
    }) {
        if !out.contains(decl.trim()) {
            out = format!("{}\n\n{}", decl.trim(), out);
        }
    }
    excerpt(&out, &terms, max_chars)
}

/// A passage plus where it sits in the page, so a caller can continue from there.
pub struct Window {
    pub text: String,
    pub start: usize,
    pub next: Option<usize>,
}

/// `from` continues in reading order (plain slice); 0 means answer the query.
pub fn passage_window(text: &str, query: Option<&str>, max_chars: usize, from: usize) -> Window {
    let total = text.chars().count();
    if from > 0 {
        let tail: String = text.chars().skip(from).take(max_chars).collect();
        let end = (from + tail.chars().count()).min(total);
        return Window {
            text: tail,
            start: from,
            next: if end < total { Some(end) } else { None },
        };
    }
    // If the page never mentions the query, a "best window" is arbitrary; the caller
    // is better served by the document itself, from the top.
    if let Some(q) = query {
        let terms = terms_of(q);
        let low = text.to_ascii_lowercase();
        if !terms.is_empty() && !terms.iter().any(|t| low.contains(t.as_str())) {
            let head: String = text.chars().take(max_chars).collect();
            let end = head.chars().count().min(total);
            return Window {
                text: head,
                start: 0,
                next: if end < total { Some(end) } else { None },
            };
        }
    }
    let out = passage(text, query, max_chars);
    let probe: String = out.chars().take(32).collect();
    let start = if probe.is_empty() {
        0
    } else {
        text.find(&probe)
            .map(|b| text[..b].chars().count())
            .unwrap_or(0)
    };
    let end = (start + out.chars().count()).min(total);
    Window {
        text: out,
        start,
        next: if end < total { Some(end) } else { None },
    }
}

// ---------------------------------------------------------------- rendering

/// Drives the optional Playwright helper over its JSON-lines protocol. The helper asks
/// us for every subresource, and each request goes through the same public-address
/// guard, so enabling rendering does not widen what the process can reach.
pub struct Renderer {
    command: Vec<String>,
    timeout: Duration,
    /// One browser at a time: each costs ~1 GB, so parallel renders would hurt the
    /// machine the model is running on.
    permits: std::sync::Arc<tokio::sync::Semaphore>,
}

impl Renderer {
    pub fn new(command: Vec<String>, timeout_ms: u64) -> Self {
        Self {
            command,
            timeout: Duration::from_millis(timeout_ms.max(1000)),
            permits: std::sync::Arc::new(tokio::sync::Semaphore::new(1)),
        }
    }

    pub fn enabled(&self) -> bool {
        !self.command.is_empty()
    }

    pub async fn render(
        &self,
        fetcher: &Fetcher,
        url: &str,
        html: &str,
        content_type: &str,
    ) -> Result<String, String> {
        use base64::Engine as _;
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::process::{ChildStdin, Command};

        if !self.enabled() {
            return Err("renderer not configured".into());
        }
        let _one_at_a_time = self
            .permits
            .acquire()
            .await
            .map_err(|e| format!("renderer lock: {e}"))?;
        // The renderer needs browser and executable paths, not the agent's credentials.
        // Windows needs its own set: without TEMP the browser cannot create a profile and
        // without SystemRoot/ProgramFiles it cannot be found at all. These are paths, not
        // secrets, so passing them does not widen what the renderer can read beyond the
        // filesystem it already runs on. The two NEOSAGE_RENDER_* variables are how an
        // operator points the renderer at a non-standard browser binary or shortens its
        // deadline; they are not credentials either.
        let renderer_env = [
            "PATH",
            "HOME",
            "XDG_CACHE_HOME",
            "XDG_RUNTIME_DIR",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "PLAYWRIGHT_BROWSERS_PATH",
            "TEMP",
            "TMP",
            "USERPROFILE",
            "SystemRoot",
            "SystemDrive",
            "ProgramFiles",
            "ProgramFiles(x86)",
            "ProgramW6432",
            "LOCALAPPDATA",
            "APPDATA",
            "NEOSAGE_RENDER_BROWSER",
            "NEOSAGE_RENDER_TIMEOUT_MS",
        ]
        .into_iter()
        .filter_map(|name| std::env::var_os(name).map(|value| (name, value)));
        let mut child = Command::new(&self.command[0])
            .args(&self.command[1..])
            .env_clear()
            .envs(renderer_env)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("renderer start: {e}"))?;

        let mut stdin: ChildStdin = child.stdin.take().ok_or("renderer stdin")?;
        let stdout = child.stdout.take().ok_or("renderer stdout")?;
        let mut lines = BufReader::new(stdout).lines();
        let mut stderr = child.stderr.take().ok_or("renderer stderr")?;
        let errbuf = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let errbuf2 = errbuf.clone();
        tokio::spawn(async move {
            use tokio::io::AsyncReadExt;
            let mut buf = [0u8; 2048];
            while let Ok(n) = stderr.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                if let Ok(mut s) = errbuf2.lock() {
                    s.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if s.len() > 4000 {
                        s.truncate(4000);
                    }
                }
            }
        });

        let init = serde_json::json!({
            "url": url,
            "html": html,
            "content_type": if content_type.contains("xhtml") { "application/xhtml+xml" } else { "text/html" },
            "max_bytes": fetcher.max_bytes,
        });
        stdin
            .write_all(format!("{init}\n").as_bytes())
            .await
            .map_err(|e| format!("renderer write: {e}"))?;
        stdin
            .flush()
            .await
            .map_err(|e| format!("renderer flush: {e}"))?;

        let outcome = tokio::time::timeout(self.timeout, async {
            loop {
                let line = match lines.next_line().await.map_err(|e| format!("renderer read: {e}"))? {
                    Some(l) => l,
                    None => return Err("renderer closed its output".to_string()),
                };
                let msg: serde_json::Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                match msg.get("type").and_then(|v| v.as_str()) {
                    Some("html") => {
                        let body = msg.get("body").and_then(|v| v.as_str()).unwrap_or_default();
                        let bytes = base64::engine::general_purpose::STANDARD
                            .decode(body)
                            .map_err(|e| format!("renderer base64: {e}"))?;
                        return Ok(String::from_utf8_lossy(&bytes).to_string());
                    }
                    Some("error") => {
                        let m = msg.get("message").and_then(|v| v.as_str()).unwrap_or("render failed");
                        return Err(format!("renderer: {m}"));
                    }
                    Some("fetch") => {
                        let id = msg.get("id").cloned().unwrap_or(serde_json::Value::Null);
                        let target = msg.get("url").and_then(|v| v.as_str()).unwrap_or_default().to_string();
                        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("GET").to_string();
                        let reply = match fetcher.fetch_binary(&target, &method).await {
                            Ok((status, headers, body)) => serde_json::json!({
                                "id": id,
                                "status": status,
                                "headers": headers.into_iter().collect::<std::collections::HashMap<_, _>>(),
                                "body": base64::engine::general_purpose::STANDARD.encode(body),
                            }),
                            Err(e) => serde_json::json!({ "id": id, "error": e }),
                        };
                        stdin
                            .write_all(format!("{reply}\n").as_bytes())
                            .await
                            .map_err(|e| format!("renderer write: {e}"))?;
                        stdin.flush().await.map_err(|e| format!("renderer flush: {e}"))?;
                    }
                    _ => {}
                }
            }
        })
        .await;

        let _ = child.kill().await;
        // give the stderr reader a moment to drain what the helper already wrote
        tokio::time::sleep(std::time::Duration::from_millis(120)).await;
        let tail = errbuf
            .lock()
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let with_tail = |e: String| {
            if tail.is_empty() {
                e
            } else {
                format!("{e} [{tail}]")
            }
        };
        match outcome {
            Ok(Ok(html)) => Ok(html),
            Ok(Err(e)) => Err(with_tail(e)),
            Err(_) => Err(with_tail("renderer timed out".into())),
        }
    }
}

// ---------------------------------------------------------------- fetch

pub struct Fetcher {
    ua: String,
    timeout: Duration,
    max_bytes: usize,
    max_redirects: usize,
    respect_robots: bool,
    robots: Mutex<lru::LruCache<String, (Instant, Rules)>>,
}

#[derive(serde::Deserialize, serde::Serialize)]
pub struct Page {
    pub url: String,
    pub fragment: Option<String>,
    pub title: String,
    pub text: String,
    #[serde(rename = "page_truncated")]
    pub truncated: bool,
}

impl Fetcher {
    pub fn new(
        timeout_ms: u64,
        max_bytes: usize,
        max_redirects: usize,
        respect_robots: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            ua: format!("blackwall-search/{} (+local agent)", env!("CARGO_PKG_VERSION")),
            timeout: Duration::from_millis(timeout_ms),
            max_bytes: max_bytes.max(16 * 1024),
            max_redirects,
            respect_robots,
            robots: Mutex::new(lru::LruCache::new(64.try_into().expect("non-zero"))),
        })
    }

    async fn robots_for(&self, url: &Url) -> Rules {
        let origin = url.origin().ascii_serialization();
        if let Ok(mut cache) = self.robots.lock() {
            if let Some((at, rules)) = cache.get(&origin) {
                if at.elapsed() < Duration::from_secs(3600) {
                    return rules.clone();
                }
            }
        }
        let mut rules = Rules::default();
        if let Ok(mut robots_url) = url.join("/robots.txt") {
            robots_url.set_query(None);
            robots_url.set_fragment(None);
            if let Ok((resp, _)) = self.get_pinned(robots_url).await {
                if resp.status().is_success() {
                    if let Ok((body, _)) = self.read_capped_with(resp, 512 * 1024).await {
                        rules = parse_robots(&String::from_utf8_lossy(&body), &self.ua);
                    }
                }
            }
        }
        if let Ok(mut cache) = self.robots.lock() {
            cache.put(origin, (Instant::now(), rules.clone()));
        }
        rules
    }

    /// Connect to the validated address, not to whatever DNS says at connect time.
    async fn get_pinned(&self, url: Url) -> Result<(reqwest::Response, Url), String> {
        let host = url.host_str().ok_or("url: no host")?.to_string();
        let port = url.port_or_known_default().ok_or("url: no port")?;
        let addr = resolve_public(&host, port)?;
        let client = Client::builder()
            .timeout(self.timeout)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(self.ua.clone())
            .no_proxy()
            .resolve(&host, addr)
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        let resp = client
            .get(url.clone())
            .send()
            .await
            .map_err(|e| format!("fetch: {e}"))?;
        Ok((resp, url))
    }

    /// Read in chunks and stop at the cap, so a huge or endless body cannot grow the
    /// process. `resp.bytes()` would buffer the whole thing first.
    async fn read_capped(&self, resp: reqwest::Response) -> Result<(Vec<u8>, bool), String> {
        self.read_capped_with(resp, self.max_bytes).await
    }

    async fn read_capped_with(
        &self,
        mut resp: reqwest::Response,
        limit: usize,
    ) -> Result<(Vec<u8>, bool), String> {
        let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
        let mut truncated = false;
        while let Some(chunk) = resp.chunk().await.map_err(|e| format!("body: {e}"))? {
            if buf.len() + chunk.len() > limit {
                let room = limit.saturating_sub(buf.len());
                buf.extend_from_slice(&chunk[..room]);
                truncated = true;
                break;
            }
            buf.extend_from_slice(&chunk);
        }
        Ok((buf, truncated))
    }

    /// The final URL, raw HTML and media type, before extraction.
    pub async fn load(&self, raw: &str) -> Result<(Url, Vec<u8>, String, bool), String> {
        let mut url = normalize_url(raw)?;
        let mut hops = 0;
        let (resp, final_url) = loop {
            if self.respect_robots {
                let rules = self.robots_for(&url).await;
                if !rules.allows(url.path()) {
                    return Err(format!("robots.txt disallows {}", url.path()));
                }
            }
            let (resp, sent_url) = self.get_pinned(url.clone()).await?;
            if resp.status().is_redirection() {
                hops += 1;
                if hops > self.max_redirects {
                    return Err("too many redirects".into());
                }
                let loc = resp
                    .headers()
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .ok_or("redirect without location")?;
                let next = sent_url.join(loc).map_err(|e| format!("redirect: {e}"))?;
                url = normalize_url(next.as_str())?;
                continue;
            }
            break (resp, sent_url);
        };

        let status = resp.status();
        if !status.is_success() {
            return Err(format!("http {}", status.as_u16()));
        }
        let ctype = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !(ctype.starts_with("text/")
            || ctype.contains("html")
            || ctype.contains("xml")
            || ctype.contains("pdf")
            || ctype.is_empty())
        {
            return Err(format!("unsupported content-type {ctype}"));
        }

        let (bytes, truncated) = if ctype.contains("pdf") || resp_starts_like_pdf(&ctype) {
            // a PDF has to arrive whole or pdftotext cannot parse it
            self.read_capped_with(resp, self.max_bytes.max(32 * 1024 * 1024))
                .await?
        } else {
            self.read_capped(resp).await?
        };
        Ok((final_url, bytes, ctype, truncated))
    }

    pub async fn read_rendered(&self, renderer: &Renderer, raw: &str) -> Result<Page, String> {
        let (url, bytes, ctype, truncated) = self.load(raw).await?;
        if is_pdf(&ctype, &bytes) {
            return Err("a PDF has no scripts to run".into());
        }
        let html = decode_body(&bytes, &ctype);
        let rendered = renderer.render(self, url.as_str(), &html, &ctype).await?;
        Ok(extract(&url, &rendered, truncated))
    }

    pub async fn read(&self, raw: &str) -> Result<Page, String> {
        let (url, bytes, ctype, truncated) = self.load(raw).await?;
        if is_pdf(&ctype, &bytes) {
            let text = pdf_to_text(&bytes, self.timeout).await?;
            return Ok(Page {
                url: url.to_string(),
                fragment: url.fragment().map(str::to_string),
                title: String::new(),
                text,
                truncated,
            });
        }
        Ok(extract(&url, &decode_body(&bytes, &ctype), truncated))
    }

    /// One guarded GET for the renderer's resource requests: public destination only,
    /// no redirects (the helper treats a redirected subresource as a failure), capped.
    pub async fn fetch_binary(
        &self,
        raw: &str,
        method: &str,
    ) -> Result<(u16, Vec<(String, String)>, Vec<u8>), String> {
        let url = normalize_url(raw)?;
        let host = url.host_str().ok_or("url: no host")?.to_string();
        let port = url.port_or_known_default().ok_or("url: no port")?;
        let addr = resolve_public(&host, port)?;
        let client = Client::builder()
            .timeout(self.timeout)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(self.ua.clone())
            .no_proxy()
            .resolve(&host, addr)
            .build()
            .map_err(|e| format!("http client: {e}"))?;
        let req = if method.eq_ignore_ascii_case("HEAD") {
            client.head(url)
        } else {
            client.get(url)
        };
        let resp = req.send().await.map_err(|e| format!("fetch: {e}"))?;
        let status = resp.status().as_u16();
        let headers = resp
            .headers()
            .iter()
            .map(|(k, v)| {
                (
                    k.as_str().to_ascii_lowercase(),
                    v.to_str().unwrap_or_default().to_string(),
                )
            })
            .collect::<Vec<_>>();
        let (body, _) = self.read_capped(resp).await?;
        Ok((status, headers, body))
    }
}

/// A PDF served as octet-stream still deserves the larger limit.
fn resp_starts_like_pdf(ctype: &str) -> bool {
    ctype.contains("octet-stream")
}

fn is_pdf(ctype: &str, bytes: &[u8]) -> bool {
    ctype.contains("application/pdf") || bytes.starts_with(b"%PDF-")
}

/// Poppler does the parsing; the text is capped so a 900-page PDF cannot flood the
/// context. No shell is involved: bytes in, text out.
async fn pdf_to_text(bytes: &[u8], timeout: Duration) -> Result<String, String> {
    use tokio::io::AsyncWriteExt;
    let mut child = tokio::process::Command::new("pdftotext")
        .args(["-layout", "-", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("pdf: pdftotext not available ({e})"))?;
    let mut stdin = child.stdin.take().ok_or("pdf: stdin")?;
    let data = bytes.to_vec();
    tokio::spawn(async move {
        let _ = stdin.write_all(&data).await;
        let _ = stdin.shutdown().await;
    });
    let out = tokio::time::timeout(timeout, child.wait_with_output())
        .await
        .map_err(|_| "pdf: extraction timed out".to_string())?
        .map_err(|e| format!("pdf: {e}"))?;
    if !out.status.success() && out.stdout.is_empty() {
        return Err("pdf: no text extracted (scanned PDFs need OCR)".into());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(collapse(&decode_entities(&text)))
}

fn extract(url: &Url, html: &str, truncated: bool) -> Page {
    Page {
        url: url.to_string(),
        fragment: url.fragment().map(str::to_string),
        title: extract_title(html),
        text: html_to_text(html),
        truncated,
    }
}

/// Honour a declared single-byte charset; otherwise UTF-8 lossy.
fn decode_body(bytes: &[u8], ctype: &str) -> String {
    let charset = ctype
        .split(';')
        .filter_map(|p| p.trim().strip_prefix("charset="))
        .map(|c| c.trim_matches('"').to_ascii_lowercase())
        .next()
        .unwrap_or_default();
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) if matches!(charset.as_str(), "iso-8859-1" | "latin1" | "windows-1252") => {
            bytes.iter().map(|b| *b as char).collect()
        }
        Err(_) => String::from_utf8_lossy(bytes).to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_destinations_are_refused() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "198.18.0.1",
            "240.0.0.1",
            "::1",
        ] {
            assert!(!is_public(ip.parse().unwrap()), "{ip} should be refused");
        }
        for ip in ["1.1.1.1", "93.184.216.34", "2606:4700:4700::1111"] {
            assert!(is_public(ip.parse().unwrap()), "{ip} should be allowed");
        }
    }

    #[test]
    fn only_http_and_https() {
        assert!(normalize_url("file:///etc/passwd").is_err());
        assert!(normalize_url("gopher://x.test/1").is_err());
        assert!(normalize_url("https://example.com/a#frag").is_ok());
    }

    #[test]
    fn robots_groups_do_not_leak() {
        let r = parse_robots(
            "User-agent: badbot\nDisallow: /\n\nUser-agent: *\nDisallow: /private\n",
            "neosage",
        );
        assert!(r.allows("/"));
        assert!(!r.allows("/private/x"));
    }

    #[test]
    fn robots_specific_agent_beats_wildcard() {
        let r = parse_robots(
            "User-agent: *\nDisallow: /\n\nUser-agent: neosage\nAllow: /\n",
            "neosage",
        );
        assert!(r.allows("/anything"));
    }

    #[test]
    fn robots_patterns_support_wildcards_and_anchors() {
        let r = parse_robots(
            "User-agent: *\nDisallow: /*.pdf$\nDisallow: /tmp/*/cache\n",
            "neosage",
        );
        assert!(!r.allows("/files/a.pdf"));
        assert!(r.allows("/files/a.pdf.html"));
        assert!(!r.allows("/tmp/x/cache"));
        assert!(r.allows("/tmp/x/other"));
    }

    #[test]
    fn robots_blank_disallow_allows_all() {
        let r = parse_robots("User-agent: *\nDisallow:\n", "neosage");
        assert!(r.allows("/anything"));
    }

    #[test]
    fn html_becomes_readable_text() {
        let html = "<html><head><title>T &amp; T</title><style>x{}</style></head>\
                    <body><nav>menu</nav><script>var a=1;</script><h1>Hello</h1>\
                    <p>One &lt;two&gt;.</p><p>Three</p><footer>foot</footer></body></html>";
        assert_eq!(extract_title(html), "T & T");
        let t = html_to_text(html);
        assert!(!t.contains("menu"), "nav dropped: {t}");
        assert!(!t.contains("foot"), "footer dropped: {t}");
        assert!(!t.contains("var a"), "script dropped: {t}");
        assert!(!t.contains("{"), "style dropped: {t}");
        assert!(t.contains("Hello"));
        assert!(t.contains("One <two>."));
    }

    #[test]
    fn code_blocks_keep_their_layout() {
        let html =
            "<body><p>Example:</p><pre><code>fn main() {\n    let x = 1;\n}\n</code></pre></body>";
        let t = html_to_text(html);
        assert!(t.contains("```"), "fenced: {t}");
        assert!(t.contains("    let x = 1;"), "indentation kept: {t}");
    }

    #[test]
    fn numeric_entities_decode() {
        assert_eq!(decode_entities("A&#8212;B&#x41;"), "A—BA");
        assert_eq!(decode_entities("100% & more"), "100% & more");
    }

    #[test]
    fn passage_follows_the_question() {
        let text = format!(
            "{}\n\n{}\n\n{}",
            "filler ".repeat(30),
            "tokio select! races several futures and completes when one is ready, cancelling the rest",
            "filler ".repeat(30)
        );
        let p = passage(&text, Some("tokio select races futures"), 200);
        assert!(
            p.contains("tokio select!"),
            "picked the relevant paragraph: {p}"
        );
    }

    #[test]
    fn passage_finds_a_match_deep_in_a_long_block() {
        let long = format!(
            "{} The needle is the borrow checker rule.\n{}",
            "x ".repeat(400),
            "y ".repeat(400)
        );
        let p = passage(&long, Some("borrow checker rule"), 300);
        assert!(p.contains("needle"), "window centred on the match: {p}");
    }

    #[test]
    fn passage_keeps_code_fences_whole() {
        let text = "intro text\n\n```\nfn x() {\n    y();\n}\n```\n\noutro";
        let p = passage(text, Some("intro"), 400);
        assert!(p.contains("```"));
    }

    #[test]
    fn passage_window_continues_where_it_left_off() {
        let text = "alpha beta gamma delta ".repeat(200);
        let first = passage_window(&text, Some("gamma"), 200, 0);
        let next = first.next.expect("more text remains");
        assert_eq!(first.start, 0);
        let second = passage_window(&text, None, 200, next);
        assert_eq!(second.start, next);
        assert_ne!(
            first.text, second.text,
            "the continuation is different text"
        );
    }

    #[test]
    fn a_page_without_the_query_gives_its_start() {
        let text = "alpha beta gamma ".repeat(100);
        let w = passage_window(&text, Some("kubernetes"), 120, 0);
        assert!(
            w.text.starts_with("alpha"),
            "falls back to the document start"
        );
        assert!(w.next.is_some());
    }

    #[test]
    fn passage_window_reports_the_end() {
        let text = "short page";
        let w = passage_window(text, None, 1000, 0);
        assert_eq!(w.text, "short page");
        assert!(w.next.is_none(), "nothing left after the last window");
    }

    #[test]
    fn passage_without_query_takes_the_start() {
        assert_eq!(passage("alpha beta gamma", None, 5), "alpha");
    }

    #[test]
    fn preserves_definition_list_boundaries_in_indexable_text() {
        let html = "<main><dl><dt>Selection</dt><dd>Whether to instance on each point.</dd><DT>Instance</DT><DD>The input geometry.</DD></dl></main>";
        assert_eq!(
            html_to_text(html),
            "Selection\nWhether to instance on each point.\n\nInstance\nThe input geometry."
        );
    }
}
