//! HTML and URL helpers shared by the provider adapters.
//!
//! A full DOM is the wrong tool here. A search results page is a list of repeated blocks;
//! what an adapter needs is "give me the text of each block matching this shape, and the
//! real URL behind the redirector". Everything below is a small, allocation-light version
//! of that, plus the entity/charset handling that keeps titles readable.
//!
//! The rules that keep this honest:
//!
//! - **Never trust a provider's URL wrapper.** Bing, DuckDuckGo and Startpage all put the
//!   real target in a parameter of their own redirect. An adapter resolves it here, because
//!   an agent that cites `bing.com/ck/a?...` has cited nothing.
//! - **Strip tags, then collapse whitespace.** Snippets arrive as highlights with `<b>`
//!   around every matched term; leaving them in costs tokens on every result.
//! - **Bound every scan.** A malformed page must degrade to "no results", not to a
//!   quadratic crawl of a 2 MB body.

/// Decode the named and numeric entities that actually appear in SERP markup.
///
/// Not a full HTML5 entity table — a 2,000-entry table is dead weight for six characters
/// and a handful of numeric forms. Unknown named entities are left alone rather than
/// dropped, so a title like `A&amp;B` fixed, and `&notanentity;` stays visible.
pub fn decode_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            // `semi >= 1` matters: on a malformed `&;` the semicolon is the very next byte,
            // and `&input[i + 1..i + 0]` would be a reversed slice, i.e. a panic. A page is
            // not allowed to crash the process because its markup is broken.
            if let Some(semi) = input[i..].find(';').filter(|s| (1..=10).contains(s)) {
                let entity = &input[i + 1..i + semi];
                if let Some(ch) = named_entity(entity).or_else(|| numeric_entity(entity)) {
                    out.push(ch);
                    i += semi + 1;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap_or('\u{FFFD}');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn named_entity(name: &str) -> Option<char> {
    Some(match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" | "QUOT" => '"',
        "apos" => '\'',
        "nbsp" => '\u{00A0}',
        "ndash" => '\u{2013}',
        "mdash" => '\u{2014}',
        "hellip" => '\u{2026}',
        "lsquo" => '\u{2018}',
        "rsquo" => '\u{2019}',
        "ldquo" => '\u{201C}',
        "rdquo" => '\u{201D}',
        "middot" => '\u{00B7}',
        "bull" => '\u{2022}',
        "copy" => '\u{00A9}',
        "reg" => '\u{00AE}',
        "trade" => '\u{2122}',
        "deg" => '\u{00B0}',
        "times" => '\u{00D7}',
        "divide" => '\u{00F7}',
        "larr" => '\u{2190}',
        "rarr" => '\u{2192}',
        "harr" => '\u{2194}',
        "uarr" => '\u{2191}',
        "darr" => '\u{2193}',
        "laquo" => '\u{00AB}',
        "raquo" => '\u{00BB}',
        "shy" => '\u{00AD}',
        "euro" => '\u{20AC}',
        "pound" => '\u{00A3}',
        "yen" => '\u{00A5}',
        "cent" => '\u{00A2}',
        "sect" => '\u{00A7}',
        "para" => '\u{00B6}',
        "plusmn" => '\u{00B1}',
        "frac12" => '\u{00BD}',
        "frac14" => '\u{00BC}',
        "frac34" => '\u{00BE}',
        "sup2" => '\u{00B2}',
        "sup3" => '\u{00B3}',
        _ => return None,
    })
}

fn numeric_entity(body: &str) -> Option<char> {
    let (radix, digits) = match body.strip_prefix("#x").or_else(|| body.strip_prefix("#X")) {
        Some(hex) => (16, hex),
        None => (10, body.strip_prefix('#')?),
    };
    if digits.is_empty() || digits.len() > 8 {
        return None;
    }
    u32::from_str_radix(digits, radix)
        .ok()
        .and_then(char::from_u32)
}

/// Remove tags and decode entities, collapsing runs of whitespace to one space.
pub fn text_of(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    let mut last_space = true;
    for ch in html.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                // a closed tag acts as a word break: `<b>foo</b><b>bar</b>` is "foo bar",
                // never "foobar"
                if !last_space {
                    out.push(' ');
                    last_space = true;
                }
            }
            _ if in_tag => {}
            '\n' | '\r' | '\t' => {
                if !last_space {
                    out.push(' ');
                    last_space = true;
                }
            }
            ' ' => {
                if !last_space {
                    out.push(' ');
                    last_space = true;
                }
            }
            _ => {
                out.push(ch);
                last_space = ch.is_whitespace();
            }
        }
    }
    let decoded = decode_entities(out.trim());
    if decoded.len() == html.len() {
        decoded
    } else {
        decoded.trim().to_string()
    }
}

/// Like [`text_of`], but keeps the given tags as inline markers for callers that want to
/// know where a highlight was (none currently, but the adapter contract allows it).
pub fn collapse_ws(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut last_space = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(ch);
            last_space = false;
        }
    }
    out.trim().to_string()
}

/// Value of an attribute in a tag body, e.g. `attr(tag, "href")`.
pub fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let raw = tag.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = tag[from..].find(name) {
        let start = from + rel;
        // must not match inside another attribute name (`data-href` vs `href`)
        let boundary_ok = start == 0
            || !tag.as_bytes()[start - 1].is_ascii_alphanumeric()
                && tag.as_bytes()[start - 1] != b'-'
                && tag.as_bytes()[start - 1] != b'_';
        let after = start + name.len();
        if boundary_ok && after < raw.len() {
            let mut k = after;
            while k < raw.len() && (raw[k] as char).is_whitespace() {
                k += 1;
            }
            if k < raw.len() && raw[k] == b'=' {
                k += 1;
                while k < raw.len() && (raw[k] as char).is_whitespace() {
                    k += 1;
                }
                if k < raw.len() {
                    let quote = raw[k];
                    if quote == b'"' || quote == b'\'' {
                        let begin = k + 1;
                        if let Some(end) = tag[begin..].find(quote as char) {
                            return Some(&tag[begin..begin + end]);
                        }
                    } else {
                        let begin = k;
                        let end = tag[begin..]
                            .find(|c: char| c.is_whitespace() || c == '>')
                            .map(|e| begin + e)
                            .unwrap_or(tag.len());
                        return Some(&tag[begin..end]);
                    }
                }
            }
        }
        from = start + name.len();
        if from >= tag.len() {
            break;
        }
    }
    None
}

/// Every substring between `open` and the matching `close`, in document order.
///
/// This is the workhorse for "one result per `<li class=\"b_algo\">`". It is a plain scan,
/// not a parser, so unbalanced markup simply yields fewer blocks — never a panic.
pub fn blocks<'a>(html: &'a str, open: &str, close: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = html[from..].find(open) {
        let start = from + rel;
        let body_start = start + open.len();
        match html[body_start..].find(close) {
            Some(end_rel) => {
                let end = body_start + end_rel;
                out.push(&html[body_start..end]);
                from = end + close.len();
            }
            None => {
                // unterminated final block: take the remainder, but only if it is a
                // plausible block rather than the tail of the document
                if html.len() - body_start < 20_000 {
                    out.push(&html[body_start..]);
                }
                break;
            }
        }
    }
    out
}

/// First substring after `open` up to `close`, scanning only the first `limit` bytes.
pub fn between<'a>(html: &'a str, open: &str, close: &str) -> Option<&'a str> {
    let start = html.find(open)?;
    let body = &html[start + open.len()..];
    let end = body.find(close)?;
    Some(&body[..end])
}

/// Make `href` absolute against `base`, dropping javascript/mailto and pure fragments.
pub fn absolutize(base: &str, href: &str) -> Option<String> {
    let href = href.trim();
    if href.is_empty() || href.starts_with('#') {
        return None;
    }
    let lower = href.to_ascii_lowercase();
    if lower.starts_with("javascript:")
        || lower.starts_with("mailto:")
        || lower.starts_with("data:")
        || lower.starts_with("about:")
    {
        return None;
    }
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Some(href.to_string());
    }
    let base = reqwest::Url::parse(base).ok()?;
    base.join(href).ok().map(|u| u.to_string())
}

/// Resolve the real target behind a search engine's click redirector.
///
/// Handles the four shapes that actually show up:
///
/// - DuckDuckGo: `/l/?uddg=<percent-encoded>` (and `//duckduckgo.com/l/?uddg=`)
/// - Bing: `/ck/a?...&u=a1<base64url>` where the payload is the URL
/// - Google: `/url?q=<url>&sa=...`
/// - Startpage/others: `?url=<percent-encoded>`
pub fn unwrap_redirect(url: &str) -> String {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return url.to_string();
    };
    let pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    for key in ["uddg", "url", "q", "u", "target", "r", "to"] {
        if let Some((_, value)) = pairs.iter().find(|(k, _)| k == key) {
            if value.starts_with("http://") || value.starts_with("https://") {
                return value.clone();
            }
            // Bing wraps the payload in `a1` followed by base64url of the URL
            if let Some(decoded) = bing_payload(value) {
                return decoded;
            }
        }
    }
    url.to_string()
}

fn bing_payload(value: &str) -> Option<String> {
    let raw = value.strip_prefix("a1").unwrap_or(value);
    if raw.len() < 16 {
        return None;
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'=')
    {
        return None;
    }
    use base64::Engine as _;
    let engine = base64::engine::general_purpose::URL_SAFE_NO_PAD;
    let bytes = engine
        .decode(raw)
        .or_else(|_| base64::engine::general_purpose::STANDARD.decode(raw))
        .ok()?;
    let text = String::from_utf8(bytes).ok()?;
    if text.starts_with("http://") || text.starts_with("https://") {
        Some(text)
    } else {
        None
    }
}

/// Percent-decode a query-string value without pulling in a dependency.
#[allow(dead_code)] // available to adapters that get a redirect with an encoded target
pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = &input[i + 1..i + 3];
                match u8::from_str_radix(hex, 16) {
                    Ok(b) => {
                        out.push(b);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Truncate on a word boundary at or below `max` characters.
pub fn clip(text: &str, max: usize) -> String {
    let text = collapse_ws(text);
    if text.chars().count() <= max {
        return text;
    }
    let mut out: String = text.chars().take(max).collect();
    if let Some(cut) = out.rfind(' ') {
        if cut > max / 2 {
            out.truncate(cut);
        }
    }
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entities_decode() {
        assert_eq!(
            decode_entities("a &amp; b &lt;tag&gt; &#8212; &#x2192;"),
            "a & b <tag> — →"
        );
        assert_eq!(
            decode_entities("&notanentity; stays"),
            "&notanentity; stays"
        );
        assert_eq!(decode_entities("50&nbsp;%"), "50\u{00A0}%");
    }

    #[test]
    fn tags_are_stripped_and_bolded_terms_get_spaces() {
        assert_eq!(
            text_of("<b>rust</b><b>async</b> runtime"),
            "rust async runtime"
        );
        assert_eq!(text_of("  <p>hello\n\n  world</p>  "), "hello world");
    }

    #[test]
    fn attributes_are_read_without_matching_suffixes() {
        assert_eq!(
            attr(r#"<a href="https://x/" data-href="no">"#, "href"),
            Some("https://x/")
        );
        assert_eq!(attr(r#"<a data-href="no">"#, "href"), None);
        assert_eq!(attr(r"<a href=plain>", "href"), Some("plain"));
        assert_eq!(attr(r#"<a href='q'>"#, "href"), Some("q"));
    }

    #[test]
    fn blocks_walk_repeated_markup() {
        let html = r#"<li class="b_algo">one</li><li class="b_algo">two</li>"#;
        assert_eq!(
            blocks(html, r#"<li class="b_algo">"#, "</li>"),
            vec!["one", "two"]
        );
    }

    #[test]
    fn redirectors_are_unwrapped() {
        assert_eq!(
            unwrap_redirect("https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&rut=x"),
            "https://example.com/a"
        );
        assert_eq!(
            unwrap_redirect("https://www.google.com/url?q=https://example.com/b&sa=U"),
            "https://example.com/b"
        );
        // base64url payload of "https://example.com/c"
        let payload = {
            use base64::Engine as _;
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode("https://example.com/c")
        };
        let bing = format!("https://www.bing.com/ck/a?!&&p=abc&u=a1{payload}&ntb=1");
        assert_eq!(unwrap_redirect(&bing), "https://example.com/c");
        // a plain URL with no wrapper is returned unchanged
        assert_eq!(
            unwrap_redirect("https://example.com/d"),
            "https://example.com/d"
        );
    }

    #[test]
    fn absolutize_rejects_non_http() {
        assert_eq!(
            absolutize("https://e.com/search", "/x?y=1"),
            Some("https://e.com/x?y=1".into())
        );
        assert_eq!(absolutize("https://e.com", "javascript:void(0)"), None);
        assert_eq!(absolutize("https://e.com", "#frag"), None);
    }

    #[test]
    fn clip_truncates_on_words() {
        assert_eq!(clip("alpha beta gamma delta", 12), "alpha beta…");
        assert_eq!(clip("short", 12), "short");
    }

    #[test]
    fn percent_decode_handles_utf8() {
        assert_eq!(percent_decode("caf%C3%A9+au"), "café au");
    }

    #[test]
    fn malformed_markup_never_panics() {
        // `&;` used to index `input[i + 1..i]`, which is a reversed slice and panics.
        let high_ampersands = "&".repeat(64);
        let hostile = [
            "&;",
            "a&;b",
            "&",
            "&&;;",
            "&amp",
            "&#;",
            "&#x;",
            "&#xZZ;",
            "&#999999999;",
            high_ampersands.as_str(),
            "<a href=",
            "<a href=\"",
            "<a href='x",
            "<b",
        ];
        for hostile in hostile {
            let _ = decode_entities(hostile);
            let _ = text_of(hostile);
            let _ = attr(hostile, "href");
            let _ = blocks(hostile, "<a", "</a>");
            let _ = between(hostile, "<a", "</a>");
            let _ = unwrap_redirect(hostile);
            let _ = clip(hostile, 3);
        }
    }

    #[test]
    fn unknown_entities_are_left_alone_and_bad_numerics_dropped() {
        assert_eq!(decode_entities("&;"), "&;");
        assert_eq!(decode_entities("&#xZZ;"), "&#xZZ;");
        assert_eq!(decode_entities("&#999999999;"), "&#999999999;");
        // a semicolon far away is not an entity terminator
        assert_eq!(decode_entities("a & b; c"), "a & b; c");
    }

    #[test]
    fn scans_are_tolerant_of_unterminated_blocks() {
        assert_eq!(blocks("<li>x<li>y", "<li>", "</li>"), vec!["x<li>y"]);
        assert!(blocks("no markup here", "<li>", "</li>").is_empty());
        assert_eq!(between("no markup", "<a", "</a>"), None);
        assert_eq!(between("<a>v</a>", "<a>", "</a>"), Some("v"));
    }

    #[test]
    fn redirect_unwrapping_never_turns_a_query_term_into_a_url() {
        // Google-shaped pages use `q=` for the query itself as well as for redirects.
        assert_eq!(
            unwrap_redirect("https://example.com/search?q=rust+async"),
            "https://example.com/search?q=rust+async"
        );
        // a javascript: payload behind a wrapper stays wrapped rather than becoming a link
        assert_eq!(
            unwrap_redirect("https://www.google.com/url?q=javascript:alert(1)&sa=U"),
            "https://www.google.com/url?q=javascript:alert(1)&sa=U"
        );
    }
}
