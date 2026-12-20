//! General web sources: the ones that answer "what pages exist about this".
//!
//! These are the providers that carry the broadest recall and the highest block risk, so
//! they are also the ones that most need the engine's politeness machinery. Each adapter
//! here is responsible for three things and nothing else:
//!
//! 1. Build the exact URL/POST body the source expects for this query (including
//!    `freshness` and site restrictions where the source supports them).
//! 2. Recognise the "you are not welcome" answer, and report it as
//!    [`ProviderError::Blocked`] rather than as zero results.
//! 3. Parse one result list into [`RawResult`]s, with the provider redirector unwrapped so
//!    the URL an agent cites is the real one.
//!
//! Adding a provider here is the cheapest way to widen recall: implement the trait, register
//! it in this file's [`catalog`], and it is picked up by the engine, the profiles, the
//! `providers` tool and the health tracker with no further wiring.
//!
//! Parsing functions are deliberately separate from the async `search` methods and take a
//! `&str` body, so every adapter can be exercised offline against a captured fixture.

use crate::engine::providers::{
    Caps, Kind, Provider, ProviderCtx, ProviderError, ProviderQuery, RawResult,
};
use crate::engine::{http, parse, query};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

pub fn catalog() -> Vec<std::sync::Arc<dyn Provider>> {
    vec![
        std::sync::Arc::new(Bing),
        std::sync::Arc::new(Brave),
        std::sync::Arc::new(Marginalia),
        std::sync::Arc::new(Mojeek),
        std::sync::Arc::new(DuckDuckGo),
        std::sync::Arc::new(Searx),
        std::sync::Arc::new(Stract),
        std::sync::Arc::new(Wiby),
        std::sync::Arc::new(Mwmbl),
    ]
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Percent-encode a query for a `?param=` slot.
pub(crate) fn urlencode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 3);
    for byte in input.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Append a `site:` restriction to the query text for providers that accept the operator.
///
/// Appending to the free-text query (rather than a provider-specific parameter) is what a
/// human types, and every source here understands `site:` well enough that a wrong guess
/// costs precision rather than the whole result list.
fn with_site(text: &str, domain: Option<&str>) -> String {
    match domain.map(str::trim).filter(|d| !d.is_empty()) {
        Some(d) => format!("{text} site:{d}"),
        None => text.to_string(),
    }
}

/// Whether a body is one of this adapter's own challenge pages.
///
/// `http` already recognises the generic interstitials before an adapter sees them; this is
/// the per-source check for the cases whose markup is distinctive (a captcha titled page, a
/// throttle notice), so a fixture replay and a live request take the same decision.
fn blocked_body(body: &str, extra_markers: &[&str]) -> bool {
    if http::looks_like_challenge(body) {
        return true;
    }
    let low = body.to_ascii_lowercase();
    extra_markers.iter().any(|m| low.contains(m))
}

/// Truncate to both the caller's wish and the provider's own cap.
fn finish(out: &mut Vec<RawResult>, q: &ProviderQuery<'_>, cap: usize) {
    out.truncate(q.max_results.min(cap));
}

/// Skip the remainder of an opening tag.
///
/// `parse::between(html, "class=\"b_caption\"", "</div>")` hands back the fragment starting
/// inside the tag (`...>text`). Feeding that straight to `text_of` leaves a stray `>` at the
/// front of every snippet, so the tag tail is dropped first.
fn after_tag(fragment: &str) -> &str {
    match fragment.find('>') {
        Some(i) => &fragment[i + 1..],
        None => fragment,
    }
}

/// Resolve a result href: decode entities, make it absolute, unwrap a click redirector.
fn real_url(base: &str, href: &str) -> Option<String> {
    let decoded = parse::decode_entities(href);
    let absolute = parse::absolutize(base, &decoded)?;
    let unwrapped = parse::unwrap_redirect(&absolute);
    if unwrapped.starts_with("http://") || unwrapped.starts_with("https://") {
        Some(unwrapped)
    } else {
        None
    }
}

/// Join a Mwmbl-style `[{value, is_bold}]` fragment array into plain text.
///
/// Mwmbl — and several other open indexes — return highlighted fragments rather than a
/// string. Concatenating `value` in order reconstructs the text exactly, including the
/// spacing that the encoder kept inside the fragments.
pub(crate) fn fragments_to_text(value: &Value) -> String {
    match value {
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o) => {
                        if let Some(s) = o.get("value").and_then(Value::as_str) {
                            out.push_str(s);
                        }
                    }
                    _ => {}
                }
            }
            parse::collapse_ws(&out)
        }
        Value::String(s) => parse::collapse_ws(s),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Bing — highest recall general index
// ---------------------------------------------------------------------------

/// Bing. The priority adapter: one page carries ten organic results across the whole web.
///
/// Result links go through Bing's own `/ck/a?...&u=a1<base64url>` redirector; the target is
/// unwrapped so an agent cites the page and not `www.bing.com`.
pub struct Bing;

/// Bing's freshness filter values, read from the date-filter menu Bing renders in its own
/// SERP (`filters=ex1%3a%22ez1%22` for the last 24 hours, `ez2` week, `ez3` month, and an
/// epoch-day range for a year).
fn bing_filter(freshness: &str) -> Option<String> {
    match freshness {
        "day" => Some("ex1%3a%22ez1%22".to_string()),
        "week" => Some("ex1%3a%22ez2%22".to_string()),
        "month" => Some("ex1%3a%22ez3%22".to_string()),
        "year" => {
            // `ez5_<startDay>_<endDay>` where the numbers are days since the Unix epoch.
            let today = query::since_epoch(0) / 86_400;
            let end = today + 1;
            let start = end.saturating_sub(365);
            Some(format!("ex1%3a%22ez5_{start}_{end}%22"))
        }
        _ => None,
    }
}

fn bing_url(q: &ProviderQuery<'_>) -> String {
    let mut url = format!(
        "https://www.bing.com/search?q={}",
        urlencode(&with_site(q.text, q.include_domains))
    );
    if let Some(filter) = q.freshness.and_then(bing_filter) {
        url.push_str("&filters=");
        url.push_str(&filter);
        url.push_str("&FORM=000017");
    }
    url
}

/// Parse one organic-result list.
fn parse_bing(html: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    if blocked_body(
        html,
        &["unusual traffic from your computer network", "b_captcha"],
    ) {
        return Err(ProviderError::Blocked("bing captcha interstitial".into()));
    }
    let mut out = Vec::new();
    for block in parse::blocks(html, "<li class=\"b_algo", "</li>") {
        if out.len() >= max {
            break;
        }
        if let Some(result) = bing_result(block, out.len()) {
            out.push(result);
        }
    }
    if out.is_empty() {
        // A genuine zero-result SERP is a `li.b_no` "There are no results for ..." block.
        if html.contains("class=\"b_no\"") || html.contains("There are no results for") {
            return Ok(Vec::new());
        }
        if !html.contains("id=\"b_results\"") {
            return Err(ProviderError::Parse(
                "bing: no result list on the page".into(),
            ));
        }
        return Ok(Vec::new());
    }
    Ok(out)
}

/// Extract title, real URL, snippet and rank from one `li.b_algo` block.
fn bing_result(block: &str, rank: usize) -> Option<RawResult> {
    // The organic result is the `h2 > a`; other anchors in the block are a site icon,
    // "Read more" and site links.
    let heading = parse::blocks(block, "<h2", "</h2>").into_iter().next()?;
    let a_start = heading.find("<a")?;
    let after_a = &heading[a_start..];
    let tag_end = after_a.find('>')?;
    let tag = &after_a[..tag_end];
    let href = parse::attr(tag, "href")?;
    let url = real_url("https://www.bing.com/", href)?;
    let title_end = after_a[tag_end + 1..]
        .find("</a>")
        .map(|e| tag_end + 1 + e)
        .unwrap_or(after_a.len());
    let title = parse::text_of(&after_a[tag_end + 1..title_end]);
    if title.is_empty() {
        return None;
    }
    // Snippet lives in `.b_caption`; cut the "Read more" affordance before stripping tags so
    // it does not end up in every snippet.
    let mut snippet = String::new();
    if let Some(caption) = parse::between(block, "class=\"b_caption\"", "</div>") {
        let caption = after_tag(caption);
        let cut = caption
            .find("<a class=\"b_algoReadMore\"")
            .or_else(|| caption.find("<a class=\"b_snippetReadMore\""))
            .unwrap_or(caption.len());
        snippet = parse::text_of(&caption[..cut]);
    }
    Some(RawResult::new(title, url, snippet, rank))
}

#[async_trait]
impl Provider for Bing {
    fn name(&self) -> &'static str {
        "bing"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        // Highest recall of the SERP sources; it should win a tie against a narrower one.
        1.15
    }

    fn caps(&self) -> Caps {
        // Freshness (the `filters=` menu) and `site:` both work on the public SERP.
        // Content is not fetched here; the engine's fetch layer owns page text.
        Caps::new(true, true, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        1100
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let resp = ctx
            .http
            .get(
                self.name(),
                &bing_url(q),
                &[],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(ProviderError::Http {
                status: resp.status,
                detail: "bing returned a non-success status".into(),
            });
        }
        let mut out = parse_bing(&resp.body, q.max_results.min(self.caps().max_results))?;
        finish(&mut out, q, self.caps().max_results);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Brave — independent index, 20 organic results per page
// ---------------------------------------------------------------------------

/// Brave Search.
///
/// Brave cloaks every result behind an opaque `/go/v1/<token>` link. The token is resolved
/// through Brave's own "Check this link" interstitial (`?confirm`), which names the real
/// destination; that is the only reliable way to cite the page rather than the redirector,
/// because the breadcrumb Brave renders in the SERP is only a prettified hint. Resolution is
/// bounded to the results actually returned and run concurrently.
pub struct Brave;

struct BraveHit {
    title: String,
    snippet: String,
    /// SERP breadcrumb (`https://host › a › b`), used only as a fallback if resolution fails.
    cite: String,
    /// Cloaked target (`/go/v1/...`) or a direct URL when Brave did not cloak.
    token: Option<String>,
}

/// Brave's `tf=` freshness parameter.
fn brave_tf(freshness: &str) -> Option<&'static str> {
    match freshness {
        "day" => Some("pd"),
        "week" => Some("pw"),
        "month" => Some("pm"),
        "year" => Some("py"),
        _ => None,
    }
}

fn brave_url(q: &ProviderQuery<'_>) -> String {
    let mut url = format!(
        "https://search.brave.com/search?q={}",
        urlencode(&with_site(q.text, q.include_domains))
    );
    if let Some(tf) = q.freshness.and_then(brave_tf) {
        url.push_str("&tf=");
        url.push_str(tf);
    }
    url
}

/// Split the SERP into `data-type="web"` blocks and extract the fields Brave exposes.
fn parse_brave(html: &str, max: usize) -> Result<Vec<BraveHit>, ProviderError> {
    let low = html.to_ascii_lowercase();
    if low.contains("noresults:true") || low.contains("noresults:!0") {
        return Ok(Vec::new());
    }
    if blocked_body(
        html,
        &[
            "challenge-platform",
            "verify you are human",
            "captcha-form",
            "id=\"px-captcha\"",
        ],
    ) {
        return Err(ProviderError::Blocked("brave challenge page".into()));
    }
    // Each web result starts at a `data-type="web"` marker; the next marker bounds the block.
    let mut starts = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = html[from..].find("data-type=\"web\"") {
        starts.push(from + rel);
        from += rel + 1;
        if starts.len() >= max.saturating_mul(2).max(8) {
            break;
        }
    }
    let mut hits = Vec::new();
    for (i, &start) in starts.iter().enumerate() {
        if hits.len() >= max {
            break;
        }
        let end = starts.get(i + 1).copied().unwrap_or(html.len());
        if let Some(hit) = brave_hit(&html[start..end]) {
            hits.push(hit);
        }
    }
    if hits.is_empty() {
        return Err(ProviderError::Parse(
            "brave: no organic result blocks in the page".into(),
        ));
    }
    Ok(hits)
}

fn brave_hit(block: &str) -> Option<BraveHit> {
    // The first anchor is the result itself; the title and snippet follow it.
    let href_rel = block.find("href=\"")?;
    let href_start = href_rel + "href=\"".len();
    let href_end = block[href_start..].find('"').map(|e| href_start + e)?;
    let href = parse::decode_entities(&block[href_start..href_end]);
    let token = if href.starts_with("/go/v1/")
        || href.starts_with("http://")
        || href.starts_with("https://")
    {
        Some(href)
    } else {
        None
    };
    let title_tag_rel = block.find("class=\"title search-snippet-title")?;
    let tag_end = block[title_tag_rel..]
        .find('>')
        .map(|e| title_tag_rel + e)?;
    let tag = &block[title_tag_rel..tag_end];
    let title = parse::attr(tag, "title")
        .map(parse::text_of)
        .filter(|t| !t.is_empty())
        .or_else(|| {
            let start = tag_end + 1;
            let end = block[start..]
                .find("</div>")
                .map(|e| start + e)
                .unwrap_or(block.len());
            Some(parse::text_of(&block[start..end]))
        })
        .unwrap_or_default();
    if title.is_empty() && token.is_none() {
        return None;
    }
    let snippet = block
        .find("class=\"content")
        .and_then(|rel| {
            let start = block[rel..].find('>').map(|e| rel + e + 1)?;
            let end = block[start..]
                .find("</div>")
                .map(|e| start + e)
                .unwrap_or(block.len());
            Some(parse::text_of(&block[start..end]))
        })
        .unwrap_or_default();
    let cite = block
        .find("<cite")
        .and_then(|c| {
            let end = block[c..].find("</cite>").map(|e| c + e)?;
            Some(parse::text_of(&block[c..end]))
        })
        .unwrap_or_default();
    Some(BraveHit {
        title,
        snippet,
        cite,
        token,
    })
}

/// The real destination named by Brave's "Check this link" interstitial.
fn brave_destination(html: &str) -> Option<String> {
    let mut from = 0usize;
    while let Some(rel) = html[from..].find("class=\"destination") {
        let pos = from + rel;
        let start = html[..pos].rfind('<').unwrap_or(pos);
        let end = html[pos..].find('>').map(|e| pos + e)?;
        let tag = &html[start..end];
        if let Some(href) = parse::attr(tag, "href") {
            let href = parse::decode_entities(href);
            if href.starts_with("http://") || href.starts_with("https://") {
                return Some(href);
            }
        }
        from = end.saturating_add(1);
    }
    None
}

/// URL reconstructed from Brave's SERP breadcrumb.
///
/// Returns `(url, exact)`. A breadcrumb whose path segments are clean
/// (`rust-lang.github.io › async-book › 08_ecosystem › 00_chapter.html`) is the real target,
/// so it can be used without a second request — which matters, because Brave rate-limits
/// aggressive clients hard. A prettified segment (`... › the state of async rust: runtimes`)
/// is a title rather than a path, so only the host is guaranteed; the caller then resolves
/// the cloaked link through Brave's own interstitial, using this host URL as last resort.
fn brave_cite_url(cite: &str) -> Option<(String, bool)> {
    let cite = parse::collapse_ws(cite);
    // The cite is `https://<!--[0-->host › a › b`: stripping the comment leaves a space in
    // the scheme, so the host part is joined back into a single token.
    let mut parts = cite.split('›');
    let first = parts.next()?.trim();
    let base: String = first.split_whitespace().collect();
    if !base.starts_with("http://") && !base.starts_with("https://") {
        return None;
    }
    let crumbs: Vec<&str> = parts.map(str::trim).filter(|s| !s.is_empty()).collect();
    let clean = !crumbs.is_empty()
        && crumbs.iter().all(|c| {
            c.chars().all(|ch| {
                ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '~' | '/' | '@')
            })
        });
    if clean {
        Some((
            format!("{}/{}", base.trim_end_matches('/'), crumbs.join("/")),
            true,
        ))
    } else {
        Some((base, false))
    }
}

async fn resolve_brave(ctx: &ProviderCtx, hit: &BraveHit) -> Option<String> {
    let token = hit.token.as_deref()?;
    if token.starts_with("http://") || token.starts_with("https://") {
        return Some(parse::unwrap_redirect(token));
    }
    let url = format!("https://search.brave.com{token}?confirm");
    // These are cheap navigation requests to the same host; a short floor keeps them from
    // being a burst while still fitting in the engine's deadline.
    let resp = ctx
        .http
        .get(
            "brave",
            &url,
            &[("referer", "https://search.brave.com/")],
            Duration::from_millis(120),
        )
        .await
        .ok()?;
    if !resp.is_success() {
        return None;
    }
    brave_destination(&resp.body)
}

#[async_trait]
impl Provider for Brave {
    fn name(&self) -> &'static str {
        "brave"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        1.1
    }

    fn caps(&self) -> Caps {
        Caps::new(true, true, false, 20)
    }

    fn min_interval_ms(&self) -> u64 {
        1200
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let resp = ctx
            .http
            .get(
                self.name(),
                &brave_url(q),
                &[],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(ProviderError::Http {
                status: resp.status,
                detail: "brave returned a non-success status".into(),
            });
        }
        let cap = q.max_results.min(self.caps().max_results);
        let hits = parse_brave(&resp.body, cap)?;
        if hits.is_empty() {
            return Ok(Vec::new());
        }
        // Use the SERP breadcrumb directly when it is an exact path; only the results whose
        // breadcrumb is a prettified title cost a second request to Brave, which keeps the
        // adapter well under Brave's rate limit.
        let cited: Vec<Option<(String, bool)>> =
            hits.iter().map(|h| brave_cite_url(&h.cite)).collect();
        let ambiguous: Vec<usize> = cited
            .iter()
            .enumerate()
            .filter(|(_, c)| !matches!(c, Some((_, true))))
            .map(|(i, _)| i)
            .collect();
        let mut resolved: Vec<Option<String>> = vec![None; hits.len()];
        if !ambiguous.is_empty() {
            let answers =
                futures::future::join_all(ambiguous.iter().map(|&i| resolve_brave(ctx, &hits[i])))
                    .await;
            for (answer, &i) in answers.into_iter().zip(ambiguous.iter()) {
                resolved[i] = answer;
            }
        }
        let mut out = Vec::new();
        for (i, hit) in hits.iter().enumerate() {
            let fallback = cited[i].as_ref().map(|(url, _)| url.clone());
            let Some(url) = resolved[i].clone().or(fallback) else {
                continue;
            };
            let title = if hit.title.is_empty() {
                url.clone()
            } else {
                hit.title.clone()
            };
            out.push(RawResult::new(title, url, hit.snippet.clone(), out.len()));
        }
        finish(&mut out, q, self.caps().max_results);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Marginalia — indie / non-commercial web
// ---------------------------------------------------------------------------

/// Marginalia Search: small, hand-tuned, strong on personal sites and the old web.
///
/// The host runs a polite "Wait For A Moment" throttle under load. That page is an
/// interstitial, not an empty result set, so it is reported as a block.
pub struct Marginalia;

fn marginalia_url(q: &ProviderQuery<'_>) -> String {
    format!(
        "https://old-search.marginalia.nu/search?query={}",
        urlencode(q.text)
    )
}

fn parse_marginalia(html: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    if html.contains("Wait For A Moment") || html.contains("barraged by queries from bots") {
        return Err(ProviderError::Blocked(
            "marginalia bot-throttle wait page".into(),
        ));
    }
    if blocked_body(html, &["ddos protection", "just a moment"]) {
        return Err(ProviderError::Blocked("marginalia challenge page".into()));
    }
    let mut out = Vec::new();
    for block in parse::blocks(html, "<section data-ms-rank=", "</section>") {
        if out.len() >= max {
            break;
        }
        let Some(heading) = parse::between(block, "<h2", "</h2>") else {
            continue;
        };
        let Some(a_start) = heading.find("<a") else {
            continue;
        };
        let rest = &heading[a_start..];
        let Some(tag_end) = rest.find('>') else {
            continue;
        };
        let href = parse::attr(&rest[..tag_end], "href").unwrap_or_default();
        let Some(url) = real_url("https://old-search.marginalia.nu/", href) else {
            continue;
        };
        let title_end = rest[tag_end + 1..]
            .find("</a>")
            .map(|e| tag_end + 1 + e)
            .unwrap_or(rest.len());
        let title = parse::text_of(&rest[tag_end + 1..title_end]);
        if title.is_empty() {
            continue;
        }
        let snippet = parse::between(block, "<p class=\"description\"", "</p>")
            .map(|s| parse::text_of(after_tag(s)))
            .unwrap_or_default();
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    if out.is_empty() {
        if html.contains("Showing 0 search results") || html.contains("id=\"results\"") {
            return Ok(Vec::new());
        }
        return Err(ProviderError::Parse(
            "marginalia: no result sections on the page".into(),
        ));
    }
    Ok(out)
}

#[async_trait]
impl Provider for Marginalia {
    fn name(&self) -> &'static str {
        "marginalia"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        // Curated and independent, but a small corpus: useful colour, not a primary index.
        0.85
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 25)
    }

    fn min_interval_ms(&self) -> u64 {
        // A small host that explicitly throttles bursts.
        1500
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let resp = ctx
            .http
            .get(
                self.name(),
                &marginalia_url(q),
                &[],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(ProviderError::Http {
                status: resp.status,
                detail: "marginalia returned a non-success status".into(),
            });
        }
        let mut out = parse_marginalia(&resp.body, q.max_results.min(self.caps().max_results))?;
        finish(&mut out, q, self.caps().max_results);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Mojeek — independent index, own crawler
// ---------------------------------------------------------------------------

/// Mojeek, which runs its own crawler and does not resell another index.
///
/// From some networks (including the machine this was developed on) Mojeek answers a search
/// with an ALTCHA/captcha page. That is reported as `Blocked`, never as an empty web.
pub struct Mojeek;

fn mojeek_url(q: &ProviderQuery<'_>) -> String {
    format!(
        "https://www.mojeek.com/search?q={}",
        urlencode(&with_site(q.text, q.include_domains))
    )
}

fn mojeek_captcha(html: &str) -> bool {
    html.contains("<title>Captcha")
        || html.contains("captcha-wrap")
        || html.contains("page_specific/altcha")
        || html.contains("complete this challenge")
}

fn parse_mojeek(html: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    if mojeek_captcha(html) {
        return Err(ProviderError::Blocked("mojeek captcha challenge".into()));
    }
    if blocked_body(html, &["automated queries"]) {
        return Err(ProviderError::Blocked("mojeek bot wall".into()));
    }
    let Some(list_start) = html
        .find("<ul class=\"results-standard\"")
        .or_else(|| html.find("<ul class=\"results-standard\">"))
    else {
        if html.contains("There are no results") || html.contains("No results") {
            return Ok(Vec::new());
        }
        return Err(ProviderError::Parse(
            "mojeek: results list missing from the page".into(),
        ));
    };
    let list = &html[list_start..];
    let list = &list[..list.find("</ul>").unwrap_or(list.len())];
    let mut out = Vec::new();
    for block in parse::blocks(list, "<li", "</li>") {
        if out.len() >= max {
            break;
        }
        let Some(heading) = parse::between(block, "<h2", "</h2>") else {
            continue;
        };
        let Some(a_start) = heading.find("<a") else {
            continue;
        };
        let rest = &heading[a_start..];
        let Some(tag_end) = rest.find('>') else {
            continue;
        };
        let href = parse::attr(&rest[..tag_end], "href").unwrap_or_default();
        let Some(url) = real_url("https://www.mojeek.com/", href) else {
            continue;
        };
        let title_end = rest[tag_end + 1..]
            .find("</a>")
            .map(|e| tag_end + 1 + e)
            .unwrap_or(rest.len());
        let title = parse::text_of(&rest[tag_end + 1..title_end]);
        if title.is_empty() {
            continue;
        }
        let snippet = parse::between(block, "<p class=\"s\"", "</p>")
            .or_else(|| parse::between(block, "<p class=\"snippet\"", "</p>"))
            .map(|s| parse::text_of(after_tag(s)))
            .unwrap_or_default();
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    if out.is_empty() && (html.contains("no-results") || html.contains("There are no results")) {
        return Ok(Vec::new());
    }
    Ok(out)
}

#[async_trait]
impl Provider for Mojeek {
    fn name(&self) -> &'static str {
        "mojeek"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        0.95
    }

    fn caps(&self) -> Caps {
        Caps::new(false, true, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        1200
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let resp = ctx
            .http
            .get(
                self.name(),
                &mojeek_url(q),
                &[],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(ProviderError::Http {
                status: resp.status,
                detail: "mojeek returned a non-success status".into(),
            });
        }
        let mut out = parse_mojeek(&resp.body, q.max_results.min(self.caps().max_results))?;
        finish(&mut out, q, self.caps().max_results);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// DuckDuckGo — HTML endpoint, POST
// ---------------------------------------------------------------------------

/// DuckDuckGo's no-JavaScript HTML endpoint.
///
/// DDG decides per IP whether to answer or to serve its anomaly interstitial; when it
/// challenges, that is [`ProviderError::Blocked`]. When it answers, result links are direct.
pub struct DuckDuckGo;

fn ddg_df(freshness: &str) -> Option<&'static str> {
    match freshness {
        "day" => Some("d"),
        "week" => Some("w"),
        "month" => Some("m"),
        "year" => Some("y"),
        _ => None,
    }
}

fn parse_ddg(html: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let low = html.to_ascii_lowercase();
    if low.contains("anomaly-modal")
        || low.contains("anomaly_modal")
        || low.contains("challenge-form")
        || blocked_body(html, &["unusual traffic from your computer network"])
    {
        return Err(ProviderError::Blocked("ddg anomaly interstitial".into()));
    }
    if low.contains("class=\"no-results\"") || low.contains("no results.") {
        return Ok(Vec::new());
    }
    if low.contains("search_form_homepage") && !low.contains("result__a") {
        return Err(ProviderError::Blocked(
            "ddg served its home page instead of results".into(),
        ));
    }
    let mut out = Vec::new();
    let mut from = 0usize;
    while out.len() < max {
        let Some(rel) = low[from..].find("class=\"result__a\"") else {
            break;
        };
        let pos = from + rel;
        let a_start = html[..pos]
            .rfind("<a ")
            .or_else(|| html[..pos].rfind("<a"))
            .unwrap_or(pos);
        let Some(close_rel) = html[pos..].find('>') else {
            from = pos + 1;
            continue;
        };
        let tag_end = pos + close_rel;
        let tag = &html[a_start..tag_end];
        let href = parse::attr(tag, "href").unwrap_or_default();
        let title_start = tag_end + 1;
        let title_end = html[title_start..]
            .find("</a>")
            .map(|e| title_start + e)
            .unwrap_or(html.len());
        let title = parse::text_of(&html[title_start..title_end]);
        let snippet = html[title_end..]
            .find("class=\"result__snippet\"")
            .and_then(|rel| {
                let p = title_end + rel;
                let start = html[p..].find('>').map(|e| p + e + 1)?;
                let slice = &html[start..];
                let end = slice
                    .find("</a>")
                    .or_else(|| slice.find("</div>"))
                    .unwrap_or(slice.len());
                Some(parse::text_of(&slice[..end]))
            })
            .unwrap_or_default();
        from = title_end.max(pos + 1);
        if title.is_empty() {
            continue;
        }
        let Some(url) = real_url("https://html.duckduckgo.com/", href) else {
            continue;
        };
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    if out.is_empty() {
        if low.contains("result__a") {
            return Err(ProviderError::Parse(
                "ddg: result anchors present but unreadable".into(),
            ));
        }
        return Err(ProviderError::Blocked(
            "ddg: page carried no result markup (likely challenged)".into(),
        ));
    }
    Ok(out)
}

#[async_trait]
impl Provider for DuckDuckGo {
    fn name(&self) -> &'static str {
        "ddg"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        1.0
    }

    fn caps(&self) -> Caps {
        // `df=` maps to day/week/month/year and `site:` is understood.
        Caps::new(true, true, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        // The strictest front-end in the set; ask it rarely.
        1500
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let mut form: Vec<(&str, String)> = vec![
            ("q", with_site(q.text, q.include_domains)),
            ("b", String::new()),
        ];
        if let Some(df) = q.freshness.and_then(ddg_df) {
            form.push(("df", df.to_string()));
        }
        let resp = ctx
            .http
            .post_form(
                self.name(),
                "https://html.duckduckgo.com/html/",
                &form,
                &[],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(ProviderError::Http {
                status: resp.status,
                detail: "ddg returned a non-success status".into(),
            });
        }
        let mut out = parse_ddg(&resp.body, q.max_results.min(self.caps().max_results))?;
        finish(&mut out, q, self.caps().max_results);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// SearXNG — pool of public metasearch instances
// ---------------------------------------------------------------------------

/// SearXNG, reached through a pool of public instances that still serve `format=json`.
///
/// No single instance is dependable: public nodes are behind Cloudflare, rate-limit hard, or
/// disable the JSON API. The adapter rotates through the pool in order, skips an instance
/// that challenges or fails, and only reports `Blocked` when every attempt was refused. An
/// instance that answers with JSON and an empty result list is a genuine empty result.
pub struct Searx;

/// Instances observed serving `format=json`. Order is rough reliability, not preference: the
/// rotation start moves every call, so none of them is the only path.
const SEARX_POOL: &[&str] = &[
    "https://www.isci.si",
    "https://searx.dresden.network",
    "https://search.unredacted.org",
    "https://searx.be",
    "https://search.inetol.net",
    "https://opnxng.com",
    "https://priv.au",
    "https://search.rhscz.eu",
    "https://paulgo.io",
    "https://baresearch.org",
    "https://searx.tiekoetter.com",
];

static SEARX_ROTATION: AtomicUsize = AtomicUsize::new(0);

fn searx_time_range(freshness: &str) -> Option<&'static str> {
    match freshness {
        "day" => Some("day"),
        "week" => Some("week"),
        "month" => Some("month"),
        "year" => Some("year"),
        _ => None,
    }
}

fn searx_url(base: &str, q: &ProviderQuery<'_>) -> String {
    let mut url = format!(
        "{base}/search?q={}&format=json",
        urlencode(&with_site(q.text, q.include_domains))
    );
    if let Some(range) = q.freshness.and_then(searx_time_range) {
        url.push_str("&time_range=");
        url.push_str(range);
    }
    url
}

/// Markers used by the front-ends that wrap public SearXNG instances.
fn searx_challenge(body: &str) -> bool {
    let low = body.to_ascii_lowercase();
    [
        "verifying your browser",
        "security check",
        "making sure you're not a bot",
        "making sure you are not a bot",
        "just a moment",
        "too many requests",
        "enable javascript and cookies to continue",
        "ddos protection",
        "anubis",
    ]
    .iter()
    .any(|m| low.contains(m))
}

/// Parse a SearXNG `?format=json` body.
fn parse_searx_body(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let trimmed = body.trim_start();
    if !trimmed.starts_with('{') && !trimmed.starts_with('[') {
        if searx_challenge(body) || http::looks_like_challenge(body) {
            return Err(ProviderError::Blocked("searx instance challenge".into()));
        }
        return Err(ProviderError::Parse("searx: non-JSON response".into()));
    }
    let parsed: Value =
        serde_json::from_str(body).map_err(|e| ProviderError::Parse(format!("searx json: {e}")))?;
    let results = parsed
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if results.is_empty() {
        // An empty list with dead engines means the instance could not search at all; that
        // is not "the web has nothing", so the caller tries the next instance.
        let unresponsive = parsed
            .get("unresponsive_engines")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        if unresponsive > 0 {
            return Err(ProviderError::Parse(format!(
                "searx: {unresponsive} engines unresponsive"
            )));
        }
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in &results {
        if out.len() >= max {
            break;
        }
        let url = item
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        if !url.starts_with("http://") && !url.starts_with("https://") {
            continue;
        }
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .map(parse::text_of)
            .unwrap_or_default();
        let mut snippet = item
            .get("content")
            .and_then(Value::as_str)
            .map(parse::text_of)
            .unwrap_or_default();
        if snippet.is_empty() {
            snippet = item
                .get("publishedDate")
                .and_then(Value::as_str)
                .map(parse::text_of)
                .unwrap_or_default();
        }
        let mut result = RawResult::new(
            if title.is_empty() { url } else { &title },
            url,
            snippet,
            out.len(),
        );
        if let Some(score) = item.get("score").and_then(Value::as_f64) {
            result = result.with_score(score);
        }
        out.push(result);
    }
    Ok(out)
}

#[async_trait]
impl Provider for Searx {
    fn name(&self) -> &'static str {
        "searx"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        // It is a meta-index of other indexes; useful breadth, never a primary citation.
        0.9
    }

    fn caps(&self) -> Caps {
        Caps::new(true, true, false, 20)
    }

    fn min_interval_ms(&self) -> u64 {
        900
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let start = SEARX_ROTATION.fetch_add(1, Ordering::Relaxed);
        // Three tries keeps the worst case near three seconds, comfortably inside the
        // engine's deadline while still giving the pool a real chance to answer.
        let attempts = SEARX_POOL.len().min(3);
        let mut challenged = 0usize;
        let mut last_error: Option<ProviderError> = None;
        for i in 0..attempts {
            let base = SEARX_POOL[(start + i) % SEARX_POOL.len()];
            let url = searx_url(base, q);
            let outcome = ctx
                .http
                .get(
                    self.name(),
                    &url,
                    &[("accept", "application/json, text/plain, */*")],
                    Duration::from_millis(300),
                )
                .await;
            match outcome {
                Ok(resp) if resp.is_success() => {
                    match parse_searx_body(&resp.body, q.max_results.min(self.caps().max_results)) {
                        Ok(mut results) => {
                            finish(&mut results, q, self.caps().max_results);
                            return Ok(results);
                        }
                        Err(ProviderError::Blocked(detail)) => {
                            challenged += 1;
                            last_error = Some(ProviderError::Blocked(detail));
                        }
                        Err(other) => last_error = Some(other),
                    }
                }
                Ok(resp) => {
                    last_error = Some(ProviderError::Http {
                        status: resp.status,
                        detail: format!("searx instance {}", base),
                    });
                }
                Err(ProviderError::Blocked(detail)) => {
                    challenged += 1;
                    last_error = Some(ProviderError::Blocked(detail));
                }
                Err(other) => last_error = Some(other),
            }
        }
        if challenged >= attempts {
            return Err(ProviderError::Blocked(format!(
                "all {attempts} searx instances challenged"
            )));
        }
        Err(last_error.unwrap_or(ProviderError::Parse("searx: every instance failed".into())))
    }
}

// ---------------------------------------------------------------------------
// Stract — open-source index (hosted API currently unavailable)
// ---------------------------------------------------------------------------

/// Stract, an independent open-source index.
///
/// Upstream documents `POST /beta/api/search` with a JSON `{"query": ...}` body and returns
/// an `ApiSearchResult` (`{"_type":"websites","webpages":[...]}`). The hosted endpoint no
/// longer exists: `stract.com` now serves a brand-tracking product and every `/beta/api/*`
/// route answers 404. The parser below is written against the response schema in the
/// upstream source so it is ready if the API returns (or a self-hosted Stract is pointed at).
///
/// `search` performs the documented route as a GET so the failure is reported as a real HTTP
/// status rather than silence; the documented POST needs a JSON-body helper on
/// `engine::http`, which is outside this file's scope.
pub struct Stract;

const STRACT_API: &str = "https://stract.com/beta/api/search";

fn stract_url(q: &ProviderQuery<'_>) -> String {
    format!(
        "{STRACT_API}?query={}&numResults={}&flattenResponse=true",
        urlencode(&with_site(q.text, q.include_domains)),
        q.max_results.clamp(1, 100)
    )
}

fn stract_snippet(item: &Value) -> String {
    let text = item
        .get("snippet")
        .and_then(|s| s.get("text"))
        .and_then(|t| t.get("fragments"))
        .and_then(Value::as_array);
    let mut out = String::new();
    if let Some(fragments) = text {
        for fragment in fragments {
            if let Some(s) = fragment.get("text").and_then(Value::as_str) {
                out.push_str(s);
            }
        }
    }
    let snippet = parse::collapse_ws(&out);
    if snippet.is_empty() {
        item.get("snippet")
            .and_then(|s| s.get("date"))
            .and_then(Value::as_str)
            .map(parse::text_of)
            .unwrap_or_default()
    } else {
        snippet
    }
}

fn parse_stract(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("stract json: {e}")))?;
    let list = if parsed.get("_type").and_then(Value::as_str) == Some("websites") {
        parsed.get("webpages").and_then(Value::as_array)
    } else {
        // The non-flattened `SearchResult` is externally tagged: {"Websites": {...}}.
        parsed
            .get("Websites")
            .and_then(|w| w.get("webpages"))
            .and_then(Value::as_array)
            .or_else(|| parsed.get("webpages").and_then(Value::as_array))
    };
    let Some(webpages) = list else {
        return Err(ProviderError::Parse(
            "stract: response has no webpages array".into(),
        ));
    };
    let mut out = Vec::new();
    for item in webpages {
        if out.len() >= max {
            break;
        }
        let url = item
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        if !url.starts_with("http://") && !url.starts_with("https://") {
            continue;
        }
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .map(parse::text_of)
            .unwrap_or_default();
        let snippet = stract_snippet(item);
        out.push(RawResult::new(
            if title.is_empty() { url } else { &title },
            url,
            snippet,
            out.len(),
        ));
    }
    Ok(out)
}

#[async_trait]
impl Provider for Stract {
    fn name(&self) -> &'static str {
        "stract"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        0.9
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 20)
    }

    fn min_interval_ms(&self) -> u64 {
        900
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let resp = ctx
            .http
            .get(
                self.name(),
                &stract_url(q),
                &[("accept", "application/json, text/plain, */*")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(ProviderError::Http {
                status: resp.status,
                detail: "stract beta api is gone upstream (documented route is POST JSON)".into(),
            });
        }
        let mut out = parse_stract(&resp.body, q.max_results.min(self.caps().max_results))?;
        finish(&mut out, q, self.caps().max_results);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Wiby — small hand-curated index
// ---------------------------------------------------------------------------

/// Wiby, a deliberately tiny hand-curated index of the old, simple web. Low weight because
/// it is small and thematically narrow; when it has something, it is often the only source
/// that does.
pub struct Wiby;

fn wiby_url(q: &ProviderQuery<'_>) -> String {
    format!("https://wiby.me/?q={}", urlencode(q.text))
}

fn parse_wiby(html: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    if blocked_body(html, &["captcha-wrap", "complete this challenge"]) {
        return Err(ProviderError::Blocked("wiby challenge page".into()));
    }
    let mut out = Vec::new();
    for block in parse::blocks(html, "<blockquote>", "</blockquote>") {
        if out.len() >= max {
            break;
        }
        let Some(a_start) = block.find("<a class=\"tlink\"") else {
            continue;
        };
        let Some(tag_end) = block[a_start..].find('>').map(|e| a_start + e) else {
            continue;
        };
        let href = parse::attr(&block[a_start..tag_end], "href").unwrap_or_default();
        let Some(url) = real_url("https://wiby.me/", href) else {
            continue;
        };
        let title_end = block[tag_end + 1..]
            .find("</a>")
            .map(|e| tag_end + 1 + e)
            .unwrap_or(block.len());
        let title = parse::text_of(&block[tag_end + 1..title_end]);
        if title.is_empty() {
            continue;
        }
        // Drop the `<p class="url">` line; the snippet is what follows it.
        let tail = &block[title_end..];
        let snippet_html = if let Some(rel) = tail.find("<p class=\"url\"") {
            let end = tail[rel..]
                .find("</p>")
                .map(|e| rel + e + 4)
                .unwrap_or(tail.len());
            &tail[end..]
        } else {
            tail
        };
        let snippet = parse::text_of(snippet_html);
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    if out.is_empty() {
        if html.contains("That's everything I could find")
            || html.contains("That&#39;s everything I could find")
            || html.contains("no results")
        {
            return Ok(Vec::new());
        }
        return Err(ProviderError::Parse(
            "wiby: no result blocks in the page".into(),
        ));
    }
    Ok(out)
}

#[async_trait]
impl Provider for Wiby {
    fn name(&self) -> &'static str {
        "wiby"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        // A tiny curio index: never let it outrank a real web index.
        0.6
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        // A hobby host; be a guest.
        1500
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let resp = ctx
            .http
            .get(
                self.name(),
                &wiby_url(q),
                &[],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(ProviderError::Http {
                status: resp.status,
                detail: "wiby returned a non-success status".into(),
            });
        }
        let mut out = parse_wiby(&resp.body, q.max_results.min(self.caps().max_results))?;
        finish(&mut out, q, self.caps().max_results);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Mwmbl — reference adapter (JSON, self-identifying client)
// ---------------------------------------------------------------------------

/// Mwmbl — a small, independent, community-crawled open web index.
///
/// Mwmbl has a documented JSON API that expects to be called by clients with a
/// self-identifying user agent, which is why it is the reference adapter here: no HTML
/// parsing, no redirector, no challenge. It is also the one general web source in the
/// default profile that a hobbyist can run against without any credential.
pub struct Mwmbl;

impl Mwmbl {
    fn url(q: &ProviderQuery<'_>) -> String {
        // The API takes the raw query; `?s=` is the documented search parameter.
        let mut url = format!(
            "https://api.mwmbl.org/api/v1/search/?s={}",
            urlencode(q.text)
        );
        if let Some(domain) = q.include_domains {
            url.push_str("&site=");
            url.push_str(&urlencode(domain));
        }
        url
    }
}

#[async_trait]
impl Provider for Mwmbl {
    fn name(&self) -> &'static str {
        "mwmbl"
    }

    fn kind(&self) -> Kind {
        Kind::Web
    }

    fn weight(&self) -> f32 {
        // An index of the open web, broadly useful but lower precision than a curated
        // source: 0.95 so it loses a tie to a documentation or reference provider.
        0.95
    }

    fn caps(&self) -> Caps {
        Caps::new(false, true, false, 20)
    }

    fn min_interval_ms(&self) -> u64 {
        // Documented as a small community service; treat it as a guest.
        1200
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::url(q),
                &[("accept", "application/json, */*")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(ProviderError::Http {
                status: resp.status,
                detail: format!("mwmbl returned {}", resp.status),
            });
        }
        let parsed: Value = serde_json::from_str(&resp.body)
            .map_err(|e| ProviderError::Parse(format!("mwmbl json: {e}")))?;
        // The API currently returns a bare array; older deployments returned
        // {"results": [...]}. Accept both so a redeploy does not break the adapter.
        let list = parsed
            .as_array()
            .or_else(|| parsed.get("results").and_then(Value::as_array))
            .cloned()
            .unwrap_or_default();
        if list.is_empty() && resp.body.trim() == "[]" {
            return Ok(Vec::new());
        }
        if list.is_empty() {
            return Err(ProviderError::Parse(
                "mwmbl returned no result array".into(),
            ));
        }
        let mut out = Vec::new();
        for (rank, item) in list.iter().enumerate() {
            let url = item
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or_default();
            if url.is_empty() || !url.starts_with("http") {
                continue;
            }
            let title = fragments_to_text(item.get("title").unwrap_or(&Value::Null));
            let snippet = fragments_to_text(item.get("extract").unwrap_or(&Value::Null));
            if title.is_empty() && snippet.is_empty() {
                continue;
            }
            let mut r = RawResult::new(
                if title.is_empty() {
                    url.to_string()
                } else {
                    title
                },
                url,
                snippet,
                rank,
            );
            if let Some(score) = item.get("score").and_then(Value::as_f64) {
                r = r.with_score(score);
            }
            out.push(r);
        }
        finish(&mut out, q, self.caps().max_results);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "provider-fixtures"))]
mod tests {
    use super::*;

    const BING: &str = include_str!("fixtures/bing.html");
    const BING_EMPTY: &str = include_str!("fixtures/bing_empty.html");
    const BING_BLOCKED: &str = include_str!("fixtures/bing_blocked.html");
    const BRAVE: &str = include_str!("fixtures/brave.html");
    const BRAVE_EMPTY: &str = include_str!("fixtures/brave_empty.html");
    const BRAVE_BLOCKED: &str = include_str!("fixtures/brave_blocked.html");
    const BRAVE_CONFIRM: &str = include_str!("fixtures/brave_confirm.html");
    const MARGINALIA: &str = include_str!("fixtures/marginalia.html");
    const MARGINALIA_EMPTY: &str = include_str!("fixtures/marginalia_empty.html");
    const MARGINALIA_BLOCKED: &str = include_str!("fixtures/marginalia_blocked.html");
    const MOJEEK: &str = include_str!("fixtures/mojeek.html");
    const MOJEEK_EMPTY: &str = include_str!("fixtures/mojeek_empty.html");
    const MOJEEK_BLOCKED: &str = include_str!("fixtures/mojeek_blocked.html");
    const DDG: &str = include_str!("fixtures/ddg.html");
    const DDG_EMPTY: &str = include_str!("fixtures/ddg_empty.html");
    const DDG_BLOCKED: &str = include_str!("fixtures/ddg_blocked.html");
    const SEARX: &str = include_str!("fixtures/searx.json");
    const SEARX_EMPTY: &str = include_str!("fixtures/searx_empty.json");
    const SEARX_BLOCKED: &str = include_str!("fixtures/searx_blocked.html");
    const STRACT: &str = include_str!("fixtures/stract.json");
    const STRACT_EMPTY: &str = include_str!("fixtures/stract_empty.json");
    const WIBY: &str = include_str!("fixtures/wiby.html");
    const WIBY_EMPTY: &str = include_str!("fixtures/wiby_empty.html");
    const WIBY_BLOCKED: &str = include_str!("fixtures/wiby_blocked.html");

    fn query<'a>(text: &'a str) -> ProviderQuery<'a> {
        ProviderQuery {
            text,
            freshness: None,
            include_domains: None,
            max_results: 20,
            include_content: false,
            content_chars: 0,
        }
    }

    fn assert_readable(result: &RawResult) {
        assert!(
            result.url.starts_with("http"),
            "not absolute: {}",
            result.url
        );
        assert!(
            !result.url.contains("/ck/a") && !result.url.contains("/go/v1/"),
            "redirector leaked into url: {}",
            result.url
        );
        assert!(!result.title.is_empty(), "empty title for {}", result.url);
        assert!(
            !result.title.contains("&amp;")
                && !result.title.contains("&lt;")
                && !result.title.contains('<'),
            "markup leaked into title: {}",
            result.title
        );
        assert!(
            !result.snippet.contains("</") && !result.snippet.contains("&amp;"),
            "markup leaked into snippet: {}",
            result.snippet
        );
        assert!(
            !result.snippet.starts_with('>'),
            "tag tail leaked into snippet: {}",
            result.snippet
        );
    }

    #[test]
    fn fragments_join_without_losing_spacing() {
        let v: Value = serde_json::from_str(
            r#"[{"value":"GitHub - a/b: ","is_bold":false},{"value":"async","is_bold":true},{"value":" runtime","is_bold":true}]"#,
        )
        .unwrap();
        assert_eq!(fragments_to_text(&v), "GitHub - a/b: async runtime");
    }

    #[test]
    fn plain_strings_pass_through() {
        assert_eq!(fragments_to_text(&Value::String(" a  b ".into())), "a b");
        assert_eq!(fragments_to_text(&Value::Null), "");
    }

    #[test]
    fn queries_are_encoded_for_a_url() {
        assert_eq!(urlencode("rust async"), "rust+async");
        assert_eq!(urlencode("a&b=c/d"), "a%26b%3Dc%2Fd");
        assert_eq!(urlencode("café"), "caf%C3%A9");
    }

    // -- bing --------------------------------------------------------------

    #[test]
    fn bing_parses_the_real_serp() {
        let results = parse_bing(BING, 20).expect("bing fixture must parse");
        assert_eq!(results.len(), 10, "bing should expose ten organic results");
        assert_eq!(
            results[0].url,
            "https://rust-lang.github.io/async-book/08_ecosystem/00_chapter.html"
        );
        assert!(results[0].title.contains("Async Ecosystem"));
        assert!(!results[0].snippet.is_empty());
        for result in &results {
            assert_readable(result);
        }
        // ranks are dense and zero-based
        for (i, result) in results.iter().enumerate() {
            assert_eq!(result.rank, i);
        }
    }

    #[test]
    fn bing_respects_max_results() {
        assert_eq!(parse_bing(BING, 3).unwrap().len(), 3);
    }

    #[test]
    fn bing_empty_page_is_empty_not_blocked() {
        assert!(parse_bing(BING_EMPTY, 10).unwrap().is_empty());
    }

    #[test]
    fn bing_challenge_is_blocked() {
        assert!(matches!(
            parse_bing(BING_BLOCKED, 10),
            Err(ProviderError::Blocked(_))
        ));
    }

    #[test]
    fn bing_freshness_filters_match_bings_own_menu() {
        assert!(bing_filter("day").unwrap().contains("ez1"));
        assert!(bing_filter("week").unwrap().contains("ez2"));
        assert!(bing_filter("month").unwrap().contains("ez3"));
        let year = bing_filter("year").unwrap();
        assert!(year.contains("ez5_"));
        assert!(bing_filter("century").is_none());
    }

    #[test]
    fn bing_url_carries_site_and_freshness() {
        let mut q = query("rust async");
        q.freshness = Some("week");
        q.include_domains = Some("tokio.rs");
        let url = bing_url(&q);
        assert!(url.contains("site%3Atokio.rs"), "{url}");
        assert!(url.contains("filters=ex1%3a%22ez2%22"), "{url}");
    }

    // -- brave -------------------------------------------------------------

    #[test]
    fn brave_parses_the_real_serp() {
        let hits = parse_brave(BRAVE, 20).expect("brave fixture must parse");
        assert_eq!(hits.len(), 20, "brave should expose twenty web results");
        assert!(hits[0].title.contains("Async Ecosystem"));
        assert!(!hits[0].snippet.is_empty());
        assert!(hits
            .iter()
            .all(|h| h.token.as_deref().is_some_and(|t| t.starts_with("/go/v1/"))));
    }

    #[test]
    fn brave_confirm_page_names_the_real_destination() {
        assert_eq!(
            brave_destination(BRAVE_CONFIRM).as_deref(),
            Some("https://rust-lang.github.io/async-book/08_ecosystem/00_chapter.html")
        );
    }

    #[test]
    fn brave_breadcrumb_fallback_reconstructs_a_clean_path() {
        let hits = parse_brave(BRAVE, 20).unwrap();
        let (first, exact) = brave_cite_url(&hits[0].cite).expect("breadcrumb url");
        assert!(exact, "a clean breadcrumb is an exact target");
        assert_eq!(
            first,
            "https://rust-lang.github.io/async-book/08_ecosystem/00_chapter.html"
        );
        // A prettified breadcrumb still yields the real host, never the redirector, and is
        // flagged as inexact so the cloaked link gets resolved.
        let (fallback, exact) =
            brave_cite_url("https://corrode.dev › blog › the state of async rust: runtimes")
                .expect("host url");
        assert!(!exact);
        assert_eq!(fallback, "https://corrode.dev");
        // Enough of the fixture's breadcrumbs are exact that most results need no extra
        // request to Brave (which rate-limits aggressively).
        let inexact = hits
            .iter()
            .filter(|h| !matches!(brave_cite_url(&h.cite), Some((_, true))))
            .count();
        assert!(
            inexact < hits.len() / 2,
            "too many results need interstitial resolution: {inexact}/{}",
            hits.len()
        );
    }

    #[test]
    fn brave_empty_page_is_empty() {
        assert!(parse_brave(BRAVE_EMPTY, 20).unwrap().is_empty());
    }

    #[test]
    fn brave_challenge_is_blocked() {
        assert!(matches!(
            parse_brave(BRAVE_BLOCKED, 20),
            Err(ProviderError::Blocked(_))
        ));
    }

    // -- marginalia --------------------------------------------------------

    #[test]
    fn marginalia_parses_the_real_serp() {
        let results = parse_marginalia(MARGINALIA, 30).expect("marginalia fixture must parse");
        assert_eq!(results.len(), 25);
        assert_eq!(
            results[0].url,
            "https://rust-trends.com/posts/rust-async-runtimes-compared/"
        );
        assert!(!results[0].title.is_empty());
        assert!(!results[0].snippet.is_empty());
        for result in &results {
            assert_readable(result);
        }
    }

    #[test]
    fn marginalia_empty_page_is_empty() {
        assert!(parse_marginalia(MARGINALIA_EMPTY, 10).unwrap().is_empty());
    }

    #[test]
    fn marginalia_throttle_page_is_blocked() {
        assert!(matches!(
            parse_marginalia(MARGINALIA_BLOCKED, 10),
            Err(ProviderError::Blocked(_))
        ));
    }

    // -- mojeek ------------------------------------------------------------

    #[test]
    fn mojeek_parses_a_results_page() {
        let results = parse_mojeek(MOJEEK, 10).expect("mojeek fixture must parse");
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].url, "https://tokio.rs/tokio/tutorial/async");
        assert!(!results[0].snippet.is_empty());
        for result in &results {
            assert_readable(result);
        }
    }

    #[test]
    fn mojeek_empty_page_is_empty() {
        assert!(parse_mojeek(MOJEEK_EMPTY, 10).unwrap().is_empty());
    }

    #[test]
    fn mojeek_captcha_is_blocked() {
        assert!(matches!(
            parse_mojeek(MOJEEK_BLOCKED, 10),
            Err(ProviderError::Blocked(_))
        ));
    }

    // -- ddg ---------------------------------------------------------------

    #[test]
    fn ddg_parses_the_real_serp() {
        let results = parse_ddg(DDG, 10).expect("ddg fixture must parse");
        assert_eq!(results.len(), 10);
        assert_eq!(
            results[0].url,
            "https://rust-lang.github.io/async-book/08_ecosystem/00_chapter.html"
        );
        assert!(results[0].title.contains("Async Ecosystem"));
        assert!(!results[0].snippet.is_empty());
        for result in &results {
            assert_readable(result);
        }
    }

    #[test]
    fn ddg_empty_page_is_empty() {
        assert!(parse_ddg(DDG_EMPTY, 10).unwrap().is_empty());
    }

    #[test]
    fn ddg_anomaly_page_is_blocked() {
        assert!(matches!(
            parse_ddg(DDG_BLOCKED, 10),
            Err(ProviderError::Blocked(_))
        ));
    }

    // -- searx -------------------------------------------------------------

    #[test]
    fn searx_parses_a_real_instance_payload() {
        let results = parse_searx_body(SEARX, 20).expect("searx fixture must parse");
        assert_eq!(results.len(), 20, "capped to the requested maximum");
        assert!(results[0].url.starts_with("http"));
        assert!(!results[0].title.is_empty());
        for result in &results {
            assert_readable(result);
        }
    }

    #[test]
    fn searx_empty_payload_is_empty() {
        assert!(parse_searx_body(SEARX_EMPTY, 10).unwrap().is_empty());
    }

    #[test]
    fn searx_challenge_page_is_blocked() {
        assert!(matches!(
            parse_searx_body(SEARX_BLOCKED, 10),
            Err(ProviderError::Blocked(_))
        ));
    }

    #[test]
    fn searx_pool_is_never_a_single_instance() {
        assert!(SEARX_POOL.len() >= 3, "a pool of one is not a pool");
        assert!(SEARX_POOL.iter().all(|i| i.starts_with("https://")));
    }

    // -- stract ------------------------------------------------------------

    #[test]
    fn stract_parses_the_documented_api_shape() {
        let results = parse_stract(STRACT, 10).expect("stract fixture must parse");
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].url, "https://tokio.rs/tokio/tutorial/async");
        assert!(results[0].snippet.contains("Tokio"));
        for result in &results {
            assert_readable(result);
        }
    }

    #[test]
    fn stract_empty_payload_is_empty() {
        assert!(parse_stract(STRACT_EMPTY, 10).unwrap().is_empty());
    }

    // -- wiby --------------------------------------------------------------

    #[test]
    fn wiby_parses_the_real_serp() {
        let results = parse_wiby(WIBY, 10).expect("wiby fixture must parse");
        // The page has ten blockquotes; one is the "Find more..." footer, nine are results.
        assert_eq!(results.len(), 9);
        assert_eq!(results[0].url, "https://lib.rs/");
        assert!(!results[0].title.is_empty());
        assert!(!results[0].snippet.is_empty());
        for result in &results {
            assert_readable(result);
        }
    }

    #[test]
    fn wiby_empty_page_is_empty() {
        assert!(parse_wiby(WIBY_EMPTY, 10).unwrap().is_empty());
    }

    #[test]
    fn wiby_challenge_page_is_blocked() {
        assert!(matches!(
            parse_wiby(WIBY_BLOCKED, 10),
            Err(ProviderError::Blocked(_))
        ));
    }

    // -- catalog -----------------------------------------------------------

    #[test]
    fn catalog_contains_the_web_family() {
        let names: Vec<&str> = catalog().iter().map(|p| p.name()).collect();
        for expected in [
            "bing",
            "brave",
            "marginalia",
            "mojeek",
            "ddg",
            "searx",
            "stract",
            "wiby",
            "mwmbl",
        ] {
            assert!(names.contains(&expected), "catalog is missing {expected}");
        }
    }

    /// Live verification of every adapter in this family.
    ///
    /// Not part of the offline suite (the fixtures above cover parsing); run it by hand to
    /// check the endpoints are still answering:
    ///
    /// `cargo test engine::providers::web::tests::live_web_providers -- --ignored --nocapture`
    ///
    /// Set `NEOSAGE_LIVE_PROVIDER=bing` (or any provider name) to probe one adapter only.
    #[tokio::test(flavor = "current_thread")]
    #[ignore = "live network call; run explicitly with --ignored"]
    async fn live_web_providers() {
        let cfg = std::sync::Arc::new(crate::config::EngineCfg::default());
        let http =
            std::sync::Arc::new(crate::engine::http::Http::new(&cfg).expect("engine http client"));
        let ctx = ProviderCtx {
            http,
            health: std::sync::Arc::new(crate::engine::health::Health::new()),
            settings: cfg,
        };
        let q = ProviderQuery {
            text: "rust async runtime",
            freshness: None,
            include_domains: None,
            max_results: 10,
            include_content: false,
            content_chars: 0,
        };
        let only = std::env::var("NEOSAGE_LIVE_PROVIDER").ok();
        let wanted = |name: &str| only.as_deref().is_none_or(|n| n == name);
        for provider in catalog() {
            if !wanted(provider.name()) {
                continue;
            }
            let started = std::time::Instant::now();
            let outcome = provider.search(&ctx, &q).await;
            let ms = started.elapsed().as_millis();
            match outcome {
                Ok(results) => {
                    println!(
                        "LIVE {:<12} ok   n={:<2} {:>5}ms first={}",
                        provider.name(),
                        results.len(),
                        ms,
                        results.first().map(|r| r.url.as_str()).unwrap_or("-")
                    );
                    if provider.name() == "bing" {
                        for r in results.iter().take(3) {
                            println!("      bare {}", r.url);
                        }
                    }
                }
                Err(error) => println!(
                    "LIVE {:<12} err  {:>5}ms {}",
                    provider.name(),
                    ms,
                    error.reason()
                ),
            }
        }
        // Freshness is the optional half of the contract; check bing actually applies it.
        let fresh = ProviderQuery {
            text: "rust async runtime",
            freshness: Some("week"),
            include_domains: None,
            max_results: 10,
            include_content: false,
            content_chars: 0,
        };
        for provider in catalog().into_iter().filter(|p| wanted(p.name())) {
            let started = std::time::Instant::now();
            match provider.search(&ctx, &fresh).await {
                Ok(results) => {
                    println!(
                        "LIVE {:<12} fresh ok   n={:<2} {:>5}ms first={}",
                        provider.name(),
                        results.len(),
                        started.elapsed().as_millis(),
                        results.first().map(|r| r.url.as_str()).unwrap_or("-")
                    );
                    for r in results.iter().take(3) {
                        println!("      week {}", r.url);
                    }
                }
                Err(error) => println!(
                    "LIVE {:<12} fresh err  {:>5}ms {}",
                    provider.name(),
                    started.elapsed().as_millis(),
                    error.reason()
                ),
            }
        }
    }
}
