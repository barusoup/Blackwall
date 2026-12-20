//! Threads and time-sensitive discussion.
//!
//! Community sources answer the questions documentation does not: "is anyone else seeing
//! this", "what broke in this release", "what do practitioners think". They also age badly,
//! so freshness is honoured where the API supports it and the snippet always carries the
//! discussion date when the source exposes one.
//!
//! Two of these sources fight automation: lobste.rs now sits behind an Anubis proof-of-work
//! challenge and reddit's anonymous JSON endpoint answers 403 from a datacentre IP. Both must
//! report [`ProviderError::Blocked`] — a refusal is not "the web had nothing".

use crate::engine::providers::{
    Caps, Kind, Provider, ProviderCtx, ProviderError, ProviderQuery, RawResult,
};
use crate::engine::{parse, query};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

pub fn catalog() -> Vec<Arc<dyn Provider>> {
    vec![
        Arc::new(HackerNews),
        Arc::new(Lobsters),
        Arc::new(Reddit),
        Arc::new(DevTo),
    ]
}

const NEWS_CAP: usize = 30;

const JSON_ACCEPT: &[(&str, &str)] = &[("accept", "application/json, */*")];

/// Percent-encode a value for a `?param=` slot. A space becomes `+`; everything outside the
/// unreserved set becomes `%XX`. Kept local so this family does not depend on another
/// adapter file staying unchanged.
fn enc(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 3);
    for byte in input.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char)
            }
            b' ' => out.push('+'),
            _ => {
                out.push('%');
                out.push_str(&format!("{byte:02X}"));
            }
        }
    }
    out
}

fn ask(q: &ProviderQuery<'_>, cap: usize) -> usize {
    q.max_results.clamp(1, cap.min(NEWS_CAP))
}

fn status_error(status: u16, body: &str) -> ProviderError {
    match status {
        401 | 403 => ProviderError::Blocked(format!("http {status}")),
        429 => ProviderError::RateLimited { retry_after: None },
        408 | 504 => ProviderError::Timeout,
        _ => {
            let detail = parse::clip(&parse::text_of(body), 160);
            ProviderError::Http { status, detail }
        }
    }
}

/// `YYYY-MM-DD` for a Unix timestamp, using the same civil-from-days conversion as
/// [`query::since_date`] so a snippet date and a query date bound agree.
fn date_from_epoch(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64 + 719_468;
    let era = if days >= 0 { days } else { days - 146_096 } / 146_097;
    let doe = days - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

/// The calendar part of an ISO-8601 timestamp, without slicing a multi-byte string.
fn iso_date(raw: &str) -> String {
    let raw = raw.trim();
    match raw.find('T') {
        Some(t) => raw[..t].to_string(),
        None => raw.chars().take(10).collect(),
    }
}

/// Numeric field as an unsigned integer. Reddit serialises timestamps as JSON floats
/// (`1795000000.0`), so a plain `as_u64` would silently drop them.
fn num_of(v: &Value, key: &str) -> Option<u64> {
    match v.get(key) {
        Some(Value::Number(n)) => n
            .as_u64()
            .or_else(|| n.as_f64().filter(|f| *f >= 0.0).map(|f| f as u64)),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    }
}

fn str_of<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn join_meta(parts: &[String]) -> String {
    parts
        .iter()
        .filter(|p| !p.trim().is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" · ")
}

// ---------------------------------------------------------------------------------------
// Hacker News
// ---------------------------------------------------------------------------------------

/// Hacker News — stories and comments via the Algolia search API.
///
/// `search` ranks by relevance and `search_by_date` ranks by recency, which is also the only
/// endpoint where a `created_at_i` bound makes sense; both are the same response shape.
pub struct HackerNews;

impl HackerNews {
    fn build_url(q: &ProviderQuery<'_>) -> String {
        let max = ask(q, NEWS_CAP);
        let days = query::freshness_days(q.freshness);
        let endpoint = if days.is_some() {
            "https://hn.algolia.com/api/v1/search_by_date"
        } else {
            "https://hn.algolia.com/api/v1/search"
        };
        let mut url = format!("{endpoint}?query={}", enc(q.text));
        if let Some(days) = days {
            url.push_str("&numericFilters=created_at_i>");
            url.push_str(&query::since_epoch(days).to_string());
        }
        url.push_str(&format!("&hitsPerPage={max}"));
        url
    }
}

#[async_trait]
impl Provider for HackerNews {
    fn name(&self) -> &'static str {
        "hackernews"
    }

    fn kind(&self) -> Kind {
        Kind::News
    }

    fn weight(&self) -> f32 {
        1.0
    }

    fn caps(&self) -> Caps {
        Caps::new(true, false, false, NEWS_CAP)
    }

    fn min_interval_ms(&self) -> u64 {
        800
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
                &Self::build_url(q),
                JSON_ACCEPT,
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(status_error(resp.status, &resp.body));
        }
        parse_hackernews(&resp.body, ask(q, NEWS_CAP))
    }
}

fn parse_hackernews(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("hackernews json: {e}")))?;
    let hits = parsed.get("hits").and_then(Value::as_array);
    let Some(hits) = hits else {
        return Err(ProviderError::Parse("hackernews: no hits array".into()));
    };
    let mut out = Vec::new();
    for hit in hits.iter().take(max) {
        let title = str_of(hit, "title")
            .or_else(|| str_of(hit, "story_title"))
            .unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let object_id = str_of(hit, "objectID").unwrap_or_default();
        let discussion = if object_id.is_empty() {
            String::new()
        } else {
            format!("https://news.ycombinator.com/item?id={object_id}")
        };
        // `url` is the story's real target; comment hits have none, so the discussion is the
        // only real resource there.
        let url = match str_of(hit, "url").filter(|u| u.starts_with("http")) {
            Some(target) => target.to_string(),
            None if !discussion.is_empty() => discussion,
            None => continue,
        };
        let mut meta = Vec::new();
        if let Some(points) = num_of(hit, "points") {
            meta.push(format!("{points} points"));
        }
        if let Some(comments) = num_of(hit, "num_comments") {
            meta.push(format!("{comments} comments"));
        }
        let date = iso_date(str_of(hit, "created_at").unwrap_or_default());
        if !date.is_empty() {
            meta.push(date);
        }
        if let Some(author) = str_of(hit, "author") {
            meta.push(format!("by {author}"));
        }
        let excerpt = str_of(hit, "story_text")
            .or_else(|| str_of(hit, "comment_text"))
            .map(parse::text_of)
            .unwrap_or_default();
        let mut snippet = join_meta(&meta);
        let excerpt = parse::clip(&excerpt, 260);
        if !excerpt.is_empty() {
            if !snippet.is_empty() {
                snippet.push_str(" — ");
            }
            snippet.push_str(&excerpt);
        }
        if snippet.is_empty() {
            snippet.push_str("hacker news item");
        }
        let mut r = RawResult::new(title, url, snippet, out.len());
        if let Some(points) = num_of(hit, "points") {
            r = r.with_score(points as f64);
        }
        out.push(r);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Lobsters
// ---------------------------------------------------------------------------------------

/// Lobsters — a small, curated, computing-focused link community.
///
/// The documented `search.json` endpoint answers with a 500 HTML error page, and the reader
/// page is protected by an Anubis proof-of-work challenge, so this adapter scrapes the human
/// search page and reports the challenge as a block when it sees it.
pub struct Lobsters;

impl Lobsters {
    fn build_url(q: &ProviderQuery<'_>) -> String {
        let order = if q.freshness.is_some() {
            "newest"
        } else {
            "relevance"
        };
        format!(
            "https://lobste.rs/search?q={}&what=stories&order={order}",
            enc(q.text)
        )
    }
}

/// Anubis serves a small JS proof-of-work page instead of the site. The CSS path and the
/// challenge version element are decisive; plain mentions of the word are not.
fn lobsters_challenge(body: &str) -> bool {
    body.contains(".within.website")
        || body.contains("anubis_version")
        || body.contains("Making sure you're not a bot")
        || body.contains("Making sure you&#39;re not a bot")
}

fn element_text(block: &str, class_needle: &str, close: &str) -> String {
    let Some(at) = block.find(class_needle) else {
        return String::new();
    };
    let Some(tag_start) = block[..at].rfind('<') else {
        return String::new();
    };
    let Some(tag_end_rel) = block[tag_start..].find('>') else {
        return String::new();
    };
    let text_start = tag_start + tag_end_rel + 1;
    let Some(text_end_rel) = block[text_start..].find(close) else {
        return String::new();
    };
    parse::text_of(&block[text_start..text_start + text_end_rel])
}

/// The `<a>` element whose tag contains `class_needle`, as `(href, text)`.
fn anchor_with_class(block: &str, class_needle: &str) -> Option<(String, String)> {
    let at = block.find(class_needle)?;
    let start = block[..at].rfind("<a")?;
    let tag_end_rel = block[start..].find('>')?;
    let tag_end = start + tag_end_rel;
    let href = parse::attr(&block[start..tag_end], "href")?.to_string();
    let text_start = tag_end + 1;
    let text_end = block[text_start..].find("</a>")? + text_start;
    Some((href, parse::text_of(&block[text_start..text_end])))
}

fn leading_number(text: &str) -> String {
    text.trim()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect()
}

#[async_trait]
impl Provider for Lobsters {
    fn name(&self) -> &'static str {
        "lobsters"
    }

    fn kind(&self) -> Kind {
        Kind::News
    }

    fn weight(&self) -> f32 {
        0.95
    }

    fn caps(&self) -> Caps {
        // The search page has no date-window parameter, only a sort order; claiming
        // freshness would be a lie.
        Caps::new(false, false, false, 25)
    }

    fn min_interval_ms(&self) -> u64 {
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
                &Self::build_url(q),
                &[("accept", "text/html,application/xhtml+xml, */*;q=0.8")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            // The search.json variant and some challenge edges answer 5xx with a challenge
            // body; inspect before genericising.
            if lobsters_challenge(&resp.body) {
                return Err(ProviderError::Blocked(
                    "lobste.rs anubis proof-of-work challenge".into(),
                ));
            }
            return Err(status_error(resp.status, &resp.body));
        }
        parse_lobsters(&resp.body, ask(q, NEWS_CAP))
    }
}

fn parse_lobsters(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    if lobsters_challenge(body) {
        return Err(ProviderError::Blocked(
            "lobste.rs anubis proof-of-work challenge".into(),
        ));
    }
    let stories = parse::blocks(body, "<li class=\"story\"", "</li>");
    let mut out = Vec::new();
    for story in stories.iter().take(max) {
        let Some((href, title)) = anchor_with_class(story, "u-url") else {
            continue;
        };
        if title.is_empty() {
            continue;
        }
        let Some(url) = parse::absolutize("https://lobste.rs/search", &href) else {
            continue;
        };
        let mut meta = Vec::new();
        let score = leading_number(&element_text(story, "class=\"score\"", "</span>"));
        if !score.is_empty() {
            meta.push(format!("{score} points"));
        }
        let comments = element_text(story, "comments_label", "</span>");
        let comment_count = leading_number(&comments);
        if !comment_count.is_empty() {
            meta.push(format!("{comment_count} comments"));
        } else if comments.to_ascii_lowercase().contains("no comment") {
            meta.push("0 comments".to_string());
        }
        let date = element_text(story, "class=\"timeago\"", "</time>");
        if !date.is_empty() {
            meta.push(date);
        }
        if let Some((_, author)) = anchor_with_class(story, "u-author") {
            if !author.is_empty() {
                meta.push(format!("by {author}"));
            }
        }
        let mut tags = Vec::new();
        for anchor in anchors(story) {
            let class = parse::attr(anchor.0, "class").unwrap_or_default();
            if class.contains("tag") {
                let text = parse::text_of(anchor.1);
                if !text.is_empty() && text != "tag" {
                    tags.push(text);
                }
            }
        }
        if !tags.is_empty() && tags.len() < 8 {
            meta.push(format!("tags: {}", tags.join(", ")));
        }
        let mut snippet = join_meta(&meta);
        if snippet.is_empty() {
            snippet.push_str("lobste.rs story");
        }
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    Ok(out)
}

/// Every `<a href>…</a>` in a block, bounded to the block itself. Used only for the small
/// tag row, never over the whole page.
fn anchors(block: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = block[from..].find("<a") {
        let start = from + rel;
        let Some(tag_end_rel) = block[start..].find('>') else {
            break;
        };
        let tag_end = start + tag_end_rel;
        let text_start = tag_end + 1;
        let text_end = block[text_start..]
            .find("</a>")
            .map(|e| text_start + e)
            .unwrap_or(text_start);
        out.push((&block[start..tag_end], &block[text_start..text_end]));
        if out.len() > 32 {
            break;
        }
        from = (text_end + 4).max(tag_end + 1);
    }
    out
}

// ---------------------------------------------------------------------------------------
// Reddit
// ---------------------------------------------------------------------------------------

/// Reddit — the large general discussion site.
///
/// From a machine like this one the anonymous `search.json` endpoint answers HTTP 403 with a
/// full HTML app shell, and old.reddit answers a "Welcome to Reddit" page instead of JSON.
/// Both are a block: the adapter says `Blocked` rather than returning an empty list.
pub struct Reddit;

impl Reddit {
    fn build_url(q: &ProviderQuery<'_>) -> String {
        let max = ask(q, NEWS_CAP);
        let mut url = format!(
            "https://www.reddit.com/search.json?q={}&limit={max}&raw_json=1&sort=relevance",
            enc(q.text)
        );
        // Reddit's `t` accepts the same bucket names the engine uses.
        if let Some(bucket) = q
            .freshness
            .filter(|f| matches!(*f, "day" | "week" | "month" | "year"))
        {
            url.push_str("&t=");
            url.push_str(bucket);
        }
        url
    }
}

/// Reddit's refusals arrive as HTML even on the JSON endpoint. Treat any HTML body as a
/// block: the JSON API never answers with a document.
fn reddit_blocked_body(body: &str) -> bool {
    let trimmed = body.trim_start();
    if trimmed.starts_with('<') {
        return true;
    }
    let lower = body.to_ascii_lowercase();
    lower.contains("too many requests")
        || lower.contains("whoa there")
        || lower.contains("\"error\": 403")
        || lower.contains("\"error\":403")
}

#[async_trait]
impl Provider for Reddit {
    fn name(&self) -> &'static str {
        "reddit"
    }

    fn kind(&self) -> Kind {
        Kind::News
    }

    fn weight(&self) -> f32 {
        // Often refuses anonymous clients and is the noisiest source here; it must not win a
        // tie against a provider that actually answered.
        0.8
    }

    fn caps(&self) -> Caps {
        Caps::new(true, false, false, 25)
    }

    fn min_interval_ms(&self) -> u64 {
        2000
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
                &Self::build_url(q),
                JSON_ACCEPT,
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(status_error(resp.status, &resp.body));
        }
        parse_reddit(&resp.body, ask(q, NEWS_CAP))
    }
}

fn parse_reddit(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    if reddit_blocked_body(body) {
        return Err(ProviderError::Blocked(
            "reddit returned an html block/login page instead of json".into(),
        ));
    }
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("reddit json: {e}")))?;
    let children = parsed
        .get("data")
        .and_then(|d| d.get("children"))
        .and_then(Value::as_array);
    let Some(children) = children else {
        return Err(ProviderError::Parse(
            "reddit: no data.children array".into(),
        ));
    };
    let mut out = Vec::new();
    for child in children.iter().take(max * 2) {
        if child.get("kind").and_then(Value::as_str) != Some("t3") {
            continue;
        }
        let Some(data) = child.get("data") else {
            continue;
        };
        let title = str_of(data, "title").unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        // The thread is the resource; `url` may be a self-post placeholder or the external
        // link, and the canonical thread page is always a real, stable target.
        let url = match str_of(data, "permalink") {
            Some(permalink) if permalink.starts_with("http") => permalink.to_string(),
            Some(permalink) => format!("https://www.reddit.com{permalink}"),
            None => continue,
        };
        let mut meta = Vec::new();
        if let Some(score) = num_of(data, "score") {
            meta.push(format!("{score} points"));
        }
        if let Some(comments) = num_of(data, "num_comments") {
            meta.push(format!("{comments} comments"));
        }
        if let Some(created) = num_of(data, "created_utc") {
            if created > 0 {
                meta.push(date_from_epoch(created));
            }
        }
        if let Some(sub) = str_of(data, "subreddit_name_prefixed") {
            meta.push(sub.to_string());
        }
        if let Some(author) = str_of(data, "author") {
            meta.push(format!("by {author}"));
        }
        let selftext = str_of(data, "selftext")
            .map(parse::text_of)
            .unwrap_or_default();
        let mut snippet = join_meta(&meta);
        let selftext = parse::clip(&selftext, 240);
        if !selftext.is_empty() {
            if !snippet.is_empty() {
                snippet.push_str(" — ");
            }
            snippet.push_str(&selftext);
        }
        if snippet.is_empty() {
            snippet.push_str("reddit discussion");
        }
        let mut r = RawResult::new(title, url, snippet, out.len());
        if let Some(score) = num_of(data, "score") {
            r = r.with_score(score as f64);
        }
        out.push(r);
        if out.len() >= max {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// dev.to
// ---------------------------------------------------------------------------------------

/// dev.to — the developer blogging community.
///
/// The documented `/search/feed_content` endpoint now answers `{"result":[]}` for every
/// query (anonymous search is served by Algolia, not by that legacy path), so this adapter
/// does what the real search page does: read the public search-only Algolia credentials out
/// of the page the browser loads, then query the index they point at. Discovered at runtime,
/// not hard-coded, so a key rotation cannot silently empty the source.
pub struct DevTo;

impl DevTo {
    fn search_page_url(q: &ProviderQuery<'_>) -> String {
        format!("https://dev.to/search?q={}", enc(q.text))
    }

    fn algolia_url(app_id: &str, q: &ProviderQuery<'_>, max: usize) -> String {
        let mut url = format!(
            "https://{app_id}-dsn.algolia.net/1/indexes/Article_production?query={}&hitsPerPage={max}",
            enc(q.text)
        );
        if let Some(days) = query::freshness_days(q.freshness) {
            // Algolia numeric filter on the article's publication timestamp.
            url.push_str("&numericFilters=");
            url.push_str(&enc(&format!("published_at>{}", query::since_epoch(days))));
        }
        url
    }
}

/// Read `data-algolia-id` / `data-algolia-search-key` out of the search page's `<body>`.
fn body_data_attr(body: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let at = body.find(&needle)? + needle.len();
    let end = body[at..].find('"')? + at;
    let value = body[at..end].trim();
    if value.is_empty() {
        None
    } else {
        Some(value.to_string())
    }
}

fn algolia_credentials(page: &str) -> Option<(String, String)> {
    let app_id = body_data_attr(page, "data-algolia-id")?;
    let key = body_data_attr(page, "data-algolia-search-key")?;
    // Both are public browser credentials; sanity-bound them so a markup change cannot send
    // a nonsense header at a third-party host.
    if app_id.len() < 4 || app_id.len() > 64 || !app_id.chars().all(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    if key.len() < 8 || key.len() > 128 || !key.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some((app_id, key))
}

#[async_trait]
impl Provider for DevTo {
    fn name(&self) -> &'static str {
        "dev.to"
    }

    fn kind(&self) -> Kind {
        Kind::News
    }

    fn weight(&self) -> f32 {
        0.9
    }

    fn caps(&self) -> Caps {
        Caps::new(true, false, false, NEWS_CAP)
    }

    fn min_interval_ms(&self) -> u64 {
        1200
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let interval = Duration::from_millis(self.min_interval_ms());
        let page = ctx
            .http
            .get(
                self.name(),
                &Self::search_page_url(q),
                &[("accept", "text/html,application/xhtml+xml, */*;q=0.8")],
                interval,
            )
            .await?;
        if !page.is_success() {
            return Err(status_error(page.status, &page.body));
        }
        let (app_id, api_key) = algolia_credentials(&page.body).ok_or_else(|| {
            ProviderError::Parse(
                "dev.to search page exposed no algolia credentials (search gated?)".into(),
            )
        })?;
        let max = ask(q, NEWS_CAP);
        let url = Self::algolia_url(&app_id, q, max);
        let resp = ctx
            .http
            .get(
                self.name(),
                &url,
                &[
                    ("accept", "application/json"),
                    ("x-algolia-application-id", &app_id),
                    ("x-algolia-api-key", &api_key),
                ],
                interval,
            )
            .await?;
        if !resp.is_success() {
            return Err(status_error(resp.status, &resp.body));
        }
        parse_devto(&resp.body, max)
    }
}

fn parse_devto(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("dev.to json: {e}")))?;
    let hits = parsed.get("hits").and_then(Value::as_array);
    let Some(hits) = hits else {
        return Err(ProviderError::Parse("dev.to: no hits array".into()));
    };
    let mut out = Vec::new();
    for hit in hits.iter().take(max) {
        let path = str_of(hit, "path").unwrap_or_default();
        let title = str_of(hit, "title").or(Some(path).filter(|p| !p.is_empty()));
        let Some(title) = title else { continue };
        let url = if path.starts_with("http") {
            path.to_string()
        } else if !path.is_empty() {
            format!("https://dev.to{path}")
        } else {
            continue;
        };
        let mut meta = Vec::new();
        if let Some(reactions) = num_of(hit, "public_reactions_count")
            .or_else(|| num_of(hit, "positive_reactions_count"))
        {
            meta.push(format!("{reactions} reactions"));
        }
        if let Some(comments) = num_of(hit, "comments_count") {
            meta.push(format!("{comments} comments"));
        }
        // The full ISO date from `published_at` is worth more than dev.to's abbreviated
        // "Nov 22"; fall back to the readable form only if the timestamp is absent.
        let date = hit
            .get("published_at")
            .and_then(Value::as_u64)
            .filter(|s| *s > 0)
            .map(date_from_epoch)
            .or_else(|| str_of(hit, "readable_publish_date").map(str::to_string))
            .unwrap_or_default();
        if !date.is_empty() {
            meta.push(date);
        }
        if let Some(author) = hit.get("user").and_then(|u| str_of(u, "name")) {
            meta.push(format!("by {author}"));
        }
        if let Some(tags) = hit.get("tag_list").and_then(Value::as_array) {
            let joined = tags
                .iter()
                .filter_map(Value::as_str)
                .take(4)
                .collect::<Vec<_>>()
                .join(", ");
            if !joined.is_empty() {
                meta.push(format!("tags: {joined}"));
            }
        }
        let body_text = str_of(hit, "body").map(parse::text_of).unwrap_or_default();
        let mut snippet = join_meta(&meta);
        let excerpt = parse::clip(&body_text, 260);
        if !excerpt.is_empty() {
            if !snippet.is_empty() {
                snippet.push_str(" — ");
            }
            snippet.push_str(&excerpt);
        }
        if snippet.is_empty() {
            snippet.push_str("dev.to article");
        }
        let mut r = RawResult::new(title, url, snippet, out.len());
        if let Some(score) = hit.get("score").and_then(Value::as_f64) {
            r = r.with_score(score);
        }
        out.push(r);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------

#[cfg(all(test, feature = "provider-fixtures"))]
mod tests {
    use super::*;

    const HACKERNEWS: &str = include_str!("fixtures/hackernews.json");
    const HACKERNEWS_FRESH: &str = include_str!("fixtures/hackernews_fresh.json");
    const HACKERNEWS_EMPTY: &str = include_str!("fixtures/hackernews_empty.json");
    const LOBSTERS: &str = include_str!("fixtures/lobsters.html");
    const LOBSTERS_EMPTY: &str = include_str!("fixtures/lobsters_empty.html");
    const LOBSTERS_ANUBIS: &str = include_str!("fixtures/lobsters_anubis.html");
    const REDDIT: &str = include_str!("fixtures/reddit.json");
    const REDDIT_EMPTY: &str = include_str!("fixtures/reddit_empty.json");
    const REDDIT_BLOCKED: &str = include_str!("fixtures/reddit_blocked.html");
    const DEVTO: &str = include_str!("fixtures/devto.json");
    const DEVTO_EMPTY: &str = include_str!("fixtures/devto_empty.json");
    const DEVTO_SEARCH_PAGE: &str = include_str!("fixtures/devto_search.html");

    fn pq<'a>(text: &'a str, freshness: Option<&'a str>, max: usize) -> ProviderQuery<'a> {
        ProviderQuery {
            text,
            freshness,
            include_domains: None,
            max_results: max,
            include_content: false,
            content_chars: 0,
        }
    }

    fn assert_clean(r: &RawResult) {
        assert!(!r.title.trim().is_empty(), "empty title");
        assert!(!r.snippet.trim().is_empty(), "empty snippet for {}", r.url);
        assert!(r.url.starts_with("https://"), "not https: {}", r.url);
        assert!(
            !r.snippet.contains('<'),
            "tag left in snippet: {}",
            r.snippet
        );
        assert!(!r.snippet.contains("&amp;"), "entity left: {}", r.snippet);
    }

    #[test]
    fn hackernews_parses_captured_search_response() {
        let results = parse_hackernews(HACKERNEWS, 30).expect("parsed");
        assert_eq!(results.len(), 5);
        for r in &results {
            assert_clean(r);
            assert!(
                r.url.starts_with("https://news.ycombinator.com/item")
                    || r.url.starts_with("https://"),
                "{}",
                r.url
            );
        }
        // At least one story hit carries the full metadata line.
        assert!(results.iter().any(|r| r.snippet.contains("points")));
        assert!(results.iter().any(|r| r.snippet.contains("comments")));
        assert!(results.iter().all(|r| r.snippet.contains("by ")));
    }

    #[test]
    fn hackernews_freshness_endpoint_and_bound() {
        let url = HackerNews::build_url(&pq("rust", Some("week"), 5));
        assert!(url.contains("search_by_date"), "{url}");
        assert!(url.contains("numericFilters=created_at_i>"), "{url}");
        assert!(url.contains("hitsPerPage=5"), "{url}");
        let plain = HackerNews::build_url(&pq("rust", None, 5));
        assert!(plain.contains("/search?query="), "{plain}");
        assert!(!plain.contains("numericFilters"), "{plain}");
        // The date-ranked response shape is identical.
        let results = parse_hackernews(HACKERNEWS_FRESH, 30).expect("parsed");
        assert_eq!(results.len(), 3);
        assert!(results
            .iter()
            .all(|r| !r.title.is_empty() && !r.snippet.is_empty()));
    }

    #[test]
    fn hackernews_empty_is_empty() {
        assert!(parse_hackernews(HACKERNEWS_EMPTY, 30)
            .expect("parsed")
            .is_empty());
    }

    #[test]
    fn lobsters_parses_captured_markup() {
        let results = parse_lobsters(LOBSTERS, 25).expect("parsed");
        assert_eq!(results.len(), 2);
        for r in &results {
            assert_clean(r);
        }
        assert_eq!(
            results[0].url,
            "https://blog.rust-lang.org/2026/01/01/Rust-1.90.html"
        );
        assert_eq!(results[0].title, "Announcing Rust 1.90");
        assert!(
            results[0].snippet.contains("142 points"),
            "{}",
            results[0].snippet
        );
        assert!(
            results[0].snippet.contains("37 comments"),
            "{}",
            results[0].snippet
        );
        assert!(
            results[0].snippet.contains("alice"),
            "{}",
            results[0].snippet
        );
        assert!(
            results[0].snippet.contains("rust"),
            "{}",
            results[0].snippet
        );
        // Relative self-post URLs are made absolute.
        assert_eq!(results[1].url, "https://lobste.rs/s/def456");
        assert!(
            results[1].snippet.contains("0 comments"),
            "{}",
            results[1].snippet
        );
    }

    #[test]
    fn lobsters_anubis_challenge_is_blocked() {
        // Captured live: search.json answers an Anubis JS challenge, not results.
        let err = parse_lobsters(LOBSTERS_ANUBIS, 25).expect_err("must be blocked");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err:?}");
    }

    #[test]
    fn lobsters_empty_is_empty() {
        assert!(parse_lobsters(LOBSTERS_EMPTY, 25)
            .expect("parsed")
            .is_empty());
    }

    #[test]
    fn reddit_parses_threads_with_metadata() {
        let results = parse_reddit(REDDIT, 25).expect("parsed");
        assert_eq!(results.len(), 2);
        for r in &results {
            assert_clean(r);
            assert!(r.url.starts_with("https://www.reddit.com/r/"), "{}", r.url);
        }
        assert!(
            results[0].snippet.contains("213 points"),
            "{}",
            results[0].snippet
        );
        assert!(
            results[0].snippet.contains("48 comments"),
            "{}",
            results[0].snippet
        );
        assert!(
            results[0].snippet.contains("2026-"),
            "{}",
            results[0].snippet
        );
        assert!(
            results[0].snippet.contains("r/rust"),
            "{}",
            results[0].snippet
        );
        assert!(
            results[0].snippet.contains("ferris_fan"),
            "{}",
            results[0].snippet
        );
    }

    #[test]
    fn reddit_html_block_page_is_blocked_not_empty() {
        let err = parse_reddit(REDDIT_BLOCKED, 25).expect_err("must be blocked");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err:?}");
    }

    #[test]
    fn reddit_empty_listing_is_empty_and_url_carries_t() {
        assert!(parse_reddit(REDDIT_EMPTY, 25).expect("parsed").is_empty());
        let url = Reddit::build_url(&pq("rust", Some("month"), 10));
        assert!(url.contains("&t=month"), "{url}");
        assert!(url.contains("limit=10"), "{url}");
        assert!(!Reddit::build_url(&pq("rust", Some("century"), 10)).contains("&t="));
    }

    #[test]
    fn devto_parses_captured_algolia_response() {
        let results = parse_devto(DEVTO, 30).expect("parsed");
        assert_eq!(results.len(), 3);
        for r in &results {
            assert_clean(r);
            assert!(r.url.starts_with("https://dev.to/"), "{}", r.url);
            assert!(!r.url.contains("algolia"), "{}", r.url);
            assert!(r.snippet.contains("by "), "{}", r.snippet);
        }
        assert!(results[0].snippet.contains("·"), "{}", results[0].snippet);
        assert!(results[0].snippet.contains("202"), "{}", results[0].snippet);
    }

    #[test]
    fn devto_empty_is_empty() {
        assert!(parse_devto(DEVTO_EMPTY, 30).expect("parsed").is_empty());
    }

    #[test]
    fn devto_credentials_are_read_from_the_real_search_page() {
        let (app_id, key) = algolia_credentials(DEVTO_SEARCH_PAGE).expect("credentials");
        assert_eq!(app_id, "PRSOBFP46H");
        assert_eq!(key, "9aa7d31610cba78851c9b1f63776a9dd");
        assert!(algolia_credentials("<html><body>nothing</body></html>").is_none());
        // A markup change that drops the attributes must be a parse error, not an empty page.
        assert!(algolia_credentials("<body data-algolia-id=\"x\"></body>").is_none());
    }

    #[test]
    fn devto_urls_carry_query_and_freshness() {
        let url = DevTo::algolia_url("APP1", &pq("rust async", Some("month"), 7), 7);
        assert!(url.contains("query=rust+async"), "{url}");
        assert!(url.contains("hitsPerPage=7"), "{url}");
        assert!(url.contains("numericFilters=published_at%3E"), "{url}");
        let plain = DevTo::algolia_url("APP1", &pq("rust", None, 7), 7);
        assert!(!plain.contains("numericFilters"), "{plain}");
    }

    #[test]
    fn blocked_and_rate_limited_statuses_are_typed() {
        assert!(matches!(status_error(403, ""), ProviderError::Blocked(_)));
        assert!(matches!(
            status_error(429, ""),
            ProviderError::RateLimited { .. }
        ));
        assert!(matches!(status_error(504, ""), ProviderError::Timeout));
        assert!(matches!(
            status_error(500, "server error"),
            ProviderError::Http { status: 500, .. }
        ));
    }

    #[test]
    fn reddit_weight_is_low() {
        assert!(Reddit.weight() < 0.9);
        assert!(HackerNews.weight() >= 0.9);
    }

    #[test]
    fn news_catalog_names_are_the_stable_api() {
        let names: Vec<&str> = catalog().iter().map(|p| p.name()).collect();
        assert_eq!(names, vec!["hackernews", "lobsters", "reddit", "dev.to"]);
        for p in catalog() {
            assert_eq!(p.kind(), Kind::News);
            assert!(p.caps().max_results > 0);
        }
    }

    #[test]
    fn epoch_dates_are_well_formed() {
        // 1795000000 is 2026-11-18; the same conversion backs the snippet and query bounds.
        assert_eq!(date_from_epoch(1_795_000_000), "2026-11-18");
        assert_eq!(date_from_epoch(0), "1970-01-01");
        assert_eq!(iso_date("2026-11-20T18:04:00Z"), "2026-11-20");
    }

    /// Live smoke test: one real request per news provider, through the same HTTP client and
    /// the same adapter code path the engine uses. Ignored by default so `cargo test` stays
    /// offline; run with
    /// `cargo test engine::providers::news::tests::live_smoke -- --ignored --nocapture`.
    #[tokio::test]
    #[ignore = "live network; run explicitly with --ignored"]
    async fn live_smoke() {
        let cfg = crate::config::EngineCfg::default();
        let ctx = ProviderCtx {
            http: Arc::new(crate::engine::http::Http::new(&cfg).expect("http client")),
            health: Arc::new(crate::engine::health::Health::new()),
            settings: Arc::new(cfg),
        };
        let q = pq("rust async", None, 5);
        for provider in catalog() {
            let started = std::time::Instant::now();
            match provider.search(&ctx, &q).await {
                Ok(results) => println!(
                    "LIVE {:<12} ok      results={} latency={:?} first={:?}",
                    provider.name(),
                    results.len(),
                    started.elapsed(),
                    results.first().map(|r| r.url.as_str()).unwrap_or("-")
                ),
                Err(err) => println!(
                    "LIVE {:<12} error   {:?} latency={:?}",
                    provider.name(),
                    err,
                    started.elapsed()
                ),
            }
        }
    }
}
