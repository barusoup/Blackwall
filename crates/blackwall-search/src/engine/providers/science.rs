//! Papers, preprints and citation graphs.
//!
//! Every source here has a documented keyless JSON API and returns rich metadata (authors,
//! venue, year, DOI). The adapter contract adds one rule the others do not need: a result
//! must be *the paper*, not a landing page about it, and the snippet must carry year and
//! venue so an agent can judge recency and authority without fetching the page.
//!
//! All five sources are API-first, so there is no redirector to unwrap and no challenge
//! markup to recognise; what matters instead is (a) turning each source's identifier into a
//! canonical landing page (`doi.org`, `arxiv.org/abs`, `europepmc.org/article`) and never
//! leaking the API URL into a citation, and (b) honouring freshness through the date-bound
//! parameter each API actually provides.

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
        Arc::new(Arxiv),
        Arc::new(Crossref),
        Arc::new(OpenAlex),
        Arc::new(SemanticScholar),
        Arc::new(EuropePmc),
    ]
}

/// Per-provider result ceiling. The engine asks for its own `per_provider_results`, but an
/// adapter must never trust the caller's number.
const SCIENCE_CAP: usize = 20;

const JSON_ACCEPT: &[(&str, &str)] = &[("accept", "application/json, */*")];

/// Percent-encode a value for a `?param=` slot. Same shape as the web adapter's encoder: a
/// space becomes `+`, everything outside the unreserved set becomes `%XX`.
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

/// How many results to ask this source for, after clamping the caller and our own cap.
fn ask(q: &ProviderQuery<'_>, cap: usize) -> usize {
    q.max_results.clamp(1, cap.min(SCIENCE_CAP))
}

/// Map a non-success transport response onto the error taxonomy. `http` already turns 401,
/// 403 and 429 into `Blocked`/`RateLimited`; this covers the statuses it passes through
/// (400/5xx) and is the single place the tests exercise the block mapping.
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

fn text_at<'a>(block: &'a str, open: &str, close: &str) -> Option<&'a str> {
    let start = block.find(open)? + open.len();
    let end = block[start..].find(close)? + start;
    Some(&block[start..end])
}

/// Whitespace-collapsed text of the first `<open>…</close>` element in `block`, entities
/// decoded. Empty when the element is missing or empty.
fn text_of_tag(block: &str, open: &str, close: &str) -> String {
    text_at(block, open, close)
        .map(parse::text_of)
        .unwrap_or_default()
}

/// First four ASCII digits of an ISO-8601 timestamp, e.g. `2025-09-08T…` -> `2025`.
fn year_of_iso(iso: &str) -> String {
    let digits: String = iso
        .trim()
        .chars()
        .take(4)
        .filter(char::is_ascii_digit)
        .collect();
    if digits.len() == 4 {
        digits
    } else {
        String::new()
    }
}

/// Join author names into a snippet-sized line: at most `max` names, then `et al.`.
fn authors_line(mut names: Vec<String>, max: usize) -> String {
    names.retain(|n| !n.trim().is_empty());
    let extra = names.len() > max;
    names.truncate(max);
    let mut line = names.join(", ");
    if extra && !line.is_empty() {
        line.push_str(", et al.");
    }
    line
}

/// Compose the metadata-led snippet every science result uses: authors, year, venue, then a
/// (clipped) abstract when the source exposes one. At least one of year/venue is always
/// non-empty for a parsed paper, so a snippet is never empty.
fn compose(authors: &str, year: &str, venue: &str, abstract_text: &str) -> String {
    let mut out = String::new();
    if !authors.is_empty() {
        out.push_str(authors);
    }
    if !year.is_empty() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push('(');
        out.push_str(year);
        out.push(')');
    }
    if !venue.is_empty() {
        if !out.is_empty() {
            out.push_str(" · ");
        }
        out.push_str(venue);
    }
    let body = parse::clip(abstract_text, 320);
    if !body.is_empty() {
        if !out.is_empty() {
            out.push_str(" — ");
        }
        out.push_str(&body);
    }
    out
}

/// Normalise a DOI or DOI URL into a `https://doi.org/…` landing page.
fn doi_url(raw: &str) -> Option<String> {
    let doi = raw.trim();
    if doi.is_empty() {
        return None;
    }
    let bare = doi
        .strip_prefix("https://doi.org/")
        .or_else(|| doi.strip_prefix("http://doi.org/"))
        .or_else(|| doi.strip_prefix("https://dx.doi.org/"))
        .or_else(|| doi.strip_prefix("http://dx.doi.org/"))
        .unwrap_or(doi)
        .trim_start_matches('/');
    if bare.is_empty() {
        return None;
    }
    Some(format!("https://doi.org/{bare}"))
}

fn str_of<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn first_str_of<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key)
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn year_of_value(v: &Value, key: &str) -> String {
    match v.get(key) {
        Some(Value::Number(n)) => n.as_i64().map(|y| y.to_string()).unwrap_or_default(),
        Some(Value::String(s)) => s
            .trim()
            .chars()
            .take(4)
            .filter(char::is_ascii_digit)
            .collect::<String>(),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------------------
// arXiv
// ---------------------------------------------------------------------------------------

/// arXiv — the preprint server, via its Atom API.
///
/// The API is a plain Atom feed, so this adapter deliberately does not carry an XML parser:
/// entries are repeated `<entry>` blocks and every field is one known element. The citation
/// URL is the `/abs/` page (`<link rel="alternate">`), never the `/api/query` URL that also
/// appears in the feed header.
pub struct Arxiv;

impl Arxiv {
    fn build_url(q: &ProviderQuery<'_>) -> String {
        let max = ask(q, SCIENCE_CAP);
        let mut search = format!("all:{}", enc(q.text));
        // arXiv takes an inclusive `submittedDate:[YYYYMMDDHHMM TO YYYYMMDDHHMM]` range. It
        // quotes the value itself, so it must not be quoted here.
        if let Some(days) = query::freshness_days(q.freshness) {
            let from = format!("{}0000", query::since_date(days).replace('-', ""));
            let to = format!("{}2359", query::since_date(0).replace('-', ""));
            search.push_str(" AND submittedDate:[");
            search.push_str(&from);
            search.push_str(" TO ");
            search.push_str(&to);
            search.push(']');
        }
        format!(
            "https://export.arxiv.org/api/query?search_query={}&start=0&max_results={max}",
            enc(&search)
        )
    }

    /// The `/abs/` URL of an entry: the alternate link when present, else `<id>`.
    fn abs_url(entry: &str) -> Option<String> {
        let mut from = 0usize;
        while let Some(rel) = entry[from..].find("<link") {
            let start = from + rel;
            let Some(tag_end_rel) = entry[start..].find('>') else {
                break;
            };
            let tag = &entry[start..start + tag_end_rel];
            if let Some(href) = parse::attr(tag, "href") {
                if href.contains("/abs/") {
                    return Some(href.to_string());
                }
            }
            from = start + tag_end_rel + 1;
        }
        let id = text_at(entry, "<id>", "</id>")?.trim();
        if id.contains("/abs/") {
            Some(id.replacen("http://", "https://", 1))
        } else {
            None
        }
    }

    fn category(entry: &str) -> String {
        let Some(at) = entry.find("<arxiv:primary_category") else {
            return String::new();
        };
        let Some(end_rel) = entry[at..].find('>') else {
            return String::new();
        };
        parse::attr(&entry[at..at + end_rel], "term")
            .unwrap_or_default()
            .to_string()
    }
}

#[async_trait]
impl Provider for Arxiv {
    fn name(&self) -> &'static str {
        "arxiv"
    }

    fn kind(&self) -> Kind {
        Kind::Science
    }

    fn weight(&self) -> f32 {
        1.05
    }

    fn caps(&self) -> Caps {
        Caps::new(true, false, false, SCIENCE_CAP)
    }

    fn min_interval_ms(&self) -> u64 {
        // arXiv asks automated clients to stay near one request every three seconds.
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
                &[(
                    "accept",
                    "application/atom+xml, application/xml;q=0.9, */*;q=0.8",
                )],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if !resp.is_success() {
            return Err(status_error(resp.status, &resp.body));
        }
        parse_arxiv(&resp.body, ask(q, SCIENCE_CAP))
    }
}

fn parse_arxiv(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let entries = parse::blocks(body, "<entry>", "</entry>");
    if entries.is_empty() {
        // A 200 with no entries but an error entry would have been counted as an entry;
        // this is an honest empty result set.
        return Ok(Vec::new());
    }
    // arXiv reports query errors as a normal `<entry>` with an `/api/errors` id and an HTTP
    // 5xx. Never turn that into an empty web.
    if entries.len() == 1 && entries[0].contains("/api/errors") {
        return Err(ProviderError::Parse("arxiv api error feed".into()));
    }
    let mut out = Vec::new();
    for entry in entries.iter().take(max) {
        let title = text_of_tag(entry, "<title>", "</title>");
        if title.is_empty() {
            continue;
        }
        let Some(url) = Arxiv::abs_url(entry) else {
            continue;
        };
        let year = year_of_iso(text_at(entry, "<published>", "</published>").unwrap_or_default());
        let authors = authors_line(
            parse::blocks(entry, "<author>", "</author>")
                .iter()
                .map(|a| text_of_tag(a, "<name>", "</name>"))
                .collect(),
            3,
        );
        let category = Arxiv::category(entry);
        let venue = if category.is_empty() {
            "arXiv".to_string()
        } else {
            format!("arXiv ({category})")
        };
        let abstract_text = text_of_tag(entry, "<summary>", "</summary>");
        let snippet = compose(&authors, &year, &venue, &abstract_text);
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Crossref
// ---------------------------------------------------------------------------------------

/// Crossref — the DOI registration authority's metadata search.
pub struct Crossref;

impl Crossref {
    fn build_url(q: &ProviderQuery<'_>) -> String {
        let max = ask(q, SCIENCE_CAP);
        // `select` keeps the payload to the fields a snippet needs; without it a single
        // record can carry dozens of kilobytes of reference lists.
        let mut url = format!(
            "https://api.crossref.org/works?query={}&rows={max}&select=DOI,title,author,issued,container-title,URL,abstract,type",
            enc(q.text)
        );
        if let Some(days) = query::freshness_days(q.freshness) {
            url.push_str("&filter=from-pub-date:");
            url.push_str(&query::since_date(days));
        }
        url
    }
}

#[async_trait]
impl Provider for Crossref {
    fn name(&self) -> &'static str {
        "crossref"
    }

    fn kind(&self) -> Kind {
        Kind::Science
    }

    fn weight(&self) -> f32 {
        1.05
    }

    fn caps(&self) -> Caps {
        Caps::new(true, false, false, SCIENCE_CAP)
    }

    fn min_interval_ms(&self) -> u64 {
        1000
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
        parse_crossref(&resp.body, ask(q, SCIENCE_CAP))
    }
}

fn parse_crossref(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("crossref json: {e}")))?;
    let items = parsed
        .get("message")
        .and_then(|m| m.get("items"))
        .and_then(Value::as_array);
    let Some(items) = items else {
        return Err(ProviderError::Parse(
            "crossref: no message.items array".into(),
        ));
    };
    let mut out = Vec::new();
    for item in items.iter().take(max) {
        let title = first_str_of(item, "title").unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let url = str_of(item, "DOI")
            .and_then(doi_url)
            .or_else(|| {
                str_of(item, "URL")
                    .filter(|u| u.starts_with("https://"))
                    .map(str::to_string)
            })
            .filter(|u| !u.contains("api.crossref.org"));
        let Some(url) = url else { continue };
        let year = item
            .get("issued")
            .and_then(|i| i.get("date-parts"))
            .and_then(Value::as_array)
            .and_then(|p| p.first())
            .and_then(Value::as_array)
            .and_then(|p| p.first())
            .and_then(Value::as_i64)
            .map(|y| y.to_string())
            .unwrap_or_default();
        let authors = authors_line(
            item.get("author")
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .map(|a| {
                            let given = str_of(a, "given").unwrap_or_default();
                            let family = str_of(a, "family").unwrap_or_default();
                            match (given.is_empty(), family.is_empty()) {
                                (false, false) => format!("{given} {family}"),
                                (true, false) => family.to_string(),
                                (false, true) => given.to_string(),
                                (true, true) => String::new(),
                            }
                        })
                        .collect()
                })
                .unwrap_or_default(),
            3,
        );
        let venue = first_str_of(item, "container-title")
            .or_else(|| str_of(item, "type"))
            .unwrap_or("Crossref")
            .to_string();
        let abstract_text = str_of(item, "abstract")
            .map(parse::text_of)
            .unwrap_or_default();
        let snippet = compose(&authors, &year, &venue, &abstract_text);
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// OpenAlex
// ---------------------------------------------------------------------------------------

/// OpenAlex — the open citation graph.
///
/// Its search response carries the abstract as an inverted index (word -> positions), which
/// has to be reassembled in order before it is worth putting in a snippet.
pub struct OpenAlex;

impl OpenAlex {
    fn build_url(q: &ProviderQuery<'_>) -> String {
        let max = ask(q, SCIENCE_CAP);
        let mut url = format!(
            "https://api.openalex.org/works?search={}&per-page={max}&select=id,doi,title,publication_year,primary_location,abstract_inverted_index,type,authorships",
            enc(q.text)
        );
        // OpenAlex runs a "polite pool": a request that identifies a contactable caller is
        // served from a much larger budget than an anonymous one. Without this the shared
        // egress IP exhausts the anonymous pool and every search reports `rate limited` with
        // a retry window measured in hours, which looks like a broken source. The address is
        // the project's issue tracker, not a personal mailbox.
        url.push_str("&mailto=neosage@users.noreply.github.com");
        if let Some(days) = query::freshness_days(q.freshness) {
            url.push_str("&filter=from_publication_date:");
            url.push_str(&query::since_date(days));
        }
        url
    }
}

#[async_trait]
impl Provider for OpenAlex {
    fn name(&self) -> &'static str {
        "openalex"
    }

    fn kind(&self) -> Kind {
        Kind::Science
    }

    fn weight(&self) -> f32 {
        1.05
    }

    fn caps(&self) -> Caps {
        Caps::new(true, false, false, SCIENCE_CAP)
    }

    fn min_interval_ms(&self) -> u64 {
        1000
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
        parse_openalex(&resp.body, ask(q, SCIENCE_CAP))
    }
}

/// Reassemble OpenAlex's `{word: [positions]}` abstract into plain text.
fn invert_abstract(index: &Value) -> String {
    let Some(map) = index.as_object() else {
        return String::new();
    };
    let mut words: Vec<(u64, &str)> = Vec::new();
    for (word, positions) in map {
        if let Some(list) = positions.as_array() {
            for position in list {
                if let Some(n) = position.as_u64() {
                    words.push((n, word.as_str()));
                }
            }
        }
    }
    words.sort_by_key(|(n, _)| *n);
    let mut out = String::new();
    for (_, word) in words {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

fn parse_openalex(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("openalex json: {e}")))?;
    let results = parsed.get("results").and_then(Value::as_array);
    let Some(results) = results else {
        return Err(ProviderError::Parse("openalex: no results array".into()));
    };
    let mut out = Vec::new();
    for item in results.iter().take(max) {
        let title = str_of(item, "title").unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let location = item.get("primary_location");
        let url = str_of(item, "doi")
            .and_then(doi_url)
            .or_else(|| {
                location
                    .and_then(|l| str_of(l, "landing_page_url"))
                    .filter(|u| u.starts_with("https://"))
                    .map(str::to_string)
            })
            .or_else(|| {
                // The `id` is a `https://openalex.org/W…` work page, which is a real landing
                // page; the API host is only used to *serve* it, so it is safe to cite.
                str_of(item, "id")
                    .filter(|u| u.starts_with("https://openalex.org/"))
                    .map(str::to_string)
            })
            .filter(|u| !u.contains("api.openalex.org"));
        let Some(url) = url else { continue };
        let year = year_of_value(item, "publication_year");
        let venue = location
            .and_then(|l| l.get("source"))
            .and_then(|s| str_of(s, "display_name"))
            .or_else(|| str_of(item, "type"))
            .unwrap_or("OpenAlex")
            .to_string();
        let authors = authors_line(
            item.get("authorships")
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .filter_map(|a| {
                            a.get("author")
                                .and_then(|author| str_of(author, "display_name"))
                                .map(str::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default(),
            3,
        );
        let abstract_text = item
            .get("abstract_inverted_index")
            .map(invert_abstract)
            .unwrap_or_default();
        let snippet = compose(&authors, &year, &venue, &abstract_text);
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Semantic Scholar
// ---------------------------------------------------------------------------------------

/// Semantic Scholar — the academic graph API.
///
/// The anonymous tier is strictly rate limited and, from this machine, answers every search
/// with HTTP 429. That must surface as `RateLimited`/`Blocked` so the engine can report the
/// source as degraded; it must never look like "this source has no papers". The transport
/// layer bounds the call with a hard timeout, so a throttled source cannot hang a search.
pub struct SemanticScholar;

impl SemanticScholar {
    fn build_url(q: &ProviderQuery<'_>) -> String {
        let max = ask(q, SCIENCE_CAP);
        format!(
            "https://api.semanticscholar.org/graph/v1/paper/search?query={}&fields=title,abstract,year,venue,externalIds,url,paperId&limit={max}",
            enc(q.text)
        )
    }
}

#[async_trait]
impl Provider for SemanticScholar {
    fn name(&self) -> &'static str {
        "semantic scholar"
    }

    fn kind(&self) -> Kind {
        Kind::Science
    }

    fn weight(&self) -> f32 {
        1.05
    }

    fn caps(&self) -> Caps {
        // The anonymous search endpoint has no documented date-bound parameter.
        Caps::new(false, false, false, SCIENCE_CAP)
    }

    fn min_interval_ms(&self) -> u64 {
        // A shared anonymous quota: be far more conservative than the default floor.
        3000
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
        parse_semantic_scholar(&resp.body, ask(q, SCIENCE_CAP))
    }
}

/// Recognise a throttled body even when it arrives with a 200 (the API has done this), so a
/// quota answer can never be parsed as an empty result list.
fn semantic_scholar_error(body: &str) -> Option<ProviderError> {
    let lower = body.to_ascii_lowercase();
    if lower.contains("\"code\": \"429\"")
        || lower.contains("\"code\":\"429\"")
        || lower.contains("too many requests")
    {
        return Some(ProviderError::RateLimited { retry_after: None });
    }
    if lower.contains("\"code\": \"403\"") || lower.contains("forbidden") {
        return Some(ProviderError::Blocked(
            "semantic scholar refused the request".into(),
        ));
    }
    None
}

fn parse_semantic_scholar(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    if let Some(err) = semantic_scholar_error(body) {
        return Err(err);
    }
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("semantic scholar json: {e}")))?;
    let data = parsed.get("data").and_then(Value::as_array);
    let Some(data) = data else {
        return Err(ProviderError::Parse(
            "semantic scholar: no data array".into(),
        ));
    };
    let mut out = Vec::new();
    for item in data.iter().take(max) {
        let title = str_of(item, "title").unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let external = item.get("externalIds");
        let url = external
            .and_then(|e| str_of(e, "DOI"))
            .and_then(doi_url)
            .or_else(|| {
                external
                    .and_then(|e| str_of(e, "ArXiv"))
                    .map(|id| format!("https://arxiv.org/abs/{id}"))
            })
            .or_else(|| {
                str_of(item, "url")
                    .filter(|u| u.starts_with("https://www.semanticscholar.org/"))
                    .map(str::to_string)
            })
            .or_else(|| {
                str_of(item, "paperId")
                    .map(|id| format!("https://www.semanticscholar.org/paper/{id}"))
            })
            .filter(|u| !u.contains("api.semanticscholar.org"));
        let Some(url) = url else { continue };
        let year = year_of_value(item, "year");
        let venue = str_of(item, "venue").unwrap_or("Semantic Scholar");
        let abstract_text = str_of(item, "abstract").unwrap_or_default();
        let snippet = compose("", &year, venue, abstract_text);
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Europe PMC
// ---------------------------------------------------------------------------------------

/// Europe PMC — biomedical and life-science literature, including preprints.
pub struct EuropePmc;

impl EuropePmc {
    fn build_url(q: &ProviderQuery<'_>) -> String {
        let max = ask(q, SCIENCE_CAP);
        let mut search = q.text.to_string();
        // Europe PMC's date bound is a field inside the query language, not a separate
        // parameter. `FIRST_PDATE` is the first-publication date.
        if let Some(days) = query::freshness_days(q.freshness) {
            search = format!(
                "({}) AND FIRST_PDATE:[{} TO {}]",
                query::prepare(&search),
                query::since_date(days),
                query::since_date(0)
            );
        }
        format!(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=lite&pageSize={max}&query={}",
            enc(&search)
        )
    }
}

#[async_trait]
impl Provider for EuropePmc {
    fn name(&self) -> &'static str {
        "europepmc"
    }

    fn kind(&self) -> Kind {
        Kind::Science
    }

    fn weight(&self) -> f32 {
        1.0
    }

    fn caps(&self) -> Caps {
        Caps::new(true, false, false, SCIENCE_CAP)
    }

    fn min_interval_ms(&self) -> u64 {
        // A public research infrastructure endpoint; the response is often several seconds
        // anyway, so there is no reason to ask it quickly twice.
        1500
    }

    fn request_timeout_ms(&self) -> Option<u64> {
        // Measured 6-18 s per query from a residential connection: the endpoint is healthy,
        // it is just a big query over a big index. Without a declared budget the engine's
        // 6 s search deadline cuts it to `timeout` every time, which reads to an agent as a
        // broken source rather than a slow one. 20 s bounds the worst case while letting the
        // normal case through.
        Some(20_000)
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
        parse_europepmc(&resp.body, ask(q, SCIENCE_CAP))
    }
}

/// The Europe PMC article page for a result, built from its `source` and `id`.
fn europepmc_url(item: &Value) -> Option<String> {
    let source = str_of(item, "source").unwrap_or_default();
    let id = str_of(item, "id").unwrap_or_default();
    if !source.is_empty() && !id.is_empty() {
        return Some(format!(
            "https://europepmc.org/article/{}/{}",
            enc(source),
            enc(id)
        ));
    }
    str_of(item, "doi").and_then(doi_url)
}

fn parse_europepmc(body: &str, max: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("europepmc json: {e}")))?;
    let results = parsed
        .get("resultList")
        .and_then(|r| r.get("result"))
        .and_then(Value::as_array);
    let Some(results) = results else {
        return Err(ProviderError::Parse(
            "europepmc: no resultList.result".into(),
        ));
    };
    let mut out = Vec::new();
    for item in results.iter().take(max) {
        let title = str_of(item, "title").unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let Some(url) = europepmc_url(item) else {
            continue;
        };
        let year = year_of_value(item, "pubYear");
        let venue = str_of(item, "journalTitle")
            .or_else(|| {
                item.get("bookOrReportDetails")
                    .and_then(|d| str_of(d, "publisher"))
            })
            .or_else(|| str_of(item, "source"))
            .unwrap_or("Europe PMC")
            .to_string();
        let authors = str_of(item, "authorString")
            .map(|a| a.trim_end_matches('.').to_string())
            .unwrap_or_default();
        let abstract_text = str_of(item, "abstractText").unwrap_or_default();
        let snippet = compose(&authors, &year, &venue, abstract_text);
        out.push(RawResult::new(title, url, snippet, out.len()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------

#[cfg(all(test, feature = "provider-fixtures"))]
mod tests {
    use super::*;

    const ARXIV: &str = include_str!("fixtures/arxiv.atom");
    const ARXIV_EMPTY: &str = include_str!("fixtures/arxiv_empty.atom");
    const ARXIV_ERROR: &str = include_str!("fixtures/arxiv_error.atom");
    const CROSSREF: &str = include_str!("fixtures/crossref.json");
    const CROSSREF_ABSTRACT: &str = include_str!("fixtures/crossref_abstract.json");
    const CROSSREF_EMPTY: &str = include_str!("fixtures/crossref_empty.json");
    const OPENALEX: &str = include_str!("fixtures/openalex.json");
    const OPENALEX_EMPTY: &str = include_str!("fixtures/openalex_empty.json");
    const SEMANTIC_SCHOLAR: &str = include_str!("fixtures/semanticscholar.json");
    const SEMANTIC_SCHOLAR_EMPTY: &str = include_str!("fixtures/semanticscholar_empty.json");
    const SEMANTIC_SCHOLAR_429: &str = include_str!("fixtures/semanticscholar_429.json");
    const EUROPEPMC: &str = include_str!("fixtures/europepmc.json");
    const EUROPEPMC_EMPTY: &str = include_str!("fixtures/europepmc_empty.json");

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

    fn assert_clean_snippet(r: &RawResult) {
        assert!(!r.title.trim().is_empty(), "empty title for {}", r.url);
        assert!(!r.snippet.trim().is_empty(), "empty snippet for {}", r.url);
        assert!(r.url.starts_with("https://"), "not https: {}", r.url);
        assert!(
            !r.snippet.contains('<'),
            "tag left in snippet: {}",
            r.snippet
        );
        assert!(
            !r.snippet.contains('&'),
            "entity left in snippet: {}",
            r.snippet
        );
    }

    #[test]
    fn arxiv_parses_captured_feed() {
        let results = parse_arxiv(ARXIV, 20).expect("parsed");
        assert_eq!(results.len(), 3, "captured feed has three entries");
        for r in &results {
            assert_clean_snippet(r);
            assert!(
                r.url.starts_with("https://arxiv.org/abs/"),
                "not an abs page: {}",
                r.url
            );
            assert!(r.snippet.contains("arXiv"), "venue missing: {}", r.snippet);
            assert!(
                r.snippet.chars().any(|c| c.is_ascii_digit()),
                "year missing: {}",
                r.snippet
            );
        }
        assert!(
            results[0].snippet.contains("2025"),
            "{}",
            results[0].snippet
        );
        assert!(results[0].url.contains("2509.07157"));
    }

    #[test]
    fn arxiv_honours_result_cap() {
        let results = parse_arxiv(ARXIV, 2).expect("parsed");
        assert_eq!(results.len(), 2);
        assert_eq!(results[1].rank, 1);
    }

    #[test]
    fn arxiv_empty_feed_is_an_empty_result_set() {
        assert!(parse_arxiv(ARXIV_EMPTY, 20).expect("parsed").is_empty());
    }

    #[test]
    fn arxiv_error_feed_is_not_reported_as_empty() {
        // Captured from a live 500: arXiv describes the failure inside a normal entry.
        let err = parse_arxiv(ARXIV_ERROR, 20).expect_err("must not be empty");
        assert!(matches!(err, ProviderError::Parse(_)), "{err:?}");
    }

    #[test]
    fn arxiv_url_carries_freshness_bound() {
        let url = Arxiv::build_url(&pq("async rust", Some("week"), 10));
        assert!(url.contains("search_query="), "{url}");
        assert!(url.contains("submittedDate"), "{url}");
        assert!(url.contains("%5B"), "date range not encoded: {url}");
        assert!(url.contains("max_results=10"), "{url}");
        assert!(
            !Arxiv::build_url(&pq("async rust", None, 10)).contains("submittedDate"),
            "freshness bound added without freshness"
        );
    }

    #[test]
    fn crossref_parses_captured_response() {
        let results = parse_crossref(CROSSREF, 20).expect("parsed");
        assert_eq!(results.len(), 5);
        for r in &results {
            assert_clean_snippet(r);
            assert!(
                r.url.starts_with("https://doi.org/"),
                "not a DOI landing page: {}",
                r.url
            );
            assert!(!r.url.contains("api.crossref.org"));
            assert!(
                r.snippet.contains("20"),
                "year missing from snippet: {}",
                r.snippet
            );
        }
        // venue is carried for every Crossref item
        assert!(results[0].snippet.contains("Concurrency Model in Rust"));
    }

    #[test]
    fn crossref_abstract_is_stripped_of_jats_markup() {
        let results = parse_crossref(CROSSREF_ABSTRACT, 20).expect("parsed");
        let first = &results[0];
        assert!(
            first.snippet.contains("climate change"),
            "{}",
            first.snippet
        );
        assert!(!first.snippet.contains("<p>"), "{}", first.snippet);
        assert!(!first.snippet.contains("&lt;"), "{}", first.snippet);
    }

    #[test]
    fn crossref_empty_and_freshness_url() {
        assert!(parse_crossref(CROSSREF_EMPTY, 20)
            .expect("parsed")
            .is_empty());
        let url = Crossref::build_url(&pq("climate", Some("month"), 7));
        assert!(url.contains("filter=from-pub-date:"), "{url}");
        assert!(url.contains("rows=7"), "{url}");
    }

    #[test]
    fn openalex_parses_captured_response_and_rebuilds_abstract() {
        let results = parse_openalex(OPENALEX, 20).expect("parsed");
        assert_eq!(results.len(), 5);
        for r in &results {
            assert_clean_snippet(r);
            assert!(
                !r.url.contains("api.openalex.org"),
                "API URL leaked: {}",
                r.url
            );
            // doi.org, the source's own landing page, or the openalex.org work page.
            assert!(r.url.starts_with("https://"), "{}", r.url);
            assert!(r.snippet.contains("20"), "year missing: {}", r.snippet);
        }
        // Reassembled abstract: real words in order, not a JSON map.
        assert!(results[0].snippet.contains(' '), "{}", results[0].snippet);
        assert!(!results[0].snippet.contains('{'), "{}", results[0].snippet);
    }

    #[test]
    fn openalex_empty_and_freshness_url() {
        assert!(parse_openalex(OPENALEX_EMPTY, 20)
            .expect("parsed")
            .is_empty());
        let url = OpenAlex::build_url(&pq("graph", Some("year"), 10));
        assert!(url.contains("filter=from_publication_date:"), "{url}");
        assert!(url.contains("per-page=10"), "{url}");
    }

    #[test]
    fn semantic_scholar_429_is_rate_limited_not_empty() {
        let err = parse_semantic_scholar(SEMANTIC_SCHOLAR_429, 10).expect_err("must be an error");
        assert!(matches!(err, ProviderError::RateLimited { .. }), "{err:?}");
    }

    #[test]
    fn semantic_scholar_parses_documented_shape() {
        // The live API is anonymous-rate-limited from this machine, so this fixture is the
        // documented response shape rather than a capture (noted in the module report).
        let results = parse_semantic_scholar(SEMANTIC_SCHOLAR, 10).expect("parsed");
        assert_eq!(results.len(), 2);
        for r in &results {
            assert_clean_snippet(r);
            assert!(!r.url.contains("api.semanticscholar.org"));
        }
        assert_eq!(results[0].url, "https://doi.org/10.48550/arXiv.1706.03762");
        // The second paper has no abstract and only an arXiv id.
        assert!(results[1]
            .url
            .starts_with("https://arxiv.org/abs/1810.04805"));
        assert!(results[1].snippet.contains("2019"));
    }

    #[test]
    fn semantic_scholar_empty_is_empty() {
        assert!(parse_semantic_scholar(SEMANTIC_SCHOLAR_EMPTY, 10)
            .expect("parsed")
            .is_empty());
    }

    #[test]
    fn europepmc_parses_captured_response() {
        let results = parse_europepmc(EUROPEPMC, 20).expect("parsed");
        assert_eq!(results.len(), 5);
        for r in &results {
            assert_clean_snippet(r);
            assert!(
                r.url.starts_with("https://europepmc.org/article/"),
                "not an article page: {}",
                r.url
            );
            assert!(
                r.snippet.chars().any(|c| c.is_ascii_digit()),
                "year missing: {}",
                r.snippet
            );
        }
        assert!(results.iter().any(|r| r.snippet.contains("Sensors")));
    }

    #[test]
    fn europepmc_empty_and_freshness_query() {
        assert!(parse_europepmc(EUROPEPMC_EMPTY, 20)
            .expect("parsed")
            .is_empty());
        let url = EuropePmc::build_url(&pq("covid", Some("week"), 5));
        assert!(url.contains("FIRST_PDATE"), "{url}");
        assert!(url.contains("pageSize=5"), "{url}");
        assert!(
            !EuropePmc::build_url(&pq("covid", None, 5)).contains("FIRST_PDATE"),
            "date bound added without freshness"
        );
    }

    #[test]
    fn blocked_and_rate_limited_statuses_are_typed() {
        assert!(matches!(status_error(403, ""), ProviderError::Blocked(_)));
        assert!(matches!(status_error(401, ""), ProviderError::Blocked(_)));
        assert!(matches!(
            status_error(429, ""),
            ProviderError::RateLimited { .. }
        ));
        assert!(matches!(status_error(504, ""), ProviderError::Timeout));
        let http = status_error(500, "upstream is down");
        assert!(matches!(http, ProviderError::Http { status: 500, .. }));
    }

    #[test]
    fn science_catalog_names_are_the_stable_api() {
        let names: Vec<&str> = catalog().iter().map(|p| p.name()).collect();
        assert_eq!(
            names,
            vec![
                "arxiv",
                "crossref",
                "openalex",
                "semantic scholar",
                "europepmc"
            ]
        );
        for p in catalog() {
            assert_eq!(p.kind(), Kind::Science);
            assert!(p.caps().max_results > 0);
            assert!(p.min_interval_ms() >= 1000);
        }
    }

    #[test]
    fn doi_normalisation_keeps_one_shape() {
        assert_eq!(
            doi_url("10.1000/xyz").as_deref(),
            Some("https://doi.org/10.1000/xyz")
        );
        assert_eq!(
            doi_url("https://doi.org/10.1000/xyz").as_deref(),
            Some("https://doi.org/10.1000/xyz")
        );
        assert_eq!(doi_url("   "), None);
    }

    #[test]
    fn inverted_abstracts_are_reassembled_in_order() {
        let index: Value =
            serde_json::from_str(r#"{"world": [1], "hello": [0], "again": [2]}"#).expect("json");
        assert_eq!(invert_abstract(&index), "hello world again");
        assert_eq!(invert_abstract(&Value::Null), "");
    }

    /// Live smoke test: one real request per science provider, through the same HTTP client
    /// and the same adapter code path the engine uses. Ignored by default so `cargo test`
    /// stays offline; run with
    /// `cargo test engine::providers::science::tests::live_smoke -- --ignored --nocapture`.
    #[tokio::test]
    #[ignore = "live network; run explicitly with --ignored"]
    async fn live_smoke() {
        let cfg = crate::config::EngineCfg::default();
        let ctx = ProviderCtx {
            http: Arc::new(crate::engine::http::Http::new(&cfg).expect("http client")),
            health: Arc::new(crate::engine::health::Health::new()),
            settings: Arc::new(cfg),
        };
        let q = pq("async rust", None, 5);
        for provider in catalog() {
            let started = std::time::Instant::now();
            match provider.search(&ctx, &q).await {
                Ok(results) => println!(
                    "LIVE {:<18} ok      results={} latency={:?} first={:?}",
                    provider.name(),
                    results.len(),
                    started.elapsed(),
                    results.first().map(|r| r.url.as_str()).unwrap_or("-")
                ),
                Err(err) => println!(
                    "LIVE {:<18} error   {:?} latency={:?}",
                    provider.name(),
                    err,
                    started.elapsed()
                ),
            }
        }
    }
}
