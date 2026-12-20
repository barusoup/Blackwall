//! Source code, package registries and issue trackers.
//!
//! These are the highest-precision sources for a coding agent: when a query names a crate,
//! a package, a module or a repository, the registry or the tracker answers it directly
//! instead of ranking pages about it. All of them have documented keyless JSON APIs (GitHub
//! takes an optional token for a higher rate limit, which the engine reports as `disabled`
//! rather than `degraded` when unset).
//!
//! Contract for every adapter in this file: keyless JSON API, no HTML scraping, and the
//! provider's own relevance order preserved where it is good (re-ranking a registry's own
//! order locally has historically made it worse).
//!
//! Two rules are specific to this family:
//!
//! 1. **A registry's own order is the ranking.** crates.io, npm, Packagist and Repology all
//!    sort by relevance / downloads already; the adapter only enumerates.
//! 2. **An exact-name probe is not a search.** PyPI has no search API, so the adapter fires
//!    only when the query is a single package-shaped identifier and returns nothing at all
//!    otherwise — a phrase is not a package name.

use crate::engine::parse;
use crate::engine::providers::{
    Caps, Kind, Provider, ProviderCtx, ProviderError, ProviderQuery, RawResult,
};
use crate::engine::query;
use async_trait::async_trait;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

pub fn catalog() -> Vec<Arc<dyn Provider>> {
    vec![
        Arc::new(StackOverflow),
        Arc::new(GitHub),
        Arc::new(DocsRs),
        Arc::new(CratesIo),
        Arc::new(Npm),
        Arc::new(PyPi),
        Arc::new(Packagist),
        Arc::new(Repology),
    ]
}

// ---------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------

/// Parse a JSON body with a provider-tagged error, so a broken adapter is diagnosable.
fn json_of(provider: &str, body: &str) -> Result<Value, ProviderError> {
    serde_json::from_str(body).map_err(|e| ProviderError::Parse(format!("{provider} json: {e}")))
}

/// Map a non-success HTTP status to the error the engine reports.
///
/// The shared HTTP client already turns 429/503 into `RateLimited` and 401/403 into
/// `Blocked`; this repeats the mapping for the statuses the client hands back, keeps the
/// adapter correct if that policy moves, and — importantly — recognizes a GitHub-style
/// "403 API rate limit exceeded" body as a *rate limit* rather than a block, because an
/// operator can fix a quota (wait, add a token) and cannot fix a refusal.
fn classify(provider: &str, status: u16, body: &str) -> Result<(), ProviderError> {
    match status {
        200..=299 => Ok(()),
        429 | 503 => Err(ProviderError::RateLimited { retry_after: None }),
        401 | 403 => {
            let lower = body.to_ascii_lowercase();
            if lower.contains("rate limit")
                || lower.contains("too many requests")
                || lower.contains("quota")
            {
                Err(ProviderError::RateLimited {
                    retry_after: retry_after_from(body),
                })
            } else {
                Err(ProviderError::Blocked(format!(
                    "http {status}: {}",
                    detail(body)
                )))
            }
        }
        404 => Err(ProviderError::Http {
            status,
            detail: format!("{provider} has no such resource: {}", detail(body)),
        }),
        _ => Err(ProviderError::Http {
            status,
            detail: detail(body),
        }),
    }
}

fn detail(body: &str) -> String {
    parse::clip(body, 160)
}

/// Pull "try again in 5 seconds" out of a rate-limit body (GitHub and Stack Exchange both
/// phrase it that way), bounded so a malformed body cannot produce a silly wait.
fn retry_after_from(body: &str) -> Option<u64> {
    let lower = body.to_ascii_lowercase();
    let start = lower.find(" in ")? + 4;
    let rest = lower.get(start..)?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() || digits.len() > 4 {
        return None;
    }
    digits.parse::<u64>().ok().filter(|s| *s <= 3600)
}

/// Join the non-empty parts of a snippet with the separator this family uses.
fn snippet_of(parts: &[String]) -> String {
    let mut out = String::new();
    for part in parts {
        let part = parse::collapse_ws(part);
        if part.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push_str(" · ");
        }
        out.push_str(&part);
    }
    parse::clip(&out, 320)
}

/// Compact a large count for a snippet: 33_772 -> "33.8K", 1_770_267_485 -> "1.77B".
///
/// Agents compare these at a glance; the exact digit matters far less than the magnitude,
/// and a five-result list of nine-digit numbers is a lot of tokens for no information.
fn human_count(n: u64) -> String {
    const UNITS: [(&str, u64); 3] = [("B", 1_000_000_000), ("M", 1_000_000), ("K", 1_000)];
    for (suffix, divisor) in UNITS {
        if n >= divisor {
            let value = n as f64 / divisor as f64;
            // Keep three significant-ish digits: 1.77B, 33.8K, 832M.
            let text = if value >= 100.0 {
                format!("{value:.0}")
            } else if value >= 10.0 {
                format!("{value:.1}")
            } else {
                format!("{value:.2}")
            };
            let text = text.trim_end_matches('0').trim_end_matches('.');
            return format!("{text}{suffix}");
        }
    }
    n.to_string()
}

fn description_of(item: &Value) -> String {
    item.get("description")
        .and_then(Value::as_str)
        .map(|s| parse::clip(s, 160))
        .unwrap_or_default()
}

fn str_field<'a>(item: &'a Value, key: &str) -> Option<&'a str> {
    item.get(key).and_then(Value::as_str).map(str::trim)
}

fn u64_field(item: &Value, key: &str) -> Option<u64> {
    item.get(key).and_then(Value::as_u64)
}

// ---------------------------------------------------------------------------------------
// Stack Overflow
// ---------------------------------------------------------------------------------------

/// Stack Overflow — the question that already answered this, with the signal that says
/// whether it is worth opening (votes, answer count, an accepted answer).
///
/// Stack Exchange's anonymous quota is 300 requests per IP per day, so the floor here is
/// deliberately slower than the other JSON APIs in this file: a burst of code searches must
/// not spend the whole day's quota in a minute. The API reports its own remaining quota and a
/// `backoff` field; hitting either surfaces as `degraded`, never as zero results.
pub struct StackOverflow;

impl StackOverflow {
    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        let mut params: Vec<(&str, String)> = vec![
            ("order", "desc".to_string()),
            // The API's own relevance model, kept as-is: it is better than anything a
            // metasearch layer can reconstruct from titles.
            ("sort", "relevance".to_string()),
            ("q", q.text.to_string()),
            ("site", "stackoverflow".to_string()),
            ("pagesize", limit.min(30).to_string()),
        ];
        if q.wants_content() {
            // `withbody` is how the API serves the rendered question text.
            params.push(("filter", "withbody".to_string()));
        }
        if let Some(days) = query::freshness_days(q.freshness) {
            params.push(("fromdate", query::since_epoch(days).to_string()));
        }
        let params: Vec<(&str, &str)> = params.iter().map(|(k, v)| (*k, v.as_str())).collect();
        reqwest::Url::parse_with_params(
            "https://api.stackexchange.com/2.3/search/advanced",
            &params,
        )
        .map(|u| u.to_string())
        .unwrap_or_else(|_| {
            format!(
                "https://api.stackexchange.com/2.3/search/advanced?site=stackoverflow&q={}",
                q.text
            )
        })
    }
}

#[async_trait]
impl Provider for StackOverflow {
    fn name(&self) -> &'static str {
        "stack overflow"
    }

    fn kind(&self) -> Kind {
        Kind::Code
    }

    fn weight(&self) -> f32 {
        // An accepted Stack Overflow answer is usually the answer to a programming question.
        1.1
    }

    fn caps(&self) -> Caps {
        // `fromdate` is supported; content via `filter=withbody`.
        Caps::new(true, false, true, 15)
    }

    fn min_interval_ms(&self) -> u64 {
        // Quota is 300 anonymous requests per IP per day, which is a *daily* budget rather
        // than a rate: a short floor is fine and the API tells us when it is unhappy
        // (`backoff`/`throttled` in the envelope), which the engine turns into a penalty on
        // this provider's next slot. A 4 s floor instead made every search that followed
        // another search skip this source entirely, which cost more accuracy than it saved.
        1_500
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, 15);
        let url = Self::request_url(q, limit);
        let resp = ctx
            .http
            .get(
                self.name(),
                &url,
                &[("accept", "application/json, */*")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(self.name(), resp.status, &resp.body)?;
        parse_stackoverflow(&resp.body, limit, q.wants_content())
    }
}

fn parse_stackoverflow(
    body: &str,
    max_results: usize,
    with_content: bool,
) -> Result<Vec<RawResult>, ProviderError> {
    let parsed = json_of("stack exchange", body)?;
    if let Some(error_id) = parsed.get("error_id") {
        // The API answers throttling with HTTP 200 and an error envelope. That is a quota
        // answer, not "no questions match", and must never become an empty result list.
        let name = parsed
            .get("error_name")
            .and_then(Value::as_str)
            .unwrap_or("error");
        let message = parsed
            .get("error_message")
            .and_then(Value::as_str)
            .unwrap_or("");
        let throttled = name.eq_ignore_ascii_case("throttled")
            || message.to_ascii_lowercase().contains("too many requests");
        if throttled {
            return Err(ProviderError::RateLimited {
                retry_after: retry_after_from(message),
            });
        }
        return Err(ProviderError::Parse(format!(
            "stack exchange error {} ({name}): {this}",
            error_id.as_u64().unwrap_or(0),
            this = parse::clip(message, 120)
        )));
    }
    let Some(items) = parsed.get("items").and_then(Value::as_array) else {
        return Err(ProviderError::Parse(
            "stack exchange response has no items".into(),
        ));
    };
    let mut out = Vec::new();
    for item in items.iter().take(max_results) {
        let url = str_field(item, "link").unwrap_or_default();
        if !url.starts_with("http") {
            continue;
        }
        let title = str_field(item, "title")
            .map(parse::decode_entities)
            .unwrap_or_default();
        let score = u64_field(item, "score").unwrap_or(0);
        let answers = u64_field(item, "answer_count").unwrap_or(0);
        let answered = item
            .get("is_answered")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let has_accepted = item.get("accepted_answer_id").is_some();
        let answer_state = if has_accepted {
            "accepted answer".to_string()
        } else if answered {
            "answered".to_string()
        } else {
            "unanswered".to_string()
        };
        let tags = item
            .get("tags")
            .and_then(Value::as_array)
            .map(|tags| {
                tags.iter()
                    .filter_map(Value::as_str)
                    .take(4)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let snippet = snippet_of(&[
            format!("score {score}"),
            format!(
                "{answers} {}",
                if answers == 1 { "answer" } else { "answers" }
            ),
            answer_state,
            tags,
        ]);
        let mut result = RawResult::new(
            if title.is_empty() {
                url.to_string()
            } else {
                title
            },
            url,
            snippet,
            out.len(),
        );
        if with_content {
            if let Some(body_html) = str_field(item, "body") {
                let text = parse::text_of(body_html);
                if !text.is_empty() {
                    result.content_status = Some("inline".to_string());
                    result.content = Some(parse::clip(&text, 4_000));
                }
            }
        }
        out.push(result);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// GitHub
// ---------------------------------------------------------------------------------------

/// Name of the optional token environment variable. Anonymous search works; the token raises
/// the limit from 10 search requests/minute to 30 and is required for code search.
const GITHUB_TOKEN_ENV: &str = "NEOSAGE_GITHUB_TOKEN";

/// Which of GitHub's three search indexes answers this query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GitHubMode {
    Repositories,
    Issues,
    Code,
}

/// GitHub — repositories, issues and (with a token) code.
///
/// The index is chosen from the query's shape because the three answer different questions:
/// a pasted URL or `owner/repo` is a repository lookup, "error"/"stack trace" is an issue
/// hunt, and everything else is best answered by the repository search. Code search is only
/// used when a token is configured — anonymously it is a guaranteed 401 and a wasted request.
pub struct GitHub;

impl GitHub {
    fn token() -> Option<String> {
        // The name is declared through `credential_env()`; this is the only environment read
        // an adapter is allowed to make.
        let name = GitHub.credential_env()?;
        std::env::var(name)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    }

    fn mode(q: &ProviderQuery<'_>, has_token: bool) -> GitHubMode {
        if repo_spec(q.text).is_some() {
            return GitHubMode::Repositories;
        }
        let low = q.text.to_ascii_lowercase();
        if issue_shaped(&low) {
            return GitHubMode::Issues;
        }
        if has_token && code_shaped(&low) {
            return GitHubMode::Code;
        }
        // Repositories is the default: it is what a code agent usually means by "find X"
        // and it is the one search that never requires a credential.
        GitHubMode::Repositories
    }

    fn request_url(mode: GitHubMode, q: &ProviderQuery<'_>, limit: usize) -> String {
        let path = match mode {
            GitHubMode::Repositories => "repositories",
            GitHubMode::Issues => "issues",
            GitHubMode::Code => "code",
        };
        let query = match repo_spec(q.text) {
            Some(spec) => spec,
            None => q.text.to_string(),
        };
        let params = [
            ("q", query.as_str()),
            ("per_page", &limit.min(50).to_string()),
        ];
        let base = format!("https://api.github.com/search/{path}");
        reqwest::Url::parse_with_params(&base, &params)
            .map(|u| u.to_string())
            .unwrap_or_else(|_| format!("{base}?q={}", q.text))
    }
}

#[async_trait]
impl Provider for GitHub {
    fn name(&self) -> &'static str {
        "github"
    }

    fn kind(&self) -> Kind {
        Kind::Code
    }

    fn weight(&self) -> f32 {
        1.05
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 20)
    }

    fn min_interval_ms(&self) -> u64 {
        // The search API allows 10 unauthenticated requests per minute per IP. The floor is
        // deliberately *below* that limit: exhausting it produces a 403 whose body says
        // "rate limit", which the http client maps to `RateLimited{retry_after}` and the
        // engine turns into a penalty on this provider's next slot. Reacting to the API's own
        // answer is both faster (a search that just used GitHub is not blocked for 6 s) and
        // more accurate than guessing a conservative floor and self-throttling forever.
        2_000
    }

    fn credential_env(&self) -> Option<&'static str> {
        // Optional, not required: anonymous search works at a lower limit.
        Some(GITHUB_TOKEN_ENV)
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, 20);
        let token = Self::token();
        let mode = Self::mode(q, token.is_some());
        let url = Self::request_url(mode, q, limit);
        let bearer = token.map(|token| format!("Bearer {token}"));
        let mut headers: Vec<(&str, &str)> = vec![
            ("accept", "application/vnd.github+json"),
            ("x-github-api-version", "2022-11-28"),
        ];
        if let Some(bearer) = &bearer {
            headers.push(("authorization", bearer.as_str()));
        }
        let resp = ctx
            .http
            .get(
                self.name(),
                &url,
                &headers,
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(self.name(), resp.status, &resp.body)?;
        parse_github(&resp.body, mode, limit, q.wants_content())
    }
}

/// A pasted GitHub URL or a bare `owner/repo`, reduced to `owner/repo`.
fn repo_spec(text: &str) -> Option<String> {
    let trimmed = text.trim().trim_end_matches('/');
    let rest = match trimmed.to_ascii_lowercase().find("github.com/") {
        Some(position) => &trimmed[position + "github.com/".len()..],
        None => {
            // A bare `owner/repo` only when it is the whole query: `foo/bar baz` is a search.
            if trimmed.split_whitespace().count() != 1 || trimmed.matches('/').count() != 1 {
                return None;
            }
            trimmed
        }
    };
    let mut segments = rest.split('/');
    let owner = segments.next()?.trim();
    let repo = segments
        .next()?
        .split(['?', '#'])
        .next()?
        .trim()
        .trim_end_matches(".git");
    if valid_repo_segment(owner) && valid_repo_segment(repo) {
        Some(format!("{owner}/{repo}"))
    } else {
        None
    }
}

fn valid_repo_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= 100
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && segment != "."
        && segment != ".."
}

fn issue_shaped(low: &str) -> bool {
    [
        "error",
        "exception",
        "stack trace",
        "traceback",
        "panic",
        "segfault",
        "backtrace",
        "bug report",
    ]
    .iter()
    .any(|needle| low.contains(needle))
}

fn code_shaped(low: &str) -> bool {
    [
        "language:",
        "in:file",
        "fn ",
        "def ",
        "impl ",
        "```",
        ">>=",
        "::<",
    ]
    .iter()
    .any(|needle| low.contains(needle))
}

fn parse_github(
    body: &str,
    mode: GitHubMode,
    max_results: usize,
    with_content: bool,
) -> Result<Vec<RawResult>, ProviderError> {
    let parsed = json_of("github", body)?;
    // GitHub's own errors carry a message and no items; if HTTP status were ever lost, this
    // still refuses to report them as an empty result set.
    if parsed.get("items").is_none() {
        if parsed.get("total_count").and_then(Value::as_u64) == Some(0) {
            return Ok(Vec::new());
        }
        if let Some(message) = parsed.get("message").and_then(Value::as_str) {
            return Err(ProviderError::Parse(format!(
                "github error: {}",
                parse::clip(message, 120)
            )));
        }
        return Ok(Vec::new());
    }
    let items = parsed
        .get("items")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut out = Vec::new();
    for item in items.iter().take(max_results) {
        match mode {
            GitHubMode::Repositories => {
                let url = str_field(item, "html_url").unwrap_or_default();
                if !url.starts_with("https://github.com/") {
                    continue;
                }
                let title = str_field(item, "full_name").unwrap_or(url).to_string();
                let mut parts: Vec<String> = Vec::new();
                if let Some(stars) = u64_field(item, "stargazers_count") {
                    parts.push(format!("{} stars", human_count(stars)));
                }
                if let Some(language) = str_field(item, "language").filter(|l| !l.is_empty()) {
                    parts.push(language.to_string());
                }
                if item.get("archived").and_then(Value::as_bool) == Some(true) {
                    parts.push("archived".to_string());
                }
                if let Some(forks) = u64_field(item, "forks_count").filter(|f| *f > 0) {
                    parts.push(format!("{} forks", human_count(forks)));
                }
                parts.push(description_of(item));
                out.push(RawResult::new(title, url, snippet_of(&parts), out.len()));
            }
            GitHubMode::Issues => {
                let url = str_field(item, "html_url").unwrap_or_default();
                if !url.starts_with("https://github.com/") {
                    continue;
                }
                let title = str_field(item, "title").unwrap_or(url).to_string();
                let kind = if item.get("pull_request").is_some() {
                    "pull request"
                } else {
                    "issue"
                };
                let state = str_field(item, "state").unwrap_or("unknown");
                let comments = u64_field(item, "comments").unwrap_or(0);
                let repo = str_field(item, "repository_url")
                    .and_then(|url| url.rsplit_once("/repos/"))
                    .map(|(_, repo)| repo.to_string())
                    .unwrap_or_default();
                let mut parts = vec![
                    format!("{kind} {state}"),
                    format!(
                        "{comments} {}",
                        if comments == 1 { "comment" } else { "comments" }
                    ),
                    repo,
                ];
                // The issue body is the closest thing to "content" GitHub search offers;
                // only spend the tokens on it when the engine asked for content.
                if with_content {
                    if let Some(body_text) = str_field(item, "body") {
                        if !body_text.is_empty() {
                            parts.push(parse::clip(body_text, 240));
                        }
                    }
                }
                let mut result = RawResult::new(title, url, snippet_of(&parts), out.len());
                if with_content {
                    if let Some(body_text) = str_field(item, "body") {
                        if !body_text.is_empty() {
                            result.content_status = Some("inline".to_string());
                            result.content = Some(parse::clip(body_text, 4_000));
                        }
                    }
                }
                out.push(result);
            }
            GitHubMode::Code => {
                let url = str_field(item, "html_url").unwrap_or_default();
                if !url.starts_with("https://github.com/") {
                    continue;
                }
                let repo = item
                    .get("repository")
                    .and_then(|repo| str_field(repo, "full_name"))
                    .unwrap_or_default();
                let path = str_field(item, "path").unwrap_or_default();
                let title = if repo.is_empty() {
                    path.to_string()
                } else if path.is_empty() {
                    repo.to_string()
                } else {
                    format!("{repo}/{path}")
                };
                let snippet = snippet_of(&[path.to_string(), repo.to_string()]);
                out.push(RawResult::new(title, url, snippet, out.len()));
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// docs.rs
// ---------------------------------------------------------------------------------------

/// docs.rs — the Rust documentation index. HTML, but a very regular list of release links.
pub struct DocsRs;

impl DocsRs {
    fn request_url(q: &ProviderQuery<'_>) -> String {
        reqwest::Url::parse_with_params(
            "https://docs.rs/releases/search",
            &[("query", q.text), ("sort", "relevance")],
        )
        .map(|u| u.to_string())
        .unwrap_or_else(|_| "https://docs.rs/releases/search".to_string())
    }
}

#[async_trait]
impl Provider for DocsRs {
    fn name(&self) -> &'static str {
        "docs.rs"
    }

    fn kind(&self) -> Kind {
        Kind::Code
    }

    fn weight(&self) -> f32 {
        // The canonical host for a crate's rendered documentation.
        1.05
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        1_000
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, 10);
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q),
                &[(
                    "accept",
                    "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                )],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(self.name(), resp.status, &resp.body)?;
        parse_docsrs(&resp.body, limit)
    }
}

fn parse_docsrs(html: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let mut out = Vec::new();
    // Each hit is `<li><a href="/<crate>/latest/<crate>/" class="release">…`. The generic nav
    // links on the page are `<a class="…" href=…>`, so they never match this shape.
    for block in parse::blocks(html, "<li><a href=\"/", "</li>") {
        if out.len() >= max_results {
            break;
        }
        let Some(quote) = block.find('"') else {
            continue;
        };
        let href = &block[..quote];
        let tail = &block[quote..];
        if !href.contains("/latest/") || !tail.contains("class=\"release\"") {
            continue;
        }
        let name_version = tail
            .find("name\">")
            .and_then(|start| {
                let rest = &tail[start + "name\">".len()..];
                rest.find("</div>").map(|end| &rest[..end])
            })
            .map(parse::text_of)
            .unwrap_or_default();
        if name_version.is_empty() {
            continue;
        }
        let (name, version) = match name_version.rsplit_once('-') {
            Some((name, version)) => (name.to_string(), version.to_string()),
            None => (name_version.clone(), String::new()),
        };
        let description = tail
            .find("description\"")
            .and_then(|start| {
                let rest = &tail[start..];
                rest.find("title=\"").and_then(|title| {
                    let rest = &rest[title + "title=\"".len()..];
                    rest.find('"').map(|end| &rest[..end])
                })
            })
            .map(parse::text_of)
            .unwrap_or_default();
        let released = tail
            .find("date\" title=\"")
            .and_then(|start| {
                let rest = &tail[start + "date\" title=\"".len()..];
                rest.find('"').map(|end| &rest[..end])
            })
            .map(|iso| {
                // "2026-09-29T09:00:00Z" -> "2026-09-29"; the time of day is noise.
                iso.split('T').next().unwrap_or(iso).to_string()
            })
            .unwrap_or_default();
        let mut parts = Vec::new();
        if !version.is_empty() {
            parts.push(format!("v{version}"));
        }
        if !description.is_empty() {
            parts.push(description);
        }
        if !released.is_empty() {
            parts.push(format!("released {released}"));
        }
        out.push(RawResult::new(
            name,
            format!("https://docs.rs/{href}"),
            snippet_of(&parts),
            out.len(),
        ));
    }
    if out.is_empty() {
        // "No results found for '…'" is a genuine empty answer; anything else is a page we
        // no longer understand, and that is a parse error rather than a confident nothing.
        if html.to_ascii_lowercase().contains("no results found") {
            return Ok(Vec::new());
        }
        return Err(ProviderError::Parse(
            "docs.rs search returned no release entries".into(),
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// crates.io
// ---------------------------------------------------------------------------------------

/// crates.io — the Rust package registry.
///
/// The API asks clients to identify themselves; a browser user agent is treated as a
/// scraper. So this adapter overrides the shared header with a descriptive one, which is
/// what the documented policy asks for and what keeps the endpoint from answering 403.
pub struct CratesIo;

impl CratesIo {
    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        reqwest::Url::parse_with_params(
            "https://crates.io/api/v1/crates",
            &[("q", q.text), ("per_page", &limit.to_string())],
        )
        .map(|u| u.to_string())
        .unwrap_or_else(|_| format!("https://crates.io/api/v1/crates?q={}", q.text))
    }
}

#[async_trait]
impl Provider for CratesIo {
    fn name(&self) -> &'static str {
        "crates.io"
    }

    fn kind(&self) -> Kind {
        Kind::Code
    }

    fn weight(&self) -> f32 {
        1.05
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        // Documented as 1 request/second for the API.
        1_000
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, 10);
        let agent = format!(
            "neosage/{} (metasearch engine; provider adapter)",
            env!("CARGO_PKG_VERSION")
        );
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q, limit),
                &[
                    ("accept", "application/json"),
                    // Overrides the rotated browser UA from `http`: this endpoint's policy
                    // is about identifying the client, not about looking like a person.
                    ("user-agent", agent.as_str()),
                ],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(self.name(), resp.status, &resp.body)?;
        parse_cratesio(&resp.body, limit)
    }
}

fn parse_cratesio(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed = json_of("crates.io", body)?;
    let Some(crates) = parsed.get("crates").and_then(Value::as_array) else {
        return Err(ProviderError::Parse(
            "crates.io response has no crates array".into(),
        ));
    };
    let mut out = Vec::new();
    for item in crates.iter().take(max_results) {
        let Some(name) = str_field(item, "name") else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let version = str_field(item, "max_version")
            .or_else(|| str_field(item, "newest_version"))
            .or_else(|| str_field(item, "default_version"))
            .unwrap_or_default();
        let mut parts = Vec::new();
        if !version.is_empty() {
            parts.push(format!("v{version}"));
        }
        if let Some(downloads) = u64_field(item, "downloads") {
            parts.push(format!("{} downloads", human_count(downloads)));
        }
        if let Some(recent) = u64_field(item, "recent_downloads") {
            parts.push(format!("{} recent", human_count(recent)));
        }
        if item.get("yanked").and_then(Value::as_bool) == Some(true) {
            parts.push("yanked".to_string());
        }
        parts.push(description_of(item));
        out.push(RawResult::new(
            name.to_string(),
            format!("https://crates.io/crates/{name}"),
            snippet_of(&parts),
            out.len(),
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// npm
// ---------------------------------------------------------------------------------------

/// npm — the JavaScript package registry search.
pub struct Npm;

impl Npm {
    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        reqwest::Url::parse_with_params(
            "https://registry.npmjs.org/-/v1/search",
            &[("text", q.text), ("size", &limit.to_string())],
        )
        .map(|u| u.to_string())
        .unwrap_or_else(|_| "https://registry.npmjs.org/-/v1/search".to_string())
    }
}

#[async_trait]
impl Provider for Npm {
    fn name(&self) -> &'static str {
        "npm"
    }

    fn kind(&self) -> Kind {
        Kind::Code
    }

    fn weight(&self) -> f32 {
        1.0
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        1_000
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, 10);
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q, limit),
                &[("accept", "application/json")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(self.name(), resp.status, &resp.body)?;
        parse_npm(&resp.body, limit)
    }
}

fn parse_npm(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed = json_of("npm", body)?;
    let Some(objects) = parsed.get("objects").and_then(Value::as_array) else {
        return Err(ProviderError::Parse(
            "npm response has no objects array".into(),
        ));
    };
    let mut out = Vec::new();
    for item in objects.iter().take(max_results) {
        let package = item.get("package").unwrap_or(&Value::Null);
        let Some(name) = str_field(package, "name") else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let version = str_field(package, "version").unwrap_or_default();
        let mut parts = Vec::new();
        if !version.is_empty() {
            parts.push(format!("v{version}"));
        }
        if let Some(monthly) = item
            .get("downloads")
            .and_then(|downloads| u64_field(downloads, "monthly"))
        {
            parts.push(format!("{}/mo downloads", human_count(monthly)));
        }
        parts.push(
            package
                .get("description")
                .and_then(Value::as_str)
                .map(|s| parse::clip(s, 160))
                .unwrap_or_default(),
        );
        let url = package
            .get("links")
            .and_then(|links| str_field(links, "npm"))
            .filter(|url| url.starts_with("http"))
            .map(str::to_string)
            .unwrap_or_else(|| format!("https://www.npmjs.com/package/{name}"));
        let mut result = RawResult::new(name.to_string(), url, snippet_of(&parts), out.len());
        if let Some(score) = item
            .get("score")
            .and_then(|score| score.get("final"))
            .and_then(Value::as_f64)
        {
            result = result.with_score(score);
        }
        out.push(result);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// PyPI
// ---------------------------------------------------------------------------------------

/// PyPI — exact project lookup, because there is no search API.
///
/// A phrase is not a package name: for anything that is not a single identifier this adapter
/// returns `Ok(vec![])` without a request, which is honest ("no such package name") rather
/// than a guess based on the first word.
pub struct PyPi;

impl PyPi {
    fn project_name(text: &str) -> Option<String> {
        let text = text.trim();
        if text.is_empty() || text.len() > 120 {
            return None;
        }
        let lower = text.to_ascii_lowercase();
        // Explicit forms: the query says it is about a package, so a token IS the name.
        let explicit = [
            "pip install ",
            "pip3 install ",
            "pypi package ",
            "pypi:",
            "pypi ",
        ]
        .iter()
        .find_map(|prefix| lower.strip_prefix(prefix).map(|_| prefix.len()));
        let candidate = match explicit {
            Some(offset) => text.get(offset..)?.split_whitespace().next()?.to_string(),
            None => {
                if text.split_whitespace().count() != 1 {
                    return None;
                }
                text.to_string()
            }
        };
        let candidate = candidate
            .trim_matches(|c: char| c == ',' || c == ';' || c == ':' || c == '`')
            .to_string();
        if valid_pypi_name(&candidate) {
            Some(candidate)
        } else {
            None
        }
    }

    fn request_url(name: &str) -> String {
        // The name is constrained to ASCII alphanumerics, '-' '_' and '.', so it is safe to
        // place in a path without percent-encoding.
        format!("https://pypi.org/pypi/{name}/json")
    }
}

fn valid_pypi_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 100
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && name.chars().any(|c| c.is_ascii_alphabetic())
}

#[async_trait]
impl Provider for PyPi {
    fn name(&self) -> &'static str {
        "pypi"
    }

    fn kind(&self) -> Kind {
        Kind::Code
    }

    fn weight(&self) -> f32 {
        // Exact-match only, but a low weight because a single-word query is often not about
        // a Python package at all.
        0.95
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 5)
    }

    fn min_interval_ms(&self) -> u64 {
        1_000
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let Some(name) = Self::project_name(q.text) else {
            // Not a package name — nothing to ask, and no failure to report.
            return Ok(Vec::new());
        };
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(&name),
                &[("accept", "application/json")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        if resp.status == 404 {
            // No such project: genuinely nothing, not a block.
            return Ok(Vec::new());
        }
        classify(self.name(), resp.status, &resp.body)?;
        parse_pypi(&resp.body, q.max_results.clamp(1, 5))
    }
}

fn parse_pypi(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed = json_of("pypi", body)?;
    let Some(info) = parsed.get("info").filter(|info| info.is_object()) else {
        return Err(ProviderError::Parse("pypi response has no info".into()));
    };
    let name = str_field(info, "name").unwrap_or_default();
    if name.is_empty() || max_results == 0 {
        return Ok(Vec::new());
    }
    let version = str_field(info, "version").unwrap_or_default();
    let mut parts = Vec::new();
    if !version.is_empty() {
        parts.push(format!("v{version}"));
    }
    parts.push(
        info.get("summary")
            .and_then(Value::as_str)
            .map(|s| parse::clip(s, 180))
            .unwrap_or_default(),
    );
    if let Some(python) = str_field(info, "requires_python").filter(|p| !p.is_empty()) {
        parts.push(format!("requires python {python}"));
    }
    if info.get("yanked").and_then(Value::as_bool) == Some(true) {
        parts.push("yanked".to_string());
    }
    Ok(vec![RawResult::new(
        name.to_string(),
        format!("https://pypi.org/project/{name}/"),
        snippet_of(&parts),
        0,
    )])
}

// ---------------------------------------------------------------------------------------
// Packagist
// ---------------------------------------------------------------------------------------

/// Packagist — the PHP package registry.
pub struct Packagist;

impl Packagist {
    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        reqwest::Url::parse_with_params(
            "https://packagist.org/search.json",
            &[("q", q.text), ("per_page", &limit.to_string())],
        )
        .map(|u| u.to_string())
        .unwrap_or_else(|_| format!("https://packagist.org/search.json?q={}", q.text))
    }
}

#[async_trait]
impl Provider for Packagist {
    fn name(&self) -> &'static str {
        "packagist"
    }

    fn kind(&self) -> Kind {
        Kind::Code
    }

    fn weight(&self) -> f32 {
        0.95
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        1_000
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, 10);
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q, limit),
                &[("accept", "application/json")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(self.name(), resp.status, &resp.body)?;
        parse_packagist(&resp.body, limit)
    }
}

fn parse_packagist(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed = json_of("packagist", body)?;
    let Some(results) = parsed.get("results").and_then(Value::as_array) else {
        return Err(ProviderError::Parse(
            "packagist response has no results array".into(),
        ));
    };
    let mut out = Vec::new();
    for item in results.iter().take(max_results) {
        let Some(name) = str_field(item, "name") else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let url = str_field(item, "url")
            .filter(|url| url.starts_with("http"))
            .map(str::to_string)
            .unwrap_or_else(|| format!("https://packagist.org/packages/{name}"));
        let mut parts = Vec::new();
        if item.get("abandoned").and_then(Value::as_bool) == Some(true) {
            parts.push("abandoned".to_string());
        }
        if let Some(downloads) = u64_field(item, "downloads") {
            parts.push(format!("{} downloads", human_count(downloads)));
        }
        if let Some(favers) = u64_field(item, "favers") {
            parts.push(format!("{} favers", human_count(favers)));
        }
        parts.push(description_of(item));
        out.push(RawResult::new(
            name.to_string(),
            url,
            snippet_of(&parts),
            out.len(),
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Repology
// ---------------------------------------------------------------------------------------

/// Repology — which distributions package a project, and at which version.
///
/// The API answers with one object keyed by project name, each value the list of packages
/// across distributions. One project is one result; the snippet summarises the newest
/// version and how widely it is packaged.
pub struct Repology;

impl Repology {
    fn request_url(q: &ProviderQuery<'_>) -> String {
        reqwest::Url::parse_with_params(
            "https://repology.org/api/v1/projects/",
            &[("search", q.text)],
        )
        .map(|u| u.to_string())
        .unwrap_or_else(|_| "https://repology.org/api/v1/projects/".to_string())
    }
}

#[async_trait]
impl Provider for Repology {
    fn name(&self) -> &'static str {
        "repology"
    }

    fn kind(&self) -> Kind {
        Kind::Code
    }

    fn weight(&self) -> f32 {
        0.9
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        // A small volunteer-run service; the response is also large (hundreds of KB).
        1_500
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, 10);
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q),
                &[("accept", "application/json")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(self.name(), resp.status, &resp.body)?;
        parse_repology(&resp.body, limit)
    }
}

fn parse_repology(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed = json_of("repology", body)?;
    let Some(projects) = parsed.as_object() else {
        return Err(ProviderError::Parse(
            "repology response is not an object".into(),
        ));
    };
    let mut out = Vec::new();
    // serde_json's map is sorted by key, which would silently re-sort Repology's own
    // relevance order. Recover the document order from the body, then fall back to the map
    // for anything the scan missed (an escaped key, a nested oddity).
    let ordered = top_level_object_keys(body);
    let mut emitted: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for project in &ordered {
        if out.len() >= max_results {
            break;
        }
        let Some(packages) = projects.get(project.as_str()).and_then(Value::as_array) else {
            continue;
        };
        emitted.insert(project.as_str());
        if let Some(result) = repology_result(project, packages, out.len()) {
            out.push(result);
        }
    }
    for (project, packages) in projects {
        if out.len() >= max_results {
            break;
        }
        if emitted.contains(project.as_str()) {
            continue;
        }
        if let Some(packages) = packages.as_array() {
            if let Some(result) = repology_result(project, packages, out.len()) {
                out.push(result);
            }
        }
    }
    Ok(out)
}

fn repology_result(project: &str, packages: &[Value], rank: usize) -> Option<RawResult> {
    if packages.is_empty() {
        return None;
    }
    let version = packages
        .iter()
        .find_map(|package| str_field(package, "version").filter(|v| !v.is_empty()))
        .unwrap_or_default();
    let summary = packages
        .iter()
        .find_map(|package| str_field(package, "summary").filter(|s| !s.is_empty()))
        .unwrap_or_default();
    let mut parts = Vec::new();
    if !version.is_empty() {
        parts.push(format!("version {version}"));
    }
    parts.push(format!("in {} repositories", packages.len()));
    if !summary.is_empty() {
        parts.push(parse::clip(summary, 160));
    }
    Some(RawResult::new(
        project.to_string(),
        format!("https://repology.org/project/{project}/versions"),
        snippet_of(&parts),
        rank,
    ))
}

/// Keys of the top-level object of a JSON body, in document order.
///
/// Bounded and iterative: it only tracks string/escape state and bracket depth, so a
/// malformed body degrades to a shorter key list rather than a panic. Values are not touched —
/// this is only used to restore the order the provider chose, never to parse them.
fn top_level_object_keys(json: &str) -> Vec<String> {
    const MAX_KEYS: usize = 5_000;
    let mut keys = Vec::new();
    let mut depth: i32 = 0;
    let mut in_string = false;
    let mut escaped = false;
    let mut string_start = 0usize;
    let mut pending: Option<&str> = None;
    for (index, ch) in json.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
                if depth == 1 {
                    pending = Some(&json[string_start..index]);
                }
            }
            continue;
        }
        match ch {
            '"' => {
                in_string = true;
                string_start = index + 1;
            }
            '{' | '[' => depth += 1,
            '}' | ']' => depth -= 1,
            ':' => {
                if depth == 1 {
                    if let Some(key) = pending.take() {
                        keys.push(key.to_string());
                        if keys.len() >= MAX_KEYS {
                            return keys;
                        }
                    }
                }
                pending = None;
            }
            ',' => pending = None,
            _ => {}
        }
    }
    keys
}

#[cfg(all(test, feature = "provider-fixtures"))]
mod tests {
    use super::*;

    const SO: &str = include_str!("fixtures/stackoverflow_search.json");
    const SO_EMPTY: &str = include_str!("fixtures/stackoverflow_empty.json");
    const SO_THROTTLED: &str = include_str!("fixtures/stackoverflow_throttled.json");
    const GH_REPOS: &str = include_str!("fixtures/github_repositories.json");
    const GH_ISSUES: &str = include_str!("fixtures/github_issues.json");
    const GH_EMPTY: &str = include_str!("fixtures/github_empty.json");
    const GH_RATE_LIMITED: &str = include_str!("fixtures/github_rate_limited.json");
    const DOCSRS: &str = include_str!("fixtures/docsrs_search.html");
    const DOCSRS_EMPTY: &str = include_str!("fixtures/docsrs_empty.html");
    const CRATES: &str = include_str!("fixtures/cratesio_search.json");
    const CRATES_EMPTY: &str = include_str!("fixtures/cratesio_empty.json");
    const NPM: &str = include_str!("fixtures/npm_search.json");
    const NPM_EMPTY: &str = include_str!("fixtures/npm_empty.json");
    const PACKAGIST: &str = include_str!("fixtures/packagist_search.json");
    const PACKAGIST_EMPTY: &str = include_str!("fixtures/packagist_empty.json");
    const REPOLOGY: &str = include_str!("fixtures/repology_projects.json");
    const REPOLOGY_EMPTY: &str = include_str!("fixtures/repology_empty.json");
    const PYPI: &str = include_str!("fixtures/pypi_project.json");

    fn query<'a>(text: &'a str, max_results: usize) -> ProviderQuery<'a> {
        ProviderQuery {
            text,
            freshness: None,
            include_domains: None,
            max_results,
            include_content: false,
            content_chars: 0,
        }
    }

    #[test]
    fn catalog_has_every_code_provider_and_stable_names() {
        let names: Vec<&str> = catalog().iter().map(|p| p.name()).collect();
        assert_eq!(
            names,
            vec![
                "stack overflow",
                "github",
                "docs.rs",
                "crates.io",
                "npm",
                "pypi",
                "packagist",
                "repology",
            ]
        );
        for p in catalog() {
            assert_eq!(p.kind(), Kind::Code, "{}", p.name());
            assert!(p.caps().max_results > 0, "{}", p.name());
        }
    }

    // -- Stack Overflow ----------------------------------------------------------------

    #[test]
    fn stackoverflow_snippet_carries_score_answers_and_tags() {
        let out = parse_stackoverflow(SO, 10, false).expect("parse");
        assert_eq!(out.len(), 5);
        assert_eq!(
            out[0].url,
            "https://stackoverflow.com/questions/76077831/how-do-rust-async-runtimes-e-g-tokio-handle-channels"
        );
        assert_eq!(
            out[0].title,
            "How do Rust async runtimes (e.g. tokio) handle channels?"
        );
        assert!(out[0].snippet.contains("score 1"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("1 answer"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("answered"), "{}", out[0].snippet);
        assert!(
            out[0].snippet.contains("asynchronous"),
            "{}",
            out[0].snippet
        );
        // The second hit has an accepted answer; that distinction must survive.
        assert!(
            out[1].snippet.contains("accepted answer"),
            "{}",
            out[1].snippet
        );
        // The third hit has no answers at all.
        assert!(out[2].snippet.contains("unanswered"), "{}", out[2].snippet);
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://stackoverflow.com/questions/"));
            assert!(!r.snippet.contains('<'));
        }
    }

    #[test]
    fn stackoverflow_keeps_the_apis_order() {
        let out = parse_stackoverflow(SO, 10, false).expect("parse");
        // The captured fixture's first two items are the ones the API ranked first, not the
        // highest-voted; the adapter must not sort by score.
        assert_eq!(
            out[0].title,
            "How do Rust async runtimes (e.g. tokio) handle channels?"
        );
        assert_eq!(
            out[1].title,
            "How to use lazy_static with async/await initializer?"
        );
        let out = parse_stackoverflow(SO, 2, false).expect("parse");
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn stackoverflow_empty_and_throttled_are_different() {
        assert!(parse_stackoverflow(SO_EMPTY, 10, false)
            .expect("empty is ok")
            .is_empty());
        let err = parse_stackoverflow(SO_THROTTLED, 10, false).expect_err("throttle is an error");
        assert!(matches!(err, ProviderError::RateLimited { .. }), "{err}");
        // The API's own backoff hint is used as the retry advice.
        assert!(
            matches!(
                err,
                ProviderError::RateLimited {
                    retry_after: Some(5)
                }
            ),
            "{err}"
        );
        assert!(err.trips_breaker());
    }

    #[test]
    fn stackoverflow_content_is_only_fetched_when_asked() {
        // The captured fixture has no `body` field (default filter), so content stays None
        // even when requested — the adapter must not invent it.
        let out = parse_stackoverflow(SO, 2, true).expect("parse");
        assert!(out.iter().all(|r| r.content.is_none()));
    }

    #[test]
    fn stackoverflow_request_url_honours_freshness_and_pagesize() {
        let mut q = query("rust async", 7);
        q.freshness = Some("week");
        let url = StackOverflow::request_url(&q, 7);
        assert!(url.starts_with("https://api.stackexchange.com/2.3/search/advanced?"));
        assert!(url.contains("site=stackoverflow"));
        assert!(url.contains("pagesize=7"));
        assert!(url.contains("sort=relevance"));
        assert!(url.contains("fromdate="));
        assert!(!url.contains("filter="));
        let mut q = query("rust async", 7);
        q.include_content = true;
        q.content_chars = 2_000;
        assert!(StackOverflow::request_url(&q, 7).contains("filter=withbody"));
    }

    // -- GitHub -------------------------------------------------------------------------

    #[test]
    fn github_repositories_carry_stars_language_and_description() {
        let out = parse_github(GH_REPOS, GitHubMode::Repositories, 10, false).expect("parse");
        assert!(!out.is_empty());
        assert_eq!(out[0].title, "tokio-rs/tokio");
        assert_eq!(out[0].url, "https://github.com/tokio-rs/tokio");
        assert!(out[0].snippet.contains("stars"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("Rust"), "{}", out[0].snippet);
        assert!(!out[0].snippet.contains('<'));
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://github.com/"));
        }
    }

    #[test]
    fn github_issues_carry_state_comments_and_repo() {
        let out = parse_github(GH_ISSUES, GitHubMode::Issues, 10, false).expect("parse");
        assert!(!out.is_empty());
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://github.com/"));
            assert!(
                r.snippet.contains("issue") || r.snippet.contains("pull request"),
                "{}",
                r.snippet
            );
            assert!(r.snippet.contains("comment"), "{}", r.snippet);
        }
        assert!(out.iter().any(|r| r.snippet.contains("pull request")));
    }

    #[test]
    fn github_empty_results_are_empty() {
        let out = parse_github(GH_EMPTY, GitHubMode::Repositories, 10, false).expect("parse");
        assert!(out.is_empty());
    }

    #[test]
    fn github_rate_limit_403_is_rate_limited_not_blocked() {
        // GitHub answers the anonymous search quota with 403 + this body. Treating it as a
        // block would tell an operator "GitHub refuses us", when the fix is a token or a wait.
        let err = classify("github", 403, GH_RATE_LIMITED).expect_err("403 is an error");
        assert!(matches!(err, ProviderError::RateLimited { .. }), "{err}");
        assert!(err.reason().contains("rate limited"), "{}", err.reason());
        // A non-quota 403 stays a block.
        let err = classify("github", 403, "You have been blocked").expect_err("403 is an error");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err}");
        // 429 and 503 from the shared client are rate limits too.
        assert!(matches!(
            classify("github", 429, ""),
            Err(ProviderError::RateLimited { .. })
        ));
        assert!(matches!(
            classify("github", 503, ""),
            Err(ProviderError::RateLimited { .. })
        ));
    }

    #[test]
    fn github_query_shape_picks_the_right_index() {
        let mut q = query("https://github.com/tokio-rs/tokio", 5);
        assert_eq!(GitHub::mode(&q, false), GitHubMode::Repositories);
        q.text = "tokio-rs/tokio";
        assert_eq!(GitHub::mode(&q, false), GitHubMode::Repositories);
        q.text = "rust panic stack trace";
        assert_eq!(GitHub::mode(&q, false), GitHubMode::Issues);
        q.text = "error E0308 mismatched types";
        assert_eq!(GitHub::mode(&q, true), GitHubMode::Issues);
        q.text = "tokio select macro";
        assert_eq!(GitHub::mode(&q, false), GitHubMode::Repositories);
        // Code search is token-only: anonymously it is a guaranteed 401.
        q.text = "fn main language:rust";
        assert_eq!(GitHub::mode(&q, false), GitHubMode::Repositories);
        assert_eq!(GitHub::mode(&q, true), GitHubMode::Code);
    }

    #[test]
    fn github_repo_spec_accepts_urls_and_bare_pairs_only() {
        assert_eq!(
            repo_spec("https://github.com/tokio-rs/tokio"),
            Some("tokio-rs/tokio".to_string())
        );
        assert_eq!(
            repo_spec("https://github.com/tokio-rs/tokio/tree/master/tokio"),
            Some("tokio-rs/tokio".to_string())
        );
        assert_eq!(
            repo_spec("https://github.com/tokio-rs/tokio.git"),
            Some("tokio-rs/tokio".to_string())
        );
        assert_eq!(
            repo_spec("tokio-rs/tokio"),
            Some("tokio-rs/tokio".to_string())
        );
        // A search phrase is not a repository.
        assert_eq!(repo_spec("rust async runtime"), None);
        assert_eq!(repo_spec("why does serde/json fail"), None);
        assert_eq!(repo_spec("https://example.com/foo/bar"), None);
    }

    #[test]
    fn github_repo_url_is_the_search_term_for_a_repository_lookup() {
        let q = query("https://github.com/tokio-rs/tokio", 5);
        let url = GitHub::request_url(GitHubMode::Repositories, &q, 5);
        assert!(url.starts_with("https://api.github.com/search/repositories?"));
        assert!(url.contains("q=tokio-rs%2Ftokio"), "{url}");
        assert!(url.contains("per_page=5"));
    }

    // -- docs.rs ------------------------------------------------------------------------

    #[test]
    fn docsrs_parses_release_links() {
        let out = parse_docsrs(DOCSRS, 10).expect("parse");
        assert!(out.len() >= 5, "got {}", out.len());
        assert_eq!(out[0].title, "serde");
        assert_eq!(out[0].url, "https://docs.rs/serde/latest/serde/");
        assert!(
            out[0].snippet.contains("serialization"),
            "{}",
            out[0].snippet
        );
        assert!(out[0].snippet.contains("2026-09-29"), "{}", out[0].snippet);
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://docs.rs/"));
            assert!(!r.snippet.contains('<'));
        }
        // Hyphenated crate names keep their whole name (the version is the last segment).
        assert!(out.iter().any(|r| r.title == "serde-saphyr"));
    }

    #[test]
    fn docsrs_honours_max_results() {
        let out = parse_docsrs(DOCSRS, 3).expect("parse");
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn docsrs_empty_results_are_empty_but_a_changed_page_is_an_error() {
        assert!(parse_docsrs(DOCSRS_EMPTY, 10).expect("empty").is_empty());
        let err = parse_docsrs("<html><body>something else</body></html>", 10)
            .expect_err("markup change must not look like no results");
        assert!(matches!(err, ProviderError::Parse(_)), "{err}");
    }

    // -- crates.io ----------------------------------------------------------------------

    #[test]
    fn cratesio_reports_version_downloads_and_description() {
        let out = parse_cratesio(CRATES, 10).expect("parse");
        assert_eq!(out.len(), 5);
        assert_eq!(out[0].title, "serde");
        assert_eq!(out[0].url, "https://crates.io/crates/serde");
        assert!(out[0].snippet.contains("v1.0.229"), "{}", out[0].snippet);
        assert!(
            out[0].snippet.contains("1.77B downloads"),
            "{}",
            out[0].snippet
        );
        assert!(
            out[0].snippet.contains("serialization/deserialization"),
            "{}",
            out[0].snippet
        );
        // The registry's own order is preserved: serde-saphyr is second in the response.
        assert_eq!(out[1].title, "serde-saphyr");
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://crates.io/crates/"));
        }
    }

    #[test]
    fn cratesio_empty_results_are_empty() {
        assert!(parse_cratesio(CRATES_EMPTY, 10).expect("empty").is_empty());
    }

    #[test]
    fn cratesio_403_and_429_are_reported_with_the_body() {
        let err =
            classify("crates.io", 403, "We are unable to process your request.").expect_err("403");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err}");
        assert!(
            err.reason().contains("unable to process"),
            "{}",
            err.reason()
        );
        let err = classify("crates.io", 429, "slow down").expect_err("429");
        assert!(matches!(err, ProviderError::RateLimited { .. }), "{err}");
        // A malformed body is a parse error, never a panic and never an empty list.
        assert!(matches!(
            parse_cratesio("<html>not json</html>", 5),
            Err(ProviderError::Parse(_))
        ));
    }

    #[test]
    fn cratesio_request_url_asks_for_a_bounded_page() {
        let q = query("serde", 5);
        let url = CratesIo::request_url(&q, 5);
        assert!(url.starts_with("https://crates.io/api/v1/crates?"));
        assert!(url.contains("q=serde"));
        assert!(url.contains("per_page=5"));
    }

    // -- npm ----------------------------------------------------------------------------

    #[test]
    fn npm_reports_version_downloads_and_description() {
        let out = parse_npm(NPM, 10).expect("parse");
        assert_eq!(out.len(), 5);
        assert_eq!(out[0].title, "express");
        assert_eq!(out[0].url, "https://www.npmjs.com/package/express");
        assert!(out[0].snippet.contains("v5.3.0"), "{}", out[0].snippet);
        assert!(
            out[0].snippet.contains("/mo downloads"),
            "{}",
            out[0].snippet
        );
        assert!(
            out[0].snippet.contains("web framework"),
            "{}",
            out[0].snippet
        );
        assert!(out[0].score.is_some(), "npm exposes its own search score");
        assert_eq!(out[1].title, "@types/express");
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
        }
    }

    #[test]
    fn npm_empty_results_are_empty() {
        assert!(parse_npm(NPM_EMPTY, 10).expect("empty").is_empty());
    }

    // -- PyPI ---------------------------------------------------------------------------

    #[test]
    fn pypi_parses_an_exact_project_lookup() {
        let out = parse_pypi(PYPI, 5).expect("parse");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].title, "tinysegmenter");
        assert_eq!(out[0].url, "https://pypi.org/project/tinysegmenter/");
        assert!(out[0].snippet.contains("v0.4"), "{}", out[0].snippet);
        assert!(
            out[0].snippet.contains("Very compact Japanese tokenizer"),
            "{}",
            out[0].snippet
        );
    }

    #[test]
    fn pypi_only_fires_for_a_single_package_identifier() {
        assert_eq!(PyPi::project_name("requests"), Some("requests".into()));
        assert_eq!(PyPi::project_name("serde_json"), Some("serde_json".into()));
        assert_eq!(
            PyPi::project_name("pip install openai"),
            Some("openai".into())
        );
        assert_eq!(PyPi::project_name("pypi: flask"), Some("flask".into()));
        // A phrase is a search, and PyPI has no search API.
        assert_eq!(PyPi::project_name("python http library"), None);
        assert_eq!(PyPi::project_name("requests vs httpx"), None);
        assert_eq!(PyPi::project_name("site:pypi.org/foo"), None);
        assert_eq!(PyPi::project_name("!!!"), None);
        // A version-ish token is not a package name.
        assert_eq!(PyPi::project_name("1.2.3"), None);
    }

    // -- Packagist ----------------------------------------------------------------------

    #[test]
    fn packagist_reports_downloads_favers_and_description() {
        let out = parse_packagist(PACKAGIST, 10).expect("parse");
        assert_eq!(out.len(), 5);
        assert_eq!(out[0].title, "monolog/monolog");
        assert_eq!(out[0].url, "https://packagist.org/packages/monolog/monolog");
        assert!(
            out[0].snippet.contains("1.13B downloads"),
            "{}",
            out[0].snippet
        );
        assert!(out[0].snippet.contains("favers"), "{}", out[0].snippet);
        assert!(
            out[0].snippet.contains("Sends your logs"),
            "{}",
            out[0].snippet
        );
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
        }
    }

    #[test]
    fn packagist_empty_results_are_empty() {
        assert!(parse_packagist(PACKAGIST_EMPTY, 10)
            .expect("empty")
            .is_empty());
    }

    // -- Repology -----------------------------------------------------------------------

    #[test]
    fn repology_summarises_projects_and_versions() {
        let out = parse_repology(REPOLOGY, 10).expect("parse");
        assert!(!out.is_empty());
        // The fixture's JSON object lists `libressl` first, then `libressl-shim`,
        // `oatpp-libressl`, `freenginx-libressl`: alphabetical order would put
        // `freenginx-libressl` first, so asserting on the first row proves the adapter
        // preserved the provider's own order instead of serde_json's sorted map.
        assert_eq!(out[0].title, "libressl");
        assert_eq!(out[0].url, "https://repology.org/project/libressl/versions");
        assert!(
            out[0].snippet.contains("repositories"),
            "{}",
            out[0].snippet
        );
        assert!(
            out[0].snippet.contains("TLS/crypto stack"),
            "{}",
            out[0].snippet
        );
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://repology.org/project/"));
        }
    }

    #[test]
    fn top_level_object_keys_are_read_in_document_order() {
        assert_eq!(
            top_level_object_keys(r#"{"zeta":[1],"alpha":{"x":"}"},"mu":[]}"#),
            vec!["zeta", "alpha", "mu"]
        );
        // Bounded and non-panicking on malformed input.
        assert!(top_level_object_keys("not json at all").is_empty());
        assert!(top_level_object_keys("").is_empty());
    }

    #[test]
    fn repology_empty_results_are_empty() {
        assert!(parse_repology(REPOLOGY_EMPTY, 10)
            .expect("empty")
            .is_empty());
    }

    // -- shared helpers -----------------------------------------------------------------

    #[test]
    fn counts_are_compact_but_readable() {
        assert_eq!(human_count(0), "0");
        assert_eq!(human_count(999), "999");
        assert_eq!(human_count(1_000), "1K");
        assert_eq!(human_count(1_234), "1.23K");
        assert_eq!(human_count(33_772), "33.8K");
        assert_eq!(human_count(831_834_727), "832M");
        assert_eq!(human_count(1_770_267_485), "1.77B");
    }

    #[test]
    fn every_adapter_reports_a_refusal_instead_of_an_empty_list() {
        // Shared classification, but each provider is exercised: a refusal must reach the
        // engine as `degraded`, never as "this registry has nothing".
        for provider in [
            "stack overflow",
            "github",
            "docs.rs",
            "crates.io",
            "npm",
            "pypi",
            "packagist",
            "repology",
        ] {
            let err = classify(provider, 403, "Access denied").expect_err("403 must fail");
            assert!(
                matches!(err, ProviderError::Blocked(_)),
                "{provider}: {err}"
            );
            assert!(!err.reason().contains('\n'));
            let err = classify(provider, 429, "slow down").expect_err("429 must fail");
            assert!(
                matches!(err, ProviderError::RateLimited { .. }),
                "{provider}: {err}"
            );
            assert!(
                err.trips_breaker(),
                "{provider}: a rate limit trips the breaker"
            );
        }
        // A 404 is a different thing again: the resource does not exist.
        let err = classify("pypi", 404, r#"{"message": "Not Found"}"#).expect_err("404");
        assert!(
            matches!(err, ProviderError::Http { status: 404, .. }),
            "{err}"
        );
    }

    #[test]
    fn retry_after_is_bounded_and_parsed() {
        assert_eq!(retry_after_from("try again in 5 seconds"), Some(5));
        assert_eq!(retry_after_from("Try again in 120 seconds."), Some(120));
        assert_eq!(retry_after_from("try again later"), None);
        assert_eq!(retry_after_from("try again in 99999 seconds"), None);
        assert_eq!(retry_after_from(""), None);
    }

    #[test]
    fn missing_fields_never_panic() {
        // Every parser is fed an object with the right envelope but empty items.
        assert!(
            parse_github(r#"{"items":[]}"#, GitHubMode::Repositories, 5, false)
                .expect("ok")
                .is_empty()
        );
        assert!(parse_stackoverflow(r#"{"items":[]}"#, 5, false)
            .expect("ok")
            .is_empty());
        assert!(parse_cratesio(r#"{"crates":[{}]}"#, 5)
            .expect("ok")
            .is_empty());
        assert!(parse_npm(r#"{"objects":[{}]}"#, 5).expect("ok").is_empty());
        assert!(parse_packagist(r#"{"results":[{}]}"#, 5)
            .expect("ok")
            .is_empty());
        assert!(parse_repology(r#"{"curl":[]}"#, 5).expect("ok").is_empty());
        assert!(parse_repology(r#"{"curl":"not an array"}"#, 5)
            .expect("ok")
            .is_empty());
        assert!(parse_pypi(r#"{"info":{"name":""}}"#, 5)
            .expect("ok")
            .is_empty());
        // A GitHub issue missing html_url is skipped, not panicked on.
        assert!(parse_github(
            r#"{"items":[{"title":"x","repository_url":"https://api.github.com/repos/a/b"}]}"#,
            GitHubMode::Issues,
            5,
            false
        )
        .expect("ok")
        .is_empty());
    }
}
