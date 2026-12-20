//! Encyclopedic and structured-fact sources.
//!
//! All MediaWiki-family adapters share one request shape (`/w/api.php?action=query`) and one
//! parser, so they are generated from a host table rather than hand-written; Wikidata is
//! separate because its payload is not article text.
//!
//! Two request shapes are used, for a reason:
//!
//! - `wikipedia` asks for the *lead section* of each hit in the same request
//!   (`generator=search` + `prop=extracts&exintro&explaintext&exsentences=2`). That keeps the
//!   behaviour the original `wikipedia` tool had — an agent gets the clean first sentences of
//!   the article, not a truncated keyword-highlighted fragment — without spending a second
//!   request per title.
//! - The other projects use `list=search`, whose `snippet` is the highlighted context
//!   around the match. Their lead sections are often templates-only (Wiktionary definitions,
//!   Wikispecies taxoboxes), so `prop=extracts` returns empty strings there; the search
//!   snippet is the better text.
//!
//! Contract for every adapter in this file: documented keyless API, JSON only, no HTML
//! scraping, `max_results` honoured server-side where the API supports it.

use crate::engine::parse;
use crate::engine::providers::{
    Caps, Kind, Provider, ProviderCtx, ProviderError, ProviderQuery, RawResult,
};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

pub fn catalog() -> Vec<Arc<dyn Provider>> {
    let mut out: Vec<Arc<dyn Provider>> = PROJECTS
        .iter()
        .map(|project| Arc::new(MediaWiki { project }) as Arc<dyn Provider>)
        .collect();
    out.push(Arc::new(Wikidata));
    out
}

/// One project of the MediaWiki family.
struct Project {
    /// Public provider name. Stable: configs and `degraded` lines refer to it.
    name: &'static str,
    /// API host. `species.wikimedia.org` is why this is a host and not `<lang>.wikipedia.org`.
    host: &'static str,
    /// Whether the lead-section extract is the snippet (Wikipedia) or the search snippet is.
    lead_extracts: bool,
    weight: f32,
    max_results: usize,
}

/// The family. English editions, which is what the surrounding tooling targets.
///
/// `min_interval_ms` is 250–300 for all of them: these are documented, keyless APIs rather
/// than SERPs. The *hosts* still share Wikimedia's per-IP API rate limit, so the engine
/// should not fan the whole family out at once (see the module report); pacing here is a
/// floor, not a quota.
const PROJECTS: &[Project] = &[
    Project {
        name: "wikipedia",
        host: "en.wikipedia.org",
        lead_extracts: true,
        weight: 1.1,
        max_results: 20,
    },
    Project {
        name: "wiktionary",
        host: "en.wiktionary.org",
        lead_extracts: false,
        weight: 1.0,
        max_results: 15,
    },
    Project {
        name: "wikiquote",
        host: "en.wikiquote.org",
        lead_extracts: false,
        weight: 1.0,
        max_results: 15,
    },
    Project {
        name: "wikinews",
        host: "en.wikinews.org",
        lead_extracts: false,
        weight: 1.0,
        max_results: 15,
    },
    Project {
        name: "wikibooks",
        host: "en.wikibooks.org",
        lead_extracts: false,
        weight: 0.95,
        max_results: 15,
    },
    Project {
        name: "wikiversity",
        host: "en.wikiversity.org",
        lead_extracts: false,
        weight: 0.95,
        max_results: 15,
    },
    Project {
        name: "wikivoyage",
        host: "en.wikivoyage.org",
        lead_extracts: false,
        weight: 1.0,
        max_results: 15,
    },
    Project {
        name: "wikisource",
        host: "en.wikisource.org",
        lead_extracts: false,
        weight: 0.95,
        max_results: 15,
    },
    Project {
        name: "wikispecies",
        host: "species.wikimedia.org",
        lead_extracts: false,
        weight: 0.9,
        max_results: 15,
    },
];

struct MediaWiki {
    project: &'static Project,
}

#[async_trait]
impl Provider for MediaWiki {
    fn name(&self) -> &'static str {
        self.project.name
    }

    fn kind(&self) -> Kind {
        Kind::Reference
    }

    fn weight(&self) -> f32 {
        // Wikipedia is the one encyclopedic source an agent expects at the top; the others
        // are specialised and would otherwise tie with a general web index.
        self.project.weight
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, self.project.max_results)
    }

    fn min_interval_ms(&self) -> u64 {
        // Fast, documented, keyless API. 300 for Wikipedia (the busiest host we hit).
        if self.project.lead_extracts {
            300
        } else {
            250
        }
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, self.project.max_results).min(50);
        let url = self.request_url(q, limit);
        let resp = ctx
            .http
            .get(
                self.name(),
                &url,
                &[("accept", "application/json, */*")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(resp.status, &resp.body)?;
        parse_mediawiki(
            &resp.body,
            self.project.host,
            self.project.lead_extracts,
            limit,
        )
    }
}

impl MediaWiki {
    fn request_url(&self, q: &ProviderQuery<'_>, limit: usize) -> String {
        let Ok(mut url) = reqwest::Url::parse(&format!("https://{}/w/api.php", self.project.host))
        else {
            // The hosts are compile-time constants, so this cannot happen; returning the
            // bare endpoint keeps the signature infallible rather than panicking.
            return format!("https://{}/w/api.php", self.project.host);
        };
        {
            let mut pairs = url.query_pairs_mut();
            pairs
                .append_pair("action", "query")
                .append_pair("format", "json")
                .append_pair("formatversion", "2")
                .append_pair("utf8", "1");
            if self.project.lead_extracts {
                // One request for both the hit list and its lead sections. `formatversion=2`
                // returns `query.pages` as an array; the search order is in `index`, so the
                // adapter sorts on that rather than trusting array order.
                pairs
                    .append_pair("generator", "search")
                    .append_pair("gsrsearch", q.text)
                    .append_pair("gsrlimit", &limit.to_string())
                    .append_pair("prop", "extracts|info")
                    .append_pair("inprop", "url")
                    .append_pair("exintro", "1")
                    .append_pair("explaintext", "1")
                    .append_pair("exsentences", "2");
            } else {
                pairs
                    .append_pair("list", "search")
                    .append_pair("srsearch", q.text)
                    .append_pair("srlimit", &limit.to_string())
                    .append_pair("srprop", "snippet|wordcount");
            }
        }
        url.to_string()
    }
}

/// Parse one MediaWiki `action=query` response.
///
/// `lead_extracts` selects the shape: `generator=search` pages (sorted by `index`, `extract`
/// as the snippet) or `list=search` hits (own order, `snippet` stripped of highlight tags).
fn parse_mediawiki(
    body: &str,
    host: &str,
    lead_extracts: bool,
    max_results: usize,
) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("mediawiki json: {e}")))?;
    if let Some(err) = parsed.get("error") {
        // A documented API error is a real answer ("the search backend said no"), but it is
        // not "no results" — an adapter must not turn it into a confident empty list.
        let code = err.get("code").and_then(Value::as_str).unwrap_or("unknown");
        let info = err.get("info").and_then(Value::as_str).unwrap_or("");
        return Err(ProviderError::Parse(format!(
            "mediawiki error {code}: {info}"
        )));
    }
    let Some(query) = parsed.get("query") else {
        // A search with no hits answers with `{"batchcomplete": true}` and no `query` key.
        if parsed.get("batchcomplete").is_some() {
            return Ok(Vec::new());
        }
        return Err(ProviderError::Parse(
            "mediawiki response has no query".into(),
        ));
    };

    if lead_extracts {
        let pages = match query.get("pages") {
            Some(Value::Array(items)) => items.iter().collect::<Vec<_>>(),
            // `formatversion=1` compatibility: pages is an object keyed by page id.
            Some(Value::Object(map)) => map.values().collect::<Vec<_>>(),
            _ => return Ok(Vec::new()),
        };
        let mut ordered: Vec<(u64, &Value)> = pages
            .into_iter()
            .enumerate()
            .map(|(position, page)| {
                let index = page
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(position as u64);
                (index, page)
            })
            .collect();
        ordered.sort_by_key(|(index, _)| *index);

        let mut out = Vec::new();
        for (_, page) in ordered.into_iter().take(max_results) {
            let title = page
                .get("title")
                .and_then(Value::as_str)
                .map(parse::collapse_ws)
                .unwrap_or_default();
            if title.is_empty() {
                continue;
            }
            let url = page
                .get("fullurl")
                .and_then(Value::as_str)
                .or_else(|| page.get("canonicalurl").and_then(Value::as_str))
                .map(|u| u.to_string())
                .unwrap_or_else(|| article_url(host, &title));
            let extract = page
                .get("extract")
                .and_then(Value::as_str)
                .map(parse::collapse_ws)
                .unwrap_or_default();
            // The lead section is the point of this shape. When a page has no extract (a
            // pure list or a redirect shell), the title alone is still citable; the engine
            // clips and ranks it normally.
            let snippet = parse::clip(&extract, 320);
            out.push(RawResult::new(title, url, snippet, out.len()));
        }
        return Ok(out);
    }

    let Some(hits) = query.get("search").and_then(Value::as_array) else {
        return Err(ProviderError::Parse(
            "mediawiki search array is missing".into(),
        ));
    };
    let mut out = Vec::new();
    for hit in hits.iter().take(max_results) {
        let title = hit
            .get("title")
            .and_then(Value::as_str)
            .map(parse::collapse_ws)
            .unwrap_or_default();
        if title.is_empty() {
            continue;
        }
        let snippet = hit
            .get("snippet")
            .and_then(Value::as_str)
            .map(parse::text_of)
            .unwrap_or_default();
        out.push(RawResult::new(
            title.clone(),
            article_url(host, &title),
            parse::clip(&snippet, 320),
            out.len(),
        ));
    }
    Ok(out)
}

/// `https://<host>/wiki/<title>` with spaces as underscores and everything a path cannot
/// carry percent-encoded. MediaWiki itself keeps `/` inside titles, so it stays raw.
fn article_url(host: &str, title: &str) -> String {
    let mut path = String::with_capacity(title.len() + 8);
    for byte in title.replace(' ', "_").bytes() {
        match byte {
            b'A'..=b'Z'
            | b'a'..=b'z'
            | b'0'..=b'9'
            | b'-'
            | b'_'
            | b'.'
            | b'~'
            | b'!'
            | b'$'
            | b'&'
            | b'\''
            | b'('
            | b')'
            | b'*'
            | b'+'
            | b','
            | b';'
            | b'='
            | b':'
            | b'@'
            | b'/' => path.push(byte as char),
            _ => path.push_str(&format!("%{byte:02X}")),
        }
    }
    format!("https://{host}/wiki/{path}")
}

/// Wikidata's entity search.
///
/// Separate from the article family because the payload is an entity list, not page text:
/// the useful snippet is the item's one-line description plus the `Q…` id, and the target is
/// the entity page rather than an article.
pub struct Wikidata;

impl Wikidata {
    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        let Ok(mut url) = reqwest::Url::parse("https://www.wikidata.org/w/api.php") else {
            return "https://www.wikidata.org/w/api.php".to_string();
        };
        url.query_pairs_mut()
            .append_pair("action", "wbsearchentities")
            .append_pair("search", q.text)
            .append_pair("language", "en")
            .append_pair("uselang", "en")
            .append_pair("type", "item")
            .append_pair("limit", &limit.min(50).to_string())
            .append_pair("format", "json");
        url.to_string()
    }
}

#[async_trait]
impl Provider for Wikidata {
    fn name(&self) -> &'static str {
        "wikidata"
    }

    fn kind(&self) -> Kind {
        Kind::Reference
    }

    fn weight(&self) -> f32 {
        // Structured facts: a precise answer when the query names an entity, but the page is
        // data rather than prose, so it sits just above a general web index.
        1.05
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 20)
    }

    fn min_interval_ms(&self) -> u64 {
        250
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, 20);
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
        classify(resp.status, &resp.body)?;
        parse_wikidata(&resp.body, limit)
    }
}

fn parse_wikidata(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("wikidata json: {e}")))?;
    if let Some(err) = parsed.get("error") {
        let info = err.get("info").and_then(Value::as_str).unwrap_or("");
        return Err(ProviderError::Parse(format!("wikidata error: {info}")));
    }
    let Some(items) = parsed.get("search").and_then(Value::as_array) else {
        // `{"success":1,"search":[]}` is the empty answer; a success with no array at all is
        // also empty rather than a parse failure.
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for item in items.iter().take(max_results) {
        let Some(id) = item.get("id").and_then(Value::as_str) else {
            continue;
        };
        let label = item
            .get("label")
            .and_then(Value::as_str)
            .map(parse::collapse_ws)
            .filter(|label| !label.is_empty())
            .unwrap_or_else(|| id.to_string());
        let description = item
            .get("description")
            .and_then(Value::as_str)
            .map(parse::collapse_ws)
            .unwrap_or_default();
        // The id is part of the snippet on purpose: an agent that only sees the label cannot
        // tell a person from a software release with the same name.
        let snippet = if description.is_empty() {
            format!("Wikidata item {id}")
        } else {
            format!("{description} ({id})")
        };
        out.push(RawResult::new(
            label,
            format!("https://www.wikidata.org/wiki/{id}"),
            parse::clip(&snippet, 320),
            out.len(),
        ));
    }
    Ok(out)
}

/// Map a non-success status to the error the engine reports.
///
/// The shared HTTP client already turns 429/503 into `RateLimited` and 401/403 into
/// `Blocked`; this repeats the mapping for the statuses the client hands back and keeps the
/// adapter correct if that policy moves. It is deliberately not a "return empty" path: a
/// source that refused us is not a source with nothing to say.
fn classify(status: u16, body: &str) -> Result<(), ProviderError> {
    match status {
        200..=299 => Ok(()),
        429 | 503 => Err(ProviderError::RateLimited { retry_after: None }),
        401 | 403 => Err(ProviderError::Blocked(format!(
            "http {status}: {}",
            detail(body)
        ))),
        _ => Err(ProviderError::Http {
            status,
            detail: detail(body),
        }),
    }
}

fn detail(body: &str) -> String {
    parse::clip(body, 160)
}

#[cfg(all(test, feature = "provider-fixtures"))]
mod tests {
    use super::*;

    const WIKIPEDIA: &str = include_str!("fixtures/wiki_wikipedia_search.json");
    const WIKIPEDIA_EMPTY: &str = include_str!("fixtures/wiki_wikipedia_empty.json");
    const WIKTIONARY: &str = include_str!("fixtures/wiki_wiktionary_search.json");
    const WIKIDATA: &str = include_str!("fixtures/wiki_wikidata_search.json");
    const WIKIDATA_EMPTY: &str = include_str!("fixtures/wiki_wikidata_empty.json");
    const WIKIDATA_RATE_LIMITED: &str = include_str!("fixtures/wiki_wikimedia_rate_limited.txt");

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
    fn catalog_has_every_mediawiki_project_and_wikidata() {
        let names: Vec<&str> = catalog().iter().map(|p| p.name()).collect();
        for expected in [
            "wikipedia",
            "wiktionary",
            "wikiquote",
            "wikinews",
            "wikibooks",
            "wikiversity",
            "wikivoyage",
            "wikisource",
            "wikispecies",
            "wikidata",
        ] {
            assert!(names.contains(&expected), "missing provider {expected}");
        }
        assert_eq!(names.len(), 10);
        for p in catalog() {
            assert_eq!(p.kind(), Kind::Reference, "{}", p.name());
            assert!(p.min_interval_ms() <= 400, "{} paces too slowly", p.name());
            assert!(p.caps().max_results > 0);
        }
    }

    #[test]
    fn wikipedia_uses_the_lead_extract_in_search_order() {
        let out = parse_mediawiki(WIKIPEDIA, "en.wikipedia.org", true, 10).expect("parse");
        assert!(out.len() >= 4, "expected several pages, got {}", out.len());
        // The captured response lists pages array-order 4,2,3,5,1: the adapter must sort on
        // `index`, so rank 0 is the search result the API ranked first.
        assert_eq!(out[0].title, "Tokio (software)");
        assert_eq!(out[0].url, "https://en.wikipedia.org/wiki/Tokio_(software)");
        assert!(
            out[0].snippet.starts_with("Tokio is a software library"),
            "lead extract missing: {:?}",
            out[0].snippet
        );
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://en.wikipedia.org/wiki/"));
            assert!(!r.title.is_empty());
            assert!(!r.snippet.contains('<'), "markup leaked: {:?}", r.snippet);
        }
        // e.g. "Rust (programming language)" must keep its parentheses and underscore.
        assert!(out
            .iter()
            .any(|r| r.url == "https://en.wikipedia.org/wiki/Rust_(programming_language)"));
    }

    #[test]
    fn wikipedia_empty_search_is_empty_not_an_error() {
        let out = parse_mediawiki(WIKIPEDIA_EMPTY, "en.wikipedia.org", true, 10).expect("parse");
        assert!(out.is_empty());
    }

    #[test]
    fn list_shape_empty_search_is_empty() {
        // `list=search` with no hits still returns the query envelope, with an empty array.
        let body = r#"{"batchcomplete":true,"query":{"searchinfo":{"totalhits":0},"search":[]}}"#;
        assert!(parse_mediawiki(body, "en.wiktionary.org", false, 10)
            .expect("empty")
            .is_empty());
        // The generator shape never has a `query` key when nothing matched (captured live as
        // `{"batchcomplete":true}`), and that is an empty answer rather than a parse failure.
        assert!(
            parse_mediawiki(r#"{"batchcomplete":true}"#, "en.wikipedia.org", true, 10)
                .expect("empty")
                .is_empty()
        );
    }

    #[test]
    fn wiktionary_uses_the_search_snippet_and_builds_the_article_url() {
        let out = parse_mediawiki(WIKTIONARY, "en.wiktionary.org", false, 10).expect("parse");
        assert_eq!(out.len(), 5);
        assert_eq!(out[0].title, "ephemeral");
        assert_eq!(out[0].url, "https://en.wiktionary.org/wiki/ephemeral");
        assert!(
            out[0].snippet.contains("lakes and streams"),
            "snippet: {:?}",
            out[0].snippet
        );
        // Highlight spans are stripped, not passed through to the agent.
        assert!(!out[0].snippet.contains("<span"));
    }

    #[test]
    fn max_results_is_honoured() {
        let out = parse_mediawiki(WIKIPEDIA, "en.wikipedia.org", true, 2).expect("parse");
        assert_eq!(out.len(), 2);
        let out = parse_mediawiki(WIKTIONARY, "en.wiktionary.org", false, 3).expect("parse");
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn titles_with_slashes_and_non_ascii_become_valid_urls() {
        assert_eq!(
            article_url(
                "en.wikibooks.org",
                "Rust for the Novice Programmer/Introduction"
            ),
            "https://en.wikibooks.org/wiki/Rust_for_the_Novice_Programmer/Introduction"
        );
        assert_eq!(
            article_url("en.wikipedia.org", "Café au lait"),
            "https://en.wikipedia.org/wiki/Caf%C3%A9_au_lait"
        );
        // A '#' or '?' inside a title must not turn the rest of the title into a fragment.
        assert_eq!(
            article_url("en.wikipedia.org", "What? A #title"),
            "https://en.wikipedia.org/wiki/What%3F_A_%23title"
        );
    }

    #[test]
    fn wikidata_snippet_carries_description_and_entity_id() {
        let out = parse_wikidata(WIKIDATA, 10).expect("parse");
        assert_eq!(out.len(), 5);
        assert_eq!(out[0].title, "Ada Lovelace");
        assert_eq!(out[0].url, "https://www.wikidata.org/wiki/Q7259");
        assert!(out[0].snippet.contains("English mathematician"));
        assert!(out[0].snippet.contains("Q7259"));
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://www.wikidata.org/wiki/Q"));
            assert!(!r.snippet.is_empty());
        }
    }

    #[test]
    fn wikidata_empty_search_is_empty() {
        let out = parse_wikidata(WIKIDATA_EMPTY, 10).expect("parse");
        assert!(out.is_empty());
    }

    #[test]
    fn wikimedia_rate_limit_is_reported_not_swallowed() {
        // Captured verbatim from a Wikimedia API 429 on this machine: it is a plain-text
        // body, not JSON, which is exactly why the status must be classified before parsing.
        let err = classify(429, WIKIDATA_RATE_LIMITED).expect_err("429 must not be success");
        assert!(matches!(err, ProviderError::RateLimited { .. }), "{err}");
        assert!(err.trips_breaker());
        let err = classify(403, "forbidden").expect_err("403 must not be success");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err}");
        // Even if the client policy changes and the body reaches the parser, it is not
        // mistaken for a JSON parse failure that a breaker cannot fix.
        assert!(matches!(
            parse_wikidata(WIKIDATA_RATE_LIMITED, 5),
            Err(ProviderError::Parse(_))
        ));
    }

    #[test]
    fn request_urls_are_well_formed() {
        let q = query("rust async runtime", 5);
        let project = &PROJECTS[0];
        let mw = MediaWiki { project };
        let url = mw.request_url(&q, 5);
        assert!(url.starts_with("https://en.wikipedia.org/w/api.php?"));
        assert!(url.contains("generator=search"));
        assert!(url.contains("gsrsearch=rust+async+runtime"));
        assert!(url.contains("prop=extracts%7Cinfo"));

        let wiktionary = MediaWiki {
            project: &PROJECTS[1],
        };
        let url = wiktionary.request_url(&q, 5);
        assert!(url.contains("list=search"));
        assert!(url.contains("srsearch=rust+async+runtime"));

        let url = Wikidata::request_url(&q, 99);
        assert!(url.contains("action=wbsearchentities"));
        assert!(url.contains("language=en"));
        // The API rejects a limit above 50, so the adapter clamps it.
        assert!(url.contains("limit=50"));
    }

    #[test]
    fn mediawiki_api_errors_are_not_empty_results() {
        let body = r#"{"error":{"code":"gsrsearch","info":"The search is broken"}}"#;
        assert!(parse_mediawiki(body, "en.wikipedia.org", true, 5).is_err());
        let body = r#"{"error":{"code":"wbsearchentities-search","info":"bad"}}"#;
        assert!(parse_wikidata(body, 5).is_err());
    }
}
