//! Images, audio, video and icons.
//!
//! These providers return assets rather than documents, so the adapter contract differs in
//! one way: the SNIPPET describes the asset (dimensions, duration, licence, author) because
//! an agent cannot look at it. A media result without licence metadata is not usable, so an
//! adapter that cannot supply it must drop the row instead of returning a naked URL.
//!
//! That rule drives every parser below: a row is emitted only if it has a real asset URL,
//! a licence, and the dimensions (or set/grid size for icons) an agent needs to choose it.
//! The author is carried when the source publishes one; when it does not, the snippet says
//! so rather than inventing one.
//!
//! Live-capture notes (2026-11, from this machine):
//!
//! - Openverse is keyless but requires `filter_dead=false` right now: the default dead-link
//!   filtering round-trips through a link checker that times out or yields an empty set for
//!   ordinary queries. The anonymous rate-limit headers it returns are
//!   `x-ratelimit-limit-anon_burst: 20/min` and `anon_sustained: 200/day`, which is why the
//!   provider floor is three seconds. No token is read: anonymous is still a supported mode.
//! - Wikimedia Commons answers one request for both the search and the imageinfo metadata
//!   (`generator=search` + `prop=imageinfo`), which keeps the adapter at one round trip.
//! - Iconify's search response embeds a `collections` object with the licence and author of
//!   every icon set it returned, so the licence can be put in the snippet without a second
//!   request. Iconify silently rounds `limit` up to 32, so the adapter asks for at least 32
//!   and slices locally.

use crate::engine::parse;
use crate::engine::providers::{
    Caps, Kind, Provider, ProviderCtx, ProviderError, ProviderQuery, RawResult,
};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

pub fn catalog() -> Vec<Arc<dyn Provider>> {
    vec![
        Arc::new(Openverse),
        Arc::new(Wikicommons),
        Arc::new(Iconify),
    ]
}

/// Map a non-success status to the error the engine reports.
///
/// The shared HTTP client already turns 429/503 into `RateLimited` and 401/403 into
/// `Blocked`; repeating the mapping here keeps the adapter correct if that policy moves and
/// makes it impossible for a refused request to be parsed as "no results".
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

/// A trimmed string field, or `None` when absent or blank.
fn text_field(value: &Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(parse::collapse_ws)
        .filter(|s| !s.is_empty())
}

/// A positive integer field, accepting both JSON numbers and numeric strings.
fn size_field(value: &Value, key: &str) -> Option<i64> {
    value
        .get(key)
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
        })
        .filter(|n| *n > 0)
}

/// Build a URL on a fixed API host without ever panicking on a bad constant.
fn endpoint(base: &str, pairs: &[(&str, &str)]) -> String {
    match reqwest::Url::parse(base) {
        Ok(mut url) => {
            url.query_pairs_mut().extend_pairs(pairs);
            url.to_string()
        }
        Err(_) => base.to_string(),
    }
}

// ---------------------------------------------------------------------------------------
// Openverse
// ---------------------------------------------------------------------------------------

/// Openverse — a CC-licensed media index aggregating Flickr, Wikimedia, museums and more.
///
/// The images endpoint is keyless; anonymous clients get 20 requests/minute and 200/day,
/// which is what the three-second floor encodes. `filter_dead=false` is deliberate and
/// documented in the module notes: with dead-link filtering on, this machine saw 504s and
/// empty sets for queries that clearly have results.
pub struct Openverse;

impl Openverse {
    const ENDPOINT: &'static str = "https://api.openverse.org/v1/images/";

    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        endpoint(
            Self::ENDPOINT,
            &[
                ("q", q.text),
                ("page_size", &limit.to_string()),
                ("filter_dead", "false"),
            ],
        )
    }
}

#[async_trait]
impl Provider for Openverse {
    fn name(&self) -> &'static str {
        "openverse"
    }

    fn kind(&self) -> Kind {
        Kind::Media
    }

    fn weight(&self) -> f32 {
        // Curated, licence-tagged assets with a real file URL: slightly above a generic web
        // index for a "find me an image of X" question.
        1.05
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 20)
    }

    fn min_interval_ms(&self) -> u64 {
        // Anonymous quota is 20 requests/minute.
        3_000
    }

    fn request_timeout_ms(&self) -> Option<u64> {
        // Measured 5-25 s and intermittent Cloudflare 504s from the media origin. It is a
        // legitimately slow, sometimes overloaded service; giving it its own budget keeps a
        // working source usable without slowing the fast profile that does not include it.
        Some(15_000)
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, self.caps().max_results);
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q, limit),
                &[("accept", "application/json, */*")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(resp.status, &resp.body)?;
        parse_openverse(&resp.body, limit)
    }
}

/// Parse the Openverse images envelope.
///
/// A row is kept only when it has an http(s) asset URL, a licence, and positive dimensions:
/// those three are the minimum an agent needs to decide whether the asset is usable. Rows
/// missing any of them are dropped rather than returned as a bare URL.
fn parse_openverse(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("openverse json: {e}")))?;
    // An error envelope (or a challenge body that happened to parse) is not an empty result
    // set: it means the source answered but not with a result list.
    if parsed.get("results").is_none() {
        if let Some(detail) = text_field(&parsed, "detail") {
            return Err(ProviderError::Parse(format!("openverse error: {detail}")));
        }
        // `result_count` without `results` is still the documented empty shape.
        return Ok(Vec::new());
    }
    let Some(results) = parsed.get("results").and_then(Value::as_array) else {
        return Err(ProviderError::Parse(
            "openverse results is not an array".into(),
        ));
    };

    let mut out = Vec::new();
    for item in results {
        if out.len() >= max_results {
            break;
        }
        let Some(url) = item
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|u| u.starts_with("http"))
        else {
            continue;
        };
        // The licence identifies whether the asset may be reused, and the dimensions decide
        // whether it fits the request. Without either, the row cannot inform a choice.
        let Some(license) = text_field(item, "license") else {
            continue;
        };
        let (Some(width), Some(height)) = (size_field(item, "width"), size_field(item, "height"))
        else {
            continue;
        };

        let author = text_field(item, "creator").unwrap_or_else(|| "author not stated".into());
        let license_label = match text_field(item, "license_version") {
            Some(version) => format!("{license} {version}"),
            None => license,
        };
        let mut snippet = format!("{license_label} · {width}×{height} · by {author}");
        if let Some(source) = text_field(item, "source") {
            snippet.push_str(" · source ");
            snippet.push_str(&source);
        }
        if let Some(landing) = item
            .get("foreign_landing_url")
            .and_then(Value::as_str)
            .filter(|u| u.starts_with("http"))
        {
            snippet.push_str(" · page ");
            snippet.push_str(landing);
        }

        let title = text_field(item, "title").unwrap_or_else(|| format!("Image by {author}"));
        out.push(RawResult::new(
            title,
            url,
            parse::clip(&snippet, 480),
            out.len(),
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Wikimedia Commons
// ---------------------------------------------------------------------------------------

/// Wikimedia Commons — the media repository behind Wikipedia.
///
/// One MediaWiki request does both jobs: `generator=search` yields the ranked File: pages and
/// `prop=imageinfo` attaches the licence, author, dimensions and direct file URL to each of
/// them. Asking for the search and then the imageinfo separately would double the round
/// trips for no extra information.
pub struct Wikicommons;

impl Wikicommons {
    const ENDPOINT: &'static str = "https://commons.wikimedia.org/w/api.php";

    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        endpoint(
            Self::ENDPOINT,
            &[
                ("action", "query"),
                ("generator", "search"),
                ("gsrsearch", q.text),
                ("gsrnamespace", "6"),
                ("gsrlimit", &limit.to_string()),
                ("prop", "imageinfo"),
                ("iiprop", "url|extmetadata|size|mime"),
                ("format", "json"),
            ],
        )
    }
}

#[async_trait]
impl Provider for Wikicommons {
    fn name(&self) -> &'static str {
        "wikicommons"
    }

    fn kind(&self) -> Kind {
        Kind::Media
    }

    fn weight(&self) -> f32 {
        // Curated, provenance-checked files with a licence and a full description: the best
        // media source in the roster when it has the asset.
        1.1
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 30)
    }

    fn min_interval_ms(&self) -> u64 {
        // A documented MediaWiki API, but imageinfo is heavier than a text search.
        400
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, self.caps().max_results);
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q, limit),
                &[("accept", "application/json, */*")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(resp.status, &resp.body)?;
        parse_wikicommons(&resp.body, limit)
    }
}

/// Read one `extmetadata` field, stripping the HTML that Commons stores in Artist and
/// ImageDescription (`<a href=…>Alvesgaspar</a>`).
fn extmeta(info: &Value, key: &str) -> Option<String> {
    let raw = info.get("extmetadata")?.get(key)?.get("value")?.as_str()?;
    let text = parse::text_of(raw);
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn parse_wikicommons(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("wikicommons json: {e}")))?;
    if let Some(err) = parsed.get("error") {
        let info = err.get("info").and_then(Value::as_str).unwrap_or("");
        return Err(ProviderError::Parse(format!("wikicommons error: {info}")));
    }
    // `{"batchcomplete":""}` is the documented empty answer; a success without `pages` is
    // empty, not a parse failure.
    let Some(pages) = parsed.pointer("/query/pages").and_then(Value::as_object) else {
        return Ok(Vec::new());
    };

    // MediaWiki keys `pages` by pageid and puts the real order in `index`; without sorting
    // the adapter would return results in an order the search API never ranked.
    let mut ordered: Vec<&Value> = pages.values().collect();
    ordered.sort_by_key(|page| {
        page.get("index")
            .and_then(Value::as_i64)
            .unwrap_or(i64::MAX)
    });

    let mut out = Vec::new();
    for page in ordered {
        if out.len() >= max_results {
            break;
        }
        let Some(info) = page
            .get("imageinfo")
            .and_then(Value::as_array)
            .and_then(|infos| infos.first())
        else {
            continue;
        };
        let Some(url) = info
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|u| u.starts_with("http"))
        else {
            continue;
        };
        // A Commons file with no licence tag is not something an agent should reuse.
        let license = extmeta(info, "LicenseShortName")
            .or_else(|| extmeta(info, "License"))
            .or_else(|| extmeta(info, "UsageTerms"));
        let Some(license) = license else {
            continue;
        };
        let (Some(width), Some(height)) = (size_field(info, "width"), size_field(info, "height"))
        else {
            continue;
        };
        let author = extmeta(info, "Artist").unwrap_or_else(|| "author not stated".into());
        let mime = text_field(info, "mime");
        let page_url = info
            .get("descriptionurl")
            .and_then(Value::as_str)
            .filter(|u| u.starts_with("http"));

        let mut snippet = format!("{license} · by {author} · {width}×{height}");
        if let Some(mime) = &mime {
            snippet.push_str(" · ");
            snippet.push_str(mime);
        }
        if let Some(page_url) = page_url {
            snippet.push_str(" · file page ");
            snippet.push_str(page_url);
        }
        if let Some(description) = extmeta(info, "ImageDescription") {
            if !description.is_empty() {
                snippet.push_str(" — ");
                snippet.push_str(&parse::clip(&description, 180));
            }
        }

        let title = page
            .get("title")
            .and_then(Value::as_str)
            .map(|t| t.trim_start_matches("File:").replace('_', " "))
            .map(|t| parse::collapse_ws(&t))
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| "Commons file".to_string());
        out.push(RawResult::new(
            title,
            url,
            parse::clip(&snippet, 480),
            out.len(),
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Iconify
// ---------------------------------------------------------------------------------------

/// Iconify — a unified index over 150+ open icon sets.
///
/// Search answers with bare icon identifiers, but the same response embeds the metadata of
/// every set those identifiers belong to. That is enough to describe each icon honestly
/// (set, author, licence, grid size) without a second HTTP request. An icon whose set
/// metadata is missing is dropped: the licence is not optional.
pub struct Iconify;

impl Iconify {
    const ENDPOINT: &'static str = "https://api.iconify.design/search";

    /// Iconify rounds `limit` up to a minimum of 32, so ask for enough and slice locally.
    fn request_limit(max_results: usize) -> usize {
        max_results.saturating_mul(2).clamp(32, 500)
    }

    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        endpoint(
            Self::ENDPOINT,
            &[("query", q.text), ("limit", &limit.to_string())],
        )
    }
}

#[async_trait]
impl Provider for Iconify {
    fn name(&self) -> &'static str {
        "iconify"
    }

    fn kind(&self) -> Kind {
        Kind::Media
    }

    fn weight(&self) -> f32 {
        // The asset is an SVG an agent can actually use, but icon names are a narrow answer:
        // useful for UI work, not a substitute for an image search.
        0.95
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 32)
    }

    fn min_interval_ms(&self) -> u64 {
        // Public CDN API with no published quota; a light floor keeps it a guest.
        300
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, self.caps().max_results);
        let request_limit = Self::request_limit(limit);
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q, request_limit),
                &[("accept", "application/json, */*")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(resp.status, &resp.body)?;
        parse_iconify(&resp.body, limit)
    }
}

fn parse_iconify(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("iconify json: {e}")))?;
    let Some(icons) = parsed.get("icons").and_then(Value::as_array) else {
        return Err(ProviderError::Parse(
            "iconify response has no icons array".into(),
        ));
    };
    let collections = parsed.get("collections").and_then(Value::as_object);

    let mut out = Vec::new();
    for icon in icons {
        if out.len() >= max_results {
            break;
        }
        let Some(id) = icon.as_str() else {
            continue;
        };
        let Some((prefix, name)) = id.split_once(':') else {
            continue;
        };
        let Some(collection) = collections.and_then(|all| all.get(prefix)) else {
            // No set metadata means no licence: the row cannot be described.
            continue;
        };
        let license = collection
            .pointer("/license/spdx")
            .and_then(Value::as_str)
            .map(parse::collapse_ws)
            .filter(|s| !s.is_empty())
            .or_else(|| text_field(collection.get("license").unwrap_or(&Value::Null), "title"));
        let Some(license) = license else {
            continue;
        };
        let author = text_field(collection.get("author").unwrap_or(&Value::Null), "name")
            .unwrap_or_else(|| "author not stated".into());
        let set_name = text_field(collection, "name").unwrap_or_else(|| prefix.to_string());
        let grid = size_field(collection, "height");
        let total = size_field(collection, "total");

        let mut snippet = format!("Icon {id} · {set_name} by {author} · {license}");
        if let Some(grid) = grid {
            snippet.push_str(&format!(" · {grid}×{grid} grid"));
        }
        if let Some(total) = total {
            snippet.push_str(&format!(" · {total} icons in set"));
        }
        snippet.push_str(&format!(
            " · set page https://icon-sets.iconify.design/{prefix}/"
        ));

        let title = if set_name.is_empty() {
            id.to_string()
        } else {
            format!("{id} — {set_name}")
        };
        let url = format!("https://api.iconify.design/{prefix}/{name}.svg");
        out.push(RawResult::new(
            title,
            url,
            parse::clip(&snippet, 400),
            out.len(),
        ));
    }
    Ok(out)
}

#[cfg(all(test, feature = "provider-fixtures"))]
mod tests {
    use super::*;

    const OPENVERSE: &str = include_str!("fixtures/media_openverse.json");
    const OPENVERSE_EMPTY: &str = include_str!("fixtures/media_openverse_empty.json");
    const WIKICOMMONS: &str = include_str!("fixtures/media_wikicommons.json");
    const WIKICOMMONS_EMPTY: &str = include_str!("fixtures/media_wikicommons_empty.json");
    const ICONIFY: &str = include_str!("fixtures/media_iconify.json");
    const ICONIFY_EMPTY: &str = include_str!("fixtures/media_iconify_empty.json");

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
    fn catalog_has_the_three_media_providers() {
        let names: Vec<&str> = catalog().iter().map(|p| p.name()).collect();
        assert_eq!(names, vec!["openverse", "wikicommons", "iconify"]);
        for p in catalog() {
            assert_eq!(p.kind(), Kind::Media, "{}", p.name());
            assert!(p.caps().max_results > 0);
            assert!(p.caps().max_results <= 32);
            // Media providers carry their own metadata; they never fetch page text.
            assert!(!p.caps().content);
        }
    }

    #[test]
    fn openverse_results_carry_licence_author_and_dimensions() {
        let out = parse_openverse(OPENVERSE, 10).expect("parse captured Openverse body");
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].title, "Cat on the sofa");
        // The direct asset is the URL an agent can use, not the Openverse thumbnail service.
        assert_eq!(
            out[0].url,
            "https://live.staticflickr.com/7004/6494613787_9a3031fa7d_b.jpg"
        );
        assert!(
            out[0].snippet.contains("by-nc-sa 2.0"),
            "{}",
            out[0].snippet
        );
        assert!(out[0].snippet.contains("1024×684"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("sushiraider"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("flickr"), "{}", out[0].snippet);
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://"));
            assert!(!r.title.is_empty());
            assert!(r.snippet.contains('×'), "dimensions missing: {}", r.snippet);
        }
    }

    #[test]
    fn openverse_empty_result_is_empty_not_an_error() {
        assert!(parse_openverse(OPENVERSE_EMPTY, 10)
            .expect("parse")
            .is_empty());
    }

    #[test]
    fn openverse_rows_without_licence_or_size_are_dropped() {
        // Synthesised from the captured shape: the first row has everything, the second has
        // no licence, the third has no dimensions. The latter two are unusable to an agent.
        let body = r#"{"result_count":3,"results":[
            {"title":"ok","url":"https://e.com/a.jpg","creator":"A","license":"cc0","width":10,"height":20},
            {"title":"no licence","url":"https://e.com/b.jpg","creator":"B","width":10,"height":20},
            {"title":"no size","url":"https://e.com/c.jpg","creator":"C","license":"cc0"},
            {"title":"no url","creator":"D","license":"cc0","width":10,"height":20}
        ]}"#;
        let out = parse_openverse(body, 10).expect("parse");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].url, "https://e.com/a.jpg");
    }

    #[test]
    fn openverse_error_and_block_are_not_empty_results() {
        let err = parse_openverse(r#"{"detail":"Not found."}"#, 5).expect_err("error body");
        assert!(matches!(err, ProviderError::Parse(_)), "{err}");
        let err = classify(403, "forbidden").expect_err("403");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err}");
        assert!(err.trips_breaker());
        let err = classify(429, "slow down").expect_err("429");
        assert!(matches!(err, ProviderError::RateLimited { .. }), "{err}");
    }

    #[test]
    fn wikicommons_results_are_in_search_order_with_licence_and_file_page() {
        let out = parse_wikicommons(WIKICOMMONS, 10).expect("parse captured Commons body");
        assert_eq!(out.len(), 5);
        // MediaWiki returned the pages as index 5,4,2,3,1; rank 0 must be index 1.
        assert_eq!(
            out[0].title,
            "Frederic Edwin Church - Aurora Borealis - Google Art Project.jpg"
        );
        assert!(out[0].url.starts_with("https://upload.wikimedia.org/"));
        assert!(
            out[0].snippet.contains("Public domain"),
            "{}",
            out[0].snippet
        );
        assert!(out[0].snippet.contains("Frederic Edwin Church"));
        assert!(out[0].snippet.contains("4001×2692"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("image/jpeg"));
        assert!(out[0]
            .snippet
            .contains("https://commons.wikimedia.org/wiki/File:"));
        // The HTML in Artist/ImageDescription must be stripped, never passed to the agent.
        for r in &out {
            assert!(!r.snippet.contains('<'), "markup leaked: {}", r.snippet);
            assert!(!r.title.contains('<'));
            assert!(r.snippet.contains('×'), "dimensions missing: {}", r.snippet);
        }
    }

    #[test]
    fn wikicommons_empty_answer_is_empty() {
        // The captured no-results body is just {"batchcomplete":""}.
        assert!(parse_wikicommons(WIKICOMMONS_EMPTY, 10)
            .expect("parse")
            .is_empty());
    }

    #[test]
    fn wikicommons_api_error_is_reported() {
        let body = r#"{"error":{"code":"gsrsearch","info":"The search is broken"}}"#;
        assert!(matches!(
            parse_wikicommons(body, 5),
            Err(ProviderError::Parse(_))
        ));
    }

    #[test]
    fn iconify_icons_carry_set_author_licence_and_grid() {
        let out = parse_iconify(ICONIFY, 10).expect("parse captured Iconify body");
        assert_eq!(out.len(), 10);
        assert_eq!(out[0].title, "material-symbols:home — Material Symbols");
        assert_eq!(
            out[0].url,
            "https://api.iconify.design/material-symbols/home.svg"
        );
        assert!(out[0].snippet.contains("Google"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("Apache-2.0"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("24×24"), "{}", out[0].snippet);
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.ends_with(".svg"));
            assert!(!r.snippet.is_empty());
        }
    }

    #[test]
    fn iconify_empty_answer_is_empty() {
        assert!(parse_iconify(ICONIFY_EMPTY, 10).expect("parse").is_empty());
    }

    #[test]
    fn iconify_icons_without_set_metadata_are_dropped() {
        // A set missing from `collections` cannot be described (no licence), so it is not a
        // result. The known set survives.
        let body = r#"{"icons":["known:home","mystery:thing","known:house"],
            "collections":{"known":{"name":"Known","author":{"name":"A"},"license":{"spdx":"MIT"},"height":16}}}"#;
        let out = parse_iconify(body, 10).expect("parse");
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|r| r.url.contains("/known/")));
        assert!(out[1].snippet.contains("16×16"));
    }

    #[test]
    fn iconify_non_json_response_is_a_parse_error() {
        assert!(matches!(
            parse_iconify("<html>maintenance</html>", 5),
            Err(ProviderError::Parse(_))
        ));
    }

    #[test]
    fn request_urls_are_well_formed() {
        let q = query("red panda", 10);
        let url = Openverse::request_url(&q, 10);
        assert!(url.starts_with("https://api.openverse.org/v1/images/?"));
        assert!(url.contains("q=red+panda"));
        assert!(url.contains("page_size=10"));
        // Dead-link filtering is what makes the endpoint usable from here; it must survive.
        assert!(url.contains("filter_dead=false"));

        let url = Wikicommons::request_url(&q, 10);
        assert!(url.starts_with("https://commons.wikimedia.org/w/api.php?"));
        assert!(url.contains("generator=search"));
        assert!(url.contains("gsrsearch=red+panda"));
        assert!(url.contains("gsrnamespace=6"));
        assert!(url.contains("prop=imageinfo"));
        assert!(url.contains("extmetadata"));

        let url = Iconify::request_url(&q, Iconify::request_limit(10));
        assert!(url.starts_with("https://api.iconify.design/search?"));
        assert!(url.contains("query=red+panda"));
        // Iconify rounds up to 32; asking for less silently returns the same 32 icons.
        assert!(url.contains("limit=32"));
        assert_eq!(Iconify::request_limit(1), 32);
        assert_eq!(Iconify::request_limit(100), 200);
    }

    #[test]
    fn result_caps_are_honoured() {
        let out = parse_openverse(OPENVERSE, 1).expect("parse");
        assert_eq!(out.len(), 1);
        let out = parse_wikicommons(WIKICOMMONS, 2).expect("parse");
        assert_eq!(out.len(), 2);
        let out = parse_iconify(ICONIFY, 3).expect("parse");
        assert_eq!(out.len(), 3);
    }

    /// Live checks against the real endpoints through the real client. Ignored by default so
    /// the suite stays offline; run with `cargo test engine::providers::media::live --
    /// --ignored --nocapture` when changing an endpoint or a URL shape.
    mod live {
        use super::*;
        use crate::config::EngineCfg;
        use crate::engine::health::Health;
        use crate::engine::http::Http;
        use std::time::Instant;

        fn ctx() -> ProviderCtx {
            // The engine's 6 s per-provider deadline is tighter than some public APIs;
            // this check is about the adapter, so allow the source to answer.
            let cfg = EngineCfg {
                request_timeout_ms: 60_000,
                ..EngineCfg::default()
            };
            let http = Http::new(&cfg).expect("build http client");
            ProviderCtx {
                http: Arc::new(http),
                health: Arc::new(Health::default()),
                settings: Arc::new(cfg),
            }
        }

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

        async fn check(provider: Arc<dyn Provider>, text: &str) -> String {
            let started = Instant::now();
            let outcome = provider.search(&ctx(), &query(text, 5)).await;
            let elapsed = started.elapsed().as_millis();
            let summary = match outcome {
                Ok(results) => {
                    let first = results.first().map(|r| r.url.as_str()).unwrap_or("-");
                    format!(
                        "{}: ok {} results in {} ms (first: {first})",
                        provider.name(),
                        results.len(),
                        elapsed
                    )
                }
                Err(err) => format!(
                    "{}: error in {} ms ({})",
                    provider.name(),
                    elapsed,
                    err.reason()
                ),
            };
            println!("{summary}");
            summary
        }

        #[tokio::test]
        #[ignore = "live network check"]
        async fn openverse_live() {
            check(Arc::new(Openverse), "cat").await;
        }

        #[tokio::test]
        #[ignore = "live network check"]
        async fn wikicommons_live() {
            let summary = check(Arc::new(Wikicommons), "aurora borealis").await;
            assert!(summary.contains("ok"), "{summary}");
        }

        #[tokio::test]
        #[ignore = "live network check"]
        async fn iconify_live() {
            let summary = check(Arc::new(Iconify), "home").await;
            assert!(summary.contains("ok"), "{summary}");
        }
    }
}
