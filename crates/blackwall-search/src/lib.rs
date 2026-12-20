#![allow(dead_code)]

pub mod cache;
pub mod config;
pub mod engine;
pub mod fetch;
pub mod rank;
pub mod text;

use futures::stream::{FuturesUnordered, StreamExt};
use lru::LruCache;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const PAGE_CACHE_CAP: usize = 64;
const PAGE_CACHE_TTL: Duration = Duration::from_secs(600);
const FETCH_TOP_TIMEOUT: Duration = Duration::from_millis(3200);

struct SearchRuntime {
    rt: tokio::runtime::Runtime,
    engine: Arc<engine::Engine>,
    fetcher: Arc<fetch::Fetcher>,
    cache: Arc<cache::Cache>,
    page_cache: Mutex<LruCache<String, (Instant, Arc<fetch::Page>)>>,
}

fn runtime() -> Result<&'static SearchRuntime, String> {
    static RT: OnceLock<Result<SearchRuntime, String>> = OnceLock::new();
    match RT.get_or_init(init_runtime) {
        Ok(r) => Ok(r),
        Err(e) => Err(e.clone()),
    }
}

fn init_runtime() -> Result<SearchRuntime, String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("search runtime init failed: {e}"))?;

    let mut cfg: config::Config = toml::from_str("").map_err(|e| format!("config init: {e}"))?;
    // Tuned for fast, bounded agentic tool calls inside Blackwall.
    cfg.engine.soft_timeout_ms = 2800;
    cfg.defaults.max_results = 6;
    cfg.fetch.timeout_ms = 8000;
    cfg.fetch.max_bytes = 2 * 1024 * 1024;
    cfg.fetch.respect_robots = true;

    let eng = Arc::new(engine::Engine::new(&cfg)?);
    let fetcher = Arc::new(fetch::Fetcher::new(
        cfg.fetch.timeout_ms,
        cfg.fetch.max_bytes,
        cfg.fetch.max_redirects,
        cfg.fetch.respect_robots,
    )?);
    let cache = Arc::new(cache::Cache::new(
        cfg.cache.entries.max(256),
        Duration::from_secs(cfg.cache.ttl_secs.max(120)),
        true,
        cfg.cache.max_bytes.max(8 * 1024 * 1024),
    ));
    let page_cache = Mutex::new(LruCache::new(
        NonZeroUsize::new(PAGE_CACHE_CAP).expect("non-zero"),
    ));

    Ok(SearchRuntime {
        rt,
        engine: eng,
        fetcher,
        cache,
        page_cache,
    })
}

async fn fetch_page_cached(sr: &SearchRuntime, url: &str) -> Result<Arc<fetch::Page>, String> {
    if let Ok(mut guard) = sr.page_cache.lock() {
        if let Some((at, page)) = guard.get(url) {
            if at.elapsed() < PAGE_CACHE_TTL {
                return Ok(Arc::clone(page));
            }
        }
    }
    let page = Arc::new(sr.fetcher.read(url).await?);
    if let Ok(mut guard) = sr.page_cache.lock() {
        guard.put(url.to_string(), (Instant::now(), Arc::clone(&page)));
    }
    Ok(page)
}

#[derive(Debug, Clone)]
pub struct SearchOptions<'a> {
    pub query: &'a str,
    pub max_results: usize,
    pub profile: Option<&'a str>,
    pub freshness: Option<&'a str>,
    pub domain: Option<&'a str>,
    pub fetch_top: usize,
    pub fetch_chars: usize,
}

impl<'a> SearchOptions<'a> {
    pub fn new(query: &'a str) -> Self {
        Self {
            query,
            max_results: 5,
            profile: None,
            freshness: None,
            domain: None,
            fetch_top: 1,
            fetch_chars: 1600,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SearchOutcome {
    pub text: String,
    pub count: usize,
    pub all_sources_failed: bool,
}

#[derive(Debug, Clone)]
struct CompactResult {
    title: String,
    url: String,
    snippet: String,
    source: String,
    excerpt: Option<String>,
}

pub fn normalize_profile(raw: Option<&str>) -> Option<&'static str> {
    let p = raw?.trim().to_ascii_lowercase();
    match p.as_str() {
        "" => None,
        "default" | "balanced" => Some("balanced"),
        "web" => Some("web"),
        "code" | "docs" => Some("code"),
        "science" | "papers" | "academic" => Some("science"),
        "news" => Some("news"),
        "reference" | "wiki" => Some("reference"),
        _ => None,
    }
}

pub fn normalize_freshness(raw: Option<&str>) -> Option<&'static str> {
    let f = raw?.trim().to_ascii_lowercase();
    match f.as_str() {
        "day" => Some("day"),
        "week" => Some("week"),
        "month" => Some("month"),
        "year" => Some("year"),
        _ => None,
    }
}

pub fn normalize_domain(raw: Option<&str>) -> Option<String> {
    let mut s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix("https://") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("http://") {
        s = rest;
    }
    if let Some((host, _)) = s.split_once('/') {
        s = host;
    }
    let cleaned = s.trim_end_matches('/').trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

fn dedupe_title_from_snippet(title: &str, snippet: &str) -> String {
    let clean_t = collapse_ws(title);
    let clean_s = collapse_ws(snippet);
    if clean_t.is_empty() || clean_s.is_empty() {
        return clean_s;
    }
    if clean_s.starts_with(&clean_t) {
        let rest = clean_s[clean_t.len()..].trim_start_matches([' ', '-', '—', '–', ':', '|', '.']);
        if !rest.is_empty() {
            return rest.to_string();
        }
        return String::new();
    }
    clean_s
}

fn compact_excerpt(s: &str) -> String {
    let mut out = Vec::new();
    let mut in_code = false;
    let mut short_buf: Vec<&str> = Vec::new();

    let flush_buf = |buf: &mut Vec<&str>, out: &mut Vec<String>| {
        if !buf.is_empty() {
            out.push(buf.join(" "));
            buf.clear();
        }
    };

    for raw in s.lines() {
        let trimmed = raw.trim();
        if trimmed.starts_with("```") {
            flush_buf(&mut short_buf, &mut out);
            in_code = !in_code;
            out.push(raw.to_string());
            continue;
        }
        if in_code {
            out.push(raw.to_string());
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        // Collapse fragmented inline tokens/dates emitted by sentence splitters.
        if trimmed.len() <= 28 && !trimmed.ends_with(':') {
            short_buf.push(trimmed);
            if short_buf.iter().map(|t| t.len() + 1).sum::<usize>() >= 90 {
                flush_buf(&mut short_buf, &mut out);
            }
        } else {
            flush_buf(&mut short_buf, &mut out);
            out.push(trimmed.to_string());
        }
    }
    flush_buf(&mut short_buf, &mut out);
    out.join("\n")
}

/// Extract exact CLI flags (`--foo-bar`), snake_case identifiers (`foo_bar`), or
/// hyphenated technical identifiers that should appear verbatim in search hits.
fn specific_query_terms(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in query.split_whitespace() {
        let tok = raw.trim_matches(|c: char| {
            matches!(c, '"' | '\'' | '`' | ',' | ';' | '(' | ')' | '[' | ']' | '?' | '!')
        });
        if tok.is_empty() || tok.len() < 4 {
            continue;
        }
        let is_flag = tok.starts_with("--") && tok.len() >= 4;
        let is_ident = tok.contains('_') && tok.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if is_flag || is_ident {
            let lower = tok.to_ascii_lowercase();
            if !out.contains(&lower) {
                out.push(lower);
            }
        }
    }
    out
}

fn missing_specific_terms(query: &str, items: &[CompactResult]) -> Vec<String> {
    if items.is_empty() {
        return Vec::new();
    }
    let terms = specific_query_terms(query);
    if terms.is_empty() {
        return Vec::new();
    }
    let mut haystack = String::new();
    for item in items {
        haystack.push_str(&item.title);
        haystack.push(' ');
        haystack.push_str(&item.url);
        haystack.push(' ');
        haystack.push_str(&item.snippet);
        haystack.push(' ');
        if let Some(ex) = &item.excerpt {
            haystack.push_str(ex);
            haystack.push(' ');
        }
    }
    let low_hay = haystack.to_ascii_lowercase();
    terms
        .into_iter()
        .filter(|t| {
            let bare = t.trim_start_matches('-');
            !low_hay.contains(t.as_str()) && (bare == t.as_str() || !low_hay.contains(bare))
        })
        .collect()
}

fn format_search_text(
    query: &str,
    items: &[CompactResult],
    degraded: &[String],
    all_failed: bool,
) -> String {
    let mut out = format!("Search \"{query}\" ({} results):\n", items.len());
    for (i, item) in items.iter().enumerate() {
        let num = i + 1;
        if item.source.is_empty() {
            out.push_str(&format!("{num}. {}\n", item.title));
        } else {
            out.push_str(&format!("{num}. {} [{}]\n", item.title, item.source));
        }
        out.push_str(&format!("   {}\n", item.url));
        if !item.snippet.is_empty() {
            out.push_str(&format!("   {}\n", item.snippet));
        }
        if let Some(excerpt) = &item.excerpt {
            let compact = compact_excerpt(excerpt);
            if !compact.trim().is_empty() {
                out.push_str("   Excerpt:\n");
                for line in compact.lines() {
                    out.push_str("   ");
                    out.push_str(line);
                    out.push('\n');
                }
            }
        }
    }

    if all_failed {
        out.push_str("\n[WARNING: All search providers failed (network or rate-limit). Do not guess or fabricate facts; tell the user lookup failed.]");
    } else if items.is_empty() {
        out.push_str("\n[0 results found.]");
    } else {
        let missing = missing_specific_terms(query, items);
        if !missing.is_empty() {
            out.push_str(&format!(
                "\n[WARNING: No result mentions {} verbatim. Do NOT extrapolate from similar names or guess—verify with web_fetch or tell the user it was not found.]",
                missing.join(", ")
            ));
        }
        if !degraded.is_empty() && items.len() < 2 {
            out.push_str(&format!("\n[Degraded sources: {}]", degraded.join(", ")));
        }
    }
    out.trim_end().to_string()
}

fn format_window_text(page: &fetch::Page, query: Option<&str>, offset: usize, budget: usize) -> String {
    let total = page.text.chars().count();
    let window = fetch::passage_window(&page.text, query, budget, offset);
    let end = window.start + window.text.chars().count();

    let mut out = String::new();
    if !page.title.is_empty() {
        out.push_str(&format!("Title: {}\n", page.title));
    }
    out.push_str(&format!("URL: {}\n\n{}", page.url, window.text));
    if let Some(next) = window.next {
        out.push_str(&format!(
            "\n\n[chars {}..{} of {total}; pass offset={next} to continue]",
            window.start, end
        ));
    }
    if page.text.trim().len() < 120 {
        out.push_str(
            "\n[Note: minimal static text extracted — page may require JavaScript; try another source URL.]",
        );
    }
    out
}

async fn fetch_top_excerpts(
    sr: &SearchRuntime,
    items: &mut [CompactResult],
    query: &str,
    fetch_top: usize,
    fetch_chars: usize,
) {
    let target = fetch_top.min(items.len());
    if target == 0 {
        return;
    }
    let candidate_count = (fetch_top + 2).min(items.len());
    let mut urls: Vec<(usize, String)> = Vec::with_capacity(candidate_count);
    for (idx, item) in items.iter().enumerate().take(candidate_count) {
        if !item.url.is_empty() {
            urls.push((idx, item.url.clone()));
        }
    }

    let fetched = tokio::time::timeout(FETCH_TOP_TIMEOUT, async {
        let mut futs = FuturesUnordered::new();
        for (idx, url) in urls {
            futs.push(async move {
                let res = fetch_page_cached(sr, &url).await;
                (idx, res)
            });
        }
        let mut good: HashMap<usize, String> = HashMap::new();
        while let Some((idx, res)) = futs.next().await {
            if let Ok(page) = res {
                if page.text.trim().len() >= 180 {
                    let excerpt = fetch::passage(&page.text, Some(query), fetch_chars);
                    if !excerpt.trim().is_empty() {
                        good.insert(idx, excerpt);
                    }
                }
            }
        }
        good
    })
    .await;

    let Ok(good) = fetched else {
        return;
    };

    let mut applied = 0usize;
    for (idx, item) in items.iter_mut().enumerate() {
        if applied >= target {
            break;
        }
        if let Some(excerpt) = good.get(&idx) {
            item.excerpt = Some(excerpt.clone());
            applied += 1;
        }
    }
}

/// Run an in-process metasearch and return a compact plain-text result for LLM tool output.
pub fn search_formatted(opts: &SearchOptions<'_>) -> Result<SearchOutcome, String> {
    let q_trimmed = opts.query.trim();
    if q_trimmed.is_empty() {
        return Err("query must not be empty".into());
    }
    let limit = opts.max_results.clamp(1, 10);
    let prof = normalize_profile(opts.profile);
    let freshness = normalize_freshness(opts.freshness);
    let domain = normalize_domain(opts.domain);
    let fetch_top = opts.fetch_top.min(2);
    let fetch_chars = opts.fetch_chars.clamp(400, 4000);

    let cache_key = format!(
        "ws|{limit}|{}|{}|{}|{q_trimmed}",
        prof.unwrap_or("balanced"),
        freshness.unwrap_or(""),
        domain.as_deref().unwrap_or("")
    );

    let sr = runtime()?;
    let raw = sr.rt.block_on(sr.cache.get_or_load_when(
        cache_key,
        || async {
            let q = engine::Query {
                text: q_trimmed,
                engines: &[],
                profile: prof,
                include_domains: domain.as_deref(),
                max_results: limit,
                freshness,
                include_content: false,
                content_chars: 0,
            };
            sr.engine.search(&q).await
        },
        |raw_json| {
            serde_json::from_str::<Value>(raw_json)
                .map(|v| {
                    !v.get("all_sources_failed")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(false)
                })
                .unwrap_or(false)
        },
    ))?;
    let parsed: Value = serde_json::from_str(&raw).map_err(|e| format!("bad search json: {e}"))?;

    let mut items: Vec<CompactResult> = parsed
        .get("results")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .take(limit)
                .map(|r| {
                    let title = r.get("title").and_then(|v| v.as_str()).unwrap_or("");
                    let url = r.get("url").and_then(|v| v.as_str()).unwrap_or("");
                    let snippet = r.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                    let source = r.get("engine").and_then(|v| v.as_str()).unwrap_or("");
                    CompactResult {
                        title: collapse_ws(title),
                        url: url.trim().to_string(),
                        snippet: dedupe_title_from_snippet(title, snippet),
                        source: source.to_string(),
                        excerpt: None,
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    if fetch_top > 0 && !items.is_empty() {
        sr.rt.block_on(fetch_top_excerpts(
            sr,
            &mut items,
            q_trimmed,
            fetch_top,
            fetch_chars,
        ));
    }

    let degraded: Vec<String> = parsed
        .get("degraded")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let all_failed = parsed
        .get("all_sources_failed")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let text = format_search_text(q_trimmed, &items, &degraded, all_failed);
    Ok(SearchOutcome {
        text,
        count: items.len(),
        all_sources_failed: all_failed,
    })
}

/// Fetch a URL (with LRU caching) and return a focused passage window with offset pagination.
pub fn web_fetch_window(
    url: &str,
    query: Option<&str>,
    offset: usize,
    max_chars: usize,
) -> Result<String, String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err("url must not be empty".into());
    }
    let budget = max_chars.clamp(400, 10_000);
    let sr = runtime()?;
    let page = sr.rt.block_on(fetch_page_cached(sr, trimmed))?;
    Ok(format_window_text(&page, query, offset, budget))
}

/// Run an in-process metasearch across API-first + web providers.
/// Kept for compatibility with callers expecting JSON.
pub fn web_search(
    query: &str,
    max_results: usize,
    profile: Option<&str>,
) -> Result<Value, String> {
    let opts = SearchOptions {
        query,
        max_results,
        profile,
        freshness: None,
        domain: None,
        fetch_top: 0,
        fetch_chars: 2200,
    };
    let outcome = search_formatted(&opts)?;
    Ok(json!({
        "query": query.trim(),
        "count": outcome.count,
        "text": outcome.text,
        "all_sources_failed": outcome.all_sources_failed,
    }))
}

/// Fetch a URL and extract readable text (optionally selecting the passage matching `query`).
pub fn web_fetch(url: &str, query: Option<&str>, max_chars: usize) -> Result<String, String> {
    web_fetch_window(url, query, 0, max_chars)
}

/// Probe live health across all compiled-in search providers.
pub fn probe_live() -> Result<Value, String> {
    let sr = runtime()?;
    Ok(sr.rt.block_on(sr.engine.probe(true)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_aliases_normalize() {
        assert_eq!(normalize_profile(Some("default")), Some("balanced"));
        assert_eq!(normalize_profile(Some("docs")), Some("code"));
        assert_eq!(normalize_profile(Some("papers")), Some("science"));
        assert_eq!(normalize_profile(Some("academic")), Some("science"));
        assert_eq!(normalize_profile(Some("wiki")), Some("reference"));
        assert_eq!(normalize_profile(Some("  NEWS ")), Some("news"));
        assert_eq!(normalize_profile(Some("")), None);
        assert_eq!(normalize_profile(Some("unknown")), None);
        assert_eq!(normalize_profile(None), None);
    }

    #[test]
    fn freshness_validates_known_buckets() {
        assert_eq!(normalize_freshness(Some("day")), Some("day"));
        assert_eq!(normalize_freshness(Some(" WEEK ")), Some("week"));
        assert_eq!(normalize_freshness(Some("month")), Some("month"));
        assert_eq!(normalize_freshness(Some("year")), Some("year"));
        assert_eq!(normalize_freshness(Some("decade")), None);
        assert_eq!(normalize_freshness(Some("")), None);
    }

    #[test]
    fn domain_normalization_strips_scheme_and_path() {
        assert_eq!(
            normalize_domain(Some("https://Docs.RS/tokio/latest/")),
            Some("docs.rs".into())
        );
        assert_eq!(
            normalize_domain(Some("http://rust-lang.org/")),
            Some("rust-lang.org".into())
        );
        assert_eq!(normalize_domain(Some("   ")), None);
        assert_eq!(normalize_domain(None), None);
    }

    #[test]
    fn compact_formatting_dedupes_title_and_emits_notices() {
        let items = vec![CompactResult {
            title: "Rust Releases".into(),
            url: "https://blog.rust-lang.org/".into(),
            snippet: dedupe_title_from_snippet(
                "Rust Releases",
                "Rust Releases -   Announcing Rust   1.90  ",
            ),
            source: "brave".into(),
            excerpt: Some("Line A\nLine B".into()),
        }];
        let txt = format_search_text("rust latest", &items, &["bing: timeout".into()], false);
        assert!(txt.contains("Search \"rust latest\" (1 results):"));
        assert!(txt.contains("1. Rust Releases [brave]"));
        assert!(txt.contains("   Announcing Rust 1.90"));
        assert!(txt.contains("   Excerpt:\n   Line A Line B"));
        assert!(txt.contains("[Degraded sources: bing: timeout]"));

        let empty = format_search_text("missing thing", &[], &[], false);
        assert!(empty.contains("[0 results found.]"));

        let failed = format_search_text("anything", &[], &[], true);
        assert!(failed.contains("All search providers failed"));
    }

    #[test]
    fn format_window_text_paginates_and_warns_on_tiny_page() {
        let long_text = "alpha beta gamma delta epsilon ".repeat(40);
        let page = fetch::Page {
            url: "https://example.com/doc".into(),
            fragment: None,
            title: "Doc".into(),
            text: long_text,
            truncated: false,
        };
        let first = format_window_text(&page, None, 0, 200);
        assert!(first.starts_with("Title: Doc\nURL: https://example.com/doc\n\n"));
        assert!(first.contains("pass offset=200 to continue"));

        let second = format_window_text(&page, None, 200, 200);
        assert!(second.contains("[chars 200..400 of "));

        let tiny = fetch::Page {
            url: "https://spa.example.com".into(),
            fragment: None,
            title: String::new(),
            text: "Loading...".into(),
            truncated: false,
        };
        let tiny_out = format_window_text(&tiny, None, 0, 1000);
        assert!(tiny_out.contains("minimal static text extracted"));
    }

    #[test]
    fn missing_specific_terms_warns_when_exact_flag_or_ident_absent() {
        let similar = vec![CompactResult {
            title: "llama-cpp-turboquant".into(),
            url: "https://github.com/example/turboquant".into(),
            snippet: "Supports turbo2, turbo3, turbo4 KV cache quantization.".into(),
            source: "brave".into(),
            excerpt: None,
        }];
        let txt = format_search_text("llama-server --turbo-quant-v9 flag", &similar, &[], false);
        assert!(txt.contains("No result mentions --turbo-quant-v9 verbatim"));

        let exact = vec![CompactResult {
            title: "Config docs".into(),
            url: "https://docs.rs/demo".into(),
            snippet: "Pass --turbo-quant-v9 to enable experimental mode.".into(),
            source: "docs.rs".into(),
            excerpt: None,
        }];
        let txt_ok = format_search_text("llama-server --turbo-quant-v9 flag", &exact, &[], false);
        assert!(!txt_ok.contains("No result mentions"));
    }

    #[test]
    fn compact_excerpt_joins_fragmented_lines_and_keeps_code() {
        let raw = "Nov.\n\n27\n\nAnnouncing Rust 1.\n\n100.\n\n1\n\n```\nfn main() {\n    let x = 1;\n}\n```";
        let compact = compact_excerpt(raw);
        assert!(compact.contains("Nov. 27 Announcing Rust 1. 100. 1"));
        assert!(compact.contains("```\nfn main() {\n    let x = 1;\n}\n```"));
    }
}