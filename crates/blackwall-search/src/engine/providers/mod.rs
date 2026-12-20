//! The provider contract.
//!
//! NeoSage's search engine is a set of independent provider adapters behind one trait.
//! A provider answers exactly one question — "what URLs does *this* source know about for
//! this query?" — and nothing here ranks across providers, caches, or decides policy.
//! That keeps adapters small, testable against captured fixtures, and independently
//! replaceable when one source changes its markup or starts challenging automation.
//!
//! Two rules shape the whole design:
//!
//! 1. **An adapter never blocks for longer than its share of the deadline.** The engine
//!    runs every provider concurrently under a hard timeout, so a source that hangs costs
//!    one index in `degraded` and no latency.
//! 2. **A block is data, not an exception.** When a source challenges the request the
//!    adapter says so with [`ProviderError::Blocked`], the engine records it, and the
//!    remaining providers still answer. An agent should never receive a confident-looking
//!    empty result when half the sources refused.

use async_trait::async_trait;
use std::fmt;
use std::sync::Arc;

pub mod code;
pub mod maps;
pub mod media;
pub mod news;
pub mod science;
pub mod web;
pub mod wiki;

/// What a provider is good at. Used for profile composition and for the diagnostics tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    /// General web index: SERP scrapes and open web-index APIs.
    Web,
    /// Encyclopedic and structured-fact sources.
    Reference,
    /// Source code, package registries, issue trackers.
    Code,
    /// Papers, preprints, citation graphs.
    Science,
    /// Threads and time-sensitive discussion.
    News,
    /// Audio, video, images, icons.
    Media,
    /// Places and geocoding.
    Maps,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Web => "web",
            Kind::Reference => "reference",
            Kind::Code => "code",
            Kind::Science => "science",
            Kind::News => "news",
            Kind::Media => "media",
            Kind::Maps => "maps",
        }
    }
}

/// What an adapter can do with the optional parts of a query.
///
/// The engine only passes what the adapter declares here, so a provider cannot silently
/// drop `freshness` or `include_domains` and return something that looks like an answer to
/// a narrower question.
#[derive(Debug, Clone, Copy)]
pub struct Caps {
    /// Honours `freshness` (day/week/month/year).
    pub freshness: bool,
    /// Honours a site restriction.
    pub domains: bool,
    /// Can return page text with the result.
    pub content: bool,
    /// How many results it will return at most, regardless of what the caller asked for.
    pub max_results: usize,
}

impl Default for Caps {
    fn default() -> Self {
        Self {
            freshness: false,
            domains: false,
            content: false,
            max_results: 10,
        }
    }
}

impl Caps {
    pub const fn new(freshness: bool, domains: bool, content: bool, max_results: usize) -> Self {
        Self {
            freshness,
            domains,
            content,
            max_results,
        }
    }
}

/// The query a provider adapter sees.
///
/// Deliberately plain data: adapters may not consult global state, so a fixture replay and
/// a live request take the same code path.
pub struct ProviderQuery<'a> {
    /// The query text, already normalised by the engine (no control characters, bounded
    /// length). Providers must not rewrite it into a different question.
    pub text: &'a str,
    pub freshness: Option<&'a str>,
    pub include_domains: Option<&'a str>,
    pub max_results: usize,
    pub include_content: bool,
    pub content_chars: usize,
}

impl ProviderQuery<'_> {
    /// Whether the adapter is allowed to spend a page fetch on content.
    pub fn wants_content(&self) -> bool {
        self.include_content && self.content_chars > 0
    }
}

/// One result, before cross-provider ranking.
#[derive(Debug, Clone)]
pub struct RawResult {
    pub title: String,
    /// Absolute URL. Must already be unwrapped from the provider's own redirector, because
    /// the engine dedupes on the real target and an agent cites the real target.
    pub url: String,
    pub snippet: String,
    /// Zero-based position within this provider's own result list.
    pub rank: usize,
    /// The provider's own relevance score, if it exposes one. Not comparable across
    /// providers; the engine only uses it when no provider returned ranks.
    pub score: Option<f64>,
    /// Page text, only when the adapter was asked for it and could obtain it.
    pub content: Option<String>,
    pub content_status: Option<String>,
}

impl RawResult {
    pub fn new(
        title: impl Into<String>,
        url: impl Into<String>,
        snippet: impl Into<String>,
        rank: usize,
    ) -> Self {
        Self {
            title: title.into(),
            url: url.into(),
            snippet: snippet.into(),
            rank,
            score: None,
            content: None,
            content_status: None,
        }
    }

    pub fn with_score(mut self, score: f64) -> Self {
        self.score = Some(score);
        self
    }
}

/// Why a provider produced no results.
///
/// The distinction matters: `Blocked` is a source that refused *us* and may work later or
/// through another route, `RateLimited` is our own politeness kicking in, and `Parse`
/// means the source answered but changed shape. An agent that reads `degraded` should be
/// able to tell "the web had nothing" from "we could not look".
#[derive(Debug, Clone)]
pub enum ProviderError {
    /// The source served a challenge, interstitials, or a redirect to a captcha.
    Blocked(String),
    /// The source told us to slow down.
    RateLimited { retry_after: Option<u64> },
    /// The source did not answer inside the deadline.
    Timeout,
    /// Non-success HTTP status that is not a block.
    Http { status: u16, detail: String },
    /// The source answered, but the body no longer contains what the adapter expects.
    Parse(String),
    /// The adapter was asked for a capability it does not have.
    #[allow(dead_code)] // part of the adapter error vocabulary; no shipped adapter needs it
    Unsupported(&'static str),
    /// Connection-level failure.
    Transport(String),
    /// The adapter is switched off, or a required credential is not configured.
    #[allow(dead_code)] // part of the adapter error vocabulary; no shipped adapter needs it
    Disabled(String),
}

impl ProviderError {
    /// Short, stable reason string used in the `degraded` array.
    pub fn reason(&self) -> String {
        match self {
            ProviderError::Blocked(detail) => format!("blocked: {detail}"),
            ProviderError::RateLimited { retry_after } => match retry_after {
                Some(s) => format!("rate limited (retry {s}s)"),
                None => "rate limited".to_string(),
            },
            ProviderError::Timeout => "timeout".to_string(),
            ProviderError::Http { status, detail } => {
                let detail = detail.split_whitespace().collect::<Vec<_>>().join(" ");
                if detail.is_empty() {
                    format!("http {status}")
                } else {
                    format!(
                        "http {status}: {}",
                        detail.chars().take(120).collect::<String>()
                    )
                }
            }
            ProviderError::Parse(detail) => format!("unparsable: {detail}"),
            ProviderError::Unsupported(cap) => format!("unsupported: {cap}"),
            ProviderError::Transport(detail) => format!("transport: {detail}"),
            ProviderError::Disabled(why) => format!("disabled: {why}"),
        }
    }

    /// Whether the engine should trip this provider's breaker. A block or a timeout says
    /// the source is unhealthy right now; a parse error says our adapter is stale, which a
    /// breaker cannot fix.
    pub fn trips_breaker(&self) -> bool {
        matches!(
            self,
            ProviderError::Blocked(_)
                | ProviderError::RateLimited { .. }
                | ProviderError::Timeout
                | ProviderError::Transport(_)
        )
    }
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason())
    }
}

impl std::error::Error for ProviderError {}

/// Everything an adapter is allowed to touch.
#[derive(Clone)]
pub struct ProviderCtx {
    pub http: Arc<crate::engine::http::Http>,
    pub health: Arc<crate::engine::health::Health>,
    /// Free-form runtime settings for credentialed or self-hosted providers, already
    /// filtered to this provider's name.
    #[allow(dead_code)] // adapters read policy from here; none of the shipped ones need it yet
    pub settings: Arc<crate::config::EngineCfg>,
}

/// A search source.
///
/// `name` is the public identifier used in configs, in the `engine` field of every result
/// and in `degraded` lines. It must be stable across releases: an agent's saved config
/// refers to it.
#[async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &'static str;

    fn kind(&self) -> Kind;

    /// Cross-provider ranking weight. A general web index that returns links is worth less
    /// than a source that returns the actual document, so API-backed providers default to
    /// slightly higher weight than SERP scrapes.
    fn weight(&self) -> f32 {
        1.0
    }

    fn caps(&self) -> Caps {
        Caps::default()
    }

    /// Minimum spacing between two requests to the same host owned by this provider, in
    /// milliseconds. 0 means "use the engine's global floor", which is never lowered: an
    /// adapter may only make its own source more polite, never less.
    fn min_interval_ms(&self) -> u64 {
        750
    }

    /// Optional transport timeout for this provider's requests, in milliseconds.
    ///
    /// `None` means "use `engine.request_timeout_ms`", which is the normal case and the only
    /// one most adapters should ever return. A source may declare a longer budget only when
    /// it is genuinely healthy but its backend is slow (large public API backends that answer
    /// in ten-plus seconds). The engine then raises that provider's own share of the search
    /// deadline to match, so it can answer instead of intermittently degenerating to
    /// `Timeout` — but never past the hard ceiling the engine imposes, and never for providers
    /// that leave this at `None`. This is not a way to paper over a dead host: a declared
    /// budget that is always exhausted is a broken adapter, and the breaker still trips.
    fn request_timeout_ms(&self) -> Option<u64> {
        None
    }

    /// Whether the provider needs a credential that may be absent. The engine reports such
    /// a provider as `disabled` instead of `degraded` when its env var is unset.
    fn credential_env(&self) -> Option<&'static str> {
        None
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError>;
}

/// Every provider the binary can load.
///
/// Order is irrelevant to ranking — the engine normalises by rank, not by arrival order —
/// but it is sorted so `providers` output is stable across machines.
pub fn catalog() -> Vec<Arc<dyn Provider>> {
    let mut all: Vec<Arc<dyn Provider>> = Vec::new();
    all.extend(web::catalog());
    all.extend(wiki::catalog());
    all.extend(code::catalog());
    all.extend(science::catalog());
    all.extend(news::catalog());
    all.extend(media::catalog());
    all.extend(maps::catalog());
    all.sort_by(|a, b| a.name().cmp(b.name()));
    all.dedup_by(|a, b| a.name() == b.name());
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_names_are_unique_and_nonempty() {
        let all = catalog();
        assert!(!all.is_empty(), "engine loaded no providers at all");
        let mut seen = std::collections::HashSet::new();
        for p in &all {
            assert!(!p.name().is_empty(), "provider with empty name");
            assert!(!p.name().contains('|'), "provider name must not contain |");
            assert!(
                p.caps().max_results > 0,
                "{} claims a zero result cap",
                p.name()
            );
            assert!(seen.insert(p.name()), "duplicate provider {}", p.name());
        }
    }

    #[test]
    fn every_provider_name_is_config_visible() {
        // A provider an agent cannot name in a profile may as well not exist.
        for p in catalog() {
            assert!(
                crate::config::is_known_engine(p.name()),
                "{} is not in the engine catalog's known set",
                p.name()
            );
        }
    }

    #[test]
    fn error_reasons_are_one_line() {
        let e = ProviderError::Http {
            status: 502,
            detail: "bad gateway\nwith newline".into(),
        };
        assert!(!e.reason().contains('\n'));
        assert!(!e.trips_breaker());
        assert!(ProviderError::Blocked("captcha".into()).trips_breaker());
        assert!(!ProviderError::Parse("markup changed".into()).trips_breaker());
    }
}
