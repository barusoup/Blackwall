//! NeoSage's own search engine.
//!
//! This module replaces the external RustXNG process that NeoSage used to depend on. The
//! design goals, in order:
//!
//! 1. **One binary, no daemon.** Providers are adapters in this process, reached
//!    concurrently. There is no second service to install, version, configure, or keep
//!    running, and no HTTP hop between an agent's question and the sources.
//! 2. **A block is not an outage.** Every provider is independently timed out, health
//!    tracked and circuit broken. A source that challenges us is reported in `degraded`;
//!    the others still answer, and the caller is told the difference between "nothing
//!    exists" and "we could not look".
//! 3. **Polite by construction.** Per-provider request floors, jitter, browser-shaped
//!    headers and cookie continuity (see [`http`]) mean the engine does not behave like a
//!    scraper, which is the actual reason search front-ends block clients.
//! 4. **Rank, don't dump.** Fusion is RRF over provider ranks plus domain quality, capped
//!    per provider and per host, so one site cannot fill the answer (see [`merge`]).
//!
//! The public entry point, [`Engine::search`], returns the same JSON shape the rest of the
//! server already consumes, so ranking, enrichment, passage selection and the `research`
//! loop above it were not rewritten to accommodate this change.

pub mod health;
pub mod http;
pub mod merge;
pub mod parse;
pub mod providers;
pub mod query;

use crate::config::{Config, EngineCfg};
use crate::engine::health::Health;
use crate::engine::http::Http;
use crate::engine::providers::{Provider, ProviderCtx, ProviderError, ProviderQuery};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

/// Absolute ceiling for one search's wall-clock budget.
///
/// A provider that declares a longer transport budget (`Provider::request_timeout_ms`) is
/// allowed to raise the search's budget up to this, so a healthy-but-slow API can answer.
/// It exists so no single declaration can make an agent wait for minutes.
const MAX_SEARCH_BUDGET: Duration = Duration::from_secs(30);

/// The query the engine is asked to run.
///
/// `engines` is an explicit provider filter; empty means "the profile decides". `profile`
/// names a configured profile; `None` means the default profile. Both may be set — the
/// intersection is used, so a caller can restrict a profile to one source for a retry.
pub struct Query<'a> {
    pub text: &'a str,
    pub engines: &'a [String],
    pub profile: Option<&'a str>,
    pub include_domains: Option<&'a str>,
    pub max_results: usize,
    pub freshness: Option<&'a str>,
    pub include_content: bool,
    pub content_chars: usize,
}

pub struct Engine {
    http: Arc<Http>,
    health: Arc<Health>,
    providers: Vec<Arc<dyn Provider>>,
    profiles: std::collections::BTreeMap<String, Vec<String>>,
    cfg: EngineCfg,
    permits: Arc<Semaphore>,
}

/// One provider's outcome inside a search, kept so the diagnostics and the `degraded` line
/// are built from the same facts.
struct Outcome {
    name: &'static str,
    weight: f32,
    elapsed_ms: u64,
    results: Vec<providers::RawResult>,
    error: Option<ProviderError>,
    skipped: Option<&'static str>,
}

impl Engine {
    pub fn new(cfg: &Config) -> Result<Self, String> {
        let catalog = providers::catalog();
        if catalog.is_empty() {
            return Err("no search providers are compiled in".into());
        }
        // Fail closed on a typo in `engine.disabled`: silently ignoring it would leave a
        // provider the operator believes is off still sending requests.
        for name in &cfg.engine.disabled {
            if !catalog.iter().any(|p| p.name() == name.as_str()) {
                return Err(format!(
                    "engine.disabled names {name:?}, which is not a provider (have: {})",
                    catalog
                        .iter()
                        .map(|p| p.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
        Self::build(cfg, catalog)
    }

    /// Build an engine from an explicit provider list.
    ///
    /// Public only inside the crate's test build so the `search` contract can be exercised
    /// with deterministic fake providers; the catalog path is the only production one.
    #[cfg(test)]
    pub(crate) fn with_providers(
        cfg: &Config,
        providers: Vec<Arc<dyn Provider>>,
    ) -> Result<Self, String> {
        Self::build(cfg, providers)
    }

    fn build(cfg: &Config, providers: Vec<Arc<dyn Provider>>) -> Result<Self, String> {
        let http = Arc::new(Http::new(&cfg.engine)?);
        // A provider that declares a longer transport budget gets it applied per request;
        // the client-wide timeout stays the fast default for everyone else.
        for provider in &providers {
            if let Some(ms) = provider.request_timeout_ms() {
                http.set_request_timeout(provider.name(), Duration::from_millis(ms.max(1)));
            }
        }
        let health = Arc::new(Health::new());
        Ok(Self {
            http,
            health,
            providers,
            profiles: cfg.profiles.clone(),
            cfg: cfg.engine.clone(),
            permits: Arc::new(Semaphore::new(cfg.engine.max_concurrent.max(1))),
        })
    }

    pub fn provider_names(&self) -> Vec<&'static str> {
        self.providers.iter().map(|p| p.name()).collect()
    }

    pub fn health_snapshot(&self) -> Value {
        self.health.snapshot(&self.provider_names())
    }

    /// The profiles as configured, with the providers each one actually enables.
    pub fn profile_report(&self) -> Value {
        let mut out = serde_json::Map::new();
        for (name, list) in &self.profiles {
            let resolved: Vec<&str> = list
                .iter()
                .map(String::as_str)
                .filter(|n| !self.cfg.disabled.iter().any(|d| d == n))
                .collect();
            out.insert(name.clone(), json!(resolved));
        }
        Value::Object(out)
    }

    /// Which providers a query will actually use. Exposed for the `providers` tool so an
    /// agent can see routing rather than guess at it.
    #[allow(dead_code)] // diagnostics surface; the MCP tool reports selection state instead
    pub fn route(&self, q: &Query<'_>) -> Vec<&'static str> {
        self.select(q).into_iter().map(|p| p.name()).collect()
    }

    fn select(&self, q: &Query<'_>) -> Vec<Arc<dyn Provider>> {
        let enabled: Vec<Arc<dyn Provider>> = self
            .providers
            .iter()
            .filter(|p| !self.cfg.disabled.iter().any(|d| d == p.name()))
            .cloned()
            .collect();

        // An explicit engine filter wins outright: a caller asking for one source is doing
        // a targeted retry, not asking for a better-ranked general search.
        if !q.engines.is_empty() {
            let chosen: Vec<Arc<dyn Provider>> = enabled
                .iter()
                .filter(|p| q.engines.iter().any(|e| e == p.name()))
                .cloned()
                .collect();
            if !chosen.is_empty() {
                return chosen;
            }
        }

        let profile_name = q
            .profile
            .filter(|p| self.profiles.contains_key(*p))
            .map(str::to_string)
            .or_else(|| {
                // fall back to a profile literally named "balanced", then to everything
                if self.profiles.contains_key("balanced") {
                    Some("balanced".to_string())
                } else {
                    None
                }
            });

        let mut chosen: Vec<Arc<dyn Provider>> = match &profile_name {
            Some(name) => {
                let list = &self.profiles[name];
                enabled
                    .iter()
                    .filter(|p| list.iter().any(|n| n == p.name()))
                    .cloned()
                    .collect()
            }
            None => enabled.clone(),
        };

        // Adaptive routing: add the sources the query's shape suggests. Additive only, and
        // bounded, so a misclassification costs one concurrent request rather than a
        // different answer.
        if self.cfg.auto_route {
            let mut budget = self.cfg.auto_route_budget;
            for kind in query::detect_kinds(q.text) {
                for p in &enabled {
                    if budget == 0 {
                        break;
                    }
                    // Never auto-add a source that asked for a longer budget than the
                    // interactive target: those are opted into by naming a profile, not
                    // inferred from a word in the query. Otherwise a query containing
                    // "journal" would silently add a 20-second API to a 2.6-second search.
                    if p.request_timeout_ms().is_some() {
                        continue;
                    }
                    if p.kind() == kind && !chosen.iter().any(|c| c.name() == p.name()) {
                        chosen.push(p.clone());
                        budget -= 1;
                    }
                }
            }
        }
        chosen
    }

    /// Run a search and return the engine's JSON result envelope.
    ///
    /// The shape is stable and is what the rest of the server consumes:
    /// `{query, results:[{title,url,snippet,engine,content?,content_status?}], count, degraded}`.
    pub async fn search(&self, q: &Query<'_>) -> Result<String, String> {
        let text = query::prepare(q.text);
        if text.is_empty() {
            return Err("search: the query is empty after normalisation".into());
        }
        let selected = self.select(q);
        if selected.is_empty() {
            return Err(format!(
                "search: no provider is enabled for profile {:?}{}",
                q.profile.unwrap_or("(default)"),
                if q.engines.is_empty() {
                    String::new()
                } else {
                    format!(" with engines {}", q.engines.join(","))
                }
            ));
        }

        let per_provider = self.cfg.per_provider_results.max(q.max_results).min(30);
        // One wall-clock budget for the whole fan-out. A per-provider timeout alone is not
        // enough: providers queued behind the concurrency semaphore would each start their
        // own deadline later, so N slow providers could take N/concurrency × timeout. The
        // budget covers the queue wait and the request together.
        //
        // A provider that declares `request_timeout_ms` is one the adapter author says is
        // worth waiting for (see the trait method): its declaration raises this search's
        // budget, up to a hard ceiling, so a healthy-but-slow API can answer instead of
        // intermittently timing out. Providers that leave it at `None` behave exactly as
        // before.
        let global_budget = Duration::from_millis(self.cfg.timeout_ms.max(500));
        let mut budget = global_budget;
        for provider in &selected {
            if let Some(ms) = provider.request_timeout_ms() {
                budget = budget.max(Duration::from_millis(ms).min(MAX_SEARCH_BUDGET));
            }
        }
        let hard_deadline = Instant::now() + budget;
        // How long a search is willing to sit in a provider's politeness queue before it
        // gives up on that source *for this round*. Anything longer is deferred, not waited
        // on: a search that has to sleep 4 s to re-use a source it queried 4 s ago is worse
        // than a search that uses the other sources and asks this one next time.
        let configured_pace_wait = Duration::from_millis(self.cfg.max_pace_wait_ms);
        // The exception is when almost nothing is ready. An agent that issues three searches
        // in ten seconds would otherwise get the third answered from whatever happened to be
        // outside its floor — and in the worst case from nothing at all. Waiting a bounded
        // amount is strictly better than answering from an artificially small source set, so
        // the tolerance widens when fewer than two sources are immediately available. The
        // cap is still the search budget, so this cannot become an unbounded sleep.
        let mut ready = 0usize;
        for provider in &selected {
            if self.http.wait_before(provider.name()).await <= configured_pace_wait {
                ready += 1;
            }
        }
        let max_pace_wait = if ready >= 2 {
            configured_pace_wait
        } else {
            Duration::from_millis(3_000).min(budget)
        };
        let ctx = ProviderCtx {
            http: self.http.clone(),
            health: self.health.clone(),
            settings: Arc::new(self.cfg.clone()),
        };

        // Two lanes. The fast lane is every source with no declared budget: it is collected
        // until the interactive target (`soft_timeout_ms`), then whatever has not answered is
        // dropped and reported as deferred. A single lagging provider used to set the whole
        // search's latency, which is the difference between a tool an agent uses and one it
        // avoids. The patient lane is sources whose adapter declared a longer budget because
        // the API is genuinely slow but worth having; those are awaited to their own limit.
        let soft_deadline =
            Instant::now() + Duration::from_millis(self.cfg.soft_timeout_ms.max(300));
        let mut fast: futures::stream::FuturesUnordered<_> =
            futures::stream::FuturesUnordered::new();
        let mut patient: futures::stream::FuturesUnordered<_> =
            futures::stream::FuturesUnordered::new();
        let mut all_names: Vec<&'static str> = Vec::with_capacity(selected.len());
        for provider in selected {
            let is_patient = provider.request_timeout_ms().is_some();
            all_names.push(provider.name());
            let ctx = ctx.clone();
            let permits = self.permits.clone();
            let query = text.clone();
            let fut = async move {
                let name = provider.name();
                // A declared transport budget also bounds this provider's own share of the
                // search deadline; `min` with the global deadline keeps the total bounded.
                let provider_budget = provider
                    .request_timeout_ms()
                    .map(|ms| Duration::from_millis(ms).min(MAX_SEARCH_BUDGET))
                    .unwrap_or(global_budget);
                let own_deadline = Instant::now() + provider_budget;
                let effective_deadline = hard_deadline.min(own_deadline);
                if ctx.health.is_open(name) {
                    return Outcome {
                        name,
                        weight: provider.weight(),
                        elapsed_ms: 0,
                        results: Vec::new(),
                        error: None,
                        skipped: Some("circuit open after repeated blocks"),
                    };
                }
                let remaining = effective_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Outcome {
                        name,
                        weight: provider.weight(),
                        elapsed_ms: 0,
                        results: Vec::new(),
                        error: None,
                        skipped: Some("search deadline exhausted before it started"),
                    };
                }
                let _permit = match tokio::time::timeout(remaining, permits.acquire()).await {
                    Ok(Ok(permit)) => permit,
                    Ok(Err(_)) => {
                        return Outcome {
                            name,
                            weight: provider.weight(),
                            elapsed_ms: 0,
                            results: Vec::new(),
                            error: None,
                            skipped: Some("engine shutting down"),
                        }
                    }
                    Err(_) => {
                        // The queue, not this source, ran out of time: no request was sent,
                        // so this is a skipped provider rather than a health failure.
                        return Outcome {
                            name,
                            weight: provider.weight(),
                            elapsed_ms: 0,
                            results: Vec::new(),
                            error: None,
                            skipped: Some("search deadline exhausted while queued"),
                        };
                    }
                };
                let remaining = effective_deadline.saturating_duration_since(Instant::now());
                // Pace-aware scheduling. A source we asked less than its politeness floor ago
                // is *not* worth waiting for: the wait would be charged to this search's
                // deadline, so one recent query would make every following search slow. Skip
                // it for this round (it will be ready next time, which also rotates the
                // source mix) unless the wait is short enough to absorb.
                let pace_wait = ctx.http.wait_before(name).await;
                if pace_wait > max_pace_wait {
                    return Outcome {
                        name,
                        weight: provider.weight(),
                        elapsed_ms: 0,
                        results: Vec::new(),
                        error: None,
                        skipped: Some("paced: next allowed request is later"),
                    };
                }
                let pquery = ProviderQuery {
                    text: &query,
                    freshness: q.freshness,
                    include_domains: q.include_domains,
                    max_results: per_provider.min(provider.caps().max_results),
                    include_content: q.include_content && provider.caps().content,
                    content_chars: q.content_chars,
                };
                let started = Instant::now();
                // Hard per-provider deadline, bounded by what is left of the search budget:
                // one source that hangs must not set the floor for the whole search.
                let outcome = tokio::time::timeout(remaining, provider.search(&ctx, &pquery)).await;
                let elapsed_ms = started.elapsed().as_millis() as u64;
                match outcome {
                    Ok(Ok(results)) => {
                        ctx.health.note_success(name, started.elapsed());
                        Outcome {
                            name,
                            weight: provider.weight(),
                            elapsed_ms,
                            results,
                            error: None,
                            skipped: None,
                        }
                    }
                    Ok(Err(error)) => {
                        let blocked = matches!(
                            error,
                            ProviderError::Blocked(_) | ProviderError::RateLimited { .. }
                        );
                        // When a source states how long to wait, believe it: push its next
                        // allowed request out instead of asking again in a moment.
                        if let ProviderError::RateLimited {
                            retry_after: Some(secs),
                        } = &error
                        {
                            ctx.http
                                .penalize(name, Duration::from_secs((*secs).clamp(1, 900)))
                                .await;
                        }
                        ctx.health.note_failure(
                            name,
                            &error.reason(),
                            error.trips_breaker(),
                            blocked,
                        );
                        Outcome {
                            name,
                            weight: provider.weight(),
                            elapsed_ms,
                            results: Vec::new(),
                            error: Some(error),
                            skipped: None,
                        }
                    }
                    Err(_) => {
                        let error = ProviderError::Timeout;
                        ctx.health.note_failure(
                            name,
                            &error.reason(),
                            error.trips_breaker(),
                            false,
                        );
                        Outcome {
                            name,
                            weight: provider.weight(),
                            elapsed_ms,
                            results: Vec::new(),
                            error: Some(error),
                            skipped: None,
                        }
                    }
                }
            };
            if is_patient {
                patient.push(fut);
            } else {
                fast.push(fut);
            }
        }

        // Drain the fast lane until it is empty or the interactive target elapses. Dropping
        // the stream cancels whatever is still in flight: those requests are abandoned, not
        // reported as failures, because we chose not to wait for them.
        use futures::StreamExt;
        let mut outcomes: Vec<Outcome> = Vec::with_capacity(all_names.len());
        loop {
            let remaining = soft_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, fast.next()).await {
                Ok(Some(outcome)) => outcomes.push(outcome),
                Ok(None) => break,
                Err(_) => break,
            }
        }
        if !patient.is_empty() {
            // The declared budget is the adapter's promise; the ceiling keeps a pathological
            // source from holding a search open indefinitely.
            let cap = MAX_SEARCH_BUDGET.saturating_sub(soft_deadline.elapsed());
            let _ = tokio::time::timeout(cap, async {
                while let Some(outcome) = patient.next().await {
                    outcomes.push(outcome);
                }
            })
            .await;
        }
        // Report the sources that were cut for latency, so the caller can see the search was
        // bounded rather than the source being broken.
        {
            let answered: std::collections::HashSet<&'static str> =
                outcomes.iter().map(|o| o.name).collect();
            for name in &all_names {
                if !answered.contains(name) {
                    outcomes.push(Outcome {
                        name,
                        weight: 1.0,
                        elapsed_ms: 0,
                        results: Vec::new(),
                        error: None,
                        skipped: Some("deferred: still answering at the interactive deadline"),
                    });
                }
            }
        }
        // Stable order, so two identical searches produce identical envelopes.
        outcomes.sort_by_key(|o| o.name);

        // A provider that answers but slowly is demoted rather than dropped: still better
        // than nothing when it is the only source that had the page.
        let contributions: Vec<merge::Contribution> = outcomes
            .iter()
            .filter(|o| !o.results.is_empty())
            .map(|o| merge::Contribution {
                engine: o.name,
                weight: o.weight * (1.0 - self.health.latency_penalty(o.name)),
                results: o.results.clone(),
            })
            .collect();

        // Keyword-shaped queries with a wide result list get shorter snippets: the same
        // token budget spread over more rows tells an agent more.
        let snippet_cap = if q.max_results > 5 { 320 } else { 420 };
        let terms = crate::text::tokens(&text);
        let mut results = merge::fuse_ranked(&contributions, q.max_results, snippet_cap, &terms);

        // Honour a site restriction here when the provider could not: the caller asked a
        // narrower question than the provider answered, and returning the wider set would
        // be answering a different question.
        if let Some(domain) = q.include_domains {
            let want = domain.to_ascii_lowercase();
            results.retain(|r| {
                r.get("url")
                    .and_then(Value::as_str)
                    .map(|u| {
                        reqwest::Url::parse(u)
                            .ok()
                            .and_then(|p| p.host_str().map(|h| h.to_ascii_lowercase()))
                            .is_some_and(|h| h == want || h.ends_with(&format!(".{want}")))
                    })
                    .unwrap_or(false)
            });
        }

        let mut degraded: Vec<String> = outcomes
            .iter()
            .filter_map(|o| {
                if let Some(error) = &o.error {
                    return Some(format!("{}: {}", o.name, error.reason()));
                }
                // A provider deferred for pacing or latency is not degraded: it answered
                // recently or is simply slow this round. Listing those would train an agent
                // to read "degraded" as noise, and it is the field it most needs to trust.
                match o.skipped {
                    Some(why)
                        if why.starts_with("paced:")
                            || why.starts_with("deferred:")
                            || why.starts_with("circuit open") =>
                    {
                        None
                    }
                    Some(why) => Some(format!("{}: {}", o.name, why)),
                    None => None,
                }
            })
            .collect();
        degraded.sort();
        // Providers whose breaker is open get their own list rather than a repeated
        // "circuit open" line in `degraded`. A source that is paused for a cooldown did not
        // fail in this search — it failed a minute ago — and conflating the two makes a
        // healthy search look broken.
        let mut paused: Vec<&'static str> = outcomes
            .iter()
            .filter(|o| o.skipped.is_some_and(|why| why.starts_with("circuit open")))
            .map(|o| o.name)
            .collect();
        paused.sort_unstable();

        let mut out = json!({
            "query": text,
            "results": results,
            "count": results.len(),
            "degraded": degraded,
            "paused": paused,
            "providers": outcomes
                .iter()
                .map(|o| json!({
                    "name": o.name,
                    "ms": o.elapsed_ms,
                    "hits": o.results.len(),
                    "error": o.error.as_ref().map(|e| e.reason()),
                    "skipped": o.skipped,
                }))
                .collect::<Vec<_>>(),
        });
        // A search where every provider was skipped or errored is not an empty web; say so
        // explicitly so an agent does not conclude "no such thing exists". The flag is
        // deliberately strict: if even one provider answered (even with zero results), we
        // *did* look, and calling that "all sources failed" would be a lie. Partial failures
        // are visible in `degraded` and in the per-provider rows instead.
        let answered = outcomes
            .iter()
            .any(|o| o.error.is_none() && o.skipped.is_none());
        if out["count"].as_u64().unwrap_or(0) == 0 && !answered && !outcomes.is_empty() {
            out["all_sources_failed"] = Value::Bool(true);
        }
        serde_json::to_string(&out).map_err(|e| format!("encode: {e}"))
    }

    /// Run a canned query through every provider to report live health.
    ///
    /// This is what `neosage --engine-selftest` and the `providers` tool's `live: true` use.
    /// It is deliberately sequential-ish (bounded by the concurrency semaphore) so the probe
    /// itself cannot look like a burst.
    pub async fn probe(&self, live: bool) -> Value {
        if !live {
            let mut rows = Vec::new();
            for p in &self.providers {
                let disabled = self.cfg.disabled.iter().any(|d| d == p.name());
                rows.push(json!({
                    "name": p.name(),
                    "kind": p.kind().as_str(),
                    "weight": p.weight(),
                    "max_results": p.caps().max_results,
                    "freshness": p.caps().freshness,
                    "domains": p.caps().domains,
                    "content": p.caps().content,
                    "credential_env": p.credential_env(),
                    "enabled": !disabled,
                }));
            }
            return json!({"providers": rows, "profiles": self.profile_report()});
        }

        let ctx = ProviderCtx {
            http: self.http.clone(),
            health: self.health.clone(),
            settings: Arc::new(self.cfg.clone()),
        };
        // A selftest row only needs "did a minimal search work", so it does not need the full
        // search deadline, and the probe as a whole is bounded: a deliberately dead source
        // must not make `--engine-selftest` (and the `providers` tool's live mode) hang for
        // tens of seconds. Two waves' worth of time is enough for a healthy roster at the
        // engine's own concurrency; anything left is reported as not-run rather than silent.
        let per_provider = Duration::from_millis(self.cfg.timeout_ms.clamp(1_000, 4_000));
        let hard_deadline = Instant::now() + per_provider * 2;
        let mut futures = Vec::with_capacity(self.providers.len());
        for provider in &self.providers {
            if self.cfg.disabled.iter().any(|d| d == provider.name()) {
                continue;
            }
            let provider = provider.clone();
            let ctx = ctx.clone();
            let permits = self.permits.clone();
            futures.push(async move {
                let name = provider.name();
                let mut row = json!({
                    "name": name,
                    "kind": provider.kind().as_str(),
                    "ms": 0u64,
                });
                let remaining = hard_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    row["ok"] = Value::Bool(false);
                    row["error"] = Value::String("probe deadline exhausted before it ran".into());
                    return row;
                }
                // Same concurrency limit as a real search: the probe must not look like a
                // burst either, and it must not run 40 requests at once.
                let _permit = match tokio::time::timeout(remaining, permits.acquire()).await {
                    Ok(Ok(permit)) => permit,
                    Ok(Err(_)) => {
                        row["ok"] = Value::Bool(false);
                        row["error"] = Value::String("engine shutting down".into());
                        return row;
                    }
                    Err(_) => {
                        row["ok"] = Value::Bool(false);
                        row["error"] =
                            Value::String("probe deadline exhausted while queued".into());
                        return row;
                    }
                };
                let remaining = hard_deadline.saturating_duration_since(Instant::now());
                let pquery = ProviderQuery {
                    text: "rust async runtime",
                    freshness: None,
                    include_domains: None,
                    max_results: 5,
                    include_content: false,
                    content_chars: 0,
                };
                let started = Instant::now();
                let outcome = tokio::time::timeout(
                    remaining.min(per_provider),
                    provider.search(&ctx, &pquery),
                )
                .await;
                row["ms"] = json!(started.elapsed().as_millis() as u64);
                match outcome {
                    Ok(Ok(results)) => {
                        row["ok"] = Value::Bool(true);
                        row["hits"] = json!(results.len());
                        row["sample"] =
                            json!(results.first().map(|r| r.url.clone()).unwrap_or_default());
                    }
                    Ok(Err(error)) => {
                        row["ok"] = Value::Bool(false);
                        row["error"] = Value::String(error.reason());
                        row["blocked"] = Value::Bool(matches!(
                            error,
                            ProviderError::Blocked(_) | ProviderError::RateLimited { .. }
                        ));
                    }
                    Err(_) => {
                        row["ok"] = Value::Bool(false);
                        row["error"] = Value::String("timeout".into());
                    }
                }
                row
            });
        }
        // `join_all` preserves input order, so rows come back in catalog order while the
        // requests themselves run concurrently.
        let rows = futures::future::join_all(futures).await;
        json!({"providers": rows})
    }
}

#[cfg(test)]
mod fakes {
    //! Deterministic providers for `Engine::search` contract tests. They never touch the
    //! network: each one either answers from a fixed list, returns a specific error, or
    //! hangs until the engine's deadline cuts it off.

    use super::*;
    use crate::engine::providers::{Caps, Kind, RawResult};
    use async_trait::async_trait;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Behaviour {
        Results,
        Empty,
        Blocked,
        RateLimited,
        Hang,
        Transport,
        /// Answer after a delay, as a healthy but slow backend does.
        Slow(Duration),
    }

    pub struct Fake {
        pub name: &'static str,
        pub kind: Kind,
        pub weight: f32,
        pub behaviour: Behaviour,
        pub results: Vec<RawResult>,
        pub request_timeout_ms: Option<u64>,
    }

    pub fn provider(
        name: &'static str,
        behaviour: Behaviour,
        results: Vec<RawResult>,
    ) -> Arc<dyn Provider> {
        provider_with_timeout(name, behaviour, results, None)
    }

    /// A provider that declares its own transport budget, as a slow-but-real API does.
    pub fn provider_with_timeout(
        name: &'static str,
        behaviour: Behaviour,
        results: Vec<RawResult>,
        request_timeout_ms: Option<u64>,
    ) -> Arc<dyn Provider> {
        Arc::new(Fake {
            name,
            kind: Kind::Web,
            weight: 1.0,
            behaviour,
            results,
            request_timeout_ms,
        })
    }

    pub fn result(title: &str, url: &str, rank: usize) -> RawResult {
        RawResult::new(title, url, format!("snippet for {title}"), rank)
    }

    #[async_trait]
    impl Provider for Fake {
        fn name(&self) -> &'static str {
            self.name
        }

        fn kind(&self) -> Kind {
            self.kind
        }

        fn weight(&self) -> f32 {
            self.weight
        }

        fn caps(&self) -> Caps {
            Caps::new(false, false, false, 10)
        }

        fn min_interval_ms(&self) -> u64 {
            0
        }

        fn request_timeout_ms(&self) -> Option<u64> {
            self.request_timeout_ms
        }

        async fn search(
            &self,
            _ctx: &ProviderCtx,
            q: &ProviderQuery<'_>,
        ) -> Result<Vec<RawResult>, ProviderError> {
            match self.behaviour {
                Behaviour::Hang => {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    Ok(Vec::new())
                }
                Behaviour::Slow(delay) => {
                    tokio::time::sleep(delay).await;
                    Ok(self.results.iter().take(q.max_results).cloned().collect())
                }
                Behaviour::Blocked => Err(ProviderError::Blocked("captcha wall".into())),
                Behaviour::RateLimited => Err(ProviderError::RateLimited {
                    retry_after: Some(60),
                }),
                Behaviour::Transport => Err(ProviderError::Transport("connection refused".into())),
                Behaviour::Empty => Ok(Vec::new()),
                Behaviour::Results => {
                    Ok(self.results.iter().take(q.max_results).cloned().collect())
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fakes::{self, Behaviour};
    use super::*;

    fn fake_engine(
        providers: Vec<Arc<dyn Provider>>,
        names: &[&'static str],
        tune: impl FnOnce(&mut EngineCfg),
    ) -> Engine {
        let mut cfg: Config = toml::from_str("").expect("default config");
        cfg.engine.auto_route = false;
        cfg.engine.disabled.clear();
        cfg.engine.min_interval_ms = 1;
        cfg.profiles = [(
            "test".to_string(),
            names.iter().map(|name| name.to_string()).collect(),
        )]
        .into_iter()
        .collect();
        tune(&mut cfg.engine);
        Engine::with_providers(&cfg, providers).expect("engine")
    }

    fn query_for(text: &str, max_results: usize) -> Query<'_> {
        Query {
            text,
            engines: &[],
            profile: Some("test"),
            include_domains: None,
            max_results,
            freshness: None,
            include_content: false,
            content_chars: 0,
        }
    }

    async fn envelope(engine: &Engine, q: &Query<'_>) -> Value {
        let raw = engine.search(q).await.expect("search");
        serde_json::from_str(&raw).expect("search envelope is JSON")
    }

    fn degraded_of(out: &Value) -> Vec<String> {
        out["degraded"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    }

    #[tokio::test]
    async fn all_providers_blocked_is_all_sources_failed_not_an_empty_web() {
        let engine = fake_engine(
            vec![
                fakes::provider("fake-a", Behaviour::Blocked, vec![]),
                fakes::provider("fake-b", Behaviour::RateLimited, vec![]),
                fakes::provider("fake-c", Behaviour::Transport, vec![]),
            ],
            &["fake-a", "fake-b", "fake-c"],
            |_| {},
        );
        let out = envelope(&engine, &query_for("anything", 5)).await;
        assert_eq!(out["count"], 0);
        assert_eq!(
            out["all_sources_failed"], true,
            "every source refused: an agent must not read this as an empty web: {out}"
        );
        let degraded = degraded_of(&out);
        assert_eq!(degraded.len(), 3, "{degraded:?}");
        assert!(
            degraded
                .iter()
                .any(|line| line.starts_with("fake-a: blocked")),
            "{degraded:?}"
        );
        assert!(
            degraded
                .iter()
                .any(|line| line.starts_with("fake-b: rate limited")),
            "{degraded:?}"
        );
        assert!(
            degraded
                .iter()
                .any(|line| line.starts_with("fake-c: transport")),
            "{degraded:?}"
        );
        let providers = out["providers"].as_array().expect("providers rows");
        assert_eq!(providers.len(), 3);
        assert!(
            providers.iter().all(|row| !row["error"].is_null()),
            "each refusal stays attributable: {out}"
        );
    }

    #[tokio::test]
    async fn one_blocked_provider_degrades_while_the_others_still_answer() {
        let engine = fake_engine(
            vec![
                fakes::provider("fake-bad", Behaviour::Blocked, vec![]),
                fakes::provider(
                    "fake-good",
                    Behaviour::Results,
                    vec![
                        fakes::result("Result One", "https://one.example/a", 0),
                        fakes::result("Result Two", "https://two.example/b", 1),
                    ],
                ),
            ],
            &["fake-bad", "fake-good"],
            |_| {},
        );
        let out = envelope(&engine, &query_for("anything", 5)).await;
        assert_eq!(out["count"], 2, "{out}");
        assert!(
            out["all_sources_failed"].is_null(),
            "one source answered, so the search is not a total failure"
        );
        let degraded = degraded_of(&out);
        assert_eq!(degraded.len(), 1);
        assert!(degraded[0].starts_with("fake-bad: blocked"), "{degraded:?}");
        let providers = out["providers"].as_array().expect("providers rows");
        assert_eq!(providers[0]["name"], "fake-bad");
        assert_eq!(providers[0]["hits"], 0);
        assert!(providers[0]["error"]
            .as_str()
            .is_some_and(|reason| reason.starts_with("blocked")));
        assert_eq!(providers[1]["name"], "fake-good");
        assert_eq!(providers[1]["hits"], 2);
        let engines: std::collections::HashSet<&str> = out["results"]
            .as_array()
            .expect("results")
            .iter()
            .filter_map(|row| row["engine"].as_str())
            .collect();
        assert_eq!(engines.into_iter().collect::<Vec<_>>(), vec!["fake-good"]);
    }

    #[tokio::test]
    async fn a_successful_search_with_no_hits_is_not_reported_as_a_failure() {
        let engine = fake_engine(
            vec![fakes::provider("fake-empty", Behaviour::Empty, vec![])],
            &["fake-empty"],
            |_| {},
        );
        let out = envelope(&engine, &query_for("anything", 5)).await;
        assert_eq!(out["count"], 0);
        assert!(degraded_of(&out).is_empty());
        assert!(
            out["all_sources_failed"].is_null(),
            "a source that genuinely has nothing is not a failed search: {out}"
        );
    }

    #[tokio::test]
    async fn include_domains_is_enforced_after_fusion() {
        let engine = fake_engine(
            vec![fakes::provider(
                "fake-web",
                Behaviour::Results,
                vec![
                    fakes::result("Keep exact", "https://keep.example/page", 0),
                    fakes::result("Keep subdomain", "https://docs.keep.example/guide", 1),
                    fakes::result("Drop this one", "https://other.example/page", 2),
                ],
            )],
            &["fake-web"],
            |_| {},
        );
        let mut q = query_for("anything", 5);
        q.include_domains = Some("keep.example");
        let out = envelope(&engine, &q).await;
        assert_eq!(
            out["count"], 2,
            "site restriction must survive fusion: {out}"
        );
        for row in out["results"].as_array().expect("results") {
            let url = row["url"].as_str().unwrap_or_default();
            assert!(url.contains("keep.example"), "{url}");
        }
    }

    #[tokio::test]
    async fn a_hanging_provider_cannot_extend_the_search_past_the_deadline() {
        let engine = fake_engine(
            vec![
                fakes::provider(
                    "fake-fast",
                    Behaviour::Results,
                    vec![fakes::result("Fast", "https://fast.example/a", 0)],
                ),
                fakes::provider("fake-hang", Behaviour::Hang, vec![]),
            ],
            &["fake-fast", "fake-hang"],
            |cfg| cfg.timeout_ms = 500,
        );
        let started = Instant::now();
        let out = envelope(&engine, &query_for("anything", 5)).await;
        let elapsed = started.elapsed();
        assert_eq!(
            out["count"], 1,
            "the fast provider's result survives: {out}"
        );
        assert!(
            elapsed >= Duration::from_millis(450),
            "the deadline was not applied at all: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_millis(1_500),
            "a hanging provider set the floor of the search: {elapsed:?}"
        );
        assert!(
            degraded_of(&out)
                .iter()
                .any(|line| line.contains("fake-hang: timeout")),
            "{out}"
        );
        eprintln!("deadline measurement: fast+hang search returned in {elapsed:?} (budget 500 ms)");
    }

    #[tokio::test]
    async fn providers_queued_behind_the_concurrency_limit_are_dropped_at_the_deadline() {
        let names: [&'static str; 6] = ["q1", "q2", "q3", "q4", "q5", "q6"];
        let providers: Vec<Arc<dyn Provider>> = names
            .iter()
            .map(|name| fakes::provider(name, Behaviour::Hang, vec![]))
            .collect();
        let engine = fake_engine(providers, &names, |cfg| {
            cfg.timeout_ms = 500;
            cfg.max_concurrent = 1;
        });
        let started = Instant::now();
        let out = envelope(&engine, &query_for("anything", 5)).await;
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(1_500),
            "six providers at concurrency 1 stretched the search to {elapsed:?}"
        );
        assert_eq!(out["all_sources_failed"], true, "{out}");
        let providers = out["providers"].as_array().expect("providers rows");
        assert_eq!(providers.len(), 6);
        // Every provider is accounted for: either it timed out in flight or it never got a
        // permit. Neither may be silent.
        for row in providers {
            assert!(
                !row["error"].is_null() || !row["skipped"].is_null(),
                "unaccounted provider row: {row}"
            );
        }
        assert!(
            providers.iter().any(|row| row["error"] == "timeout"),
            "the in-flight provider must be reported as a timeout: {out}"
        );
        eprintln!(
            "queue measurement: 6 hanging providers at concurrency 1 returned in {elapsed:?} (budget 500 ms; per-provider-only deadline would be ~3000 ms)"
        );
    }

    #[tokio::test]
    async fn a_declared_request_timeout_lets_a_slow_but_healthy_provider_answer() {
        // Global budget 500 ms, but the source declares 1500 ms and answers in ~700 ms: it
        // must count as a result rather than as an intermittent timeout.
        let engine = fake_engine(
            vec![
                fakes::provider_with_timeout(
                    "fake-slow",
                    Behaviour::Slow(Duration::from_millis(700)),
                    vec![fakes::result("Slow Hit", "https://slow.example/a", 0)],
                    Some(1_500),
                ),
                fakes::provider(
                    "fake-fast",
                    Behaviour::Results,
                    vec![fakes::result("Fast Hit", "https://fast.example/b", 0)],
                ),
            ],
            &["fake-slow", "fake-fast"],
            |cfg| cfg.timeout_ms = 500,
        );
        let started = Instant::now();
        let out = envelope(&engine, &query_for("anything", 5)).await;
        let elapsed = started.elapsed();
        assert_eq!(
            out["count"], 2,
            "the slow provider's declared budget must be respected: {out}"
        );
        assert!(
            !degraded_of(&out)
                .iter()
                .any(|line| line.contains("fake-slow")),
            "{out}"
        );
        assert!(
            elapsed >= Duration::from_millis(650),
            "the slow source should actually have been waited for: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_millis(2_500),
            "the declared budget must stay bounded: {elapsed:?}"
        );
        eprintln!(
            "request-timeout measurement: declared 1500 ms / actual ~700 ms provider answered in {elapsed:?} despite a 500 ms global budget"
        );
    }

    #[tokio::test]
    async fn a_declared_request_timeout_still_cannot_make_a_dead_provider_hang_forever() {
        let engine = fake_engine(
            vec![fakes::provider_with_timeout(
                "fake-declared-hang",
                Behaviour::Hang,
                vec![],
                Some(1_500),
            )],
            &["fake-declared-hang"],
            |cfg| cfg.timeout_ms = 500,
        );
        let started = Instant::now();
        let out = envelope(&engine, &query_for("anything", 5)).await;
        let elapsed = started.elapsed();
        assert_eq!(out["all_sources_failed"], true, "{out}");
        assert!(
            elapsed < Duration::from_millis(2_500),
            "a declaration must not turn into an unbounded wait: {elapsed:?}"
        );
        assert!(
            degraded_of(&out)
                .iter()
                .any(|line| line.contains("fake-declared-hang: timeout")),
            "{out}"
        );
    }

    #[tokio::test]
    async fn the_live_probe_fans_out_in_catalog_order_and_stays_bounded() {
        let names: [&'static str; 5] = ["p1", "p2", "p3", "p4", "p5"];
        let mut providers: Vec<Arc<dyn Provider>> = names
            .iter()
            .map(|name| fakes::provider(name, Behaviour::Hang, vec![]))
            .collect();
        // one healthy source among four that hang: the probe must not take 4 × deadline
        providers[0] = fakes::provider(
            "p1",
            Behaviour::Results,
            vec![fakes::result("Probe Hit", "https://example.com/probe", 0)],
        );
        let engine = fake_engine(providers, &names, |cfg| {
            cfg.timeout_ms = 1_000;
            cfg.max_concurrent = 2;
        });
        let started = Instant::now();
        let out = engine.probe(true).await;
        let elapsed = started.elapsed();
        let rows = out["providers"].as_array().expect("probe rows");
        assert_eq!(rows.len(), 5);
        let order: Vec<&str> = rows.iter().filter_map(|row| row["name"].as_str()).collect();
        assert_eq!(order, names, "rows must stay in catalog order: {out}");
        assert_eq!(rows[0]["ok"], true);
        assert_eq!(rows[0]["hits"], 1);
        assert!(
            rows.iter()
                .any(|row| row["error"].as_str() == Some("timeout")),
            "a hanging source must be reported as a timeout: {out}"
        );
        assert_eq!(
            rows.iter()
                .filter(|row| row["ok"] == false)
                .filter(|row| !row["error"].is_null())
                .count(),
            4
        );
        assert!(
            elapsed >= Duration::from_millis(900),
            "the hang should have consumed the probe timeout: {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_millis(4_000),
            "the live probe must be bounded even with dead sources: {elapsed:?}"
        );
        eprintln!(
            "probe measurement: 5 providers (1 fast, 4 hanging) probed in {elapsed:?} (per-provider 1000 ms, concurrency 2)"
        );
    }

    #[test]
    fn query_shapes_are_normalised_before_reaching_a_provider() {
        assert_eq!(query::prepare("a\n\nb"), "a b");
    }

    #[test]
    fn engine_config_is_validated_against_the_catalog() {
        let mut cfg = Config::default_for_tests();
        cfg.engine.disabled = vec!["not-a-real-provider".into()];
        let err = match Engine::new(&cfg) {
            Ok(_) => panic!("unknown disabled provider must fail"),
            Err(e) => e,
        };
        assert!(err.contains("not-a-real-provider"), "{err}");
    }

    #[test]
    fn a_disabled_provider_is_never_selected() {
        let mut cfg = Config::default_for_tests();
        let name = providers::catalog()
            .first()
            .map(|p| p.name().to_string())
            .expect("catalog");
        cfg.engine.disabled = vec![name.clone()];
        let engine = Engine::new(&cfg).expect("engine");
        let route = engine.route(&Query {
            text: "anything",
            engines: &[],
            profile: Some("all"),
            include_domains: None,
            max_results: 5,
            freshness: None,
            include_content: false,
            content_chars: 0,
        });
        assert!(!route.contains(&name.as_str()), "{route:?}");
    }

    #[test]
    fn explicit_engine_filter_restricts_routing() {
        let cfg = Config::default_for_tests();
        let engine = Engine::new(&cfg).expect("engine");
        let one = providers::catalog()
            .first()
            .map(|p| p.name())
            .expect("catalog");
        let engines = vec![one.to_string()];
        let route = engine.route(&Query {
            text: "anything",
            engines: &engines,
            profile: None,
            include_domains: None,
            max_results: 5,
            freshness: None,
            include_content: false,
            content_chars: 0,
        });
        assert_eq!(route, vec![one]);
    }
}
