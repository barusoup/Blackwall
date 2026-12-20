//! Per-provider health: circuit breakers and the numbers behind `engine_stats`.
//!
//! A metasearch engine whose degradation is invisible is worse than a single-source one,
//! because an agent cannot tell a blocked source from an empty web. So every provider
//! keeps a breaker and a small latency/outcome record here, and the `providers` tool
//! exposes it.
//!
//! The breaker is deliberately conservative. A single failure is usually noise (one 503,
//! one slow DNS lookup); three consecutive *structural* failures mean the source has
//! decided to refuse this client, and continuing to ask only deepens the block. The
//! cooldown is jittered so a restarted agent does not stampede a source that is throttling
//! it.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Consecutive structural failures before a provider is skipped.
const FAILURES_TO_OPEN: u32 = 3;
/// How long a tripped breaker stays open, before jitter.
const COOLDOWN: Duration = Duration::from_secs(90);
/// A success this fast or faster, after a failure, means the source recovered immediately.
const EWMA_ALPHA: f64 = 0.3;

#[derive(Debug, Clone)]
struct State {
    attempts: u64,
    successes: u64,
    failures: u64,
    blocks: u64,
    consecutive_failures: u32,
    ewma_ms: f64,
    last_ms: f64,
    open_until: Option<Instant>,
    last_error: Option<String>,
    last_success: Option<Instant>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            attempts: 0,
            successes: 0,
            failures: 0,
            blocks: 0,
            consecutive_failures: 0,
            ewma_ms: 0.0,
            last_ms: 0.0,
            open_until: None,
            last_error: None,
            last_success: None,
        }
    }
}

#[derive(Default)]
pub struct Health {
    inner: Mutex<HashMap<&'static str, State>>,
}

impl Health {
    pub fn new() -> Self {
        Self::default()
    }

    fn with<R>(&self, name: &'static str, f: impl FnOnce(&mut State) -> R) -> R {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let entry = guard.entry(name).or_default();
        f(entry)
    }

    /// True when the provider should be skipped without a request.
    pub fn is_open(&self, name: &'static str) -> bool {
        self.with(name, |s| match s.open_until {
            Some(until) => {
                if Instant::now() >= until {
                    s.open_until = None;
                    false
                } else {
                    true
                }
            }
            None => false,
        })
    }

    pub fn note_success(&self, name: &'static str, elapsed: Duration) {
        let ms = elapsed.as_secs_f64() * 1000.0;
        self.with(name, |s| {
            s.attempts += 1;
            s.successes += 1;
            s.consecutive_failures = 0;
            s.open_until = None;
            s.last_ms = ms;
            s.ewma_ms = if s.ewma_ms <= 0.0 {
                ms
            } else {
                EWMA_ALPHA * ms + (1.0 - EWMA_ALPHA) * s.ewma_ms
            };
            s.last_success = Some(Instant::now());
            s.last_error = None;
        });
    }

    /// Record a failure. `trips` is the provider's own judgement (see
    /// [`crate::engine::providers::ProviderError::trips_breaker`]).
    pub fn note_failure(&self, name: &'static str, reason: &str, trips: bool, blocked: bool) {
        self.with(name, |s| {
            s.attempts += 1;
            s.failures += 1;
            if blocked {
                s.blocks += 1;
            }
            s.last_error = Some(reason.to_string());
            if trips {
                // An open breaker stays open for its full cooldown even if a request that was
                // already in flight comes back blocked: letting stragglers extend the
                // cooldown is how a source gets asked forever. The check is inside the same
                // lock as the update, so concurrent failures serialise here.
                let already_open = s.open_until.is_some_and(|until| Instant::now() < until);
                if !already_open {
                    s.consecutive_failures += 1;
                    if s.consecutive_failures >= FAILURES_TO_OPEN {
                        // Jitter the cooldown by up to 50% so parallel providers do not
                        // retry in lockstep.
                        let jitter = (unix_nanos() % 45_000_000_000) / 1_000_000;
                        s.open_until =
                            Some(Instant::now() + COOLDOWN + Duration::from_millis(jitter));
                        s.consecutive_failures = 0;
                    }
                }
            }
        });
    }

    /// Providers that are answering but slowly are demoted rather than removed: a source
    /// that takes four seconds still beats no source when nothing else returns results.
    pub fn latency_penalty(&self, name: &'static str) -> f32 {
        self.with(name, |s| {
            if s.ewma_ms < 800.0 {
                0.0
            } else if s.ewma_ms < 2000.0 {
                0.05
            } else if s.ewma_ms < 4000.0 {
                0.12
            } else {
                0.25
            }
        })
    }

    pub fn snapshot(&self, names: &[&'static str]) -> Value {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut rows: Vec<Value> = names
            .iter()
            .map(|name| {
                let s = guard.get(name).cloned().unwrap_or_default();
                json!({
                    "provider": name,
                    "attempts": s.attempts,
                    "ok": s.successes,
                    "failed": s.failures,
                    "blocked": s.blocks,
                    "success_rate": if s.attempts > 0 {
                        ((s.successes as f64 / s.attempts as f64) * 1000.0).round() / 1000.0
                    } else { 0.0 },
                    "p50_ms": s.ewma_ms.round() as i64,
                    "last_ms": s.last_ms.round() as i64,
                    "open": s.open_until.is_some_and(|u| Instant::now() < u),
                    "last_error": s.last_error,
                    "last_success_ms_ago": s.last_success.map(|t| t.elapsed().as_millis() as i64),
                })
            })
            .collect();
        rows.sort_by(|a, b| {
            let an = a["provider"].as_str().unwrap_or_default();
            let bn = b["provider"].as_str().unwrap_or_default();
            an.cmp(bn)
        });
        Value::Array(rows)
    }
}

fn unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breaker_opens_after_three_structural_failures() {
        let h = Health::new();
        assert!(!h.is_open("x"));
        for _ in 0..2 {
            h.note_failure("x", "timeout", true, false);
            assert!(!h.is_open("x"));
        }
        h.note_failure("x", "timeout", true, false);
        assert!(h.is_open("x"), "third consecutive failure must open");
        // and it clears once the cooldown elapses
        h.with("x", |s| {
            s.open_until = Some(Instant::now() - Duration::from_secs(1))
        });
        assert!(!h.is_open("x"));
    }

    #[test]
    fn a_success_resets_the_counter() {
        let h = Health::new();
        h.note_failure("y", "timeout", true, false);
        h.note_failure("y", "timeout", true, false);
        h.note_success("y", Duration::from_millis(100));
        h.note_failure("y", "timeout", true, false);
        assert!(!h.is_open("y"));
    }

    #[test]
    fn non_structural_failures_never_open_the_breaker() {
        let h = Health::new();
        for _ in 0..10 {
            h.note_failure("z", "unparsable", false, false);
        }
        assert!(!h.is_open("z"), "a stale parser is not a health problem");
    }

    #[test]
    fn slow_providers_are_penalised() {
        let h = Health::new();
        assert_eq!(h.latency_penalty("fast"), 0.0);
        h.note_success("slow", Duration::from_millis(5000));
        assert!(h.latency_penalty("slow") > 0.2);
    }

    #[test]
    fn snapshot_reports_a_real_block_rate() {
        let h = Health::new();
        h.note_success("p", Duration::from_millis(50));
        h.note_failure("p", "blocked: http 403", true, true);
        let snap = h.snapshot(&["p"]);
        assert_eq!(snap[0]["attempts"], 2);
        assert_eq!(snap[0]["blocked"], 1);
        assert_eq!(snap[0]["success_rate"], 0.5);
    }

    #[test]
    fn breaker_state_is_per_health_instance() {
        // The engine owns one `Health`; a second instance must start clean. Sharing a global
        // registry would mean one test (or one engine) could open another's breaker.
        let a = Health::new();
        let b = Health::new();
        for _ in 0..3 {
            a.note_failure("shared-name", "blocked", true, true);
        }
        assert!(a.is_open("shared-name"));
        assert!(
            !b.is_open("shared-name"),
            "a breaker must be per provider-instance health registry"
        );
        b.note_success("shared-name", Duration::from_millis(10));
        assert!(!b.is_open("shared-name"));
    }

    #[test]
    fn concurrent_failures_open_the_breaker_once_and_exactly() {
        let h = Health::new();
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    h.note_failure("c", "timeout", true, false);
                });
            }
        });
        assert!(
            h.is_open("c"),
            "16 concurrent structural failures must open"
        );
        // and the internal counter must be reset when it opened, not left at 16 or drifting
        let snap = h.snapshot(&["c"]);
        assert_eq!(snap[0]["attempts"], 16);
        assert_eq!(snap[0]["failed"], 16);
        h.with("c", |s| assert_eq!(s.consecutive_failures, 0));
    }

    #[test]
    fn a_success_after_the_cooldown_closes_the_breaker() {
        let h = Health::new();
        for _ in 0..3 {
            h.note_failure("late", "blocked", true, true);
        }
        assert!(h.is_open("late"));
        // Move the cooldown into the past, as 90 s of wall clock would.
        h.with("late", |s| {
            s.open_until = Some(Instant::now() - Duration::from_millis(1))
        });
        assert!(
            !h.is_open("late"),
            "an elapsed cooldown must close the breaker"
        );
        h.note_success("late", Duration::from_millis(40));
        assert!(!h.is_open("late"));
        // after a success, two failures are not enough to reopen
        h.note_failure("late", "blocked", true, true);
        h.note_failure("late", "blocked", true, true);
        assert!(!h.is_open("late"));
    }

    #[test]
    fn only_structural_failures_count_toward_the_breaker() {
        let h = Health::new();
        h.note_failure("mixed", "blocked", true, true);
        h.note_failure("mixed", "blocked", true, true);
        // an adapter that cannot parse a page means the source answered: it must not push
        // the breaker closer to opening, and it must not look like a health signal at all
        for _ in 0..5 {
            h.note_failure("mixed", "unparsable", false, false);
        }
        assert!(!h.is_open("mixed"));
        h.note_failure("mixed", "blocked", true, true);
        assert!(h.is_open("mixed"));
    }
}
