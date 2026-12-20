//! One HTTP client for every provider, shaped like a browser and paced like a guest.
//!
//! Bot detection on search front-ends is mostly about *behaviour*, not about beating a
//! fingerprint: a client that sends a plausible header set, keeps its cookies, asks for the
//! page a human would ask for, and does not hammer a host is rarely challenged. So this
//! client does the boring things well instead of trying to impersonate Chrome at the TLS
//! layer:
//!
//! - a real browser header set (including `sec-ch-ua`/`sec-fetch-*`), rotated per request
//!   from a small pool of current user agents;
//! - one shared cookie jar, so a provider that sets a session cookie on its home page is
//!   talking to the same "visitor" on the next call;
//! - a hard floor between requests to the same provider, with jitter, so no host ever sees
//!   a burst from us;
//! - `Retry-After` respected literally;
//! - challenge pages recognised as such, so the engine can degrade to other sources instead
//!   of reporting an empty web.

use crate::engine::providers::ProviderError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
/// Current desktop browser user agents. Kept short on purpose: a long list of ancient
/// versions is itself a detection signal. Refreshed with the release, not per request.
const USER_AGENTS: &[&str] = &[
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:145.0) Gecko/20100101 Firefox/145.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:145.0) Gecko/20100101 Firefox/145.0",
];

/// Response body ceiling for a search response. A SERP larger than this is not a SERP.
const MAX_BODY_BYTES: usize = 2_500_000;

/// Markers that mean "this is an interstitial, not a result page".
///
/// Deliberately narrow: a documentation page that happens to discuss captchas must not be
/// classified as one, so these are phrases an enforcement layer emits about *the current
/// request*, plus the DOM ids that Cloudflare's, DuckDuckGo's and Google's interstitials use.
///
/// Split into decisive and merely suggestive. A page that writes "captcha" once is an article
/// about captchas; a page carrying `id="px-captcha"` is showing one.
const STRONG_MARKERS: &[&str] = &[
    "unusual traffic from your computer network",
    "our systems have detected unusual traffic",
    "please verify you are a human",
    "verify you are human",
    "checking your browser before accessing",
    "ddg-lite-cta",
    "anomaly-modal",
    "challenge-platform",
    "cf-challenge",
    "captcha-form",
    "id=\"px-captcha\"",
    "you have been blocked",
];

const WEAK_MARKERS: &[&str] = &[
    "just a moment...",
    "enable javascript and cookies to continue",
    "are you a robot",
    "g-recaptcha",
    "h-captcha",
    "request blocked",
    "access denied",
];

pub struct Http {
    client: reqwest::Client,
    /// Per-provider "earliest time the next request may start".
    next_slot: Mutex<std::collections::HashMap<&'static str, Instant>>,
    /// Providers whose one-off warmup request has already been claimed or sent.
    /// Providers whose session-cookie warmup has already been attempted.
    #[allow(dead_code)] // consumed by `warmup` below
    warmups: Mutex<std::collections::HashSet<&'static str>>,
    /// Per-provider transport timeout overrides (see `Provider::request_timeout_ms`).
    request_timeouts: RwLock<std::collections::HashMap<&'static str, Duration>>,
    last_ua: AtomicU64,
    default_interval: Duration,
    retries: u32,
    proxy: Option<String>,
}

/// A fetched body.
#[derive(Debug)]
pub struct Resp {
    pub status: u16,
    pub body: String,
    #[allow(dead_code)] // adapters that need to see the redirect target, e.g. to unwrap it
    pub final_url: String,
}

impl Resp {
    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }
}

fn now_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Small, dependency-free PRNG. Jitter does not need cryptographic quality; it needs to not
/// correlate between runs, and a splitmix64 seeded from the clock gets that.
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

impl Http {
    pub fn new(cfg: &crate::config::EngineCfg) -> Result<Self, String> {
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::limited(5))
            .timeout(Duration::from_millis(cfg.request_timeout_ms))
            .connect_timeout(Duration::from_millis(cfg.connect_timeout_ms))
            .cookie_store(true)
            .gzip(true)
            .brotli(true)
            .deflate(true)
            .http2_adaptive_window(true)
            .danger_accept_invalid_certs(false)
            // providers are public sites; a local proxy is opt-in, and never inherited
            // implicitly from the environment because a stray HTTP_PROXY must not silently
            // route an agent's queries through a third party
            .no_proxy();
        if !cfg.proxy.trim().is_empty() {
            builder = builder.proxy(
                reqwest::Proxy::all(cfg.proxy.trim())
                    .map_err(|e| format!("engine.proxy {:?}: {e}", cfg.proxy))?,
            );
        }
        let client = builder
            .build()
            .map_err(|e| format!("engine http client: {e}"))?;
        Ok(Self {
            client,
            next_slot: Mutex::new(std::collections::HashMap::new()),
            warmups: Mutex::new(std::collections::HashSet::new()),
            request_timeouts: RwLock::new(std::collections::HashMap::new()),
            last_ua: AtomicU64::new(now_seed()),
            default_interval: Duration::from_millis(cfg.min_interval_ms.max(1)),
            retries: cfg.retries,
            proxy: if cfg.proxy.trim().is_empty() {
                None
            } else {
                Some(cfg.proxy.trim().to_string())
            },
        })
    }

    #[allow(dead_code)] // diagnostics: lets a caller confirm a proxy is in effect
    pub fn proxy(&self) -> Option<&str> {
        self.proxy.as_deref()
    }

    /// Set the transport timeout used for one provider's requests.
    ///
    /// The engine applies this from `Provider::request_timeout_ms` when it is built. The
    /// client-wide timeout cannot serve both a source that is healthy but slow (a large API
    /// that needs twelve seconds) and sources that must fail fast, so the override is applied
    /// per request rather than by building a second client.
    pub fn set_request_timeout(&self, provider: &'static str, timeout: Duration) {
        let mut map = match self.request_timeouts.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.insert(provider, timeout.max(Duration::from_millis(1)));
    }

    fn request_timeout(&self, provider: &'static str) -> Option<Duration> {
        let map = match self.request_timeouts.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.get(provider).copied()
    }

    fn user_agent(&self) -> &'static str {
        let n = self.last_ua.fetch_add(1, Ordering::Relaxed);
        USER_AGENTS[(splitmix(n) % USER_AGENTS.len() as u64) as usize]
    }

    /// How long until this provider may send its next request.
    ///
    /// The engine uses this to decide whether waiting is worth it. A search should not
    /// spend its whole deadline queueing behind a politeness floor it just paid: skipping a
    /// source for *this* search and asking it next time is both faster and less pattern-like
    /// than sleeping on it, and it rotates the source mix for free.
    pub async fn wait_before(&self, provider: &'static str) -> Duration {
        let map = self.next_slot.lock().await;
        match map.get(pace_bucket(provider)).copied() {
            Some(slot) => slot.saturating_duration_since(Instant::now()),
            None => Duration::ZERO,
        }
    }

    /// Push a provider's next allowed request into the future.
    ///
    /// Called when a source tells us to slow down. The source's own instruction beats our
    /// guess, so a `Retry-After`/`backoff` moves the slot rather than being ignored after
    /// the failure has already been recorded.
    pub async fn penalize(&self, provider: &'static str, wait: Duration) {
        if wait.is_zero() {
            return;
        }
        let mut map = self.next_slot.lock().await;
        let slot = Instant::now() + wait;
        let entry = map.entry(pace_bucket(provider)).or_insert(slot);
        if *entry < slot {
            *entry = slot;
        }
    }

    /// Wait until this provider is allowed to send its next request.
    ///
    /// The floor is `min_interval` with up to 35% jitter, which spreads several providers
    /// over the same second without making any two runs identical.
    async fn pace(&self, provider: &'static str, min_interval: Duration) {
        let interval = if min_interval.is_zero() {
            self.default_interval
        } else {
            min_interval
        };
        let slot = {
            let mut map = self.next_slot.lock().await;
            let now = Instant::now();
            let start = map.get(provider).copied().unwrap_or(now).max(now);
            let jitter = splitmix(now_seed() ^ start.elapsed().as_nanos() as u64)
                % (interval.as_millis().max(1) as u64 * 35 / 100 + 1);
            map.insert(provider, start + interval + Duration::from_millis(jitter));
            start
        };
        let wait = slot.saturating_duration_since(Instant::now());
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }
    }

    fn headers(&self, extra: &[(&str, &str)]) -> reqwest::header::HeaderMap {
        let mut h = reqwest::header::HeaderMap::new();
        let ua = self.user_agent();
        let is_firefox = ua.contains("Firefox/");
        let chrome_major = ua
            .split("Chrome/")
            .nth(1)
            .and_then(|s| s.split('.').next())
            .unwrap_or("141")
            .to_string();
        let set = |h: &mut reqwest::header::HeaderMap, k: &str, v: &str| {
            if let (Ok(name), Ok(val)) = (
                reqwest::header::HeaderName::from_bytes(k.as_bytes()),
                reqwest::header::HeaderValue::from_str(v),
            ) {
                h.insert(name, val);
            }
        };
        set(&mut h, "user-agent", ua);
        set(
            &mut h,
            "accept",
            "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        );
        set(&mut h, "accept-language", "en-US,en;q=0.9");
        set(&mut h, "upgrade-insecure-requests", "1");
        set(&mut h, "sec-fetch-dest", "document");
        set(&mut h, "sec-fetch-mode", "navigate");
        set(&mut h, "sec-fetch-site", "same-origin");
        set(&mut h, "sec-fetch-user", "?1");
        if !is_firefox {
            // Chromium-only client hints; sending them from a Firefox UA is a tell.
            let brands = format!(
                "\"Chromium\";v=\"{major}\", \"Not=A?Brand\";v=\"8\", \"Google Chrome\";v=\"{major}\"",
                major = chrome_major
            );
            set(&mut h, "sec-ch-ua", &brands);
            set(&mut h, "sec-ch-ua-mobile", "?0");
            set(
                &mut h,
                "sec-ch-ua-platform",
                if ua.contains("Windows") {
                    "\"Windows\""
                } else if ua.contains("Macintosh") {
                    "\"macOS\""
                } else {
                    "\"Linux\""
                },
            );
        }
        for (k, v) in extra {
            set(&mut h, k, v);
        }
        h
    }

    /// `GET` with pacing, one retry on a transient failure, and challenge detection.
    ///
    /// `provider` is the paced identity; it should be the adapter's `name()`, so two
    /// adapters that hit the same host still each get their own slot (they are different
    /// query shapes and the host counts them separately anyway).
    pub async fn get(
        &self,
        provider: &'static str,
        url: &str,
        extra_headers: &[(&str, &str)],
        min_interval: Duration,
    ) -> Result<Resp, ProviderError> {
        self.send(provider, url, none_form(), extra_headers, min_interval)
            .await
    }

    /// `POST` with the same policy. Some front-ends only answer a POST (it keeps the query
    /// out of access logs and out of the referrer, which is also why they prefer it).
    pub async fn post_form(
        &self,
        provider: &'static str,
        url: &str,
        form: &[(&str, String)],
        extra_headers: &[(&str, &str)],
        min_interval: Duration,
    ) -> Result<Resp, ProviderError> {
        self.send(
            provider,
            url,
            Some(form.to_vec()),
            extra_headers,
            min_interval,
        )
        .await
    }

    /// Fetch `url` once, before this provider's first search, to establish a session cookie.
    ///
    /// Several front-ends hand out the cookie that lets a later `GET /search` through on
    /// their home page, and challenge a client whose first request is a results URL. An
    /// adapter whose search path is an HTML page may call this once; the shared cookie jar
    /// then carries the cookie across requests, which is what a returning visitor looks like.
    ///
    /// **At most once per provider per process.** The provider is claimed under the same lock
    /// that reads the set, before any await, so concurrent first searches cannot each warm
    /// up. Later calls return `false` immediately.
    ///
    /// Best effort by design: it returns whether *this* call performed the request, not
    /// whether it succeeded. A failed warmup is not an error, because the search that follows
    /// is the real test and will report the real reason.
    /// Establish a session cookie by fetching a source's home page once per process.
    ///
    /// Available to adapters whose source sets a session cookie on first visit; nothing in
    /// the shipped roster needs it today, which is why it is allowed to be unused.
    #[allow(dead_code)]
    pub async fn warmup(&self, provider: &'static str, url: &str, min_interval: Duration) -> bool {
        {
            let mut claimed = self.warmups.lock().await;
            if !claimed.insert(provider) {
                return false;
            }
        }
        let _ = self
            .get(
                provider,
                url,
                &[(
                    "accept",
                    "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                )],
                min_interval,
            )
            .await;
        true
    }

    async fn send(
        &self,
        provider: &'static str,
        url: &str,
        form: Option<Vec<(&str, String)>>,
        extra_headers: &[(&str, &str)],
        min_interval: Duration,
    ) -> Result<Resp, ProviderError> {
        let mut attempt = 0u32;
        let mut backoff = 250u64;
        loop {
            attempt += 1;
            // Pace by host group, not by adapter: providers that share a per-IP quota share a
            // slot (see `pace_bucket`).
            self.pace(pace_bucket(provider), min_interval).await;
            let headers = self.headers(extra_headers);
            let mut req = if form.is_some() {
                self.client.post(url)
            } else {
                self.client.get(url)
            };
            req = req.headers(headers);
            if let Some(timeout) = self.request_timeout(provider) {
                req = req.timeout(timeout);
            }
            if let Some(form) = &form {
                req = req.form(form);
            }
            let sent = req.send().await;
            let resp = match sent {
                Ok(r) => r,
                Err(e) => {
                    let transient = e.is_timeout() || e.is_connect() || e.is_request();
                    if transient && attempt <= self.retries {
                        tokio::time::sleep(Duration::from_millis(backoff)).await;
                        backoff *= 2;
                        continue;
                    }
                    return Err(if e.is_timeout() {
                        ProviderError::Timeout
                    } else {
                        ProviderError::Transport(e.to_string())
                    });
                }
            };

            let status = resp.status();
            let final_url = resp.url().to_string();
            let code = status.as_u16();

            if code == 429 || code == 503 {
                let retry_after = resp
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.trim().parse::<u64>().ok());
                // Honour the header literally while it fits inside a retry budget; a source
                // asking for tens of seconds is telling us to stop, not to wait.
                if attempt <= self.retries && retry_after.unwrap_or(0) <= 3 {
                    tokio::time::sleep(Duration::from_secs(retry_after.unwrap_or(1).max(1))).await;
                    continue;
                }
                return Err(ProviderError::RateLimited { retry_after });
            }
            if (500..600).contains(&code) && attempt <= self.retries {
                tokio::time::sleep(Duration::from_millis(backoff)).await;
                backoff *= 2;
                continue;
            }

            let body = read_capped(resp).await?;
            if code == 403 || code == 401 {
                // A 403 is not always a bot wall: GitHub and crates.io both answer 403 when
                // *our quota* is exhausted, and the body says so. Telling an operator
                // "blocked" when the fix is "wait a minute or set a token" is the wrong
                // instruction, so the body is read for a quota signature first.
                if body_says_rate_limited(&body) {
                    return Err(ProviderError::RateLimited {
                        retry_after: retry_after_from_body(&body),
                    });
                }
                return Err(ProviderError::Blocked(format!(
                    "http {code}{}",
                    body_excerpt(&body)
                )));
            }
            // A 200 that is really an interstitial is the common case for Cloudflare, and a
            // redirect chain that ends on a challenge endpoint can carry an *empty* 200 body,
            // so the final URL is checked too — but only when a redirect actually happened:
            // a provider's own SERP URL may legitimately contain the word "captcha" in `q=`.
            if final_url != url && looks_like_challenge_url(&final_url) {
                return Err(ProviderError::Blocked(format!(
                    "http {code} redirected to a challenge"
                )));
            }
            if looks_like_challenge(&body) {
                return Err(ProviderError::Blocked(format!("http {code} interstitial")));
            }
            return Ok(Resp {
                status: code,
                body,
                final_url,
            });
        }
    }
}

fn none_form() -> Option<Vec<(&'static str, String)>> {
    None
}

/// Pacing bucket for a provider name.
///
/// Politeness is about the host being asked, not about which adapter asked. Wikimedia is the
/// case that forced this: ten wiki projects are ten hostnames but *one* per-IP quota, so
/// pacing them individually lets a reference profile fire ten near-simultaneous requests and
/// collect a 429 from the first host that counts them together. Providers that share a quota
/// share a bucket here.
pub fn pace_bucket(provider: &'static str) -> &'static str {
    match provider {
        "wikipedia" | "wiktionary" | "wikiquote" | "wikinews" | "wikibooks" | "wikiversity"
        | "wikivoyage" | "wikisource" | "wikispecies" | "wikidata" | "wikicommons" => "wikimedia",
        other => other,
    }
}

/// A short, whitespace-flattened excerpt of an error body, for the `degraded` line.
///
/// An operator debugging "blocked: http 403" needs the first sentence of the body; that is
/// usually the difference between "you are quota-limited" and "you are IP-banned".
fn body_excerpt(body: &str) -> String {
    let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.is_empty() {
        return String::new();
    }
    let clipped: String = flat.chars().take(140).collect();
    format!(" ({clipped})")
}

/// Whether a 401/403 body is really a quota message rather than a bot wall.
fn body_says_rate_limited(body: &str) -> bool {
    let low = body.to_ascii_lowercase();
    [
        "rate limit",
        "ratelimit",
        "too many requests",
        "quota",
        "abuse detection",
        "try again later",
        "backoff",
    ]
    .iter()
    .any(|marker| low.contains(marker))
}

/// The number of seconds a rate-limit body asks for, when it states one.
///
/// Only the shapes that exist in practice are handled: Stack Exchange's `"backoff": 5` and
/// prose of the form "try again in 30 seconds". Anything else returns `None`, and the caller
/// falls back to the circuit breaker instead of inventing a wait.
fn retry_after_from_body(body: &str) -> Option<u64> {
    if let Some(at) = body.find("\"backoff\"") {
        let rest = &body[at + "\"backoff\"".len()..];
        let digits: String = rest
            .chars()
            .skip_while(|c| !c.is_ascii_digit())
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(secs) = digits.parse::<u64>() {
            return Some(secs.clamp(1, 3600));
        }
    }
    let low = body.to_ascii_lowercase();
    if let Some(at) = low.find("try again in ") {
        let rest = &low[at + "try again in ".len()..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(secs) = digits.parse::<u64>() {
            return Some(secs.clamp(1, 3600));
        }
    }
    None
}

/// Read at most [`MAX_BODY_BYTES`], and decode using the charset the response declares.
///
/// Streamed rather than `resp.bytes()`: a misbehaving (or hostile) endpoint could otherwise
/// make the process buffer hundreds of megabytes before the cap was ever applied.
async fn read_capped(mut resp: reqwest::Response) -> Result<String, ProviderError> {
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut bytes: Vec<u8> = Vec::new();
    loop {
        let chunk = match resp.chunk().await {
            Ok(Some(chunk)) => chunk,
            Ok(None) => break,
            Err(e) => return Err(ProviderError::Transport(e.to_string())),
        };
        let room = MAX_BODY_BYTES.saturating_sub(bytes.len());
        if room == 0 {
            break;
        }
        if chunk.len() > room {
            bytes.extend_from_slice(&chunk[..room]);
            break;
        }
        bytes.extend_from_slice(&chunk);
    }
    let slice = &bytes[..];
    let text = String::from_utf8_lossy(slice).to_string();
    if text.contains('\u{FFFD}') && !content_type.contains("utf-8") {
        // Latin-1 fallback: a lossy decode of a legacy page still yields usable titles.
        return Ok(slice.iter().map(|b| *b as char).collect());
    }
    Ok(text)
}

/// Whether a *final* URL is a challenge endpoint rather than the page we asked for.
///
/// This catches the redirect chain whose last hop is a challenge loader with an empty or
/// tiny 200 body, where a body-marker check alone would let an interstitial through as an
/// empty result page. The markers are deliberately narrow: a challenge endpoint is mounted
/// at a *root* path (`/captcha`, `/cdn-cgi/challenge...`), so a documentation or wiki page
/// that merely contains the word in its path (`/wiki/CAPTCHA`) is not one.
pub fn looks_like_challenge_url(url: &str) -> bool {
    let low = url.to_ascii_lowercase();
    if low.contains("challenges.cloudflare.com") || low.contains("/cdn-cgi/challenge") {
        return true;
    }
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    let path = parsed.path().to_ascii_lowercase();
    let first = path.trim_start_matches('/').split('/').next().unwrap_or("");
    first == "captcha" || first.starts_with("captcha.") || first == "anomaly-modal"
}

/// Cheap structural check for challenge interstitials.
///
/// The thresholds differ by body size because the *prior* differs. A 2 KB body is almost
/// always an interstitial, so one decisive marker settles it. A 300 KB body is almost always
/// a real page, so it takes a marker in the head *and* a second one before we refuse to parse
/// it — and refusing is the expensive mistake, because it discards a page we actually fetched.
pub fn looks_like_challenge(body: &str) -> bool {
    let low = body.to_ascii_lowercase();
    if body.len() < 8_000 {
        let strong = STRONG_MARKERS.iter().any(|m| low.contains(m));
        let weak = WEAK_MARKERS.iter().filter(|m| low.contains(**m)).count();
        return strong || weak >= 2;
    }
    // Only inspect the part a challenge actually occupies: scanning a whole documentation
    // page would false-positive on any article that discusses captchas.
    let head_len = (body.len() / 3).min(60_000);
    let head = &body[..floor_char_boundary(body, head_len)].to_ascii_lowercase();
    let strong = STRONG_MARKERS.iter().any(|m| head.contains(m));
    let weak = WEAK_MARKERS.iter().filter(|m| head.contains(**m)).count();
    strong || weak >= 2
}

fn floor_char_boundary(s: &str, mut i: usize) -> usize {
    if i >= s.len() {
        return s.len();
    }
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Convenience for adapters that need a plain-JSON GET against an API host.
#[allow(dead_code)] // adapter convenience: JSON GET without repeating the accept header
pub async fn get_json(
    http: &Arc<Http>,
    provider: &'static str,
    url: &str,
    min_interval: Duration,
) -> Result<(u16, String), ProviderError> {
    let resp = http
        .get(
            provider,
            url,
            &[("accept", "application/json, text/plain, */*")],
            min_interval,
        )
        .await?;
    Ok((resp.status, resp.body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn challenges_are_recognised() {
        assert!(looks_like_challenge(
            "<html><head><title>Just a moment...</title></head><body>Checking your browser before accessing</body></html>"
        ));
        assert!(looks_like_challenge(
            r#"<html><body><div class="g-recaptcha"></div><div id="ddg-lite-cta">anomaly detected</div></body></html>"#
        ));
    }

    #[test]
    fn real_pages_are_not_challenges() {
        let page = "<html><body><h1>How to solve a reCAPTCHA</h1><p>This guide explains how g-recaptcha works and why you should not automate it.</p></body></html>";
        assert!(!looks_like_challenge(page));
    }

    #[test]
    fn jitter_is_bounded_and_varied() {
        let mut seen = std::collections::HashSet::new();
        for i in 0..200u64 {
            let v = splitmix(now_seed() ^ i) % 100;
            assert!(v < 100);
            seen.insert(v);
        }
        assert!(seen.len() > 50, "jitter is not varying");
    }

    #[test]
    fn char_boundary_floor_is_safe() {
        let s = "aé漢b";
        for i in 0..=s.len() {
            let f = floor_char_boundary(s, i);
            assert!(s.is_char_boundary(f));
        }
    }

    #[test]
    fn challenge_endpoints_are_recognised_in_urls() {
        assert!(looks_like_challenge_url(
            "https://challenges.cloudflare.com/cdn-cgi/challenge-platform/x"
        ));
        assert!(looks_like_challenge_url(
            "https://example.com/cdn-cgi/challenge-platform/h/b"
        ));
        assert!(looks_like_challenge_url(
            "https://duckduckgo.com/anomaly-modal"
        ));
        assert!(looks_like_challenge_url("http://127.0.0.1:9/captcha"));
        assert!(!looks_like_challenge_url(
            "https://en.wikipedia.org/wiki/CAPTCHA"
        ));
        assert!(!looks_like_challenge_url(
            "https://www.bing.com/search?q=how+to+solve+captchas"
        ));
    }

    // ---------------------------------------------------------------------------------
    // Canned-response tests. Everything below runs against a throwaway tokio TCP listener
    // on 127.0.0.1: no unit test in this module touches the network.
    // ---------------------------------------------------------------------------------

    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex as StdMutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    struct Canned {
        status: u16,
        headers: Vec<(&'static str, String)>,
        body: String,
        delay: Duration,
    }

    impl Canned {
        fn ok(body: impl Into<String>) -> Self {
            Self {
                status: 200,
                headers: Vec::new(),
                body: body.into(),
                delay: Duration::ZERO,
            }
        }

        fn status(status: u16, body: impl Into<String>) -> Self {
            Self {
                status,
                headers: Vec::new(),
                body: body.into(),
                delay: Duration::ZERO,
            }
        }

        fn header(mut self, key: &'static str, value: impl Into<String>) -> Self {
            self.headers.push((key, value.into()));
            self
        }
    }

    #[derive(Debug, Clone)]
    struct Seen {
        path: String,
        cookie: Option<String>,
        user_agent: Option<String>,
        /// How many `user-agent:` header lines the request actually carried.
        user_agent_count: usize,
        at: Instant,
    }

    struct TestServer {
        base: String,
        seen: Arc<StdMutex<Vec<Seen>>>,
    }

    impl TestServer {
        fn url(&self, path: &str) -> String {
            format!("{}{}", self.base, path)
        }
    }

    async fn spawn_server<F>(responder: F) -> TestServer
    where
        F: Fn(&str) -> Canned + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback listener");
        let addr = listener.local_addr().expect("local addr");
        let seen: Arc<StdMutex<Vec<Seen>>> = Arc::new(StdMutex::new(Vec::new()));
        let seen_by_task = seen.clone();
        let responder = Arc::new(responder);
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let seen = seen_by_task.clone();
                let responder = responder.clone();
                tokio::spawn(async move {
                    let raw = read_request(&mut stream).await;
                    let path = raw
                        .lines()
                        .next()
                        .unwrap_or_default()
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or_default()
                        .to_string();
                    let cookie = raw
                        .lines()
                        .find(|line| line.to_ascii_lowercase().starts_with("cookie:"))
                        .and_then(|line| line.split_once(':'))
                        .map(|(_, value)| value.trim().to_string());
                    let user_agent = raw
                        .lines()
                        .find(|line| line.to_ascii_lowercase().starts_with("user-agent:"))
                        .and_then(|line| line.split_once(':'))
                        .map(|(_, value)| value.trim().to_string());
                    let user_agent_count = raw
                        .lines()
                        .filter(|line| line.to_ascii_lowercase().starts_with("user-agent:"))
                        .count();
                    {
                        let mut guard = seen.lock().unwrap_or_else(|e| e.into_inner());
                        guard.push(Seen {
                            path,
                            cookie,
                            user_agent,
                            user_agent_count,
                            at: Instant::now(),
                        });
                    }
                    let resp = (*responder)(&raw);
                    if !resp.delay.is_zero() {
                        tokio::time::sleep(resp.delay).await;
                    }
                    let reason = match resp.status {
                        200 => "OK",
                        302 => "Found",
                        429 => "Too Many Requests",
                        503 => "Service Unavailable",
                        _ => "Status",
                    };
                    let mut head = format!(
                        "HTTP/1.1 {} {}\r\ncontent-length: {}\r\nconnection: close\r\n",
                        resp.status,
                        reason,
                        resp.body.len()
                    );
                    for (key, value) in &resp.headers {
                        head.push_str(&format!("{key}: {value}\r\n"));
                    }
                    head.push_str("\r\n");
                    let _ = stream.write_all(head.as_bytes()).await;
                    let _ = stream.write_all(resp.body.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });
        TestServer {
            base: format!("http://{addr}"),
            seen,
        }
    }

    async fn read_request(stream: &mut TcpStream) -> String {
        let mut buf: Vec<u8> = Vec::with_capacity(1024);
        let mut chunk = [0u8; 1024];
        loop {
            let read = match stream.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            buf.extend_from_slice(&chunk[..read]);
            if let Some(head_end) = find_subslice(&buf, b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..head_end]).to_ascii_lowercase();
                let content_length = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if buf.len() >= head_end + 4 + content_length {
                    break;
                }
            }
            if buf.len() > 128 * 1024 {
                break;
            }
        }
        String::from_utf8_lossy(&buf).to_string()
    }

    fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() {
            return Some(0);
        }
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    fn http_with(min_interval_ms: u64, retries: u32) -> Http {
        let mut cfg: crate::config::Config = toml::from_str("").expect("default config");
        cfg.engine.min_interval_ms = min_interval_ms;
        cfg.engine.retries = retries;
        cfg.engine.request_timeout_ms = 5_000;
        cfg.engine.connect_timeout_ms = 2_000;
        Http::new(&cfg.engine).expect("http client")
    }

    fn sorted_arrivals(server: &TestServer) -> Vec<Instant> {
        let mut times: Vec<Instant> = {
            let guard = server.seen.lock().unwrap_or_else(|e| e.into_inner());
            guard.iter().map(|seen| seen.at).collect()
        };
        times.sort();
        times
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_requests_to_one_provider_are_paced_without_deadlock() {
        let server = spawn_server(|_| Canned::ok("ok")).await;
        let http = Arc::new(http_with(50, 0));
        let url = server.url("/search?q=rust");
        let interval = Duration::from_millis(50);
        let started = Instant::now();
        let work: Vec<_> = (0..6)
            .map(|_| {
                let http = http.clone();
                let url = url.clone();
                tokio::spawn(async move {
                    http.get("paced", &url, &[], interval)
                        .await
                        .map(|resp| resp.status)
                })
            })
            .collect();
        // The whole point of pacing outside the lock: a bug here deadlocks the search.
        let joined = tokio::time::timeout(Duration::from_secs(10), futures::future::join_all(work))
            .await
            .expect("pacing deadlocked: six concurrent requests never completed");
        for result in joined {
            assert_eq!(result.expect("join").expect("request"), 200);
        }
        let elapsed = started.elapsed();
        assert_eq!(
            server.seen.lock().unwrap_or_else(|e| e.into_inner()).len(),
            6
        );
        let times = sorted_arrivals(&server);
        for window in times.windows(2) {
            let gap = window[1].duration_since(window[0]);
            // floor is 50 ms (+jitter); allow a little slack for scheduler/loopback timing
            assert!(
                gap >= Duration::from_millis(45),
                "requests were not paced: gap {gap:?}"
            );
        }
        // 5 enforced floors of >= 50 ms is the lower bound for six serialised starts
        assert!(
            elapsed >= Duration::from_millis(240),
            "six starts at a 50 ms floor finished in {elapsed:?}"
        );
        let min_gap = times
            .windows(2)
            .map(|window| window[1].duration_since(window[0]))
            .min()
            .unwrap_or_default();
        eprintln!(
            "pacing measurement: 6 concurrent starts at a 50 ms floor in {elapsed:?} (min gap {min_gap:?})"
        );
    }

    #[tokio::test]
    async fn warmup_runs_once_and_the_cookie_is_presented_to_the_search() {
        let server = spawn_server(|raw| {
            if raw.starts_with("GET /home") {
                Canned::ok("<html>home</html>").header("set-cookie", "sess=abc123; Path=/")
            } else {
                Canned::ok("<html>results</html>")
            }
        })
        .await;
        let http = http_with(10, 0);
        let interval = Duration::from_millis(10);
        let home = server.url("/home");
        assert!(http.warmup("warm", &home, interval).await);
        assert!(!http.warmup("warm", &home, interval).await);
        assert_eq!(
            server.seen.lock().unwrap_or_else(|e| e.into_inner()).len(),
            1,
            "a provider must be warmed up at most once per process"
        );

        let resp = http
            .get("warm", &server.url("/search?q=x"), &[], interval)
            .await
            .expect("search after warmup");
        assert!(resp.is_success());
        let seen = {
            let guard = server.seen.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1].path, "/search?q=x");
        assert_eq!(
            seen[1].cookie.as_deref(),
            Some("sess=abc123"),
            "the session cookie from warmup must be sent with the search"
        );
    }

    #[tokio::test]
    async fn concurrent_first_searches_share_one_warmup() {
        let server = spawn_server(|_| Canned::ok("ok")).await;
        let http = Arc::new(http_with(5, 0));
        let home = server.url("/home");
        let mut tasks = Vec::new();
        for _ in 0..5 {
            let http = http.clone();
            let home = home.clone();
            tasks.push(tokio::spawn(async move {
                http.warmup("shared", &home, Duration::from_millis(5)).await
            }));
        }
        let claimed =
            tokio::time::timeout(Duration::from_secs(5), futures::future::join_all(tasks))
                .await
                .expect("warmup deadlocked");
        let performed = claimed
            .into_iter()
            .filter(|result| result.as_ref().is_ok_and(|did_run| *did_run))
            .count();
        assert_eq!(performed, 1, "exactly one caller may perform the warmup");
        assert_eq!(
            server.seen.lock().unwrap_or_else(|e| e.into_inner()).len(),
            1
        );
    }

    #[tokio::test]
    async fn retry_after_is_honoured_literally() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_for_server = calls.clone();
        let server = spawn_server(move |_| {
            if calls_for_server.fetch_add(1, Ordering::SeqCst) == 0 {
                Canned::status(429, "slow down").header("retry-after", "1")
            } else {
                Canned::ok("ok")
            }
        })
        .await;
        let http = http_with(5, 1);
        let started = Instant::now();
        let resp = http
            .get("limited", &server.url("/s"), &[], Duration::from_millis(5))
            .await
            .expect("the retry after Retry-After should succeed");
        let elapsed = started.elapsed();
        assert_eq!(resp.status, 200);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(
            elapsed >= Duration::from_millis(1_000),
            "Retry-After: 1 was not honoured: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn a_long_retry_after_is_reported_instead_of_parked_on() {
        let server =
            spawn_server(|_| Canned::status(429, "later").header("retry-after", "120")).await;
        let http = http_with(5, 2);
        let started = Instant::now();
        let err = http
            .get("limited", &server.url("/s"), &[], Duration::from_millis(5))
            .await
            .expect_err("must not retry a 120 s wait");
        assert!(matches!(
            err,
            ProviderError::RateLimited {
                retry_after: Some(120)
            }
        ));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "a long Retry-After must be returned, not slept on"
        );
        assert_eq!(
            server.seen.lock().unwrap_or_else(|e| e.into_inner()).len(),
            1
        );
    }

    #[tokio::test]
    async fn a_redirect_chain_ending_on_a_challenge_is_a_block() {
        let server = spawn_server(|raw| {
            if raw.starts_with("GET /search") {
                Canned::status(302, "").header("location", "/captcha")
            } else {
                // empty body: only the final URL identifies the challenge
                Canned::ok("")
            }
        })
        .await;
        let http = http_with(5, 0);
        let err = http
            .get(
                "ddg",
                &server.url("/search?q=x"),
                &[],
                Duration::from_millis(5),
            )
            .await
            .expect_err("a redirect to a challenge must not look like an empty SERP");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err:?}");
        assert!(
            err.reason().contains("challenge"),
            "reason should name the cause: {}",
            err.reason()
        );
    }

    #[tokio::test]
    async fn an_interstitial_200_is_a_block_not_an_empty_result() {
        let server = spawn_server(|_| {
            Canned::ok(
                "<html><head><title>Just a moment...</title></head>\
                 <body>Checking your browser before accessing the site</body></html>",
            )
        })
        .await;
        let http = http_with(5, 0);
        let err = http
            .get(
                "cf",
                &server.url("/search?q=x"),
                &[],
                Duration::from_millis(5),
            )
            .await
            .expect_err("interstitial must be Blocked");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err:?}");
    }

    #[tokio::test]
    async fn oversized_bodies_are_truncated_while_streaming() {
        let big = "a".repeat(MAX_BODY_BYTES + 8_192);
        let server = spawn_server(move |_| Canned::ok(big.clone())).await;
        let http = http_with(5, 0);
        let resp = http
            .get("big", &server.url("/s"), &[], Duration::from_millis(5))
            .await
            .expect("oversized body");
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body.len(), MAX_BODY_BYTES);
    }

    #[tokio::test]
    async fn a_provider_supplied_user_agent_replaces_the_browser_one_exactly_once() {
        let server = spawn_server(|_| Canned::ok("ok")).await;
        let http = http_with(5, 0);
        let descriptive = "NeoSage/0.1 (search proxy; +https://example.org/contact)";
        let resp = http
            .get(
                "nominatim",
                &server.url("/search?q=x"),
                &[("user-agent", descriptive)],
                Duration::from_millis(5),
            )
            .await
            .expect("request");
        assert_eq!(resp.status, 200);
        let seen = {
            let guard = server.seen.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        assert_eq!(seen.len(), 1);
        assert_eq!(
            seen[0].user_agent.as_deref(),
            Some(descriptive),
            "the adapter's descriptive UA must win over the rotating browser UA"
        );
        assert_eq!(
            seen[0].user_agent_count, 1,
            "a request must never carry two user-agent headers"
        );
    }

    #[tokio::test]
    async fn a_per_provider_timeout_override_is_applied_per_request() {
        let server = spawn_server(|_| Canned {
            status: 200,
            headers: Vec::new(),
            body: "late but healthy".to_string(),
            delay: Duration::from_millis(300),
        })
        .await;
        let http = http_with(5, 0);

        // A declared budget shorter than the server's latency must time out...
        http.set_request_timeout("strict", Duration::from_millis(100));
        let err = http
            .get("strict", &server.url("/s"), &[], Duration::from_millis(5))
            .await
            .expect_err("the short override must fire");
        assert!(matches!(err, ProviderError::Timeout), "{err:?}");

        // ...and a longer one on a different provider must let the same server answer.
        http.set_request_timeout("patient", Duration::from_secs(3));
        let started = Instant::now();
        let resp = http
            .get("patient", &server.url("/s"), &[], Duration::from_millis(5))
            .await
            .expect("the patient provider must be allowed to finish");
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, "late but healthy");
        assert!(started.elapsed() >= Duration::from_millis(250));
    }

    #[tokio::test]
    async fn user_agents_rotate_and_stay_browser_shaped() {
        let server = spawn_server(|_| Canned::ok("ok")).await;
        let http = http_with(1, 0);
        for _ in 0..8 {
            let resp = http
                .get("ua", &server.url("/s"), &[], Duration::from_millis(1))
                .await
                .expect("request");
            assert_eq!(resp.status, 200);
        }
        let agents: std::collections::HashSet<String> = {
            let guard = server.seen.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .filter_map(|seen| seen.user_agent.clone())
                .collect()
        };
        assert!(agents.len() > 1, "the user agent never rotated: {agents:?}");
        for agent in &agents {
            assert!(agent.starts_with("Mozilla/5.0"), "{agent}");
        }
    }
}
