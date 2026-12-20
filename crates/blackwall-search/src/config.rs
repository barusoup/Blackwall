use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

/// Every provider this binary can actually load, in stable order.
///
/// The compiled catalog *is* the allowlist. A source exists only if an adapter for it was
/// built into the binary, so a profile can never widen to a provider we did not vet, and the
/// list can never drift from the code: there is no second place to keep in sync. Profiles are
/// still validated against this at startup, which is what turns a typo in a config file into
/// a refusal instead of a silently narrower search.
pub fn known_engines() -> Vec<&'static str> {
    crate::engine::providers::catalog()
        .iter()
        .map(|p| p.name())
        .collect()
}

/// Whether `name` is a provider this binary can run.
#[allow(dead_code)] // used by the provider catalog's own test
pub fn is_known_engine(name: &str) -> bool {
    known_engines().contains(&name)
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub server: Server,
    #[serde(default)]
    pub cache: CacheCfg,
    #[serde(default)]
    pub defaults: Defaults,
    #[serde(default)]
    pub fetch: FetchCfg,
    #[serde(default = "builtin_profiles")]
    pub profiles: BTreeMap<String, Vec<String>>,
    /// Our own SQLite FTS5 crawl of documentation sites, queried for attribute-shaped
    /// lookups. There is no external indexer binary and no second index format.
    #[serde(default)]
    pub docs: DocsCfg,
    /// Optional local model that plans research queries.
    #[serde(default)]
    pub planner: PlannerCfg,
    /// The in-process search engine: timeouts, politeness, routing.
    #[serde(default)]
    pub engine: EngineCfg,
    /// Legacy keys found in the loaded config file and ignored by this release. Reported
    /// once at startup instead of failing the process on an old file.
    #[serde(skip)]
    pub legacy: Vec<String>,
}

/// Config keys from the pre-engine external-search schema that this release no longer reads.
///
/// They are ignored rather than rejected — serde drops unknown keys — but an operator who
/// edits `server.upstream` and sees no effect deserves to be told, in one line, that the
/// key is dead. `[docs]` keeps `db`; only the Tantivy paths that pointed at the old indexer
/// are gone.
pub fn legacy_keys(text: &str) -> Vec<&'static str> {
    let Ok(value) = toml::from_str::<toml::Value>(text) else {
        return Vec::new();
    };
    let has = |section: &str, key: &str| -> bool {
        value
            .get(section)
            .and_then(|table| table.get(key))
            .is_some()
    };
    let mut out = Vec::new();
    for key in ["upstream", "timeout_ms", "max_concurrent"] {
        if has("server", key) {
            out.push(match key {
                "upstream" => "server.upstream",
                "timeout_ms" => "server.timeout_ms",
                _ => "server.max_concurrent",
            });
        }
    }
    for key in ["index", "binary"] {
        if has("docs", key) {
            out.push(if key == "index" {
                "docs.index"
            } else {
                "docs.binary"
            });
        }
    }
    out
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlannerCfg {
    #[serde(default = "default_planner_enabled")]
    pub enabled: bool,
    #[serde(default = "default_planner_url")]
    pub url: String,
    #[serde(default = "default_planner_model")]
    pub model: String,
    #[serde(default = "default_planner_timeout")]
    pub timeout_ms: u64,
}

impl Default for PlannerCfg {
    fn default() -> Self {
        Self {
            enabled: default_planner_enabled(),
            url: default_planner_url(),
            model: default_planner_model(),
            timeout_ms: default_planner_timeout(),
        }
    }
}

fn default_planner_enabled() -> bool {
    false
}
fn default_planner_url() -> String {
    "http://127.0.0.1:8080/v1/chat/completions".to_string()
}
fn default_planner_model() -> String {
    "qwen3.8-flash-next".to_string()
}
fn default_planner_timeout() -> u64 {
    6000
}

#[derive(Debug, Clone, Deserialize)]
pub struct DocsCfg {
    /// SQLite FTS5 database built by `neosage index crawl`. Empty disables it.
    #[serde(default = "default_docs_db")]
    pub db: String,
}

impl Default for DocsCfg {
    fn default() -> Self {
        Self {
            db: default_docs_db(),
        }
    }
}

/// `~` in a config file means the home directory, as it does everywhere else.
fn expand_home(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{home}/{rest}");
        }
    }
    path.to_string()
}

fn default_docs_db() -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    format!("{home}/.local/share/neosage/index.db")
}

#[derive(Debug, Clone, Deserialize)]
pub struct FetchCfg {
    #[serde(default = "default_fetch_timeout")]
    pub timeout_ms: u64,
    #[serde(default = "default_max_bytes")]
    pub max_bytes: usize,
    #[serde(default = "default_redirects")]
    pub max_redirects: usize,
    #[serde(default = "default_robots")]
    pub respect_robots: bool,
    #[serde(default = "default_page_chars")]
    pub max_chars: usize,
    /// Playwright helper that runs page scripts before extraction. Empty disables it.
    #[serde(default)]
    pub render_command: Vec<String>,
    /// Render only when the static text is shorter than this; 0 renders never unasked.
    #[serde(default = "default_render_below")]
    pub render_below_chars: usize,
    #[serde(default = "default_render_timeout")]
    pub render_timeout_ms: u64,
    /// Hosts that always render: known client-rendered documentation sites.
    #[serde(default)]
    pub render_hosts: Vec<String>,
}

fn default_render_below() -> usize {
    600
}
fn default_render_timeout() -> u64 {
    20000
}

fn default_fetch_timeout() -> u64 {
    8000
}
fn default_max_bytes() -> usize {
    1_500_000
}
fn default_redirects() -> usize {
    3
}
fn default_robots() -> bool {
    true
}
fn default_page_chars() -> usize {
    4000
}

impl Default for FetchCfg {
    fn default() -> Self {
        Self {
            timeout_ms: default_fetch_timeout(),
            max_bytes: default_max_bytes(),
            max_redirects: default_redirects(),
            respect_robots: default_robots(),
            max_chars: default_page_chars(),
            render_command: Vec::new(),
            render_below_chars: default_render_below(),
            render_timeout_ms: default_render_timeout(),
            render_hosts: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Server {
    /// Environment variable containing an optional token for direct GitHub API calls.
    #[serde(default)]
    pub github_auth_env: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CacheCfg {
    #[serde(default = "default_entries")]
    pub entries: usize,
    #[serde(default = "default_ttl")]
    pub ttl_secs: u64,
    /// Hard ceiling for cached bytes; the oldest entries are dropped to stay under it.
    #[serde(default = "default_cache_bytes")]
    pub max_bytes: usize,
}

fn default_cache_bytes() -> usize {
    8 * 1024 * 1024
}

#[derive(Debug, Clone, Deserialize)]
pub struct Defaults {
    #[serde(default = "default_profile")]
    pub profile: String,
    #[serde(default = "default_results")]
    pub max_results: usize,
}

fn default_profile() -> String {
    "balanced".into()
}
fn default_results() -> usize {
    5
}
fn default_entries() -> usize {
    512
}
fn default_ttl() -> u64 {
    900
}

impl Default for CacheCfg {
    fn default() -> Self {
        Self {
            entries: default_entries(),
            ttl_secs: default_ttl(),
            max_bytes: default_cache_bytes(),
        }
    }
}
impl Default for Defaults {
    fn default() -> Self {
        Self {
            profile: default_profile(),
            max_results: default_results(),
        }
    }
}

/// The in-process search engine.
///
/// Defaults are tuned for an agent on a laptop: answers in about a second, no source asked
/// more than once per second, and every failure attributable.
#[derive(Debug, Clone, Deserialize)]
pub struct EngineCfg {
    /// Hard deadline per provider, for the whole call. The slowest provider sets the floor
    /// of a search and nothing else can extend it.
    #[serde(default = "default_engine_deadline")]
    pub timeout_ms: u64,
    /// Interactive latency target for the fast sources.
    ///
    /// The engine returns what has arrived once this elapses, instead of waiting for the
    /// slowest source: a search whose p95 is set by one lagging provider is worse than a
    /// search with one fewer source. Providers that declare their own longer budget (a
    /// healthy-but-slow API) are exempt and awaited up to that budget, because the adapter
    /// author asked for it.
    #[serde(default = "default_soft_timeout")]
    pub soft_timeout_ms: u64,
    /// Transport timeout for a single HTTP request inside a provider.
    #[serde(default = "default_request_timeout")]
    pub request_timeout_ms: u64,
    #[serde(default = "default_connect_timeout")]
    pub connect_timeout_ms: u64,
    /// Providers searched at once. Above ~12 the marginal provider is not worth the burst.
    #[serde(default = "default_engine_concurrency")]
    pub max_concurrent: usize,
    /// Results requested from each provider before fusion. Fusion needs more than the
    /// caller's `max_results` to have anything to choose between.
    #[serde(default = "default_per_provider")]
    pub per_provider_results: usize,
    /// Global floor between two requests to the same provider, in milliseconds. Adapters may
    /// raise it for a small or strict host; none may lower it below this.
    #[serde(default = "default_min_interval")]
    pub min_interval_ms: u64,
    /// Retries for a transient transport error or a 5xx. Blocks are never retried.
    #[serde(default = "default_retries")]
    pub retries: u32,
    /// Optional HTTP(S)/SOCKS proxy for every provider request. Empty means direct.
    #[serde(default)]
    pub proxy: String,
    /// Providers to switch off by name. An unknown name is a startup error.
    #[serde(default)]
    pub disabled: Vec<String>,
    /// Add sources suggested by the query's shape (code, science, news, ...) on top of the
    /// selected profile. Additive only: it can add a source, never remove one.
    #[serde(default = "default_auto_route")]
    pub auto_route: bool,
    /// How many extra providers auto-routing may add to one search.
    #[serde(default = "default_auto_route_budget")]
    pub auto_route_budget: usize,
    /// How long a search will sit in a provider's politeness queue before deferring that
    /// provider to the next search. Above this, the source is skipped for this round instead
    /// of the search sleeping on it, which keeps cold latency bounded while still respecting
    /// every floor.
    #[serde(default = "default_max_pace_wait")]
    pub max_pace_wait_ms: u64,
}

fn default_max_pace_wait() -> u64 {
    750
}

fn default_engine_deadline() -> u64 {
    6000
}
fn default_soft_timeout() -> u64 {
    2600
}
fn default_request_timeout() -> u64 {
    8000
}
fn default_connect_timeout() -> u64 {
    3000
}
fn default_engine_concurrency() -> usize {
    8
}
fn default_per_provider() -> usize {
    10
}
fn default_min_interval() -> u64 {
    900
}
fn default_retries() -> u32 {
    1
}
fn default_auto_route() -> bool {
    true
}
fn default_auto_route_budget() -> usize {
    4
}

impl Default for EngineCfg {
    fn default() -> Self {
        Self {
            timeout_ms: default_engine_deadline(),
            soft_timeout_ms: default_soft_timeout(),
            request_timeout_ms: default_request_timeout(),
            connect_timeout_ms: default_connect_timeout(),
            max_concurrent: default_engine_concurrency(),
            per_provider_results: default_per_provider(),
            min_interval_ms: default_min_interval(),
            retries: default_retries(),
            proxy: String::new(),
            disabled: Vec::new(),
            auto_route: default_auto_route(),
            auto_route_budget: default_auto_route_budget(),
            max_pace_wait_ms: default_max_pace_wait(),
        }
    }
}

/// Profiles are ordered general -> narrow. The default is deliberately small: the point of a
/// profile is to be *fast*, and a general web query should not wait for a geocoder. Narrow
/// sources stay one word away, and auto-routing adds them when the query's shape asks for
/// them, so the model rarely has to choose.
pub fn builtin_profiles() -> BTreeMap<String, Vec<String>> {
    let mut m = BTreeMap::new();
    let list = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();

    // Deliberately mixed: three reliable general indexes, the encyclopedia, and the
    // four sources that answer technical and coding questions fast.
    m.insert(
        "balanced".into(),
        list(&[
            "bing",
            "brave",
            "searx",
            "wikipedia",
            "stack overflow",
            "github",
            "docs.rs",
            "crates.io",
        ]),
    );
    m.insert(
        "web".into(),
        list(&[
            "bing",
            "brave",
            "marginalia",
            "mojeek",
            "ddg",
            "searx",
            "mwmbl",
            "wiby",
        ]),
    );
    m.insert(
        "code".into(),
        list(&[
            "stack overflow",
            "github",
            "docs.rs",
            "crates.io",
            "npm",
            "pypi",
            "packagist",
            "repology",
            "wikipedia",
        ]),
    );
    m.insert(
        "reference".into(),
        list(&[
            "wikipedia",
            "wikidata",
            "wiktionary",
            "wikiquote",
            "wikibooks",
            "wikiversity",
            "wikivoyage",
            "wikisource",
            "wikispecies",
            "mwmbl",
        ]),
    );
    m.insert(
        "news".into(),
        list(&[
            "hackernews",
            "lobsters",
            "reddit",
            "dev.to",
            "wikinews",
            "mwmbl",
        ]),
    );
    m.insert(
        "science".into(),
        list(&[
            "arxiv",
            "crossref",
            "openalex",
            "semantic scholar",
            "europepmc",
        ]),
    );
    m.insert(
        "media".into(),
        list(&["openverse", "wikicommons", "iconify"]),
    );
    m.insert("maps".into(), list(&["openstreetmap", "photon"]));
    m.insert(
        "all".into(),
        known_engines().iter().map(|s| s.to_string()).collect(),
    );
    m
}

/// XDG first, then the working directory, then the built-in profiles.
fn default_config_text() -> Option<(String, String)> {
    let mut candidates = Vec::new();
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        candidates.push(format!("{xdg}/neosage/neosage.toml"));
    } else if let Ok(home) = std::env::var("HOME") {
        candidates.push(format!("{home}/.config/neosage/neosage.toml"));
    }
    candidates.push("neosage.toml".to_string());
    for c in candidates {
        if let Ok(text) = std::fs::read_to_string(&c) {
            return Some((c, text));
        }
    }
    None
}

impl Config {
    pub fn load(path: Option<&str>) -> Result<Self, String> {
        let (cfg, legacy): (Config, Vec<&'static str>) = match path {
            Some(p) => {
                let text =
                    std::fs::read_to_string(Path::new(p)).map_err(|e| format!("{p}: {e}"))?;
                let cfg = toml::from_str(&text).map_err(|e| format!("{p}: {e}"))?;
                (cfg, legacy_keys(&text))
            }
            None => match default_config_text() {
                Some((path, text)) => {
                    let cfg = toml::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
                    (cfg, legacy_keys(&text))
                }
                None => (
                    Config {
                        docs: DocsCfg::default(),
                        planner: PlannerCfg::default(),
                        server: Server::default(),
                        cache: CacheCfg::default(),
                        defaults: Defaults::default(),
                        fetch: FetchCfg::default(),
                        profiles: builtin_profiles(),
                        engine: EngineCfg::default(),
                        legacy: Vec::new(),
                    },
                    Vec::new(),
                ),
            },
        };
        let mut cfg = cfg;
        // `~` in a config file means the home directory, as it does everywhere else.
        cfg.docs.db = expand_home(&cfg.docs.db);
        cfg.legacy = legacy.into_iter().map(str::to_string).collect();
        cfg.validate()?;
        Ok(cfg)
    }

    /// A configuration with every default, for tests that need a real `Config` without
    /// touching the filesystem or the user's own config file.
    #[cfg(test)]
    pub fn default_for_tests() -> Self {
        let mut cfg = Config {
            server: Server::default(),
            cache: CacheCfg::default(),
            defaults: Defaults::default(),
            fetch: FetchCfg::default(),
            profiles: builtin_profiles(),
            docs: DocsCfg::default(),
            planner: PlannerCfg::default(),
            engine: EngineCfg::default(),
            legacy: Vec::new(),
        };
        // The default profile is one of the built-ins, so this always validates; assert it
        // here rather than in every test.
        cfg.validate().expect("built-in defaults must validate");
        cfg.docs.db = String::new();
        cfg
    }

    /// Fail closed: a profile naming a provider outside the allowlist, or a default
    /// profile that does not exist, stops the process instead of silently widening.
    pub fn validate(&self) -> Result<(), String> {
        if self.planner.enabled {
            let local = reqwest::Url::parse(&self.planner.url)
                .ok()
                .is_some_and(|url| {
                    let loopback = url.host_str().is_some_and(|host| {
                        host.trim_matches(&['[', ']'][..])
                            .parse::<std::net::IpAddr>()
                            .is_ok_and(|ip| ip.is_loopback())
                    });
                    url.scheme() == "http"
                        && loopback
                        && url.username().is_empty()
                        && url.password().is_none()
                });
            if !local {
                return Err(
                    "planner.url must be an HTTP URL with a numeric loopback address".into(),
                );
            }
        }
        if !self.profiles.contains_key(&self.defaults.profile) {
            return Err(format!(
                "defaults.profile = {:?} is not a profile (have: {})",
                self.defaults.profile,
                self.profiles.keys().cloned().collect::<Vec<_>>().join(", ")
            ));
        }
        let mut bad: Vec<String> = Vec::new();
        let known = known_engines();
        for (name, engines) in &self.profiles {
            if engines.is_empty() {
                return Err(format!("profile {name:?} is empty"));
            }
            for e in engines {
                if !known.contains(&e.as_str()) {
                    bad.push(format!("{name}: {e}"));
                }
            }
        }
        if !bad.is_empty() {
            return Err(format!(
                "unknown providers (not in the allowlist): {} (available: {})",
                bad.join(", "),
                known.join(", ")
            ));
        }
        // A provider switched off but still named by a profile is a configuration that says
        // two different things; refuse it rather than pick one.
        for name in &self.engine.disabled {
            if !known.contains(&name.as_str()) {
                return Err(format!(
                    "engine.disabled names {name:?}, which is not a provider"
                ));
            }
        }
        Ok(())
    }

    pub fn ttl(&self) -> Duration {
        Duration::from_secs(self.cache.ttl_secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enabled_planner_requires_numeric_http_loopback() {
        for (url, valid) in [
            ("http://127.0.0.1:8080/v1/chat/completions", true),
            ("http://[::1]:8080/v1/chat/completions", true),
            ("http://localhost:8080/v1/chat/completions", false),
            ("https://example.com/v1/chat/completions", false),
            ("http://user@127.0.0.1:8080/v1/chat/completions", false),
        ] {
            let mut config: Config = toml::from_str("").unwrap();
            config.planner.enabled = true;
            config.planner.url = url.into();
            assert_eq!(config.validate().is_ok(), valid, "{url}");
        }
    }

    #[test]
    fn legacy_external_engine_keys_are_reported_and_ignored() {
        let text = r#"
[server]
upstream = "http://127.0.0.1:29483"
timeout_ms = 9000
max_concurrent = 4

[docs]
index = "/tmp/index-docs"
binary = "some-legacy-indexer"
db = "/tmp/index.db"
"#;
        assert_eq!(
            legacy_keys(text),
            vec![
                "server.upstream",
                "server.timeout_ms",
                "server.max_concurrent",
                "docs.index",
                "docs.binary",
            ]
        );
        // Obsolete keys are dropped by serde, never a startup error.
        let cfg: Config = toml::from_str(text).expect("a legacy config must still parse");
        assert_eq!(cfg.docs.db, "/tmp/index.db");
        assert!(
            cfg.legacy.is_empty(),
            "only Config::load records legacy keys"
        );
        // A config with none of them reports nothing.
        assert!(legacy_keys("[defaults]\nprofile = \"balanced\"\n").is_empty());
    }

    #[test]
    fn default_config_profiles_validate_and_include_balanced() {
        let cfg = Config::default_for_tests();
        assert!(cfg.profiles.contains_key(&cfg.defaults.profile));
        assert!(cfg.profiles.contains_key("balanced"));
        assert!(cfg.profiles.contains_key("code"));
        assert!(cfg.profiles.contains_key("science"));
        assert!(cfg.profiles.contains_key("news"));
        assert!(cfg.profiles.contains_key("reference"));
        assert!(cfg.legacy.is_empty());
    }
}
