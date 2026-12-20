//! Small, opinionated reranking on top of the engine's fused order.
//!
//! Search engines rank by link and relevance signals; an agent wants the page that
//! answers the question. Two cheap signals consistently separate them: the host is the
//! project's own documentation, and the page is a doc page rather than a content farm.

/// Hosts whose pages are the authoritative answer for their own topic.
const OFFICIAL: &[&str] = &[
    "docs.rs",
    "doc.rust-lang.org",
    "docs.python.org",
    "developer.mozilla.org",
    "kubernetes.io",
    "docs.docker.com",
    "postgresql.org",
    "sqlite.org",
    "nginx.org",
    "git-scm.com",
    "typescriptlang.org",
    "kernel.org",
    "netfilter.org",
    "nftables.org",
    "go.dev",
    "pkg.go.dev",
    "cppreference.com",
    "man7.org",
    "huggingface.co",
    "github.com",
    "stackoverflow.com",
    "serverfault.com",
    "superuser.com",
    "arxiv.org",
    "wikipedia.org",
    "rust-lang.org",
    "python.org",
    "nodejs.org",
    "react.dev",
    "vuejs.org",
    "rust-lang.github.io",
    "blog.rust-lang.org",
    "tokio.rs",
    "serde.rs",
    "nextjs.org",
    "svelte.dev",
    "ziglang.org",
    "pytorch.org",
    "numpy.org",
    "learn.microsoft.com",
    "developer.apple.com",
    "cloud.google.com",
    "aws.amazon.com",
    "w3.org",
    "ietf.org",
    "rfc-editor.org",
    "nih.gov",
    "nasa.gov",
    "who.int",
    "britannica.com",
    "reuters.com",
    "apnews.com",
];

/// Tutorial mills: optimised for search traffic, not for answering a specific question.
const FARMS: &[&str] = &[
    "geeksforgeeks.org",
    "w3schools.com",
    "tutorialspoint.com",
    "javatpoint.com",
    "freecodecamp.org",
    "programiz.com",
    "scaler.com",
    "educative.io",
    "medium.com",
    "dev.to",
    "llmpricing.dev",
    "phoronix.com",
];

/// Package registries answer almost any query with a package page; useful when the
/// question is about a package, noise otherwise.
const REGISTRIES: &[&str] = &[
    "npmjs.com",
    "pypi.org",
    "packagist.org",
    "rubygems.org",
    "crates.io",
];

fn host(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
        .unwrap_or_default()
}

fn matches(host: &str, list: &[&str]) -> bool {
    list.iter()
        .any(|d| host == *d || host.ends_with(&format!(".{d}")))
}

/// Multiplier on the fused rank. A registry or a content farm cannot outrank the
/// project's own documentation just because one engine happens to list it first; with
/// a multiplier it still wins when nothing better exists.
pub fn weight(url: &str) -> f64 {
    let h = host(url);
    if h.is_empty() {
        return 1.0;
    }
    if matches(&h, FARMS) {
        return 0.45;
    }
    if matches(&h, REGISTRIES) {
        return 0.35;
    }
    if matches(&h, OFFICIAL) {
        return 1.15;
    }
    1.0
}

/// Small additive nudge for pages that look like reference documentation.
pub fn bonus(url: &str) -> f64 {
    let u = url.to_ascii_lowercase();
    if u.contains("/docs/") || u.contains("/doc/") || u.contains("reference") || u.contains("/api/")
    {
        0.05
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_docs_outrank_a_tutorial_farm() {
        assert!(weight("https://docs.rs/axum/latest/axum/middleware/") > 1.0);
        assert!(weight("https://www.geeksforgeeks.org/x/") < 1.0);
        assert!(weight("https://www.npmjs.com/package/left-pad") < 0.5);
    }

    #[test]
    fn a_registry_never_beats_official_docs_at_equal_rank() {
        let official = 1.0 * weight("https://docs.rs/tokio/latest/tokio/");
        let registry = 1.0 * weight("https://crates.io/crates/tokio");
        assert!(official > registry, "{official} should beat {registry}");
    }

    #[test]
    fn unknown_hosts_stay_neutral() {
        assert_eq!(weight("https://example.com/page"), 1.0);
        assert_eq!(bonus("https://example.com/page"), 0.0);
    }

    #[test]
    fn subdomains_match_their_domain() {
        assert!(weight("https://en.wikipedia.org/wiki/Rust") > 1.0);
        assert!(weight("https://blog.geeksforgeeks.org/x") < 1.0);
    }

    #[test]
    fn unparseable_urls_do_not_change_order() {
        assert_eq!(weight("not a url"), 1.0);
        assert_eq!(bonus("not a url"), 0.0);
    }
}
