//! Lexical ranking over passages. The SIGIR 2026 deep-research study found re-ranking
//! highly effective and passage units better than documents under a context budget, so
//! this is where the accuracy comes from.

const STOP: &[&str] = &[
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "her", "was", "one",
    "our", "out", "day", "get", "has", "him", "his", "how", "its", "may", "new", "now", "old",
    "see", "two", "way", "who", "boy", "did", "she", "use", "with", "from", "this", "that", "what",
    "when", "where", "which", "will", "your", "they", "have", "does", "into", "than", "then",
    "them", "these", "some", "such", "only", "also", "more", "most", "over", "very",
];

/// Enough normalisation to dedupe a URL between two queries: scheme and host case,
/// fragment, and a trailing path slash. The path and query are case-sensitive: their
/// bytes are preserved, including a final slash inside the query.
pub fn normalise_url(raw: &str) -> String {
    let trimmed = raw.trim();
    let no_frag = trimmed.split('#').next().unwrap_or(trimmed);
    // `get` never panics mid-character; a matched ASCII prefix makes the cut a
    // char boundary. The scheme itself is dropped for dedup, as before.
    let scheme_len = if no_frag
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
    {
        8
    } else if no_frag
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
    {
        7
    } else {
        0
    };
    let after_scheme = &no_frag[scheme_len..];
    // Only the authority is case-insensitive; path and query keep their bytes.
    let auth_end = after_scheme.find(['/', '?']).unwrap_or(after_scheme.len());
    // Dedupe trailing *path* slashes only, never one closing a query value.
    let (path, query) = match after_scheme[auth_end..].split_once('?') {
        Some((p, q)) => (p.trim_end_matches('/'), Some(q)),
        None => (after_scheme[auth_end..].trim_end_matches('/'), None),
    };
    let mut out = String::with_capacity(no_frag.len());
    out.push_str(&after_scheme[..auth_end].to_ascii_lowercase());
    out.push_str(path);
    if let Some(q) = query {
        out.push('?');
        out.push_str(q);
    }
    out
}

pub fn tokens(text: &str) -> Vec<String> {
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '.' && c != '-')
        .map(|t| t.trim_matches(['.', '-']).to_string())
        .filter(|t| t.len() > 2 && !STOP.contains(&t.as_str()))
        .collect()
}

/// How much of the query a text mentions, 0..1. Used to decide whether a snippet is
/// worth enriching and to rank passages.
pub fn coverage(query_terms: &[String], text: &str) -> f64 {
    if query_terms.is_empty() {
        return 0.0;
    }
    let low = text.to_ascii_lowercase();
    let hit = query_terms
        .iter()
        .filter(|t| low.contains(t.as_str()))
        .count();
    hit as f64 / query_terms.len() as f64
}

/// Token overlap between two queries, used to refuse re-running a near-duplicate search.
pub fn similarity(a: &str, b: &str) -> f64 {
    let sa: std::collections::HashSet<String> = tokens(a).into_iter().collect();
    let sb: std::collections::HashSet<String> = tokens(b).into_iter().collect();
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count() as f64;
    let union = sa.union(&sb).count() as f64;
    inter / union
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_duplicate_queries_are_detected() {
        assert!(similarity("default port for postgresql", "postgresql default port") > 0.99);
        assert!(similarity("redis appendonly", "git default branch") < 0.1);
    }

    #[test]
    fn urls_dedupe_across_scheme_and_fragment() {
        assert_eq!(
            normalise_url("HTTPS://Example.com/docs/#install"),
            normalise_url("http://example.com/docs")
        );
    }

    #[test]
    fn url_path_and_query_case_is_significant() {
        // A path that differs only by case names a different resource: keep them distinct.
        assert_ne!(
            normalise_url("https://example.com/Docs"),
            normalise_url("https://example.com/docs")
        );
        // Query bytes are preserved verbatim, including a final slash.
        assert_ne!(
            normalise_url("https://example.com/x?Case=Value/"),
            normalise_url("https://example.com/x?case=value")
        );
        assert!(normalise_url("https://example.com/x?a=b/").ends_with("?a=b/"));
        // Scheme and host stay case-insensitive, fragments are stripped, and a trailing
        // *path* slash still dedupes.
        assert_eq!(
            normalise_url("HTTPS://Example.COM/Docs/Page/#Section"),
            normalise_url("http://example.com/Docs/Page/")
        );
    }

    #[test]
    fn non_ascii_url_does_not_panic_and_keeps_what_matters() {
        // Exact review input: the old scheme check sliced u[..8] mid-character and
        // panicked. Host is lowercased (no-op here), path/query bytes survive.
        assert_eq!(
            normalise_url("http://例子.example/目录?Token=大小写/"),
            "例子.example/目录?Token=大小写/"
        );
        // Behaviors the review flagged as working must keep working.
        assert_eq!(normalise_url("HTTP://[::1]:8080/End/"), "[::1]:8080/End");
        assert_eq!(normalise_url("http://example.com//?a=b"), "example.com?a=b");
        assert_eq!(
            normalise_url("http://example.com/x///?a=b//"),
            "example.com/x?a=b//"
        );
    }

    #[test]
    fn coverage_is_relative_to_the_query() {
        let q = tokens("postgres default port");
        assert!(coverage(&q, "the default postgres port is 5432") > 0.99);
        assert_eq!(coverage(&q, "gardening"), 0.0);
        assert_eq!(coverage(&[], "anything"), 0.0);
    }

    #[test]
    fn identifiers_survive_tokenisation() {
        let t = tokens("set init.defaultBranch and depends_on");
        assert!(t.contains(&"init.defaultbranch".to_string()));
        assert!(t.contains(&"depends_on".to_string()));
    }
}
