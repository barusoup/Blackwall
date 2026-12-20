//! Query preparation and intent detection.
//!
//! Two jobs, both small and both load-bearing.
//!
//! **Preparation** is what makes a query safe to put in a URL: strip control characters,
//! collapse whitespace, drop the things providers choke on, and bound the length. A model
//! will happily send a 3,000-character prompt as a "query"; no provider wants that, and
//! long queries are also a behavioural fingerprint.
//!
//! **Intent detection** decides which *kinds* of source to add. It is a heuristic and it is
//! allowed to be wrong: the default profile already covers general web, and detection only
//! ever *adds* sources that a static profile would miss (a version-number question also gets
//! the documentation index treatment, a paper-looking question also gets OpenAlex). Being
//! wrong costs one extra concurrent request that returns nothing, which is cheap next to
//! missing the only source that had the answer.

use crate::engine::providers::Kind;

/// Providers reject or truncate very long queries; 512 is well past useful and well under
/// every limit we know of.
pub const MAX_QUERY_CHARS: usize = 512;

/// Normalise a query for transport.
///
/// - control characters and line breaks become spaces (a newline inside a URL parameter is
///   how a request gets mangled);
/// - runs of whitespace collapse;
/// - the leading/trailing quotes a model likes to add are removed, because they reach the
///   provider as literal characters and change the result set;
/// - a site: operator survives, since it is a real provider feature.
pub fn prepare(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_QUERY_CHARS));
    let mut last_space = true;
    let mut emitted = 0usize;
    for ch in raw.chars() {
        // Control characters, format characters and zero-width joiners all become the word
        // break they were standing in for. Handing one to a provider means a mangled URL at
        // best and a rejected query at worst; a zero-width space can also make two different
        // queries look identical to a human while matching different terms.
        let ch = if ch.is_control() || is_invisible(ch) {
            ' '
        } else {
            ch
        };
        if ch.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(ch);
            last_space = false;
            emitted += 1;
            if emitted >= MAX_QUERY_CHARS {
                break;
            }
        }
    }
    let trimmed = out.trim();
    // Only strip a *matched* pair; a query for `"error TS2345"` (with quotes the user wants)
    // keeps them when the closing quote is part of the phrase.
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        let inner = &trimmed[1..trimmed.len() - 1];
        if !inner.contains('"') {
            return inner.trim().to_string();
        }
    }
    trimmed.to_string()
}

/// Characters that are invisible but are not `char::is_control`: zero-width spaces, bidi
/// overrides, soft hyphens and the BOM. They cannot be rendered in a result list, and a
/// provider that receives one may treat the query as different from the one a user typed.
fn is_invisible(ch: char) -> bool {
    matches!(ch,
        '\u{00AD}'                  // soft hyphen
        | '\u{200B}'..='\u{200F}'   // zero-width space/joiners, LRM, RLM
        | '\u{202A}'..='\u{202E}'   // bidi embedding/override
        | '\u{2060}'..='\u{206F}'   // word joiner, invisible operators, bidi isolates
        | '\u{FEFF}'                // BOM / zero-width no-break space
    )
}

/// Days back for a freshness bucket, for providers that take a date range instead of a
/// named bucket.
pub fn freshness_days(freshness: Option<&str>) -> Option<u64> {
    match freshness {
        Some("day") => Some(1),
        Some("week") => Some(7),
        Some("month") => Some(31),
        Some("year") => Some(365),
        _ => None,
    }
}

/// Unix seconds for `now - days`, for APIs that want an epoch bound.
pub fn since_epoch(days: u64) -> u64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    now.saturating_sub(days * 86_400)
}

/// `YYYY-MM-DD` for `now - days`, for providers that want a calendar date.
pub fn since_date(days: u64) -> String {
    let secs = since_epoch(days);
    let days_since_epoch = secs / 86_400;
    // Civil-from-days, the same algorithm chrono uses, without the dependency.
    let z = days_since_epoch as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

/// True when `needle` occurs in `haystack` as a whole word or phrase.
///
/// Plain `contains` is wrong for this list: `cli` matches "client", `repo` matches "report",
/// `image` matches "imagine", `commit` matches "commitment". Those false positives are not
/// free — each one adds a concurrent provider (and, with a hit, a result of the wrong kind),
/// and they make routing look erratic to an operator reading `providers`.
fn mentions(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut from = 0usize;
    while let Some(rel) = haystack[from..].find(needle) {
        let start = from + rel;
        let end = start + needle.len();
        let before_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        // advance one char (not one byte) so no occurrence is skipped and a multibyte
        // neighbour cannot land us mid-codepoint
        from = start + needle.chars().next().map_or(1, char::len_utf8);
        while from < haystack.len() && !haystack.is_char_boundary(from) {
            from += 1;
        }
        if from >= haystack.len() {
            break;
        }
    }
    false
}

/// Which source kinds a query probably needs beyond the default profile.
///
/// Order matters only for the diagnostics view; selection adds every kind returned.
pub fn detect_kinds(query: &str) -> Vec<Kind> {
    let low = query.to_ascii_lowercase();
    let mut kinds: Vec<Kind> = Vec::new();
    let has = |needles: &[&str]| needles.iter().any(|n| mentions(&low, n));

    // A repository/package/API question is best answered by the registries and the tracker.
    if has(&[
        "github",
        "gitlab",
        "repo",
        "repository",
        "crate",
        "cargo",
        "npm",
        "package",
        "dependency",
        "dependencies",
        "kubernetes",
        "docker",
        "kubectl",
        "commit",
        "pull request",
        "pull-request",
        "changelog",
        "release notes",
        "curl",
        "sdk",
        "cli",
    ]) {
        kinds.push(Kind::Code);
    }

    // A paper/citation/study question.
    if has(&[
        "paper",
        "preprint",
        "arxiv",
        "doi",
        "citation",
        "cited",
        "study",
        "dataset",
        "benchmark",
        "peer-reviewed",
        "et al",
        "survey",
        "meta-analysis",
        // "journal" is deliberately absent: `journal_mode`, `journalling` and "journal" as a
        // logging destination are far more common in an agent's queries than a request for a
        // periodical, and each false positive costs a provider request.
    ]) {
        kinds.push(Kind::Science);
    }

    // Release-note-shaped questions are news-shaped even when they are not news.
    if has(&[
        "latest",
        "newest",
        "released",
        "release",
        "announced",
        "launch",
        "today",
        "this week",
        "this month",
        "2025",
        "2026",
        "2027",
        "news",
        "update",
        "updated",
        "version",
        "roadmap",
        "deprecated",
        "breaking change",
    ]) {
        kinds.push(Kind::News);
    }

    // Encyclopedic fact rather than documentation.
    if has(&[
        "who is",
        "who was",
        "what is the capital",
        "population of",
        "born in",
        "founded",
        "history of",
        "meaning of",
        "definition of",
    ]) {
        kinds.push(Kind::Reference);
    }

    // A place question.
    if has(&[
        "where is",
        "coordinates",
        "latitude",
        "longitude",
        "map of",
        "located at",
    ]) {
        kinds.push(Kind::Maps);
    }

    // Images, audio, video, icons.
    if has(&[
        "image",
        "photo",
        "logo",
        "icon",
        "svg",
        "audio",
        "sound effect",
        "video",
        "footage",
        "music",
        "song",
    ]) {
        kinds.push(Kind::Media);
    }

    kinds
}

/// True when the query names a site to restrict to, so a provider `site:` operator is
/// already doing the work and the engine should not also rewrite it.
#[allow(dead_code)] // used by the routing policy when a caller passes a site: operator
pub fn names_a_site(query: &str) -> bool {
    let low = query.to_ascii_lowercase();
    low.contains("site:") || low.contains("inurl:")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_characters_never_reach_a_url() {
        let q = prepare("rust\n\r\tasync\u{0}runtime");
        assert!(!q.chars().any(|c| c.is_control()));
        assert_eq!(q, "rust async runtime");
    }

    #[test]
    fn whitespace_collapses_and_bounds_apply() {
        assert_eq!(prepare("  a   b  "), "a b");
        let long = "x".repeat(5000);
        assert!(prepare(&long).chars().count() <= MAX_QUERY_CHARS);
    }

    #[test]
    fn a_matched_quote_pair_is_removed_but_inner_quotes_are_kept() {
        assert_eq!(prepare("\"default port\""), "default port");
        assert_eq!(prepare("\"error \"TS2345\"\""), "\"error \"TS2345\"\"");
    }

    #[test]
    fn freshness_buckets_map_to_days() {
        assert_eq!(freshness_days(Some("day")), Some(1));
        assert_eq!(freshness_days(Some("year")), Some(365));
        assert_eq!(freshness_days(None), None);
        assert_eq!(freshness_days(Some("century")), None);
    }

    #[test]
    fn civil_dates_are_well_formed() {
        let d = since_date(0);
        assert_eq!(d.len(), 10);
        assert_eq!(&d[4..5], "-");
        let ancient = since_date(365 * 30);
        assert!(ancient < d);
        // 2024-02-29 exists; the conversion must not produce invalid calendar dates
        for days in [0u64, 1, 30, 365, 3650, 10950] {
            let s = since_date(days);
            let parts: Vec<u32> = s.split('-').map(|p| p.parse().unwrap()).collect();
            assert!((1..=12).contains(&parts[1]), "{s}");
            assert!((1..=31).contains(&parts[2]), "{s}");
        }
    }

    #[test]
    fn intent_detection_is_precise_on_clear_cases() {
        assert!(detect_kinds("tokio crate dependency").contains(&Kind::Code));
        assert!(detect_kinds("arxiv preprint on diffusion models").contains(&Kind::Science));
        assert!(detect_kinds("latest rust release notes").contains(&Kind::News));
        assert!(!detect_kinds("how do I sort a vector in rust").contains(&Kind::Science));
        assert!(detect_kinds("who is ada lovelace").contains(&Kind::Reference));
        assert!(detect_kinds("where is the eiffel tower").contains(&Kind::Maps));
        assert!(detect_kinds("svg icon for a database").contains(&Kind::Media));
    }

    #[test]
    fn site_operator_is_recognised() {
        assert!(names_a_site("site:docs.rs tokio"));
        assert!(!names_a_site("tokio docs"));
    }

    #[test]
    fn intent_detection_is_word_aware_not_substring_based() {
        // `contains` false positives: cli/client, repo/report, image/imagine,
        // paper/newspaper, commit/commitment. None of these may add a provider.
        assert!(!detect_kinds("configure the tls client certificate").contains(&Kind::Code));
        assert!(!detect_kinds("how to report a bug in firefox").contains(&Kind::Code));
        assert!(!detect_kinds("imagine a world without metadata").contains(&Kind::Media));
        assert!(!detect_kinds("a newspaper archive from 1950").contains(&Kind::Science));
        assert!(!detect_kinds("commitment to quality").contains(&Kind::Code));
        // and the real words still match
        assert!(detect_kinds("run the cli").contains(&Kind::Code));
        assert!(detect_kinds("clone the repository").contains(&Kind::Code));
        assert!(detect_kinds("download the image").contains(&Kind::Media));
        assert!(detect_kinds("read the paper").contains(&Kind::Science));
        assert!(detect_kinds("look at the commit").contains(&Kind::Code));
    }

    #[test]
    fn intent_detection_stays_quiet_on_plain_prose() {
        for q in [
            "explain the borrow checker",
            "how do I sort a vector",
            "difference between tcp and udp",
            "why is my build slow",
        ] {
            assert!(detect_kinds(q).is_empty(), "{q} -> {:?}", detect_kinds(q));
        }
    }

    #[test]
    fn intent_detection_matches_phrases_at_word_boundaries() {
        assert!(detect_kinds("open a pull request").contains(&Kind::Code));
        assert!(detect_kinds("open a pull-request").contains(&Kind::Code));
        assert!(detect_kinds("what is the capital of peru").contains(&Kind::Reference));
        assert!(detect_kinds("coordinates of the eiffel tower").contains(&Kind::Maps));
        // a phrase inside a longer word is not a match
        assert!(!detect_kinds("the whowas archive").contains(&Kind::Reference));
    }

    #[test]
    fn prepare_strips_control_and_invisible_characters() {
        let mut hostile = String::from("rust ");
        for c in '\u{0}'..='\u{9F}' {
            if c.is_control() {
                hostile.push(c);
            }
        }
        for c in ['\u{AD}', '\u{200B}', '\u{202E}', '\u{2066}', '\u{FEFF}'] {
            hostile.push(c);
        }
        hostile.push_str(" async runtime");
        let q = prepare(&hostile);
        assert!(
            !q.chars().any(|c| c.is_control()),
            "control char survived: {q:?}"
        );
        assert!(
            !q.chars().any(|c| matches!(c, '\u{AD}' | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{206F}' | '\u{FEFF}')),
            "invisible char survived: {q:?}"
        );
        assert_eq!(q, "rust async runtime");
        assert!(!q.starts_with(' ') && !q.ends_with(' '));
    }

    #[test]
    fn prepare_is_bounded_and_never_empty_for_a_real_query() {
        // a model can send a whole prompt; the bound counts characters, not bytes
        let long = "é".repeat(5_000);
        let q = prepare(&long);
        assert_eq!(q.chars().count(), MAX_QUERY_CHARS);
        assert!(prepare("\u{0}\n\t\u{200B}").is_empty());
    }
}
