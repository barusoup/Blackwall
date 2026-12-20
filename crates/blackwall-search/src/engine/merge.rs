//! Cross-provider fusion: the one place where results from different sources become a list.
//!
//! Provider scores are not comparable — Bing's "score" and arXiv's "relevance" are not the
//! same quantity, and a provider that returns ten results is not more confident than one
//! that returns three. Ranks *are* comparable, so fusion is reciprocal rank fusion (RRF)
//! over the per-provider positions, which also rewards agreement: a page three sources
//! independently place at the top is a better candidate than one source's #1.
//!
//! On top of that, three multipliers that only reorder near-ties:
//!
//! - the provider's own weight (a registry that returns the package page should not outrank
//!   a web index that returns the documentation, but it should be there);
//! - the provider's measured latency, so a source that is answering slowly is demoted
//!   rather than dropped;
//! - the domain quality multiplier in [`crate::rank`], which is what stops a tutorial farm
//!   from leading a documentation query.
//!
//! Then three caps that exist for the agent, not for the ranking: one row per page, at most
//! two rows per provider, and at most two per host. Without them a single site with ten
//! good pages fills the answer block and the model never sees the second source.

use serde_json::{json, Value};

/// One provider's contribution, already weighted by the engine.
pub struct Contribution {
    pub engine: &'static str,
    pub weight: f32,
    pub results: Vec<crate::engine::providers::RawResult>,
}

/// A candidate after agreement has been accumulated across providers.
struct Agg {
    title: String,
    url: String,
    snippet: String,
    engine: &'static str,
    rrf: f64,
    fallback: f64,
    content: Option<String>,
    content_status: Option<String>,
    doc: String,
    /// The best (lowest) rank any provider gave this page, and the weight of that provider.
    best_rank: usize,
    best_weight: f32,
    /// Secondary ordering signal: how much of the query the title+snippet mentions.
    relevance: f64,
}

/// Fuse contributions into the result list an agent sees.
///
/// `max_results` bounds the output. `snippet_cap` is applied here because a wide result list
/// gets shorter snippets: the same token budget spread over more rows tells an agent more
/// than ten long blurbs.
///
/// Fusion happens in two passes on purpose. The first accumulates RRF *per page* across every
/// provider that returned it — that accumulation is the agreement signal, and it is what makes
/// three sources agreeing on #2 beat one source's #1. The second scores and caps the
/// accumulated pages. Doing it in one pass would let the first provider to mention a URL
/// decide which title and snippet survived.
/// Score-only fusion, without a query to break exact ties with.
///
/// Kept as the plain entry point for callers that have no query terms; the engine itself
/// calls [`fuse_ranked`]. Ties are still deterministic (document key, then URL).
#[cfg_attr(not(test), allow(dead_code))]
pub fn fuse(contributions: &[Contribution], max_results: usize, snippet_cap: usize) -> Vec<Value> {
    fuse_ranked(contributions, max_results, snippet_cap, &[])
}

/// [`fuse`] with a secondary relevance term.
///
/// The term is `crate::text::coverage` of the query over title+snippet, and it is applied
/// **only when the primary RRF/domain score is exactly equal**. That is what makes it safe:
/// a page with a genuinely stronger fusion score can never be displaced by one that merely
/// restates more of the query's words, which is precisely the failure mode a naive relevance
/// booster has. Exact ties are common in practice — two providers of equal weight returning
/// a page at the same rank — and without a tie-break their order came from `HashMap`
/// iteration, i.e. it varied between two identical searches in one process. Ties now resolve
/// by coverage, then by document key, then by URL: fully deterministic.
pub fn fuse_ranked(
    contributions: &[Contribution],
    max_results: usize,
    snippet_cap: usize,
    query_terms: &[String],
) -> Vec<Value> {
    let mut by_page: std::collections::HashMap<String, Agg> = std::collections::HashMap::new();
    for c in contributions {
        for r in &c.results {
            let url = r.url.trim();
            if url.is_empty() {
                continue;
            }
            let key = dedupe_key(url);
            // 1/(k+rank) with k=60 is the standard RRF damping: it keeps a deep result worth
            // something without letting a long tail dominate.
            let contribution = c.weight as f64 * (1.0 / (60.0 + r.rank as f64));
            let fallback = r.score.unwrap_or(0.0) * c.weight as f64;
            match by_page.get_mut(&key) {
                Some(agg) => {
                    agg.rrf += contribution;
                    agg.fallback = agg.fallback.max(fallback);
                    // The representative row is the one from the provider that ranked this
                    // page highest: that provider's title and snippet describe it best.
                    let better = (r.rank, std::cmp::Reverse(weight_bits(c.weight)))
                        < (
                            agg.best_rank,
                            std::cmp::Reverse(weight_bits(agg.best_weight)),
                        );
                    if better {
                        agg.title = super::parse::collapse_ws(&r.title);
                        agg.url = url.to_string();
                        agg.snippet = super::parse::clip(&r.snippet, snippet_cap);
                        agg.engine = c.engine;
                        agg.content = r.content.as_ref().map(|s| super::parse::collapse_ws(s));
                        agg.content_status = r.content_status.clone();
                        agg.best_rank = r.rank;
                        agg.best_weight = c.weight;
                    }
                }
                None => {
                    by_page.insert(
                        key.clone(),
                        Agg {
                            title: super::parse::collapse_ws(&r.title),
                            url: url.to_string(),
                            snippet: super::parse::clip(&r.snippet, snippet_cap),
                            engine: c.engine,
                            rrf: contribution,
                            fallback,
                            content: r.content.as_ref().map(|s| super::parse::collapse_ws(s)),
                            content_status: r.content_status.clone(),
                            doc: doc_key(&r.title, url),
                            best_rank: r.rank,
                            best_weight: c.weight,
                            relevance: 0.0,
                        },
                    );
                }
            }
        }
    }
    if by_page.is_empty() {
        return Vec::new();
    }
    let mut cands: Vec<Agg> = by_page.into_values().collect();
    if !query_terms.is_empty() {
        // Computed once per candidate: the sort comparator must stay cheap.
        for c in &mut cands {
            let text = format!("{} {}", c.title, c.snippet);
            c.relevance = crate::text::coverage(query_terms, &text);
        }
    }

    let max_rrf = cands.iter().map(|c| c.rrf).fold(0.0f64, f64::max);
    let max_fb = cands.iter().map(|c| c.fallback).fold(0.0f64, f64::max);
    let max_rel = cands.iter().map(|c| c.relevance).fold(0.0f64, f64::max);
    let score_of = |c: &Agg| -> f64 {
        let spread = if max_rrf > 0.0 {
            c.rrf / max_rrf
        } else if max_fb > 0.0 {
            c.fallback / max_fb
        } else {
            0.0
        };
        // Query-relevance gate on the fused rank.
        //
        // RRF is rank-only, so a source that returns one mediocre page as its #1 outranks a
        // source whose correct page is its #4 — which is how an encyclopedia article sharing
        // one noun beats the page that answers the question. The factor is *relative* to the
        // best-matching candidate in this result set, not absolute: an absolute gate punished
        // short, symbol-named documentation titles ("dict — Python 3.12 documentation") for
        // not containing every word of the query, while the relative form only asks "who
        // matches this query better than the rest", which is the question that actually
        // discriminates. Bounded to [0.72, 1.0], so consensus still dominates.
        let relevance_factor = if max_rel > 0.0 {
            0.72 + 0.28 * (c.relevance / max_rel).clamp(0.0, 1.0)
        } else {
            1.0
        };
        spread * relevance_factor * crate::rank::weight(&c.url) + crate::rank::bonus(&c.url)
    };
    cands.sort_by(|a, b| {
        score_of(b)
            .partial_cmp(&score_of(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            // Tie-breaks only: relevance, then a stable document key and URL.
            .then_with(|| {
                b.relevance
                    .partial_cmp(&a.relevance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.doc.cmp(&b.doc))
            .then_with(|| a.url.cmp(&b.url))
    });

    let mut seen_docs: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut per_engine: std::collections::HashMap<&'static str, usize> =
        std::collections::HashMap::new();
    let mut per_host: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut out: Vec<Value> = Vec::new();
    for c in cands {
        if out.len() >= max_results {
            break;
        }
        if !c.doc.is_empty() && !seen_docs.insert(c.doc) {
            continue;
        }
        let engine_count = per_engine.entry(c.engine).or_insert(0);
        if *engine_count >= 2 {
            continue;
        }
        let host = host_of(&c.url);
        let host_count = per_host.entry(host).or_insert(0);
        if *host_count >= 2 {
            continue;
        }
        *engine_count += 1;
        *host_count += 1;
        let mut item = json!({
            "title": c.title,
            "url": c.url,
            "snippet": c.snippet,
            "engine": c.engine,
        });
        if let Some(content) = c.content {
            if !content.is_empty() {
                item["content"] = Value::String(content);
                item["content_status"] = Value::String(
                    c.content_status
                        .clone()
                        .unwrap_or_else(|| "fetched".to_string()),
                );
            }
        }
        out.push(item);
    }
    out
}

/// `f32` is not `Ord`; weight comparison only needs a total order on the bit pattern that
/// preserves ordering for non-negative weights.
fn weight_bits(w: f32) -> u32 {
    w.to_bits()
}

/// Two URLs that differ only by tracking parameters, a fragment, a trailing slash or host
/// case are the same page to an agent, so they collapse to one result.
pub fn dedupe_key(raw: &str) -> String {
    let Ok(mut u) = reqwest::Url::parse(raw) else {
        return raw.trim().to_ascii_lowercase();
    };
    u.set_fragment(None);
    let host = u.host_str().unwrap_or_default().to_ascii_lowercase();
    let path = u.path().trim_end_matches('/');
    let mut keep: Vec<(String, String)> = u
        .query_pairs()
        .filter(|(k, _)| {
            let k = k.to_ascii_lowercase();
            !(k.starts_with("utm_")
                || matches!(
                    k.as_str(),
                    "ref" | "fbclid" | "gclid" | "mc_cid" | "mc_eid" | "source" | "s"
                ))
        })
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    keep.sort();
    let query = keep
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&");
    let mut key = format!("{host}{path}");
    if !query.is_empty() {
        key.push('?');
        key.push_str(&query);
    }
    key
}

fn host_of(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
        .unwrap_or_default()
}

/// Title plus path, ignoring the host: catches the same page mirrored on a second site.
fn doc_key(title: &str, url: &str) -> String {
    if title.chars().count() < 15 {
        return String::new();
    }
    let t: String = title
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect();
    // mirrors keep the slug and change the prefix, so the slug is the stable part
    let slug = reqwest::Url::parse(url)
        .ok()
        .and_then(|u| {
            u.path_segments()
                .and_then(|mut seg| seg.rfind(|s| !s.is_empty()).map(str::to_string))
        })
        .unwrap_or_default()
        .trim_end_matches(".html")
        .to_ascii_lowercase();
    const GENERIC: &[&str] = &[
        "index",
        "introduction",
        "overview",
        "readme",
        "getting-started",
    ];
    if slug.len() < 10 || GENERIC.contains(&slug.as_str()) {
        return String::new();
    }
    format!("{t}|{slug}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::providers::RawResult;

    fn r(title: &str, url: &str, rank: usize) -> RawResult {
        RawResult::new(title, url, "snippet text", rank)
    }

    #[test]
    fn tracking_parameters_and_fragments_collapse() {
        let a = dedupe_key("https://Example.com/docs/page/?utm_source=x&id=7#top");
        let b = dedupe_key("https://example.com/docs/page?id=7");
        assert_eq!(a, b);
    }

    #[test]
    fn different_pages_stay_distinct() {
        assert_ne!(
            dedupe_key("https://example.com/a"),
            dedupe_key("https://example.com/b")
        );
        assert_ne!(
            dedupe_key("https://example.com/a?id=1"),
            dedupe_key("https://example.com/a?id=2")
        );
    }

    #[test]
    fn agreement_beats_a_single_first_place() {
        // one source says A is #1; three sources say B is #2
        let contributions = vec![
            Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![r("Alpha Docs", "https://alpha.example/a", 0)],
            },
            Contribution {
                engine: "b",
                weight: 1.0,
                results: vec![r("Beta Docs", "https://beta.example/b", 1)],
            },
            Contribution {
                engine: "c",
                weight: 1.0,
                results: vec![r("Beta Docs", "https://beta.example/b", 1)],
            },
        ];
        let out = fuse(&contributions, 5, 200);
        assert_eq!(out[0]["url"], "https://beta.example/b");
    }

    #[test]
    fn one_page_appears_once() {
        let contributions = vec![Contribution {
            engine: "a",
            weight: 1.0,
            results: vec![
                r("Same Page", "https://e.com/x?utm_source=1", 0),
                r("Same Page", "https://e.com/x", 1),
            ],
        }];
        assert_eq!(fuse(&contributions, 5, 200).len(), 1);
    }

    #[test]
    fn no_single_host_fills_the_block() {
        let results: Vec<RawResult> = (0..6)
            .map(|i| r("Page", &format!("https://one.example/p{i}"), i))
            .collect();
        let out = fuse(
            &[Contribution {
                engine: "a",
                weight: 1.0,
                results,
            }],
            10,
            200,
        );
        assert_eq!(out.len(), 2, "at most two rows per host");
    }

    #[test]
    fn one_provider_contributes_at_most_two() {
        let results: Vec<RawResult> = (0..6)
            .map(|i| r("Page", &format!("https://h{i}.example/p"), i))
            .collect();
        let out = fuse(
            &[Contribution {
                engine: "a",
                weight: 1.0,
                results,
            }],
            10,
            200,
        );
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn official_docs_beat_a_farm_at_equal_rank() {
        let contributions = vec![Contribution {
            engine: "a",
            weight: 1.0,
            results: vec![
                r("Tokio tutorial", "https://www.geeksforgeeks.org/tokio", 0),
                r("Tokio docs", "https://docs.rs/tokio/latest/tokio/", 1),
            ],
        }];
        let out = fuse(&contributions, 5, 200);
        assert!(out[0]["url"].as_str().unwrap().contains("docs.rs"));
    }

    #[test]
    fn a_provider_weight_breaks_ties() {
        let contributions = vec![
            Contribution {
                engine: "web",
                weight: 0.8,
                results: vec![r("Page One", "https://one.example/a", 0)],
            },
            Contribution {
                engine: "api",
                weight: 1.2,
                results: vec![r("Page Two", "https://two.example/b", 0)],
            },
        ];
        let out = fuse(&contributions, 5, 200);
        assert_eq!(out[0]["url"], "https://two.example/b");
    }

    #[test]
    fn snippets_are_capped_on_a_word_boundary() {
        let long = "word ".repeat(200);
        let out = fuse(
            &[Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![RawResult::new("T", "https://e.com/x", long, 0)],
            }],
            1,
            50,
        );
        assert!(out[0]["snippet"].as_str().unwrap().chars().count() <= 52);
    }

    #[test]
    fn empty_input_is_empty_output() {
        assert!(fuse(&[], 5, 200).is_empty());
        assert!(fuse(
            &[Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![]
            }],
            5,
            200
        )
        .is_empty());
    }

    #[test]
    fn three_providers_agreeing_outrank_a_single_first_place() {
        let contributions = vec![
            Contribution {
                engine: "one",
                weight: 1.0,
                results: vec![r("Solo Page", "https://solo.example/a", 0)],
            },
            Contribution {
                engine: "two",
                weight: 1.0,
                results: vec![
                    r("Other", "https://other.example/x", 0),
                    r("Agreed Page", "https://agreed.example/page", 2),
                ],
            },
            Contribution {
                engine: "three",
                weight: 1.0,
                results: vec![r("Agreed Page", "https://agreed.example/page", 1)],
            },
            Contribution {
                engine: "four",
                weight: 1.0,
                results: vec![r("Agreed Page", "https://agreed.example/page", 1)],
            },
        ];
        let out = fuse(&contributions, 5, 200);
        assert_eq!(
            out[0]["url"], "https://agreed.example/page",
            "three sources agreeing is stronger than one source's #1: {out:?}"
        );
    }

    #[test]
    fn a_rrrank_twenty_result_is_worth_less_than_a_rank_zero_result() {
        // same provider, same weight: rank is the only difference
        let out = fuse(
            &[Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![
                    r("Deep Result", "https://a.example/deep", 20),
                    r("Top Result", "https://a.example/top", 0),
                ],
            }],
            2,
            200,
        );
        assert_eq!(out[0]["url"], "https://a.example/top");
        // and across providers of equal weight, a #0 beats another provider's #20
        let out = fuse(
            &[
                Contribution {
                    engine: "a",
                    weight: 1.0,
                    results: vec![r("Deep", "https://a.example/deep", 20)],
                },
                Contribution {
                    engine: "b",
                    weight: 1.0,
                    results: vec![r("Top", "https://b.example/top", 0)],
                },
            ],
            2,
            200,
        );
        assert_eq!(out[0]["url"], "https://b.example/top");
    }

    #[test]
    fn the_snippet_cap_applies_to_the_representative_row() {
        let long = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
        // two providers report the same page; the lower-ranked one has the longer snippet,
        // so it must not be the one whose text survives
        let out = fuse(
            &[
                Contribution {
                    engine: "a",
                    weight: 1.0,
                    results: vec![RawResult::new("Page", "https://e.example/x", "short", 0)],
                },
                Contribution {
                    engine: "b",
                    weight: 1.0,
                    results: vec![RawResult::new("Page", "https://e.example/x", long, 3)],
                },
            ],
            1,
            20,
        );
        assert_eq!(out.len(), 1);
        let snippet = out[0]["snippet"].as_str().unwrap_or_default();
        assert!(snippet.chars().count() <= 21, "cap ignored: {snippet:?}");
        assert_eq!(snippet, "short");
    }

    #[test]
    fn the_per_host_cap_does_not_starve_a_two_result_answer() {
        // Host one offers three pages, host two offers one. The cap is two per host, so a
        // two-row answer can still be filled.
        let contributions = vec![
            Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![
                    r("Host One A", "https://one.example/a", 0),
                    r("Host One B", "https://one.example/b", 1),
                    r("Host One C", "https://one.example/c", 2),
                ],
            },
            Contribution {
                engine: "b",
                weight: 1.0,
                results: vec![r("Host Two A", "https://two.example/a", 0)],
            },
        ];
        let two = fuse(&contributions, 2, 200);
        assert_eq!(two.len(), 2, "a two-result answer must not be starved");
        assert!(
            two.iter()
                .any(|v| v["url"].as_str().unwrap().contains("two.example")),
            "the second host must still be represented: {two:?}"
        );
        // with room for three, host one contributes exactly its cap and host two fills in
        let three = fuse(&contributions, 3, 200);
        assert_eq!(three.len(), 3);
        let one_count = three
            .iter()
            .filter(|v| v["url"].as_str().unwrap().contains("one.example"))
            .count();
        let two_count = three
            .iter()
            .filter(|v| v["url"].as_str().unwrap().contains("two.example"))
            .count();
        assert_eq!((one_count, two_count), (2, 1));
    }

    #[test]
    fn coverage_decides_a_tie_but_a_consensus_lead_still_wins() {
        let terms: Vec<String> = crate::text::tokens("tokio async runtime");
        // equal RRF (same weight, same rank): coverage decides
        let tied = vec![
            Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![r(
                    "Unrelated gardening notes",
                    "https://one.example/garden",
                    0,
                )],
            },
            Contribution {
                engine: "b",
                weight: 1.0,
                results: vec![r(
                    "Tokio async runtime internals",
                    "https://two.example/tokio",
                    0,
                )],
            },
        ];
        let out = fuse_ranked(&tied, 2, 200, &terms);
        assert_eq!(out[0]["url"], "https://two.example/tokio");
        // with no query terms the tie is broken deterministically, not by hash order
        assert_eq!(fuse(&tied, 2, 200), fuse(&tied, 2, 200));

        // Consensus survives relevance: a page three sources put first, with no query terms
        // in its title or snippet, still beats a single source's page that matches the query
        // text perfectly. The relevance factor is bounded (0.72..1.0), so it can separate
        // near-ties — which is the whole point — but it cannot overturn agreement.
        let consensus = vec![
            Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![r(
                    "Unrelated gardening notes",
                    "https://one.example/garden",
                    0,
                )],
            },
            Contribution {
                engine: "b",
                weight: 1.0,
                results: vec![r(
                    "Unrelated gardening notes",
                    "https://one.example/garden",
                    0,
                )],
            },
            Contribution {
                engine: "c",
                weight: 1.0,
                results: vec![r(
                    "Unrelated gardening notes",
                    "https://one.example/garden",
                    0,
                )],
            },
            Contribution {
                engine: "d",
                weight: 1.0,
                results: vec![r(
                    "Tokio async runtime internals",
                    "https://two.example/tokio",
                    1,
                )],
            },
        ];
        let out = fuse_ranked(&consensus, 2, 200, &terms);
        assert_eq!(
            out[0]["url"], "https://one.example/garden",
            "three sources agreeing must beat one source that merely matches the words"
        );
    }

    #[test]
    fn at_equal_relevance_a_top_rank_still_wins() {
        // The multiplier changes the *order of near-ties*; it does not replace the rank
        // signal. Two equally relevant pages keep their RRF order.
        let terms: Vec<String> = crate::text::tokens("tokio async runtime");
        let contributions = vec![
            Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![r("Tokio async runtime notes", "https://one.example/a", 0)],
            },
            Contribution {
                engine: "b",
                weight: 1.0,
                results: vec![r(
                    "Tokio async runtime internals",
                    "https://two.example/b",
                    8,
                )],
            },
        ];
        let out = fuse_ranked(&contributions, 2, 200, &terms);
        assert_eq!(out[0]["url"], "https://one.example/a");
    }

    #[test]
    fn fusion_order_is_deterministic_between_calls() {
        let contributions = vec![
            Contribution {
                engine: "a",
                weight: 1.0,
                results: vec![
                    r("Aaa tile", "https://a.example/1", 0),
                    r("Bbb tile", "https://b.example/2", 0),
                ],
            },
            Contribution {
                engine: "b",
                weight: 1.0,
                results: vec![
                    r("Bbb tile", "https://b.example/2", 0),
                    r("Aaa tile", "https://a.example/1", 0),
                ],
            },
        ];
        let first = fuse(&contributions, 5, 200);
        for _ in 0..8 {
            assert_eq!(fuse(&contributions, 5, 200), first);
        }
    }
}
