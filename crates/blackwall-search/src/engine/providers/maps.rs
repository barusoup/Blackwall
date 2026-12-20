//! Places and geocoding.
//!
//! Both Nominatim and Photon are documented, keyless APIs that ask for a self-identifying
//! user agent and a low request rate; the engine's per-provider floor already enforces the
//! rate. A maps result is a coordinate plus a human name, and the snippet is where the
//! coordinate goes so an agent can use it without parsing HTML.
//!
//! ## Nominatim's user-agent policy
//!
//! The Nominatim usage policy (`https://operations.osmfoundation.org/policies/nominatim/`)
//! requires a *descriptive* User-Agent that identifies the application and gives a contact
//! channel. The shared HTTP client sends a rotating desktop-browser UA, which is exactly
//! what the policy forbids: it makes the traffic look like an unidentified browser instead
//! of a named client that the operators can contact or ask to slow down. The adapter
//! therefore passes a provider-specific `user-agent` through the per-request
//! `extra_headers`, which the client applies after its defaults (so it overrides the
//! rotation) and which needs no change to `http.rs`:
//!
//! ```text
//! NeoSage/0.1.0 (metasearch engine for AI agents; +https://github.com/barusoup/NeoSage; contact: https://github.com/barusoup/NeoSage/issues)
//! ```
//!
//! The contact is the project issue tracker rather than a personal mailbox; an operator
//! reading it reaches the maintainers. The 1 req/s limit is honoured with a 1300 ms floor
//! (1100 ms plus the client's up-to-35% jitter can otherwise dip under a second when the
//! floor is the only spacing).
//!
//! Photon is a Komoot-run service on the same OpenStreetMap data; it has no explicit UA
//! policy, but it gets the same polite treatment with a one-second floor.

use crate::engine::parse;
use crate::engine::providers::{
    Caps, Kind, Provider, ProviderCtx, ProviderError, ProviderQuery, RawResult,
};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

/// The identifying User-Agent sent to Nominatim. See the module notes for why the shared
/// browser UA is not acceptable to their policy.
pub(crate) const NOMINATIM_USER_AGENT: &str = "NeoSage/0.1.0 (metasearch engine for AI agents; +https://github.com/barusoup/NeoSage; contact: https://github.com/barusoup/NeoSage/issues)";

pub fn catalog() -> Vec<Arc<dyn Provider>> {
    vec![Arc::new(OpenStreetMap), Arc::new(Photon)]
}

/// Map a non-success status to the error the engine reports.
///
/// Nominatim answers a policy violation with a plain-text 403 ("Access denied. See …"), so
/// the status has to be classified before a JSON parser is ever reached.
fn classify(status: u16, body: &str) -> Result<(), ProviderError> {
    match status {
        200..=299 => Ok(()),
        429 | 503 => Err(ProviderError::RateLimited { retry_after: None }),
        401 | 403 => Err(ProviderError::Blocked(format!(
            "http {status}: {}",
            detail(body)
        ))),
        _ => Err(ProviderError::Http {
            status,
            detail: detail(body),
        }),
    }
}

fn detail(body: &str) -> String {
    parse::clip(body, 160)
}

/// A trimmed string field, or `None` when absent or blank.
fn text_field(value: &Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(parse::collapse_ws)
        .filter(|s| !s.is_empty())
}

/// A finite float field, accepting JSON numbers and numeric strings (Nominatim quotes lat
/// and lon, Photon does not).
fn number_field(value: &Value, key: &str) -> Option<f64> {
    value
        .get(key)
        .and_then(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
        })
        .filter(|n| n.is_finite())
}

/// Build a URL on a fixed API host without ever panicking on a bad constant.
fn endpoint(base: &str, pairs: &[(&str, &str)]) -> String {
    match reqwest::Url::parse(base) {
        Ok(mut url) => {
            url.query_pairs_mut().extend_pairs(pairs);
            url.to_string()
        }
        Err(_) => base.to_string(),
    }
}

/// A citable OpenStreetMap URL for a feature.
///
/// Nominatim spells the type out (`node`/`way`/`relation`) while Photon uses the one-letter
/// form (`N`/`W`/`R`); both are accepted. When there is no OSM id the map view of the
/// coordinate is still a real, stable target, so the row is not thrown away.
fn osm_url(osm_type: Option<&str>, osm_id: Option<i64>, lat: f64, lon: f64) -> String {
    let kind = match osm_type.map(str::trim) {
        Some("node") | Some("N") | Some("n") => Some("node"),
        Some("way") | Some("W") | Some("w") => Some("way"),
        Some("relation") | Some("R") | Some("r") => Some("relation"),
        _ => None,
    };
    match (kind, osm_id) {
        (Some(kind), Some(id)) => format!("https://www.openstreetmap.org/{kind}/{id}"),
        _ => format!("https://www.openstreetmap.org/?mlat={lat:.6}&mlon={lon:.6}"),
    }
}

/// `52.516270, 13.377703` — fixed precision so coordinates are copy-pasteable and stable.
fn coordinates(lat: f64, lon: f64) -> String {
    format!("{lat:.6}, {lon:.6}")
}

fn osm_credit() -> &'static str {
    "© OpenStreetMap contributors (ODbL)"
}

// ---------------------------------------------------------------------------------------
// Nominatim / OpenStreetMap
// ---------------------------------------------------------------------------------------

/// Nominatim — OpenStreetMap's geocoder.
///
/// The public instance is rate-limited and asks every client to identify itself; see the
/// module notes for the User-Agent decision. `jsonv2` is requested explicitly because the
/// default `json` shape still uses `class`/`type` and is deprecated.
pub struct OpenStreetMap;

impl OpenStreetMap {
    const ENDPOINT: &'static str = "https://nominatim.openstreetmap.org/search";
    /// Extra headers for every Nominatim request. The `user-agent` overrides the client's
    /// browser rotation, which the usage policy does not accept.
    const HEADERS: &[(&str, &str)] = &[
        ("accept", "application/json, */*"),
        ("user-agent", NOMINATIM_USER_AGENT),
    ];

    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        endpoint(
            Self::ENDPOINT,
            &[
                ("format", "jsonv2"),
                ("q", q.text),
                ("limit", &limit.to_string()),
                ("addressdetails", "1"),
            ],
        )
    }
}

#[async_trait]
impl Provider for OpenStreetMap {
    fn name(&self) -> &'static str {
        "openstreetmap"
    }

    fn kind(&self) -> Kind {
        Kind::Maps
    }

    fn weight(&self) -> f32 {
        // The canonical OSM geocoder: authoritative names and addresses, with a citable
        // osm_type/osm_id target on every row.
        1.1
    }

    fn caps(&self) -> Caps {
        // Nominatim caps `limit` at 40; the engine normally asks for far fewer.
        Caps::new(false, false, false, 10)
    }

    fn min_interval_ms(&self) -> u64 {
        // Policy: at most one request per second. 1300 ms keeps the jittered spacing above
        // one second even when the floor is the only spacing applied.
        1_300
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, self.caps().max_results.min(40));
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q, limit),
                Self::HEADERS,
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(resp.status, &resp.body)?;
        parse_nominatim(&resp.body, limit)
    }
}

fn parse_nominatim(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("nominatim json: {e}")))?;
    // Nominatim returns a bare array on success and `{"error": "..."}` on a refusal that
    // still had a 2xx status (it does that for invalid parameters).
    let Some(items) = parsed.as_array() else {
        if let Some(error) = text_field(&parsed, "error") {
            return Err(ProviderError::Parse(format!("nominatim error: {error}")));
        }
        return Err(ProviderError::Parse(
            "nominatim did not return a result array".into(),
        ));
    };

    let mut out = Vec::new();
    for item in items {
        if out.len() >= max_results {
            break;
        }
        let (Some(lat), Some(lon)) = (number_field(item, "lat"), number_field(item, "lon")) else {
            continue;
        };
        if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
            continue;
        }
        // The full address is the point of a geocoder result; without one there is nothing
        // to disambiguate two places with the same name.
        let Some(address) = text_field(item, "display_name") else {
            continue;
        };

        let name = text_field(item, "name")
            .or_else(|| address.split(',').next().map(str::trim).map(str::to_string))
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| "Unnamed place".to_string());
        let category = text_field(item, "category").or_else(|| text_field(item, "class"));
        let feature_type = text_field(item, "type");
        let osm_type = item.get("osm_type").and_then(Value::as_str);
        let osm_id = item.get("osm_id").and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        });

        let feature = match (category, feature_type) {
            (Some(category), Some(feature_type)) => format!("{category}/{feature_type}"),
            (Some(category), None) => category,
            (None, Some(feature_type)) => feature_type,
            (None, None) => "unclassified".to_string(),
        };
        let osm_ref = match (osm_type, osm_id) {
            (Some(osm_type), Some(osm_id)) => format!(" · OSM {osm_type}/{osm_id}"),
            _ => String::new(),
        };
        let snippet = format!(
            "{} · {feature} · {address}{osm_ref} · {}",
            coordinates(lat, lon),
            osm_credit()
        );

        out.push(RawResult::new(
            name,
            osm_url(osm_type, osm_id, lat, lon),
            parse::clip(&snippet, 480),
            out.len(),
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Photon
// ---------------------------------------------------------------------------------------

/// Photon — Komoot's OpenStreetMap geocoder, built for type-ahead search.
///
/// Its GeoJSON answer has richer address breakdowns than Nominatim (district, county,
/// locality) and returns several similarly-named places, which is exactly what an agent
/// looking at an ambiguous place name needs.
pub struct Photon;

impl Photon {
    const ENDPOINT: &'static str = "https://photon.komoot.io/api/";

    fn request_url(q: &ProviderQuery<'_>, limit: usize) -> String {
        endpoint(
            Self::ENDPOINT,
            &[("q", q.text), ("limit", &limit.to_string())],
        )
    }
}

#[async_trait]
impl Provider for Photon {
    fn name(&self) -> &'static str {
        "photon"
    }

    fn kind(&self) -> Kind {
        Kind::Maps
    }

    fn weight(&self) -> f32 {
        // Excellent for ambiguous names and address autocomplete; addresses are assembled
        // from parts rather than returned whole, so it sits just below Nominatim.
        1.0
    }

    fn caps(&self) -> Caps {
        Caps::new(false, false, false, 15)
    }

    fn min_interval_ms(&self) -> u64 {
        // A public service run by Komoot; one request per second is the polite shape.
        1_000
    }

    async fn search(
        &self,
        ctx: &ProviderCtx,
        q: &ProviderQuery<'_>,
    ) -> Result<Vec<RawResult>, ProviderError> {
        let limit = q.max_results.clamp(1, self.caps().max_results);
        let resp = ctx
            .http
            .get(
                self.name(),
                &Self::request_url(q, limit),
                &[("accept", "application/json, */*")],
                Duration::from_millis(self.min_interval_ms()),
            )
            .await?;
        classify(resp.status, &resp.body)?;
        parse_photon(&resp.body, limit)
    }
}

/// Assemble a human address from Photon's per-part properties, in the order a postal
/// address is written. Duplicates are collapsed (`name` and `city` are often the same word).
fn photon_address(properties: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    for key in [
        "name",
        "street",
        "housenumber",
        "locality",
        "district",
        "city",
        "county",
        "state",
        "postcode",
        "country",
    ] {
        if let Some(part) = text_field(properties, key) {
            if parts.last() != Some(&part) {
                parts.push(part);
            }
        }
    }
    parts.join(", ")
}

fn parse_photon(body: &str, max_results: usize) -> Result<Vec<RawResult>, ProviderError> {
    let parsed: Value = serde_json::from_str(body)
        .map_err(|e| ProviderError::Parse(format!("photon json: {e}")))?;
    let Some(features) = parsed.get("features").and_then(Value::as_array) else {
        return Err(ProviderError::Parse(
            "photon response has no features array".into(),
        ));
    };

    let mut out = Vec::new();
    for feature in features {
        if out.len() >= max_results {
            break;
        }
        let Some(properties) = feature.get("properties") else {
            continue;
        };
        // GeoJSON is [longitude, latitude] — the order that trips up every maps client.
        let Some(point) = feature
            .pointer("/geometry/coordinates")
            .and_then(Value::as_array)
        else {
            continue;
        };
        let (Some(lon), Some(lat)) = (
            point.first().and_then(Value::as_f64),
            point.get(1).and_then(Value::as_f64),
        ) else {
            continue;
        };
        if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
            continue;
        }

        let address = photon_address(properties);
        let osm_type = properties.get("osm_type").and_then(Value::as_str);
        let osm_id = properties.get("osm_id").and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        });
        let key = text_field(properties, "osm_key");
        let value = text_field(properties, "osm_value").or_else(|| text_field(properties, "type"));
        let feature = match (key, value) {
            (Some(key), Some(value)) => format!("{key}/{value}"),
            (Some(key), None) => key,
            (None, Some(value)) => value,
            (None, None) => "unclassified".to_string(),
        };
        let osm_ref = match (osm_type, osm_id) {
            (Some(osm_type), Some(osm_id)) => format!(" · OSM {osm_type}/{osm_id}"),
            _ => String::new(),
        };
        let mut snippet = format!("{} · {feature}", coordinates(lat, lon));
        if !address.is_empty() {
            snippet.push_str(" · ");
            snippet.push_str(&address);
        }
        snippet.push_str(&osm_ref);
        snippet.push_str(" · ");
        snippet.push_str(osm_credit());

        let name = text_field(properties, "name")
            .or_else(|| {
                address
                    .split(',')
                    .next()
                    .map(str::trim)
                    .map(str::to_string)
                    .filter(|n| !n.is_empty())
            })
            .unwrap_or_else(|| format!("Place at {}", coordinates(lat, lon)));

        out.push(RawResult::new(
            name,
            osm_url(osm_type, osm_id, lat, lon),
            parse::clip(&snippet, 480),
            out.len(),
        ));
    }
    Ok(out)
}

#[cfg(all(test, feature = "provider-fixtures"))]
mod tests {
    use super::*;

    const NOMINATIM: &str = include_str!("fixtures/maps_nominatim_multi.json");
    const NOMINATIM_EMPTY: &str = include_str!("fixtures/maps_nominatim_empty.json");
    const NOMINATIM_BLOCKED: &str = include_str!("fixtures/maps_nominatim_blocked.txt");
    const PHOTON: &str = include_str!("fixtures/maps_photon.json");
    const PHOTON_EMPTY: &str = include_str!("fixtures/maps_photon_empty.json");

    fn query<'a>(text: &'a str, max_results: usize) -> ProviderQuery<'a> {
        ProviderQuery {
            text,
            freshness: None,
            include_domains: None,
            max_results,
            include_content: false,
            content_chars: 0,
        }
    }

    #[test]
    fn catalog_has_the_two_maps_providers() {
        let names: Vec<&str> = catalog().iter().map(|p| p.name()).collect();
        assert_eq!(names, vec!["openstreetmap", "photon"]);
        for p in catalog() {
            assert_eq!(p.kind(), Kind::Maps, "{}", p.name());
            assert!(p.caps().max_results > 0);
            assert!(!p.caps().freshness);
            assert!(!p.caps().content);
        }
    }

    #[test]
    fn nominatim_policy_floor_is_at_least_one_second() {
        let osm = OpenStreetMap;
        assert!(
            osm.min_interval_ms() >= 1_100,
            "Nominatim policy is at most 1 request/second, got {} ms",
            osm.min_interval_ms()
        );
        // The browser rotation is replaced, not merely reduced, by the identifying header.
        let headers: Vec<&str> = OpenStreetMap::HEADERS.iter().map(|(k, _)| *k).collect();
        assert!(headers.contains(&"user-agent"));
        assert!(NOMINATIM_USER_AGENT.contains("NeoSage/"));
        assert!(NOMINATIM_USER_AGENT.contains("https://github.com/barusoup/NeoSage"));
        assert!(NOMINATIM_USER_AGENT.contains("contact:"));
    }

    #[test]
    fn nominatim_results_carry_coordinates_feature_and_full_address() {
        let out = parse_nominatim(NOMINATIM, 10).expect("parse captured Nominatim body");
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].title, "Springfield");
        assert_eq!(out[0].url, "https://www.openstreetmap.org/relation/126326");
        assert!(out[0].snippet.contains("39.7990"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("-89.6439"), "{}", out[0].snippet);
        assert!(
            out[0].snippet.contains("boundary/administrative"),
            "{}",
            out[0].snippet
        );
        assert!(
            out[0]
                .snippet
                .contains("Springfield, Sangamon County, Illinois, United States"),
            "full address missing: {}",
            out[0].snippet
        );
        assert!(out[0].snippet.contains("OSM relation/126326"));
        assert!(out[0].snippet.contains("ODbL"));
        // The four Springfields must stay distinct rows, not be deduped on the shared name.
        assert!(out
            .iter()
            .all(|r| r.url.starts_with("https://www.openstreetmap.org/relation/")));
        assert_ne!(out[0].url, out[1].url);
    }

    #[test]
    fn nominatim_empty_answer_is_empty() {
        assert!(parse_nominatim(NOMINATIM_EMPTY, 10)
            .expect("parse empty body")
            .is_empty());
    }

    #[test]
    fn nominatim_policy_403_is_blocked_not_empty() {
        // Captured verbatim from this machine: an empty User-Agent gets a plain-text 403.
        let err = classify(403, NOMINATIM_BLOCKED).expect_err("403 must not be success");
        assert!(matches!(err, ProviderError::Blocked(_)), "{err}");
        assert!(err.trips_breaker());
        // And if policy ever changes so the body reaches the parser, it must not be "empty".
        assert!(matches!(
            parse_nominatim(NOMINATIM_BLOCKED, 5),
            Err(ProviderError::Parse(_))
        ));
    }

    #[test]
    fn nominatim_error_envelope_is_a_parse_error() {
        let err = parse_nominatim(r#"{"error":"Unable to geocode"}"#, 5).expect_err("error body");
        assert!(matches!(err, ProviderError::Parse(_)), "{err}");
    }

    #[test]
    fn nominatim_rows_without_coordinates_or_address_are_dropped() {
        let body = r#"[
            {"lat":"52.5","lon":"13.4","category":"tourism","type":"attraction","display_name":"Good, Berlin"},
            {"lon":"13.4","display_name":"No latitude"},
            {"lat":"NaN","lon":"13.4","display_name":"Bad latitude"},
            {"lat":"52.5","lon":"13.4","category":"tourism","type":"attraction"},
            {"lat":"52.5","lon":"13.4","display_name":"No osm id"}
        ]"#;
        let out = parse_nominatim(body, 10).expect("parse");
        assert_eq!(out.len(), 2);
        // No osm_type/osm_id still yields a real, usable map target.
        assert_eq!(
            out[1].url,
            "https://www.openstreetmap.org/?mlat=52.500000&mlon=13.400000"
        );
    }

    #[test]
    fn photon_results_carry_coordinates_feature_and_assembled_address() {
        let out = parse_photon(PHOTON, 10).expect("parse captured Photon body");
        assert_eq!(out.len(), 5);
        assert_eq!(out[0].title, "Berlin");
        assert_eq!(out[0].url, "https://www.openstreetmap.org/relation/62422");
        assert!(out[0].snippet.contains("52.5173"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("13.3951"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("place/city"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("Germany"), "{}", out[0].snippet);
        assert!(out[0].snippet.contains("OSM R/62422"));
        // The second Berlin is the one in New Hampshire; the address must disambiguate it.
        assert!(
            out[1].snippet.contains("New Hampshire"),
            "{}",
            out[1].snippet
        );
        assert!(
            out[1].snippet.contains("United States"),
            "{}",
            out[1].snippet
        );
        for (i, r) in out.iter().enumerate() {
            assert_eq!(r.rank, i);
            assert!(r.url.starts_with("https://www.openstreetmap.org/"));
            assert!(!r.title.is_empty());
        }
    }

    #[test]
    fn photon_empty_answer_is_empty() {
        assert!(parse_photon(PHOTON_EMPTY, 10).expect("parse").is_empty());
    }

    #[test]
    fn photon_non_json_answer_is_a_parse_error() {
        assert!(matches!(
            parse_photon("<html>blocked</html>", 5),
            Err(ProviderError::Parse(_))
        ));
    }

    #[test]
    fn photon_rows_without_usable_geometry_are_dropped() {
        let body = r#"{"features":[
            {"properties":{"name":"ok","osm_type":"N","osm_id":1,"osm_key":"amenity","osm_value":"cafe"},
             "geometry":{"coordinates":[13.4,52.5]}},
            {"properties":{"name":"no geometry"},"geometry":{}},
            {"properties":{"name":"bad lat"},"geometry":{"coordinates":[13.4,200.0]}},
            {"properties":{"name":"lonlat swapped"},"geometry":{"coordinates":[52.5,13.4]}},
            {"properties":{"name":"no osm id"},"geometry":{"coordinates":[13.4,52.5]}}
        ]}"#;
        let out = parse_photon(body, 10).expect("parse");
        // "lonlat swapped" is still in valid ranges (52.5 lon, 13.4 lat), so it is kept; the
        // two rows with no usable coordinate are the ones dropped.
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].url, "https://www.openstreetmap.org/node/1");
        assert_eq!(
            out[2].url,
            "https://www.openstreetmap.org/?mlat=52.500000&mlon=13.400000"
        );
    }

    #[test]
    fn photon_address_parts_are_ordered_and_deduplicated() {
        let props: Value = serde_json::from_str(
            r#"{"name":"Berlin","city":"Berlin","state":"Berlin","country":"Germany"}"#,
        )
        .expect("json");
        assert_eq!(photon_address(&props), "Berlin, Germany");
        let props: Value =
            serde_json::from_str(r#"{"street":"Pariser Platz","housenumber":"1","city":"Berlin"}"#)
                .expect("json");
        assert_eq!(photon_address(&props), "Pariser Platz, 1, Berlin");
    }

    #[test]
    fn osm_urls_accept_both_provider_spellings() {
        assert_eq!(
            osm_url(Some("way"), Some(518071791), 52.5, 13.3),
            "https://www.openstreetmap.org/way/518071791"
        );
        assert_eq!(
            osm_url(Some("R"), Some(62422), 52.5, 13.3),
            "https://www.openstreetmap.org/relation/62422"
        );
        assert_eq!(
            osm_url(None, None, 52.5, 13.3),
            "https://www.openstreetmap.org/?mlat=52.500000&mlon=13.300000"
        );
    }

    #[test]
    fn request_urls_are_well_formed() {
        let q = query("Brandenburg Gate, Berlin", 5);
        let url = OpenStreetMap::request_url(&q, 5);
        assert!(url.starts_with("https://nominatim.openstreetmap.org/search?"));
        assert!(url.contains("format=jsonv2"));
        assert!(url.contains("q=Brandenburg+Gate%2C+Berlin"));
        assert!(url.contains("limit=5"));
        assert!(url.contains("addressdetails=1"));

        let url = Photon::request_url(&q, 5);
        assert!(url.starts_with("https://photon.komoot.io/api/?"));
        assert!(url.contains("q=Brandenburg+Gate%2C+Berlin"));
        assert!(url.contains("limit=5"));
    }

    #[test]
    fn result_caps_are_honoured() {
        assert_eq!(parse_nominatim(NOMINATIM, 2).expect("parse").len(), 2);
        assert_eq!(parse_photon(PHOTON, 2).expect("parse").len(), 2);
    }

    /// Live checks against the real endpoints through the real client. Ignored by default so
    /// the suite stays offline; run with `cargo test engine::providers::maps::live --
    /// --ignored --nocapture`.
    mod live {
        use super::*;
        use crate::config::EngineCfg;
        use crate::engine::health::Health;
        use crate::engine::http::Http;
        use std::time::Instant;

        fn ctx() -> ProviderCtx {
            let cfg = EngineCfg {
                request_timeout_ms: 60_000,
                ..EngineCfg::default()
            };
            let http = Http::new(&cfg).expect("build http client");
            ProviderCtx {
                http: Arc::new(http),
                health: Arc::new(Health::default()),
                settings: Arc::new(cfg),
            }
        }

        fn query<'a>(text: &'a str, max_results: usize) -> ProviderQuery<'a> {
            ProviderQuery {
                text,
                freshness: None,
                include_domains: None,
                max_results,
                include_content: false,
                content_chars: 0,
            }
        }

        async fn check(provider: Arc<dyn Provider>, text: &str) -> String {
            let started = Instant::now();
            let outcome = provider.search(&ctx(), &query(text, 5)).await;
            let elapsed = started.elapsed().as_millis();
            let summary = match outcome {
                Ok(results) => {
                    let first = results.first().map(|r| r.snippet.as_str()).unwrap_or("-");
                    format!(
                        "{}: ok {} results in {} ms (first: {first})",
                        provider.name(),
                        results.len(),
                        elapsed
                    )
                }
                Err(err) => format!(
                    "{}: error in {} ms ({})",
                    provider.name(),
                    elapsed,
                    err.reason()
                ),
            };
            println!("{summary}");
            summary
        }

        #[tokio::test]
        #[ignore = "live network check"]
        async fn nominatim_live() {
            let summary = check(Arc::new(OpenStreetMap), "Brandenburg Gate, Berlin").await;
            assert!(summary.contains("ok"), "{summary}");
        }

        #[tokio::test]
        #[ignore = "live network check"]
        async fn photon_live() {
            let summary = check(Arc::new(Photon), "Berlin").await;
            assert!(summary.contains("ok"), "{summary}");
        }
    }
}
