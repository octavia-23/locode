//! SSRF-safe web fetching and DuckDuckGo HTML search tools.
//!
//! Faithful port of `src/tools/web.ts` (`FP-S56`).
//!
//! Security invariants:
//! - Every hop (initial URL + every manual redirect) runs `validate_ssrf_safe_url`
//!   which resolves DNS and rejects loopback, private, link-local, metadata, and
//!   non-HTTP(S) targets.
//! - Resolved public IP addresses are pinned into `reqwest::Client::builder().resolve_to_addrs`
//!   so DNS rebinding cannot redirect the socket to an internal address.
//! - Redirects are handled manually and capped at `DEFAULT_MAX_REDIRECTS` (5).
//! - Response bodies are streamed with a hard byte cap (`DEFAULT_MAX_BYTES` = 2 MB).
//! - A single timeout covers connection, headers, redirect checks, and full body streaming.

use crate::security::{is_private_or_blocked_ip, is_ssrf_safe_url, validate_ssrf_safe_url};
use crate::types::{ToolDefinitionSchema, ToolParameterProperty, ToolParameters, ToolResult};
use futures_util::StreamExt;
use regex::Regex;
use reqwest::header::USER_AGENT;
use reqwest::redirect::Policy;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::LazyLock;
use std::time::Duration;
use url::Url;

pub const FETCH_WEB_TOOL_NAME: &str = "fetch_web";
pub const SEARCH_WEB_TOOL_NAME: &str = "search_web";

pub const DEFAULT_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";
pub const DEFAULT_MAX_BYTES: usize = 2 * 1024 * 1024;
pub const DEFAULT_MAX_REDIRECTS: usize = 5;
pub const DEFAULT_TIMEOUT_MS: u64 = 15_000;
pub const FETCH_PREVIEW_MAX_CHARS: usize = 4_000;
pub const MAX_SEARCH_RESULTS: usize = 5;

static SCRIPT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<script\b.*?</script>").expect("static regex"));
static STYLE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<style\b.*?</style>").expect("static regex"));
static TAG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>").expect("static regex"));
static MULTI_WS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s{2,}").expect("static regex"));
static DDG_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)<div[^>]+class="[^"]*result__body[^"]*"[^>]*>(.*?)</div>\s*</div>"#)
        .expect("static regex")
});
static DDG_LINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?is)<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>"#)
        .expect("static regex")
});
static DDG_SNIPPET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?is)<a[^>]+class="result__snippet"[^>]*>(.*?)</a>"#).expect("static regex")
});
static DDG_UDDG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"uddg=([^&]+)").expect("static regex"));

/// Arguments for `fetch_web`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchWebArgs {
    pub url: String,
}

/// Arguments for `search_web`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchWebArgs {
    pub query: String,
}

/// Configuration for [`safe_fetch_text`].
#[derive(Debug, Clone, Copy)]
pub struct SafeFetchOptions {
    pub max_bytes: usize,
    pub max_redirects: usize,
    pub timeout_ms: u64,
}

impl Default for SafeFetchOptions {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_BYTES,
            max_redirects: DEFAULT_MAX_REDIRECTS,
            timeout_ms: DEFAULT_TIMEOUT_MS,
        }
    }
}

/// Successful payload returned by [`safe_fetch_text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeFetchResponse {
    pub raw: String,
    pub truncated: bool,
    pub final_url: String,
}

/// Parsed DuckDuckGo search result entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSearchResult {
    pub title: String,
    pub link: String,
    pub snippet: String,
}

/// Strips scripts, styles, and HTML tags, decodes common entities, and collapses whitespace.
pub fn strip_html(html: &str) -> String {
    let no_script = SCRIPT_RE.replace_all(html, "");
    let no_style = STYLE_RE.replace_all(&no_script, "");
    let no_tags = TAG_RE.replace_all(&no_style, " ");
    let decoded = no_tags
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"");
    MULTI_WS_RE.replace_all(&decoded, " ").trim().to_string()
}

/// Encodes a query parameter value using RFC 3986 percent-encoding.
pub fn encode_uri_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// Decodes a percent-encoded URL component into UTF-8.
fn decode_uri_component(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn normalize_host_for_pin(host: &str) -> String {
    host.trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.')
        .to_ascii_lowercase()
}

fn build_pinned_client(
    parsed: &Url,
    resolved_ips: &[crate::security::ResolvedAddress],
) -> Result<Client, String> {
    let host = parsed
        .host_str()
        .ok_or_else(|| "Malformed URL: missing hostname".to_string())?;
    let port = parsed.port_or_known_default().unwrap_or(80);
    let safe_addrs: Vec<SocketAddr> = resolved_ips
        .iter()
        .filter(|r| !is_private_or_blocked_ip(&r.address.to_string()))
        .map(|r| SocketAddr::new(r.address, port))
        .collect();

    if safe_addrs.is_empty() {
        return Err("SSRF Protection: No verified public destination IP available.".to_string());
    }

    let pin_host = normalize_host_for_pin(host);
    let mut builder = Client::builder().redirect(Policy::none());
    // Pin resolved IPs for domain hostnames so DNS rebinding cannot occur between check & connect.
    if pin_host.parse::<std::net::IpAddr>().is_err() {
        builder = builder.resolve_to_addrs(&pin_host, &safe_addrs);
    }

    builder
        .build()
        .map_err(|err| format!("Failed to initialize HTTP client: {err}"))
}

async fn read_body_with_limit(
    response: reqwest::Response,
    max_bytes: usize,
) -> Result<(String, bool), String> {
    let mut stream = response.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    let mut truncated = false;

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|err| format!("Error reading response body: {err}"))?;
        let remaining = max_bytes.saturating_sub(buf.len());
        if chunk.len() > remaining {
            buf.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        buf.extend_from_slice(&chunk);
    }

    let text = String::from_utf8_lossy(&buf).into_owned();
    Ok((text, truncated))
}

fn is_redirect_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    )
}

/// Checks whether a candidate URL is structurally valid `http://` or `https://`.
pub fn is_valid_http_url(raw_url: &str) -> bool {
    matches!(Url::parse(raw_url), Ok(u) if u.scheme() == "http" || u.scheme() == "https")
}

/// Safely fetches text content from `raw_url` with SSRF checks, DNS pinning,
/// manual redirect cap, streaming byte limit, and per-hop timeout.
pub async fn safe_fetch_text(
    raw_url: &str,
    options: SafeFetchOptions,
) -> Result<SafeFetchResponse, String> {
    let mut current_url = raw_url.to_string();
    let mut redirect_count = 0usize;

    while redirect_count <= options.max_redirects {
        let parsed = match Url::parse(&current_url) {
            Ok(u) if u.scheme() == "http" || u.scheme() == "https" => u,
            _ => return Err("Invalid URL. Must begin with http:// or https://".to_string()),
        };

        let check = validate_ssrf_safe_url(&current_url);
        if !check.safe {
            let suffix = if redirect_count > 0 {
                " on redirect"
            } else {
                ""
            };
            let reason = check
                .reason
                .unwrap_or_else(|| "URL blocked by SSRF policy.".to_string());
            return Err(format!("Security Error{suffix}: {reason}"));
        }

        let client = build_pinned_client(&parsed, &check.resolved_addresses)?;
        let timeout_dur = Duration::from_millis(options.timeout_ms);
        let url_for_req = current_url.clone();

        let hop_result = tokio::time::timeout(timeout_dur, async move {
            let res = client
                .get(&url_for_req)
                .header(USER_AGENT, DEFAULT_USER_AGENT)
                .send()
                .await
                .map_err(|err| format!("Failed to fetch URL: {err}"))?;

            let status = res.status();
            if is_redirect_status(status) {
                let location = res
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                return Ok::<_, String>(HopOutcome::Redirect(status, location));
            }

            if !status.is_success() {
                let reason = status.canonical_reason().unwrap_or("Error");
                return Err(format!(
                    "HTTP request failed with status {}: {reason}",
                    status.as_u16()
                ));
            }

            let (raw, truncated) = read_body_with_limit(res, options.max_bytes).await?;
            Ok(HopOutcome::Body(raw, truncated))
        })
        .await;

        let outcome = match hop_result {
            Ok(inner) => inner?,
            Err(_) => {
                return Err(format!("Request timed out after {}ms", options.timeout_ms));
            }
        };

        match outcome {
            HopOutcome::Redirect(_status, Some(location)) => {
                redirect_count += 1;
                if redirect_count > options.max_redirects {
                    return Err(format!(
                        "Exceeded maximum redirect limit of {}.",
                        options.max_redirects
                    ));
                }
                let next_url = parsed
                    .join(&location)
                    .map_err(|_| format!("Invalid redirect Location header: {location}"))?;
                current_url = next_url.to_string();
            }
            HopOutcome::Redirect(status, None) => {
                return Err(format!(
                    "HTTP redirect ({}) without Location header.",
                    status.as_u16()
                ));
            }
            HopOutcome::Body(raw, truncated) => {
                return Ok(SafeFetchResponse {
                    raw,
                    truncated,
                    final_url: current_url,
                });
            }
        }
    }

    Err(format!(
        "Exceeded maximum redirect limit of {}.",
        options.max_redirects
    ))
}

enum HopOutcome {
    Redirect(StatusCode, Option<String>),
    Body(String, bool),
}

/// Returns `true` if `fetch_web` should require explicit user approval for `url`.
pub fn fetch_web_needs_approval(url: &str) -> bool {
    !is_ssrf_safe_url(url).safe
}

/// Canonical schema for `fetch_web` matching `src/tools/web.ts`.
pub fn fetch_web_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "url".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some("The HTTP or HTTPS URL to fetch".to_string()),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );
    ToolDefinitionSchema {
        name: FETCH_WEB_TOOL_NAME.to_string(),
        description: "Fetch content from a webpage URL (e.g. documentation, API references, articles). Returns readable extracted text.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["url".to_string()]),
        },
    }
}

/// Executes `fetch_web` with SSRF validation, DNS pinning, 2 MB cap, and HTML stripping.
pub async fn fetch_web(args: &FetchWebArgs) -> ToolResult {
    if !args.url.starts_with("http://") && !args.url.starts_with("https://") {
        return ToolResult {
            result: "Invalid URL. Must begin with http:// or https://".to_string(),
            is_error: Some(true),
        };
    }

    let fetch_res = match safe_fetch_text(&args.url, SafeFetchOptions::default()).await {
        Ok(res) => res,
        Err(err) => {
            return ToolResult {
                result: err,
                is_error: Some(true),
            };
        }
    };

    let raw = if fetch_res.truncated {
        format!(
            "{}\n[Response truncated: Exceeded maximum allowed size of 2MB]",
            fetch_res.raw
        )
    } else {
        fetch_res.raw
    };

    let clean = strip_html(&raw);
    let preview = if clean.chars().count() > FETCH_PREVIEW_MAX_CHARS {
        let head: String = clean.chars().take(FETCH_PREVIEW_MAX_CHARS).collect();
        format!("{head}\n... [Content truncated at {FETCH_PREVIEW_MAX_CHARS} characters]")
    } else {
        clean
    };

    ToolResult {
        result: format!("Content fetched from {}:\n\n{preview}", args.url),
        is_error: None,
    }
}

/// Extracts up to `max_results` SSRF-safe entries from DuckDuckGo HTML search markup.
pub fn parse_duckduckgo_results(html: &str, max_results: usize) -> Vec<WebSearchResult> {
    let mut results = Vec::new();
    for block_cap in DDG_BLOCK_RE.captures_iter(html) {
        if results.len() >= max_results {
            break;
        }
        let Some(block_match) = block_cap.get(1) else {
            continue;
        };
        let block = block_match.as_str();
        let Some(link_cap) = DDG_LINK_RE.captures(block) else {
            continue;
        };
        let Some(raw_href) = link_cap.get(1).map(|m| m.as_str()) else {
            continue;
        };
        let raw_title = link_cap.get(2).map(|m| m.as_str()).unwrap_or("");

        let mut link = raw_href.to_string();
        if let Some(uddg_cap) = DDG_UDDG_RE.captures(raw_href) {
            if let Some(encoded) = uddg_cap.get(1).map(|m| m.as_str()) {
                match decode_uri_component(encoded) {
                    Some(decoded) => link = decoded,
                    None => continue,
                }
            }
        }

        if !is_ssrf_safe_url(&link).safe {
            continue;
        }

        let snippet = DDG_SNIPPET_RE
            .captures(block)
            .and_then(|c| c.get(1))
            .map(|m| strip_html(m.as_str()))
            .unwrap_or_default();

        results.push(WebSearchResult {
            title: strip_html(raw_title),
            link,
            snippet,
        });
    }
    results
}

/// Canonical schema for `search_web` matching `src/tools/web.ts`.
pub fn search_web_schema() -> ToolDefinitionSchema {
    let mut properties = BTreeMap::new();
    properties.insert(
        "query".to_string(),
        ToolParameterProperty {
            param_type: "string".to_string(),
            description: Some("The search query or technical question".to_string()),
            enum_values: None,
            items: None,
            properties: None,
            required: None,
        },
    );
    ToolDefinitionSchema {
        name: SEARCH_WEB_TOOL_NAME.to_string(),
        description: "Search the live web using DuckDuckGo (no API key required). Returns top search result titles, snippets, and URLs.".to_string(),
        parameters: ToolParameters {
            schema_type: "object".to_string(),
            properties,
            required: Some(vec!["query".to_string()]),
        },
    }
}

/// Executes `search_web` against DuckDuckGo HTML endpoint via [`safe_fetch_text`].
pub async fn search_web(args: &SearchWebArgs) -> ToolResult {
    let query = encode_uri_component(&args.query);
    let url = format!("https://html.duckduckgo.com/html/?q={query}");

    let fetch_res = match safe_fetch_text(&url, SafeFetchOptions::default()).await {
        Ok(res) => res,
        Err(err) => {
            return ToolResult {
                result: format!("Search failed: {err}"),
                is_error: Some(true),
            };
        }
    };

    let results = parse_duckduckgo_results(&fetch_res.raw, MAX_SEARCH_RESULTS);
    if results.is_empty() {
        return ToolResult {
            result: format!("No search results found for \"{}\".", args.query),
            is_error: None,
        };
    }

    let formatted = results
        .iter()
        .enumerate()
        .map(|(i, r)| {
            format!(
                "{}. {}\n   URL: {}\n   Snippet: {}",
                i + 1,
                r.title,
                r.link,
                r.snippet
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n");

    ToolResult {
        result: format!("Search results for \"{}\":\n\n{formatted}", args.query),
        is_error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fetch_web_rejects_invalid_url_scheme_offline() {
        let res = fetch_web(&FetchWebArgs {
            url: "file:///etc/passwd".to_string(),
        })
        .await;
        assert_eq!(res.is_error, Some(true));
        assert!(
            res.result.to_ascii_lowercase().contains("invalid url"),
            "unexpected result: {}",
            res.result
        );

        let res_ftp = fetch_web(&FetchWebArgs {
            url: "ftp://example.com/file".to_string(),
        })
        .await;
        assert_eq!(res_ftp.is_error, Some(true));
        assert!(res_ftp.result.contains("Invalid URL"));
    }

    #[tokio::test]
    async fn fetch_web_blocks_loopback_private_and_metadata_urls_offline() {
        assert!(fetch_web_needs_approval("http://127.0.0.1:8080"));
        assert!(fetch_web_needs_approval("http://localhost:3000"));
        assert!(fetch_web_needs_approval("http://10.0.0.1/secret"));
        assert!(fetch_web_needs_approval("http://192.168.1.1/admin"));
        assert!(fetch_web_needs_approval(
            "http://169.254.169.254/latest/meta-data/"
        ));
        assert!(fetch_web_needs_approval("http://[::1]:8080/"));
        assert!(!fetch_web_needs_approval("https://example.com"));

        for blocked in [
            "http://127.0.0.1:8080",
            "http://localhost:11434/api/tags",
            "http://10.0.0.5/internal",
            "http://172.16.0.1/metrics",
            "http://192.168.0.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]:8080/",
        ] {
            let res = fetch_web(&FetchWebArgs {
                url: blocked.to_string(),
            })
            .await;
            assert_eq!(res.is_error, Some(true), "should block {blocked}");
            assert!(
                res.result.contains("Security Error"),
                "expected Security Error for {blocked}, got: {}",
                res.result
            );
        }
    }

    #[test]
    fn strip_html_removes_scripts_styles_tags_and_decodes_entities() {
        let html = r#"<html><head><style>.a{color:red}</style><script>alert(1)</script></head><body><h1>Hello &amp; Welcome</h1><p>A&nbsp;&lt;B&gt; &quot;C&quot;</p></body></html>"#;
        assert_eq!(strip_html(html), r#"Hello & Welcome A <B> "C""#);
    }

    #[test]
    fn parse_duckduckgo_results_filters_ssrf_links_and_decodes_uddg() {
        let html = r#"
        <div class="result__body">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example Docs</a>
          <a class="result__snippet">Official &amp; complete documentation.</a>
        </div></div>
        <div class="result__body">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=http%3A%2F%2F127.0.0.1%3A8080%2Fsecret">Internal</a>
          <a class="result__snippet">Should be filtered out.</a>
        </div></div>
        <div class="result__body">
          <a class="result__a" href="https://rust-lang.org">Rust Lang</a>
          <a class="result__snippet">Systems programming.</a>
        </div></div>
        "#;

        let parsed = parse_duckduckgo_results(html, 5);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].title, "Example Docs");
        assert_eq!(parsed[0].link, "https://example.com/docs");
        assert_eq!(parsed[0].snippet, "Official & complete documentation.");
        assert_eq!(parsed[1].title, "Rust Lang");
        assert_eq!(parsed[1].link, "https://rust-lang.org");
    }

    #[test]
    fn encode_and_decode_uri_component_roundtrip() {
        let raw = "rust oxc_parser & portable-pty";
        let encoded = encode_uri_component(raw);
        assert_eq!(encoded, "rust%20oxc_parser%20%26%20portable-pty");
        assert_eq!(decode_uri_component(&encoded).as_deref(), Some(raw));
        assert_eq!(decode_uri_component("bad%2"), None);
    }

    #[test]
    fn schemas_match_ts_contract() {
        let fetch_schema = fetch_web_schema();
        assert_eq!(fetch_schema.name, "fetch_web");
        assert_eq!(
            fetch_schema.parameters.required.as_deref(),
            Some(&["url".to_string()][..])
        );
        let search_schema = search_web_schema();
        assert_eq!(search_schema.name, "search_web");
        assert_eq!(
            search_schema.parameters.required.as_deref(),
            Some(&["query".to_string()][..])
        );
    }

    #[tokio::test]
    async fn safe_fetch_text_enforces_scheme_and_rejects_local_before_network() {
        let err = safe_fetch_text("javascript:alert(1)", SafeFetchOptions::default())
            .await
            .expect_err("must reject javascript scheme");
        assert!(err.contains("Invalid URL"));

        let err2 = safe_fetch_text("http://0.0.0.0:1234/", SafeFetchOptions::default())
            .await
            .expect_err("must reject 0.0.0.0");
        assert!(err2.contains("Security Error"));
    }
}
