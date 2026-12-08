//! Configurable host-mediated HTTP egress for capable command components.
//!
//! `molecule-host` never hardcodes allowed hosts or credentials. Embedders supply
//! an [`HttpHandler`] — either directly (for live per-request grant lookup) or
//! via the declarative [`HttpEgressPolicy`] builder — and opt specific commands
//! in via [`crate::hooks::CommandCapabilities::http_outgoing`].

use std::collections::HashMap;
use std::error::Error as StdError;
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures::{Stream, StreamExt};
use http::header::{HeaderName, HeaderValue};
use http_body_util::{BodyExt, Full, LengthLimitError, Limited, StreamBody};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use url::Url;
use wasmtime_wasi_http::{RequestOptions, WasiBody, WasiHttpHooks};

/// Maximum buffered request body size read from a guest before rejecting (32 MiB).
pub const MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Maximum HTTP redirects followed when using [`HttpEgressPolicy`].
const MAX_REDIRECTS: usize = 5;
/// Default connect timeout when the guest does not specify one.
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Default request timeout when the guest does not specify one.
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Maximum cached custom-timeout HTTP clients per process.
const MAX_CUSTOM_TIMEOUT_CLIENTS: usize = 16;

/// One outgoing HTTP request issued by a guest component over `wasi:http`.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub uri: String,
    pub headers: Vec<(String, Vec<u8>)>,
    pub body: Bytes,
    pub connect_timeout: Option<Duration>,
    pub first_byte_timeout: Option<Duration>,
    pub between_bytes_timeout: Option<Duration>,
}

/// Response body returned from an [`HttpHandler`].
pub enum HttpResponseBody {
    Bytes(Bytes),
    Stream(Pin<Box<dyn Stream<Item = Result<Bytes, String>> + Send>>),
}

impl std::fmt::Debug for HttpResponseBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bytes(b) => write!(f, "Bytes({} bytes)", b.len()),
            Self::Stream(_) => write!(f, "Stream(..)"),
        }
    }
}

/// Response returned from an [`HttpHandler`] to the guest component.
#[derive(Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, Vec<u8>)>,
    pub body: HttpResponseBody,
}

impl HttpResponse {
    pub fn bytes(status: u16, headers: Vec<(String, Vec<u8>)>, body: impl Into<Bytes>) -> Self {
        Self {
            status,
            headers,
            body: HttpResponseBody::Bytes(body.into()),
        }
    }
}

/// Error returned by an [`HttpHandler`], mapped to `wasi:http/types.error-code`.
#[derive(Debug, thiserror::Error)]
pub enum HttpError {
    #[error("HTTP request denied: {0}")]
    Denied(String),
    #[error("invalid HTTP request URI: {0}")]
    InvalidUri(String),
    #[error("invalid HTTP method: {0}")]
    InvalidMethod(String),
    #[error("DNS error: {0}")]
    Dns(String),
    #[error("destination IP prohibited: {0}")]
    IpProhibited(String),
    #[error("connection failed: {0}")]
    Connect(String),
    #[error("TLS error: {0}")]
    Tls(String),
    #[error("timeout: {0}")]
    Timeout(String),
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("internal HTTP error: {0}")]
    Internal(String),
}

impl HttpError {
    pub(crate) fn into_wasi(self) -> wasmtime_wasi_http::Error {
        match self {
            Self::Denied(_) => wasmtime_wasi_http::Error::HttpRequestDenied,
            Self::InvalidUri(_) => wasmtime_wasi_http::Error::HttpRequestUriInvalid,
            Self::InvalidMethod(_) => wasmtime_wasi_http::Error::HttpRequestMethodInvalid,
            Self::Dns(msg) => wasmtime_wasi_http::Error::DnsError {
                rcode: Some(msg),
                info_code: None,
            },
            Self::IpProhibited(_) => wasmtime_wasi_http::Error::DestinationIpProhibited,
            Self::Connect(_) => wasmtime_wasi_http::Error::ConnectionRefused,
            Self::Tls(_) => wasmtime_wasi_http::Error::TlsProtocolError,
            Self::Timeout(_) => wasmtime_wasi_http::Error::ConnectionTimeout,
            Self::Protocol(_) => wasmtime_wasi_http::Error::HttpProtocolError,
            Self::Internal(msg) => wasmtime_wasi_http::Error::InternalError(Some(msg)),
        }
    }
}

/// Host HTTP handler trait. Every outgoing `wasi:http` call from a capable
/// command component is routed here.
#[async_trait]
pub trait HttpHandler: Send + Sync {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse, HttpError>;
}

/// Default HTTP handler that refuses every request.
pub struct DefaultHttpHandler;

#[async_trait]
impl HttpHandler for DefaultHttpHandler {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        Err(HttpError::Denied(format!(
            "HTTP egress is disabled by default (blocked {} {})",
            req.method, req.uri
        )))
    }
}

/// Virtual-proxy route rule: guest requests matching `virtual_authority` (and
/// optional `virtual_path_prefix`) are rewritten onto `upstream_base` with
/// host-injected headers (so credentials never enter the guest).
#[derive(Debug, Clone)]
pub struct RouteRule {
    /// Virtual authority the guest targets (e.g. `snapotter.internal` or `127.0.0.1:8080`),
    /// matched case-insensitively.
    pub virtual_authority: String,
    /// Optional path prefix on the virtual request (e.g. `/api`), stripped before
    /// joining onto `upstream_base`.
    pub virtual_path_prefix: Option<String>,
    /// Upstream base URL (e.g. `https://snapotter.svc.cluster.local:8080/v1`).
    pub upstream_base: String,
    /// Allowed HTTP methods (uppercase). Empty means any standard method is allowed.
    pub allowed_methods: Vec<String>,
    /// Allowed relative path prefixes on the rewritten request. Empty means all paths.
    pub allowed_path_prefixes: Vec<String>,
    /// Headers injected by the host onto the upstream request (overwriting any
    /// guest header with the same name).
    pub inject_headers: Vec<(String, String)>,
    /// Strip guest-supplied `Authorization` and `Proxy-Authorization` headers
    /// before injecting host headers.
    pub strip_guest_auth: bool,
    /// Whether private/loopback/cluster-internal IPs are permitted for this upstream.
    pub allow_private_ip: bool,
}

/// Direct-host allowlist rule: permits direct requests from the guest to an
/// explicitly allowed host without credential injection.
#[derive(Debug, Clone)]
pub struct DirectHostRule {
    /// Exact hostname (matched case-insensitively).
    pub host: String,
    /// Optional explicit port restriction; `None` permits the scheme's default port.
    pub port: Option<u16>,
    /// Allow plaintext `http://` in addition to `https://`. Default `false`.
    pub allow_http: bool,
    /// Allowed HTTP methods (uppercase). Empty means any standard method is allowed.
    pub allowed_methods: Vec<String>,
    /// Allowed path prefixes (e.g. `["/v1/"]`). Empty means all paths.
    pub allowed_path_prefixes: Vec<String>,
    /// Whether private/loopback IPs are permitted (default `false`; set `true` only
    /// for explicitly trusted internal targets or local tests).
    pub allow_private_ip: bool,
}

/// Declarative, fail-closed HTTP egress policy implementing [`HttpHandler`].
///
/// No hosts are allowed by default. Embedders configure route rules (virtual
/// proxy authorities with host-injected credentials) and/or direct host allowlist
/// rules. Every non-private target resolves DNS on the host, blocks private /
/// loopback / link-local / CGNAT / metadata IPs, pins the resolved addresses to
/// defeat DNS rebinding, and re-validates every redirect hop against the policy.
#[derive(Debug, Clone, Default)]
pub struct HttpEgressPolicy {
    pub routes: Vec<RouteRule>,
    pub direct_hosts: Vec<DirectHostRule>,
    pub max_redirects: Option<usize>,
}

impl HttpEgressPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_route(mut self, rule: RouteRule) -> Self {
        self.routes.push(rule);
        self
    }

    pub fn with_direct_host(mut self, rule: DirectHostRule) -> Self {
        self.direct_hosts.push(rule);
        self
    }

    fn resolve_target(&self, method: &str, url: &Url) -> Result<ResolvedTarget, HttpError> {
        let method_upper = method.to_ascii_uppercase();
        let authority = match url.port() {
            Some(port) => format!("{}:{port}", url.host_str().unwrap_or_default()),
            None => url.host_str().unwrap_or_default().to_string(),
        };

        // 1. Virtual proxy routes take precedence.
        for route in &self.routes {
            if !authority.eq_ignore_ascii_case(&route.virtual_authority) {
                continue;
            }
            let req_path = url.path();
            let suffix_path = match &route.virtual_path_prefix {
                Some(prefix) => {
                    let norm_prefix = prefix.trim_end_matches('/');
                    if let Some(rest) = req_path.strip_prefix(norm_prefix) {
                        if rest.is_empty() || rest.starts_with('/') {
                            rest
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
                None => req_path,
            };
            check_method(&route.allowed_methods, &method_upper)?;
            check_path_prefixes(&route.allowed_path_prefixes, suffix_path)?;

            let mut upstream = Url::parse(&route.upstream_base).map_err(|e| {
                HttpError::Internal(format!(
                    "invalid upstream_base `{}`: {e}",
                    route.upstream_base
                ))
            })?;
            let joined_path = join_paths(upstream.path(), suffix_path);
            upstream.set_path(&joined_path);
            upstream.set_query(url.query());
            return Ok(ResolvedTarget {
                upstream_url: upstream,
                inject_headers: route.inject_headers.clone(),
                strip_guest_auth: route.strip_guest_auth,
                allow_private_ip: route.allow_private_ip,
            });
        }

        // 2. Direct allowlisted hosts.
        let host = url
            .host_str()
            .ok_or_else(|| HttpError::InvalidUri("request URL missing host".to_string()))?;
        for direct in &self.direct_hosts {
            if !host.eq_ignore_ascii_case(&direct.host) {
                continue;
            }
            match url.scheme() {
                "https" => {}
                "http" if direct.allow_http => {}
                scheme => {
                    return Err(HttpError::Denied(format!(
                        "scheme `{scheme}` is not allowed for host `{host}`"
                    )));
                }
            }
            if let Some(expected_port) = direct.port {
                let effective_port = url.port_or_known_default().unwrap_or(0);
                if effective_port != expected_port {
                    continue;
                }
            } else if url.port().is_some() && url.port() != default_port_for_scheme(url.scheme()) {
                continue;
            }
            check_method(&direct.allowed_methods, &method_upper)?;
            check_path_prefixes(&direct.allowed_path_prefixes, url.path())?;
            return Ok(ResolvedTarget {
                upstream_url: url.clone(),
                inject_headers: Vec::new(),
                strip_guest_auth: false,
                allow_private_ip: direct.allow_private_ip,
            });
        }

        Err(HttpError::Denied(format!(
            "host `{authority}` is not permitted by HTTP egress policy"
        )))
    }
}

struct ResolvedTarget {
    upstream_url: Url,
    inject_headers: Vec<(String, String)>,
    strip_guest_auth: bool,
    allow_private_ip: bool,
}

fn default_port_for_scheme(scheme: &str) -> Option<u16> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

fn check_method(allowed: &[String], method_upper: &str) -> Result<(), HttpError> {
    if allowed.is_empty() || allowed.iter().any(|m| m.eq_ignore_ascii_case(method_upper)) {
        Ok(())
    } else {
        Err(HttpError::Denied(format!(
            "HTTP method `{method_upper}` is not allowed by policy"
        )))
    }
}

fn check_path_prefixes(allowed: &[String], path: &str) -> Result<(), HttpError> {
    if allowed.is_empty() {
        return Ok(());
    }
    if allowed.iter().any(|p| {
        if !p.starts_with('/') {
            return path.starts_with(p);
        }
        path == p
            || path.starts_with(p)
                && (p.ends_with('/') || path.as_bytes().get(p.len()) == Some(&b'/'))
    }) {
        Ok(())
    } else {
        Err(HttpError::Denied(format!(
            "HTTP path `{path}` is not allowed by policy"
        )))
    }
}

fn join_paths(base: &str, suffix: &str) -> String {
    let base_trimmed = base.trim_end_matches('/');
    let suffix_trimmed = suffix.trim_start_matches('/');
    if base_trimmed.is_empty() {
        format!("/{suffix_trimmed}")
    } else if suffix_trimmed.is_empty() {
        base_trimmed.to_string()
    } else {
        format!("{base_trimmed}/{suffix_trimmed}")
    }
}

/// Returns `true` if `ip` is private, loopback, link-local, CGNAT, multicast,
/// unspecified, documentation, or an IPv4-mapped IPv6 address pointing to one.
pub fn is_private_or_reserved_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => is_private_v6(v6),
    }
}

fn is_private_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_documentation()
        || o[0] == 0 // 0.0.0.0/8
        || (o[0] == 100 && (o[1] & 0xc0) == 64) // 100.64.0.0/10 CGNAT
        || (o[0] == 198 && (o[1] & 0xfe) == 18) // 198.18.0.0/15 benchmark
        || o[0] >= 240 // 240.0.0.0/4 reserved
}

fn is_private_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_private_v4(v4);
    }
    let seg = ip.segments();
    ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        || (seg[0] & 0xfe00) == 0xfc00 // fc00::/7 ULA
        || (seg[0] & 0xffc0) == 0xfe80 // fe80::/10 link-local
        || (seg[0] == 0x2001 && seg[1] == 0x0db8) // 2001:db8::/32 documentation
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct IpProhibitedDnsError(String);

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct LookupDnsError(String);

/// Custom `reqwest` DNS resolver that validates every resolved address against
/// [`is_private_or_reserved_ip`] at connect time (defeating DNS rebinding while
/// allowing connection pooling across requests).
struct SsrfValidatingResolver {
    allow_private_ip: bool,
}

impl Resolve for SsrfValidatingResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let allow_private_ip = self.allow_private_ip;
        let host = name.as_str().to_owned();
        Box::pin(async move {
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|e| {
                    Box::new(LookupDnsError(format!("failed to resolve `{host}`: {e}")))
                        as Box<dyn StdError + Send + Sync>
                })?
                .collect();
            if addrs.is_empty() {
                return Err(Box::new(LookupDnsError(format!(
                    "no addresses returned for `{host}`"
                ))) as Box<dyn StdError + Send + Sync>);
            }
            if !allow_private_ip {
                for addr in &addrs {
                    if is_private_or_reserved_ip(addr.ip()) {
                        return Err(Box::new(IpProhibitedDnsError(format!(
                            "`{host}` resolved to private or reserved IP `{}`",
                            addr.ip()
                        )))
                            as Box<dyn StdError + Send + Sync>);
                    }
                }
            }
            let iter: Addrs = Box::new(addrs.into_iter());
            Ok(iter)
        })
    }
}

fn build_egress_client(
    allow_private_ip: bool,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> Result<reqwest::Client, HttpError> {
    reqwest::Client::builder()
        .use_rustls_tls()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(Arc::new(SsrfValidatingResolver { allow_private_ip }))
        .connect_timeout(connect_timeout)
        .read_timeout(read_timeout)
        .build()
        .map_err(|e| HttpError::Internal(format!("build HTTP client: {e}")))
}

fn shared_egress_client(
    allow_private_ip: bool,
    connect_timeout: Option<Duration>,
    read_timeout: Option<Duration>,
) -> Result<reqwest::Client, HttpError> {
    let connect = connect_timeout.unwrap_or(DEFAULT_CONNECT_TIMEOUT);
    let read = read_timeout.unwrap_or(DEFAULT_REQUEST_TIMEOUT);

    if connect == DEFAULT_CONNECT_TIMEOUT && read == DEFAULT_REQUEST_TIMEOUT {
        if allow_private_ip {
            static PRIVATE_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
            if let Some(client) = PRIVATE_CLIENT.get() {
                return Ok(client.clone());
            }
            let built = build_egress_client(true, connect, read)?;
            return Ok(PRIVATE_CLIENT.get_or_init(|| built).clone());
        } else {
            static PUBLIC_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
            if let Some(client) = PUBLIC_CLIENT.get() {
                return Ok(client.clone());
            }
            let built = build_egress_client(false, connect, read)?;
            return Ok(PUBLIC_CLIENT.get_or_init(|| built).clone());
        }
    }

    type CustomClientPool = Mutex<HashMap<(bool, Duration, Duration), reqwest::Client>>;
    static CUSTOM_CLIENTS: OnceLock<CustomClientPool> = OnceLock::new();
    let cache = CUSTOM_CLIENTS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (allow_private_ip, connect, read);
    if let Some(client) = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
        .cloned()
    {
        return Ok(client);
    }
    let built = build_egress_client(allow_private_ip, connect, read)?;
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= MAX_CUSTOM_TIMEOUT_CLIENTS && !guard.contains_key(&key) {
        guard.clear();
    }
    Ok(guard.entry(key).or_insert(built).clone())
}

fn validate_url_literal_target(url: &Url, allow_private_ip: bool) -> Result<(), HttpError> {
    let host = url
        .host_str()
        .ok_or_else(|| HttpError::InvalidUri("missing host".to_string()))?;
    url.port_or_known_default()
        .ok_or_else(|| HttpError::InvalidUri("missing port for unknown scheme".to_string()))?;

    // Check IP literals directly before reqwest runs (reqwest skips the custom
    // DNS resolver for IP literals).
    if let Ok(ip) = host
        .trim_matches(|c| c == '[' || c == ']')
        .parse::<IpAddr>()
        && !allow_private_ip
        && is_private_or_reserved_ip(ip)
    {
        return Err(HttpError::IpProhibited(format!(
            "IP `{ip}` is private or reserved"
        )));
    }
    Ok(())
}

fn map_reqwest_error(e: reqwest::Error) -> HttpError {
    let mut cur: Option<&(dyn StdError + 'static)> = Some(&e);
    while let Some(err) = cur {
        if let Some(ip_err) = err.downcast_ref::<IpProhibitedDnsError>() {
            return HttpError::IpProhibited(ip_err.0.clone());
        }
        if let Some(dns_err) = err.downcast_ref::<LookupDnsError>() {
            return HttpError::Dns(dns_err.0.clone());
        }
        cur = err.source();
    }
    if e.is_timeout() {
        HttpError::Timeout(e.to_string())
    } else if e.is_connect() {
        HttpError::Connect(e.to_string())
    } else {
        HttpError::Internal(e.to_string())
    }
}

/// Executes a single upstream HTTP call using a pooled `reqwest::Client` with
/// SSRF-validating DNS resolution, `.no_proxy()`, and no automatic redirects.
#[allow(clippy::too_many_arguments)]
pub async fn execute_pinned_request(
    method: &str,
    upstream_url: &Url,
    guest_headers: &[(String, Vec<u8>)],
    inject_headers: &[(String, String)],
    strip_guest_auth: bool,
    allow_private_ip: bool,
    body: Bytes,
    connect_timeout: Option<Duration>,
    read_timeout: Option<Duration>,
) -> Result<reqwest::Response, HttpError> {
    validate_url_literal_target(upstream_url, allow_private_ip)?;
    let client = shared_egress_client(allow_private_ip, connect_timeout, read_timeout)?;

    let reqwest_method = reqwest::Method::from_bytes(method.as_bytes())
        .map_err(|e| HttpError::InvalidMethod(e.to_string()))?;
    let mut builder = client.request(reqwest_method, upstream_url.clone());

    for (name, value) in guest_headers {
        let lower = name.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "host"
                | "connection"
                | "keep-alive"
                | "transfer-encoding"
                | "upgrade"
                | "proxy-connection"
                | "proxy-authenticate"
                | "proxy-authorization"
                | "content-length"
        ) {
            continue;
        }
        if strip_guest_auth && lower == "authorization" {
            continue;
        }
        if inject_headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case(name))
        {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            reqwest::header::HeaderName::from_bytes(name.as_bytes()),
            reqwest::header::HeaderValue::from_bytes(value),
        ) {
            builder = builder.header(hn, hv);
        }
    }

    for (name, value) in inject_headers {
        let hn = reqwest::header::HeaderName::from_bytes(name.as_bytes())
            .map_err(|e| HttpError::Internal(format!("invalid injected header `{name}`: {e}")))?;
        let hv = reqwest::header::HeaderValue::from_str(value)
            .map_err(|e| HttpError::Internal(format!("invalid injected header value: {e}")))?;
        builder = builder.header(hn, hv);
    }

    if !body.is_empty() {
        builder = builder.body(body);
    }

    builder.send().await.map_err(map_reqwest_error)
}

/// Converts a `reqwest::Response` into a streaming [`HttpResponse`].
pub fn reqwest_to_http_response(response: reqwest::Response) -> HttpResponse {
    let status = response.status().as_u16();
    let headers = response
        .headers()
        .iter()
        .map(|(k, v)| (k.as_str().to_string(), v.as_bytes().to_vec()))
        .collect();
    let stream = response
        .bytes_stream()
        .map(|chunk| chunk.map_err(|e| e.to_string()));
    HttpResponse {
        status,
        headers,
        body: HttpResponseBody::Stream(Box::pin(stream)),
    }
}

#[async_trait]
impl HttpHandler for HttpEgressPolicy {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse, HttpError> {
        let max_redirects = self.max_redirects.unwrap_or(MAX_REDIRECTS);
        let mut current_url =
            Url::parse(&req.uri).map_err(|e| HttpError::InvalidUri(format!("{}: {e}", req.uri)))?;
        let mut current_method = req.method.clone();
        let mut current_body = req.body.clone();
        let mut current_headers = req.headers.clone();
        let read_timeout = req.between_bytes_timeout.or(req.first_byte_timeout);

        for hop in 0..=max_redirects {
            let target = self.resolve_target(&current_method, &current_url)?;
            let resp = execute_pinned_request(
                &current_method,
                &target.upstream_url,
                &current_headers,
                &target.inject_headers,
                target.strip_guest_auth,
                target.allow_private_ip,
                current_body.clone(),
                req.connect_timeout,
                read_timeout,
            )
            .await?;

            let status = resp.status();
            if status.is_redirection()
                && let Some(loc) = resp.headers().get(reqwest::header::LOCATION)
                && let Ok(loc_str) = loc.to_str()
            {
                if hop == max_redirects {
                    return Err(HttpError::Protocol(format!(
                        "exceeded maximum redirect limit ({max_redirects})"
                    )));
                }
                let next_url = target
                    .upstream_url
                    .join(loc_str)
                    .map_err(|e| HttpError::InvalidUri(format!("redirect location: {e}")))?;
                // Drop auth headers on cross-origin redirect.
                if next_url.origin() != target.upstream_url.origin() {
                    current_headers.retain(|(k, _)| {
                        !k.eq_ignore_ascii_case("authorization")
                            && !k.eq_ignore_ascii_case("cookie")
                    });
                }
                if status == reqwest::StatusCode::SEE_OTHER
                    || ((status == reqwest::StatusCode::MOVED_PERMANENTLY
                        || status == reqwest::StatusCode::FOUND)
                        && current_method.eq_ignore_ascii_case("POST"))
                {
                    current_method = "GET".to_string();
                    current_body = Bytes::new();
                }
                current_url = next_url;
                continue;
            }

            return Ok(reqwest_to_http_response(resp));
        }

        Err(HttpError::Protocol("redirect loop".to_string()))
    }
}

/// Bridges an [`HttpHandler`] into `wasmtime_wasi_http::WasiHttpHooks`.
pub(crate) struct WasiHttpBridge {
    handler: Arc<dyn HttpHandler>,
}

impl WasiHttpBridge {
    pub(crate) fn new(handler: Arc<dyn HttpHandler>) -> Self {
        Self { handler }
    }
}

async fn collect_limited_body<B>(body: B, limit: usize) -> wasmtime_wasi_http::Result<Bytes>
where
    B: http_body::Body<Data = Bytes>,
    B::Error: Into<Box<dyn StdError + Send + Sync>>,
{
    match Limited::new(body, limit).collect().await {
        Ok(collected) => Ok(collected.to_bytes()),
        Err(e) => {
            if e.downcast_ref::<LengthLimitError>().is_some() {
                Err(wasmtime_wasi_http::Error::HttpRequestBodySize(Some(
                    limit as u64,
                )))
            } else {
                Err(wasmtime_wasi_http::Error::InternalError(Some(format!(
                    "read request body: {e:?}"
                ))))
            }
        }
    }
}

impl WasiHttpHooks for WasiHttpBridge {
    fn send_request(
        &mut self,
        request: http::Request<WasiBody>,
        options: Option<RequestOptions>,
        _fut: Box<dyn Future<Output = wasmtime_wasi_http::Result<()>> + Send>,
    ) -> Box<
        dyn Future<
                Output = wasmtime_wasi_http::Result<(
                    http::Response<WasiBody>,
                    Box<dyn Future<Output = wasmtime_wasi_http::Result<()>> + Send>,
                )>,
            > + Send,
    > {
        let handler = self.handler.clone();
        Box::new(async move {
            let (parts, body) = request.into_parts();
            let collected = collect_limited_body(body, MAX_REQUEST_BODY_BYTES).await?;

            let headers = parts
                .headers
                .iter()
                .map(|(k, v)| (k.as_str().to_string(), v.as_bytes().to_vec()))
                .collect();

            let (connect_timeout, first_byte_timeout, between_bytes_timeout) = match options {
                Some(opts) => (
                    opts.connect_timeout,
                    opts.first_byte_timeout,
                    opts.between_bytes_timeout,
                ),
                None => (None, None, None),
            };

            let req = HttpRequest {
                method: parts.method.as_str().to_string(),
                uri: parts.uri.to_string(),
                headers,
                body: collected,
                connect_timeout,
                first_byte_timeout,
                between_bytes_timeout,
            };

            let resp = handler.send(req).await.map_err(HttpError::into_wasi)?;

            let mut builder = http::Response::builder().status(resp.status);
            for (name, val) in resp.headers {
                if let (Ok(hn), Ok(hv)) = (
                    HeaderName::from_bytes(name.as_bytes()),
                    HeaderValue::from_bytes(&val),
                ) {
                    builder = builder.header(hn, hv);
                }
            }

            let wasi_body: WasiBody = match resp.body {
                HttpResponseBody::Bytes(bytes) => Full::new(bytes)
                    .map_err(|infallible| match infallible {})
                    .boxed_unsync(),
                HttpResponseBody::Stream(stream) => {
                    let frame_stream = stream.map(|res| match res {
                        Ok(bytes) => Ok(http_body::Frame::data(bytes)),
                        Err(e) => Err(wasmtime_wasi_http::Error::InternalError(Some(e))),
                    });
                    StreamBody::new(frame_stream).boxed_unsync()
                }
            };

            let response = builder.body(wasi_body).map_err(|e| {
                wasmtime_wasi_http::Error::InternalError(Some(format!("build response: {e}")))
            })?;
            let io_done: Box<dyn Future<Output = wasmtime_wasi_http::Result<()>> + Send> =
                Box::new(async { Ok(()) });
            Ok((response, io_done))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_and_reserved_ips_are_blocked() {
        for ip in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.5.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "::1",
            "fc00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
        ] {
            let parsed: IpAddr = ip.parse().unwrap();
            assert!(is_private_or_reserved_ip(parsed), "{ip} must be blocked");
        }
        for ip in [
            "1.1.1.1",
            "8.8.8.8",
            "93.184.216.34",
            "2606:4700:4700::1111",
        ] {
            let parsed: IpAddr = ip.parse().unwrap();
            assert!(!is_private_or_reserved_ip(parsed), "{ip} must be allowed");
        }
    }

    #[test]
    fn egress_policy_defaults_to_deny_and_enforces_routes_and_direct_hosts() {
        let policy = HttpEgressPolicy::new()
            .with_route(RouteRule {
                virtual_authority: "svc.internal".to_string(),
                virtual_path_prefix: Some("/api".to_string()),
                upstream_base: "https://real.example.com/v2".to_string(),
                allowed_methods: vec!["GET".to_string(), "POST".to_string()],
                allowed_path_prefixes: vec!["/items".to_string()],
                inject_headers: vec![("Authorization".to_string(), "Bearer secret".to_string())],
                strip_guest_auth: true,
                allow_private_ip: false,
            })
            .with_direct_host(DirectHostRule {
                host: "api.example.org".to_string(),
                port: None,
                allow_http: false,
                allowed_methods: vec!["GET".to_string()],
                allowed_path_prefixes: vec![],
                allow_private_ip: false,
            });

        // Denied host
        let denied = policy.resolve_target("GET", &Url::parse("https://evil.com/").unwrap());
        assert!(matches!(denied, Err(HttpError::Denied(_))));

        // Virtual route rewrites cleanly and injects headers
        let target = policy
            .resolve_target(
                "POST",
                &Url::parse("http://svc.internal/api/items/42?a=1").unwrap(),
            )
            .expect("route matches");
        assert_eq!(
            target.upstream_url.as_str(),
            "https://real.example.com/v2/items/42?a=1"
        );
        assert_eq!(target.inject_headers.len(), 1);

        // Route rejects disallowed method and path
        assert!(matches!(
            policy.resolve_target(
                "DELETE",
                &Url::parse("http://svc.internal/api/items/42").unwrap()
            ),
            Err(HttpError::Denied(_))
        ));
        assert!(matches!(
            policy.resolve_target("GET", &Url::parse("http://svc.internal/api/admin").unwrap()),
            Err(HttpError::Denied(_))
        ));

        // Direct host rejects http when allow_http=false, allows https GET
        assert!(matches!(
            policy.resolve_target("GET", &Url::parse("http://api.example.org/x").unwrap()),
            Err(HttpError::Denied(_))
        ));
        let ok = policy
            .resolve_target("GET", &Url::parse("https://api.example.org/x").unwrap())
            .expect("direct https allowed");
        assert_eq!(ok.upstream_url.as_str(), "https://api.example.org/x");
    }

    #[tokio::test]
    async fn default_handler_denies_all_requests() {
        let err = DefaultHttpHandler
            .send(HttpRequest {
                method: "GET".to_string(),
                uri: "https://example.com/".to_string(),
                headers: vec![],
                body: Bytes::new(),
                connect_timeout: None,
                first_byte_timeout: None,
                between_bytes_timeout: None,
            })
            .await
            .unwrap_err();
        assert!(matches!(err, HttpError::Denied(_)));
    }

    #[tokio::test]
    async fn collect_limited_body_rejects_oversized_stream() {
        use futures::stream;
        use http_body_util::StreamBody;

        let chunks = vec![
            Ok::<_, wasmtime_wasi_http::Error>(http_body::Frame::data(Bytes::from(vec![b'a'; 32]))),
            Ok(http_body::Frame::data(Bytes::from(vec![b'b'; 32]))),
            Ok(http_body::Frame::data(Bytes::from(vec![b'c'; 32]))),
        ];
        let body = StreamBody::new(stream::iter(chunks));
        let err = collect_limited_body(body, 64).await.unwrap_err();
        assert!(
            matches!(err, wasmtime_wasi_http::Error::HttpRequestBodySize(_)),
            "expected HttpRequestBodySize, got: {err:?}"
        );

        let small =
            Full::new(Bytes::from_static(b"hello")).map_err(|infallible| match infallible {});
        let bytes = collect_limited_body(small, 64)
            .await
            .expect("fits in limit");
        assert_eq!(bytes, Bytes::from_static(b"hello"));
    }

    #[test]
    fn validate_url_literal_target_blocks_private_literals_unless_allowed() {
        for raw in [
            "http://127.0.0.1:8080/x",
            "http://10.0.0.5/x",
            "http://169.254.169.254/latest/meta-data",
            "http://[::1]:8080/x",
        ] {
            let url = Url::parse(raw).unwrap();
            assert!(
                matches!(
                    validate_url_literal_target(&url, false),
                    Err(HttpError::IpProhibited(_))
                ),
                "{raw} must be blocked when allow_private_ip=false"
            );
            assert!(
                validate_url_literal_target(&url, true).is_ok(),
                "{raw} must be allowed when allow_private_ip=true"
            );
        }
    }

    #[tokio::test]
    async fn ssrf_validating_resolver_rejects_localhost_private_ip() {
        use reqwest::dns::Resolve;
        let resolver = SsrfValidatingResolver {
            allow_private_ip: false,
        };
        let name: reqwest::dns::Name = "localhost".parse().expect("dns name");
        let err = resolver
            .resolve(name)
            .await
            .err()
            .expect("localhost must be rejected when allow_private_ip=false");
        assert!(
            err.downcast_ref::<IpProhibitedDnsError>().is_some()
                || err.to_string().contains("prohibited"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn shared_egress_client_builds_and_reuses_default_pool() {
        let a = shared_egress_client(false, None, None).expect("client a");
        let b = shared_egress_client(false, None, None).expect("client b");
        let custom = shared_egress_client(false, Some(Duration::from_secs(7)), None)
            .expect("custom timeout client");
        drop((a, b, custom));
    }
}
