//! Smart HTTP `GitRemote` for the reference embedder.
//!
//! The git command component has no sockets. This hook is the only place a
//! remote is reached: an explicit URL allowlist decides whether a connection
//! may open, and header credentials stay in this process. A guest sees bytes
//! of the smart protocol, never the allowlist or the secret.
//!
//! One [`GitConnection`] is one stateless HTTP exchange, matching the
//! component transport. The first read with an empty write buffer fetches the
//! ref advertisement. The first write buffers one service request; the
//! following read POSTs it. A later round of fetch negotiation is a new
//! connection, so this side keeps no request state of its own.

use std::sync::Arc;

use molecule_host::hooks::{GitConnection, GitRemote, GitService};

/// How long a git HTTP request may take to connect.
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// How long a git HTTP response may stay silent.
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// One allowlisted remote: a URL prefix and the header credential, if any.
///
/// `token` is already resolved from the host environment. It is never placed
/// in a guest-visible structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitRemotePolicy {
    /// Prefix a requested remote must start with. Includes scheme and
    /// authority; a path prefix is optional (`https://git.example/org/`).
    pub url_prefix: String,
    /// Password of an HTTP Basic credential whose username is
    /// `x-access-token`. `None` sends no `Authorization` header.
    pub token: Option<String>,
}

impl GitRemotePolicy {
    /// Whether `url` is this remote. The prefix must end at a path boundary
    /// so `https://git.example/org` does not allow `https://git.example/org-other`.
    pub fn matches(&self, url: &str) -> bool {
        prefix_matches(&self.url_prefix, url)
    }
}

/// `prefix` matches `url` when `url` starts with it and the next character,
/// if any, is a path boundary. A prefix that already ends in `/` needs no
/// extra boundary check.
fn prefix_matches(prefix: &str, url: &str) -> bool {
    let Some(rest) = url.strip_prefix(prefix) else {
        return false;
    };
    prefix.ends_with('/') || rest.is_empty() || rest.starts_with('/') || rest.starts_with('?')
}

/// Selects the allowlist entry for `url`: the longest matching prefix.
///
/// Two prefixes that both match and have the same length are ambiguous, so
/// neither is chosen.
pub fn select_policy<'a>(
    policies: &'a [GitRemotePolicy],
    url: &str,
) -> anyhow::Result<&'a GitRemotePolicy> {
    let mut found: Option<&GitRemotePolicy> = None;
    for policy in policies {
        if !policy.matches(url) {
            continue;
        }
        match found {
            None => found = Some(policy),
            Some(current) if policy.url_prefix.len() > current.url_prefix.len() => {
                found = Some(policy);
            }
            Some(current) if policy.url_prefix.len() == current.url_prefix.len() => {
                anyhow::bail!("git remote `{url}` matches more than one allowlist entry");
            }
            Some(_) => {}
        }
    }
    found.ok_or_else(|| anyhow::anyhow!("git remote `{url}` is not in the allowlist"))
}

/// A reqwest client that never follows redirects and never attaches a
/// credential on its own. Each request adds its header explicitly, and only
/// after the URL has been checked against the allowlist.
pub fn client() -> anyhow::Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .use_rustls_tls()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        .build()?)
}

/// Smart HTTP implementation of [`GitRemote`].
#[derive(Clone)]
pub struct HttpGitRemote {
    client: reqwest::Client,
    policies: Arc<[GitRemotePolicy]>,
}

impl HttpGitRemote {
    /// `policies` is the explicit allowlist. An empty list denies every
    /// connection, the same outcome as leaving the hook unconfigured.
    pub fn new(client: reqwest::Client, policies: Vec<GitRemotePolicy>) -> Self {
        Self {
            client,
            policies: policies.into(),
        }
    }

    /// The allowlist this hook enforces.
    pub fn policies(&self) -> &[GitRemotePolicy] {
        &self.policies
    }
}

#[async_trait::async_trait]
impl GitRemote for HttpGitRemote {
    async fn connect(
        &self,
        url: &str,
        service: GitService,
    ) -> anyhow::Result<Box<dyn GitConnection>> {
        let policy = select_policy(&self.policies, url)?;
        let repo = repository_url(url)?;
        // The repository URL is what the request line uses, so it must itself
        // stay inside the same allowlist entry. A query or fragment on the
        // guest URL cannot retarget the request.
        if !policy.matches(&repo) {
            anyhow::bail!("git remote `{url}` is not in the allowlist");
        }
        Ok(Box::new(HttpConnection {
            client: self.client.clone(),
            policy: policy.clone(),
            repo,
            service,
            request: Vec::new(),
            phase: Phase::Open,
        }))
    }
}

/// Smart-protocol service name (`git-upload-pack`, `git-receive-pack`).
fn service_name(service: GitService) -> &'static str {
    match service {
        GitService::UploadPack => "git-upload-pack",
        GitService::ReceivePack => "git-receive-pack",
    }
}

/// Strips a guest remote URL down to the repository path git's smart HTTP
/// transport posts against: no query, no fragment, no trailing slash.
fn repository_url(url: &str) -> anyhow::Result<String> {
    let without_fragment = url.split_once('#').map(|(base, _)| base).unwrap_or(url);
    let without_query = without_fragment
        .split_once('?')
        .map(|(base, _)| base)
        .unwrap_or(without_fragment);
    let repo = without_query.trim_end_matches('/');
    if !(repo.starts_with("https://") || repo.starts_with("http://")) {
        anyhow::bail!("git remote `{url}` is not an http(s) URL");
    }
    let after_scheme = repo.split_once("://").map(|(_, rest)| rest).unwrap_or(repo);
    if !after_scheme.contains('/') || after_scheme.ends_with('/') {
        anyhow::bail!("git remote `{url}` has no repository path");
    }
    Ok(repo.to_string())
}

/// Where a connection is in its one stateless exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Nothing has been read or written.
    Open,
    /// The advertisement GET has been consumed.
    Advertised,
    /// A service POST has been consumed.
    Posted,
    /// `finish` has run.
    Finished,
}

struct HttpConnection {
    client: reqwest::Client,
    policy: GitRemotePolicy,
    repo: String,
    service: GitService,
    /// Bytes of the stateless service POST, buffered until the first read
    /// after a write.
    request: Vec<u8>,
    phase: Phase,
}

impl HttpConnection {
    /// Attaches the allowlist entry's credential as an HTTP Basic header.
    ///
    /// Called only after `request_url` has been checked against the same
    /// entry. The header value is built here and nowhere else.
    fn authorized(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.policy.token {
            Some(token) => {
                let encoded = base64_basic(token);
                builder.header(reqwest::header::AUTHORIZATION, format!("Basic {encoded}"))
            }
            None => builder,
        }
    }

    /// Refuses to send `target` unless it is still inside this connection's
    /// allowlist entry. Redirects are not followed, so this is the only URL
    /// a credential can be attached to.
    fn request_url(&self, target: &str) -> anyhow::Result<()> {
        if self.policy.matches(target) {
            Ok(())
        } else {
            anyhow::bail!("git remote `{target}` is not in the allowlist")
        }
    }

    async fn get_advertisement(&self) -> anyhow::Result<Vec<u8>> {
        let name = service_name(self.service);
        let target = format!("{}/info/refs?service={name}", self.repo);
        self.request_url(&target)?;
        let response = self
            .authorized(self.client.get(&target))
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("git advertisement GET {target}: {e}"))?;
        let status = response.status();
        if status.is_redirection() {
            anyhow::bail!(
                "git advertisement GET {target}: redirect {} was not followed",
                status.as_u16()
            );
        }
        if !status.is_success() {
            anyhow::bail!("git advertisement GET {target}: HTTP {}", status.as_u16());
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let expected = format!("application/x-{name}-advertisement");
        if !content_type_is(&content_type, &expected) {
            anyhow::bail!(
                "git advertisement GET {target}: content-type `{content_type}` is not `{expected}`"
            );
        }
        let body = response
            .bytes()
            .await
            .map_err(|e| anyhow::anyhow!("git advertisement GET {target}: {e}"))?
            .to_vec();
        validate_advertisement(&body, name)?;
        Ok(body)
    }

    async fn post_request(&self, body: Vec<u8>) -> anyhow::Result<Vec<u8>> {
        let name = service_name(self.service);
        let target = format!("{repo}/{name}", repo = self.repo);
        self.request_url(&target)?;
        let response = self
            .authorized(
                self.client
                    .post(&target)
                    .header(
                        reqwest::header::CONTENT_TYPE,
                        format!("application/x-{name}-request"),
                    )
                    .header(
                        reqwest::header::ACCEPT,
                        format!("application/x-{name}-result"),
                    )
                    .body(body),
            )
            .send()
            .await
            .map_err(|e| anyhow::anyhow!("git service POST {target}: {e}"))?;
        let status = response.status();
        if status.is_redirection() {
            anyhow::bail!(
                "git service POST {target}: redirect {} was not followed",
                status.as_u16()
            );
        }
        if !status.is_success() {
            anyhow::bail!("git service POST {target}: HTTP {}", status.as_u16());
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let expected = format!("application/x-{name}-result");
        if !content_type_is(&content_type, &expected) {
            anyhow::bail!(
                "git service POST {target}: content-type `{content_type}` is not `{expected}`"
            );
        }
        let bytes = response
            .bytes()
            .await
            .map_err(|e| anyhow::anyhow!("git service POST {target}: {e}"))?
            .to_vec();
        Ok(bytes)
    }
}

/// `Content-Type` matches `expected` ignoring parameters and case.
fn content_type_is(actual: &str, expected: &str) -> bool {
    actual
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case(expected)
}

/// The advertisement must be pkt-line framed and name the requested service.
///
/// libgit2 rejects anything else; failing here keeps a confused server from
/// being treated as an empty ref list.
fn validate_advertisement(body: &[u8], service: &str) -> anyhow::Result<()> {
    if body.len() < 4 {
        anyhow::bail!("git advertisement is not a pkt-line");
    }
    let len = std::str::from_utf8(&body[..4])
        .ok()
        .and_then(|s| usize::from_str_radix(s, 16).ok())
        .filter(|n| *n >= 4 && *n <= body.len())
        .ok_or_else(|| anyhow::anyhow!("git advertisement is not a pkt-line"))?;
    let payload = std::str::from_utf8(&body[4..len])
        .map_err(|_| anyhow::anyhow!("git advertisement service line is not utf-8"))?;
    let expected = format!("# service={service}");
    let line = payload.trim_end_matches(['\n', '\r']);
    if line != expected {
        anyhow::bail!("git advertisement announces `{line}`, expected `{expected}`");
    }
    Ok(())
}

/// Standard Base64 of `x-access-token:<token>`, the Basic password form git
/// hosts accept for a personal access token sent as a header.
fn base64_basic(token: &str) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let userpass = format!("x-access-token:{token}");
    let bytes = userpass.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n =
            (u32::from(bytes[i]) << 16) | (u32::from(bytes[i + 1]) << 8) | u32::from(bytes[i + 2]);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rest = bytes.len() - i;
    if rest == 1 {
        let n = u32::from(bytes[i]) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rest == 2 {
        let n = (u32::from(bytes[i]) << 16) | (u32::from(bytes[i + 1]) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

#[async_trait::async_trait]
impl GitConnection for HttpConnection {
    async fn write(&mut self, data: Vec<u8>) -> anyhow::Result<()> {
        match self.phase {
            Phase::Open | Phase::Advertised => {
                self.request.extend_from_slice(&data);
                Ok(())
            }
            Phase::Posted => anyhow::bail!("git connection already posted its request"),
            Phase::Finished => anyhow::bail!("git connection is finished"),
        }
    }

    async fn read(&mut self) -> anyhow::Result<Option<Vec<u8>>> {
        match self.phase {
            Phase::Finished => anyhow::bail!("git connection is finished"),
            Phase::Posted => Ok(None),
            Phase::Open if self.request.is_empty() => {
                let body = self.get_advertisement().await?;
                self.phase = Phase::Advertised;
                Ok(Some(body))
            }
            Phase::Open | Phase::Advertised => {
                if self.request.is_empty() {
                    // The advertisement was already served and no POST has
                    // been written: the guest is done reading.
                    return Ok(None);
                }
                let request = std::mem::take(&mut self.request);
                let body = self.post_request(request).await?;
                self.phase = Phase::Posted;
                Ok(Some(body))
            }
        }
    }

    async fn finish(&mut self) -> anyhow::Result<()> {
        if self.phase == Phase::Finished {
            return Ok(());
        }
        if !self.request.is_empty() {
            anyhow::bail!("git connection dropped a buffered request without posting it");
        }
        self.phase = Phase::Finished;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(prefix: &str, token: Option<&str>) -> GitRemotePolicy {
        GitRemotePolicy {
            url_prefix: prefix.to_string(),
            token: token.map(str::to_string),
        }
    }

    #[test]
    fn prefix_respects_path_boundaries() {
        let org = policy("https://git.example/org/", None);
        assert!(org.matches("https://git.example/org/repo"));
        assert!(org.matches("https://git.example/org/repo/"));
        assert!(!org.matches("https://git.example/org-other/repo"));
        assert!(!org.matches("https://git.example/other/repo"));
        assert!(!org.matches("http://git.example/org/repo"));

        let bare = policy("https://git.example/org", None);
        assert!(bare.matches("https://git.example/org"));
        assert!(bare.matches("https://git.example/org/repo"));
        assert!(!bare.matches("https://git.example/org-other"));
    }

    #[test]
    fn longest_prefix_wins() {
        let policies = vec![
            policy("https://git.example/org/", Some("org-token")),
            policy("https://git.example/org/secret/", Some("secret-token")),
        ];
        let selected = select_policy(&policies, "https://git.example/org/secret/repo").unwrap();
        assert_eq!(selected.token.as_deref(), Some("secret-token"));
        let wide = select_policy(&policies, "https://git.example/org/public").unwrap();
        assert_eq!(wide.token.as_deref(), Some("org-token"));
        let err = select_policy(&policies, "https://elsewhere.example/org/repo").unwrap_err();
        assert!(
            format!("{err:#}").contains("not in the allowlist"),
            "{err:#}"
        );
    }

    #[test]
    fn equal_prefixes_are_ambiguous() {
        let policies = vec![
            policy("https://git.example/org/", Some("a")),
            policy("https://git.example/org/", Some("b")),
        ];
        let err = select_policy(&policies, "https://git.example/org/repo").unwrap_err();
        assert!(format!("{err:#}").contains("more than one"), "{err:#}");
    }

    #[test]
    fn repository_url_drops_query_and_fragment() {
        assert_eq!(
            repository_url("https://git.example/org/repo.git").unwrap(),
            "https://git.example/org/repo.git"
        );
        assert_eq!(
            repository_url("https://git.example/org/repo.git/").unwrap(),
            "https://git.example/org/repo.git"
        );
        assert_eq!(
            repository_url("https://git.example/org/repo.git?service=git-upload-pack#frag")
                .unwrap(),
            "https://git.example/org/repo.git"
        );
        assert!(repository_url("git://git.example/org/repo").is_err());
        assert!(repository_url("https://git.example").is_err());
    }

    #[test]
    fn advertisement_must_name_the_service() {
        let good = b"001e# service=git-upload-pack\n0000";
        assert!(validate_advertisement(good, "git-upload-pack").is_ok());
        let wrong = b"001f# service=git-receive-pack\n0000";
        assert!(validate_advertisement(wrong, "git-upload-pack").is_err());
        assert!(validate_advertisement(b"0000", "git-upload-pack").is_err());
        assert!(validate_advertisement(b"", "git-upload-pack").is_err());
    }

    #[test]
    fn basic_header_uses_the_access_token_username() {
        // "x-access-token:s3cret" → eC1hY2Nlc3MtdG9rZW46czNjcmV0
        assert_eq!(base64_basic("s3cret"), "eC1hY2Nlc3MtdG9rZW46czNjcmV0");
        assert_eq!(base64_basic(""), "eC1hY2Nlc3MtdG9rZW46");
    }
}
