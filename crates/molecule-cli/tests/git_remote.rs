//! Wiremock coverage of the CLI's smart HTTP `GitRemote`.
//!
//! The hook is the policy boundary: an allowlisted URL is fetched with the
//! configured header credential, anything else is refused before a request
//! exists, and a redirect is not followed, so the credential cannot leave the
//! allowlist. These tests talk to the hook directly. The git component's own
//! stateless-rpc interop is `molecule-host`'s `git_remote` suite.

use std::sync::Arc;

use molecule_cli::git::{GitRemotePolicy, HttpGitRemote, client};
use molecule_host::hooks::{GitConnection, GitRemote, GitService};
use wiremock::matchers::{header, method, path, query_param};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const TOKEN: &str = "s3cret";
/// `base64("x-access-token:s3cret")`.
const BASIC: &str = "Basic eC1hY2Nlc3MtdG9rZW46czNjcmV0";

fn advertisement(service: &str) -> Vec<u8> {
    let header = format!("# service={service}\n");
    let mut body = format!("{:04x}{header}", header.len() + 4).into_bytes();
    body.extend_from_slice(b"0000");
    body.extend_from_slice(b"0000");
    body
}

fn hook(policies: Vec<GitRemotePolicy>) -> HttpGitRemote {
    HttpGitRemote::new(client().expect("client"), policies)
}

fn policy(prefix: &str, token: Option<&str>) -> GitRemotePolicy {
    GitRemotePolicy {
        url_prefix: prefix.to_string(),
        token: token.map(str::to_string),
    }
}

async fn read_to_end(connection: &mut Box<dyn GitConnection>) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::new();
    if let Some(chunk) = connection.read().await? {
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

#[tokio::test]
async fn allowlisted_fetch_sends_the_header_credential_and_posts_once() {
    let server = MockServer::start().await;
    let prefix = server.uri();
    let adv = advertisement("git-upload-pack");
    Mock::given(method("GET"))
        .and(path("/org/repo.git/info/refs"))
        .and(query_param("service", "git-upload-pack"))
        .and(header("authorization", BASIC))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(
                    "content-type",
                    "application/x-git-upload-pack-advertisement",
                )
                .set_body_bytes(adv.clone()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let pack = b"pack-bytes".to_vec();
    Mock::given(method("POST"))
        .and(path("/org/repo.git/git-upload-pack"))
        .and(header("authorization", BASIC))
        .and(header(
            "content-type",
            "application/x-git-upload-pack-request",
        ))
        .and(header("accept", "application/x-git-upload-pack-result"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/x-git-upload-pack-result")
                .set_body_bytes(pack.clone()),
        )
        .expect(1)
        .mount(&server)
        .await;

    let remote = hook(vec![policy(&format!("{prefix}/org/"), Some(TOKEN))]);
    let remote: Arc<dyn GitRemote> = Arc::new(remote);
    let url = format!("{prefix}/org/repo.git");

    let mut refs = remote
        .connect(&url, GitService::UploadPack)
        .await
        .expect("allowlisted connect");
    let got = read_to_end(&mut refs).await.expect("advertisement");
    assert_eq!(got, adv);
    refs.finish().await.expect("finish advertisement");

    let mut post = remote
        .connect(&url, GitService::UploadPack)
        .await
        .expect("second connect");
    let request = b"0032want 0123456789abcdef0123456789abcdef01234567\n0000".to_vec();
    post.write(request.clone()).await.expect("write");
    let got = read_to_end(&mut post).await.expect("post");
    assert_eq!(got, pack);
    post.finish().await.expect("finish post");

    let requests = server.received_requests().await.expect("requests");
    let posts: Vec<&Request> = requests.iter().filter(|r| r.method == "POST").collect();
    assert_eq!(posts.len(), 1);
    assert_eq!(posts[0].body, request);
}

#[tokio::test]
async fn canonical_parent_segments_cannot_escape_the_credential_prefix() {
    let server = MockServer::start().await;
    let remote = hook(vec![policy(&format!("{}/org/", server.uri()), Some(TOKEN))]);
    for parent in ["..", "%2e%2e", "%2E%2e", ".%2e", "%2e."] {
        let url = format!("{}/org/{parent}/outside.git", server.uri());
        match remote.connect(&url, GitService::UploadPack).await {
            Err(_) => {}
            Ok(mut connection) => {
                // Exercise the HTTP path too: an accidentally accepted URL
                // must leave observable evidence at the receiving server.
                let _ = connection.read().await;
                panic!("accepted path escaping /org/: {url}");
            }
        }
    }
    assert!(server.received_requests().await.unwrap().is_empty());

    let adv = advertisement("git-upload-pack");
    Mock::given(method("GET"))
        .and(path("/org/repo.git/info/refs"))
        .and(header("authorization", BASIC))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(
                    "content-type",
                    "application/x-git-upload-pack-advertisement",
                )
                .set_body_bytes(adv.clone()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let mut connection = remote
        .connect(
            &format!("{}/org/nested/%2e%2e/repo.git", server.uri()),
            GitService::UploadPack,
        )
        .await
        .unwrap();
    assert_eq!(connection.read().await.unwrap(), Some(adv));
    connection.finish().await.unwrap();
}

#[tokio::test]
async fn a_url_outside_the_allowlist_never_reaches_the_server() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;
    let remote = hook(vec![policy(&format!("{}/org/", server.uri()), Some(TOKEN))]);
    let remote: Arc<dyn GitRemote> = Arc::new(remote);
    let err = match remote
        .connect(
            &format!("{}/other/repo.git", server.uri()),
            GitService::UploadPack,
        )
        .await
    {
        Ok(_) => panic!("denied URL opened a connection"),
        Err(err) => err,
    };
    assert!(
        format!("{err:#}").contains("not in the allowlist"),
        "{err:#}"
    );
    assert!(
        server
            .received_requests()
            .await
            .expect("requests")
            .is_empty()
    );
}

#[tokio::test]
async fn an_empty_allowlist_denies_every_connection() {
    let server = MockServer::start().await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![]));
    let err = match remote
        .connect(
            &format!("{}/org/repo.git", server.uri()),
            GitService::UploadPack,
        )
        .await
    {
        Ok(_) => panic!("empty allowlist opened a connection"),
        Err(err) => err,
    };
    assert!(
        format!("{err:#}").contains("not in the allowlist"),
        "{err:#}"
    );
}

#[tokio::test]
async fn a_prefix_does_not_match_a_longer_authority_or_sibling_path() {
    let server = MockServer::start().await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(
        &format!("{}/org", server.uri()),
        Some(TOKEN),
    )]));
    let sibling = format!("{}/org-other/repo.git", server.uri());
    let err = match remote.connect(&sibling, GitService::ReceivePack).await {
        Ok(_) => panic!("sibling path opened a connection"),
        Err(err) => err,
    };
    assert!(
        format!("{err:#}").contains("not in the allowlist"),
        "{err:#}"
    );
}

#[tokio::test]
async fn anonymous_allowlist_entries_send_no_authorization_header() {
    let server = MockServer::start().await;
    let adv = advertisement("git-receive-pack");
    Mock::given(method("GET"))
        .and(path("/pub/repo.git/info/refs"))
        .and(query_param("service", "git-receive-pack"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(
                    "content-type",
                    "application/x-git-receive-pack-advertisement",
                )
                .set_body_bytes(adv.clone()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let remote: Arc<dyn GitRemote> =
        Arc::new(hook(vec![policy(&format!("{}/pub/", server.uri()), None)]));
    let mut connection = remote
        .connect(
            &format!("{}/pub/repo.git", server.uri()),
            GitService::ReceivePack,
        )
        .await
        .expect("connect");
    let got = read_to_end(&mut connection).await.expect("advertisement");
    assert_eq!(got, adv);
    let requests = server.received_requests().await.expect("requests");
    assert_eq!(requests.len(), 1);
    assert!(requests[0].headers.get("authorization").is_none());
}

#[tokio::test]
async fn the_longest_matching_prefix_supplies_the_credential() {
    let server = MockServer::start().await;
    let wide = "wide-token";
    let narrow = "narrow-token";
    let narrow_basic = format!("Basic {}", base64_basic(narrow));
    let adv = advertisement("git-upload-pack");
    Mock::given(method("GET"))
        .and(header("authorization", narrow_basic.as_str()))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(
                    "content-type",
                    "application/x-git-upload-pack-advertisement",
                )
                .set_body_bytes(adv),
        )
        .expect(1)
        .mount(&server)
        .await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![
        policy(&format!("{}/", server.uri()), Some(wide)),
        policy(&format!("{}/org/secret/", server.uri()), Some(narrow)),
    ]));
    let mut connection = remote
        .connect(
            &format!("{}/org/secret/repo.git", server.uri()),
            GitService::UploadPack,
        )
        .await
        .expect("connect");
    read_to_end(&mut connection).await.expect("advertisement");
    let requests = server.received_requests().await.expect("requests");
    assert_eq!(
        requests[0]
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
        Some(narrow_basic.as_str())
    );
}

#[tokio::test]
async fn a_redirect_is_not_followed_and_drops_the_credential() {
    let origin = MockServer::start().await;
    let elsewhere = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(302)
                .insert_header("location", format!("{}/stolen", elsewhere.uri())),
        )
        .expect(1)
        .mount(&origin)
        .await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(b"stolen"))
        .expect(0)
        .mount(&elsewhere)
        .await;

    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(
        &format!("{}/org/", origin.uri()),
        Some(TOKEN),
    )]));
    let mut connection = remote
        .connect(
            &format!("{}/org/repo.git", origin.uri()),
            GitService::UploadPack,
        )
        .await
        .expect("connect");
    let err = connection.read().await.expect_err("redirect refused");
    assert!(format!("{err:#}").contains("redirect"), "{err:#}");
    assert!(
        elsewhere
            .received_requests()
            .await
            .expect("elsewhere")
            .is_empty(),
        "credential must not be sent to the redirect target"
    );
    let seen = origin.received_requests().await.expect("origin");
    assert_eq!(seen.len(), 1);
    assert_eq!(
        seen[0]
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
        Some(BASIC)
    );
}

#[tokio::test]
async fn a_post_redirect_is_not_followed() {
    let origin = MockServer::start().await;
    let elsewhere = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(307)
                .insert_header("location", format!("{}/stolen", elsewhere.uri())),
        )
        .expect(1)
        .mount(&origin)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&elsewhere)
        .await;

    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(&origin.uri(), Some(TOKEN))]));
    let mut connection = remote
        .connect(
            &format!("{}/org/repo.git", origin.uri()),
            GitService::ReceivePack,
        )
        .await
        .expect("connect");
    connection.write(b"0000".to_vec()).await.expect("write");
    let err = connection.read().await.expect_err("redirect refused");
    assert!(format!("{err:#}").contains("redirect"), "{err:#}");
    assert!(
        elsewhere
            .received_requests()
            .await
            .expect("elsewhere")
            .is_empty()
    );
}

#[tokio::test]
async fn an_error_status_fails_the_read() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(401).set_body_string("nope"))
        .expect(1)
        .mount(&server)
        .await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(&server.uri(), None)]));
    let mut connection = remote
        .connect(
            &format!("{}/org/repo.git", server.uri()),
            GitService::UploadPack,
        )
        .await
        .expect("connect");
    let err = connection.read().await.expect_err("401");
    assert!(format!("{err:#}").contains("401"), "{err:#}");
}

#[tokio::test]
async fn a_wrong_content_type_is_refused() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/plain")
                .set_body_bytes(advertisement("git-upload-pack")),
        )
        .mount(&server)
        .await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(&server.uri(), None)]));
    let mut connection = remote
        .connect(
            &format!("{}/org/repo.git", server.uri()),
            GitService::UploadPack,
        )
        .await
        .expect("connect");
    let err = connection.read().await.expect_err("content type");
    assert!(format!("{err:#}").contains("content-type"), "{err:#}");
}

#[tokio::test]
async fn an_advertisement_for_the_wrong_service_is_refused() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(
                    "content-type",
                    "application/x-git-upload-pack-advertisement",
                )
                .set_body_bytes(advertisement("git-receive-pack")),
        )
        .mount(&server)
        .await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(&server.uri(), None)]));
    let mut connection = remote
        .connect(
            &format!("{}/org/repo.git", server.uri()),
            GitService::UploadPack,
        )
        .await
        .expect("connect");
    let err = connection.read().await.expect_err("service mismatch");
    assert!(format!("{err:#}").contains("announces"), "{err:#}");
}

#[tokio::test]
async fn a_buffered_request_dropped_without_a_read_fails_finish() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(&server.uri(), None)]));
    let mut connection = remote
        .connect(
            &format!("{}/org/repo.git", server.uri()),
            GitService::UploadPack,
        )
        .await
        .expect("connect");
    connection.write(b"0000".to_vec()).await.expect("write");
    let err = connection.finish().await.expect_err("unsent buffer");
    assert!(format!("{err:#}").contains("buffered"), "{err:#}");
    assert!(
        server
            .received_requests()
            .await
            .expect("requests")
            .is_empty()
    );
}

#[tokio::test]
async fn a_second_round_is_a_fresh_connection_and_posts_again() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/x-git-upload-pack-result")
                .set_body_bytes(b"ack"),
        )
        .expect(2)
        .mount(&server)
        .await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(&server.uri(), Some(TOKEN))]));
    let url = format!("{}/org/repo.git", server.uri());
    for body in [b"round-one".to_vec(), b"round-two".to_vec()] {
        let mut connection = remote
            .connect(&url, GitService::UploadPack)
            .await
            .expect("connect");
        connection.write(body).await.expect("write");
        let got = read_to_end(&mut connection).await.expect("post");
        assert_eq!(got, b"ack");
        connection.finish().await.expect("finish");
    }
    let posts: Vec<Vec<u8>> = server
        .received_requests()
        .await
        .expect("requests")
        .into_iter()
        .filter(|r| r.method == "POST")
        .map(|r| r.body)
        .collect();
    assert_eq!(posts, vec![b"round-one".to_vec(), b"round-two".to_vec()]);
}

#[tokio::test]
async fn receive_pack_posts_to_its_own_service() {
    let server = MockServer::start().await;
    let adv = advertisement("git-receive-pack");
    Mock::given(method("GET"))
        .and(query_param("service", "git-receive-pack"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header(
                    "content-type",
                    "application/x-git-receive-pack-advertisement",
                )
                .set_body_bytes(adv.clone()),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/org/repo.git/git-receive-pack"))
        .and(header(
            "content-type",
            "application/x-git-receive-pack-request",
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/x-git-receive-pack-result")
                .set_body_bytes(b"unpack ok"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let remote: Arc<dyn GitRemote> = Arc::new(hook(vec![policy(&server.uri(), Some(TOKEN))]));
    let url = format!("{}/org/repo.git", server.uri());
    let mut refs = remote
        .connect(&url, GitService::ReceivePack)
        .await
        .expect("ls");
    assert_eq!(read_to_end(&mut refs).await.expect("adv"), adv);
    let mut post = remote
        .connect(&url, GitService::ReceivePack)
        .await
        .expect("post");
    post.write(b"pack".to_vec()).await.expect("write");
    assert_eq!(read_to_end(&mut post).await.expect("result"), b"unpack ok");
}

/// Same encoding the hook uses, duplicated here so the test asserts the
/// bytes on the wire rather than calling back into the implementation.
fn base64_basic(token: &str) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes = format!("x-access-token:{token}").into_bytes();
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
