use super::*;

/// A trimmed copy of the AI/ML API `GET /v1/models` shape: one row per model
/// and endpoint, with the endpoint in `type`.
const AIMLAPI_MODELS_BODY: &str = r#"{"object":"list","data":[
    {"id":"deepseek/deepseek-v4.1-flash","type":"openai/chat-completions",
     "info":{"name":"DeepSeek V4.1 Flash"}},
    {"id":"deepseek/deepseek-v4.1-flash","type":"anthropic/messages"},
    {"id":"deepseek/deepseek-v4.1-flash","type":"openai/responses/submit"},
    {"id":"openai/gpt-5.4-mini","type":"openai/chat-completions"},
    {"id":"flux/schnell","type":"openai/image-generations"},
    {"id":"kling/video-v3","type":"internal/video-generations/submit"},
    {"id":"openai/text-embedding-3-small","type":"openai/embeddings"}
]}"#;

#[test]
fn aimlapi_catalog_keeps_only_chat_completion_rows() {
    let models =
        super::catalog_discovery::parse_openai_compatible_models_response(AIMLAPI_MODELS_BODY)
            .expect("AI/ML API catalog should parse");
    let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
    assert_eq!(ids, ["deepseek/deepseek-v4.1-flash", "openai/gpt-5.4-mini"]);
}

#[test]
fn plain_type_values_from_other_gateways_are_not_filtered() {
    let body = r#"{"data":[
        {"id":"model-a","type":"model"},
        {"id":"model-b","type":"chat"},
        {"id":"model-c"}
    ]}"#;
    let models = super::catalog_discovery::parse_openai_compatible_models_response(body)
        .expect("catalog should parse");
    let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
    assert_eq!(ids, ["model-a", "model-b", "model-c"]);
}

#[test]
fn aimlapi_profile_sends_its_key_only_to_the_exact_api_host() {
    let profile = crate::alphacode_provider_metadata::AIMLAPI_PROFILE;
    let url = reqwest::Url::parse(profile.api_base).expect("api_base must be a valid URL");
    assert_eq!(url.scheme(), "https");
    assert_eq!(url.host_str(), Some("api.aimlapi.com"));
    assert_eq!(
        openai_compat_models_url(profile.api_base).as_deref(),
        Some("https://api.aimlapi.com/v1/models")
    );
    assert!(profile.requires_api_key);
    assert_eq!(profile.api_key_env, "AIMLAPI_API_KEY");
}

/// The bearer key configured for a profile must not follow a redirect to a
/// different origin. Both servers are local; only the port differs, which is
/// already a different origin for the HTTP client.
#[tokio::test]
async fn bearer_key_is_not_forwarded_across_a_catalog_redirect() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let _storage = crate::storage::lock_test_env();
    let home = tempfile::tempdir().unwrap();
    struct RestoreHome(Option<std::ffi::OsString>);
    impl Drop for RestoreHome {
        fn drop(&mut self) {
            match self.0.take() {
                Some(value) => crate::alphacode_core::env::set_var("ALPHACODE_HOME", value),
                None => crate::alphacode_core::env::remove_var("ALPHACODE_HOME"),
            }
        }
    }
    let _home = RestoreHome(std::env::var_os("ALPHACODE_HOME"));
    crate::alphacode_core::env::set_var("ALPHACODE_HOME", home.path());

    async fn accept_once(
        listener: tokio::net::TcpListener,
        status: String,
        extra_headers: String,
        body: &'static str,
    ) -> bool {
        let (socket, _) = listener.accept().await.unwrap();
        let mut socket = BufReader::new(socket);
        let mut line = String::new();
        socket.read_line(&mut line).await.unwrap();
        let mut has_authorization = false;
        loop {
            line.clear();
            if socket.read_line(&mut line).await.unwrap() == 0 || line == "\r\n" {
                break;
            }
            if line.to_ascii_lowercase().starts_with("authorization:") {
                has_authorization = true;
            }
        }
        let response = format!(
            "HTTP/1.1 {status}\r\n{extra_headers}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        socket
            .get_mut()
            .write_all(response.as_bytes())
            .await
            .unwrap();
        has_authorization
    }

    let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let foreign = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin_addr = origin.local_addr().unwrap();
    let foreign_addr = foreign.local_addr().unwrap();
    let origin_server = tokio::spawn(accept_once(
        origin,
        "302 Found".to_string(),
        format!("Location: http://{foreign_addr}/v1/models\r\n"),
        "",
    ));
    let foreign_server = tokio::spawn(accept_once(
        foreign,
        "200 OK".to_string(),
        String::new(),
        AIMLAPI_MODELS_BODY,
    ));

    let client = Client::builder().no_proxy().build().unwrap();
    let auth = ProviderAuth::AuthorizationBearer {
        token: "placeholder-key".to_string(),
        label: "AIMLAPI_API_KEY".to_string(),
    };
    let cache = Arc::new(tokio::sync::RwLock::new(ModelsCache::default()));
    let models = super::catalog_discovery::fetch_models_from_api_inner(
        client,
        format!("http://{origin_addr}/v1"),
        auth,
        cache,
        Some("aimlapi".to_string()),
    )
    .await
    .expect("redirected catalog request should still succeed");

    assert!(
        origin_server.await.unwrap(),
        "the configured origin gets the key"
    );
    assert!(
        !foreign_server.await.unwrap(),
        "the key must not be forwarded to a different origin"
    );
    assert_eq!(models.len(), 2, "redirected catalog is filtered too");
}
