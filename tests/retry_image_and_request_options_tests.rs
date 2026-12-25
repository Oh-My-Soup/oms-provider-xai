//! Regression tests for `oms-provider-xai`:
//! - Shared pre-delta transient HTTP retry (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`)
//!   with `Retry-After` / `retry-after-ms`, pre-response `ConnectionLost` retry, and `R9`/`R13`
//!   post-delta / post-response / `TimedOut` non-retry guarantees
//! - Structured `SdkError::ProviderRejected` mapping for HTTP (`429`/`503`/`400` overflow) and
//!   in-stream (`response.failed`, SSE `error`) rejections
//! - Shared `EventGate` + `TurnAckTracker` immediate `RequestAcknowledged` delivery and
//!   deduplication across retries
//! - Safe empty-completion retry via `is_benign_empty_completion` that reports discarded token
//!   usage apart from the usage of the reply, without duplicate events or orphan replay store writes
//! - Native multimodal `ImageRef` wire encoding (`image_url` / `input_image`), graceful
//!   placeholder degradation for missing/unsupported-MIME/empty/oversized images, and fail-closed
//!   digest-mismatch / non-content-addressed validation
//! - `ModelRequestOptions` (`SamplingParams` incl. `top_k` on Responses, `ServiceTier`,
//!   `CacheRetention`, and `XaiError::UnsupportedSampling`) via
//!   `Provider::stream_turn_with_options` against live mock HTTP/1.1 servers.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ContentBlock, ContentDigest, HttpBrokerRequest, HttpBrokerResponse, MessageRole,
    ModelRequestOptions, PromptCacheRoutingKey, ProviderAccountAffinity, ProviderEvent,
    ProviderFinishReason, ProviderRequestEnvelope, ProviderRequestPlan, RedirectPolicy, RunId,
    SamplingParams, SecretHandleId, ServiceTier, SessionId, TurnId,
};
use oms_provider_support::{InMemoryReplayPayloadStore, encode_base64};
use oms_provider_xai::{
    EncodeOptions, FixedClock, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryImagePayloadResolver, ModelProvider, RetryPolicy, XAI_CONVERSATION_HEADER,
    XaiApiDialect, XaiConfig, XaiError, XaiProvider, XaiRegion, encode_xai_request_with_options,
};
use oms_sdk::{HttpCredentialBroker, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{Notify, mpsc},
};
use url::Url;

// ============================================================================
// Pure-Tokio Local HTTP/1.1 Mock Server Utilities
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let read_len = stream.read(&mut tmp).await.expect("read HTTP request");
        if read_len == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..read_len]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;

    for line in lines {
        if let Some((raw_key, raw_value)) = line.split_once(':') {
            let key = raw_key.trim().to_ascii_lowercase();
            let val = raw_value.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    let already_read_body = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already_read_body {
        let remaining = content_length - already_read_body;
        let mut rest = vec![0u8; remaining];
        stream
            .read_exact(&mut rest)
            .await
            .expect("read HTTP request body");
        body.extend_from_slice(&rest);
    }

    CapturedHttpRequest {
        request_line,
        headers,
        body,
    }
}

async fn write_http_response(
    stream: &mut TcpStream,
    status_line: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) {
    let mut response = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in extra_headers {
        response.push_str(name);
        response.push_str(": ");
        response.push_str(value);
        response.push_str("\r\n");
    }
    response.push_str("\r\n");
    stream
        .write_all(response.as_bytes())
        .await
        .expect("write HTTP response headers");
    stream
        .write_all(body)
        .await
        .expect("write HTTP response body");
    stream.flush().await.expect("flush HTTP response");
}

async fn write_chunked_sse(stream: &mut TcpStream, chunks: &[&[u8]]) {
    stream
        .write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
        )
        .await
        .expect("write SSE headers");
    for chunk in chunks {
        let header = format!("{:x}\r\n", chunk.len());
        stream
            .write_all(header.as_bytes())
            .await
            .expect("write chunk len");
        stream.write_all(chunk).await.expect("write chunk bytes");
        stream.write_all(b"\r\n").await.expect("write chunk crlf");
        stream.flush().await.expect("flush chunk");
    }
    stream.write_all(b"0\r\n\r\n").await.expect("write end");
    stream.flush().await.expect("flush end");
}

fn build_scoped_broker(
    base_url: &str,
    allowed_paths: Vec<String>,
    handle_name: &str,
    secret_literal: &str,
) -> (SecretHandleId, Arc<ScopedHttpCredentialBroker>) {
    let parsed = Url::parse(base_url).expect("valid URL");
    let origin = canonical_origin(&parsed).expect("canonical origin");
    let handle = SecretHandleId::new(handle_name).expect("valid handle");

    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        handle_name,
        secret_literal.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .expect("redactor");

    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
        .expect("broker")
        .with_redactor(redactor)
        .expect("redactor");
    broker
        .register_secret(
            BrokerSecretEntry::new(handle.clone(), secret_literal, vec![origin], allowed_paths)
                .expect("secret entry"),
        )
        .expect("register secret");

    (handle, Arc::new(broker))
}

fn user_message(entry_id: u64, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(entry_id),
        role: MessageRole::User,
        content,
        created_at_unix_ms: 1_700_400_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn make_plan(
    turn_id: u64,
    cache_key: Option<&str>,
    messages: Vec<CanonicalMessage>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::new(7),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::new(1),
        model: "grok-4".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: cache_key
            .map(|key| PromptCacheRoutingKey::new(key).expect("valid routing key")),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-xai-retry").expect("valid domain"),
        plan_digest: ContentDigest::sha256_of(format!("xai-plan-{turn_id}").as_bytes()),
    }
}

fn simple_user_plan(turn_id: u64, text: &str, cache_key: Option<&str>) -> ProviderRequestPlan {
    make_plan(
        turn_id,
        cache_key,
        vec![user_message(
            1,
            vec![ContentBlock::Text {
                text: text.to_owned(),
            }],
        )],
    )
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(event) = rx.recv().await {
        events.push(event);
    }
    events
}

// ============================================================================
// Pre-Delta Transient HTTP Retry (`429`/`529`/`503` + `Retry-After`)
// ============================================================================

#[tokio::test]
async fn pre_delta_transient_http_errors_retry_with_retry_after_and_succeed() {
    let secret_literal = "xai-retry-secret-alpha";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");

    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_server = Arc::clone(&captured);

    let server_task = tokio::spawn(async move {
        // Attempt 1: 429 Too Many Requests with integer `Retry-After: 3`.
        let (mut sock, _) = listener.accept().await.expect("accept attempt 1");
        let req = read_http_request(&mut sock).await;
        captured_server.lock().expect("lock").push(req);
        write_http_response(
            &mut sock,
            "429 Too Many Requests",
            &[("Retry-After", "3")],
            br#"{"error":{"code":"rate_limit_exceeded","message":"rate limited"}}"#,
        )
        .await;

        // Attempt 2: 529 Overloaded with `retry-after-ms: 1500`.
        let (mut sock, _) = listener.accept().await.expect("accept attempt 2");
        let req = read_http_request(&mut sock).await;
        captured_server.lock().expect("lock").push(req);
        write_http_response(
            &mut sock,
            "529 Overloaded",
            &[("retry-after-ms", "1500")],
            br#"{"error":{"code":"overloaded","message":"service overloaded"}}"#,
        )
        .await;

        // Attempt 3: 503 Service Unavailable without Retry-After (exponential backoff).
        let (mut sock, _) = listener.accept().await.expect("accept attempt 3");
        let req = read_http_request(&mut sock).await;
        captured_server.lock().expect("lock").push(req);
        write_http_response(
            &mut sock,
            "503 Service Unavailable",
            &[],
            br#"{"error":{"code":"unavailable","message":"temporarily unavailable"}}"#,
        )
        .await;

        // Attempt 4: 200 OK SSE stream with visible assistant text.
        let (mut sock, _) = listener.accept().await.expect("accept attempt 4");
        let req = read_http_request(&mut sock).await;
        captured_server.lock().expect("lock").push(req);
        let chunks: [&[u8]; 3] = [
            b"data: {\"id\":\"chatcmpl-recovered\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Recovered after transient errors\"}}]}\n\n",
            b"data: {\"id\":\"chatcmpl-recovered\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":6}}\n\n",
            b"data: [DONE]\n\n",
        ];
        write_chunked_sse(&mut sock, &chunks).await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/chat/completions".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(200))
        .with_max_delay(Duration::from_secs(10))
        .with_max_total_wait(Duration::from_secs(30));

    let config = XaiConfig::new(
        XaiRegion::Custom {
            base_url: base_url.clone(),
        },
        "grok-4",
        ProviderAccountAffinity::new("acct-retry").expect("acct"),
        handle,
    )
    .with_retry_policy(policy);

    let recorded_sleeps = Arc::new(Mutex::new(Vec::<Duration>::new()));
    let recorded_sleeps_hook = Arc::clone(&recorded_sleeps);
    let clock = Arc::new(FixedClock::new(1_700_400_100_000));
    let clock_hook = Arc::clone(&clock);

    let provider = XaiProvider::new(config, broker)
        .expect("provider")
        .with_clock(clock)
        .with_retry_sleep(move |delay| {
            recorded_sleeps_hook.lock().expect("lock").push(delay);
            clock_hook.advance_ms(u64::try_from(delay.as_millis()).unwrap_or(0));
            std::future::ready(())
        });

    let plan = simple_user_plan(1, "Retry me cleanly", Some("conv-retry-key"));
    let (tx, rx) = mpsc::channel(32);
    let outcome = provider
        .stream_turn_detailed(plan, tx)
        .await
        .expect("turn recovers on attempt 4");
    let events = drain_events(rx).await;
    server_task.await.expect("server join");

    assert_eq!(
        outcome.turn.response_id.as_deref(),
        Some("chatcmpl-recovered")
    );
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::Stop);
    assert!(outcome.turn.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "Recovered after transient errors"
    )));

    let requests = captured.lock().expect("lock");
    assert_eq!(requests.len(), 4);
    for req in requests.iter() {
        assert_eq!(req.request_line, "POST /v1/chat/completions HTTP/1.1");
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some("Bearer xai-retry-secret-alpha")
        );
        assert_eq!(
            req.headers.get(XAI_CONVERSATION_HEADER).map(String::as_str),
            Some("conv-retry-key")
        );
    }

    let sleeps = recorded_sleeps.lock().expect("lock");
    assert_eq!(sleeps.len(), 3);
    assert_eq!(sleeps[0], Duration::from_secs(3));
    assert_eq!(sleeps[1], Duration::from_millis(1_500));
    // Attempt index 2 exponential backoff: base (200ms) * 2^2 = 800ms with [75%, 100%] jitter.
    assert!(
        sleeps[2] >= Duration::from_millis(600) && sleeps[2] <= Duration::from_millis(800),
        "unexpected third backoff delay: {:?}",
        sleeps[2]
    );

    let ack_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
        .count();
    let completed_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(ack_count, 1);
    assert_eq!(completed_count, 1);
}

#[tokio::test]
async fn pre_delta_retry_covers_remaining_transient_status_codes_and_respects_no_retry_headers() {
    let secret_literal = "xai-retry-matrix-secret";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");
    let hit_count = Arc::new(AtomicUsize::new(0));
    let hit_count_server = Arc::clone(&hit_count);

    let server_task = tokio::spawn(async move {
        // Part A: 408 -> 424 -> 500 -> 502 -> 504 -> 200 OK.
        for (status_line, code) in [
            ("408 Request Timeout", "timeout"),
            ("424 Failed Dependency", "failed_dependency"),
            ("500 Internal Server Error", "server_error"),
            ("502 Bad Gateway", "bad_gateway"),
            ("504 Gateway Timeout", "gateway_timeout"),
        ] {
            let (mut sock, _) = listener.accept().await.expect("accept transient");
            hit_count_server.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut sock).await;
            let body = format!(r#"{{"error":{{"code":"{code}","message":"transient"}}}}"#);
            write_http_response(&mut sock, status_line, &[], body.as_bytes()).await;
        }
        let (mut sock, _) = listener.accept().await.expect("accept ok");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_http_response(
            &mut sock,
            "200 OK",
            &[],
            br#"{"id":"chatcmpl-matrix","choices":[{"index":0,"message":{"role":"assistant","content":"All transient codes retried"},"finish_reason":"stop"}]}"#,
        )
        .await;

        // Part B: 429 with `x-should-retry: false` must NOT retry.
        let (mut sock, _) = listener
            .accept()
            .await
            .expect("accept x-should-retry false");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_http_response(
            &mut sock,
            "429 Too Many Requests",
            &[("x-should-retry", "false"), ("Retry-After", "1")],
            br#"{"error":{"code":"rate_limit","message":"do not retry"}}"#,
        )
        .await;

        // Part C: 429 with zero rate-limit quota must NOT retry.
        let (mut sock, _) = listener.accept().await.expect("accept zero quota");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_http_response(
            &mut sock,
            "429 Too Many Requests",
            &[("x-ratelimit-limit-requests", "0")],
            br#"{"error":{"code":"insufficient_quota","message":"quota exhausted"}}"#,
        )
        .await;

        // Part D: 503 with `RetryPolicy::no_retry()` must NOT retry.
        let (mut sock, _) = listener.accept().await.expect("accept no-retry policy");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_http_response(
            &mut sock,
            "503 Service Unavailable",
            &[],
            br#"{"error":{"code":"unavailable","message":"no retries configured"}}"#,
        )
        .await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/chat/completions".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let config = XaiConfig::new(
        XaiRegion::Custom {
            base_url: base_url.clone(),
        },
        "grok-4",
        ProviderAccountAffinity::new("acct-matrix").expect("acct"),
        handle,
    )
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(6)
            .with_base_delay(Duration::from_millis(5))
            .with_max_delay(Duration::from_millis(50)),
    );

    // Config roundtrip preserves `retry_policy`.
    let roundtripped: XaiConfig =
        serde_json::from_str(&serde_json::to_string(&config).expect("serialize"))
            .expect("deserialize");
    assert_eq!(roundtripped.retry_policy, config.retry_policy);

    let provider = XaiProvider::new(config.clone(), broker.clone())
        .expect("provider")
        .with_retry_sleep(|_| std::future::ready(()));

    // Part A succeeds on attempt 6.
    let (tx, _rx) = mpsc::channel(16);
    let turn = provider
        .stream_turn_typed(simple_user_plan(1, "Matrix test", None), tx)
        .await
        .expect("all transient codes recover");
    assert_eq!(turn.response_id.as_deref(), Some("chatcmpl-matrix"));
    assert_eq!(hit_count.load(Ordering::SeqCst), 6);

    // Part B stops immediately on `x-should-retry: false`.
    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(simple_user_plan(2, "No retry header", None), tx)
        .await
        .expect_err("x-should-retry: false must fail immediately");
    assert!(matches!(err, XaiError::HttpStatus { status: 429, .. }));
    assert_eq!(hit_count.load(Ordering::SeqCst), 7);

    // Part C stops immediately on zero rate limit quota.
    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(simple_user_plan(3, "Zero quota", None), tx)
        .await
        .expect_err("zero quota 429 must fail immediately");
    assert!(matches!(err, XaiError::HttpStatus { status: 429, .. }));
    assert_eq!(hit_count.load(Ordering::SeqCst), 8);

    // Part D respects `RetryPolicy::no_retry()`.
    let no_retry_provider = XaiProvider::new(config, broker)
        .expect("provider")
        .with_retry_policy(RetryPolicy::no_retry());
    let (tx, _rx) = mpsc::channel(16);
    let err = no_retry_provider
        .stream_turn_typed(simple_user_plan(4, "No retry policy", None), tx)
        .await
        .expect_err("no_retry policy must not retry 503");
    assert!(matches!(err, XaiError::HttpStatus { status: 503, .. }));
    assert_eq!(hit_count.load(Ordering::SeqCst), 9);

    server_task.await.expect("server join");
}

#[tokio::test]
async fn redirect_deny_all_is_preserved_without_retrying_under_retry_policy() {
    let secret_literal = "xai-NEVER-LEAK-REDIRECT-RETRY";

    let trap_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind trap");
    let trap_addr = trap_listener.local_addr().expect("trap addr");
    let trap_hits = Arc::new(AtomicUsize::new(0));
    let trap_hits_clone = Arc::clone(&trap_hits);

    let trap_task = tokio::spawn(async move {
        if let Ok((mut socket, _)) =
            tokio::time::timeout(Duration::from_millis(250), trap_listener.accept())
                .await
                .unwrap_or_else(|_| Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "ok")))
        {
            trap_hits_clone.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut socket).await;
            let _write_res = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await;
        }
    });

    let origin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind origin");
    let origin_addr = origin_listener.local_addr().expect("origin addr");
    let base_url = format!("http://{origin_addr}/v1");
    let origin_hits = Arc::new(AtomicUsize::new(0));
    let origin_hits_clone = Arc::clone(&origin_hits);

    let origin_task = tokio::spawn(async move {
        let (mut stream, _) = origin_listener.accept().await.expect("accept origin");
        origin_hits_clone.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut stream).await;
        let resp = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://{trap_addr}/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(resp.as_bytes()).await.expect("write 302");
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/chat/completions".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let config = XaiConfig::new(
        XaiRegion::Custom { base_url },
        "grok-4",
        ProviderAccountAffinity::new("acct-redir").expect("acct"),
        handle,
    )
    .with_retry_policy(RetryPolicy::default().with_max_attempts(4));
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    let provider = XaiProvider::new(config, broker)
        .expect("provider")
        .with_retry_sleep(|_| std::future::ready(()));
    let (tx, _rx) = mpsc::channel(8);
    let err = provider
        .stream_turn_typed(simple_user_plan(1, "Redirect test", None), tx)
        .await
        .expect_err("302 must be denied immediately");

    origin_task.await.expect("origin join");
    trap_task.await.expect("trap join");

    assert_eq!(origin_hits.load(Ordering::SeqCst), 1);
    assert_eq!(trap_hits.load(Ordering::SeqCst), 0);
    let rendered = format!("{err} | {err:?}");
    assert!(!rendered.contains(secret_literal));
    assert!(rendered.to_ascii_lowercase().contains("redirect"));
}

// ============================================================================
// Post-Delta Non-Retry Guarantee (`R9`, `R13`)
// ============================================================================

#[tokio::test]
async fn mid_stream_disconnect_after_emitted_delta_never_retries() {
    let secret_literal = "xai-post-delta-secret";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");
    let request_count = Arc::new(AtomicUsize::new(0));
    let request_count_server = Arc::clone(&request_count);

    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        request_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut stream).await;

        // Send HTTP 200 SSE headers + one visible delta chunk, then abruptly drop the TCP
        // socket without sending the chunked `0\r\n\r\n` terminator or `[DONE]`.
        let first_chunk = b"data: {\"id\":\"chatcmpl-cut\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Partial output\"}}]}\n\n";
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .await
            .expect("headers");
        let chunk_header = format!("{:x}\r\n", first_chunk.len());
        stream
            .write_all(chunk_header.as_bytes())
            .await
            .expect("len");
        stream.write_all(first_chunk).await.expect("payload");
        stream.write_all(b"\r\n").await.expect("crlf");
        stream.flush().await.expect("flush");
        drop(stream);
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/chat/completions".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let config = XaiConfig::new(
        XaiRegion::Custom { base_url },
        "grok-4",
        ProviderAccountAffinity::new("acct-post-delta").expect("acct"),
        handle,
    )
    .with_retry_policy(RetryPolicy::default().with_max_attempts(4));

    let sleep_calls = Arc::new(AtomicUsize::new(0));
    let sleep_calls_hook = Arc::clone(&sleep_calls);
    let provider = XaiProvider::new(config, broker)
        .expect("provider")
        .with_retry_sleep(move |_| {
            sleep_calls_hook.fetch_add(1, Ordering::SeqCst);
            std::future::ready(())
        });

    let (tx, rx) = mpsc::channel(32);
    let err = provider
        .stream_turn_typed(simple_user_plan(1, "Stream then break", None), tx)
        .await
        .expect_err("mid-stream disconnect must fail without retrying");
    let events = drain_events(rx).await;
    server_task.await.expect("server join");

    assert!(
        matches!(
            err,
            XaiError::Broker(SdkError::ConnectionLost(_)) | XaiError::MalformedResponse(_)
        ),
        "unexpected mid-stream error: {err:?}"
    );
    assert_eq!(
        request_count.load(Ordering::SeqCst),
        1,
        "must never replay after emitting an assistant delta"
    );
    assert_eq!(sleep_calls.load(Ordering::SeqCst), 0);
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == "Partial output"
    )));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );
}

// ============================================================================
// Safe Empty-Completion Retry (`evaluate_empty_completion_retry`)
// ============================================================================

#[tokio::test]
async fn benign_empty_completion_retries_pre_delta_without_duplicate_events_or_orphan_replay_blobs()
{
    let secret_literal = "xai-empty-retry-secret";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");
    let hit_count = Arc::new(AtomicUsize::new(0));
    let hit_count_server = Arc::clone(&hit_count);

    let server_task = tokio::spawn(async move {
        // Scenario A: Attempt 1 is benign empty Stop (0 output tokens); Attempt 2 has text.
        let (mut sock, _) = listener.accept().await.expect("accept empty 1");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_chunked_sse(
            &mut sock,
            &[
                b"data: {\"id\":\"chatcmpl-empty-first\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0}}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;

        let (mut sock, _) = listener.accept().await.expect("accept recovery 2");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_chunked_sse(
            &mut sock,
            &[
                b"data: {\"id\":\"chatcmpl-good-second\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Visible recovery\"}}]}\n\n",
                b"data: {\"id\":\"chatcmpl-good-second\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;

        // Scenario B: Whitespace-only delta was already emitted -> MUST NOT retry!
        let (mut sock, _) = listener.accept().await.expect("accept whitespace");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_chunked_sse(
            &mut sock,
            &[
                b"data: {\"id\":\"chatcmpl-ws\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"   \"}}]}\n\n",
                b"data: {\"id\":\"chatcmpl-ws\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0}}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;

        // Scenario B2: Reasoning-only delta was already emitted -> MUST NOT retry!
        let (mut sock, _) = listener.accept().await.expect("accept reasoning only");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_chunked_sse(
            &mut sock,
            &[
                b"data: {\"id\":\"chatcmpl-reason-only\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"internal thought\"}}]}\n\n",
                b"data: {\"id\":\"chatcmpl-reason-only\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0}}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;

        // Scenario C: Refusal with empty content -> MUST NOT retry!
        let (mut sock, _) = listener.accept().await.expect("accept refusal");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_chunked_sse(
            &mut sock,
            &[
                b"data: {\"id\":\"chatcmpl-refuse\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"refusal\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0}}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;

        // Scenario D: Exhausted empty-completion retries (1 initial + 1 retry) returns cleanly.
        for response_id in ["chatcmpl-exhaust-a", "chatcmpl-exhaust-b"] {
            let (mut sock, _) = listener.accept().await.expect("accept exhausted empty");
            hit_count_server.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut sock).await;
            let frame = format!(
                "data: {{\"id\":\"{response_id}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":8,\"completion_tokens\":0}}}}\n\n"
            );
            write_chunked_sse(&mut sock, &[frame.as_bytes(), b"data: [DONE]\n\n"]).await;
        }
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/chat/completions".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let config = XaiConfig::new(
        XaiRegion::Custom { base_url },
        "grok-4",
        ProviderAccountAffinity::new("acct-empty").expect("acct"),
        handle,
    )
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(2)
            .with_empty_completion_retries(1)
            .with_base_delay(Duration::from_millis(50)),
    );

    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let provider = XaiProvider::new(config, broker)
        .expect("provider")
        .with_replay_store(Arc::clone(&replay_store) as _)
        .with_retry_sleep(|_| std::future::ready(()));

    // Scenario A: Retries once and commits only the recovered turn.
    let (tx, rx) = mpsc::channel(32);
    let outcome = provider
        .stream_turn_detailed(simple_user_plan(1, "Empty then visible", None), tx)
        .await
        .expect("empty completion recovers");
    let events = drain_events(rx).await;

    assert_eq!(hit_count.load(Ordering::SeqCst), 2);
    assert_eq!(
        outcome.turn.response_id.as_deref(),
        Some("chatcmpl-good-second")
    );
    assert!(outcome.turn.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "Visible recovery"
    )));
    assert_eq!(
        replay_store.len(),
        1,
        "discarded empty attempt must not persist an orphan replay blob"
    );
    assert!(replay_store.contains(&outcome.turn.replay_attachments[0].payload_ref));
    // The usage of the winning attempt is the current context. The empty reply is reported apart.
    assert_eq!(outcome.turn.usage.input_tokens, 10);
    assert_eq!(outcome.turn.usage.output_tokens, 4);
    let discarded = outcome
        .discarded_empty_usage
        .expect("the empty reply had usage");
    assert_eq!(discarded.input_tokens, 10);
    assert_eq!(discarded.output_tokens, 0);
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::UsageUpdate(usage)
            if usage.input_tokens == 10 && usage.output_tokens == 4
    )));

    // First attempt emits RequestAcknowledged immediately; retry suppresses duplicate ack.
    let ack_ids: Vec<Option<String>> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => Some(response_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(ack_ids, vec![Some("chatcmpl-empty-first".to_owned())]);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // Scenario B: Whitespace delta already emitted -> no retry.
    let (tx, _rx) = mpsc::channel(32);
    let ws_turn = provider
        .stream_turn_typed(simple_user_plan(2, "Whitespace delta", None), tx)
        .await
        .expect("whitespace turn finishes without retry");
    assert_eq!(ws_turn.response_id.as_deref(), Some("chatcmpl-ws"));
    assert_eq!(hit_count.load(Ordering::SeqCst), 3);

    // Scenario B2: Reasoning delta already emitted -> no retry.
    let (tx, _rx) = mpsc::channel(32);
    let reasoning_turn = provider
        .stream_turn_typed(simple_user_plan(3, "Reasoning only", None), tx)
        .await
        .expect("reasoning-only turn finishes without retry");
    assert_eq!(
        reasoning_turn.response_id.as_deref(),
        Some("chatcmpl-reason-only")
    );
    assert_eq!(hit_count.load(Ordering::SeqCst), 4);

    // Scenario C: Refusal finish reason -> no retry.
    let (tx, _rx) = mpsc::channel(32);
    let refusal_turn = provider
        .stream_turn_typed(simple_user_plan(4, "Refusal", None), tx)
        .await
        .expect("refusal completes without retry");
    assert_eq!(refusal_turn.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(hit_count.load(Ordering::SeqCst), 5);

    // Scenario D: Exhausted empty retries returns the last empty turn cleanly once.
    let (tx, rx) = mpsc::channel(32);
    let exhausted_turn = provider
        .stream_turn_typed(simple_user_plan(5, "Still empty", None), tx)
        .await
        .expect("exhausted empty retries still return cleanly");
    let exhausted_events = drain_events(rx).await;
    assert_eq!(hit_count.load(Ordering::SeqCst), 7);
    assert_eq!(
        exhausted_turn.response_id.as_deref(),
        Some("chatcmpl-exhaust-b")
    );
    assert_eq!(exhausted_turn.usage.input_tokens, 8);
    assert_eq!(exhausted_turn.usage.output_tokens, 0);
    assert_eq!(
        exhausted_events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    server_task.await.expect("server join");
}

#[tokio::test]
async fn pre_delta_retry_stops_promptly_when_event_receiver_drops() {
    let secret_literal = "xai-cancel-retry-secret";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");
    let hit_count = Arc::new(AtomicUsize::new(0));
    let hit_count_server = Arc::clone(&hit_count);
    let first_attempt_served = Arc::new(Notify::new());
    let first_attempt_served_srv = Arc::clone(&first_attempt_served);

    let server_task = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock).await;
        write_http_response(
            &mut sock,
            "503 Service Unavailable",
            &[("Retry-After", "30")],
            br#"{"error":{"code":"unavailable","message":"retry later"}}"#,
        )
        .await;
        first_attempt_served_srv.notify_one();
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/chat/completions".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let config = XaiConfig::new(
        XaiRegion::Custom { base_url },
        "grok-4",
        ProviderAccountAffinity::new("acct-cancel").expect("acct"),
        handle,
    );

    let provider = XaiProvider::new(config, broker).expect("provider");

    let (tx, rx) = mpsc::channel(8);
    let wait_served = Arc::clone(&first_attempt_served);
    let drop_task = tokio::spawn(async move {
        wait_served.notified().await;
        drop(rx);
    });
    let err = provider
        .stream_turn_typed(simple_user_plan(1, "Cancel during wait", None), tx)
        .await
        .expect_err("dropping event receiver during retry wait must abort");
    server_task.await.expect("server join");
    drop_task.await.expect("drop join");

    assert_eq!(err, XaiError::StreamReceiverClosed);
    assert_eq!(hit_count.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn silent_server_timeout_never_retries_and_preserves_response_created_acknowledgement() {
    let secret_literal = "xai-timeout-secret";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");
    let hit_count = Arc::new(AtomicUsize::new(0));
    let hit_count_server = Arc::clone(&hit_count);
    let release_server = Arc::new(Notify::new());
    let release_srv = Arc::clone(&release_server);

    let server_task = tokio::spawn(async move {
        // Turn 1: accept and stay completely silent past timeout_ms.
        let (mut sock1, _) = listener.accept().await.expect("accept silent 1");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock1).await;
        release_srv.notified().await;
        drop(sock1);

        // Turn 2: send HTTP 200 + `response.created` then stay silent past timeout_ms.
        let (mut sock2, _) = listener.accept().await.expect("accept silent 2");
        hit_count_server.fetch_add(1, Ordering::SeqCst);
        let _ = read_http_request(&mut sock2).await;
        let created =
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-silent-ack\"}}\n\n";
        sock2
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .await
            .expect("headers");
        let len_hdr = format!("{:x}\r\n", created.len());
        sock2.write_all(len_hdr.as_bytes()).await.expect("len");
        sock2.write_all(created).await.expect("created");
        sock2.write_all(b"\r\n").await.expect("crlf");
        sock2.flush().await.expect("flush");
        release_srv.notified().await;
        drop(sock2);
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/responses".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let config = XaiConfig::new(
        XaiRegion::Custom { base_url },
        "grok-4",
        ProviderAccountAffinity::new("acct-timeout").expect("acct"),
        handle,
    )
    .with_dialect(XaiApiDialect::Responses)
    .with_timeout_ms(120)
    .with_retry_policy(RetryPolicy::default().with_max_attempts(4));

    let provider = XaiProvider::new(config, broker)
        .expect("provider")
        .with_retry_sleep(|_| std::future::ready(()));

    // Turn 1: silent before headers -> fails once with TimedOut, zero retries.
    let (tx1, _rx1) = mpsc::channel(8);
    let err1 = provider
        .stream_turn_typed(simple_user_plan(1, "Silent headers", None), tx1)
        .await
        .expect_err("silent server must time out without retrying");
    release_server.notify_one();
    assert!(matches!(err1, XaiError::Broker(SdkError::TimedOut(_))));
    assert_eq!(hit_count.load(Ordering::SeqCst), 1);

    // Turn 2: `response.created` then silent -> fails once with TimedOut AND RequestAcknowledged
    // was delivered immediately so runtime records Acknowledged instead of DeliveryUnknown.
    let (tx2, rx2) = mpsc::channel(16);
    let err2 = provider
        .stream_turn_typed(simple_user_plan(2, "Silent after created", None), tx2)
        .await
        .expect_err("silent stream after response.created must time out without retrying");
    release_server.notify_one();
    let events2 = drain_events(rx2).await;
    server_task.await.expect("server join");

    assert!(matches!(err2, XaiError::Broker(SdkError::TimedOut(_))));
    assert_eq!(hit_count.load(Ordering::SeqCst), 2);
    assert_eq!(
        events2
            .iter()
            .filter_map(|event| match event {
                ProviderEvent::RequestAcknowledged { response_id, .. } => Some(response_id.clone()),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![Some("resp-silent-ack".to_owned())]
    );
}

#[tokio::test]
async fn default_tokio_sleep_path_retries_transient_http_error_and_recovers() {
    let secret_literal = "xai-default-sleep-secret";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");

    let server_task = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept first");
        let _ = read_http_request(&mut sock).await;
        write_http_response(
            &mut sock,
            "429 Too Many Requests",
            &[("retry-after-ms", "15")],
            br#"{"error":{"code":"rate_limit","message":"slow down"}}"#,
        )
        .await;

        let (mut sock, _) = listener.accept().await.expect("accept second");
        let _ = read_http_request(&mut sock).await;
        write_http_response(
            &mut sock,
            "200 OK",
            &[],
            br#"{"id":"chatcmpl-default-sleep","choices":[{"index":0,"message":{"role":"assistant","content":"Recovered via tokio sleep"},"finish_reason":"stop"}]}"#,
        )
        .await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/chat/completions".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let config = XaiConfig::new(
        XaiRegion::Custom { base_url },
        "grok-4",
        ProviderAccountAffinity::new("acct-default-sleep").expect("acct"),
        handle,
    )
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(2)
            .with_base_delay(Duration::from_millis(5))
            .with_max_delay(Duration::from_millis(50)),
    );

    let provider = XaiProvider::new(config, broker).expect("provider");
    let (tx, _rx) = mpsc::channel(8);
    let turn = provider
        .stream_turn_typed(simple_user_plan(1, "Default sleep retry", None), tx)
        .await
        .expect("default tokio sleep retry succeeds");
    server_task.await.expect("server join");

    assert_eq!(turn.response_id.as_deref(), Some("chatcmpl-default-sleep"));
}

// ============================================================================
// Native Multimodal `ImageRef` Wire Encoding + Fail-Closed Validation
// ============================================================================

#[tokio::test]
async fn multimodal_image_ref_encodes_native_chat_and_responses_wire_payloads_over_http() {
    let secret_literal = "xai-vision-secret";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");

    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_server = Arc::clone(&captured);

    let server_task = tokio::spawn(async move {
        // Request 1: Chat Completions vision request.
        let (mut sock, _) = listener.accept().await.expect("accept chat vision");
        let req = read_http_request(&mut sock).await;
        captured_server.lock().expect("lock").push(req);
        write_http_response(
            &mut sock,
            "200 OK",
            &[],
            br#"{"id":"chatcmpl-vision","choices":[{"index":0,"message":{"role":"assistant","content":"Saw both images"},"finish_reason":"stop"}]}"#,
        )
        .await;

        // Request 2: Responses vision request.
        let (mut sock, _) = listener.accept().await.expect("accept responses vision");
        let req = read_http_request(&mut sock).await;
        captured_server.lock().expect("lock").push(req);
        write_http_response(
            &mut sock,
            "200 OK",
            &[],
            br#"{"id":"resp-vision","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Saw both via Responses"}]}]}"#,
        )
        .await;
    });

    let png_bytes = b"\x89PNG\r\n\x1a\nfake-png-body".to_vec();
    let webp_bytes = b"RIFF\x10\x00\x00\x00WEBPVP8 ".to_vec();
    let png_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&png_bytes));
    let webp_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&webp_bytes));

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes.clone());
    resolver.insert(webp_ref.clone(), webp_bytes.clone());
    let resolver: Arc<dyn ImagePayloadResolver> = Arc::new(resolver);

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec![
            "/v1/chat/completions".to_owned(),
            "/v1/responses".to_owned(),
        ],
        "xai-api-key",
        secret_literal,
    );

    let vision_plan = make_plan(
        1,
        Some("conv-vision"),
        vec![user_message(
            1,
            vec![
                ContentBlock::Text {
                    text: "Inspect both:".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: png_ref,
                    media_type: "IMAGE/PNG; charset=binary".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: webp_ref,
                    media_type: "image/webp".to_owned(),
                },
            ],
        )],
    );

    let chat_provider = XaiProvider::new(
        XaiConfig::new(
            XaiRegion::Custom {
                base_url: base_url.clone(),
            },
            "grok-4",
            ProviderAccountAffinity::new("acct-vision").expect("acct"),
            handle.clone(),
        ),
        broker.clone(),
    )
    .expect("chat provider")
    .with_image_resolver(Arc::clone(&resolver));

    let (tx, _rx) = mpsc::channel(16);
    let chat_turn = chat_provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(vision_plan.clone(), ModelRequestOptions::new()),
            tx,
        )
        .await
        .expect("chat vision succeeds");
    assert_eq!(chat_turn.response_id.as_deref(), Some("chatcmpl-vision"));

    let responses_provider = XaiProvider::new(
        XaiConfig::new(
            XaiRegion::Custom { base_url },
            "grok-4",
            ProviderAccountAffinity::new("acct-vision").expect("acct"),
            handle,
        )
        .with_dialect(XaiApiDialect::Responses),
        broker,
    )
    .expect("responses provider")
    .with_image_resolver(resolver);

    let (tx, _rx) = mpsc::channel(16);
    let responses_turn = responses_provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(vision_plan, ModelRequestOptions::new()),
            tx,
        )
        .await
        .expect("responses vision succeeds");
    assert_eq!(responses_turn.response_id.as_deref(), Some("resp-vision"));

    server_task.await.expect("server join");

    let expected_png_uri = format!("data:image/png;base64,{}", encode_base64(&png_bytes));
    let expected_webp_uri = format!("data:image/webp;base64,{}", encode_base64(&webp_bytes));

    let reqs = captured.lock().expect("lock");
    assert_eq!(reqs.len(), 2);

    let chat_body: Value = serde_json::from_slice(&reqs[0].body).expect("chat JSON");
    assert_eq!(reqs[0].request_line, "POST /v1/chat/completions HTTP/1.1");
    assert_eq!(
        chat_body["messages"][0],
        json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "Inspect both:" },
                { "type": "image_url", "image_url": { "url": expected_png_uri } },
                { "type": "image_url", "image_url": { "url": expected_webp_uri } },
            ]
        })
    );

    let responses_body: Value = serde_json::from_slice(&reqs[1].body).expect("responses JSON");
    assert_eq!(reqs[1].request_line, "POST /v1/responses HTTP/1.1");
    assert_eq!(
        responses_body["input"][0],
        json!({
            "type": "message",
            "role": "user",
            "content": [
                { "type": "input_text", "text": "Inspect both:" },
                { "type": "input_image", "image_url": expected_png_uri },
                { "type": "input_image", "image_url": expected_webp_uri },
            ]
        })
    );
}

struct CountingRejectingBroker {
    calls: AtomicUsize,
}

#[async_trait]
impl HttpCredentialBroker for CountingRejectingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(SdkError::Internal("broker must not be called".to_owned()))
    }
}

struct OversizedReportingResolver;

impl ImagePayloadResolver for OversizedReportingResolver {
    fn resolve_image_bytes(
        &self,
        _blob_ref: &BlobRef,
        _media_type: &str,
        max_bytes: usize,
    ) -> ImagePayloadLookup {
        ImagePayloadLookup::TooLarge {
            byte_len: max_bytes.saturating_add(1),
        }
    }
}

#[tokio::test]
async fn multimodal_image_ref_degrades_unsendable_images_to_placeholders_and_fails_closed_on_digest_mismatch()
 {
    let assert_placeholder = |dialect: XaiApiDialect, body: &Value, expected: &str| match dialect {
        XaiApiDialect::ChatCompletions => {
            assert_eq!(body["messages"][0]["content"], json!(expected));
        }
        XaiApiDialect::Responses => {
            assert_eq!(
                body["input"][0]["content"][0],
                json!({
                    "type": "input_text",
                    "text": expected,
                })
            );
        }
    };

    for dialect in [XaiApiDialect::ChatCompletions, XaiApiDialect::Responses] {
        let config = XaiConfig::new(
            XaiRegion::Default,
            "grok-4",
            ProviderAccountAffinity::new("acct-img-err").expect("acct"),
            SecretHandleId::new("xai-api-key").expect("handle"),
        )
        .with_dialect(dialect);

        // 1. Disallowed MIME types (including `image/gif`, imported `application/octet-stream`,
        //    and non-raster types) degrade cleanly to `[image_ref: ...]` placeholder text so
        //    historical session messages never wedge future turns.
        let stub_resolver = InMemoryImagePayloadResolver::new();
        for (bad_mime, expected_label) in [
            ("image/gif", "image/gif"),
            ("image/svg+xml", "image/svg+xml"),
            ("application/octet-stream", "application/octet-stream"),
            ("image/bmp", "image/bmp"),
            ("application/pdf", "application/pdf"),
            ("image/png\r\nX-Injected: 1", "image/png  X-Injected: 1"),
        ] {
            let plan = make_plan(
                1,
                None,
                vec![user_message(
                    1,
                    vec![ContentBlock::ImageRef {
                        blob_ref: BlobRef::new("blob:bad-mime").expect("ref"),
                        media_type: bad_mime.to_owned(),
                    }],
                )],
            );
            let encoded = encode_xai_request_with_options(
                &config,
                &plan,
                &EncodeOptions::new(1).with_image_resolver(&stub_resolver),
            )
            .expect("unsupported MIME must degrade to placeholder text");
            assert_placeholder(
                dialect,
                &encoded.body,
                &format!("[image_ref: {expected_label} blob:bad-mime]"),
            );
        }

        // 2. Both without a resolver AND with a resolver that lacks the blob, `ImageRef`
        //    degrades cleanly to placeholder text.
        let missing_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"missing-blob"));
        let valid_plan = make_plan(
            2,
            None,
            vec![user_message(
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: missing_ref.clone(),
                    media_type: "image/png".to_owned(),
                }],
            )],
        );
        let expected_missing = format!("[image_ref: image/png {missing_ref}]");
        let no_resolver_req =
            encode_xai_request_with_options(&config, &valid_plan, &EncodeOptions::new(1))
                .expect("missing resolver preserves placeholder text");
        assert_placeholder(dialect, &no_resolver_req.body, &expected_missing);

        let missing_blob_req = encode_xai_request_with_options(
            &config,
            &valid_plan,
            &EncodeOptions::new(1).with_image_resolver(&stub_resolver),
        )
        .expect("missing blob in attached resolver degrades to placeholder text");
        assert_placeholder(dialect, &missing_blob_req.body, &expected_missing);

        // 3. Oversized payload (> MAX_INLINE_IMAGE_BYTES) degrades to placeholder text.
        let oversized_req = encode_xai_request_with_options(
            &config,
            &valid_plan,
            &EncodeOptions::new(1).with_image_resolver(&OversizedReportingResolver),
        )
        .expect("oversized image degrades to placeholder text");
        assert_placeholder(dialect, &oversized_req.body, &expected_missing);

        // 4. Empty payload degrades to placeholder text.
        let empty_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b""));
        let mut empty_resolver = InMemoryImagePayloadResolver::new();
        empty_resolver.insert(empty_ref.clone(), Vec::new());
        let empty_plan = make_plan(
            3,
            None,
            vec![user_message(
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: empty_ref.clone(),
                    media_type: "image/jpeg".to_owned(),
                }],
            )],
        );
        let empty_encoded = encode_xai_request_with_options(
            &config,
            &empty_plan,
            &EncodeOptions::new(1).with_image_resolver(&empty_resolver),
        )
        .expect("empty image payload degrades to placeholder text");
        assert_placeholder(
            dialect,
            &empty_encoded.body,
            &format!("[image_ref: image/jpeg {empty_ref}]"),
        );

        // 5. Non-content-addressed BlobRef for a supported raster type remains fail-closed.
        let opaque_ref = BlobRef::new("blob:not-sha256").expect("ref");
        let mut opaque_resolver = InMemoryImagePayloadResolver::new();
        opaque_resolver.insert(opaque_ref.clone(), b"raw-png-bytes".to_vec());
        let opaque_plan = make_plan(
            4,
            None,
            vec![user_message(
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: opaque_ref,
                    media_type: "image/png".to_owned(),
                }],
            )],
        );
        let opaque_err = encode_xai_request_with_options(
            &config,
            &opaque_plan,
            &EncodeOptions::new(1).with_image_resolver(&opaque_resolver),
        )
        .expect_err("non-content-addressed BlobRef must fail closed");
        assert!(matches!(
            opaque_err,
            XaiError::ImageEncode(ImageEncodeError::NotContentAddressed { .. })
        ));
        assert!(matches!(
            SdkError::from(opaque_err),
            SdkError::InvalidArgument(_)
        ));

        // 6. SHA-256 digest mismatch remains fail-closed before issuing any HTTP request.
        let wrong_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"expected-bytes"));
        let mut tampered_resolver = InMemoryImagePayloadResolver::new();
        tampered_resolver.insert(wrong_ref.clone(), b"tampered-bytes".to_vec());
        let tampered_plan = make_plan(
            5,
            None,
            vec![user_message(
                1,
                vec![ContentBlock::ImageRef {
                    blob_ref: wrong_ref,
                    media_type: "image/png".to_owned(),
                }],
            )],
        );
        let broker = Arc::new(CountingRejectingBroker {
            calls: AtomicUsize::new(0),
        });
        let provider = XaiProvider::new(config.clone(), Arc::clone(&broker) as _)
            .expect("provider")
            .with_image_resolver(Arc::new(tampered_resolver));
        let (tx, _rx) = mpsc::channel(4);
        let digest_err = provider
            .stream_turn_typed(tampered_plan, tx)
            .await
            .expect_err("digest mismatch must fail closed");
        assert!(matches!(
            digest_err,
            XaiError::ImageEncode(ImageEncodeError::DigestMismatch(_))
        ));
        assert!(matches!(
            SdkError::from(digest_err),
            SdkError::InvalidArgument(_)
        ));
        assert_eq!(broker.calls.load(Ordering::SeqCst), 0);
    }
}

// ============================================================================
// `ModelRequestOptions` (`ServiceTier`, `CacheRetention`, `SamplingParams`)
// ============================================================================

#[tokio::test]
async fn model_request_options_encode_sampling_and_service_tier_across_both_dialects_over_http() {
    let secret_literal = "xai-options-secret";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");

    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_server = Arc::clone(&captured);

    let server_task = tokio::spawn(async move {
        // 1: Chat Completions with explicit options (Fast tier + full sampling).
        // 2: Chat Completions via backwards-compatible `stream_turn` (no options).
        // 3: Chat Completions with UltraFast tier + Ephemeral cache retention.
        // 4: Chat Completions with Slow tier (omits `service_tier`).
        for response_id in ["chat-opt-a", "chat-default", "chat-ultra", "chat-slow"] {
            let (mut sock, _) = listener.accept().await.expect("accept chat request");
            let req = read_http_request(&mut sock).await;
            captured_server.lock().expect("lock").push(req);
            let body = format!(
                r#"{{"id":"{response_id}","choices":[{{"index":0,"message":{{"role":"assistant","content":"ok"}},"finish_reason":"stop"}}]}}"#
            );
            write_http_response(&mut sock, "200 OK", &[], body.as_bytes()).await;
        }

        // 5: Responses dialect with explicit options.
        let (mut sock, _) = listener.accept().await.expect("accept responses request");
        let req = read_http_request(&mut sock).await;
        captured_server.lock().expect("lock").push(req);
        write_http_response(
            &mut sock,
            "200 OK",
            &[],
            br#"{"id":"resp-opt","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}"#,
        )
        .await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec![
            "/v1/chat/completions".to_owned(),
            "/v1/responses".to_owned(),
        ],
        "xai-api-key",
        secret_literal,
    );

    let chat_config = XaiConfig::new(
        XaiRegion::Custom {
            base_url: base_url.clone(),
        },
        "grok-3",
        ProviderAccountAffinity::new("acct-opts").expect("acct"),
        handle.clone(),
    )
    .with_max_output_tokens(2048);
    let chat_provider = XaiProvider::new(chat_config, broker.clone()).expect("chat provider");

    let chat_sampling = SamplingParams::new()
        .with_temperature(0.35)
        .expect("temperature")
        .with_top_p(0.85)
        .expect("top_p")
        .with_max_output_tokens(512)
        .expect("max_output_tokens")
        .with_stop_sequences(vec!["STOP".to_owned(), "END".to_owned()])
        .expect("stop_sequences");

    let responses_sampling = SamplingParams::new()
        .with_temperature(0.35)
        .expect("temperature")
        .with_top_p(0.85)
        .expect("top_p")
        .with_top_k(40)
        .expect("top_k")
        .with_max_output_tokens(512)
        .expect("max_output_tokens");

    let fast_chat_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(chat_sampling)
        .expect("options");

    let fast_responses_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(responses_sampling)
        .expect("options");

    // 1. Chat Completions with explicit `ModelRequestOptions` on non-reasoning `grok-3`.
    let mut grok3_plan = simple_user_plan(1, "With fast options", Some("conv-opts-key"));
    grok3_plan.model = "grok-3".to_owned();
    let (tx, _rx) = mpsc::channel(16);
    chat_provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(grok3_plan, fast_chat_options),
            tx,
        )
        .await
        .expect("chat with options");

    // 2. Backwards-compatible `Provider::stream_turn` without options.
    let (tx, _rx) = mpsc::channel(16);
    chat_provider
        .stream_turn(simple_user_plan(2, "Default stream_turn", None), tx)
        .await
        .expect("chat default stream_turn");

    // 3. `ServiceTier::UltraFast` + `CacheRetention::Ephemeral`.
    let (tx, _rx) = mpsc::channel(16);
    chat_provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(
                simple_user_plan(3, "Ultra fast tier", None),
                ModelRequestOptions::new()
                    .with_service_tier(ServiceTier::UltraFast)
                    .with_cache_retention(CacheRetention::Ephemeral),
            ),
            tx,
        )
        .await
        .expect("chat ultra fast");

    // 4. `ServiceTier::Slow` omits unsupported wire tier.
    let (tx, _rx) = mpsc::channel(16);
    chat_provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(
                simple_user_plan(4, "Slow tier", None),
                ModelRequestOptions::new().with_service_tier(ServiceTier::Slow),
            ),
            tx,
        )
        .await
        .expect("chat slow");

    // 5. Responses dialect via `Provider::stream_turn_with_options`.
    let responses_config = XaiConfig::new(
        XaiRegion::Custom { base_url },
        "grok-4",
        ProviderAccountAffinity::new("acct-opts").expect("acct"),
        handle,
    )
    .with_dialect(XaiApiDialect::Responses)
    .with_max_output_tokens(2048);
    let responses_provider =
        XaiProvider::new(responses_config, broker).expect("responses provider");

    let (tx, _rx) = mpsc::channel(16);
    responses_provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(
                simple_user_plan(5, "Responses with options", Some("conv-resp-opts")),
                fast_responses_options,
            ),
            tx,
        )
        .await
        .expect("responses with options");

    server_task.await.expect("server join");

    let reqs = captured.lock().expect("lock");
    assert_eq!(reqs.len(), 5);

    // Inspect request 1: Chat Completions with options.
    let chat_opt_body: Value = serde_json::from_slice(&reqs[0].body).expect("req 1 JSON");
    assert_eq!(chat_opt_body["temperature"], json!(0.35));
    assert_eq!(chat_opt_body["top_p"], json!(0.85));
    assert_eq!(chat_opt_body["max_tokens"], json!(512));
    assert_eq!(chat_opt_body["stop"], json!(["STOP", "END"]));
    assert_eq!(chat_opt_body["service_tier"], json!("priority"));
    assert!(chat_opt_body.get("top_k").is_none());
    assert!(chat_opt_body.get("prompt_cache_retention").is_none());
    assert_eq!(
        reqs[0]
            .headers
            .get(XAI_CONVERSATION_HEADER)
            .map(String::as_str),
        Some("conv-opts-key")
    );

    // Inspect request 2: Backwards-compatible `stream_turn`.
    let chat_default_body: Value = serde_json::from_slice(&reqs[1].body).expect("req 2 JSON");
    assert_eq!(chat_default_body["max_tokens"], json!(2048));
    assert!(chat_default_body.get("temperature").is_none());
    assert!(chat_default_body.get("top_p").is_none());
    assert!(chat_default_body.get("stop").is_none());
    assert!(chat_default_body.get("service_tier").is_none());

    // Inspect request 3: UltraFast -> `"priority"`.
    let chat_ultra_body: Value = serde_json::from_slice(&reqs[2].body).expect("req 3 JSON");
    assert_eq!(chat_ultra_body["service_tier"], json!("priority"));
    assert_eq!(chat_ultra_body["max_tokens"], json!(2048));

    // Inspect request 4: Slow -> `service_tier` omitted.
    let chat_slow_body: Value = serde_json::from_slice(&reqs[3].body).expect("req 4 JSON");
    assert!(chat_slow_body.get("service_tier").is_none());

    // Inspect request 5: Responses dialect with options (`top_k` forwarded on Responses).
    let resp_opt_body: Value = serde_json::from_slice(&reqs[4].body).expect("req 5 JSON");
    assert_eq!(reqs[4].request_line, "POST /v1/responses HTTP/1.1");
    assert_eq!(resp_opt_body["temperature"], json!(0.35));
    assert_eq!(resp_opt_body["top_p"], json!(0.85));
    assert_eq!(resp_opt_body["top_k"], json!(40));
    assert_eq!(resp_opt_body["max_output_tokens"], json!(512));
    assert_eq!(resp_opt_body["service_tier"], json!("priority"));
    assert!(resp_opt_body.get("stop").is_none());
    assert!(resp_opt_body.get("max_tokens").is_none());
    assert_eq!(
        reqs[4]
            .headers
            .get(XAI_CONVERSATION_HEADER)
            .map(String::as_str),
        Some("conv-resp-opts")
    );
}

#[test]
fn unsupported_sampling_parameters_return_structured_error_across_dialects_and_models() {
    let one_stop = ModelRequestOptions::new()
        .with_sampling(
            SamplingParams::new()
                .with_stop_sequences(vec!["STOP".to_owned()])
                .expect("valid stop"),
        )
        .expect("valid options");
    let top_k_opt = ModelRequestOptions::new()
        .with_sampling(SamplingParams::new().with_top_k(40).expect("valid top_k"))
        .expect("valid options");
    let five_stops = ModelRequestOptions::new()
        .with_sampling(
            SamplingParams::new()
                .with_stop_sequences(vec![
                    "s1".to_owned(),
                    "s2".to_owned(),
                    "s3".to_owned(),
                    "s4".to_owned(),
                    "s5".to_owned(),
                ])
                .expect("contract permits up to 16"),
        )
        .expect("valid options");

    // Chat Completions rejects `top_k` with structured UnsupportedSampling -> InvalidArgument.
    let chat_cfg = XaiConfig::new(
        XaiRegion::Default,
        "grok-3",
        ProviderAccountAffinity::new("acct-topk-chat").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    );
    let mut chat_plan = simple_user_plan(1, "top_k on chat", None);
    chat_plan.model = "grok-3".to_owned();
    let top_k_err = encode_xai_request_with_options(
        &chat_cfg,
        &chat_plan,
        &EncodeOptions::new(1).with_model_options(&top_k_opt),
    )
    .expect_err("Chat Completions must reject top_k");
    assert!(
        matches!(
            &top_k_err,
            XaiError::UnsupportedSampling {
                parameter: "top_k",
                model,
                dialect: XaiApiDialect::ChatCompletions,
                ..
            } if model == "grok-3"
        ),
        "err={top_k_err:?}"
    );
    assert!(matches!(
        SdkError::from(top_k_err),
        SdkError::InvalidArgument(_)
    ));

    // Reasoning models on Chat Completions reject `stop` as UnsupportedSampling -> InvalidArgument.
    for reasoning_model in ["grok-4", "grok-4-0709", "grok-3-mini", "grok-code-fast-1"] {
        let cfg = XaiConfig::new(
            XaiRegion::Default,
            reasoning_model,
            ProviderAccountAffinity::new("acct-stop-reason").expect("acct"),
            SecretHandleId::new("xai-api-key").expect("handle"),
        );
        let mut plan = simple_user_plan(1, "Stop on reasoning", None);
        plan.model = reasoning_model.to_owned();
        let err = encode_xai_request_with_options(
            &cfg,
            &plan,
            &EncodeOptions::new(1).with_model_options(&one_stop),
        )
        .expect_err("reasoning model must reject stop sequences");
        assert!(
            matches!(
                &err,
                XaiError::UnsupportedSampling {
                    parameter: "stop",
                    model,
                    dialect: XaiApiDialect::ChatCompletions,
                    ..
                } if model == reasoning_model
            ),
            "model={reasoning_model} err={err:?}"
        );
        assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
    }

    // Non-reasoning models accept up to 4 stops, and reject 5 stops as UnsupportedSampling.
    for non_reasoning_model in ["grok-3", "grok-2-1212", "grok-4-fast-non-reasoning"] {
        let cfg = XaiConfig::new(
            XaiRegion::Default,
            non_reasoning_model,
            ProviderAccountAffinity::new("acct-stop-ok").expect("acct"),
            SecretHandleId::new("xai-api-key").expect("handle"),
        );
        let mut plan = simple_user_plan(1, "Stop on non-reasoning", None);
        plan.model = non_reasoning_model.to_owned();
        let encoded = encode_xai_request_with_options(
            &cfg,
            &plan,
            &EncodeOptions::new(1).with_model_options(&one_stop),
        )
        .expect("non-reasoning model should accept stop");
        assert_eq!(encoded.body["stop"], json!(["STOP"]));

        let err = encode_xai_request_with_options(
            &cfg,
            &plan,
            &EncodeOptions::new(1).with_model_options(&five_stops),
        )
        .expect_err("more than 4 stops must be rejected");
        assert!(
            matches!(
                &err,
                XaiError::UnsupportedSampling {
                    parameter: "stop",
                    model,
                    dialect: XaiApiDialect::ChatCompletions,
                    ..
                } if model == non_reasoning_model
            ),
            "model={non_reasoning_model} err={err:?}"
        );
        assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
    }

    // Responses dialect rejects `stop` regardless of model and forwards `top_k`.
    let resp_cfg = XaiConfig::new(
        XaiRegion::Default,
        "grok-3",
        ProviderAccountAffinity::new("acct-stop-resp").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    )
    .with_dialect(XaiApiDialect::Responses);
    let mut plan = simple_user_plan(1, "Stop on responses", None);
    plan.model = "grok-3".to_owned();
    let resp_err = encode_xai_request_with_options(
        &resp_cfg,
        &plan,
        &EncodeOptions::new(1).with_model_options(&one_stop),
    )
    .expect_err("Responses dialect must reject stop sequences");
    assert!(matches!(
        &resp_err,
        XaiError::UnsupportedSampling {
            parameter: "stop",
            model,
            dialect: XaiApiDialect::Responses,
            ..
        } if model == "grok-3"
    ));
    assert!(matches!(
        SdkError::from(resp_err),
        SdkError::InvalidArgument(_)
    ));

    let resp_top_k = encode_xai_request_with_options(
        &resp_cfg,
        &plan,
        &EncodeOptions::new(1).with_model_options(&top_k_opt),
    )
    .expect("Responses dialect must accept top_k");
    assert_eq!(resp_top_k.body["top_k"], json!(40));
}

// ============================================================================
// Responses Continuation Fallback + Pre-Delta Transient Retry Composition
// ============================================================================

struct ScriptedResponse {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

struct ScriptedContinuationRetryBroker {
    responses: Mutex<VecDeque<ScriptedResponse>>,
    bodies: Mutex<Vec<Value>>,
}

impl ScriptedContinuationRetryBroker {
    fn new(responses: Vec<ScriptedResponse>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
            bodies: Mutex::new(Vec::new()),
        }
    }

    fn response(status: u16, hdrs: &[(&str, &str)], body: Vec<u8>) -> ScriptedResponse {
        let headers = hdrs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        ScriptedResponse {
            status,
            headers,
            body,
        }
    }
}

#[async_trait]
impl HttpCredentialBroker for ScriptedContinuationRetryBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.bodies
            .lock()
            .expect("lock")
            .push(serde_json::from_slice(&req.body).expect("valid JSON"));
        let scripted = self
            .responses
            .lock()
            .expect("lock")
            .pop_front()
            .expect("queued response");
        Ok(HttpBrokerResponse {
            status: scripted.status,
            headers: scripted.headers,
            body: scripted.body,
            final_url: req.url,
            redirect_count: 0,
        })
    }
}

#[tokio::test]
async fn responses_continuation_fallback_recovers_after_transient_http_error() {
    let turn_one_sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-prev-1\"}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"First answer\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-prev-1\"}}\n\n",
    );
    let lost_body =
        br#"{"error":{"code":"previous_response_not_found","message":"Previous response expired"}}"#
            .to_vec();
    let unavailable_body =
        br#"{"error":{"code":"unavailable","message":"temporary overload"}}"#.to_vec();
    let turn_two_sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-full-2\"}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Recovered full history\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-full-2\"}}\n\n",
    );

    let broker = Arc::new(ScriptedContinuationRetryBroker::new(vec![
        ScriptedContinuationRetryBroker::response(200, &[], turn_one_sse.as_bytes().to_vec()),
        ScriptedContinuationRetryBroker::response(404, &[], lost_body),
        ScriptedContinuationRetryBroker::response(503, &[("Retry-After", "2")], unavailable_body),
        ScriptedContinuationRetryBroker::response(200, &[], turn_two_sse.as_bytes().to_vec()),
    ]));

    let config = XaiConfig::new(
        XaiRegion::Default,
        "grok-4",
        ProviderAccountAffinity::new("acct-cont-retry").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    )
    .with_dialect(XaiApiDialect::Responses)
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(3)
            .with_base_delay(Duration::from_millis(100)),
    );

    let sleeps = Arc::new(Mutex::new(Vec::<Duration>::new()));
    let sleeps_hook = Arc::clone(&sleeps);
    let provider = XaiProvider::new(config, Arc::clone(&broker) as _)
        .expect("provider")
        .with_clock(Arc::new(FixedClock::new(1_700_400_500_000)))
        .with_retry_sleep(move |delay| {
            sleeps_hook.lock().expect("lock").push(delay);
            std::future::ready(())
        });

    let msg_one = user_message(
        1,
        vec![ContentBlock::Text {
            text: "Question one".to_owned(),
        }],
    );
    let (tx, _rx) = mpsc::channel(32);
    let turn_one = provider
        .stream_turn_typed(make_plan(1, None, vec![msg_one.clone()]), tx)
        .await
        .expect("turn one succeeds");
    let continuation = turn_one.continuation.expect("continuation minted");

    let msg_two = CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: turn_one.assistant_content,
        created_at_unix_ms: 1_700_400_500_002,
        injection_receipts: Vec::new(),
    };
    let msg_three = user_message(
        3,
        vec![ContentBlock::Text {
            text: "Follow-up".to_owned(),
        }],
    );
    let mut plan_two = make_plan(2, None, vec![msg_one, msg_two, msg_three]);
    plan_two.continuation = Some(continuation);

    let (tx, rx) = mpsc::channel(32);
    let turn_two = provider
        .stream_turn_typed(plan_two, tx)
        .await
        .expect("turn two falls back and retries 503 cleanly");
    let events = drain_events(rx).await;

    assert_eq!(turn_two.response_id.as_deref(), Some("resp-full-2"));
    let bodies = broker.bodies.lock().expect("lock");
    // Body 0: turn 1; Body 1: turn 2 continuation (404); Body 2: full history (503); Body 3: retried full history (200).
    assert_eq!(bodies.len(), 4);
    assert_eq!(bodies[1]["previous_response_id"], json!("resp-prev-1"));
    assert!(bodies[2].get("previous_response_id").is_none());
    assert!(bodies[3].get("previous_response_id").is_none());
    assert_eq!(bodies[2]["input"], bodies[3]["input"]);
    assert_eq!(*sleeps.lock().expect("lock"), vec![Duration::from_secs(2)]);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
}

// ============================================================================
// Structured `SdkError::ProviderRejected` & Pre-Response `ConnectionLost` Retry
// ============================================================================

struct ScriptedOutcomeBroker {
    outcomes: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
    calls: AtomicUsize,
}

impl ScriptedOutcomeBroker {
    fn new(outcomes: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            outcomes: Mutex::new(outcomes.into()),
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl HttpCredentialBroker for ScriptedOutcomeBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.outcomes
            .lock()
            .expect("lock")
            .pop_front()
            .expect("scripted broker exhausted")
    }
}

#[tokio::test]
async fn provider_stream_turn_maps_http_and_stream_rejections_to_provider_rejected() {
    let make_response = |status: u16, hdrs: &[(&str, &str)], body: &[u8]| {
        let mut headers = BTreeMap::new();
        for (key, value) in hdrs {
            headers.insert((*key).to_owned(), (*value).to_owned());
        }
        Ok(HttpBrokerResponse {
            status,
            headers,
            body: body.to_vec(),
            final_url: "https://api.x.ai/v1/chat/completions".to_owned(),
            redirect_count: 0,
        })
    };

    // 1. Chat Completions HTTP rejections: 429 (+ Retry-After), 503, 400 context overflow,
    //    400 non-overflow, and in-stream SSE `error` with `service_unavailable`.
    let chat_sse_error =
        b"data: {\"error\":{\"code\":\"service_unavailable\",\"message\":\"upstream overloaded\"}}\n\n";
    let chat_broker = Arc::new(ScriptedOutcomeBroker::new(vec![
        make_response(
            429,
            &[("Retry-After", "9")],
            br#"{"error":{"code":"rate_limit_exceeded","message":"Too many tokens per min"}}"#,
        ),
        make_response(
            503,
            &[],
            br#"{"error":{"code":"service_unavailable","message":"temporarily unavailable"}}"#,
        ),
        make_response(
            400,
            &[],
            br#"{"error":{"code":"context_length_exceeded","message":"This model's maximum context length is 131072 tokens"}}"#,
        ),
        make_response(
            400,
            &[],
            br#"{"error":{"code":"invalid_request_error","message":"malformed tool schema"}}"#,
        ),
        make_response(
            200,
            &[("content-type", "text/event-stream")],
            chat_sse_error,
        ),
    ]));
    let chat_cfg = XaiConfig::new(
        XaiRegion::Default,
        "grok-4",
        ProviderAccountAffinity::new("acct-rejected-chat").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    )
    .with_retry_policy(RetryPolicy::no_retry());
    let chat_provider = XaiProvider::new(chat_cfg, chat_broker)
        .expect("chat provider")
        .with_clock(Arc::new(FixedClock::new(1_700_400_600_000)));

    let (tx, _rx) = mpsc::channel(8);
    let err_429 = chat_provider
        .stream_turn(simple_user_plan(1, "429", None), tx)
        .await
        .expect_err("429 must fail");
    assert!(
        matches!(
            err_429,
            SdkError::ProviderRejected {
                status: 429,
                retryable: true,
                retry_after: Some(delay),
                context_overflow: false,
                ..
            } if delay == Duration::from_secs(9)
        ),
        "unexpected 429 error: {err_429:?}"
    );

    let (tx, _rx) = mpsc::channel(8);
    let err_503 = chat_provider
        .stream_turn(simple_user_plan(2, "503", None), tx)
        .await
        .expect_err("503 must fail");
    assert!(
        matches!(
            err_503,
            SdkError::ProviderRejected {
                status: 503,
                retryable: true,
                retry_after: None,
                context_overflow: false,
                ..
            }
        ),
        "unexpected 503 error: {err_503:?}"
    );

    let (tx, _rx) = mpsc::channel(8);
    let err_overflow = chat_provider
        .stream_turn(simple_user_plan(3, "overflow", None), tx)
        .await
        .expect_err("400 context overflow must fail");
    assert!(
        matches!(
            err_overflow,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                retry_after: None,
                context_overflow: true,
                ..
            }
        ),
        "unexpected overflow error: {err_overflow:?}"
    );

    let (tx, _rx) = mpsc::channel(8);
    let err_400 = chat_provider
        .stream_turn(simple_user_plan(4, "bad request", None), tx)
        .await
        .expect_err("400 bad request must fail");
    assert!(
        matches!(
            err_400,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                retry_after: None,
                context_overflow: false,
                ..
            }
        ),
        "unexpected 400 error: {err_400:?}"
    );

    let (tx, _rx) = mpsc::channel(8);
    let err_sse = chat_provider
        .stream_turn(simple_user_plan(5, "sse error", None), tx)
        .await
        .expect_err("in-stream SSE error must fail");
    assert!(
        matches!(
            err_sse,
            SdkError::ProviderRejected {
                status: 503,
                retryable: true,
                retry_after: None,
                context_overflow: false,
                ..
            }
        ),
        "unexpected chat SSE error: {err_sse:?}"
    );

    // 2. Responses API in-stream `response.failed` for rate limit and context overflow.
    let failed_rate_limit = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-rl\"}}\n\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp-rl\",\"error\":{\"code\":\"rate_limit_exceeded\",\"message\":\"Rate limit exceeded\"}}}\n\n",
    );
    let failed_overflow = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-ovf\"}}\n\n",
        "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp-ovf\",\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"Prompt is too long for context window\"}}}\n\n",
    );
    let resp_broker = Arc::new(ScriptedOutcomeBroker::new(vec![
        make_response(
            200,
            &[("content-type", "text/event-stream")],
            failed_rate_limit.as_bytes(),
        ),
        make_response(
            200,
            &[("content-type", "text/event-stream")],
            failed_overflow.as_bytes(),
        ),
    ]));
    let resp_cfg = XaiConfig::new(
        XaiRegion::Default,
        "grok-4",
        ProviderAccountAffinity::new("acct-rejected-resp").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    )
    .with_dialect(XaiApiDialect::Responses)
    .with_retry_policy(RetryPolicy::no_retry());
    let resp_provider = XaiProvider::new(resp_cfg, resp_broker).expect("responses provider");

    let (tx, _rx) = mpsc::channel(8);
    let err_resp_rl = resp_provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(
                simple_user_plan(6, "resp rate limit", None),
                ModelRequestOptions::new(),
            ),
            tx,
        )
        .await
        .expect_err("response.failed rate limit must fail");
    assert!(
        matches!(
            err_resp_rl,
            SdkError::ProviderRejected {
                status: 429,
                retryable: true,
                retry_after: None,
                context_overflow: false,
                ..
            }
        ),
        "unexpected response.failed rate limit error: {err_resp_rl:?}"
    );

    let (tx, _rx) = mpsc::channel(8);
    let err_resp_ovf = resp_provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(
                simple_user_plan(7, "resp overflow", None),
                ModelRequestOptions::new(),
            ),
            tx,
        )
        .await
        .expect_err("response.failed context overflow must fail");
    assert!(
        matches!(
            err_resp_ovf,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                retry_after: None,
                context_overflow: true,
                ..
            }
        ),
        "unexpected response.failed overflow error: {err_resp_ovf:?}"
    );
}

#[tokio::test]
async fn pre_response_connection_lost_retries_and_recovers_while_timed_out_fails_immediately() {
    let ok_response = HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
        body: br#"{"id":"chatcmpl-conn-recovered","choices":[{"index":0,"message":{"role":"assistant","content":"Recovered after connection reset"},"finish_reason":"stop"}]}"#.to_vec(),
        final_url: "https://api.x.ai/v1/chat/completions".to_owned(),
        redirect_count: 0,
    };

    // Pre-response `ConnectionLost` retries and recovers via `is_retryable_sdk_error`.
    let conn_broker = Arc::new(ScriptedOutcomeBroker::new(vec![
        Err(SdkError::connection_lost("connection reset by peer")),
        Ok(ok_response),
    ]));
    let cfg = XaiConfig::new(
        XaiRegion::Default,
        "grok-4",
        ProviderAccountAffinity::new("acct-conn-retry").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    )
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(3)
            .with_base_delay(Duration::from_millis(10)),
    );
    let provider = XaiProvider::new(cfg.clone(), Arc::clone(&conn_broker) as _)
        .expect("provider")
        .with_retry_sleep(|_| std::future::ready(()));

    let (tx, _rx) = mpsc::channel(8);
    let turn = provider
        .stream_turn_typed(simple_user_plan(1, "retry conn lost", None), tx)
        .await
        .expect("pre-response ConnectionLost must retry and succeed");
    assert_eq!(turn.response_id.as_deref(), Some("chatcmpl-conn-recovered"));
    assert_eq!(conn_broker.calls.load(Ordering::SeqCst), 2);

    // Pre-response `TimedOut` NEVER retries.
    let timeout_broker = Arc::new(ScriptedOutcomeBroker::new(vec![Err(SdkError::TimedOut(
        "request timed out".to_owned(),
    ))]));
    let timeout_provider = XaiProvider::new(cfg, Arc::clone(&timeout_broker) as _)
        .expect("timeout provider")
        .with_retry_sleep(|_| std::future::ready(()));
    let (tx, _rx) = mpsc::channel(8);
    let err = timeout_provider
        .stream_turn_typed(simple_user_plan(2, "never retry timeout", None), tx)
        .await
        .expect_err("TimedOut must fail immediately without retry");
    assert!(matches!(err, XaiError::Broker(SdkError::TimedOut(_))));
    assert_eq!(timeout_broker.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_retry_delay_of_a_broker_rejection_is_honored() {
    let throttled = || {
        Err(SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(Duration::from_secs(17)),
            context_overflow: false,
            message: "slow down".to_owned(),
        })
    };
    let broker = Arc::new(ScriptedOutcomeBroker::new(vec![throttled(), throttled()]));
    let config = XaiConfig::new(
        XaiRegion::Default,
        "grok-4",
        ProviderAccountAffinity::new("acct-throttled").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    )
    .with_retry_policy(RetryPolicy::default().with_max_attempts(2));
    let delays = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&delays);
    let provider = XaiProvider::new(config, broker)
        .expect("provider")
        .with_retry_sleep(move |delay| {
            recorded.lock().expect("lock").push(delay);
            std::future::ready(())
        });

    let (tx, _rx) = mpsc::channel(8);
    provider
        .stream_turn_typed(simple_user_plan(1, "wait", None), tx)
        .await
        .expect_err("both requests are refused");
    let delays = delays.lock().expect("lock");
    assert_eq!(delays.len(), 1);
    assert!(delays[0] >= Duration::from_secs(17), "{delays:?}");
}
