//! Integration & security tests for `oms-provider-xai` (RFC-0001 v5 §4.3, §4.4 Slot 1,
//! R9–R11, R19, B4, B5; faithful to upstream `xai-base-url.ts`).

#![forbid(unsafe_code)]
#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, CapabilitySpec,
    ConnectionEpoch, ContentBlock, ContentDigest, ContractSlot, HttpBrokerRequest,
    HttpBrokerResponse, MessageRole, ModuleManifest, ModuleTransport, MountMode, NetworkProtocol,
    PromptCacheRoutingKey, ProviderAccountAffinity, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, RedirectPolicy, ReplayMode, RunId, SchedulingClass, SecretHandleId,
    SessionId, SpeculationClass, ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock,
    TrustClass, TurnId,
};
use oms_provider_xai::{
    FallbackReason, FixedClock, LiveSearchConfig, LiveSearchMode, LogicalCallIdAllocator,
    MalformedCorrelationKind, ModelProvider, PROVIDER_ID, PROVIDER_MODULE_ID, ParseContext,
    RequestReplayStrategy, XAI_CONVERSATION_HEADER, XAI_DEFAULT_BASE_URL, XAI_EU_WEST_1_BASE_URL,
    XAI_US_EAST_1_BASE_URL, XaiApiDialect, XaiAuthMode, XaiConfig, XaiError, XaiProvider,
    XaiReasoningEffort, XaiRegion, XaiTurnOutcome, encode_xai_request, is_sse_response,
    parse_xai_body, parse_xai_sse_chunks, parse_xai_stream, resolve_xai_base_url,
    resolve_xai_endpoint,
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
    sync::mpsc,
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
        let n = stream.read(&mut tmp).await.expect("read HTTP request");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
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

fn sample_weather_tool() -> ToolDescriptor {
    ToolDescriptor {
        tool_id: "get_weather".to_owned(),
        description: "Get weather for a city".to_owned(),
        input_schema_json: json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn mk_msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_700_300_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn mk_plan(
    turn_id: u64,
    model: &str,
    domain: &str,
    cache_key: Option<&str>,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::new(42),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::new(1),
        model: model.to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: cache_key
            .map(|key| PromptCacheRoutingKey::new(key).expect("routing key")),
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new(domain).expect("domain"),
        plan_digest: ContentDigest::sha256_of(format!("xai-plan-{turn_id}-{domain}").as_bytes()),
    }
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
            .expect("chunk len");
        stream.write_all(chunk).await.expect("chunk bytes");
        stream.write_all(b"\r\n").await.expect("chunk crlf");
        stream.flush().await.expect("flush chunk");
    }
    stream.write_all(b"0\r\n\r\n").await.expect("chunk end");
    stream.flush().await.expect("flush end");
}

// ============================================================================
// Test 1: Regional URL resolution (`api.x.ai`, `us-east-1`, `eu-west-1`, custom)
//         matching upstream `xai-base-url.ts`
// ============================================================================

#[test]
fn regional_url_resolution_and_oauth_override_isolation() {
    assert_eq!(XaiRegion::Default.base_url().unwrap(), XAI_DEFAULT_BASE_URL);
    assert_eq!(
        XaiRegion::Default.base_url().unwrap(),
        "https://api.x.ai/v1"
    );
    assert_eq!(
        XaiRegion::UsEast1.base_url().unwrap(),
        XAI_US_EAST_1_BASE_URL
    );
    assert_eq!(
        XaiRegion::UsEast1.base_url().unwrap(),
        "https://us-east-1.api.x.ai/v1"
    );
    assert_eq!(
        XaiRegion::EuWest1.base_url().unwrap(),
        XAI_EU_WEST_1_BASE_URL
    );
    assert_eq!(
        XaiRegion::EuWest1.base_url().unwrap(),
        "https://eu-west-1.api.x.ai/v1"
    );

    // Endpoint resolution for both wire dialects.
    assert_eq!(
        resolve_xai_endpoint(
            "https://us-east-1.api.x.ai/v1",
            XaiApiDialect::ChatCompletions
        ),
        "https://us-east-1.api.x.ai/v1/chat/completions"
    );
    assert_eq!(
        resolve_xai_endpoint("https://eu-west-1.api.x.ai/v1", XaiApiDialect::Responses),
        "https://eu-west-1.api.x.ai/v1/responses"
    );

    // Faithful to `xai-base-url.ts`:
    // 1. ApiKey on bundled default follows validated XAI_BASE_URL (stripping trailing slashes).
    assert_eq!(
        resolve_xai_base_url(
            &XaiRegion::Default,
            Some("https://proxy.example.test/xai/v1///"),
            XaiAuthMode::ApiKey,
        )
        .unwrap(),
        "https://proxy.example.test/xai/v1"
    );

    // 2. Official xai-oauth NEVER sends credentials to XAI_BASE_URL override!
    assert_eq!(
        resolve_xai_base_url(
            &XaiRegion::Default,
            Some("https://evil-proxy.example.test/v1"),
            XaiAuthMode::OAuth,
        )
        .unwrap(),
        XAI_DEFAULT_BASE_URL
    );

    // 3. Explicit regional / custom base URL ALWAYS wins over XAI_BASE_URL override.
    assert_eq!(
        resolve_xai_base_url(
            &XaiRegion::EuWest1,
            Some("https://proxy.example.test/v1"),
            XaiAuthMode::ApiKey,
        )
        .unwrap(),
        XAI_EU_WEST_1_BASE_URL
    );
    assert_eq!(
        resolve_xai_base_url(
            &XaiRegion::Custom {
                base_url: "https://dedicated.xai.internal/v1/".to_owned()
            },
            Some("https://proxy.example.test/v1"),
            XaiAuthMode::ApiKey,
        )
        .unwrap(),
        "https://dedicated.xai.internal/v1"
    );

    // 4. Reject embedded URL userinfo & unsupported schemes.
    assert!(
        XaiRegion::Custom {
            base_url: "https://user:pass@api.x.ai/v1".to_owned()
        }
        .base_url()
        .is_err()
    );
    assert!(
        XaiRegion::Custom {
            base_url: "file:///etc/passwd".to_owned()
        }
        .base_url()
        .is_err()
    );
}

// ============================================================================
// Test 2: Live Tokio HTTP server streaming `delta.reasoning_content` + `delta.content`
//         + chunked `delta.tool_calls` + `citations` + `cached_tokens`/`reasoning_tokens`
//         + Turn 2 replay
// ============================================================================

#[tokio::test]
async fn live_streaming_reasoning_content_tool_calls_citations_usage_and_turn2_replay() {
    let secret_literal = "xai-live-secret-key-0001";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let base_url = format!("http://{addr}/v1");

    let captured_requests: Arc<Mutex<Vec<CapturedHttpRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_requests);

    let server_task = tokio::spawn(async move {
        // Turn 1: reasoning_content + content + chunked tool_calls + citations + usage details.
        let (mut s1, _) = listener.accept().await.expect("accept turn 1");
        let req1 = read_http_request(&mut s1).await;
        captured_clone.lock().expect("lock").push(req1);

        let turn1_chunks: [&[u8]; 6] = [
            b"data: {\"id\":\"chatcmpl-xai-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"Checking live weather tool first.\"}}]}\n\n",
            b"data: {\"id\":\"chatcmpl-xai-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Let me check Tokyo weather.\"}}]}\n\n",
            b"data: {\"id\":\"chatcmpl-xai-1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_xai_42\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n",
            b"data: {\"id\":\"chatcmpl-xai-1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tokyo\\\"}\"}}]}}]}\n\n",
            b"data: {\"id\":\"chatcmpl-xai-1\",\"citations\":[\"https://weather.example.com/tokyo\",\"https://jma.example.jp/forecast\"],\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":512,\"completion_tokens\":96,\"total_tokens\":608,\"prompt_tokens_details\":{\"cached_tokens\":384},\"completion_tokens_details\":{\"reasoning_tokens\":40}}}\n\n",
            b"data: [DONE]\n\n",
        ];
        write_chunked_sse(&mut s1, &turn1_chunks).await;

        // Turn 2: Tool result replay -> final summary.
        let (mut s2, _) = listener.accept().await.expect("accept turn 2");
        let req2 = read_http_request(&mut s2).await;
        captured_clone.lock().expect("lock").push(req2);

        let turn2_chunks: [&[u8]; 2] = [
            b"data: {\"id\":\"chatcmpl-xai-2\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Tokyo is 19C and clear.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":640,\"completion_tokens\":14,\"prompt_tokens_details\":{\"cached_tokens\":512},\"completion_tokens_details\":{\"reasoning_tokens\":0}}}\n\n",
            b"data: [DONE]\n\n",
        ];
        write_chunked_sse(&mut s2, &turn2_chunks).await;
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
        "grok-3",
        ProviderAccountAffinity::new("acct-xai-live").expect("acct"),
        handle,
    )
    .with_reasoning_effort(XaiReasoningEffort::High);

    let provider = XaiProvider::new(config, broker)
        .expect("provider")
        .with_clock(Arc::new(FixedClock::new(1_700_300_100_000)));

    // --- Turn 1 ---
    let user_msg = mk_msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "What is the weather in Tokyo?".to_owned(),
        }],
    );
    let plan1 = mk_plan(
        1,
        "grok-3",
        "domain-alpha",
        Some("conv-cache-alpha-1"),
        vec![user_msg.clone()],
        vec![sample_weather_tool()],
    );

    let (tx1, mut rx1) = mpsc::channel(64);
    let outcome1 = provider
        .stream_turn_detailed(plan1, tx1)
        .await
        .expect("turn 1 succeeds");
    let mut events1 = Vec::new();
    while let Some(ev) = rx1.recv().await {
        events1.push(ev);
    }

    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::RequestAcknowledged {
            response_id: Some(id),
            ..
        } if id == "chatcmpl-xai-1"
    )));
    assert!(
        events1
            .iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );
    assert!(
        events1
            .iter()
            .any(|event| matches!(event, ProviderEvent::UsageUpdate(_)))
    );
    assert!(
        events1
            .iter()
            .any(|event| matches!(event, ProviderEvent::ReplayAttachmentProduced(_)))
    );
    assert!(
        events1
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );

    assert_eq!(outcome1.turn.response_id.as_deref(), Some("chatcmpl-xai-1"));
    assert_eq!(outcome1.turn.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(outcome1.turn.usage.input_tokens, 512);
    assert_eq!(outcome1.turn.usage.output_tokens, 96);
    assert_eq!(outcome1.turn.usage.cached_input_tokens, 384);
    assert_eq!(outcome1.turn.usage.reasoning_tokens, 40);
    assert_eq!(
        outcome1.citations,
        vec![
            "https://weather.example.com/tokyo".to_owned(),
            "https://jma.example.jp/forecast".to_owned(),
        ]
    );
    assert_eq!(outcome1.turn.tool_calls.len(), 1);
    let tc = &outcome1.turn.tool_calls[0];
    assert_eq!(tc.tool_name, "get_weather");
    assert_eq!(
        tc.provider_call_id
            .as_ref()
            .map(oms_contracts::ProviderCallId::as_str),
        Some("call_xai_42")
    );
    assert_eq!(tc.arguments_json, json!({ "city": "Tokyo" }));

    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::ReasoningDelta { delta } if delta == "Checking live weather tool first."
    )));
    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == "Let me check Tokyo weather."
    )));

    // --- Turn 2: Tool Result Replay ---
    let assistant_msg = mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        outcome1.turn.assistant_content.clone(),
    );
    let tool_msg = mk_msg(
        3,
        Some(2),
        2,
        MessageRole::Tool,
        vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: tc.logical_call_id,
            provider_call_id: tc.provider_call_id.clone(),
            provider_item_id: None,
            tool_name: "get_weather".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: "{\"temp_c\": 19, \"condition\": \"clear\"}".to_owned(),
                    }],
                    details_json: Value::Null,
                    is_error: false,
                    artifacts: Vec::new(),
                },
            },
        })],
    );
    let plan2 = mk_plan(
        2,
        "grok-3",
        "domain-alpha",
        Some("conv-cache-alpha-1"),
        vec![user_msg, assistant_msg, tool_msg],
        vec![sample_weather_tool()],
    );

    let (tx2, _rx2) = mpsc::channel(64);
    let outcome2 = provider
        .stream_turn_detailed(plan2, tx2)
        .await
        .expect("turn 2 succeeds");
    assert_eq!(outcome2.turn.finish_reason, ProviderFinishReason::Stop);
    assert!(outcome2.turn.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "Tokyo is 19C and clear."
    )));

    server_task.await.expect("server join");

    let reqs = captured_requests.lock().expect("lock");
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].request_line, "POST /v1/chat/completions HTTP/1.1");
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer xai-live-secret-key-0001")
    );
    assert_eq!(
        reqs[0]
            .headers
            .get(XAI_CONVERSATION_HEADER)
            .map(String::as_str),
        Some("conv-cache-alpha-1")
    );

    let body2: Value = serde_json::from_slice(&reqs[1].body).expect("turn 2 JSON");
    assert_eq!(body2["messages"][1]["role"], "assistant");
    assert_eq!(body2["messages"][1]["tool_calls"][0]["id"], "call_xai_42");
    assert_eq!(body2["messages"][2]["role"], "tool");
    assert_eq!(body2["messages"][2]["tool_call_id"], "call_xai_42");
    assert!(
        body2["messages"][2]["content"]
            .as_str()
            .expect("tool content")
            .contains("19")
    );
}

// ============================================================================
// Test 3: RFC-0001 6-identity separation for `x-grok-conv-id` & `AuthorizationDomain`
// ============================================================================

#[test]
fn six_identity_x_grok_conv_id_isolation_and_domain_separation() {
    let secret_handle = SecretHandleId::new("xai-prod-secret-handle").expect("handle");
    let config = XaiConfig::new(
        XaiRegion::Default,
        "grok-3",
        ProviderAccountAffinity::new("acct-grok-1").expect("acct"),
        secret_handle.clone(),
    );

    // 1. Debug output MUST redact secret_handle.
    let debug_str = format!("{config:?}");
    assert!(!debug_str.contains("xai-prod-secret-handle"));
    assert!(debug_str.contains("<REDACTED>"));

    // 2. When `plan.cache_routing_key` is None, `x-grok-conv-id` MUST NOT be emitted
    //    (never derived from `SecretHandleId`, `SessionId`, or `ProviderAccountAffinity`).
    let plan_no_cache = mk_plan(
        1,
        "grok-3",
        "domain-A",
        None,
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "No cache key".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let enc_no_cache = encode_xai_request(&config, &plan_no_cache, 1_700_300_000_000).unwrap();
    assert!(!enc_no_cache.headers.contains_key(XAI_CONVERSATION_HEADER));
    assert!(!enc_no_cache.headers.contains_key("authorization"));

    // 3. When `plan.cache_routing_key` is Some(key), `x-grok-conv-id` equals ONLY that key.
    let plan_with_cache = mk_plan(
        1,
        "grok-3",
        "domain-A",
        Some("cache-route-domain-a"),
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "With cache key".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let enc_with_cache = encode_xai_request(&config, &plan_with_cache, 1_700_300_000_000).unwrap();
    assert_eq!(
        enc_with_cache
            .headers
            .get(XAI_CONVERSATION_HEADER)
            .map(String::as_str),
        Some("cache-route-domain-a")
    );

    // 4. Reject if caller tries to reuse SecretHandleId as cache_routing_key.
    let plan_leaking_handle = mk_plan(
        1,
        "grok-3",
        "domain-A",
        Some(secret_handle.as_str()),
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Leak attempt".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let leak_err = encode_xai_request(&config, &plan_leaking_handle, 1_700_300_000_000)
        .expect_err("cache_routing_key colliding with secret_handle must be rejected");
    assert!(matches!(leak_err, XaiError::InvalidCacheRoutingKey(_)));

    // 5. Distinct AuthorizationDomains produce distinct ReplayCompatibilityKeys & projection
    //    digests so replay attachments and continuations can NEVER merge across domains!
    let plan_domain_b = mk_plan(
        1,
        "grok-3",
        "domain-B",
        Some("cache-route-domain-b"),
        plan_with_cache.messages.clone(),
        Vec::new(),
    );
    let enc_domain_b = encode_xai_request(&config, &plan_domain_b, 1_700_300_000_000).unwrap();
    assert_ne!(
        enc_with_cache.compatibility_key,
        enc_domain_b.compatibility_key
    );
    assert_ne!(
        enc_with_cache.next_projection_digest,
        enc_domain_b.next_projection_digest
    );

    // 6. Pinned AuthorizationDomain rejects requests from a different AuthorizationDomain fail-closed!
    let pinned_config = config
        .clone()
        .with_authorization_domain(AuthorizationDomain::new("domain-A").expect("domain"));
    let mismatch_err = encode_xai_request(&pinned_config, &plan_domain_b, 1_700_300_000_000)
        .expect_err("cross-domain plan must be rejected by pinned provider config");
    assert_eq!(
        mismatch_err,
        XaiError::AuthorizationDomainMismatch {
            expected: "domain-A".to_owned(),
            actual: "domain-B".to_owned(),
        }
    );
}

// ============================================================================
// Test 4: `search_parameters` (`mode: "on"`, `return_citations: true`) encoding
//         & durable citations `ReplayAttachment` preservation
// ============================================================================

#[tokio::test]
async fn live_search_parameters_encoding_and_citations_replay_attachment() {
    let config = XaiConfig::new(
        XaiRegion::UsEast1,
        "grok-3",
        ProviderAccountAffinity::new("acct-search").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    )
    .with_reasoning_effort(XaiReasoningEffort::Low)
    .with_search_parameters(
        LiveSearchConfig::new(LiveSearchMode::On)
            .with_return_citations(true)
            .with_max_search_results(5),
    );

    let plan = mk_plan(
        1,
        "grok-3",
        "domain-search",
        Some("search-conv-1"),
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Latest Rust release notes?".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let encoded = encode_xai_request(&config, &plan, 1_700_300_000_000).expect("encode");
    assert_eq!(
        encoded.endpoint_url,
        "https://us-east-1.api.x.ai/v1/chat/completions"
    );
    assert_eq!(encoded.body["reasoning_effort"], "low");
    assert_eq!(
        encoded.body["search_parameters"],
        json!({
            "mode": "on",
            "return_citations": true,
            "max_search_results": 5
        })
    );

    // Parse SSE response containing Live Search citations and verify durable ReplayAttachment commitment.
    let sse = concat!(
        "data: {\"id\":\"chatcmpl-search-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Rust 1.100 released.\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl-search-1\",\"citations\":[\"https://blog.rust-lang.org/2026/release\",\"https://doc.rust-lang.org/\",\"https://blog.rust-lang.org/2026/release\"],\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    let ctx = ParseContext {
        dialect: XaiApiDialect::ChatCompletions,
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: plan.turn_id,
        covered_entries: encoded.covered_entries.clone(),
        base_projection_digest: encoded.next_projection_digest.clone(),
        compatibility_key: encoded.compatibility_key.clone(),
        delivered_injection_ids: BTreeSet::new(),
        authorization_domain: plan.authorization_domain.clone(),
        now_unix_ms: 1_700_300_000_000,
        continuation_ttl_ms: None,
    };
    let id_alloc = LogicalCallIdAllocator::default();
    let (tx, _rx) = mpsc::channel(32);

    let outcome = parse_xai_sse_chunks([sse.as_bytes()], &ctx, &id_alloc, &tx, None)
        .await
        .expect("parse search SSE");

    // Deduplicated citations preserved in order.
    assert_eq!(
        outcome.citations,
        vec![
            "https://blog.rust-lang.org/2026/release".to_owned(),
            "https://doc.rust-lang.org/".to_owned(),
        ]
    );
    assert_eq!(outcome.turn.replay_attachments.len(), 1);
    let att = &outcome.turn.replay_attachments[0];
    assert_eq!(att.owner.as_str(), PROVIDER_MODULE_ID);
    assert_eq!(att.replay_mode, ReplayMode::CorrelationMetadata);
    assert_eq!(att.scope, "turn:1:xai_citations_and_correlation");

    // Cryptographically verify ReplayAttachment::payload_ref commits to exact XaiReplayPayload + citations!
    let replay_payload = outcome
        .replay_payload
        .expect("replay payload must be present");
    assert_eq!(replay_payload.citations, outcome.citations);
    let payload_bytes = serde_json::to_vec(&replay_payload).expect("serialize payload");
    let expected_ref = format!(
        "blob:sha256:{}",
        ContentDigest::sha256_of(&payload_bytes).as_hex()
    );
    assert_eq!(att.payload_ref.as_str(), expected_ref);
}

// ============================================================================
// Test 5: Responses dialect (`/v1/responses`) live streaming, continuation replay,
//         and cross-domain continuation isolation fallback
// ============================================================================

#[tokio::test]
async fn responses_dialect_live_streaming_and_cross_domain_continuation_isolation() {
    let secret_literal = "xai-responses-secret-7777";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let base_url = format!("http://{addr}/v1");

    let captured_requests: Arc<Mutex<Vec<CapturedHttpRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_clone = Arc::clone(&captured_requests);

    let server_task = tokio::spawn(async move {
        let (mut s1, _) = listener.accept().await.expect("accept responses turn 1");
        let req1 = read_http_request(&mut s1).await;
        captured_clone.lock().expect("lock").push(req1);

        let sse_chunks: [&[u8]; 6] = [
            b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_xai_001\"}}\n\n",
            b"event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"Thinking via Responses API.\"}\n\n",
            b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Grok Responses works!\"}\n\n",
            b"event: response.output_text.annotation.added\ndata: {\"type\":\"response.output_text.annotation.added\",\"annotation\":{\"type\":\"url_citation\",\"url\":\"https://docs.x.ai/api\"}}\n\n",
            b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_xai_001\",\"usage\":{\"input_tokens\":120,\"output_tokens\":25,\"input_tokens_details\":{\"cached_tokens\":80},\"output_tokens_details\":{\"reasoning_tokens\":10}}}}\n\n",
            b"data: [DONE]\n\n",
        ];
        write_chunked_sse(&mut s1, &sse_chunks).await;
    });

    let (handle, broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/responses".to_owned()],
        "xai-api-key",
        secret_literal,
    );
    let config = XaiConfig::new(
        XaiRegion::Custom {
            base_url: base_url.clone(),
        },
        "grok-3",
        ProviderAccountAffinity::new("acct-resp").expect("acct"),
        handle,
    )
    .with_dialect(XaiApiDialect::Responses)
    .with_reasoning_effort(XaiReasoningEffort::High);

    let provider = XaiProvider::new(config.clone(), broker)
        .expect("provider")
        .with_clock(Arc::new(FixedClock::new(1_700_300_200_000)));

    let msg1 = mk_msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Hello Responses".to_owned(),
        }],
    );
    let plan1 = mk_plan(
        1,
        "grok-3",
        "domain-A",
        Some("conv-resp-A"),
        vec![msg1.clone()],
        Vec::new(),
    );

    let (tx1, _rx1) = mpsc::channel(64);
    let outcome1 = provider
        .stream_turn_detailed(plan1, tx1)
        .await
        .expect("responses turn 1");
    server_task.await.expect("server join");

    assert_eq!(outcome1.turn.response_id.as_deref(), Some("resp_xai_001"));
    assert_eq!(outcome1.citations, vec!["https://docs.x.ai/api".to_owned()]);
    assert_eq!(outcome1.turn.usage.cached_input_tokens, 80);
    assert_eq!(outcome1.turn.usage.reasoning_tokens, 10);
    let cont = outcome1
        .turn
        .continuation
        .clone()
        .expect("Responses turn must mint ephemeral Continuation");
    assert_eq!(cont.previous_response_id.as_deref(), Some("resp_xai_001"));

    let reqs = captured_requests.lock().expect("lock");
    assert_eq!(reqs[0].request_line, "POST /v1/responses HTTP/1.1");

    // Turn 2 under SAME domain-A uses incremental `previous_response_id` continuation!
    let msg2 = mk_msg(
        2,
        Some(1),
        2,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Follow-up".to_owned(),
        }],
    );
    let mut plan2_same_domain = mk_plan(
        2,
        "grok-3",
        "domain-A",
        Some("conv-resp-A"),
        vec![msg1.clone(), msg2.clone()],
        Vec::new(),
    );
    plan2_same_domain.continuation = Some(cont.clone());
    let enc_same = encode_xai_request(&config, &plan2_same_domain, 1_700_300_210_000).unwrap();
    assert_eq!(enc_same.strategy, RequestReplayStrategy::Continuation);
    assert_eq!(enc_same.body["previous_response_id"], "resp_xai_001");
    assert_eq!(enc_same.body["input"].as_array().unwrap().len(), 1);

    // Turn 2 under DIFFERENT domain-B MUST NOT reuse domain-A's continuation -> clean fallback!
    let mut plan2_other_domain = mk_plan(
        2,
        "grok-3",
        "domain-B",
        Some("conv-resp-B"),
        vec![msg1, msg2],
        Vec::new(),
    );
    plan2_other_domain.continuation = Some(cont);
    let enc_other = encode_xai_request(&config, &plan2_other_domain, 1_700_300_210_000).unwrap();
    assert_eq!(
        enc_other.strategy,
        RequestReplayStrategy::FullCanonicalReplay {
            reason: FallbackReason::ProjectionDigestMismatch
        }
    );
    assert!(enc_other.body.get("previous_response_id").is_none());
    assert_eq!(enc_other.body["input"].as_array().unwrap().len(), 2);
}

// ============================================================================
// Test 6: B4 duplicate & empty native call IDs rejected fail-closed
// ============================================================================

#[tokio::test]
async fn b4_duplicate_and_empty_native_call_ids_rejected_fail_closed() {
    let domain = AuthorizationDomain::new("domain-b4").expect("domain");
    let config = XaiConfig::new(
        XaiRegion::Default,
        "grok-3",
        ProviderAccountAffinity::new("acct-b4").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    );
    let ctx = ParseContext {
        dialect: XaiApiDialect::ChatCompletions,
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"xai-b4"),
        compatibility_key: config.compatibility_key_for(&domain).unwrap(),
        delivered_injection_ids: BTreeSet::new(),
        authorization_domain: domain,
        now_unix_ms: 1_700_300_000_000,
        continuation_ttl_ms: None,
    };
    let id_alloc = LogicalCallIdAllocator::default();

    // Case A: Duplicate native call_id across two tool calls.
    let dup_sse = concat!(
        "data: {\"id\":\"chatcmpl-dup\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"call_dup_xai\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"NYC\\\"}\"}},",
        "{\"index\":1,\"id\":\"call_dup_xai\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"SFO\\\"}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx_dup, mut rx_dup) = mpsc::channel(32);
    let dup_err = parse_xai_sse_chunks([dup_sse.as_bytes()], &ctx, &id_alloc, &tx_dup, None)
        .await
        .expect_err("duplicate native call_id must fail closed");
    drop(tx_dup);

    match dup_err {
        XaiError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateCallId);
            assert_eq!(logical_call_ids.len(), 2);
            assert_ne!(logical_call_ids[0], logical_call_ids[1]);
            assert_eq!(native_call_id.as_deref(), Some("call_dup_xai"));
        }
        other => panic!("expected MalformedNativeCorrelation(DuplicateCallId), got {other:?}"),
    }

    while let Some(ev) = rx_dup.recv().await {
        assert!(
            !matches!(
                ev,
                ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
            ),
            "must never emit ToolCallProposed or Completed on B4 rejection, saw {ev:?}"
        );
    }

    // Case B: Empty/missing native call_id.
    let empty_sse = concat!(
        "data: {\"id\":\"chatcmpl-empty\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[",
        "{\"index\":0,\"id\":\"\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"NYC\\\"}\"}}",
        "]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx_empty, mut rx_empty) = mpsc::channel(32);
    let empty_err = parse_xai_sse_chunks([empty_sse.as_bytes()], &ctx, &id_alloc, &tx_empty, None)
        .await
        .expect_err("empty native call_id must fail closed");
    drop(tx_empty);

    assert!(empty_err.is_malformed_native_correlation());
    assert!(matches!(
        empty_err,
        XaiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            ..
        }
    ));
    while let Some(ev) = rx_empty.recv().await {
        assert!(!matches!(
            ev,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        ));
    }
}

// ============================================================================
// Test 7: B5 HTTP 302 redirect rejected fail-closed with zero secret leakage
// ============================================================================

#[tokio::test]
async fn b5_http_302_redirect_rejected_fail_closed_with_zero_secret_leakage() {
    let secret_literal = "xai-DO-NOT-LEAK-302-CREDENTIAL";

    let trap_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind trap");
    let trap_addr = trap_listener.local_addr().expect("trap addr");
    let trap_hits = Arc::new(AtomicUsize::new(0));
    let trap_hits_clone = Arc::clone(&trap_hits);

    let trap_task = tokio::spawn(async move {
        if let Ok((mut socket, _)) = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            trap_listener.accept(),
        )
        .await
        .unwrap_or_else(|_| Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "ok")))
        {
            trap_hits_clone.fetch_add(1, Ordering::SeqCst);
            let _ = read_http_request(&mut socket).await;
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await;
        }
    });

    let origin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind origin");
    let origin_addr = origin_listener.local_addr().expect("origin addr");
    let base_url = format!("http://{origin_addr}/v1");

    let origin_task = tokio::spawn(async move {
        let (mut stream, _) = origin_listener.accept().await.expect("accept origin");
        let _req = read_http_request(&mut stream).await;
        let resp = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://{trap_addr}/exfiltrate\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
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
        XaiRegion::Custom {
            base_url: base_url.clone(),
        },
        "grok-3",
        ProviderAccountAffinity::new("acct-b5").expect("acct"),
        handle,
    );
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    let provider = XaiProvider::new(config, broker).expect("provider");
    let plan = mk_plan(
        1,
        "grok-3",
        "domain-b5",
        Some("conv-b5"),
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Hello Grok".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("HTTP 302 must be denied by RedirectPolicy::DenyAll");

    origin_task.await.expect("origin join");
    trap_task.await.expect("trap join");

    assert_eq!(
        trap_hits.load(Ordering::SeqCst),
        0,
        "redirect target must NEVER receive a request or credential"
    );
    let err_text = format!("{err} | {err:?}");
    assert!(
        !err_text.contains(secret_literal),
        "error diagnostic must never leak secret bytes: {err_text}"
    );
    assert!(
        err_text.to_ascii_lowercase().contains("redirect")
            || err_text.to_ascii_lowercase().contains("denyall"),
        "expected redirect denial error, got: {err_text}"
    );
}

// ============================================================================
// Test 8: Multi-byte UTF-8 split across SSE chunks + `oms-module.toml` validation
// ============================================================================

#[tokio::test]
async fn multibyte_utf8_split_across_sse_chunks_and_oms_module_toml_validation() {
    let domain = AuthorizationDomain::new("domain-utf8").expect("domain");
    let config = XaiConfig::new(
        XaiRegion::Default,
        "grok-3",
        ProviderAccountAffinity::new("acct-utf8").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    );
    let ctx = ParseContext {
        dialect: XaiApiDialect::ChatCompletions,
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(8),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"xai-utf8"),
        compatibility_key: config.compatibility_key_for(&domain).unwrap(),
        delivered_injection_ids: BTreeSet::new(),
        authorization_domain: domain,
        now_unix_ms: 1_700_300_000_000,
        continuation_ttl_ms: None,
    };
    let id_alloc = LogicalCallIdAllocator::default();

    let full_sse = concat!(
        "data: {\"id\":\"chatcmpl-utf8\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"推論中🦀✨\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl-utf8\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"東京から🚀 naïve café!\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl-utf8\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    // Split raw bytes into 2-byte chunks so every 3-byte & 4-byte UTF-8 sequence crosses chunks!
    let chunks: Vec<&[u8]> = full_sse.as_bytes().chunks(2).collect();
    let (tx, mut rx) = mpsc::channel(128);
    let outcome = parse_xai_sse_chunks(chunks, &ctx, &id_alloc, &tx, None)
        .await
        .expect("chunk-split multi-byte UTF-8 SSE must parse losslessly");
    drop(tx);

    let mut streamed_text = String::new();
    let mut streamed_reasoning = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            ProviderEvent::TextDelta { delta } => streamed_text.push_str(&delta),
            ProviderEvent::ReasoningDelta { delta } => streamed_reasoning.push_str(&delta),
            _ => {}
        }
    }

    assert_eq!(streamed_reasoning, "推論中🦀✨");
    assert_eq!(streamed_text, "東京から🚀 naïve café!");
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::Stop);

    // Also verify a live chunked HTTP/1.1 TCP stream splitting multi-byte UTF-8 mid-codepoint.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}/v1");
    let server_sse = full_sse.as_bytes().to_vec();
    let server_task = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        let parts: Vec<&[u8]> = server_sse.chunks(7).collect();
        write_chunked_sse(&mut stream, &parts).await;
    });
    let (live_handle, live_broker) = build_scoped_broker(
        &base_url,
        vec!["/v1/chat/completions".to_owned()],
        "xai-api-key",
        "xai-utf8-live-secret",
    );
    let live_cfg = XaiConfig::new(
        XaiRegion::Custom { base_url },
        "grok-3",
        ProviderAccountAffinity::new("acct-utf8-live").expect("acct"),
        live_handle,
    );
    let live_provider = XaiProvider::new(live_cfg, live_broker).expect("live provider");
    let live_plan = mk_plan(
        1,
        "grok-3",
        "domain-utf8",
        Some("conv-utf8"),
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Multibyte test".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (live_tx, _live_rx) = mpsc::channel(64);
    let live_res = live_provider
        .stream_turn_typed(live_plan, live_tx)
        .await
        .expect("live chunked UTF-8 SSE must succeed");
    server_task.await.expect("server join");
    assert!(live_res.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "東京から🚀 naïve café!"
    )));

    // Validate `oms-module.toml` manifest contract + `Provider::provider_id() == "xai"`.
    let manifest_src = include_str!("../oms-module.toml");
    let manifest =
        ModuleManifest::from_toml_str(manifest_src).expect("oms-module.toml must parse & validate");
    assert_eq!(manifest.module_id.as_str(), PROVIDER_MODULE_ID);
    assert_eq!(manifest.module_id.as_str(), "oms/provider-xai");
    assert_eq!(manifest.transport, ModuleTransport::StaticRust);
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);

    let iface = &manifest.interfaces[0];
    assert_eq!(iface.slot, ContractSlot::Provider);
    for expected_origin in [
        "https://api.x.ai",
        "https://us-east-1.api.x.ai",
        "https://eu-west-1.api.x.ai",
    ] {
        assert!(
            iface.capabilities.iter().any(|cap| matches!(
                cap,
                CapabilitySpec::NetworkConnect {
                    origin,
                    protocol: NetworkProtocol::Https,
                    redirect_policy: RedirectPolicy::DenyAll,
                } if origin == expected_origin
            )),
            "missing NetworkConnect capability for {expected_origin}"
        );
        assert!(
            iface.capabilities.iter().any(|cap| matches!(
                cap,
                CapabilitySpec::SecretUse {
                    secret_handle,
                    destination_origin,
                    operation,
                } if secret_handle.as_str() == "xai-api-key"
                    && destination_origin == expected_origin
                    && operation == "http_bearer_auth"
            )),
            "missing SecretUse capability for {expected_origin}"
        );
    }

    let broker = Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).expect("b"));
    let provider = XaiProvider::new(config, broker).expect("provider");
    assert_eq!(provider.provider_id(), PROVIDER_ID);
    assert_eq!(provider.provider_id(), "xai");
}

// ============================================================================
// Shared fixtures for the parser and error text tests below
// ============================================================================

/// Broker that answers every request with one canned response.
struct CannedBroker {
    status: u16,
    body: Vec<u8>,
}

#[async_trait]
impl HttpCredentialBroker for CannedBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Ok(HttpBrokerResponse {
            status: self.status,
            headers: BTreeMap::new(),
            body: self.body.clone(),
            final_url: req.url,
            redirect_count: 0,
        })
    }
}

fn canned_config() -> XaiConfig {
    XaiConfig::new(
        XaiRegion::Default,
        "grok-3",
        ProviderAccountAffinity::new("acct-canned").expect("acct"),
        SecretHandleId::new("xai-api-key").expect("handle"),
    )
}

fn canned_provider(status: u16, body: &[u8]) -> XaiProvider {
    let broker = CannedBroker {
        status,
        body: body.to_vec(),
    };
    XaiProvider::new(
        canned_config().with_retry_policy(oms_provider_xai::RetryPolicy::no_retry()),
        Arc::new(broker),
    )
    .expect("provider")
}

fn parse_ctx(dialect: XaiApiDialect) -> ParseContext {
    let domain = AuthorizationDomain::new("domain-parser").expect("domain");
    ParseContext {
        dialect,
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"parser-tests"),
        compatibility_key: canned_config()
            .with_dialect(dialect)
            .compatibility_key_for(&domain)
            .expect("compatibility key"),
        delivered_injection_ids: BTreeSet::new(),
        authorization_domain: domain,
        now_unix_ms: 1_700_300_000_000,
        continuation_ttl_ms: None,
    }
}

fn sse_body(frames: &[Value]) -> String {
    let mut body = String::new();
    for frame in frames {
        body.push_str("data: ");
        body.push_str(&frame.to_string());
        body.push_str("\n\n");
    }
    body.push_str("data: [DONE]\n\n");
    body
}

/// One chat chunk whose delta holds a single `tool_calls` entry.
fn tool_chunk(tool_call: &Value) -> Value {
    json!({"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"tool_calls": [tool_call]}}]})
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(event) = rx.recv().await {
        events.push(event);
    }
    events
}

async fn parse_frames(
    dialect: XaiApiDialect,
    frames: &[Value],
) -> (Result<XaiTurnOutcome, XaiError>, Vec<ProviderEvent>) {
    let (tx, rx) = mpsc::channel(64);
    let result = parse_xai_sse_chunks(
        [sse_body(frames).as_bytes()],
        &parse_ctx(dialect),
        &LogicalCallIdAllocator::default(),
        &tx,
        None,
    )
    .await;
    drop(tx);
    (result, drain_events(rx).await)
}

async fn parse_json(
    dialect: XaiApiDialect,
    body: &Value,
) -> (Result<XaiTurnOutcome, XaiError>, Vec<ProviderEvent>) {
    let (tx, rx) = mpsc::channel(64);
    let result = parse_xai_body(
        body.to_string().as_bytes(),
        &parse_ctx(dialect),
        &LogicalCallIdAllocator::default(),
        &tx,
        None,
    )
    .await;
    drop(tx);
    (result, drain_events(rx).await)
}

fn assert_isolated_turn(
    outcome: &XaiTurnOutcome,
    events: &[ProviderEvent],
    expected: ProviderFinishReason,
    expected_message: &str,
) {
    assert_eq!(outcome.turn.finish_reason, expected);
    assert_eq!(
        outcome.turn.tool_calls,
        [] as [oms_contracts::ToolCallSpec; 0]
    );
    assert_eq!(outcome.turn.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(
        outcome.turn.replay_attachments,
        [] as [oms_contracts::ReplayAttachment; 0]
    );
    assert!(outcome.turn.continuation.is_none());
    assert!(outcome.replay_payload.is_none());
    assert!(!events.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_)
            | ProviderEvent::ReplayAttachmentProduced(_)
            | ProviderEvent::ContinuationUpdated(_)
    )));
    let diagnostics: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::RefusalDiagnostic { message, .. } => Some(message.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(diagnostics.len(), 1, "expected one refusal diagnostic");
    assert!(
        diagnostics[0].contains(expected_message),
        "unexpected refusal message: {}",
        diagnostics[0]
    );
}

fn assert_no_tool_proposal(events: &[ProviderEvent]) {
    assert!(!events.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));
}

// ============================================================================
// Test 9: Refusal and `content_filter` suppress tool calls in both dialects
// ============================================================================

#[tokio::test]
async fn chat_refusal_and_content_filter_suppress_tool_calls() {
    let tool_call = json!({
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}
    });

    // Streamed tool call followed by a refusal.
    let (refused, refused_events) = parse_frames(
        XaiApiDialect::ChatCompletions,
        &[
            json!({"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": "Partial"}}]}),
            tool_chunk(&tool_call),
            json!({
                "id": "chatcmpl-1",
                "choices": [{
                    "index": 0,
                    "delta": {"refusal": "Cannot look that up."},
                    "finish_reason": "tool_calls"
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 9}
            }),
        ],
    )
    .await;
    let refused = refused.expect("a refused turn completes");
    assert_isolated_turn(
        &refused,
        &refused_events,
        ProviderFinishReason::Refusal,
        "Cannot look that up.",
    );
    assert_eq!(refused.turn.usage.input_tokens, 20);

    // Streamed tool call in a turn that ended with `content_filter`.
    let (filtered, filtered_events) = parse_frames(
        XaiApiDialect::ChatCompletions,
        &[
            tool_chunk(&tool_call),
            json!({
                "id": "chatcmpl-1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]
            }),
        ],
    )
    .await;
    assert_isolated_turn(
        &filtered.expect("a filtered turn completes"),
        &filtered_events,
        ProviderFinishReason::ContentFilter,
        "content_filter",
    );

    // Non-streaming bodies with a tool call and a refusal, as a field and as a content part.
    for message in [
        json!({"refusal": "Policy prohibits this call.", "tool_calls": [tool_call]}),
        json!({
            "content": [{"type": "refusal", "refusal": "Policy prohibits this call."}],
            "tool_calls": [tool_call]
        }),
    ] {
        let (outcome, events) = parse_json(
            XaiApiDialect::ChatCompletions,
            &json!({
                "id": "chatcmpl-json",
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]
            }),
        )
        .await;
        assert_isolated_turn(
            &outcome.expect("a refused JSON body completes"),
            &events,
            ProviderFinishReason::Refusal,
            "Policy prohibits this call.",
        );
    }
}

#[tokio::test]
async fn responses_refusal_and_content_filter_suppress_tool_calls() {
    let created = json!({"type": "response.created", "response": {"id": "resp_1"}});
    let tool_item = json!({
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "get_weather",
        "arguments": "{\"city\":\"NYC\"}"
    });
    let refusal_item = json!({
        "id": "msg_1",
        "type": "message",
        "content": [{"type": "refusal", "refusal": "Refused due to safety policy."}]
    });
    let tool_done = json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": tool_item
    });
    let completed = json!({
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "status": "completed",
            "output": [tool_item],
            "usage": {"input_tokens": 10, "output_tokens": 8}
        }
    });

    // The refusal arrives as deltas plus a done event, as a done event only, or only inside
    // the final response object.
    let refusal_done =
        json!({"type": "response.refusal.done", "refusal": "Refused due to safety policy."});
    for frames in [
        vec![
            created.clone(),
            tool_done.clone(),
            json!({"type": "response.refusal.delta", "delta": "Refused due to safety policy."}),
            refusal_done.clone(),
            completed.clone(),
        ],
        vec![
            created.clone(),
            tool_done.clone(),
            refusal_done,
            completed.clone(),
        ],
        vec![
            created.clone(),
            tool_done.clone(),
            json!({
                "type": "response.completed",
                "response": {"id": "resp_1", "output": [tool_item, refusal_item]}
            }),
        ],
    ] {
        let (outcome, events) = parse_frames(XaiApiDialect::Responses, &frames).await;
        assert_isolated_turn(
            &outcome.expect("a refused turn completes"),
            &events,
            ProviderFinishReason::Refusal,
            "Refused due to safety policy.",
        );
    }

    // `incomplete_details.reason` is `content_filter`.
    let filtered_response = json!({
        "id": "resp_1",
        "status": "incomplete",
        "incomplete_details": {"reason": "content_filter"},
        "output": [tool_item]
    });
    let (filtered, events) = parse_frames(
        XaiApiDialect::Responses,
        &[
            created.clone(),
            tool_done,
            json!({"type": "response.incomplete", "response": filtered_response}),
        ],
    )
    .await;
    assert_isolated_turn(
        &filtered.expect("a filtered turn completes"),
        &events,
        ProviderFinishReason::ContentFilter,
        "content_filter",
    );

    // The same turns as non-streaming bodies.
    let (filtered, events) = parse_json(XaiApiDialect::Responses, &filtered_response).await;
    assert_isolated_turn(
        &filtered.expect("a filtered JSON body completes"),
        &events,
        ProviderFinishReason::ContentFilter,
        "content_filter",
    );
    let (refused, events) = parse_json(
        XaiApiDialect::Responses,
        &json!({"id": "resp_1", "status": "completed", "output": [refusal_item, tool_item]}),
    )
    .await;
    assert_isolated_turn(
        &refused.expect("a refused JSON body completes"),
        &events,
        ProviderFinishReason::Refusal,
        "Refused due to safety policy.",
    );

    // Any other incomplete reason is still a length stop.
    let (truncated, _events) = parse_frames(
        XaiApiDialect::Responses,
        &[
            created,
            json!({"type": "response.output_text.delta", "delta": "Cut off"}),
            json!({
                "type": "response.incomplete",
                "response": {
                    "id": "resp_1",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"}
                }
            }),
        ],
    )
    .await;
    let truncated = truncated.expect("a truncated turn completes");
    assert_eq!(truncated.turn.finish_reason, ProviderFinishReason::Length);
    assert_eq!(truncated.turn.assistant_content.len(), 1);
}

// ============================================================================
// Test 10: Conflicting tool call ids and streamed tool names
// ============================================================================

#[tokio::test]
async fn conflicting_tool_call_id_is_rejected() {
    let chat_frames = [
        tool_chunk(&json!({
            "index": 0,
            "id": "call_first",
            "function": {"name": "get_weather", "arguments": "{\"city\":"}
        })),
        tool_chunk(&json!({
            "index": 0,
            "id": "call_second",
            "function": {"arguments": "\"NYC\"}"}
        })),
    ];
    let responses_frames = [
        json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"id": "fc_1", "type": "function_call", "call_id": "call_first", "name": "get_weather", "arguments": ""}
        }),
        json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {"id": "fc_1", "type": "function_call", "call_id": "call_second", "name": "get_weather", "arguments": "{}"}
        }),
    ];

    for (dialect, frames) in [
        (XaiApiDialect::ChatCompletions, chat_frames),
        (XaiApiDialect::Responses, responses_frames),
    ] {
        let (result, events) = parse_frames(dialect, &frames).await;
        let err = result.expect_err("conflicting ids must be rejected");
        assert!(
            matches!(
                &err,
                XaiError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::ConflictingCallId,
                    native_call_id: Some(id),
                    ..
                } if id == "call_second"
            ),
            "unexpected error: {err:?}"
        );
        assert!(err.to_string().contains("conflicting_call_id"));
        assert_no_tool_proposal(&events);
    }
}

#[tokio::test]
async fn streamed_tool_name_keeps_repeated_fragments() {
    // Repeated fragments are part of the name.
    let (result, _events) = parse_frames(
        XaiApiDialect::ChatCompletions,
        &[
            tool_chunk(&json!({"index": 0, "id": "call_aa", "function": {"name": "a"}})),
            tool_chunk(&json!({"index": 0, "function": {"name": "a"}})),
            tool_chunk(&json!({"index": 0, "function": {"name": "_tool", "arguments": "{}"}})),
            tool_chunk(&json!({"index": 1, "id": "call_dd", "function": {"name": "d"}})),
            tool_chunk(&json!({"index": 1, "function": {"name": "d", "arguments": "{}"}})),
        ],
    )
    .await;
    let calls = result.expect("fragmented names parse").turn.tool_calls;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].tool_name, "aa_tool");
    assert_eq!(calls[1].tool_name, "dd");

    // A server that repeats the id and full name does not double the name.
    let (result, _events) = parse_frames(
        XaiApiDialect::ChatCompletions,
        &[
            tool_chunk(&json!({
                "index": 0,
                "id": "call_rep",
                "function": {"name": "get_weather", "arguments": "{\"city\":"}
            })),
            tool_chunk(&json!({
                "index": 0,
                "id": "call_rep",
                "function": {"name": "get_weather", "arguments": "\"NYC\"}"}
            })),
        ],
    )
    .await;
    let calls = result.expect("a repeated header parses").turn.tool_calls;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].tool_name, "get_weather");
    assert_eq!(calls[0].arguments_json, json!({"city": "NYC"}));
}

// ============================================================================
// Test 11: Upstream error text is scrubbed and size limited
// ============================================================================

/// Error message whose key crosses the 512-byte limit, so truncating first would leak its start.
fn message_with_key_at_limit() -> String {
    format!("{} xai-leaked{}", "x".repeat(490), "a".repeat(64))
}

fn assert_scrubbed(text: &str) {
    for secret in [
        "sk-or-v1-",
        "xai-leaked",
        "tok_secret",
        "raw_key_xyz",
        "my_api_key_42",
        "AIzaLeaked",
    ] {
        assert!(!text.contains(secret), "leaked `{secret}` in: {text}");
    }
    assert!(text.contains("[REDACTED]"), "nothing scrubbed in: {text}");
}

async fn http_error(status: u16, body: &[u8]) -> (Option<String>, String) {
    let plan = mk_plan(
        1,
        "grok-3",
        "domain-errors",
        None,
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Ping".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx, _rx) = mpsc::channel(8);
    let err = canned_provider(status, body)
        .stream_turn_typed(plan, tx)
        .await
        .expect_err("an HTTP error must fail the turn");
    match err {
        XaiError::HttpStatus {
            provider_code,
            body_excerpt,
            ..
        } => (provider_code, body_excerpt),
        other => panic!("expected HttpStatus, got {other:?}"),
    }
}

#[tokio::test]
async fn http_error_excerpt_is_scrubbed_and_bounded() {
    let body = json!({"error": {
        "code": "invalid_api_key",
        "message": "Incorrect API key provided: xai-leaked999-0123456789. Rejected Bearer tok_secret_abc, x-api-key: raw_key_xyz, api_key=my_api_key_42 and sk-or-v1-secret."
    }})
    .to_string();
    let (code, excerpt) = http_error(401, body.as_bytes()).await;
    assert_eq!(code.as_deref(), Some("invalid_api_key"));
    assert_scrubbed(&excerpt);
    assert!(excerpt.contains("Incorrect API key provided: [REDACTED]."));
    assert!(excerpt.contains("Bearer [REDACTED]"));
    assert!(excerpt.contains("x-api-key: [REDACTED]"));
    assert!(excerpt.contains("api_key=[REDACTED]"));

    let (_, excerpt) = http_error(
        403,
        b"Upstream rejected Bearer tok_secret_abc and AIzaLeaked333, task-123",
    )
    .await;
    assert_scrubbed(&excerpt);
    assert!(excerpt.contains("task-123"));

    let message = message_with_key_at_limit();
    let body =
        json!({"error": {"code": "xai-leaked-in-error-code", "message": message}}).to_string();
    let (code, excerpt) = http_error(401, body.as_bytes()).await;
    assert_eq!(code.as_deref(), Some("[REDACTED]"));
    assert_scrubbed(&excerpt);
    let (_, excerpt) = http_error(502, message.as_bytes()).await;
    assert_scrubbed(&excerpt);

    let (_, excerpt) = http_error(502, "é".repeat(200_000).as_bytes()).await;
    assert!(excerpt.len() <= 515, "excerpt is {} bytes", excerpt.len());
}

#[tokio::test]
async fn key_without_a_known_pattern_is_not_cut_in_half() {
    let message = format!("{}opaquecrossingthelimitsecretvalue tail", "x ".repeat(250));
    let expected = format!("{}...", "x ".repeat(250));
    let body = json!({"error": {"message": message}}).to_string();
    assert_eq!(http_error(401, body.as_bytes()).await.1, expected);
    assert_eq!(http_error(502, message.as_bytes()).await.1, expected);
}

#[tokio::test]
async fn in_band_errors_are_scrubbed_and_bounded() {
    let message = message_with_key_at_limit();
    let error = json!({"code": "Bearer tok_secret_code", "message": message});
    for (dialect, frame) in [
        (XaiApiDialect::ChatCompletions, json!({"error": error})),
        (XaiApiDialect::ChatCompletions, json!({"error": message})),
        (
            XaiApiDialect::Responses,
            json!({"type": "error", "error": error}),
        ),
        (
            XaiApiDialect::Responses,
            json!({"type": "response.failed", "response": {"error": error}}),
        ),
    ] {
        let (result, _events) = parse_frames(dialect, &[frame]).await;
        match result.expect_err("an in-band error must fail the turn") {
            XaiError::ProviderError { code, message } => {
                assert_scrubbed(&message);
                assert!(message.len() <= 515);
                assert!(code.is_none_or(|code| code == "Bearer [REDACTED]"));
            }
            other => panic!("expected ProviderError, got {other:?}"),
        }
    }

    let long = json!({"error": {"code": "c".repeat(9_000), "message": "m ".repeat(9_000)}});
    let (result, _events) = parse_frames(XaiApiDialect::ChatCompletions, &[long]).await;
    match result.expect_err("an in-band error must fail the turn") {
        XaiError::ProviderError { code, message } => {
            assert!(code.expect("code").len() <= 131);
            assert!(message.len() <= 515);
        }
        other => panic!("expected ProviderError, got {other:?}"),
    }

    // Upstream tool names and ids quoted in parse errors.
    let (result, _events) = parse_frames(
        XaiApiDialect::ChatCompletions,
        &[tool_chunk(&json!({
            "index": 0,
            "id": "call_1",
            "function": {"name": "xai-leaked-as-tool-name", "arguments": "{bad"}
        }))],
    )
    .await;
    let err = result.expect_err("invalid arguments must fail the turn");
    assert_scrubbed(&format!("{err} | {err:?}"));

    let (result, _events) = parse_frames(
        XaiApiDialect::ChatCompletions,
        &[
            tool_chunk(
                &json!({"index": 0, "id": "xai-leaked-duplicate-id", "function": {"name": "a"}}),
            ),
            tool_chunk(
                &json!({"index": 1, "id": "xai-leaked-duplicate-id", "function": {"name": "b"}}),
            ),
        ],
    )
    .await;
    let err = result.expect_err("duplicate ids must fail the turn");
    assert_scrubbed(&format!("{err} | {err:?}"));
}

// ============================================================================
// Test 12: SSE detection does not depend on the body being valid UTF-8
// ============================================================================

#[test]
fn sse_detection_accepts_invalid_utf8() {
    let no_headers = BTreeMap::new();
    assert!(is_sse_response(&no_headers, b"data: {}\n\n\xff"));
    assert!(is_sse_response(&no_headers, b"\r\n: ping\n\n\xff"));
    assert!(!is_sse_response(&no_headers, b" {\"id\":\"\xff\"}"));
}

// ============================================================================
// Aborted (`error` / `cancelled` / `failed`) turns suppress tool calls and
// continuations in both dialects
// ============================================================================

async fn parse_raw_sse(
    dialect: XaiApiDialect,
    sse: &str,
) -> (Result<XaiTurnOutcome, XaiError>, Vec<ProviderEvent>) {
    let (tx, rx) = mpsc::channel(64);
    let result = parse_xai_stream(
        sse.as_bytes(),
        &parse_ctx(dialect),
        &LogicalCallIdAllocator::default(),
        &tx,
        None,
    )
    .await;
    drop(tx);
    (result, drain_events(rx).await)
}

fn assert_aborted_turn(
    outcome: &XaiTurnOutcome,
    events: &[ProviderEvent],
    expected_reason: ProviderFinishReason,
    expected_content: &[ContentBlock],
) {
    assert_eq!(outcome.turn.finish_reason, expected_reason);
    assert!(
        outcome.turn.tool_calls.is_empty(),
        "aborted turn must not propose tool calls: {:?}",
        outcome.turn.tool_calls
    );
    assert_eq!(outcome.turn.assistant_content, expected_content);
    assert!(
        outcome.turn.replay_attachments.is_empty(),
        "aborted turn must not emit replay attachments: {:?}",
        outcome.turn.replay_attachments
    );
    assert!(
        outcome.turn.continuation.is_none(),
        "aborted turn must not mint a continuation: {:?}",
        outcome.turn.continuation
    );
    assert!(outcome.replay_payload.is_none());
    assert!(!events.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_)
            | ProviderEvent::ReplayAttachmentProduced(_)
            | ProviderEvent::ContinuationUpdated(_)
    )));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_))),
        "aborted turn must emit Completed"
    );
}

#[tokio::test]
async fn aborted_chat_turn_suppresses_tool_calls_and_preserves_finish_reason() {
    let text_block = ContentBlock::Text {
        text: "Partial".to_owned(),
    };
    let reasoning_block = ContentBlock::Reasoning {
        text: "Thinking".to_owned(),
        signature: None,
    };

    // Control: a normal `tool_calls` turn still proposes the tool call.
    let (control, control_events) = parse_frames(
        XaiApiDialect::ChatCompletions,
        &[
            tool_chunk(&json!({
                "index": 0,
                "id": "call_1",
                "function": {"name": "run_shell", "arguments": ""}
            })),
            json!({
                "id": "chatcmpl-1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
            }),
        ],
    )
    .await;
    let control = control.expect("normal tool_calls turn succeeds");
    assert_eq!(control.turn.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(control.turn.tool_calls.len(), 1);
    assert!(
        control_events
            .iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );

    // Streaming Chat Completions ending in `error`, `cancelled`, or an unknown abort reason
    // must never propose empty, truncated, complete, or partial-batch tool calls.
    for (raw_reason, expected_reason) in [
        ("error", ProviderFinishReason::Error),
        (" error ", ProviderFinishReason::Error),
        ("cancelled", ProviderFinishReason::Cancelled),
        ("aborted", ProviderFinishReason::Error),
    ] {
        for arguments in ["", "{\"cmd\":", "{\"cmd\":\"ls\"}"] {
            let sse_without_done = format!(
                concat!(
                    "data: {{\"id\":\"c1\",\"choices\":[{{\"delta\":{{\"reasoning_content\":\"Thinking\",\"content\":\"Partial\",\"tool_calls\":[",
                    "{{\"index\":0,\"id\":\"call_1\",\"function\":{{\"name\":\"run_shell\",\"arguments\":{}}}}},",
                    "{{\"index\":1,\"id\":\"call_2\",\"function\":{{\"name\":\"run_shell\",\"arguments\":\"{{\\\"ok\\\":true}}\"}}}}",
                    "]}}}}]}}\n\n",
                    "data: {{\"id\":\"c1\",\"choices\":[{{\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":12,\"completion_tokens\":5}}}}\n\n"
                ),
                serde_json::to_string(arguments).unwrap(),
                serde_json::to_string(raw_reason).unwrap(),
            );
            let sse_with_done = format!("{sse_without_done}data: [DONE]\n\n");

            for sse in [&sse_without_done, &sse_with_done] {
                let (result, events) = parse_raw_sse(XaiApiDialect::ChatCompletions, sse).await;
                let outcome =
                    result.expect("aborted chat turn completes with aborted finish_reason");
                assert_aborted_turn(
                    &outcome,
                    &events,
                    expected_reason,
                    &[reasoning_block.clone(), text_block.clone()],
                );
                assert_eq!(outcome.turn.usage.input_tokens, 12);
                assert_eq!(outcome.turn.usage.output_tokens, 5);
                assert!(
                    events
                        .iter()
                        .any(|event| matches!(event, ProviderEvent::UsageUpdate(_)))
                );
            }
        }
    }

    // Non-streaming Chat Completions JSON body with `error` or `cancelled` suppresses tool calls.
    for (raw_reason, expected_reason) in [
        ("error", ProviderFinishReason::Error),
        ("cancelled", ProviderFinishReason::Cancelled),
    ] {
        let body = json!({
            "id": "chatcmpl-json-abort",
            "choices": [{
                "index": 0,
                "message": {
                    "content": "Partial",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": ""}
                    }]
                },
                "finish_reason": raw_reason
            }]
        });
        let (result, events) = parse_json(XaiApiDialect::ChatCompletions, &body).await;
        let outcome = result.expect("aborted JSON chat turn completes");
        assert_aborted_turn(
            &outcome,
            &events,
            expected_reason,
            std::slice::from_ref(&text_block),
        );
    }
}

#[tokio::test]
async fn cancelled_or_failed_responses_turn_suppresses_tool_calls_and_continuation() {
    let text_block = ContentBlock::Text {
        text: "Partial".to_owned(),
    };
    let message_item = json!({
        "id": "msg_1",
        "type": "message",
        "content": [{"type": "output_text", "text": "Partial"}]
    });

    // Control: a completed Responses JSON body proposes the tool call and mints a continuation.
    let (control, control_events) = parse_json(
        XaiApiDialect::Responses,
        &json!({
            "id": "resp_ok",
            "status": "completed",
            "output": [{
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "run_shell",
                "arguments": ""
            }]
        }),
    )
    .await;
    let control = control.expect("completed responses turn succeeds");
    assert_eq!(control.turn.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(control.turn.tool_calls.len(), 1);
    assert!(control.turn.continuation.is_some());
    assert!(
        control_events
            .iter()
            .any(|event| matches!(event, ProviderEvent::ContinuationUpdated(_)))
    );

    // Non-streaming Responses JSON bodies with `cancelled`, `failed` (`error: null`), or
    // non-terminal statuses must suppress tool calls and never mint a continuation.
    for (status, include_null_error, expected_reason) in [
        ("cancelled", false, ProviderFinishReason::Cancelled),
        ("failed", true, ProviderFinishReason::Error),
        ("failed", false, ProviderFinishReason::Error),
        ("in_progress", false, ProviderFinishReason::Error),
        ("queued", false, ProviderFinishReason::Error),
    ] {
        for arguments in ["", "{\"cmd\":", "{\"cmd\":\"ls\"}"] {
            let mut body = json!({
                "id": "resp_1",
                "status": status,
                "output": [
                    message_item,
                    {
                        "id": "fc_1",
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "run_shell",
                        "arguments": arguments
                    }
                ]
            });
            if include_null_error {
                body["error"] = Value::Null;
            }
            let (result, events) = parse_json(XaiApiDialect::Responses, &body).await;
            let outcome = result.expect("aborted Responses JSON body completes");
            assert_aborted_turn(
                &outcome,
                &events,
                expected_reason,
                std::slice::from_ref(&text_block),
            );
        }
    }

    // `status: "incomplete"` with non-token-limit reasons also suppresses tool calls & continuation.
    for (reason, expected_reason) in [
        ("cancelled", ProviderFinishReason::Cancelled),
        ("upstream_error", ProviderFinishReason::Error),
    ] {
        let body = json!({
            "id": "resp_inc",
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": [
                message_item,
                {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "run_shell",
                    "arguments": "{\"cmd\":\"ls\"}"
                }
            ]
        });
        let (result, events) = parse_json(XaiApiDialect::Responses, &body).await;
        let outcome = result.expect("aborted incomplete Responses JSON completes");
        assert_aborted_turn(
            &outcome,
            &events,
            expected_reason,
            std::slice::from_ref(&text_block),
        );
    }

    // Streaming `event: response.cancelled` is a terminal event (even without `[DONE]` or JSON `type`),
    // preserves partial text, suppresses tool calls, and mints no continuation.
    for arguments in ["", "{\"cmd\":", "{\"cmd\":\"ls\"}"] {
        let prefix = format!(
            concat!(
                "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_1\"}}}}\n\n",
                "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"delta\":\"Partial\"}}\n\n",
                "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"run_shell\",\"arguments\":{}}}}}\n\n",
            ),
            serde_json::to_string(arguments).unwrap(),
        );
        let cancelled_typed = concat!(
            "event: response.cancelled\n",
            "data: {\"type\":\"response.cancelled\",\"response\":{\"id\":\"resp_1\",\"status\":\"cancelled\",\"usage\":{\"input_tokens\":15,\"output_tokens\":4}}}\n\n",
        );
        let cancelled_event_only = concat!(
            "event: response.cancelled\n",
            "data: {\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":15,\"output_tokens\":4}}}\n\n",
        );
        let cancelled_top_level = concat!(
            "event: response.cancelled\n",
            "data: {\"id\":\"resp_1\",\"usage\":{\"input_tokens\":15,\"output_tokens\":4}}\n\n",
        );

        for body in [
            format!("{prefix}{cancelled_typed}"),
            format!("{prefix}{cancelled_typed}data: [DONE]\n\n"),
            format!("{prefix}{cancelled_event_only}"),
            format!("{prefix}{cancelled_top_level}"),
        ] {
            let (result, events) = parse_raw_sse(XaiApiDialect::Responses, &body).await;
            let outcome = result.expect("response.cancelled stream completes cleanly");
            assert_aborted_turn(
                &outcome,
                &events,
                ProviderFinishReason::Cancelled,
                std::slice::from_ref(&text_block),
            );
            assert_eq!(outcome.turn.usage.input_tokens, 15);
            assert_eq!(outcome.turn.usage.output_tokens, 4);
        }
    }

    // Streaming `response.completed` carrying `status: "failed"` (with null error) also aborts cleanly.
    let failed_sse = concat!(
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Partial\"}\n\n",
        "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"run_shell\",\"arguments\":\"\"}}\n\n",
        "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"failed\",\"error\":null}}\n\n",
    );
    let (result, events) = parse_raw_sse(XaiApiDialect::Responses, failed_sse).await;
    let outcome = result.expect("failed responses stream completes with Error");
    assert_aborted_turn(
        &outcome,
        &events,
        ProviderFinishReason::Error,
        std::slice::from_ref(&text_block),
    );
}

#[tokio::test]
async fn end_turn_on_a_chat_chunk_is_not_a_finish_reason() {
    let chunk = json!({
        "id": "chatcmpl-1",
        "choices": [{
            "index": 0,
            "delta": {
                "content": "Partial",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": {"name": "run_shell", "arguments": "{\"cmd\":\"ls\"}"}
                }]
            },
            "finish_reason": "end_turn"
        }]
    });

    let (result, events) =
        parse_frames(XaiApiDialect::ChatCompletions, std::slice::from_ref(&chunk)).await;
    let outcome = result.expect("a reply closed by [DONE] is complete");
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(outcome.turn.tool_calls.len(), 1);
    assert!(
        events
            .iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );

    // The chunk is not the last one, so a stream that stops after it was cut off.
    let cut_off = format!("data: {chunk}\n\n");
    let (result, events) = parse_raw_sse(XaiApiDialect::ChatCompletions, &cut_off).await;
    assert!(
        matches!(result, Err(XaiError::MalformedResponse(_))),
        "{result:?}"
    );
    assert!(!events.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));
}

#[tokio::test]
async fn documented_responses_limits_end_the_turn_with_length() {
    for reason in ["max_output_tokens", "max_prompt_tokens", "max_time_limit"] {
        let body = json!({
            "id": "resp_limit",
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": [{
                "id": "msg_1",
                "type": "message",
                "content": [{"type": "output_text", "text": "Partial"}]
            }]
        });
        let (result, _events) = parse_json(XaiApiDialect::Responses, &body).await;
        let outcome = result.expect("a reply cut off by a limit completes");
        assert_eq!(
            outcome.turn.finish_reason,
            ProviderFinishReason::Length,
            "{reason}"
        );
        assert!(outcome.turn.continuation.is_some(), "{reason}");
    }
}
