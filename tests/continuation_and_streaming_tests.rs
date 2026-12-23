//! Continuations, memory placement and streaming of `oms-provider-xai` (RFC-0001 §4.4 Slots 1 and 2).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage,
    ContentBlock, ContentDigest, Continuation, DeliveryState, ExecutionContextScope,
    ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, InjectionReceipt, LogicalCallId,
    MessageRole, PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderRequestPlan, RunId, SecretHandleId, SessionId, ToolCallSpec, ToolOutcome, ToolOutput,
    ToolResultBlock, TurnId,
};
use oms_provider_support::{InMemoryReplayPayloadStore, ReplayPayloadStore};
use oms_provider_xai::{
    EncodeOptions, FallbackReason, FixedClock, RequestReplayStrategy, XaiApiDialect, XaiConfig,
    XaiError, XaiProvider, XaiRegion, encode_xai_request_with_options, model_family,
};
use oms_sdk::{
    HttpBrokerStreamResponse, HttpCredentialBroker, InMemoryContributionResolver, SdkError,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

type Chunks = mpsc::Receiver<Result<Vec<u8>, SdkError>>;

/// Broker that answers the requests in order and keeps their bodies.
#[derive(Default)]
struct ScriptedBroker {
    responses: Mutex<VecDeque<(u16, Chunks)>>,
    bodies: Mutex<Vec<Value>>,
}

impl ScriptedBroker {
    fn respond(&self, status: u16, chunks: &[&[u8]]) {
        let (sender, receiver) = mpsc::channel(chunks.len().max(1));
        for chunk in chunks {
            sender.try_send(Ok(chunk.to_vec())).unwrap();
        }
        self.respond_live(status, receiver);
    }

    fn respond_live(&self, status: u16, chunks: Chunks) {
        self.responses.lock().unwrap().push_back((status, chunks));
    }

    fn bodies(&self) -> Vec<Value> {
        self.bodies.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for ScriptedBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("the reply must be streamed".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.bodies
            .lock()
            .unwrap()
            .push(serde_json::from_slice(&req.body).unwrap());
        let (status, chunks) = self.responses.lock().unwrap().pop_front().unwrap();
        Ok(HttpBrokerStreamResponse {
            status,
            headers: BTreeMap::new(),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

fn message(entry_id: u64, role: MessageRole, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|parent| *parent > 0),
        turn_id: TurnId::new(entry_id),
        role,
        content,
        created_at_unix_ms: 1,
        injection_receipts: Vec::new(),
    }
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

fn plan(turn_id: u64, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::new(1),
        model: String::new(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

fn receipt(id: &str, placement: PromptRegion, state: DeliveryState) -> InjectionReceipt {
    InjectionReceipt {
        injection_id: id.to_owned(),
        module_digest: ArtifactDigest::sha256_of(b"module"),
        config_digest: ContentDigest::sha256_of(b"config"),
        renderer_version: semver::Version::new(1, 0, 0),
        placement,
        ordering_key: id.to_owned(),
        rendered_content_ref: BlobRef::new(format!("blob:{id}")).unwrap(),
        rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
        visibility_scope: ExecutionContextScope::UserGlobal,
        delivery_state: state,
        delivered_at_unix_ms: None,
    }
}

/// Resolver whose text for each receipt is the ID of the receipt.
fn resolver(receipts: &[InjectionReceipt]) -> Arc<InMemoryContributionResolver> {
    let mut resolver = InMemoryContributionResolver::new();
    for receipt in receipts {
        resolver.insert(
            receipt.rendered_content_ref.clone(),
            receipt.injection_id.as_str(),
        );
    }
    Arc::new(resolver)
}

/// One receipt per region, from the last region to the first.
fn receipts_of_every_region() -> Vec<InjectionReceipt> {
    [
        ("compaction", PromptRegion::CompactionEpoch),
        ("tail", PromptRegion::VolatileTail),
        ("recall", PromptRegion::TurnLocalRecall),
        ("history", PromptRegion::HistoricalExchanges),
        ("memory", PromptRegion::SessionStartMemory),
        ("tools", PromptRegion::ToolDefs),
        ("rules", PromptRegion::SystemInstructions),
    ]
    .into_iter()
    .map(|(id, region)| receipt(id, region, DeliveryState::Frozen))
    .collect()
}

/// Take the events that arrived. The time of the acknowledgement is set to 0, because it differs
/// between runs.
fn drain(receiver: &mut mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    std::iter::from_fn(|| receiver.try_recv().ok())
        .map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => {
                ProviderEvent::RequestAcknowledged {
                    response_id,
                    acknowledged_at_unix_ms: 0,
                }
            }
            event => event,
        })
        .collect()
}

fn tool_call(number: u64, native_id: Option<&str>) -> ContentBlock {
    ContentBlock::ToolCall(ToolCallSpec {
        logical_call_id: LogicalCallId::new(number),
        provider_call_id: native_id.map(|id| ProviderCallId::new(id).unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: format!("tool_{number}"),
        arguments_json: json!({}),
    })
}

fn tool_result(number: u64, native_id: Option<&str>) -> ContentBlock {
    ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: LogicalCallId::new(number),
        provider_call_id: native_id.map(|id| ProviderCallId::new(id).unwrap()),
        provider_item_id: None,
        tool_name: format!("tool_{number}"),
        outcome: ToolOutcome::Completed {
            output: ToolOutput::text(format!("result {number}")),
        },
    })
}
const FIRST_TEXT_END: &str = "東京🦀\"}}]}\n\n";
const REPLY: &str = concat!(
    ": keepalive\n\n",
    "data: {\"id\":\"r1\",\"choices\":[{\"delta\":{\"content\":\"東京🦀\"}}]}\n\n",
    "data: {\"id\":\"r1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",",
    "\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
    "data: [DONE]\n\n",
);

fn config(dialect: XaiApiDialect) -> XaiConfig {
    XaiConfig::new(
        XaiRegion::Default,
        "grok-4",
        ProviderAccountAffinity::new("account").unwrap(),
        SecretHandleId::new("xai-api-key").unwrap(),
    )
    .with_dialect(dialect)
}

fn provider(broker: &Arc<ScriptedBroker>) -> XaiProvider {
    let broker: Arc<dyn HttpCredentialBroker> = Arc::clone(broker) as _;
    XaiProvider::new(config(XaiApiDialect::ChatCompletions), broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1)))
}

fn responses_provider(broker: &Arc<ScriptedBroker>) -> XaiProvider {
    let broker: Arc<dyn HttpCredentialBroker> = Arc::clone(broker) as _;
    XaiProvider::new(config(XaiApiDialect::Responses), broker).unwrap()
}

const RESPONSES_REPLY: &str = concat!(
    "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\n",
    "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{",
    "\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"tool_1\",",
    "\"arguments\":\"{}\"}}\n\n",
    "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\"}}\n\n",
);

/// Request of a first turn, and the continuation that its reply returned.
async fn first_turn() -> (Vec<CanonicalMessage>, Continuation) {
    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(200, &[RESPONSES_REPLY.as_bytes()]);
    let messages = vec![message(1, MessageRole::User, vec![text("question")])];
    let (events, _received) = mpsc::channel(32);
    let turn = responses_provider(&broker)
        .stream_turn_typed(plan(2, messages.clone()), events)
        .await
        .unwrap();
    (messages, turn.continuation.unwrap())
}

/// The turn after [`first_turn`]: its reply, and the result of the tool call in it.
async fn second_plan() -> ProviderRequestPlan {
    let (mut messages, continuation) = first_turn().await;
    messages.push(message(
        2,
        MessageRole::Assistant,
        vec![text("I will look"), tool_call(1, Some("call_1"))],
    ));
    messages.push(message(
        3,
        MessageRole::Tool,
        vec![tool_result(1, Some("call_1"))],
    ));
    let mut request = plan(4, messages);
    request.continuation = Some(continuation);
    request
}

#[tokio::test]
async fn a_continuation_sends_only_what_the_server_does_not_have() {
    let mut request = second_plan().await;
    request.rendered_contributions = vec![
        receipt(
            "sent",
            PromptRegion::TurnLocalRecall,
            DeliveryState::CanonicallyAdopted,
        ),
        // Adopted in an earlier run, so the continued responses do not have it.
        receipt(
            "repeated",
            PromptRegion::TurnLocalRecall,
            DeliveryState::CanonicallyAdopted,
        ),
        receipt("new", PromptRegion::TurnLocalRecall, DeliveryState::Frozen),
    ];
    let continuation = request.continuation.as_mut().unwrap();
    assert_eq!(continuation.delivered_injection_ids, Some(BTreeSet::new()));
    continuation.delivered_injection_ids = Some(BTreeSet::from(["sent".to_owned()]));
    let resolver = resolver(&request.rendered_contributions);
    let options = EncodeOptions::new(1).with_contribution_resolver(resolver.as_ref());
    let encoded =
        encode_xai_request_with_options(&config(XaiApiDialect::Responses), &request, &options)
            .unwrap();

    assert_eq!(encoded.strategy, RequestReplayStrategy::Continuation);
    assert_eq!(encoded.body["previous_response_id"], "resp_1");
    assert_eq!(
        encoded.body["input"],
        json!([
            { "type": "function_call_output", "call_id": "call_1", "output": "result 1" },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "new" }],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "repeated" }],
            },
        ])
    );
    assert_eq!(
        encoded.delivered_injection_ids,
        ["new", "repeated", "sent"].map(ToOwned::to_owned).into()
    );

    // An older version did not record what the server has.
    let continuation = request.continuation.as_mut().unwrap();
    continuation.delivered_injection_ids = None;
    let encoded =
        encode_xai_request_with_options(&config(XaiApiDialect::Responses), &request, &options)
            .unwrap();
    assert_eq!(
        encoded.strategy,
        RequestReplayStrategy::FullCanonicalReplay {
            reason: FallbackReason::UnknownContributions
        }
    );
}

#[tokio::test]
async fn an_outdated_continuation_sends_the_full_history() {
    let encode = |request: &ProviderRequestPlan| {
        encode_xai_request_with_options(
            &config(XaiApiDialect::Responses),
            request,
            &EncodeOptions::new(1),
        )
        .unwrap()
        .strategy
    };
    let mut request = second_plan().await;
    let result = request.messages.pop().unwrap();
    assert_eq!(
        encode(&request),
        RequestReplayStrategy::FullCanonicalReplay {
            reason: FallbackReason::EmptyDelta
        }
    );

    request.messages.push(result);
    request
        .messages
        .push(message(4, MessageRole::Assistant, vec![text("done")]));
    request
        .messages
        .push(message(5, MessageRole::User, vec![text("next")]));
    assert_eq!(
        encode(&request),
        RequestReplayStrategy::FullCanonicalReplay {
            reason: FallbackReason::StaleTurnLag
        }
    );
}

const LOST: &[u8] =
    br#"{"error":{"code":"previous_response_not_found","message":"Previous response not found"}}"#;

#[tokio::test]
async fn a_lost_response_falls_back_to_the_full_history_once() {
    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(404, &[LOST]);
    broker.respond(200, &[RESPONSES_REPLY.as_bytes()]);
    let (events, mut event_stream) = mpsc::channel(32);
    responses_provider(&broker)
        .stream_turn_typed(second_plan().await, events)
        .await
        .unwrap();

    let bodies = broker.bodies();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["previous_response_id"], "resp_1");
    assert!(bodies[1].get("previous_response_id").is_none());
    let kinds: Vec<&str> = bodies[1]["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "message",
            "message",
            "function_call",
            "function_call_output"
        ]
    );
    let acknowledgements = drain(&mut event_stream)
        .iter()
        .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
        .count();
    assert_eq!(acknowledgements, 1);

    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(404, &[LOST]);
    broker.respond(404, &[LOST]);
    let (events, _received) = mpsc::channel(32);
    let error = responses_provider(&broker)
        .stream_turn_typed(second_plan().await, events)
        .await
        .unwrap_err();
    assert!(matches!(error, XaiError::HttpStatus { status: 404, .. }));
    assert_eq!(broker.bodies().len(), 2);
}

#[tokio::test]
async fn other_errors_are_not_repeated() {
    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(400, &[b"{\"error\":{\"message\":\"bad tool schema\"}}"]);
    let (events, _received) = mpsc::channel(32);
    let error = responses_provider(&broker)
        .stream_turn_typed(second_plan().await, events)
        .await
        .unwrap_err();
    assert!(matches!(error, XaiError::HttpStatus { status: 400, .. }));
    assert_eq!(broker.bodies().len(), 1);
}

#[test]
fn only_system_instructions_have_system_authority() {
    let mut request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    request.rendered_contributions = receipts_of_every_region();
    let resolver = resolver(&request.rendered_contributions);
    let options = EncodeOptions::new(1).with_contribution_resolver(resolver.as_ref());

    let chat = encode_xai_request_with_options(
        &config(XaiApiDialect::ChatCompletions),
        &request,
        &options,
    )
    .unwrap();
    let messages = chat.body["messages"].as_array().unwrap();
    let sent: Vec<(&str, &str)> = messages
        .iter()
        .map(|item| {
            (
                item["role"].as_str().unwrap(),
                item["content"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        sent,
        [
            ("system", "rules"),
            ("user", "tools"),
            ("user", "memory"),
            ("user", "history"),
            ("user", "compaction"),
            ("user", "recall"),
            ("user", "tail"),
            ("user", "hi"),
        ]
    );

    let responses =
        encode_xai_request_with_options(&config(XaiApiDialect::Responses), &request, &options)
            .unwrap();
    assert_eq!(responses.body["instructions"], "rules");
    let input = responses.body["input"].as_array().unwrap();
    assert_eq!(input.len(), 7);
    assert!(input.iter().all(|item| item["role"] == "user"));
}

#[test]
fn a_contribution_without_text_stops_the_request() {
    let mut request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    request.rendered_contributions = receipts_of_every_region();
    let error = encode_xai_request_with_options(
        &config(XaiApiDialect::ChatCompletions),
        &request,
        &EncodeOptions::new(1),
    )
    .unwrap_err();
    assert!(matches!(error, XaiError::UnresolvedContribution(_)));
}

#[test]
fn the_compatibility_key_names_the_model_family_and_account() {
    let config = config(XaiApiDialect::Responses);
    let domain = AuthorizationDomain::new("domain").unwrap();
    let key = |model: &str| config.compatibility_key_for_model(&domain, model).unwrap();
    assert_eq!(key("grok-4"), key("grok-4-fast"));
    assert_ne!(key("grok-4"), key("grok-3"));
    assert_eq!(key("grok-4").account_scope.as_str(), "account");
    assert_eq!(model_family("grok-code-fast-1"), "grok-code");
    assert_eq!(model_family(" Custom-Model "), "custom-model");
}

#[tokio::test]
async fn replay_payloads_are_stored() {
    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(200, &[REPLY.as_bytes()]);
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let provider =
        provider(&broker).with_replay_store(Arc::clone(&store) as Arc<dyn ReplayPayloadStore>);
    let (events, _received) = mpsc::channel(32);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let turn = provider.stream_turn_typed(request, events).await.unwrap();
    assert!(store.contains(&turn.replay_attachments[0].payload_ref));
}

#[tokio::test]
async fn text_arrives_before_the_reply_is_complete() {
    let broker = Arc::new(ScriptedBroker::default());
    let (chunks, live_body) = mpsc::channel(4);
    broker.respond_live(200, live_body);
    let provider = provider(&broker);
    let (events, mut received) = mpsc::channel(32);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let turn = tokio::spawn(async move { provider.stream_turn_typed(request, events).await });

    let (first, rest) = REPLY.split_at(REPLY.find(FIRST_TEXT_END).unwrap() + FIRST_TEXT_END.len());
    chunks.send(Ok(first.as_bytes().to_vec())).await.unwrap();
    loop {
        let event = received
            .recv()
            .await
            .expect("the text comes before the end");
        if matches!(event, ProviderEvent::TextDelta { .. }) {
            break;
        }
    }

    chunks.send(Ok(rest.as_bytes().to_vec())).await.unwrap();
    drop(chunks);
    turn.await.unwrap().unwrap();
}

#[tokio::test]
async fn the_reply_does_not_depend_on_where_the_chunks_end() {
    let mut expected = None;
    for position in 0..=REPLY.len() {
        let (start, end) = REPLY.as_bytes().split_at(position);
        let broker = Arc::new(ScriptedBroker::default());
        broker.respond(200, &[start, end]);
        let (events, mut received) = mpsc::channel(64);
        let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
        let turn = provider(&broker)
            .stream_turn_typed(request, events)
            .await
            .unwrap();
        let reply = (turn, drain(&mut received));
        assert_eq!(
            *expected.get_or_insert_with(|| reply.clone()),
            reply,
            "{position}"
        );
    }
    let (turn, _) = expected.unwrap();
    assert_eq!(turn.tool_calls.len(), 1);
    assert!(turn.assistant_content.contains(&text("東京🦀")));
}

#[tokio::test]
async fn a_broken_transfer_is_an_error() {
    let broker = Arc::new(ScriptedBroker::default());
    let (chunks, receiver) = mpsc::channel(1);
    chunks
        .try_send(Err(SdkError::Internal("connection reset".to_owned())))
        .unwrap();
    broker.respond_live(200, receiver);
    let (events, _received) = mpsc::channel(8);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let error = provider(&broker)
        .stream_turn_typed(request, events)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("connection reset"), "{error}");
}

/// A finished exchange of a provider without native call IDs.
fn foreign_history() -> Vec<CanonicalMessage> {
    vec![
        message(1, MessageRole::User, vec![text("hi")]),
        message(2, MessageRole::Assistant, vec![tool_call(9, None)]),
        message(3, MessageRole::Tool, vec![tool_result(9, None)]),
    ]
}

#[test]
fn history_without_native_ids_gets_the_same_id_in_call_and_result() {
    let mut request = plan(4, foreign_history());
    let encode = |dialect, request: &ProviderRequestPlan| {
        encode_xai_request_with_options(&config(dialect), request, &EncodeOptions::new(1))
    };
    let chat = encode(XaiApiDialect::ChatCompletions, &request).unwrap();
    assert_eq!(
        chat.body["messages"][1]["tool_calls"][0]["id"],
        "oms_call_9"
    );
    assert_eq!(chat.body["messages"][2]["tool_call_id"], "oms_call_9");
    let responses = encode(XaiApiDialect::Responses, &request).unwrap();
    assert_eq!(responses.body["input"][1]["call_id"], "oms_call_9");
    assert_eq!(responses.body["input"][2]["call_id"], "oms_call_9");

    request.messages.push(message(
        4,
        MessageRole::Assistant,
        vec![tool_call(10, Some("oms_call_9"))],
    ));
    assert!(matches!(
        encode(XaiApiDialect::ChatCompletions, &request),
        Err(XaiError::MalformedNativeCorrelation { .. })
    ));
}

#[tokio::test]
async fn a_continuation_never_has_derived_ids() {
    let mut request = second_plan().await;
    request.messages[1].content = vec![tool_call(1, None)];
    request.messages[2].content = vec![tool_result(1, None)];
    let encoded = encode_xai_request_with_options(
        &config(XaiApiDialect::Responses),
        &request,
        &EncodeOptions::new(1),
    )
    .unwrap();
    assert_eq!(
        encoded.strategy,
        RequestReplayStrategy::FullCanonicalReplay {
            reason: FallbackReason::MissingNativeCallId
        }
    );
    assert_eq!(encoded.body["input"][2]["call_id"], "oms_call_1");
}

#[test]
fn an_invented_id_of_an_old_ollama_session_is_replaced_in_call_and_result() {
    let mut messages = foreign_history();
    messages[1].content = vec![tool_call(9, Some("ollama-call-0"))];
    messages[2].content = vec![tool_result(9, Some("ollama-call-0"))];
    let request = plan(4, messages);
    let encode = |dialect| {
        encode_xai_request_with_options(&config(dialect), &request, &EncodeOptions::new(1))
            .unwrap()
            .body
    };
    let chat = encode(XaiApiDialect::ChatCompletions);
    assert_eq!(chat["messages"][1]["tool_calls"][0]["id"], "oms_call_9");
    assert_eq!(chat["messages"][2]["tool_call_id"], "oms_call_9");
    let responses = encode(XaiApiDialect::Responses);
    assert_eq!(responses["input"][1]["call_id"], "oms_call_9");
    assert_eq!(responses["input"][2]["call_id"], "oms_call_9");
}

#[test]
fn a_new_recall_is_sent_after_the_older_history() {
    let mut request = plan(
        3,
        vec![
            message(1, MessageRole::User, vec![text("old question")]),
            message(2, MessageRole::Assistant, vec![text("old answer")]),
            message(3, MessageRole::User, vec![text("question")]),
        ],
    );
    request.rendered_contributions = vec![
        receipt(
            "recall",
            PromptRegion::TurnLocalRecall,
            DeliveryState::Frozen,
        ),
        receipt(
            "memory",
            PromptRegion::SessionStartMemory,
            DeliveryState::Frozen,
        ),
    ];
    let resolver = resolver(&request.rendered_contributions);
    let options = EncodeOptions::new(1).with_contribution_resolver(resolver.as_ref());
    let expected = ["memory", "old question", "old answer", "recall", "question"];
    for (dialect, list, text) in [
        (XaiApiDialect::ChatCompletions, "messages", "/content"),
        (XaiApiDialect::Responses, "input", "/content/0/text"),
    ] {
        let encoded =
            encode_xai_request_with_options(&config(dialect), &request, &options).unwrap();
        let sent: Vec<&Value> = encoded.body[list]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item.pointer(text).unwrap())
            .collect();
        assert_eq!(sent, expected);
    }
}

fn sse_frames(frames: &[Value]) -> String {
    let frames: Vec<String> = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect();
    frames.concat()
}

/// Run one turn whose reply is `frames` and then the end of the connection.
async fn run_frames(
    dialect: XaiApiDialect,
    frames: &[Value],
) -> (Result<Vec<Value>, String>, Vec<ProviderEvent>) {
    run_body(dialect, &sse_frames(frames)).await
}

async fn run_body(
    dialect: XaiApiDialect,
    body: &str,
) -> (Result<Vec<Value>, String>, Vec<ProviderEvent>) {
    let broker = Arc::new(ScriptedBroker::default());
    broker.respond(200, &[body.as_bytes()]);
    let provider = match dialect {
        XaiApiDialect::ChatCompletions => provider(&broker),
        XaiApiDialect::Responses => responses_provider(&broker),
    };
    let (sender, mut events) = mpsc::channel(64);
    let request = plan(1, vec![message(1, MessageRole::User, vec![text("hi")])]);
    let arguments = provider
        .stream_turn_typed(request, sender)
        .await
        .map(|turn| {
            turn.tool_calls
                .into_iter()
                .map(|call| call.arguments_json)
                .collect()
        })
        .map_err(|error| error.to_string());
    (arguments, drain(&mut events))
}

fn chat_call(arguments: &str, finish_reason: Option<&str>) -> Value {
    json!({"id": "chatcmpl-1", "choices": [{
        "delta": {"tool_calls": [{
            "index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": arguments}
        }]},
        "finish_reason": finish_reason
    }]})
}

fn responses_call(arguments: &str) -> Value {
    json!({
        "type": "response.output_item.added", "output_index": 0,
        "item": {
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
            "arguments": arguments
        }
    })
}

fn has_finished(events: &[ProviderEvent]) -> bool {
    events.iter().any(|event| {
        matches!(
            event,
            ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
        )
    })
}

#[tokio::test]
async fn a_stream_that_ends_too_early_is_an_error() {
    // The arguments of the call were still to come, so it must not run without any.
    for (dialect, frame) in [
        (XaiApiDialect::ChatCompletions, chat_call("", None)),
        (XaiApiDialect::Responses, responses_call("")),
    ] {
        let (result, events) = run_frames(dialect, &[frame]).await;
        let error = result.unwrap_err();
        assert!(error.contains("ended before the reply"), "{error}");
        assert!(!has_finished(&events));
    }

    // A finish reason is enough. `[DONE]` can be missing.
    let finished = chat_call("{}", Some("tool_calls"));
    let (result, _) = run_frames(XaiApiDialect::ChatCompletions, &[finished]).await;
    assert_eq!(result, Ok(vec![json!({})]));
}

#[tokio::test]
async fn a_call_that_the_token_limit_cut_off_does_not_run() {
    let incomplete = json!({"type": "response.incomplete", "response": {
        "id": "resp_1", "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"}
    }});
    for arguments in ["", "{\"path\":"] {
        for (dialect, frames) in [
            (
                XaiApiDialect::ChatCompletions,
                vec![chat_call(arguments, Some("length"))],
            ),
            (
                XaiApiDialect::Responses,
                vec![responses_call(arguments), incomplete.clone()],
            ),
        ] {
            let (result, events) = run_frames(dialect, &frames).await;
            let error = result.unwrap_err();
            assert!(error.contains("inside the arguments"), "{error}");
            assert!(!has_finished(&events));
        }
    }

    // The limit came after the last call was complete.
    let complete = chat_call("{\"n\":1}", Some("length"));
    let (result, _) = run_frames(XaiApiDialect::ChatCompletions, &[complete]).await;
    assert_eq!(result, Ok(vec![json!({"n": 1})]));
}

#[tokio::test]
async fn streamed_arguments_count_after_an_item_with_empty_ones() {
    let delta = json!({
        "type": "response.function_call_arguments.delta", "output_index": 0,
        "delta": "{\"path\":\"a.rs\"}"
    });
    let empty_done = json!({
        "type": "response.function_call_arguments.done", "output_index": 0, "arguments": ""
    });
    let completed = json!({"type": "response.completed", "response": {"id": "resp_1"}});
    for frames in [
        vec![responses_call(""), delta.clone(), completed.clone()],
        vec![responses_call(""), delta, empty_done, completed],
    ] {
        let (result, _) = run_frames(XaiApiDialect::Responses, &frames).await;
        assert_eq!(result, Ok(vec![json!({"path": "a.rs"})]));
    }
}

#[tokio::test]
async fn a_call_after_the_largest_index_is_an_error() {
    let mut first = responses_call("{}");
    first["output_index"] = json!(u64::MAX);
    let second = json!({
        "type": "response.output_item.done",
        "item": {
            "type": "function_call", "call_id": "call_2", "name": "read_file", "arguments": "{}"
        }
    });
    let completed = json!({"type": "response.completed", "response": {"id": "resp_1"}});
    let (result, events) = run_frames(XaiApiDialect::Responses, &[first, second, completed]).await;
    assert!(result.is_err());
    assert!(!has_finished(&events));
}

#[test]
fn an_endpoint_error_does_not_show_the_endpoint() {
    let config = config(XaiApiDialect::Responses)
        .with_base_url_override("https://user:hunter/2@example.com");
    let message = config.validate().unwrap_err().to_string();
    assert!(message.contains("invalid xAI base_url"), "{message}");
    assert!(!message.contains("hunter"), "{message}");
}

#[tokio::test]
async fn arguments_that_arrive_before_their_call_are_kept() {
    let arguments = "{\"path\":\"a.rs\"}";
    let completed = json!({"type": "response.completed", "response": {"id": "resp_1"}});
    for (key, value) in [("output_index", json!(0)), ("item_id", json!("fc_1"))] {
        let mut added = json!({
            "type": "response.output_item.added",
            "item": {
                "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read_file",
                "arguments": ""
            }
        });
        let mut delta = json!({
            "type": "response.function_call_arguments.delta", "delta": arguments
        });
        let mut done = json!({
            "type": "response.function_call_arguments.done", "arguments": arguments
        });
        for event in [&mut added, &mut delta, &mut done] {
            event[key] = value.clone();
        }
        for early in [delta, done] {
            for frames in [
                [early.clone(), added.clone(), completed.clone()],
                [added.clone(), early.clone(), completed.clone()],
            ] {
                let (result, _) = run_frames(XaiApiDialect::Responses, &frames).await;
                assert_eq!(result, Ok(vec![json!({"path": "a.rs"})]), "{frames:?}");
            }
        }
    }
}

#[tokio::test]
async fn a_done_marker_without_the_final_response_runs_only_complete_calls() {
    let run = async |frames: &[Value]| {
        let body = sse_frames(frames) + "data: [DONE]\n\n";
        run_body(XaiApiDialect::Responses, &body).await
    };
    let mut second = responses_call("{}");
    second["output_index"] = json!(1);
    second["item"]["id"] = json!("fc_2");
    second["item"]["call_id"] = json!("call_2");
    for frames in [vec![responses_call("")], vec![responses_call(""), second]] {
        let (result, events) = run(&frames).await;
        let error = result.unwrap_err();
        assert!(error.contains("inside the arguments"), "{error}");
        assert!(!has_finished(&events));
    }

    // A call without arguments is complete when the final response says so.
    let completed = json!({"type": "response.completed", "response": {"id": "resp_1"}});
    for frames in [
        vec![responses_call("{}")],
        vec![responses_call(""), completed],
    ] {
        let (result, _) = run(&frames).await;
        assert_eq!(result, Ok(vec![json!({})]));
    }

    let hello = json!({"type": "response.output_text.delta", "delta": "Hello"});
    let (result, events) = run(&[hello]).await;
    assert_eq!(result, Ok(Vec::new()));
    assert!(has_finished(&events));
}

#[tokio::test]
async fn a_chat_reply_without_a_finish_reason_runs_only_complete_calls() {
    let run = async |frames: &[Value]| {
        let body = sse_frames(frames) + "data: [DONE]\n\n";
        run_body(XaiApiDialect::ChatCompletions, &body).await
    };
    let mut second = chat_call("{}", None);
    second["choices"][0]["delta"]["tool_calls"][0]["index"] = json!(1);
    second["choices"][0]["delta"]["tool_calls"][0]["id"] = json!("call_2");
    for frames in [vec![chat_call("", None)], vec![chat_call("", None), second]] {
        let (result, events) = run(&frames).await;
        let error = result.unwrap_err();
        assert!(error.contains("inside the arguments"), "{error}");
        assert!(!has_finished(&events));
    }

    // Complete arguments need no finish reason, and empty ones count when there is one.
    for frame in [chat_call("{}", None), chat_call("", Some("tool_calls"))] {
        let (result, _) = run(&[frame]).await;
        assert_eq!(result, Ok(vec![json!({})]));
    }
}
