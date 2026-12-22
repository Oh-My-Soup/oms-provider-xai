//! xAI Grok request encoder supporting both `/v1/chat/completions` and `/v1/responses`
//! dialects, Live Search `search_parameters`, `reasoning_effort`, and strict RFC-0001
//! 6-identity separation for `x-grok-conv-id` and `AuthorizationDomain`
//! (RFC-0001 §4.4 Slot 1, R9–R11, B4).

use std::collections::{BTreeMap, HashMap, HashSet};

use oms_contracts::{
    BlobRef, CanonicalMessage, ConnectionEpoch, ContentBlock, ContentDigest, Continuation,
    ExecutionOwner, InjectionReceipt, LogicalCallId, MessageRole, PromptRegion, ProviderCallId,
    ProviderRequestPlan, ReplayCompatibilityKey, ToolCallSpec, ToolDescriptor, ToolOutcome,
    ToolResultBlock,
};
use serde_json::{Map, Value, json};

use crate::{
    config::{PROVIDER_VERSION, XAI_CONVERSATION_HEADER, XaiApiDialect, XaiConfig},
    error::{MalformedCorrelationKind, XaiError},
};

/// Optional resolver for frozen [`InjectionReceipt`] payload bytes not already inlined
/// inside [`ProviderRequestPlan::messages`].
pub trait ContributionResolver: Send + Sync {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String>;
}

/// Simple in-memory [`ContributionResolver`] keyed by [`BlobRef`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryContributionResolver {
    blobs: BTreeMap<BlobRef, String>,
}

impl InMemoryContributionResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, blob_ref: BlobRef, rendered_text: impl Into<String>) {
        self.blobs.insert(blob_ref, rendered_text.into());
    }
}

impl ContributionResolver for InMemoryContributionResolver {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String> {
        self.blobs.get(&receipt.rendered_content_ref).cloned()
    }
}

/// Options controlling xAI request encoding.
pub struct EncodeOptions<'a> {
    pub now_unix_ms: u64,
    pub expected_connection_epoch: Option<ConnectionEpoch>,
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new(now_unix_ms: u64) -> Self {
        Self {
            now_unix_ms,
            expected_connection_epoch: None,
            contribution_resolver: None,
        }
    }

    pub const fn with_connection_epoch(mut self, epoch: ConnectionEpoch) -> Self {
        self.expected_connection_epoch = Some(epoch);
        self
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }
}

/// Selected replay strategy for an encoded xAI request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestReplayStrategy {
    /// Incremental Responses continuation using `previous_response_id` + delta items only.
    Continuation,
    /// Full canonical transcript replay (always used for Chat Completions, and used for
    /// Responses whenever continuation is absent, expired, or from a different domain/epoch).
    FullCanonicalReplay { reason: FallbackReason },
}

/// Reason why full canonical replay was selected instead of Responses continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    ChatCompletionsDialect,
    NoContinuation,
    MissingPreviousResponseId,
    Expired,
    ConnectionEpochMismatch,
    AcknowledgedPrefixMismatch,
    ProjectionDigestMismatch,
    EmptyDelta,
}

/// Output of [`encode_xai_request`] / [`encode_xai_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedXaiRequest {
    /// Resolved target endpoint URL (`/v1/chat/completions` or `/v1/responses`).
    pub endpoint_url: String,
    /// Wire dialect used for encoding.
    pub dialect: XaiApiDialect,
    /// Serialized xAI JSON request body.
    pub body: Value,
    /// Non-credential request headers (including `x-grok-conv-id` strictly when
    /// `plan.cache_routing_key` is present; NEVER includes `Authorization`).
    pub headers: BTreeMap<String, String>,
    /// Selected replay strategy.
    pub strategy: RequestReplayStrategy,
    /// Projection digest covering all canonical messages in `plan.messages` scoped to
    /// `plan.authorization_domain`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection to `plan.authorization_domain`.
    pub compatibility_key: ReplayCompatibilityKey,
}

/// Resolve the effective xAI model name (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(config: &'a XaiConfig, plan: &'a ProviderRequestPlan) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Enforce RFC-0001 6-identity separation between `config.authorization_domain` (if pinned)
/// and `plan.authorization_domain`.
pub fn validate_authorization_domain(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
) -> Result<(), XaiError> {
    if let Some(ref pinned) = config.authorization_domain {
        if pinned != &plan.authorization_domain {
            return Err(XaiError::AuthorizationDomainMismatch {
                expected: pinned.as_str().to_owned(),
                actual: plan.authorization_domain.as_str().to_owned(),
            });
        }
    }
    Ok(())
}

/// Build the non-credential HTTP headers for an xAI request.
///
/// # RFC-0001 6-Identity Separation
/// - `x-grok-conv-id` is emitted **exclusively** from `plan.cache_routing_key`.
/// - When `plan.cache_routing_key` is `None`, `x-grok-conv-id` is omitted entirely (never
///   derived from `secret_handle`, `session_id`, or `account_affinity`).
/// - Rejects any `cache_routing_key` that collides with `config.secret_handle` or contains
///   forbidden CR/LF/NUL control characters.
/// - NEVER emits `Authorization` (credential injection belongs exclusively to the host broker).
pub fn build_xai_headers(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
) -> Result<BTreeMap<String, String>, XaiError> {
    validate_authorization_domain(config, plan)?;

    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert(
        "accept".to_owned(),
        if config.stream {
            "text/event-stream, application/json".to_owned()
        } else {
            "application/json".to_owned()
        },
    );
    headers.insert(
        "user-agent".to_owned(),
        format!("oms-provider-xai/{PROVIDER_VERSION}"),
    );

    if let Some(ref routing_key) = plan.cache_routing_key {
        let key_str = routing_key.as_str().trim();
        if key_str.is_empty() {
            return Err(XaiError::InvalidCacheRoutingKey(
                "cache_routing_key must not be blank".to_owned(),
            ));
        }
        if key_str
            .bytes()
            .any(|byte| byte == b'\r' || byte == b'\n' || byte == 0)
        {
            return Err(XaiError::InvalidCacheRoutingKey(
                "cache_routing_key contains forbidden HTTP header control bytes".to_owned(),
            ));
        }
        if key_str == config.secret_handle.as_str() {
            return Err(XaiError::InvalidCacheRoutingKey(
                "cache_routing_key must be distinct from secret_handle (RFC-0001 6-identity separation)"
                    .to_owned(),
            ));
        }
        headers.insert(XAI_CONVERSATION_HEADER.to_owned(), key_str.to_owned());
    }

    Ok(headers)
}

/// Map a canonical [`ToolDescriptor`] to an xAI Chat Completions function tool definition.
pub fn encode_chat_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": desc.tool_id,
            "description": desc.description,
            "parameters": desc.input_schema_json,
        }
    })
}

/// Map a canonical [`ToolDescriptor`] to an xAI Responses function tool definition.
pub fn encode_responses_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "type": "function",
        "name": desc.tool_id,
        "description": desc.description,
        "parameters": desc.input_schema_json,
    })
}

/// Deterministically compute the projection digest for `covered_entries` under [`XaiConfig`],
/// explicitly binding `plan.authorization_domain` so continuations and attachments cannot
/// cross distinct authorization domains.
pub fn compute_projection_digest(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> Result<ContentDigest, XaiError> {
    let compat_key = config.compatibility_key_for(&plan.authorization_domain)?;
    let model = effective_model(config, plan);

    let msg_by_id: HashMap<u64, &CanonicalMessage> = plan
        .messages
        .iter()
        .map(|msg| (msg.entry_id, msg))
        .collect();

    let covered_msgs: Vec<Value> = covered_entries
        .iter()
        .filter_map(|id| msg_by_id.get(id))
        .map(|msg| {
            let receipt_fingerprints: Vec<Value> = msg
                .injection_receipts
                .iter()
                .map(receipt_immutable_fingerprint)
                .collect();
            json!({
                "entry_id": msg.entry_id,
                "parent_entry_id": msg.parent_entry_id,
                "role": msg.role,
                "content": msg.content,
                "receipts": receipt_fingerprints,
            })
        })
        .collect();

    let tools_fingerprint: Vec<Value> = plan
        .tools
        .iter()
        .map(|tool| {
            json!({
                "tool_id": tool.tool_id,
                "description": tool.description,
                "input_schema_json": tool.input_schema_json,
            })
        })
        .collect();

    let mut prefix_receipts: Vec<&InjectionReceipt> = plan
        .rendered_contributions
        .iter()
        .filter(|receipt| {
            matches!(
                receipt.placement,
                PromptRegion::SystemInstructions
                    | PromptRegion::ToolDefs
                    | PromptRegion::SessionStartMemory
                    | PromptRegion::CompactionEpoch
            )
        })
        .collect();
    prefix_receipts.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });
    let receipts_fingerprint: Vec<Value> = prefix_receipts
        .into_iter()
        .map(receipt_immutable_fingerprint)
        .collect();

    let canonical_payload = json!({
        "compatibility_key": compat_key,
        "authorization_domain": plan.authorization_domain,
        "dialect": config.dialect,
        "model": model,
        "instructions_override": config.instructions_override,
        "reasoning_effort": config.reasoning_effort,
        "search_parameters": config.search_parameters,
        "tools": tools_fingerprint,
        "prefix_contributions": receipts_fingerprint,
        "messages": covered_msgs,
    });

    let bytes = serde_json::to_vec(&canonical_payload).unwrap_or_default();
    Ok(ContentDigest::sha256_of(&bytes))
}

fn receipt_immutable_fingerprint(receipt: &InjectionReceipt) -> Value {
    json!({
        "injection_id": receipt.injection_id,
        "module_digest": receipt.module_digest,
        "config_digest": receipt.config_digest,
        "renderer_version": receipt.renderer_version,
        "placement": receipt.placement,
        "ordering_key": receipt.ordering_key,
        "rendered_content_digest": receipt.rendered_content_digest,
        "visibility_scope": receipt.visibility_scope,
    })
}

/// Encode a frozen [`ProviderRequestPlan`] into an xAI JSON request (selecting either
/// `/v1/chat/completions` or `/v1/responses` according to `config.dialect`).
pub fn encode_xai_request(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    now_unix_ms: u64,
) -> Result<EncodedXaiRequest, XaiError> {
    encode_xai_request_with_options(config, plan, &EncodeOptions::new(now_unix_ms))
}

/// Encode a frozen [`ProviderRequestPlan`] into an xAI JSON request with explicit options.
pub fn encode_xai_request_with_options(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedXaiRequest, XaiError> {
    config.validate()?;
    validate_authorization_domain(config, plan)?;

    let endpoint_url = config.resolved_endpoint_url()?;
    let compatibility_key = config.compatibility_key_for(&plan.authorization_domain)?;
    let headers = build_xai_headers(config, plan)?;
    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries)?;

    let mut call_id_by_logical: HashMap<LogicalCallId, ProviderCallId> = HashMap::new();
    for msg in &plan.messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall(spec) = block {
                if spec.execution_owner == ExecutionOwner::Host {
                    if let Some(ref native_id) = spec.provider_call_id {
                        call_id_by_logical.insert(spec.logical_call_id, native_id.clone());
                    }
                }
            }
        }
    }

    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    let (system_contributions, developer_contributions) =
        collect_contributions(plan, &embedded_injection_ids, options.contribution_resolver);

    let (body, strategy) = match config.dialect {
        XaiApiDialect::ChatCompletions => {
            let body = encode_chat_completions_body(
                config,
                plan,
                &system_contributions,
                &developer_contributions,
                &call_id_by_logical,
            )?;
            (
                body,
                RequestReplayStrategy::FullCanonicalReplay {
                    reason: FallbackReason::ChatCompletionsDialect,
                },
            )
        }
        XaiApiDialect::Responses => encode_responses_body(
            config,
            plan,
            options,
            &system_contributions,
            &developer_contributions,
            &call_id_by_logical,
        )?,
    };

    Ok(EncodedXaiRequest {
        endpoint_url,
        dialect: config.dialect,
        body,
        headers,
        strategy,
        next_projection_digest,
        covered_entries,
        compatibility_key,
    })
}

fn encode_chat_completions_body(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    system_contributions: &[String],
    developer_contributions: &[String],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
) -> Result<Value, XaiError> {
    let mut wire_messages: Vec<Value> = Vec::new();

    if let Some(instr) = build_combined_instructions(
        config.instructions_override.as_deref(),
        system_contributions,
    ) {
        wire_messages.push(json!({
            "role": "system",
            "content": instr,
        }));
    }

    for contrib in developer_contributions {
        if !contrib.is_empty() {
            wire_messages.push(json!({
                "role": "system",
                "content": contrib,
            }));
        }
    }

    encode_chat_message_slice(
        &plan.messages,
        config.strip_thinking_history,
        call_id_by_logical,
        &mut wire_messages,
    )?;

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(effective_model(config, plan).to_owned()),
    );
    body.insert("messages".to_owned(), Value::Array(wire_messages));
    body.insert("stream".to_owned(), Value::Bool(config.stream));

    if config.stream && config.include_stream_usage {
        body.insert(
            "stream_options".to_owned(),
            json!({ "include_usage": true }),
        );
    }

    if let Some(max_tokens) = config.max_output_tokens {
        body.insert("max_tokens".to_owned(), json!(max_tokens));
    }

    if let Some(effort) = config.reasoning_effort {
        body.insert(
            "reasoning_effort".to_owned(),
            Value::String(effort.as_str().to_owned()),
        );
    }

    if let Some(ref search) = config.search_parameters {
        let search_val =
            serde_json::to_value(search).map_err(|error| XaiError::Json(error.to_string()))?;
        body.insert("search_parameters".to_owned(), search_val);
    }

    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> =
            plan.tools.iter().map(encode_chat_tool_descriptor).collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
    }

    Ok(Value::Object(body))
}

fn encode_responses_body(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
    system_contributions: &[String],
    developer_contributions: &[String],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
) -> Result<(Value, RequestReplayStrategy), XaiError> {
    let evaluation = evaluate_continuation(config, plan, options)?;

    #[expect(
        clippy::indexing_slicing,
        reason = "`evaluate_continuation` only returns `Valid` when `delta_start_index < messages.len()`"
    )]
    let (previous_response_id, message_slice, strategy) = match evaluation {
        ContinuationEval::Valid {
            previous_response_id,
            delta_start_index,
        } => (
            Some(previous_response_id),
            &plan.messages[delta_start_index..],
            RequestReplayStrategy::Continuation,
        ),
        ContinuationEval::Fallback(reason) => (
            None,
            plan.messages.as_slice(),
            RequestReplayStrategy::FullCanonicalReplay { reason },
        ),
    };

    let mut input_items: Vec<Value> = Vec::new();
    if previous_response_id.is_none() {
        for contrib in developer_contributions {
            if !contrib.is_empty() {
                input_items.push(json!({
                    "type": "message",
                    "role": "developer",
                    "content": [{ "type": "input_text", "text": contrib }],
                }));
            }
        }
    }

    // Determine expected host call order from the preceding assistant message when in delta mode.
    let prior_expected_order = if previous_response_id.is_some() {
        let ack_len = plan.messages.len().saturating_sub(message_slice.len());
        plan.messages
            .iter()
            .take(ack_len)
            .rev()
            .find(|msg| msg.role == MessageRole::Assistant)
            .map_or_default(extract_host_call_order)
    } else {
        Vec::new()
    };

    encode_responses_message_slice(
        message_slice,
        call_id_by_logical,
        prior_expected_order,
        &mut input_items,
    )?;

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(effective_model(config, plan).to_owned()),
    );
    body.insert("input".to_owned(), Value::Array(input_items));
    body.insert("stream".to_owned(), Value::Bool(config.stream));

    if let Some(prev_id) = previous_response_id {
        body.insert("previous_response_id".to_owned(), Value::String(prev_id));
    }

    if let Some(instr) = build_combined_instructions(
        config.instructions_override.as_deref(),
        system_contributions,
    ) {
        body.insert("instructions".to_owned(), Value::String(instr));
    }

    if let Some(max_tokens) = config.max_output_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_tokens));
    }

    if let Some(effort) = config.reasoning_effort {
        body.insert("reasoning".to_owned(), json!({ "effort": effort.as_str() }));
    }

    if let Some(ref search) = config.search_parameters {
        let search_val =
            serde_json::to_value(search).map_err(|error| XaiError::Json(error.to_string()))?;
        body.insert("search_parameters".to_owned(), search_val);
    }

    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> = plan
            .tools
            .iter()
            .map(encode_responses_tool_descriptor)
            .collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
    }

    Ok((Value::Object(body), strategy))
}

enum ContinuationEval {
    Valid {
        previous_response_id: String,
        delta_start_index: usize,
    },
    Fallback(FallbackReason),
}

fn evaluate_continuation(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<ContinuationEval, XaiError> {
    let Some(cont): Option<&Continuation> = plan.continuation.as_ref() else {
        return Ok(ContinuationEval::Fallback(FallbackReason::NoContinuation));
    };

    let Some(prev_id) = cont
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
    else {
        return Ok(ContinuationEval::Fallback(
            FallbackReason::MissingPreviousResponseId,
        ));
    };

    if let Some(expires_at) = cont.expires_at_unix_ms {
        if options.now_unix_ms >= expires_at {
            return Ok(ContinuationEval::Fallback(FallbackReason::Expired));
        }
    }

    if let Some(expected_epoch) = options.expected_connection_epoch {
        if cont.connection_epoch != expected_epoch {
            return Ok(ContinuationEval::Fallback(
                FallbackReason::ConnectionEpochMismatch,
            ));
        }
    }

    let ack = &cont.acknowledged_input;
    if ack.is_empty() || ack.len() > plan.messages.len() {
        return Ok(ContinuationEval::Fallback(
            FallbackReason::AcknowledgedPrefixMismatch,
        ));
    }

    for (msg, expected_entry_id) in plan.messages.iter().zip(ack) {
        if msg.entry_id != *expected_entry_id {
            return Ok(ContinuationEval::Fallback(
                FallbackReason::AcknowledgedPrefixMismatch,
            ));
        }
    }

    // Domain-scoped projection digest: if the continuation was minted under Domain A and
    // replayed under Domain B, the digest will NOT match and will cleanly fall back!
    let prefix_digest = compute_projection_digest(config, plan, ack)?;
    if prefix_digest != cont.projection_digest {
        return Ok(ContinuationEval::Fallback(
            FallbackReason::ProjectionDigestMismatch,
        ));
    }

    let delta_start_index = ack.len();
    if delta_start_index >= plan.messages.len() {
        return Ok(ContinuationEval::Fallback(FallbackReason::EmptyDelta));
    }

    Ok(ContinuationEval::Valid {
        previous_response_id: prev_id.to_owned(),
        delta_start_index,
    })
}

fn collect_contributions(
    plan: &ProviderRequestPlan,
    embedded_injection_ids: &HashSet<&str>,
    resolver: Option<&dyn ContributionResolver>,
) -> (Vec<String>, Vec<String>) {
    let Some(resolver) = resolver else {
        return (Vec::new(), Vec::new());
    };

    let mut ordered: Vec<&InjectionReceipt> = plan.rendered_contributions.iter().collect();
    ordered.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });

    let mut seen_keys: HashSet<(&str, &str)> = HashSet::new();
    let mut system_parts = Vec::new();
    let mut developer_parts = Vec::new();

    for receipt in ordered {
        if embedded_injection_ids.contains(receipt.injection_id.as_str()) {
            continue;
        }
        let dedup_key = (
            receipt.injection_id.as_str(),
            receipt.rendered_content_digest.as_hex(),
        );
        if !seen_keys.insert(dedup_key) {
            continue;
        }
        let Some(text) = resolver.resolve_contribution(receipt) else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        match receipt.placement {
            PromptRegion::SystemInstructions => system_parts.push(text),
            _ => developer_parts.push(text),
        }
    }

    (system_parts, developer_parts)
}

fn build_combined_instructions(
    override_str: Option<&str>,
    system_contributions: &[String],
) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(text) = override_str.map(str::trim).filter(|text| !text.is_empty()) {
        parts.push(text);
    }
    for contrib in system_contributions {
        let trimmed = contrib.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed);
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn extract_host_call_order(msg: &CanonicalMessage) -> Vec<(LogicalCallId, Option<ProviderCallId>)> {
    msg.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {
                Some((spec.logical_call_id, spec.provider_call_id.clone()))
            }
            _ => None,
        })
        .collect()
}

fn encode_chat_message_slice(
    messages: &[CanonicalMessage],
    strip_thinking_history: bool,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    out_messages: &mut Vec<Value>,
) -> Result<(), XaiError> {
    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)> = Vec::new();
    let mut idx = 0;

    while let Some(msg) = messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let role_str = if msg.role == MessageRole::User {
                    "user"
                } else {
                    "system"
                };

                let mut text_segments: Vec<String> = Vec::new();
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_segments.push(text.clone());
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ToolCall(_) => {}
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            text_segments.push(format!("[image_ref: {media_type} {blob_ref}]"));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_segments
                                .push(format!("[artifact: {display_label} ({media_type})]"));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_segments.push(format!("[redacted: {reason}]"));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                    }
                }

                if !text_segments.is_empty() || inline_tool_results.is_empty() {
                    out_messages.push(json!({
                        "role": role_str,
                        "content": text_segments.join("\n"),
                    }));
                }

                if !inline_tool_results.is_empty() {
                    emit_ordered_chat_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        &expected_call_order,
                        out_messages,
                    )?;
                }
                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let mut text_segments: Vec<String> = Vec::new();
                let mut reasoning_segments: Vec<String> = Vec::new();
                let mut function_calls: Vec<&ToolCallSpec> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_segments.push(text.clone());
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::ImageRef { .. }
                        | ContentBlock::ToolResult(_) => {}
                        ContentBlock::Reasoning { text, signature } => {
                            if !strip_thinking_history && signature.is_none() && !text.is_empty() {
                                reasoning_segments.push(text.clone());
                            }
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                function_calls.push(spec);
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_segments.push(format!("[redacted: {reason}]"));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_segments
                                .push(format!("[artifact: {display_label} ({media_type})]"));
                        }
                    }
                }

                let mut encoded_tool_calls: Vec<Value> = Vec::with_capacity(function_calls.len());
                for spec in function_calls {
                    let native_call_id = spec
                        .provider_call_id
                        .as_ref()
                        .map(|id| id.as_str().trim())
                        .filter(|id| !id.is_empty())
                        .ok_or_else(|| XaiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![spec.logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "cannot replay host tool call `{}` ({}) without native ProviderCallId",
                                spec.tool_name, spec.logical_call_id
                            ),
                        })?;

                    let arguments_str = serde_json::to_string(&spec.arguments_json)
                        .map_err(|error| XaiError::Json(error.to_string()))?;

                    encoded_tool_calls.push(json!({
                        "id": native_call_id,
                        "type": "function",
                        "function": {
                            "name": spec.tool_name,
                            "arguments": arguments_str,
                        }
                    }));
                }

                let joined_text = text_segments.join("\n");
                if !joined_text.is_empty()
                    || !encoded_tool_calls.is_empty()
                    || !reasoning_segments.is_empty()
                {
                    let mut asst_obj = Map::new();
                    asst_obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
                    if joined_text.is_empty() && !encoded_tool_calls.is_empty() {
                        asst_obj.insert("content".to_owned(), Value::Null);
                    } else {
                        asst_obj.insert("content".to_owned(), Value::String(joined_text));
                    }
                    if !reasoning_segments.is_empty() {
                        asst_obj.insert(
                            "reasoning_content".to_owned(),
                            Value::String(reasoning_segments.join("\n")),
                        );
                    }
                    if !encoded_tool_calls.is_empty() {
                        asst_obj.insert("tool_calls".to_owned(), Value::Array(encoded_tool_calls));
                    }
                    out_messages.push(Value::Object(asst_obj));
                }

                idx += 1;
            }

            MessageRole::Tool => {
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_msg) = messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(result) = block {
                            grouped_results.push(result);
                        }
                    }
                    idx += 1;
                }
                emit_ordered_chat_tool_results(
                    &grouped_results,
                    call_id_by_logical,
                    &expected_call_order,
                    out_messages,
                )?;
                expected_call_order.clear();
            }
        }
    }

    Ok(())
}

fn encode_responses_message_slice(
    messages: &[CanonicalMessage],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)>,
    out_items: &mut Vec<Value>,
) -> Result<(), XaiError> {
    let mut idx = 0;

    while let Some(msg) = messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let role_str = if msg.role == MessageRole::System {
                    "system"
                } else if msg.role == MessageRole::Developer {
                    "developer"
                } else {
                    "user"
                };
                let mut content_parts: Vec<Value> = Vec::new();
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            content_parts.push(json!({ "type": "input_text", "text": text }));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ToolCall(_) => {}
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[image_ref: {media_type} {blob_ref}]"),
                            }));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[artifact: {display} ({media_type})]"),
                            }));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                    }
                }

                if !content_parts.is_empty() {
                    out_items.push(json!({
                        "type": "message",
                        "role": role_str,
                        "content": content_parts,
                    }));
                }
                if !inline_tool_results.is_empty() {
                    emit_ordered_responses_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        &expected_call_order,
                        out_items,
                    )?;
                }
                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let mut text_parts: Vec<Value> = Vec::new();
                let mut function_calls: Vec<&ToolCallSpec> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_parts.push(json!({ "type": "output_text", "text": text }));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ImageRef { .. }
                        | ContentBlock::ToolResult(_) => {}
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                function_calls.push(spec);
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_parts.push(json!({
                                "type": "output_text",
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_parts.push(json!({
                                "type": "output_text",
                                "text": format!("[artifact: {display} ({media_type})]"),
                            }));
                        }
                    }
                }

                if !text_parts.is_empty() {
                    out_items.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": text_parts,
                    }));
                }

                for spec in function_calls {
                    let native_call_id = spec
                        .provider_call_id
                        .as_ref()
                        .map(|id| id.as_str().trim())
                        .filter(|id| !id.is_empty())
                        .ok_or_else(|| XaiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![spec.logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "cannot replay host function_call `{}` ({}) without native ProviderCallId",
                                spec.tool_name, spec.logical_call_id
                            ),
                        })?;

                    let arguments_str = serde_json::to_string(&spec.arguments_json)
                        .map_err(|error| XaiError::Json(error.to_string()))?;

                    let mut call_item = json!({
                        "type": "function_call",
                        "call_id": native_call_id,
                        "name": spec.tool_name,
                        "arguments": arguments_str,
                    });
                    if let (Some(item_id), Some(fields)) =
                        (spec.provider_item_id.as_ref(), call_item.as_object_mut())
                    {
                        fields.insert("id".to_owned(), Value::String(item_id.as_str().to_owned()));
                    }
                    out_items.push(call_item);
                }

                idx += 1;
            }

            MessageRole::Tool => {
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_msg) = messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(result) = block {
                            grouped_results.push(result);
                        }
                    }
                    idx += 1;
                }
                emit_ordered_responses_tool_results(
                    &grouped_results,
                    call_id_by_logical,
                    &expected_call_order,
                    out_items,
                )?;
                expected_call_order.clear();
            }
        }
    }

    Ok(())
}

fn emit_ordered_chat_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    out_messages: &mut Vec<Value>,
) -> Result<(), XaiError> {
    for (native_id, output_str) in
        resolve_ordered_tool_results(results, call_id_by_logical, expected_call_order)?
    {
        out_messages.push(json!({
            "role": "tool",
            "tool_call_id": native_id,
            "content": output_str,
        }));
    }
    Ok(())
}

fn emit_ordered_responses_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    out_items: &mut Vec<Value>,
) -> Result<(), XaiError> {
    for (native_id, output_str) in
        resolve_ordered_tool_results(results, call_id_by_logical, expected_call_order)?
    {
        out_items.push(json!({
            "type": "function_call_output",
            "call_id": native_id,
            "output": output_str,
        }));
    }
    Ok(())
}

fn resolve_ordered_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
) -> Result<Vec<(String, String)>, XaiError> {
    let mut resolved: Vec<(usize, &ToolResultBlock, String)> = Vec::with_capacity(results.len());
    for (orig_idx, result) in results.iter().enumerate() {
        let native_id = result
            .provider_call_id
            .as_ref()
            .or_else(|| call_id_by_logical.get(&result.logical_call_id))
            .map(|id| id.as_str().trim().to_owned())
            .filter(|id| !id.is_empty())
            .ok_or_else(|| XaiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![result.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "cannot encode tool output for `{}` ({}) without native ProviderCallId",
                    result.tool_name, result.logical_call_id
                ),
            })?;
        resolved.push((orig_idx, result, native_id));
    }

    resolved.sort_by_key(|(orig_idx, result, native_id)| {
        let canonical_pos = expected_call_order
            .iter()
            .position(|(expected_logical, expected_native)| {
                *expected_logical == result.logical_call_id
                    || expected_native
                        .as_ref()
                        .is_some_and(|n| n.as_str() == native_id.as_str())
            })
            .unwrap_or(usize::MAX);
        (canonical_pos, *orig_idx)
    });

    let mut emitted_call_ids: HashSet<String> = HashSet::new();
    let mut out = Vec::with_capacity(resolved.len());
    for (_orig_idx, result, native_id) in resolved {
        if !emitted_call_ids.insert(native_id.clone()) {
            continue;
        }
        out.push((native_id, encode_tool_outcome(&result.outcome)));
    }
    Ok(out)
}

/// Encode a canonical [`ToolOutcome`] into an xAI tool result string while preserving
/// RFC-0001 §3.2 non-empty content invariants.
pub fn encode_tool_outcome(outcome: &ToolOutcome) -> String {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut text_segments: Vec<String> = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } => text_segments.push(text.clone()),
                    ContentBlock::Redacted { reason, .. } => {
                        text_segments.push(format!("[redacted: {reason}]"));
                    }
                    ContentBlock::ArtifactRef {
                        blob_ref,
                        media_type,
                        label,
                    } => {
                        let display = label.as_deref().unwrap_or(blob_ref.as_str());
                        text_segments.push(format!("[artifact: {display} ({media_type})]"));
                    }
                    ContentBlock::ImageRef {
                        blob_ref,
                        media_type,
                    } => {
                        text_segments.push(format!("[image_ref: {media_type} {blob_ref}]"));
                    }
                    ContentBlock::Reasoning { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_) => {}
                }
            }
            let joined = text_segments.join("\n");
            if !joined.is_empty() {
                joined
            } else if !output.details_json.is_null() {
                serde_json::to_string(&output.details_json).unwrap_or_else(|_| "{}".to_owned())
            } else if output.is_error {
                "tool execution failed".to_owned()
            } else {
                String::new()
            }
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => {
            let non_empty_msg = if message.trim().is_empty() {
                "tool execution failed"
            } else {
                message.as_str()
            };
            serde_json::to_string(&json!({
                "status": "failed",
                "error_code": error_code,
                "message": non_empty_msg,
                "retryable": retryable,
            }))
            .unwrap_or_else(|_| non_empty_msg.to_owned())
        }
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution denied"
            } else {
                reason.as_str()
            };
            serde_json::to_string(&json!({
                "status": "denied",
                "reason": non_empty,
                "hard_denial": hard_denial,
            }))
            .unwrap_or_else(|_| non_empty.to_owned())
        }
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution cancelled"
            } else {
                reason.as_str()
            };
            serde_json::to_string(&json!({
                "status": "cancelled",
                "reason": non_empty,
                "non_execution_proven": non_execution_proven,
            }))
            .unwrap_or_else(|_| non_empty.to_owned())
        }
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution outcome unknown"
            } else {
                reason.as_str()
            };
            serde_json::to_string(&json!({
                "status": "outcome_unknown",
                "reason": non_empty,
                "last_observed_state": last_observed_state,
            }))
            .unwrap_or_else(|_| non_empty.to_owned())
        }
    }
}
