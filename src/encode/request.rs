//! Request options, headers, projection digest and the entry points for both dialects.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use oms_contracts::{
    BlobRef, ConnectionEpoch, ContentDigest, ModelRequestOptions, ProviderRequestPlan,
    ReplayCompatibilityKey, ServiceTier,
};
use oms_provider_support::{
    AllowedImageMime, EncodedImageBlock, ImageEncodeError, ImagePayloadResolver,
    full_history_call_ids, native_call_ids, resolve_and_encode_image_ref,
    resolve_request_contributions, scrub_error_label, validate_image_media_type,
};
use oms_sdk::ContributionResolver;
use serde_json::{Value, json};

use super::{
    chat::encode_chat_completions_body,
    continuation::{ContinuationEval, evaluate_continuation},
    responses::{ResponsesInput, encode_responses_body},
};
use crate::{
    config::{PROVIDER_VERSION, XAI_CONVERSATION_HEADER, XaiApiDialect, XaiConfig},
    error::XaiError,
};

/// Options controlling xAI request encoding.
pub struct EncodeOptions<'a> {
    pub now_unix_ms: u64,
    pub expected_connection_epoch: Option<ConnectionEpoch>,
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    /// Optional resolver for multimodal [`oms_contracts::ContentBlock::ImageRef`] payloads.
    pub image_resolver: Option<&'a dyn ImagePayloadResolver>,
    /// Optional model request options (sampling parameters, service tier, cache retention).
    pub model_options: Option<&'a ModelRequestOptions>,
    /// Send the full history even if the plan has a valid continuation.
    pub force_full_history_fallback: bool,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new(now_unix_ms: u64) -> Self {
        Self {
            now_unix_ms,
            expected_connection_epoch: None,
            contribution_resolver: None,
            image_resolver: None,
            model_options: None,
            force_full_history_fallback: false,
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

    /// Supply an [`ImagePayloadResolver`] used to resolve and base64-encode canonical
    /// [`oms_contracts::ContentBlock::ImageRef`] blocks into native xAI wire blocks.
    pub const fn with_image_resolver(mut self, resolver: &'a dyn ImagePayloadResolver) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Attach [`ModelRequestOptions`] (`SamplingParams`, `ServiceTier`, `CacheRetention`).
    pub const fn with_model_options(mut self, model_options: &'a ModelRequestOptions) -> Self {
        self.model_options = Some(model_options);
        self
    }

    pub const fn with_force_full_history_fallback(mut self, force: bool) -> Self {
        self.force_full_history_fallback = force;
        self
    }
}

/// Maximum number of `stop` sequences accepted by xAI Chat Completions.
pub const MAX_XAI_STOP_SEQUENCES: usize = 4;

/// Format an explicit text placeholder when an inline image cannot be encoded.
pub(super) fn image_placeholder_text(blob_ref: &BlobRef, media_type: &str) -> String {
    let clean_mime: String = scrub_error_label(media_type)
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    format!("[image_ref: {clean_mime} {blob_ref}]")
}

/// Resolve and encode a canonical [`oms_contracts::ContentBlock::ImageRef`] when an
/// [`ImagePayloadResolver`] is attached, degrading missing payloads, unsupported media types
/// (including `image/gif` and non-raster types), empty payloads, and oversized payloads (>20 MiB)
/// to `Ok(None)` so callers emit an explicit `[image_ref: ...]` text placeholder instead of
/// wedging subsequent turns of the session.
///
/// Integrity failures ([`ImageEncodeError::NotContentAddressed`] and
/// [`ImageEncodeError::DigestMismatch`]) remain fail-closed errors (`CS-34`).
pub(super) fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    image_resolver: Option<&dyn ImagePayloadResolver>,
) -> Result<Option<EncodedImageBlock>, XaiError> {
    let Some(resolver) = image_resolver else {
        return Ok(None);
    };
    match validate_image_media_type(media_type) {
        Ok(AllowedImageMime::Png | AllowedImageMime::Jpeg | AllowedImageMime::Webp) => {}
        Ok(AllowedImageMime::Gif) | Err(ImageEncodeError::UnsupportedMediaType { .. }) => {
            return Ok(None);
        }
        Err(other) => return Err(XaiError::ImageEncode(other)),
    }
    match resolve_and_encode_image_ref(blob_ref, media_type, resolver, None) {
        Ok(encoded) => Ok(Some(encoded)),
        Err(
            ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. },
        ) => Ok(None),
        Err(
            err @ (ImageEncodeError::NotContentAddressed { .. }
            | ImageEncodeError::DigestMismatch(_)),
        ) => Err(XaiError::ImageEncode(err)),
    }
}

/// Map a [`ServiceTier`] hint to xAI's native `service_tier` wire token.
///
/// xAI supports `"priority"` (for [`ServiceTier::Fast`] / [`ServiceTier::UltraFast`]) and
/// standard `"default"` serving (omitted for [`ServiceTier::Default`] / [`ServiceTier::Slow`]).
pub(super) const fn wire_service_tier(tier: ServiceTier) -> Option<&'static str> {
    match tier {
        ServiceTier::Fast | ServiceTier::UltraFast => Some("priority"),
        ServiceTier::Default | ServiceTier::Slow => None,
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
    /// The continuation does not say which contributions the server has.
    UnknownContributions,
    AcknowledgedPrefixMismatch,
    ProjectionDigestMismatch,
    EmptyDelta,
    /// The transcript has replies that are newer than the continuation.
    StaleTurnLag,
    /// A new tool result belongs to a call without a native ID.
    MissingNativeCallId,
    /// The server no longer has the previous response.
    ResponseLost,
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
    /// Injection IDs of the contributions that the server has after this request, for
    /// `Continuation::delivered_injection_ids`.
    pub delivered_injection_ids: BTreeSet<String>,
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

/// Deterministically compute the projection digest for `covered_entries` under [`XaiConfig`],
/// explicitly binding `plan.authorization_domain` so continuations and attachments cannot
/// cross distinct authorization domains.
pub fn compute_projection_digest(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> Result<ContentDigest, XaiError> {
    Ok(oms_provider_support::compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for_model(
            &plan.authorization_domain,
            effective_model(config, plan),
        )?,
        [
            ("authorization_domain", json!(plan.authorization_domain)),
            ("dialect", json!(config.dialect)),
            ("model", json!(effective_model(config, plan))),
            ("instructions_override", json!(config.instructions_override)),
            ("reasoning_effort", json!(config.reasoning_effort)),
            ("search_parameters", json!(config.search_parameters)),
        ],
    ))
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
    if let Some(model_options) = options.model_options {
        model_options.validate()?;
    }

    let endpoint_url = config.resolved_endpoint_url()?;
    let compatibility_key = config
        .compatibility_key_for_model(&plan.authorization_domain, effective_model(config, plan))?;
    let headers = build_xai_headers(config, plan)?;
    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries)?;

    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    let evaluation = match config.dialect {
        XaiApiDialect::ChatCompletions => {
            ContinuationEval::Fallback(FallbackReason::ChatCompletionsDialect)
        }
        XaiApiDialect::Responses => evaluate_continuation(config, plan, options)?,
    };
    let (strategy, previous_response_id, delta_start) = match evaluation {
        ContinuationEval::Valid {
            previous_response_id,
            delta_start,
        } => (
            RequestReplayStrategy::Continuation,
            Some(previous_response_id),
            delta_start,
        ),
        ContinuationEval::Fallback(reason) => (
            RequestReplayStrategy::FullCanonicalReplay { reason },
            None,
            0,
        ),
    };

    let call_id_by_logical = if strategy == RequestReplayStrategy::Continuation {
        native_call_ids(&plan.messages)
    } else {
        // Calls of providers without native IDs get an ID for this request only.
        full_history_call_ids(&plan.messages)?
    };

    let delivered_injection_ids = plan
        .continuation
        .as_ref()
        .filter(|_| strategy == RequestReplayStrategy::Continuation)
        .and_then(|continuation| continuation.delivered_injection_ids.as_ref());
    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        delivered_injection_ids,
    )?;

    let body = match config.dialect {
        XaiApiDialect::ChatCompletions => encode_chat_completions_body(
            config,
            plan,
            &contributions,
            &call_id_by_logical,
            options.image_resolver,
            options.model_options,
        )?,
        XaiApiDialect::Responses => encode_responses_body(
            config,
            plan,
            &ResponsesInput {
                previous_response_id,
                delta_start,
                contributions: &contributions,
                image_resolver: options.image_resolver,
                model_options: options.model_options,
            },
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
        delivered_injection_ids: contributions.delivered_injection_ids,
    })
}
