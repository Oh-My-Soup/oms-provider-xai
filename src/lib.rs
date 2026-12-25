//! `oms-provider-xai` — xAI Grok API Provider for OMS v2 (Slot 1,
//! RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Regional Endpoint Resolution**: Supports `Default` (`https://api.x.ai/v1`),
//!   `UsEast1` (`https://us-east-1.api.x.ai/v1`), `EuWest1` (`https://eu-west-1.api.x.ai/v1`),
//!   and validated `Custom` base URLs, faithfully matching upstream `xai-base-url.ts`
//!   (including preventing official `xai-oauth` credentials from being redirected by `XAI_BASE_URL`).
//! - **Dual Wire Dialects**: Supports both `/v1/chat/completions` and `/v1/responses`.
//! - **RFC-0001 6-Identity Separation**: Emits `x-grok-conv-id` strictly and exclusively
//!   from `ProviderRequestPlan::cache_routing_key` (never deriving it from `SecretHandleId`
//!   or merging credentials/continuations across distinct `AuthorizationDomain`s).
//! - **Brokered HTTP & Credential Isolation (`R19`, `B5`)**: Uses exclusively
//!   [`oms_sdk::HttpCredentialBroker`] + opaque [`oms_contracts::SecretHandleId`]
//!   with redacted `Debug` output and [`oms_contracts::RedirectPolicy::DenyAll`] by default.
//! - **Chunk-Safe Multi-Byte UTF-8 SSE Streaming & B4 Correlation**: Streams
//!   `delta.reasoning_content`, `delta.content`, chunked `delta.tool_calls`, Live Search
//!   `citations` (committed into durable `ReplayAttachment` metadata), and
//!   `cached_tokens` / `reasoning_tokens` while rejecting duplicate/conflicting/empty native
//!   call IDs fail-closed.
//! - **Continuations**: A Responses request sends only what the server does not have, and falls
//!   back once to the full history when the server lost the previous response.
//! - **Refusal Isolation**: A refused or content-filtered turn returns no content, tool calls,
//!   replay attachments or continuation.
//! - **Pre-Delta Transient & Empty-Completion Retries (`R9`, `R13`)**: Retries transient HTTP
//!   statuses (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`, honoring `Retry-After`),
//!   pre-response lost connections (`is_retryable_sdk_error`), and benign empty completions
//!   strictly before any assistant delta is emitted downstream.
//! - **Native Multimodal `ImageRef` Wire Encoding**: Resolves and base64-encodes supported
//!   raster images (`image/png`, `image/jpeg`, `image/webp`) into `image_url` (Chat Completions) /
//!   `input_image` (Responses) wire blocks when an [`ImagePayloadResolver`] is configured,
//!   degrading images that are missing, empty, of an unsupported type or over the size and count
//!   limits of a request to `[image_ref: ...]` placeholder text. With a resolver and a supported
//!   type, digest mismatches and non-content-addressed refs fail closed.
//! - **`ModelRequestOptions`**: Implements [`oms_sdk::Provider::stream_turn_with_options`]
//!   mapping supported `SamplingParams` (`temperature`, `top_p`, `max_tokens`/`max_output_tokens`,
//!   `top_k` on Responses, and up to 4 `stop` sequences on non-reasoning Chat Completions models)
//!   and `ServiceTier` onto wire requests while keeping `stream_turn` 100% backwards-compatible.
//! - **Error Text**: Upstream error text is scrubbed of credential patterns and size limited.

#![forbid(unsafe_code)]

pub mod config;
pub mod encode;
pub mod error;
pub mod model_rules;
pub mod parse;
pub mod provider;

pub use config::{
    AtomicEpochProvider, Clock, DEFAULT_COMPAT_CLASS, DEFAULT_CONTINUATION_TTL_MS,
    DEFAULT_ENCODING_REV, DEFAULT_TIMEOUT_MS, EpochProvider, EpochSnapshot, FixedClock,
    LiveSearchConfig, LiveSearchMode, LogicalCallIdAllocator, PROVIDER_ID, PROVIDER_MODULE_ID,
    PROVIDER_VERSION, RetryPolicy, StaticEpochProvider, SystemClock,
    XAI_CHAT_COMPLETIONS_API_FAMILY, XAI_CONVERSATION_HEADER, XAI_DEFAULT_BASE_URL,
    XAI_EU_WEST_1_BASE_URL, XAI_RESPONSES_API_FAMILY, XAI_US_EAST_1_BASE_URL, XaiApiDialect,
    XaiAuthMode, XaiConfig, XaiReasoningEffort, XaiRegion, resolve_xai_base_url,
    resolve_xai_endpoint,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedImageBlock, EncodedXaiRequest, FallbackReason,
    ImageDetail, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryContributionResolver, InMemoryImagePayloadResolver, MAX_XAI_STOP_SEQUENCES,
    RequestReplayStrategy, XAI_MAX_REQUEST_IMAGE_BASE64_BYTES, XAI_MAX_REQUEST_IMAGES,
    build_xai_headers, compute_projection_digest, effective_model, encode_chat_tool_descriptor,
    encode_responses_tool_descriptor, encode_tool_outcome, encode_xai_request,
    encode_xai_request_with_options, validate_authorization_domain,
};
pub use error::{MalformedCorrelationKind, XaiError};
pub use model_rules::{ModelCapabilities, model_family, model_supports_stop};
pub use oms_contracts::ProviderEvent as ProviderStreamEvent;
pub use oms_sdk::Provider as ModelProvider;
pub use parse::{
    ParseContext, ThinkingCallback, XaiCallCorrelation, XaiReplayPayload, XaiTurnOutcome,
    is_sse_response, parse_token_usage, parse_xai_body, parse_xai_sse_chunks, parse_xai_stream,
};
pub use provider::{XaiProvider, is_continuation_expired_http_error};
