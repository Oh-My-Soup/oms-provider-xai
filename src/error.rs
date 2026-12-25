//! Error definitions for `oms-provider-xai` (RFC-0001 §4.4 Slot 1, B4, B5, R19).

use std::time::Duration;

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ErrorCodeField, JsonErrorFormat, LogicalCallIdsExhausted, ResponseFrameError, SseUtf8Error,
    StreamReceiverClosed, UnresolvedContribution, WireCallIdConflict, is_retryable_http_status,
    scrub_error_label,
};
pub use oms_provider_support::{
    call_correlation::MalformedCorrelationKind, media::ImageEncodeError,
};
use oms_sdk::SdkError;
use thiserror::Error;

use crate::config::XaiApiDialect;

/// How xAI reports errors in JSON responses and stream frames.
pub(crate) const ERROR_FORMAT: JsonErrorFormat =
    JsonErrorFormat::new(ErrorCodeField::CodeOrNumber).with_text_errors();

/// Typed errors produced by [`crate::XaiProvider`], request encoding, and SSE/JSON parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum XaiError {
    /// RFC-0001 B4: Provider batch contained duplicate, conflicting or missing/empty native
    /// `id`/`call_id`s on host-owned function calls; rejected fail-closed prior to tool execution.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// RFC-0001 6-identity separation violation: request plan's `AuthorizationDomain` does not
    /// match the provider instance's pinned `AuthorizationDomain` (credentials, continuations,
    /// and cache routing keys must never cross distinct authorization domains).
    #[error("authorization domain mismatch: expected `{expected}`, got `{actual}`")]
    AuthorizationDomainMismatch { expected: String, actual: String },

    /// Rejected `cache_routing_key` for `x-grok-conv-id` (e.g., overlaps `secret_handle` or
    /// contains forbidden header control bytes).
    #[error("invalid x-grok-conv-id cache routing key: {0}")]
    InvalidCacheRoutingKey(String),

    /// Checked non-wrapping `LogicalCallId` or `ConnectionEpoch` counter overflow.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// Invalid xAI provider configuration, regional base URL, or forbidden redirect policy.
    #[error("invalid xAI provider config: {0}")]
    InvalidConfig(String),

    /// Per-request sampling parameter is unsupported by the selected xAI model or wire dialect
    /// (`CS-32`).
    #[error(
        "unsupported sampling parameter `{parameter}` for xAI model `{model}` ({dialect}): {reason}"
    )]
    UnsupportedSampling {
        parameter: &'static str,
        model: String,
        dialect: XaiApiDialect,
        reason: String,
    },

    /// HTTP credential broker returned a non-2xx HTTP status code.
    #[error("xAI HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    /// xAI emitted an explicit error event or failed response payload.
    #[error("xAI provider error (code={code:?}): {message}")]
    ProviderError {
        code: Option<String>,
        message: String,
    },

    /// Response payload or SSE byte stream was syntactically or semantically malformed.
    #[error("malformed xAI response payload: {0}")]
    MalformedResponse(String),

    /// A prompt contribution of the plan has no stored text.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Multimodal inline image validation, resolution, or wire encoding failure.
    #[error("image payload encoding failed: {0}")]
    ImageEncode(#[from] ImageEncodeError),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl XaiError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }
}

impl From<LogicalCallIdsExhausted> for XaiError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<SseUtf8Error> for XaiError {
    fn from(error: SseUtf8Error) -> Self {
        Self::MalformedResponse(error.to_string())
    }
}

impl From<StreamReceiverClosed> for XaiError {
    fn from(_: StreamReceiverClosed) -> Self {
        Self::StreamReceiverClosed
    }
}

impl From<WireCallIdConflict> for XaiError {
    fn from(conflict: WireCallIdConflict) -> Self {
        Self::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            logical_call_ids: vec![conflict.logical_call_id],
            native_call_id: Some(scrub_error_label(conflict.call_id.as_str())),
            detail: conflict.to_string(),
        }
    }
}

impl From<ResponseFrameError> for XaiError {
    fn from(error: ResponseFrameError) -> Self {
        match error {
            ResponseFrameError::Transport(error) => Self::Broker(error),
            ResponseFrameError::Utf8(error) => error.into(),
        }
    }
}

impl From<XaiError> for SdkError {
    fn from(err: XaiError) -> Self {
        match err {
            XaiError::Broker(sdk_err) => sdk_err,
            XaiError::Contract(contract_err) => Self::Contract(contract_err),
            XaiError::InvalidConfig(msg) | XaiError::InvalidCacheRoutingKey(msg) => {
                Self::InvalidArgument(msg)
            }
            XaiError::UnsupportedSampling { .. } => Self::InvalidArgument(err.to_string()),
            XaiError::HttpStatus {
                status,
                ref provider_code,
                ref body_excerpt,
                retryable,
                retry_after,
            } => {
                let context_overflow = status == 400
                    && is_xai_context_overflow(provider_code.as_deref(), body_excerpt);
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            XaiError::ProviderError {
                ref code,
                ref message,
            } => {
                let context_overflow = is_xai_context_overflow(code.as_deref(), message);
                let (status, retryable) = if context_overflow {
                    (400, false)
                } else {
                    xai_provider_error_status_and_retryable(code.as_deref(), message)
                };
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after: None,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            XaiError::ImageEncode(ref image_err) => match image_err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(image_err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. }
                | ImageEncodeError::DigestMismatch(_) => {
                    Self::InvalidArgument(image_err.to_string())
                }
            },
            XaiError::AuthorizationDomainMismatch { expected, actual } => Self::CapabilityDenied(
                format!("authorization domain mismatch: expected `{expected}`, got `{actual}`"),
            ),
            XaiError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            XaiError::MalformedNativeCorrelation { .. }
            | XaiError::IdOverflow(_)
            | XaiError::MalformedResponse(_)
            | XaiError::UnresolvedContribution(_)
            | XaiError::Json(_) => Self::Internal(err.to_string()),
        }
    }
}

fn is_xai_context_overflow(code: Option<&str>, message: &str) -> bool {
    let code_matches = code.is_some_and(|raw| {
        let trimmed = raw.trim();
        trimmed.eq_ignore_ascii_case("context_length_exceeded")
            || trimmed.eq_ignore_ascii_case("model_max_prompt_tokens_exceeded")
            || trimmed.eq_ignore_ascii_case("prompt_too_long")
    });
    if code_matches {
        return true;
    }
    // A throttled request is worth a retry, also when its message is about a token limit.
    if xai_provider_error_status_and_retryable(code, "").0 == 429 {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    // Rate-limit throttling errors ("tokens per min" / "rate limit") are not context overflows.
    if lower.contains("tokens per min") || lower.contains("rate limit") {
        return false;
    }
    lower.contains("context_length_exceeded")
        || lower.contains("model_max_prompt_tokens_exceeded")
        || lower.contains("maximum context length")
        || lower.contains("maximum prompt length")
        || lower.contains("prompt is too long")
        || lower.contains("input is too long")
        || lower.contains("exceeds the context window")
        || lower.contains("exceeds the maximum context")
        || lower.contains("exceeds the token limit")
}

fn xai_provider_error_status_and_retryable(code: Option<&str>, message: &str) -> (u16, bool) {
    if let Some(raw) = code.map(str::trim).filter(|text| !text.is_empty()) {
        if let Ok(status @ 400..=599) = raw.parse::<u16>() {
            return (status, is_retryable_http_status(status));
        }
        match raw.to_ascii_lowercase().as_str() {
            "context_length_exceeded"
            | "model_max_prompt_tokens_exceeded"
            | "prompt_too_long"
            | "invalid_request_error"
            | "invalid_argument"
            | "invalid_value"
            | "bad_request" => return (400, false),
            "authentication_error" | "invalid_api_key" | "unauthorized" => return (401, false),
            "permission_denied" | "forbidden" | "insufficient_quota" => return (403, false),
            "not_found"
            | "model_not_found"
            | "previous_response_not_found"
            | "response_not_found" => return (404, false),
            "timeout" | "request_timeout" => return (408, true),
            "rate_limit_exceeded"
            | "rate_limit"
            | "too_many_requests"
            | "resource_exhausted"
            | "tokens_per_minute_limit_exceeded"
            | "requests_per_minute_limit_exceeded" => return (429, true),
            "server_error" | "internal_error" | "internal_server_error" => return (500, true),
            "service_unavailable"
            | "unavailable"
            | "overloaded"
            | "overloaded_error"
            | "engine_overloaded_error" => return (503, true),
            _ => {}
        }
    }
    let lower = message.to_ascii_lowercase();
    if lower.contains("rate limit") || lower.contains("too many requests") {
        return (429, true);
    }
    if lower.contains("overloaded") || lower.contains("temporarily unavailable") {
        return (503, true);
    }
    (500, false)
}
