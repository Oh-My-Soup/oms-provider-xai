//! Error definitions for `oms-provider-xai` (RFC-0001 §4.4 Slot 1, B4, B5, R19).

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ErrorCodeField, JsonErrorFormat, LogicalCallIdsExhausted, ResponseFrameError, SseUtf8Error,
    UnresolvedContribution, WireCallIdConflict, scrub_error_label,
};
pub use oms_provider_support::{
    call_correlation::MalformedCorrelationKind, media::ImageEncodeError,
};
use oms_sdk::SdkError;
use thiserror::Error;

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

    /// HTTP credential broker returned a non-2xx HTTP status code.
    #[error("xAI HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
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
            other => Self::Internal(other.to_string()),
        }
    }
}
