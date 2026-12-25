//! xAI Grok request encoder supporting both `/v1/chat/completions` and `/v1/responses`
//! dialects, Live Search `search_parameters`, `reasoning_effort`, and strict RFC-0001
//! 6-identity separation for `x-grok-conv-id` and `AuthorizationDomain`
//! (RFC-0001 §4.4 Slot 1, R9–R11, B4).

pub use oms_provider_support::{
    EncodedImageBlock, ImageDetail, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryImagePayloadResolver, encode_tool_outcome,
};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};

mod chat;
mod continuation;
mod images;
mod request;
mod responses;
mod tool_results;

pub use chat::encode_chat_tool_descriptor;
pub use images::{XAI_MAX_REQUEST_IMAGE_BASE64_BYTES, XAI_MAX_REQUEST_IMAGES};
pub use request::{
    EncodeOptions, EncodedXaiRequest, FallbackReason, MAX_XAI_STOP_SEQUENCES,
    RequestReplayStrategy, build_xai_headers, compute_projection_digest, effective_model,
    encode_xai_request, encode_xai_request_with_options, validate_authorization_domain,
};
pub use responses::encode_responses_tool_descriptor;
