//! xAI Grok SSE streaming and JSON response parser supporting both `/v1/chat/completions`
//! and `/v1/responses` wire dialects, chunk-safe multi-byte UTF-8 reassembly,
//! `delta.reasoning_content`, streamed `delta.tool_calls`, Live Search `citations`
//! recorded into durable `ReplayAttachment` metadata, `cached_tokens` / `reasoning_tokens`
//! accounting, and RFC-0001 B4 native tool-call correlation enforcement.

use std::collections::BTreeSet;

use oms_contracts::{
    AuthorizationDomain, ConnectionEpoch, ContentDigest, ExecutionOwner, LogicalCallId,
    ProviderCallId, ProviderItemId, ProviderTurnResult, ReplayCompatibilityKey, TokenUsage, TurnId,
};
pub use oms_provider_support::{
    ThinkingCallback, is_sse_response, parse_chat_token_usage as parse_token_usage,
};
use serde::{Deserialize, Serialize};

use crate::config::XaiApiDialect;

mod chat;
mod finish;
mod responses;
mod stream;

pub(crate) use finish::StagedTurnOutcome;
pub(crate) use stream::{XaiFrameParser, parse_xai_body_staged};
pub use stream::{parse_xai_body, parse_xai_sse_chunks, parse_xai_stream};

/// Contextual metadata needed to mint durable [`oms_contracts::ReplayAttachment`]s and ephemeral
/// [`oms_contracts::Continuation`]s during xAI response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub dialect: XaiApiDialect,
    pub connection_epoch: ConnectionEpoch,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    /// Injection IDs of the contributions that the server has after the request.
    pub delivered_injection_ids: BTreeSet<String>,
    pub authorization_domain: AuthorizationDomain,
    pub now_unix_ms: u64,
    pub continuation_ttl_ms: Option<u64>,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: Option<ProviderCallId>,
    pub provider_item_id: Option<ProviderItemId>,
    pub execution_owner: ExecutionOwner,
    pub tool_name: String,
}

/// Structured durable payload hashed to derive [`oms_contracts::ReplayAttachment::payload_ref`] for xAI turns,
/// committing to Live Search `citations`, `authorization_domain`, and tool-call correlations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiReplayPayload {
    pub response_id: Option<String>,
    pub dialect: XaiApiDialect,
    pub authorization_domain: AuthorizationDomain,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub encoding_rev: String,
    pub has_reasoning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_digest: Option<ContentDigest>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<String>,
    pub correlations: Vec<XaiCallCorrelation>,
}

/// Enriched xAI turn outcome exposing Live Search `citations` and the exact durable
/// [`XaiReplayPayload`] committed inside [`ProviderTurnResult::replay_attachments`].
#[derive(Debug, Clone, PartialEq)]
pub struct XaiTurnOutcome {
    /// Canonical OMS v2 provider turn result.
    pub turn: ProviderTurnResult,
    /// Deduplicated Live Search citation URLs observed on this turn.
    pub citations: Vec<String>,
    /// Token usage of empty replies that were retried within this turn. It is not in
    /// [`Self::turn`]`::usage`, which is the size of the current context.
    pub discarded_empty_usage: Option<TokenUsage>,
    /// Durable replay payload whose SHA-256 digest matches the produced [`oms_contracts::ReplayAttachment`].
    pub replay_payload: Option<XaiReplayPayload>,
}
