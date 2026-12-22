//! xAI Grok SSE streaming and JSON response parser supporting both `/v1/chat/completions`
//! and `/v1/responses` wire dialects, chunk-safe multi-byte UTF-8 reassembly,
//! `delta.reasoning_content`, streamed `delta.tool_calls`, Live Search `citations`
//! recorded into durable `ReplayAttachment` metadata, `cached_tokens` / `reasoning_tokens`
//! accounting, and RFC-0001 B4 native tool-call correlation enforcement.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use oms_contracts::{
    AuthorizationDomain, BlobRef, ConnectionEpoch, ContentBlock, ContentDigest, Continuation,
    ExecutionOwner, LogicalCallId, ModuleId, PROVIDER_ATTACHMENT_VERSION, ProviderCallId,
    ProviderEvent, ProviderFinishReason, ProviderItemId, ProviderTurnResult, ReplayAttachment,
    ReplayCompatibilityKey, ReplayMode, TokenUsage, ToolCallSpec, TurnId,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID, XaiApiDialect},
    error::{MalformedCorrelationKind, XaiError},
    scrub::{scrub_error_label, scrub_error_message},
};

/// Optional callback invoked with live reasoning deltas (`delta.reasoning_content` /
/// Responses reasoning deltas).
pub type ThinkingCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Contextual metadata needed to mint durable [`ReplayAttachment`]s and ephemeral
/// [`Continuation`]s during xAI response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub dialect: XaiApiDialect,
    pub connection_epoch: ConnectionEpoch,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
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

/// Structured durable payload hashed to derive [`ReplayAttachment::payload_ref`] for xAI turns,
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
    /// Durable replay payload whose SHA-256 digest matches the produced [`ReplayAttachment`].
    pub replay_payload: Option<XaiReplayPayload>,
}

/// Determine whether an HTTP response should be parsed as Server-Sent Events (SSE)
/// versus non-streaming JSON fallback.
pub fn is_sse_response(headers: &BTreeMap<String, String>, body: &[u8]) -> bool {
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("content-type") {
            let lower = value.to_ascii_lowercase();
            if lower.contains("text/event-stream") {
                return true;
            }
            if lower.contains("application/json") {
                return false;
            }
        }
    }
    let rest = body.trim_ascii_start();
    !rest.starts_with(b"{")
        && (rest.starts_with(b"event:") || rest.starts_with(b"data:") || rest.starts_with(b":"))
}

// ============================================================================
// Chunk-Safe Multi-Byte UTF-8 Incremental SSE Decoder
// ============================================================================

/// A decoded SSE event frame carrying an optional `event:` type and joined `data:` payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental SSE byte-chunk decoder that safely buffers incomplete multi-byte UTF-8
/// code points across arbitrary chunk splits (up to 3 trailing bytes) and emits complete
/// [`SseFrame`]s.
#[derive(Debug, Default)]
pub struct Utf8SseDecoder {
    pending_utf8: Vec<u8>,
    line_buf: String,
    pending_cr: bool,
    current_event: Option<String>,
    current_data_lines: Vec<String>,
}

impl Utf8SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed an arbitrary raw byte chunk, returning all complete [`SseFrame`]s decoded so far.
    #[expect(
        clippy::indexing_slicing,
        reason = "`offset` and `offset + valid_up_to` never exceed `slice.len()`"
    )]
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, XaiError> {
        let mut frames = Vec::new();
        if chunk.is_empty() {
            return Ok(frames);
        }

        let mut owned_combined: Vec<u8>;
        let slice: &[u8] = if self.pending_utf8.is_empty() {
            chunk
        } else {
            owned_combined = std::mem::take(&mut self.pending_utf8);
            owned_combined.extend_from_slice(chunk);
            &owned_combined
        };

        let mut offset = 0usize;
        while offset < slice.len() {
            match std::str::from_utf8(&slice[offset..]) {
                Ok(valid) => {
                    self.ingest_str(valid, &mut frames);
                    offset = slice.len();
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_str = std::str::from_utf8(&slice[offset..offset + valid_up_to])
                            .map_err(|error| {
                            XaiError::MalformedResponse(format!("UTF-8 decode error: {error}"))
                        })?;
                        self.ingest_str(valid_str, &mut frames);
                        offset += valid_up_to;
                    }
                    if err.error_len().is_none() {
                        // Incomplete multi-byte UTF-8 code point split at chunk boundary: hold back.
                        self.pending_utf8.extend_from_slice(&slice[offset..]);
                        break;
                    }
                    return Err(XaiError::MalformedResponse(format!(
                        "SSE stream contains invalid UTF-8 byte sequence at offset {offset}"
                    )));
                }
            }
        }

        Ok(frames)
    }

    /// Finalize the SSE stream at EOF, failing on truncated trailing UTF-8 bytes and
    /// flushing any final unterminated frame.
    pub fn finish(&mut self) -> Result<Vec<SseFrame>, XaiError> {
        if !self.pending_utf8.is_empty() {
            return Err(XaiError::MalformedResponse(format!(
                "SSE stream ended with {} truncated UTF-8 trailing byte(s)",
                self.pending_utf8.len()
            )));
        }

        let mut frames = Vec::new();
        if self.pending_cr {
            self.pending_cr = false;
            self.flush_line(&mut frames);
        }
        if !self.line_buf.is_empty() {
            self.flush_line(&mut frames);
        }
        if !self.current_data_lines.is_empty() {
            frames.push(SseFrame {
                event: self.current_event.take(),
                data: std::mem::take(&mut self.current_data_lines).join("\n"),
            });
        }
        Ok(frames)
    }

    fn ingest_str(&mut self, text: &str, out_frames: &mut Vec<SseFrame>) {
        for ch in text.chars() {
            if self.pending_cr {
                self.pending_cr = false;
                if ch == '\n' {
                    self.flush_line(out_frames);
                    continue;
                }
                self.flush_line(out_frames);
            }
            match ch {
                '\r' => {
                    self.pending_cr = true;
                }
                '\n' => {
                    self.flush_line(out_frames);
                }
                other => {
                    self.line_buf.push(other);
                }
            }
        }
    }

    fn flush_line(&mut self, out_frames: &mut Vec<SseFrame>) {
        let line = std::mem::take(&mut self.line_buf);
        if line.is_empty() {
            if self.current_data_lines.is_empty() {
                self.current_event = None;
            } else {
                out_frames.push(SseFrame {
                    event: self.current_event.take(),
                    data: std::mem::take(&mut self.current_data_lines).join("\n"),
                });
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.current_event = Some(rest.trim().to_owned());
        } else if let Some(rest) = line.strip_prefix("data:") {
            self.current_data_lines
                .push(rest.strip_prefix(' ').unwrap_or(rest).to_owned());
        }
    }
}

// ============================================================================
// Unified xAI SSE & JSON Response Parsing (`ChatCompletions` + `Responses`)
// ============================================================================

#[derive(Debug, Clone)]
struct PendingToolCall {
    logical_call_id: LogicalCallId,
    raw_call_id: Option<String>,
    raw_item_id: Option<String>,
    tool_name: String,
    arguments_buf: String,
    final_arguments: Option<String>,
}

#[derive(Debug, Default)]
struct XaiStreamAccumulator {
    acknowledged: bool,
    response_id: Option<String>,
    finish_reason_raw: Option<String>,
    usage: Option<TokenUsage>,
    reasoning_buf: String,
    text_buf: String,
    citations: Vec<String>,
    tool_calls: BTreeMap<usize, PendingToolCall>,
    item_id_to_index: HashMap<String, usize>,
    refusal_buf: String,
    had_refusal: bool,
    seen_any_frame: bool,
}

impl XaiStreamAccumulator {
    fn next_tool_index(&self) -> usize {
        self.tool_calls
            .keys()
            .next_back()
            .map_or(0, |last| last + 1)
    }

    fn push_citation(&mut self, url: &str) {
        let trimmed = url.trim();
        if !trimmed.is_empty() && !self.citations.iter().any(|existing| existing == trimmed) {
            self.citations.push(trimmed.to_owned());
        }
    }

    /// Record a `refusal` content part. The same part arrives again in the final response
    /// object, so the text is kept only when none was collected yet.
    fn ingest_refusal_part(&mut self, part: &Value) {
        if part.get("type").and_then(Value::as_str) != Some("refusal") {
            return;
        }
        self.had_refusal = true;
        if self.refusal_buf.is_empty() {
            if let Some(refusal) = part
                .get("refusal")
                .or_else(|| part.get("text"))
                .and_then(Value::as_str)
            {
                self.refusal_buf.push_str(refusal);
            }
        }
    }

    /// Map an incomplete Responses object to the Chat Completions finish reason names.
    fn ingest_incomplete_reason(&mut self, response: &Value, is_incomplete_event: bool) {
        let status = response.get("status").and_then(Value::as_str);
        let reason = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str);
        if reason == Some("content_filter") || status == Some("content_filter") {
            self.finish_reason_raw = Some("content_filter".to_owned());
        } else if is_incomplete_event || status == Some("incomplete") {
            self.finish_reason_raw = Some("length".to_owned());
        }
    }

    fn ingest_citations_value(&mut self, val: &Value) {
        if let Some(arr) = val.as_array() {
            for item in arr {
                if let Some(text) = item.as_str() {
                    self.push_citation(text);
                } else if let Some(url) = item
                    .get("url")
                    .or_else(|| item.get("uri"))
                    .and_then(Value::as_str)
                {
                    self.push_citation(url);
                }
            }
        }
    }
}

/// Parse an xAI SSE stream split across arbitrary raw byte chunks (safely reassembling
/// multi-byte UTF-8 sequences across chunk boundaries) for either `ChatCompletions` or
/// `Responses` dialect.
pub async fn parse_xai_sse_chunks<'a, I>(
    chunks: I,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<XaiTurnOutcome, XaiError>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut decoder = Utf8SseDecoder::new();
    let mut acc = XaiStreamAccumulator::default();
    let mut done = false;

    for chunk in chunks {
        let frames = decoder.push_bytes(chunk)?;
        for frame in frames {
            let is_done = match ctx.dialect {
                XaiApiDialect::ChatCompletions => {
                    process_chat_sse_frame(&frame, &mut acc, ctx, id_alloc, event_tx, thinking_cb)
                        .await?
                }
                XaiApiDialect::Responses => {
                    process_responses_sse_frame(
                        &frame,
                        &mut acc,
                        ctx,
                        id_alloc,
                        event_tx,
                        thinking_cb,
                    )
                    .await?
                }
            };
            if is_done {
                done = true;
                break;
            }
        }
        if done {
            break;
        }
    }

    if !done {
        let trailing_frames = decoder.finish()?;
        for frame in trailing_frames {
            let is_done = match ctx.dialect {
                XaiApiDialect::ChatCompletions => {
                    process_chat_sse_frame(&frame, &mut acc, ctx, id_alloc, event_tx, thinking_cb)
                        .await?
                }
                XaiApiDialect::Responses => {
                    process_responses_sse_frame(
                        &frame,
                        &mut acc,
                        ctx,
                        id_alloc,
                        event_tx,
                        thinking_cb,
                    )
                    .await?
                }
            };
            if is_done {
                break;
            }
        }
    }

    if !acc.seen_any_frame {
        return Err(XaiError::MalformedResponse(
            "xAI SSE stream contained zero data frames".to_owned(),
        ));
    }

    finalize_xai_turn(acc, ctx, event_tx).await
}

/// Parse a complete xAI SSE byte payload.
pub async fn parse_xai_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<XaiTurnOutcome, XaiError> {
    parse_xai_sse_chunks(
        std::iter::once(sse_bytes),
        ctx,
        id_alloc,
        event_tx,
        thinking_cb,
    )
    .await
}

/// Parse a non-streaming xAI JSON response (`application/json`) for either wire dialect.
pub async fn parse_xai_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<XaiTurnOutcome, XaiError> {
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        XaiError::MalformedResponse(format!("invalid xAI JSON response body: {error}"))
    })?;

    if !payload.is_object() {
        return Err(XaiError::MalformedResponse(
            "expected top-level JSON object for xAI body".to_owned(),
        ));
    }

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) = extract_error_fields(payload.get("error"), "xAI API error");
        return Err(XaiError::ProviderError { code, message });
    }

    let mut acc = XaiStreamAccumulator {
        seen_any_frame: true,
        ..XaiStreamAccumulator::default()
    };

    match ctx.dialect {
        XaiApiDialect::ChatCompletions => {
            ingest_chat_chunk(&payload, &mut acc, ctx, id_alloc, event_tx, thinking_cb).await?;
        }
        XaiApiDialect::Responses => {
            ingest_responses_object(&payload, &mut acc, ctx, id_alloc, event_tx, thinking_cb)
                .await?;
        }
    }

    finalize_xai_turn(acc, ctx, event_tx).await
}

// ============================================================================
// Chat Completions Wire Parser
// ============================================================================

async fn process_chat_sse_frame(
    frame: &SseFrame,
    acc: &mut XaiStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<bool, XaiError> {
    let trimmed = frame.data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        acc.seen_any_frame = true;
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        XaiError::MalformedResponse(format!("invalid xAI Chat SSE JSON frame: {error}"))
    })?;
    acc.seen_any_frame = true;

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) = extract_error_fields(payload.get("error"), "xAI Chat SSE error");
        return Err(XaiError::ProviderError { code, message });
    }

    ingest_chat_chunk(&payload, acc, ctx, id_alloc, event_tx, thinking_cb).await?;
    Ok(false)
}

async fn ingest_chat_chunk(
    payload: &Value,
    acc: &mut XaiStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), XaiError> {
    if acc.response_id.is_none() {
        if let Some(id) = payload
            .get("id")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
        {
            acc.response_id = Some(id.to_owned());
        }
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;

    if let Some(citations) = payload.get("citations") {
        acc.ingest_citations_value(citations);
    }

    if let Some(usage) = payload.get("usage").and_then(parse_token_usage) {
        acc.usage = Some(usage);
    }

    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if let Some(citations) = choice.get("citations") {
                acc.ingest_citations_value(citations);
            }
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
            {
                acc.finish_reason_raw = Some(fr.to_owned());
            }
            if let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) {
                if let Some(citations) = delta.get("citations") {
                    acc.ingest_citations_value(citations);
                }
                ingest_chat_delta(acc, delta, id_alloc, event_tx, thinking_cb).await?;
            }
        }
    }

    Ok(())
}

async fn ingest_chat_delta(
    acc: &mut XaiStreamAccumulator,
    obj: &Value,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), XaiError> {
    if let Some(refusal) = obj.get("refusal").and_then(Value::as_str) {
        if !refusal.is_empty() {
            acc.refusal_buf.push_str(refusal);
            acc.had_refusal = true;
        }
    }

    // 1. xAI Grok `delta.reasoning_content` (and fallback `delta.reasoning`).
    let reasoning_delta = obj
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .or_else(|| {
            obj.get("reasoning")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        });

    if let Some(r_delta) = reasoning_delta {
        emit_thinking_delta(acc, r_delta, event_tx, thinking_cb).await?;
    }

    // 2. Visible `delta.content`.
    if let Some(content_str) = obj.get("content").and_then(Value::as_str) {
        if !content_str.is_empty() {
            acc.text_buf.push_str(content_str);
            send_event(
                event_tx,
                ProviderEvent::TextDelta {
                    delta: content_str.to_owned(),
                },
            )
            .await?;
        }
    } else if let Some(parts) = obj.get("content").and_then(Value::as_array) {
        for part in parts {
            let part_type = part.get("type").and_then(Value::as_str).unwrap_or("text");
            match part_type {
                "thinking" | "reasoning" => {
                    if let Some(text) = part
                        .get("thinking")
                        .or_else(|| part.get("text"))
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                    {
                        emit_thinking_delta(acc, text, event_tx, thinking_cb).await?;
                    }
                }
                "refusal" => {
                    if let Some(refusal) = part
                        .get("refusal")
                        .or_else(|| part.get("text"))
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                    {
                        acc.refusal_buf.push_str(refusal);
                        acc.had_refusal = true;
                    }
                }
                _ => {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            acc.text_buf.push_str(text);
                            send_event(
                                event_tx,
                                ProviderEvent::TextDelta {
                                    delta: text.to_owned(),
                                },
                            )
                            .await?;
                        }
                    }
                }
            }
        }
    }

    // 3. Streamed `delta.tool_calls` reassembled by `index`.
    if let Some(tc_arr) = obj.get("tool_calls").and_then(Value::as_array) {
        for (arr_pos, tc_item) in tc_arr.iter().enumerate() {
            let index = tc_item
                .get("index")
                .and_then(Value::as_u64)
                .map_or(Ok(arr_pos), wire_index)?;
            let raw_id = tc_item
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let fn_obj = tc_item.get("function");
            let fn_name = fn_obj
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let fn_args_delta = fn_obj
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("");

            let logical_id = if let Some(existing) = acc.tool_calls.get_mut(&index) {
                let existing_id = existing
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                let incoming_id = raw_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                match (existing_id, incoming_id) {
                    (Some(ex), Some(inc)) if ex != inc => {
                        return Err(XaiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::ConflictingCallId,
                            logical_call_ids: vec![existing.logical_call_id],
                            native_call_id: Some(scrub_error_label(inc)),
                            detail: format!(
                                "streamed tool_calls[{index}] ({}) supplied conflicting native id `{}` (previously `{}`); batch rejected before execution",
                                existing.logical_call_id,
                                scrub_error_label(inc),
                                scrub_error_label(ex)
                            ),
                        });
                    }
                    (None, Some(inc)) => {
                        existing.raw_call_id = Some(inc.to_owned());
                    }
                    _ => {}
                }
                if !fn_name.is_empty() {
                    if existing.tool_name.is_empty() {
                        fn_name.clone_into(&mut existing.tool_name);
                    } else {
                        // Preserve clean streamed name accumulation (including repeated
                        // single-character or token deltas like `"a"` + `"a"` -> `"aa"`),
                        // while only skipping an exact repeat of the full name when the
                        // server re-sent the matching call `id` or arguments have already
                        // started streaming for a multi-char function name.
                        let is_redundant_full_name_repeat = existing.tool_name == fn_name
                            && (incoming_id.is_some()
                                || (fn_name.len() > 1
                                    && (!existing.arguments_buf.is_empty()
                                        || !fn_args_delta.is_empty())));
                        if !is_redundant_full_name_repeat {
                            existing.tool_name.push_str(fn_name);
                        }
                    }
                }
                existing.arguments_buf.push_str(fn_args_delta);
                existing.logical_call_id
            } else {
                let logical_call_id = id_alloc.allocate()?;
                acc.tool_calls.insert(
                    index,
                    PendingToolCall {
                        logical_call_id,
                        raw_call_id: raw_id,
                        raw_item_id: None,
                        tool_name: fn_name.to_owned(),
                        arguments_buf: fn_args_delta.to_owned(),
                        final_arguments: None,
                    },
                );
                logical_call_id
            };

            if !fn_args_delta.is_empty() {
                send_event(
                    event_tx,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id: logical_id,
                        delta_json: fn_args_delta.to_owned(),
                    },
                )
                .await?;
            }
        }
    }

    Ok(())
}

// ============================================================================
// Responses (`/v1/responses`) Wire Parser
// ============================================================================

async fn process_responses_sse_frame(
    frame: &SseFrame,
    acc: &mut XaiStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<bool, XaiError> {
    let trimmed = frame.data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        acc.seen_any_frame = true;
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        XaiError::MalformedResponse(format!("invalid xAI Responses SSE JSON frame: {error}"))
    })?;
    acc.seen_any_frame = true;

    let event_type = payload
        .get("type")
        .and_then(Value::as_str)
        .or(frame.event.as_deref())
        .unwrap_or("");

    if let Some(citations) = payload.get("citations") {
        acc.ingest_citations_value(citations);
    }

    match event_type {
        "error" => {
            let (code, message) = extract_error_fields(
                payload.get("error").or(Some(&payload)),
                "xAI Responses SSE error",
            );
            return Err(XaiError::ProviderError { code, message });
        }
        "response.failed" => {
            let err_val = payload
                .pointer("/response/error")
                .or_else(|| payload.get("error"));
            let (code, message) = extract_error_fields(err_val, "xAI Responses request failed");
            return Err(XaiError::ProviderError { code, message });
        }
        "response.created" | "response.in_progress" => {
            if let Some(id) = payload
                .pointer("/response/id")
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
            {
                acc.response_id = Some(id.to_owned());
            }
            ensure_acknowledged(acc, ctx, event_tx).await?;
        }
        "response.output_text.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                if !delta.is_empty() {
                    acc.text_buf.push_str(delta);
                    send_event(
                        event_tx,
                        ProviderEvent::TextDelta {
                            delta: delta.to_owned(),
                        },
                    )
                    .await?;
                }
            }
        }
        "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                if !delta.is_empty() {
                    emit_thinking_delta(acc, delta, event_tx, thinking_cb).await?;
                }
            }
        }
        "response.output_text.annotation.added" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(url) = payload.pointer("/annotation/url").and_then(Value::as_str) {
                acc.push_citation(url);
            }
        }
        "response.refusal.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                if !delta.is_empty() {
                    acc.refusal_buf.push_str(delta);
                    acc.had_refusal = true;
                }
            }
        }
        "response.refusal.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            acc.had_refusal = true;
            if let Some(refusal) = payload.get("refusal").and_then(Value::as_str) {
                refusal.clone_into(&mut acc.refusal_buf);
            }
        }
        "response.output_item.added" | "response.output_item.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            if let Some(item) = payload.get("item") {
                let output_index = payload
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(wire_index)
                    .transpose()?;
                ingest_responses_item(acc, item, output_index, id_alloc)?;
            }
        }
        "response.function_call_arguments.delta" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let output_index = payload
                .get("output_index")
                .and_then(Value::as_u64)
                .map(wire_index)
                .transpose()?;
            let item_id = payload.get("item_id").and_then(Value::as_str);
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");

            let idx = resolve_response_tool_index(acc, output_index, item_id);
            let logical_id = if let Some(existing) = acc.tool_calls.get_mut(&idx) {
                existing.arguments_buf.push_str(delta);
                existing.logical_call_id
            } else {
                let logical_call_id = id_alloc.allocate()?;
                if let Some(iid) = item_id {
                    acc.item_id_to_index.insert(iid.to_owned(), idx);
                }
                acc.tool_calls.insert(
                    idx,
                    PendingToolCall {
                        logical_call_id,
                        raw_call_id: None,
                        raw_item_id: item_id.map(ToOwned::to_owned),
                        tool_name: String::new(),
                        arguments_buf: delta.to_owned(),
                        final_arguments: None,
                    },
                );
                logical_call_id
            };

            if !delta.is_empty() {
                send_event(
                    event_tx,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id: logical_id,
                        delta_json: delta.to_owned(),
                    },
                )
                .await?;
            }
        }
        "response.function_call_arguments.done" => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            let output_index = payload
                .get("output_index")
                .and_then(Value::as_u64)
                .map(wire_index)
                .transpose()?;
            let item_id = payload.get("item_id").and_then(Value::as_str);
            let idx = resolve_response_tool_index(acc, output_index, item_id);
            if let Some(existing) = acc.tool_calls.get_mut(&idx) {
                if let Some(args) = payload.get("arguments").and_then(Value::as_str) {
                    existing.final_arguments = Some(args.to_owned());
                }
            }
        }
        "response.completed" | "response.incomplete" => {
            acc.ingest_incomplete_reason(
                payload.get("response").unwrap_or(&payload),
                event_type == "response.incomplete",
            );
            if let Some(resp) = payload.get("response") {
                if let Some(id) = resp
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|text| !text.trim().is_empty())
                {
                    acc.response_id = Some(id.to_owned());
                }
                ensure_acknowledged(acc, ctx, event_tx).await?;
                if let Some(citations) = resp.get("citations") {
                    acc.ingest_citations_value(citations);
                }
                if let Some(usage) = resp.get("usage").and_then(parse_token_usage) {
                    acc.usage = Some(usage);
                }
                if let Some(outputs) = resp.get("output").and_then(Value::as_array) {
                    for (i, item) in outputs.iter().enumerate() {
                        ingest_responses_item(acc, item, Some(i), id_alloc)?;
                    }
                }
            }
            return Ok(true);
        }
        _ => {
            ensure_acknowledged(acc, ctx, event_tx).await?;
        }
    }

    Ok(false)
}

async fn ingest_responses_object(
    payload: &Value,
    acc: &mut XaiStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), XaiError> {
    if let Some(id) = payload
        .get("id")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
    {
        acc.response_id = Some(id.to_owned());
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;

    if let Some(citations) = payload.get("citations") {
        acc.ingest_citations_value(citations);
    }
    if let Some(usage) = payload.get("usage").and_then(parse_token_usage) {
        acc.usage = Some(usage);
    }
    acc.ingest_incomplete_reason(payload, false);

    if let Some(outputs) = payload.get("output").and_then(Value::as_array) {
        for (i, item) in outputs.iter().enumerate() {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            match item_type {
                "message" => {
                    if let Some(content) = item.get("content").and_then(Value::as_array) {
                        for part in content {
                            acc.ingest_refusal_part(part);
                            let pt = part.get("type").and_then(Value::as_str).unwrap_or("");
                            if pt == "output_text" {
                                if let Some(text) = part.get("text").and_then(Value::as_str) {
                                    if !text.is_empty() {
                                        acc.text_buf.push_str(text);
                                        send_event(
                                            event_tx,
                                            ProviderEvent::TextDelta {
                                                delta: text.to_owned(),
                                            },
                                        )
                                        .await?;
                                    }
                                }
                                if let Some(annos) =
                                    part.get("annotations").and_then(Value::as_array)
                                {
                                    for annotation in annos {
                                        if let Some(url) =
                                            annotation.get("url").and_then(Value::as_str)
                                        {
                                            acc.push_citation(url);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "reasoning" => {
                    if let Some(summary) = item.get("summary").and_then(Value::as_array) {
                        for entry in summary {
                            if let Some(text) = entry.get("text").and_then(Value::as_str) {
                                emit_thinking_delta(acc, text, event_tx, thinking_cb).await?;
                            }
                        }
                    }
                }
                "function_call" => {
                    ingest_responses_item(acc, item, Some(i), id_alloc)?;
                }
                _ => {}
            }
        }
    }

    Ok(())
}

fn wire_index(value: u64) -> Result<usize, XaiError> {
    usize::try_from(value).map_err(|_| {
        XaiError::MalformedResponse(format!("xAI tool_call index {value} is out of range"))
    })
}

fn resolve_response_tool_index(
    acc: &XaiStreamAccumulator,
    output_index: Option<usize>,
    item_id: Option<&str>,
) -> usize {
    if let Some(iid) = item_id {
        if let Some(&existing_idx) = acc.item_id_to_index.get(iid) {
            return existing_idx;
        }
    }
    output_index.unwrap_or_else(|| acc.next_tool_index())
}

fn ingest_responses_item(
    acc: &mut XaiStreamAccumulator,
    item: &Value,
    output_index: Option<usize>,
    id_alloc: &LogicalCallIdAllocator,
) -> Result<(), XaiError> {
    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    if item_type == "message" {
        if let Some(content) = item.get("content").and_then(Value::as_array) {
            for part in content {
                acc.ingest_refusal_part(part);
                if let Some(annos) = part.get("annotations").and_then(Value::as_array) {
                    for annotation in annos {
                        if let Some(url) = annotation.get("url").and_then(Value::as_str) {
                            acc.push_citation(url);
                        }
                    }
                }
            }
        }
        return Ok(());
    }
    if item_type != "function_call" {
        return Ok(());
    }

    let raw_item_id = item
        .get("id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let raw_call_id = item
        .get("call_id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let args = item
        .get("arguments")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let idx = resolve_response_tool_index(acc, output_index, raw_item_id.as_deref());
    if let Some(ref iid) = raw_item_id {
        acc.item_id_to_index.insert(iid.clone(), idx);
    }

    if let Some(existing) = acc.tool_calls.get_mut(&idx) {
        let existing_id = existing
            .raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let incoming_id = raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty());
        match (existing_id, incoming_id) {
            (Some(ex), Some(inc)) if ex != inc => {
                return Err(XaiError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::ConflictingCallId,
                    logical_call_ids: vec![existing.logical_call_id],
                    native_call_id: Some(scrub_error_label(inc)),
                    detail: format!(
                        "output_index {idx} ({}) supplied conflicting native call_id `{}` (previously `{}`); batch rejected before execution",
                        existing.logical_call_id,
                        scrub_error_label(inc),
                        scrub_error_label(ex)
                    ),
                });
            }
            (None, Some(inc)) => {
                existing.raw_call_id = Some(inc.to_owned());
            }
            _ => {}
        }
        if existing.raw_item_id.is_none() {
            existing.raw_item_id = raw_item_id;
        }
        if !name.is_empty() {
            existing.tool_name = name;
        }
        if let Some(arguments) = args.filter(|value| !value.is_empty()) {
            existing.final_arguments = Some(arguments);
        }
    } else {
        let logical_call_id = id_alloc.allocate()?;
        acc.tool_calls.insert(
            idx,
            PendingToolCall {
                logical_call_id,
                raw_call_id,
                raw_item_id,
                tool_name: name,
                arguments_buf: String::new(),
                final_arguments: args,
            },
        );
    }

    Ok(())
}

// ============================================================================
// Turn Finalization, B4 Validation, Citations ReplayAttachment & Usage Parsing
// ============================================================================

async fn emit_thinking_delta(
    acc: &mut XaiStreamAccumulator,
    delta: &str,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), XaiError> {
    if delta.is_empty() {
        return Ok(());
    }
    acc.reasoning_buf.push_str(delta);
    if let Some(cb) = thinking_cb {
        cb(delta);
    }
    send_event(
        event_tx,
        ProviderEvent::ReasoningDelta {
            delta: delta.to_owned(),
        },
    )
    .await
}

async fn finalize_xai_turn(
    mut acc: XaiStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<XaiTurnOutcome, XaiError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();

    // A turn that ended in refusal or `content_filter` is isolated: it proposes no tool
    // calls and returns no content, replay attachments or continuation.
    let is_content_filter = acc.finish_reason_raw.as_deref() == Some("content_filter");
    let is_refusal = acc.had_refusal || acc.finish_reason_raw.as_deref() == Some("refusal");

    if is_content_filter || is_refusal {
        let buffered = std::mem::take(&mut acc.refusal_buf);
        let (provider_code, message) = if is_content_filter {
            let msg = if buffered.trim().is_empty() {
                "xAI turn isolated due to content_filter".to_owned()
            } else {
                buffered
            };
            (Some("content_filter".to_owned()), msg)
        } else {
            let msg = if buffered.trim().is_empty() {
                "xAI turn ended with refusal".to_owned()
            } else {
                buffered
            };
            (Some("refusal".to_owned()), msg)
        };
        send_event(
            event_tx,
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code,
            },
        )
        .await?;

        if has_usage {
            send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }

        let finish_reason = if is_content_filter {
            ProviderFinishReason::ContentFilter
        } else {
            ProviderFinishReason::Refusal
        };

        let turn = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        send_event(event_tx, ProviderEvent::Completed(turn.clone())).await?;
        return Ok(XaiTurnOutcome {
            turn,
            citations: acc.citations,
            replay_payload: None,
        });
    }

    // RFC-0001 B4: Validate the entire tool-call batch BEFORE emitting ANY
    // `ToolCallProposed` or `Completed` events.
    validate_tool_call_batch(&acc.tool_calls)?;

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    if !acc.reasoning_buf.is_empty() {
        assistant_content.push(ContentBlock::Reasoning {
            text: acc.reasoning_buf.clone(),
            signature: None,
        });
    }
    if !acc.text_buf.is_empty() {
        assistant_content.push(ContentBlock::Text {
            text: acc.text_buf.clone(),
        });
    }

    let mut tool_calls: Vec<ToolCallSpec> = Vec::with_capacity(acc.tool_calls.len());
    for (_idx, pending) in acc.tool_calls {
        let native_id_str = pending
            .raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .ok_or_else(|| XaiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "xAI tool_call `{}` ({}) missing native id",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ),
            })?;
        let provider_call_id = ProviderCallId::new(native_id_str).map_err(|error| {
            XaiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: Some(scrub_error_label(native_id_str)),
                detail: format!("invalid native tool_call id: {error}"),
            }
        })?;
        let provider_item_id = pending
            .raw_item_id
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(ProviderItemId::new)
            .transpose()?;

        if pending.tool_name.trim().is_empty() {
            return Err(XaiError::MalformedResponse(format!(
                "xAI tool_call ({}) missing function name",
                pending.logical_call_id
            )));
        }

        let raw_args = pending
            .final_arguments
            .as_deref()
            .unwrap_or(&pending.arguments_buf)
            .trim();
        let arguments_json: Value = if raw_args.is_empty() {
            json!({})
        } else {
            serde_json::from_str(raw_args).map_err(|error| {
                XaiError::MalformedResponse(format!(
                    "invalid JSON arguments for tool `{}` ({}): {error}",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ))
            })?
        };

        let spec = ToolCallSpec {
            logical_call_id: pending.logical_call_id,
            provider_call_id: Some(provider_call_id),
            provider_item_id,
            execution_owner: ExecutionOwner::Host,
            tool_name: pending.tool_name,
            arguments_json,
        };
        assistant_content.push(ContentBlock::ToolCall(spec.clone()));
        tool_calls.push(spec);
    }

    for spec in &tool_calls {
        send_event(event_tx, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
    }

    let citations = acc.citations;
    let (replay_attachments, replay_payload) = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        &acc.reasoning_buf,
        &citations,
        &tool_calls,
    )?;
    for att in &replay_attachments {
        send_event(
            event_tx,
            ProviderEvent::ReplayAttachmentProduced(att.clone()),
        )
        .await?;
    }

    // Mint ephemeral Continuation for Responses dialect turns.
    let continuation = if ctx.dialect == XaiApiDialect::Responses {
        acc.response_id.as_ref().map(|resp_id| Continuation {
            connection_epoch: ctx.connection_epoch,
            remote_conversation_id: None,
            previous_response_id: Some(resp_id.clone()),
            acknowledged_input: ctx.covered_entries.clone(),
            projection_digest: ctx.base_projection_digest.clone(),
            expires_at_unix_ms: ctx
                .continuation_ttl_ms
                .map(|ttl| ctx.now_unix_ms.saturating_add(ttl)),
        })
    } else {
        None
    };

    if let Some(ref cont) = continuation {
        send_event(event_tx, ProviderEvent::ContinuationUpdated(cont.clone())).await?;
    }

    let finish_reason =
        determine_finish_reason(!tool_calls.is_empty(), acc.finish_reason_raw.as_deref());

    let turn = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation,
    };

    send_event(event_tx, ProviderEvent::Completed(turn.clone())).await?;

    Ok(XaiTurnOutcome {
        turn,
        citations,
        replay_payload,
    })
}

fn validate_tool_call_batch(tool_calls: &BTreeMap<usize, PendingToolCall>) -> Result<(), XaiError> {
    let mut call_ids_order: Vec<String> = Vec::new();
    let mut logical_ids_by_native: HashMap<String, Vec<LogicalCallId>> = HashMap::new();

    for pending in tool_calls.values() {
        let trimmed_opt = pending
            .raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty());

        let Some(native_id) = trimmed_opt else {
            return Err(XaiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "host-owned tool_call `{}` assigned {} has missing or empty native id; batch rejected fail-closed",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ),
            });
        };

        if let Err(err) = ProviderCallId::new(native_id) {
            return Err(XaiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: Some(scrub_error_label(native_id)),
                detail: format!(
                    "host-owned tool_call `{}` assigned {} has invalid native id: {err}",
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ),
            });
        }

        let entry = logical_ids_by_native
            .entry(native_id.to_owned())
            .or_insert_with(|| {
                call_ids_order.push(native_id.to_owned());
                Vec::new()
            });
        entry.push(pending.logical_call_id);
    }

    for native_id in call_ids_order {
        if let Some(logical_ids) = logical_ids_by_native.get(&native_id) {
            if logical_ids.len() > 1 {
                return Err(XaiError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::DuplicateCallId,
                    logical_call_ids: logical_ids.clone(),
                    native_call_id: Some(scrub_error_label(&native_id)),
                    detail: format!(
                        "duplicate native tool_call id `{}` across {} host-owned tool calls ({:?}); batch rejected fail-closed",
                        scrub_error_label(&native_id),
                        logical_ids.len(),
                        logical_ids
                    ),
                });
            }
        }
    }

    Ok(())
}

fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    reasoning_text: &str,
    citations: &[String],
    tool_calls: &[ToolCallSpec],
) -> Result<(Vec<ReplayAttachment>, Option<XaiReplayPayload>), XaiError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));

    let correlations: Vec<XaiCallCorrelation> = tool_calls
        .iter()
        .map(|tc| XaiCallCorrelation {
            logical_call_id: tc.logical_call_id,
            provider_call_id: tc.provider_call_id.clone(),
            provider_item_id: tc.provider_item_id.clone(),
            execution_owner: tc.execution_owner,
            tool_name: tc.tool_name.clone(),
        })
        .collect();

    let has_reasoning = !reasoning_text.is_empty();
    let reasoning_digest = if has_reasoning {
        Some(ContentDigest::sha256_of(reasoning_text.as_bytes()))
    } else {
        None
    };

    let should_emit =
        !correlations.is_empty() || !citations.is_empty() || has_reasoning || response_id.is_some();

    if !should_emit {
        return Ok((Vec::new(), None));
    }

    let payload = XaiReplayPayload {
        response_id: response_id.map(ToOwned::to_owned),
        dialect: ctx.dialect,
        authorization_domain: ctx.authorization_domain.clone(),
        turn_id: ctx.turn_id,
        covered_entries: ctx.covered_entries.clone(),
        encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
        has_reasoning,
        reasoning_digest,
        citations: citations.to_vec(),
        correlations,
    };

    let bytes = serde_json::to_vec(&payload).map_err(|error| XaiError::Json(error.to_string()))?;
    let digest = ContentDigest::sha256_of(&bytes);
    let payload_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;

    let scope = if citations.is_empty() {
        format!("turn:{}:xai_correlation_metadata", ctx.turn_id.as_u64())
    } else {
        format!(
            "turn:{}:xai_citations_and_correlation",
            ctx.turn_id.as_u64()
        )
    };

    let attachment = ReplayAttachment {
        owner,
        format_version,
        scope,
        covered_entries: ctx.covered_entries.clone(),
        base_projection_digest: ctx.base_projection_digest.clone(),
        compatibility_key: ctx.compatibility_key.clone(),
        payload_ref,
        replay_mode: ReplayMode::CorrelationMetadata,
    };

    Ok((vec![attachment], Some(payload)))
}

/// Map the finish reason of a turn that was neither refused nor content filtered.
fn determine_finish_reason(
    has_tool_calls: bool,
    raw_finish_reason: Option<&str>,
) -> ProviderFinishReason {
    if has_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    if let Some(fr) = raw_finish_reason {
        match fr {
            "tool_calls" | "function_call" => return ProviderFinishReason::ToolCalls,
            "length" | "max_tokens" => return ProviderFinishReason::Length,
            "cancelled" => return ProviderFinishReason::Cancelled,
            "error" => return ProviderFinishReason::Error,
            _ => {}
        }
    }
    ProviderFinishReason::Stop
}

/// Extract token usage from xAI Chat Completions or Responses `usage` payloads, including
/// `usage.prompt_tokens_details.cached_tokens` and `usage.completion_tokens_details.reasoning_tokens`.
pub fn parse_token_usage(val: &Value) -> Option<TokenUsage> {
    if !val.is_object() {
        return None;
    }
    let prompt_opt = val
        .get("prompt_tokens")
        .or_else(|| val.get("input_tokens"))
        .and_then(Value::as_u64);
    let completion_opt = val
        .get("completion_tokens")
        .or_else(|| val.get("output_tokens"))
        .and_then(Value::as_u64);
    let total_opt = val.get("total_tokens").and_then(Value::as_u64);

    if prompt_opt.is_none() && completion_opt.is_none() && total_opt.is_none() {
        return None;
    }

    let input_tokens = prompt_opt.unwrap_or(0);
    let output_tokens =
        completion_opt.unwrap_or_else(|| total_opt.unwrap_or(0).saturating_sub(input_tokens));
    let cached_input_tokens = val
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| val.pointer("/input_tokens_details/cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = val
        .pointer("/completion_tokens_details/reasoning_tokens")
        .or_else(|| val.pointer("/output_tokens_details/reasoning_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    Some(TokenUsage {
        input_tokens,
        output_tokens,
        cached_input_tokens,
        reasoning_tokens,
    })
}

/// Read `code` and `message` from an upstream error value, scrubbed and size limited.
pub(crate) fn extract_error_fields(
    err_val: Option<&Value>,
    default_msg: &str,
) -> (Option<String>, String) {
    let Some(val) = err_val else {
        return (None, default_msg.to_owned());
    };
    if let Some(text) = val.as_str() {
        return (None, scrub_error_message(text));
    }
    let code = val.get("code").and_then(|raw| {
        raw.as_str()
            .map(scrub_error_label)
            .or_else(|| raw.as_i64().map(|n| n.to_string()))
            .or_else(|| raw.as_u64().map(|n| n.to_string()))
    });
    let message = val
        .get("message")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map_or_else(|| default_msg.to_owned(), scrub_error_message);
    (code, message)
}

async fn ensure_acknowledged(
    acc: &mut XaiStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), XaiError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_event(
            event_tx,
            ProviderEvent::RequestAcknowledged {
                response_id: acc.response_id.clone(),
                acknowledged_at_unix_ms: ctx.now_unix_ms,
            },
        )
        .await?;
    }
    Ok(())
}

async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), XaiError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| XaiError::StreamReceiverClosed)
}
