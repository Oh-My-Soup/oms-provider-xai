//! Entry points for SSE and JSON responses of both dialects, and the state they collect.

use std::{
    collections::{BTreeMap, HashMap},
    iter,
};

use oms_contracts::{LogicalCallId, ProviderEvent, TokenUsage};
use oms_provider_support::{ReplayPayloadStore, SseDecoder, SseFrame, ThinkingCallback};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    ParseContext, XaiTurnOutcome,
    chat::{ingest_chat_chunk, process_chat_sse_frame},
    finish::{StagedTurnOutcome, finalize_xai_turn_staged},
    responses::{ingest_responses_object, process_responses_sse_frame},
};
use crate::{
    config::{LogicalCallIdAllocator, XaiApiDialect},
    error::{ERROR_FORMAT, XaiError},
};

#[derive(Debug, Clone)]
pub(super) struct PendingToolCall {
    pub(super) logical_call_id: LogicalCallId,
    pub(super) raw_call_id: Option<String>,
    pub(super) raw_item_id: Option<String>,
    pub(super) tool_name: String,
    pub(super) arguments_buf: String,
    pub(super) final_arguments: Option<String>,
}

impl PendingToolCall {
    /// JSON text of the arguments: the complete ones, or else the parts that arrived.
    pub(super) fn arguments(&self) -> &str {
        self.final_arguments
            .as_deref()
            .unwrap_or(&self.arguments_buf)
            .trim()
    }
}

/// How a stream ended.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReplyEnd {
    #[default]
    Normal,
    /// `[DONE]` came without a finish reason or a final response event, so nothing says that the
    /// calls are complete.
    OnlyDoneMarker,
}

#[derive(Debug, Default)]
pub(super) struct XaiStreamAccumulator {
    acknowledged: bool,
    pub(super) response_id: Option<String>,
    pub(super) finish_reason_raw: Option<String>,
    pub(super) usage: Option<TokenUsage>,
    pub(super) reasoning_buf: String,
    pub(super) text_buf: String,
    pub(super) citations: Vec<String>,
    pub(super) tool_calls: BTreeMap<usize, PendingToolCall>,
    pub(super) item_id_to_index: HashMap<String, usize>,
    pub(super) refusal_buf: String,
    pub(super) had_refusal: bool,
    pub(super) seen_any_frame: bool,
    pub(super) reply_end: ReplyEnd,
}

impl XaiStreamAccumulator {
    pub(super) fn next_tool_index(&self) -> Result<usize, XaiError> {
        self.tool_calls.keys().next_back().map_or(Ok(0), |last| {
            last.checked_add(1).ok_or_else(|| {
                XaiError::MalformedResponse(format!("no tool_call index is left after {last}"))
            })
        })
    }

    pub(super) fn push_citation(&mut self, url: &str) {
        let trimmed = url.trim();
        if !trimmed.is_empty() && !self.citations.iter().any(|existing| existing == trimmed) {
            self.citations.push(trimmed.to_owned());
        }
    }

    /// Record a `refusal` content part. The same part arrives again in the final response
    /// object, so the text is kept only when none was collected yet.
    pub(super) fn ingest_refusal_part(&mut self, part: &Value) {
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

    /// Map a Responses object's `status` and `incomplete_details.reason` to the Chat Completions
    /// finish reason names.
    pub(super) fn ingest_responses_status(
        &mut self,
        response: &Value,
        is_incomplete_event: bool,
        is_cancelled_event: bool,
    ) {
        let status = response
            .get("status")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty());
        let reason = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty());

        if reason == Some("content_filter") || status == Some("content_filter") {
            self.finish_reason_raw = Some("content_filter".to_owned());
        } else if reason == Some("refusal") || status == Some("refusal") {
            self.finish_reason_raw = Some("refusal".to_owned());
        } else if is_cancelled_event || status == Some("cancelled") || reason == Some("cancelled") {
            self.finish_reason_raw = Some("cancelled".to_owned());
        } else if matches!(status, Some(other) if other != "completed" && other != "incomplete")
            || matches!(
                reason,
                Some(other) if !matches!(other, "max_output_tokens" | "length" | "max_tokens")
            )
        {
            self.finish_reason_raw = Some("error".to_owned());
        } else if is_incomplete_event || status == Some("incomplete") || reason.is_some() {
            self.finish_reason_raw = Some("length".to_owned());
        }
    }

    pub(super) fn ingest_citations_value(&mut self, val: &Value) {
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
    let mut decoder = SseDecoder::new();
    let mut parser = XaiFrameParser::new(ctx, id_alloc, event_tx, thinking_cb, None);

    for chunk in chunks {
        decoder.push(chunk);
        // The whole chunk is decoded first, so invalid bytes in it fail before any event is sent.
        let frames =
            iter::from_fn(|| decoder.next_frame().transpose()).collect::<Result<Vec<_>, _>>()?;
        for frame in frames {
            if parser.push(&frame).await? {
                return parser.finish().await;
            }
        }
    }
    if let Some(frame) = decoder.finish()? {
        parser.push(&frame).await?;
    }
    parser.finish().await
}

/// Tracks `RequestAcknowledged` deferral and whether any observable assistant delta has been
/// emitted downstream during a single streaming attempt (`R9`, `R13`).
pub(super) struct AttemptEventSink<'a> {
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    defer_acknowledgement: bool,
    pending_ack: Option<ProviderEvent>,
    ack_sent: bool,
    emitted_any_delta: bool,
}

impl<'a> AttemptEventSink<'a> {
    pub(super) const fn new_immediate(event_tx: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            event_tx,
            defer_acknowledgement: false,
            pending_ack: None,
            ack_sent: false,
            emitted_any_delta: false,
        }
    }

    pub(super) const fn new_retry_aware(event_tx: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            event_tx,
            defer_acknowledgement: true,
            pending_ack: None,
            ack_sent: false,
            emitted_any_delta: false,
        }
    }

    pub(super) const fn emitted_any_delta(&self) -> bool {
        self.emitted_any_delta
    }

    pub(super) fn take_pending_ack(&mut self) -> Option<ProviderEvent> {
        self.pending_ack.take()
    }

    pub(super) const fn sender(&self) -> &'a mpsc::Sender<ProviderEvent> {
        self.event_tx
    }

    pub(super) async fn note_acknowledged(
        &mut self,
        response_id: Option<String>,
        acknowledged_at_unix_ms: u64,
    ) -> Result<(), XaiError> {
        if self.ack_sent || self.pending_ack.is_some() {
            return Ok(());
        }
        let event = ProviderEvent::RequestAcknowledged {
            response_id,
            acknowledged_at_unix_ms,
        };
        if self.defer_acknowledgement {
            self.pending_ack = Some(event);
            Ok(())
        } else {
            self.ack_sent = true;
            send_event(self.event_tx, event).await
        }
    }

    pub(super) async fn emit_delta(&mut self, event: ProviderEvent) -> Result<(), XaiError> {
        if let Some(ack) = self.pending_ack.take() {
            self.ack_sent = true;
            send_event(self.event_tx, ack).await?;
        }
        self.emitted_any_delta = true;
        send_event(self.event_tx, event).await
    }
}

/// Parser of the frames of one reply. Each frame sends its events at once.
pub(crate) struct XaiFrameParser<'a> {
    ctx: &'a ParseContext,
    id_alloc: &'a LogicalCallIdAllocator,
    sink: AttemptEventSink<'a>,
    thinking_cb: Option<&'a ThinkingCallback>,
    replay_store: Option<&'a dyn ReplayPayloadStore>,
    acc: XaiStreamAccumulator,
    is_done: bool,
}

impl<'a> XaiFrameParser<'a> {
    pub(crate) fn new(
        ctx: &'a ParseContext,
        id_alloc: &'a LogicalCallIdAllocator,
        event_tx: &'a mpsc::Sender<ProviderEvent>,
        thinking_cb: Option<&'a ThinkingCallback>,
        replay_store: Option<&'a dyn ReplayPayloadStore>,
    ) -> Self {
        Self {
            ctx,
            id_alloc,
            sink: AttemptEventSink::new_immediate(event_tx),
            thinking_cb,
            replay_store,
            acc: XaiStreamAccumulator::default(),
            is_done: false,
        }
    }

    /// Construct a retry-aware frame parser that defers `RequestAcknowledged` until the first
    /// observable delta or terminal commit so discarded pre-delta retries emit zero duplicates.
    pub(crate) fn new_retry_aware(
        ctx: &'a ParseContext,
        id_alloc: &'a LogicalCallIdAllocator,
        event_tx: &'a mpsc::Sender<ProviderEvent>,
        thinking_cb: Option<&'a ThinkingCallback>,
    ) -> Self {
        Self {
            ctx,
            id_alloc,
            sink: AttemptEventSink::new_retry_aware(event_tx),
            thinking_cb,
            replay_store: None,
            acc: XaiStreamAccumulator::default(),
            is_done: false,
        }
    }

    /// Returns `true` once any observable assistant delta has been emitted downstream (`R9`, `R13`).
    pub(crate) const fn emitted_any_delta(&self) -> bool {
        self.sink.emitted_any_delta()
    }

    /// Read the next frame. Returns `true` when the reply is complete.
    pub(crate) async fn push(&mut self, frame: &SseFrame<'_>) -> Result<bool, XaiError> {
        self.is_done = process_sse_frame(
            frame,
            &mut self.acc,
            self.ctx,
            self.id_alloc,
            &mut self.sink,
            self.thinking_cb,
        )
        .await?;
        Ok(self.is_done)
    }

    /// Finalize the reply into a [`StagedTurnOutcome`] without yet publishing terminal events
    /// or persisting replay attachments.
    pub(crate) fn finish_staged(mut self) -> Result<StagedTurnOutcome, XaiError> {
        if !self.acc.seen_any_frame {
            return Err(XaiError::MalformedResponse(
                "xAI SSE stream contained zero data frames".to_owned(),
            ));
        }
        if !self.is_done && self.acc.finish_reason_raw.is_none() {
            return Err(XaiError::MalformedResponse(
                "xAI SSE stream ended before the reply was complete".to_owned(),
            ));
        }
        finalize_xai_turn_staged(self.acc, self.ctx, self.sink.take_pending_ack())
    }

    /// End the reply, commit terminal events + replay attachments, and return the turn.
    pub(crate) async fn finish(self) -> Result<XaiTurnOutcome, XaiError> {
        let event_tx = self.sink.sender();
        let replay_store = self.replay_store;
        let staged = self.finish_staged()?;
        staged.commit(event_tx, replay_store).await
    }
}

/// Parse a complete xAI SSE byte payload.
pub async fn parse_xai_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<XaiTurnOutcome, XaiError> {
    parse_xai_sse_chunks(iter::once(sse_bytes), ctx, id_alloc, event_tx, thinking_cb).await
}

/// Parse a non-streaming xAI JSON response (`application/json`) for either wire dialect.
pub async fn parse_xai_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<XaiTurnOutcome, XaiError> {
    let mut sink = AttemptEventSink::new_immediate(event_tx);
    let staged =
        parse_xai_body_with_sink(json_bytes, ctx, id_alloc, &mut sink, thinking_cb).await?;
    staged.commit(event_tx, None).await
}

/// Parse a non-streaming xAI JSON response with retry-aware staged finalization, returning
/// `(result, emitted_any_delta)` so the retry executor enforces `R9`/`R13`.
pub(crate) async fn parse_xai_body_staged(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> (Result<StagedTurnOutcome, XaiError>, bool) {
    let mut sink = AttemptEventSink::new_retry_aware(event_tx);
    let result = parse_xai_body_with_sink(json_bytes, ctx, id_alloc, &mut sink, thinking_cb).await;
    (result, sink.emitted_any_delta())
}

async fn parse_xai_body_with_sink(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<StagedTurnOutcome, XaiError> {
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        XaiError::MalformedResponse(format!("invalid xAI JSON response body: {error}"))
    })?;

    if !payload.is_object() {
        return Err(XaiError::MalformedResponse(
            "expected top-level JSON object for xAI body".to_owned(),
        ));
    }

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) = ERROR_FORMAT.read_error(payload.get("error"), "xAI API error");
        return Err(XaiError::ProviderError { code, message });
    }

    let mut acc = XaiStreamAccumulator {
        seen_any_frame: true,
        ..XaiStreamAccumulator::default()
    };

    match ctx.dialect {
        XaiApiDialect::ChatCompletions => {
            ingest_chat_chunk(&payload, &mut acc, ctx, id_alloc, sink, thinking_cb).await?;
        }
        XaiApiDialect::Responses => {
            ingest_responses_object(&payload, &mut acc, ctx, id_alloc, sink, thinking_cb).await?;
        }
    }

    finalize_xai_turn_staged(acc, ctx, sink.take_pending_ack())
}

/// Handle one SSE frame of the dialect in `ctx`. Returns `true` when it ends the stream.
async fn process_sse_frame(
    frame: &SseFrame<'_>,
    acc: &mut XaiStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<bool, XaiError> {
    match ctx.dialect {
        XaiApiDialect::ChatCompletions => {
            process_chat_sse_frame(frame, acc, ctx, id_alloc, sink, thinking_cb).await
        }
        XaiApiDialect::Responses => {
            process_responses_sse_frame(frame, acc, ctx, id_alloc, sink, thinking_cb).await
        }
    }
}

pub(super) fn wire_index(value: u64) -> Result<usize, XaiError> {
    usize::try_from(value).map_err(|_| {
        XaiError::MalformedResponse(format!("xAI tool_call index {value} is out of range"))
    })
}

pub(super) async fn emit_thinking_delta(
    acc: &mut XaiStreamAccumulator,
    delta: &str,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), XaiError> {
    if delta.is_empty() {
        return Ok(());
    }
    acc.reasoning_buf.push_str(delta);
    if let Some(cb) = thinking_cb {
        cb(delta);
    }
    sink.emit_delta(ProviderEvent::ReasoningDelta {
        delta: delta.to_owned(),
    })
    .await
}

pub(super) async fn ensure_acknowledged(
    acc: &mut XaiStreamAccumulator,
    ctx: &ParseContext,
    sink: &mut AttemptEventSink<'_>,
) -> Result<(), XaiError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        sink.note_acknowledged(acc.response_id.clone(), ctx.now_unix_ms)
            .await?;
    }
    Ok(())
}

pub(super) async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), XaiError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| XaiError::StreamReceiverClosed)
}
