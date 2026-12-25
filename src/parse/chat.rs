//! Chat Completions (`/v1/chat/completions`) wire parser.

use oms_contracts::ProviderEvent;
use oms_provider_support::{SseFrame, ThinkingCallback, parse_chat_token_usage, scrub_error_label};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    ParseContext,
    stream::{
        PendingToolCall, ReplyEnd, XaiStreamAccumulator, emit_thinking_delta, ensure_acknowledged,
        send_event, wire_index,
    },
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{ERROR_FORMAT, MalformedCorrelationKind, XaiError},
};

pub(super) async fn process_chat_sse_frame(
    frame: &SseFrame<'_>,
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
        // Some servers leave out the finish reason, and then only complete arguments count.
        if acc.finish_reason_raw.is_none() {
            acc.reply_end = ReplyEnd::OnlyDoneMarker;
        }
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        XaiError::MalformedResponse(format!("invalid xAI Chat SSE JSON frame: {error}"))
    })?;
    acc.seen_any_frame = true;

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) = ERROR_FORMAT.read_error(payload.get("error"), "xAI Chat SSE error");
        return Err(XaiError::ProviderError { code, message });
    }

    ingest_chat_chunk(&payload, acc, ctx, id_alloc, event_tx, thinking_cb).await?;
    Ok(false)
}

pub(super) async fn ingest_chat_chunk(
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

    if let Some(usage) = payload.get("usage").and_then(parse_chat_token_usage) {
        acc.usage = Some(usage);
    }

    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if let Some(citations) = choice.get("citations") {
                acc.ingest_citations_value(citations);
            }
            // xAI documents `end_turn`, like null, as the value of a chunk that is not the last.
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !matches!(*text, "" | "end_turn"))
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
