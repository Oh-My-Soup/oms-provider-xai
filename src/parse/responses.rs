//! Responses (`/v1/responses`) wire parser.

use oms_contracts::ProviderEvent;
use oms_provider_support::{SseFrame, ThinkingCallback, parse_chat_token_usage, scrub_error_label};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    ParseContext,
    stream::{
        PendingToolCall, XaiStreamAccumulator, emit_thinking_delta, ensure_acknowledged,
        send_event, wire_index,
    },
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{ERROR_FORMAT, MalformedCorrelationKind, XaiError},
};

pub(super) async fn process_responses_sse_frame(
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
            let (code, message) = ERROR_FORMAT.read_error(
                payload.get("error").or(Some(&payload)),
                "xAI Responses SSE error",
            );
            return Err(XaiError::ProviderError { code, message });
        }
        "response.failed" => {
            let err_val = payload
                .pointer("/response/error")
                .or_else(|| payload.get("error"));
            let (code, message) = ERROR_FORMAT.read_error(err_val, "xAI Responses request failed");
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

            let idx = resolve_response_tool_index(acc, output_index, item_id)?;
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
            let idx = resolve_response_tool_index(acc, output_index, item_id)?;
            if let Some(existing) = acc.tool_calls.get_mut(&idx) {
                if let Some(args) = payload
                    .get("arguments")
                    .and_then(Value::as_str)
                    .filter(|args| !args.is_empty())
                {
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
                if let Some(usage) = resp.get("usage").and_then(parse_chat_token_usage) {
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

pub(super) async fn ingest_responses_object(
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
    if let Some(usage) = payload.get("usage").and_then(parse_chat_token_usage) {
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

fn resolve_response_tool_index(
    acc: &XaiStreamAccumulator,
    output_index: Option<usize>,
    item_id: Option<&str>,
) -> Result<usize, XaiError> {
    if let Some(iid) = item_id {
        if let Some(&existing_idx) = acc.item_id_to_index.get(iid) {
            return Ok(existing_idx);
        }
    }
    output_index.map_or_else(|| acc.next_tool_index(), Ok)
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

    let idx = resolve_response_tool_index(acc, output_index, raw_item_id.as_deref())?;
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
                // The event that announces a call has empty arguments. They arrive later.
                final_arguments: args.filter(|value| !value.is_empty()),
            },
        );
    }

    Ok(())
}
