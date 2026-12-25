//! End of a turn: refusal isolation, B4 validation, tool calls, replay metadata and continuation.

use std::collections::BTreeMap;

use oms_contracts::{
    ContentBlock, ContentDigest, Continuation, ExecutionOwner, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderItemId, ProviderTurnResult, ReplayAttachment, ReplayMode, ToolCallSpec,
};
use oms_provider_support::{
    ReplayPayloadStore,
    call_correlation::{NativeCall, NativeCallIdFault, check_native_call_ids},
    scrub_error_label, store_verified_payload,
};
use serde::de::IgnoredAny;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::{
    ParseContext, XaiCallCorrelation, XaiReplayPayload, XaiTurnOutcome,
    stream::{PendingToolCall, ReplyEnd, XaiStreamAccumulator, send_event},
};
use crate::{
    config::{PROVIDER_MODULE_ID, XaiApiDialect},
    error::{MalformedCorrelationKind, XaiError},
};

pub(super) async fn finalize_xai_turn(
    mut acc: XaiStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
    replay_store: Option<&dyn ReplayPayloadStore>,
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

    // An errored, cancelled, or unrecognized termination never proposes tool calls,
    // produces replay attachments, or mints a continuation.
    if let Some(finish_reason) = aborted_finish_reason(acc.finish_reason_raw.as_deref()) {
        let mut assistant_content: Vec<ContentBlock> = Vec::new();
        if !acc.reasoning_buf.is_empty() {
            assistant_content.push(ContentBlock::Reasoning {
                text: acc.reasoning_buf,
                signature: None,
            });
        }
        if !acc.text_buf.is_empty() {
            assistant_content.push(ContentBlock::Text { text: acc.text_buf });
        }

        if has_usage {
            send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }

        let turn = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content,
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
    reject_cut_off_call(&acc)?;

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

        let raw_args = pending.arguments();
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
        replay_store,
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
            delivered_injection_ids: Some(ctx.delivered_injection_ids.clone()),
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

/// Refuse a reply that ended inside the arguments of a call, so that the call never runs with a
/// part of them.
///
/// Arguments are a JSON object, so a part of them is empty or not valid JSON.
fn reject_cut_off_call(acc: &XaiStreamAccumulator) -> Result<(), XaiError> {
    // The token limit can only cut off the last call. When only `[DONE]` ended the reply, any call
    // can lack its arguments.
    let unconfirmed_calls = if acc.reply_end == ReplyEnd::OnlyDoneMarker {
        acc.tool_calls.len()
    } else {
        usize::from(matches!(
            acc.finish_reason_raw.as_deref(),
            Some("length" | "max_tokens")
        ))
    };
    for call in acc.tool_calls.values().rev().take(unconfirmed_calls) {
        if serde_json::from_str::<IgnoredAny>(call.arguments()).is_err() {
            return Err(XaiError::MalformedResponse(format!(
                "the reply ended inside the arguments of tool call `{}`, so no call was run",
                scrub_error_label(&call.tool_name)
            )));
        }
    }
    Ok(())
}

/// RFC-0001 B4: each host-owned call of the batch needs a valid native `id` of its own.
fn validate_tool_call_batch(tool_calls: &BTreeMap<usize, PendingToolCall>) -> Result<(), XaiError> {
    check_native_call_ids(tool_calls.values().map(|pending| NativeCall {
        logical_call_id: pending.logical_call_id,
        native_call_id: pending.raw_call_id.as_deref(),
        tool_name: &pending.tool_name,
    }))
    .map_err(|fault| match fault {
        NativeCallIdFault::MissingOrEmpty { call } => XaiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: None,
            detail: format!(
                "host-owned tool_call `{}` assigned {} has missing or empty native id; batch rejected fail-closed",
                scrub_error_label(call.tool_name),
                call.logical_call_id
            ),
        },
        NativeCallIdFault::Invalid {
            call,
            native_call_id,
            error,
        } => XaiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: Some(scrub_error_label(native_call_id)),
            detail: format!(
                "host-owned tool_call `{}` assigned {} has invalid native id: {error}",
                scrub_error_label(call.tool_name),
                call.logical_call_id
            ),
        },
        NativeCallIdFault::Duplicate {
            native_call_id,
            logical_call_ids,
        } => {
            let native_call_id = scrub_error_label(native_call_id);
            let detail = format!(
                "duplicate native tool_call id `{native_call_id}` across {} host-owned tool calls ({logical_call_ids:?}); batch rejected fail-closed",
                logical_call_ids.len()
            );
            XaiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::DuplicateCallId,
                logical_call_ids,
                native_call_id: Some(native_call_id),
                detail,
            }
        }
    })
}

fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    reasoning_text: &str,
    citations: &[String],
    tool_calls: &[ToolCallSpec],
    replay_store: Option<&dyn ReplayPayloadStore>,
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
    let payload_ref = store_verified_payload(replay_store, bytes)?;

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

/// Non-normal termination reasons that must never propose tool calls, produce replay
/// attachments, or mint a continuation.
fn aborted_finish_reason(raw_finish_reason: Option<&str>) -> Option<ProviderFinishReason> {
    match raw_finish_reason? {
        "stop" | "tool_calls" | "function_call" | "length" | "max_tokens" | "content_filter"
        | "refusal" => None,
        "cancelled" => Some(ProviderFinishReason::Cancelled),
        _ => Some(ProviderFinishReason::Error),
    }
}

/// Map the finish reason of a turn that was neither refused nor content filtered.
fn determine_finish_reason(
    has_tool_calls: bool,
    raw_finish_reason: Option<&str>,
) -> ProviderFinishReason {
    if let Some(aborted) = aborted_finish_reason(raw_finish_reason) {
        return aborted;
    }
    if has_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match raw_finish_reason {
        Some("tool_calls" | "function_call") => ProviderFinishReason::ToolCalls,
        Some("length" | "max_tokens") => ProviderFinishReason::Length,
        Some("stop") | None => ProviderFinishReason::Stop,
        Some(_) => ProviderFinishReason::Error,
    }
}
