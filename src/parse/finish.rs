//! End of a turn: refusal isolation, B4 validation, tool calls, replay metadata and continuation.

use std::collections::BTreeMap;

use oms_contracts::{
    BlobRef, ContentBlock, ContentDigest, Continuation, ExecutionOwner, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderItemId, ProviderTurnResult, ReplayAttachment, ReplayMode, TokenUsage, ToolCallSpec,
};
use oms_provider_support::{
    ReplayPayloadStore,
    call_correlation::{NativeCall, NativeCallIdFault, check_native_call_ids},
    scrub_error_label,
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

/// Completed turn whose terminal events and replay blob are staged until committed.
///
/// Discarding a benign empty completion before calling [`Self::commit`] guarantees zero
/// duplicate downstream events and zero orphan entries in [`ReplayPayloadStore`] (`R9`, `R13`).
pub(crate) struct StagedTurnOutcome {
    pub(crate) outcome: XaiTurnOutcome,
    pending_replay_blob: Option<(BlobRef, Vec<u8>)>,
    staged_events: Vec<ProviderEvent>,
    terminal_events: Vec<ProviderEvent>,
}

impl StagedTurnOutcome {
    /// Fold token usage from earlier discarded empty-completion retry attempts into the committed
    /// turn result and terminal events so total billed token usage is preserved across retries.
    pub(crate) fn add_prior_usage(&mut self, prior: TokenUsage) {
        if prior == TokenUsage::default() {
            return;
        }
        let total = &mut self.outcome.turn.usage;
        total.input_tokens = total.input_tokens.saturating_add(prior.input_tokens);
        total.output_tokens = total.output_tokens.saturating_add(prior.output_tokens);
        total.cached_input_tokens = total
            .cached_input_tokens
            .saturating_add(prior.cached_input_tokens);
        total.reasoning_tokens = total
            .reasoning_tokens
            .saturating_add(prior.reasoning_tokens);
        let updated_usage = *total;

        let mut updated_usage_event = false;
        for event in &mut self.terminal_events {
            match event {
                ProviderEvent::UsageUpdate(usage) => {
                    *usage = updated_usage;
                    updated_usage_event = true;
                }
                ProviderEvent::Completed(turn) => {
                    turn.usage = updated_usage;
                }
                _ => {}
            }
        }
        if !updated_usage_event {
            let insert_at = self
                .terminal_events
                .iter()
                .position(|event| matches!(event, ProviderEvent::Completed(_)))
                .unwrap_or(self.terminal_events.len());
            self.terminal_events
                .insert(insert_at, ProviderEvent::UsageUpdate(updated_usage));
        }
    }

    /// Persist any staged replay payload and emit all staged and terminal events in order.
    pub(crate) async fn commit(
        self,
        event_tx: &mpsc::Sender<ProviderEvent>,
        replay_store: Option<&dyn ReplayPayloadStore>,
    ) -> Result<XaiTurnOutcome, XaiError> {
        if let (Some((blob_ref, bytes)), Some(store)) = (self.pending_replay_blob, replay_store) {
            store.store_bytes(blob_ref, bytes);
        }
        for event in self.staged_events {
            send_event(event_tx, event).await?;
        }
        for event in self.terminal_events {
            send_event(event_tx, event).await?;
        }
        Ok(self.outcome)
    }
}

pub(super) fn finalize_xai_turn_staged(
    mut acc: XaiStreamAccumulator,
    ctx: &ParseContext,
    staged_events: Vec<ProviderEvent>,
) -> Result<StagedTurnOutcome, XaiError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();
    let mut terminal_events = Vec::new();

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
        terminal_events.push(ProviderEvent::RefusalDiagnostic {
            message,
            provider_code,
        });

        if has_usage {
            terminal_events.push(ProviderEvent::UsageUpdate(usage));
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
        terminal_events.push(ProviderEvent::Completed(turn.clone()));
        return Ok(StagedTurnOutcome {
            outcome: XaiTurnOutcome {
                turn,
                citations: acc.citations,
                replay_payload: None,
            },
            pending_replay_blob: None,
            staged_events,
            terminal_events,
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
            terminal_events.push(ProviderEvent::UsageUpdate(usage));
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
        terminal_events.push(ProviderEvent::Completed(turn.clone()));
        return Ok(StagedTurnOutcome {
            outcome: XaiTurnOutcome {
                turn,
                citations: acc.citations,
                replay_payload: None,
            },
            pending_replay_blob: None,
            staged_events,
            terminal_events,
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
        terminal_events.push(ProviderEvent::ToolCallProposed(spec.clone()));
    }

    if has_usage {
        terminal_events.push(ProviderEvent::UsageUpdate(usage));
    }

    let citations = acc.citations;
    let built_replay = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        &acc.reasoning_buf,
        &citations,
        &tool_calls,
    )?;
    let (replay_attachments, replay_payload, pending_replay_blob) = match built_replay {
        Some(built) => (
            vec![built.attachment],
            Some(built.payload),
            Some((built.blob_ref, built.bytes)),
        ),
        None => (Vec::new(), None, None),
    };
    for att in &replay_attachments {
        terminal_events.push(ProviderEvent::ReplayAttachmentProduced(att.clone()));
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
        terminal_events.push(ProviderEvent::ContinuationUpdated(cont.clone()));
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

    terminal_events.push(ProviderEvent::Completed(turn.clone()));

    Ok(StagedTurnOutcome {
        outcome: XaiTurnOutcome {
            turn,
            citations,
            replay_payload,
        },
        pending_replay_blob,
        staged_events,
        terminal_events,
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

/// Coupled replay attachment, structured payload, and verified blob bytes (`CS-83`).
struct BuiltReplayPayload {
    attachment: ReplayAttachment,
    payload: XaiReplayPayload,
    blob_ref: BlobRef,
    bytes: Vec<u8>,
}

fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    reasoning_text: &str,
    citations: &[String],
    tool_calls: &[ToolCallSpec],
) -> Result<Option<BuiltReplayPayload>, XaiError> {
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
        return Ok(None);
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
    let payload_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));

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
        payload_ref: payload_ref.clone(),
        replay_mode: ReplayMode::CorrelationMetadata,
    };

    Ok(Some(BuiltReplayPayload {
        attachment,
        payload,
        blob_ref: payload_ref,
        bytes,
    }))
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
