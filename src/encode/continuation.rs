//! Decision whether a Responses request can continue the previous response.

use oms_contracts::{Continuation, MessageRole, ProviderRequestPlan};
use oms_provider_support::{has_native_call_ids, native_call_ids};

use super::request::{EncodeOptions, FallbackReason, compute_projection_digest};
use crate::{config::XaiConfig, error::XaiError};

pub(super) enum ContinuationEval {
    Valid {
        previous_response_id: String,
        /// Index of the first message that the server does not have.
        delta_start: usize,
    },
    Fallback(FallbackReason),
}

pub(super) fn evaluate_continuation(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<ContinuationEval, XaiError> {
    if options.force_full_history_fallback {
        return Ok(ContinuationEval::Fallback(FallbackReason::ResponseLost));
    }
    let Some(cont) = plan.continuation.as_ref() else {
        return Ok(ContinuationEval::Fallback(FallbackReason::NoContinuation));
    };
    let (previous_response_id, delta_start) = match find_delta(plan, cont, options) {
        Ok(found) => found,
        Err(reason) => return Ok(ContinuationEval::Fallback(reason)),
    };

    // Domain-scoped projection digest: if the continuation was minted under Domain A and
    // replayed under Domain B, the digest will NOT match and will cleanly fall back!
    let prefix_digest = compute_projection_digest(config, plan, &cont.acknowledged_input)?;
    if prefix_digest != cont.projection_digest {
        return Ok(ContinuationEval::Fallback(
            FallbackReason::ProjectionDigestMismatch,
        ));
    }

    Ok(ContinuationEval::Valid {
        previous_response_id: previous_response_id.to_owned(),
        delta_start,
    })
}

/// The response to continue and the index of the first new message.
fn find_delta<'a>(
    plan: &ProviderRequestPlan,
    cont: &'a Continuation,
    options: &EncodeOptions<'_>,
) -> Result<(&'a str, usize), FallbackReason> {
    let previous_response_id = cont
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or(FallbackReason::MissingPreviousResponseId)?;

    if cont
        .expires_at_unix_ms
        .is_some_and(|expires_at| options.now_unix_ms >= expires_at)
    {
        return Err(FallbackReason::Expired);
    }
    if cont.delivered_injection_ids.is_none() {
        return Err(FallbackReason::UnknownContributions);
    }
    if options
        .expected_connection_epoch
        .is_some_and(|expected| cont.connection_epoch != expected)
    {
        return Err(FallbackReason::ConnectionEpochMismatch);
    }

    let (acknowledged, mut delta) = plan
        .messages
        .split_at_checked(cont.acknowledged_input.len())
        .ok_or(FallbackReason::AcknowledgedPrefixMismatch)?;
    let last_acknowledged = acknowledged
        .last()
        .ok_or(FallbackReason::AcknowledgedPrefixMismatch)?;
    if acknowledged
        .iter()
        .zip(&cont.acknowledged_input)
        .any(|(message, entry_id)| message.entry_id != *entry_id)
    {
        return Err(FallbackReason::AcknowledgedPrefixMismatch);
    }

    // The server also has its own reply, which directly follows the acknowledged input.
    let mut delta_start = acknowledged.len();
    if last_acknowledged.role != MessageRole::Assistant {
        if let Some((reply, rest)) = delta.split_first() {
            if reply.role == MessageRole::Assistant {
                delta = rest;
                delta_start += 1;
            }
        }
    }

    if delta.is_empty() {
        return Err(FallbackReason::EmptyDelta);
    }
    // More replies mean that the continuation is older than the last turn.
    if delta
        .iter()
        .any(|message| message.role == MessageRole::Assistant)
    {
        return Err(FallbackReason::StaleTurnLag);
    }
    if !has_native_call_ids(delta, &native_call_ids(&plan.messages)) {
        return Err(FallbackReason::MissingNativeCallId);
    }
    Ok((previous_response_id, delta_start))
}
