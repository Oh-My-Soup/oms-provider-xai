//! Decision whether a Responses request can continue the previous response.

use oms_contracts::{Continuation, ProviderRequestPlan};

use super::request::{EncodeOptions, FallbackReason, compute_projection_digest};
use crate::{config::XaiConfig, error::XaiError};

pub(super) enum ContinuationEval {
    Valid {
        previous_response_id: String,
        delta_start_index: usize,
    },
    Fallback(FallbackReason),
}

pub(super) fn evaluate_continuation(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<ContinuationEval, XaiError> {
    let Some(cont): Option<&Continuation> = plan.continuation.as_ref() else {
        return Ok(ContinuationEval::Fallback(FallbackReason::NoContinuation));
    };

    let Some(prev_id) = cont
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
    else {
        return Ok(ContinuationEval::Fallback(
            FallbackReason::MissingPreviousResponseId,
        ));
    };

    if let Some(expires_at) = cont.expires_at_unix_ms {
        if options.now_unix_ms >= expires_at {
            return Ok(ContinuationEval::Fallback(FallbackReason::Expired));
        }
    }

    if let Some(expected_epoch) = options.expected_connection_epoch {
        if cont.connection_epoch != expected_epoch {
            return Ok(ContinuationEval::Fallback(
                FallbackReason::ConnectionEpochMismatch,
            ));
        }
    }

    let ack = &cont.acknowledged_input;
    if ack.is_empty() || ack.len() > plan.messages.len() {
        return Ok(ContinuationEval::Fallback(
            FallbackReason::AcknowledgedPrefixMismatch,
        ));
    }

    for (msg, expected_entry_id) in plan.messages.iter().zip(ack) {
        if msg.entry_id != *expected_entry_id {
            return Ok(ContinuationEval::Fallback(
                FallbackReason::AcknowledgedPrefixMismatch,
            ));
        }
    }

    // Domain-scoped projection digest: if the continuation was minted under Domain A and
    // replayed under Domain B, the digest will NOT match and will cleanly fall back!
    let prefix_digest = compute_projection_digest(config, plan, ack)?;
    if prefix_digest != cont.projection_digest {
        return Ok(ContinuationEval::Fallback(
            FallbackReason::ProjectionDigestMismatch,
        ));
    }

    let delta_start_index = ack.len();
    if delta_start_index >= plan.messages.len() {
        return Ok(ContinuationEval::Fallback(FallbackReason::EmptyDelta));
    }

    Ok(ContinuationEval::Valid {
        previous_response_id: prev_id.to_owned(),
        delta_start_index,
    })
}
