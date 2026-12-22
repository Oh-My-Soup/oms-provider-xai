//! Order and native call IDs of host tool results.

use std::collections::HashMap;

use oms_contracts::{LogicalCallId, ProviderCallId, ToolResultBlock};
use oms_provider_support::{order_tool_results, scrub_error_label};

use crate::error::{MalformedCorrelationKind, XaiError};

/// Pair each tool result with its native call ID, in the order of the preceding calls.
pub(super) fn order_native_tool_results<'a>(
    results: &[&'a ToolResultBlock],
    call_id_by_logical: &'a HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
) -> Result<Vec<(&'a str, &'a ToolResultBlock)>, XaiError> {
    order_tool_results(results, call_id_by_logical, expected_call_order).map_err(|missing| {
        let result = missing.result;
        XaiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![result.logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot encode tool output for `{}` ({}) without native ProviderCallId",
                scrub_error_label(&result.tool_name),
                result.logical_call_id
            ),
        }
    })
}
