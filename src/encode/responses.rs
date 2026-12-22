//! Responses (`/v1/responses`) request body.

use std::collections::HashMap;

use oms_contracts::{
    CanonicalMessage, ContentBlock, ExecutionOwner, LogicalCallId, MessageRole, ProviderCallId,
    ProviderRequestPlan, ToolCallSpec, ToolDescriptor, ToolResultBlock,
};
use oms_provider_support::{
    encode_tool_outcome, extract_host_call_order, join_instructions, scrub_error_label,
};
use serde_json::{Map, Value, json};

use super::{
    continuation::{ContinuationEval, evaluate_continuation},
    request::{EncodeOptions, RequestReplayStrategy, effective_model},
    tool_results::order_native_tool_results,
};
use crate::{
    config::XaiConfig,
    error::{MalformedCorrelationKind, XaiError},
};

/// Map a canonical [`ToolDescriptor`] to an xAI Responses function tool definition.
pub fn encode_responses_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "type": "function",
        "name": desc.tool_id,
        "description": desc.description,
        "parameters": desc.input_schema_json,
    })
}

pub(super) fn encode_responses_body(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
    system_contributions: &[String],
    developer_contributions: &[String],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
) -> Result<(Value, RequestReplayStrategy), XaiError> {
    let evaluation = evaluate_continuation(config, plan, options)?;

    #[expect(
        clippy::indexing_slicing,
        reason = "`evaluate_continuation` only returns `Valid` when `delta_start_index < messages.len()`"
    )]
    let (previous_response_id, message_slice, strategy) = match evaluation {
        ContinuationEval::Valid {
            previous_response_id,
            delta_start_index,
        } => (
            Some(previous_response_id),
            &plan.messages[delta_start_index..],
            RequestReplayStrategy::Continuation,
        ),
        ContinuationEval::Fallback(reason) => (
            None,
            plan.messages.as_slice(),
            RequestReplayStrategy::FullCanonicalReplay { reason },
        ),
    };

    let mut input_items: Vec<Value> = Vec::new();
    if previous_response_id.is_none() {
        for contrib in developer_contributions {
            if !contrib.is_empty() {
                input_items.push(json!({
                    "type": "message",
                    "role": "developer",
                    "content": [{ "type": "input_text", "text": contrib }],
                }));
            }
        }
    }

    // Determine expected host call order from the preceding assistant message when in delta mode.
    let prior_expected_order = if previous_response_id.is_some() {
        let ack_len = plan.messages.len().saturating_sub(message_slice.len());
        plan.messages
            .iter()
            .take(ack_len)
            .rev()
            .find(|msg| msg.role == MessageRole::Assistant)
            .map_or_default(extract_host_call_order)
    } else {
        Vec::new()
    };

    encode_responses_message_slice(
        message_slice,
        call_id_by_logical,
        prior_expected_order,
        &mut input_items,
    )?;

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(effective_model(config, plan).to_owned()),
    );
    body.insert("input".to_owned(), Value::Array(input_items));
    body.insert("stream".to_owned(), Value::Bool(config.stream));

    if let Some(prev_id) = previous_response_id {
        body.insert("previous_response_id".to_owned(), Value::String(prev_id));
    }

    if let Some(instr) = join_instructions(
        config.instructions_override.as_deref(),
        system_contributions,
    ) {
        body.insert("instructions".to_owned(), Value::String(instr));
    }

    if let Some(max_tokens) = config.max_output_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_tokens));
    }

    if let Some(effort) = config.reasoning_effort {
        body.insert("reasoning".to_owned(), json!({ "effort": effort.as_str() }));
    }

    if let Some(ref search) = config.search_parameters {
        let search_val =
            serde_json::to_value(search).map_err(|error| XaiError::Json(error.to_string()))?;
        body.insert("search_parameters".to_owned(), search_val);
    }

    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> = plan
            .tools
            .iter()
            .map(encode_responses_tool_descriptor)
            .collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
    }

    Ok((Value::Object(body), strategy))
}

fn encode_responses_message_slice(
    messages: &[CanonicalMessage],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)>,
    out_items: &mut Vec<Value>,
) -> Result<(), XaiError> {
    let mut idx = 0;

    while let Some(msg) = messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let role_str = if msg.role == MessageRole::System {
                    "system"
                } else if msg.role == MessageRole::Developer {
                    "developer"
                } else {
                    "user"
                };
                let mut content_parts: Vec<Value> = Vec::new();
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            content_parts.push(json!({ "type": "input_text", "text": text }));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ToolCall(_) => {}
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[image_ref: {media_type} {blob_ref}]"),
                            }));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[artifact: {display} ({media_type})]"),
                            }));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                    }
                }

                if !content_parts.is_empty() {
                    out_items.push(json!({
                        "type": "message",
                        "role": role_str,
                        "content": content_parts,
                    }));
                }
                if !inline_tool_results.is_empty() {
                    emit_ordered_responses_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        &expected_call_order,
                        out_items,
                    )?;
                }
                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let mut text_parts: Vec<Value> = Vec::new();
                let mut function_calls: Vec<&ToolCallSpec> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_parts.push(json!({ "type": "output_text", "text": text }));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ImageRef { .. }
                        | ContentBlock::ToolResult(_) => {}
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                function_calls.push(spec);
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_parts.push(json!({
                                "type": "output_text",
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_parts.push(json!({
                                "type": "output_text",
                                "text": format!("[artifact: {display} ({media_type})]"),
                            }));
                        }
                    }
                }

                if !text_parts.is_empty() {
                    out_items.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": text_parts,
                    }));
                }

                for spec in function_calls {
                    let native_call_id = spec
                        .provider_call_id
                        .as_ref()
                        .map(|id| id.as_str().trim())
                        .filter(|id| !id.is_empty())
                        .ok_or_else(|| XaiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![spec.logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "cannot replay host function_call `{}` ({}) without native ProviderCallId",
                                scrub_error_label(&spec.tool_name), spec.logical_call_id
                            ),
                        })?;

                    let arguments_str = serde_json::to_string(&spec.arguments_json)
                        .map_err(|error| XaiError::Json(error.to_string()))?;

                    let mut call_item = json!({
                        "type": "function_call",
                        "call_id": native_call_id,
                        "name": spec.tool_name,
                        "arguments": arguments_str,
                    });
                    if let (Some(item_id), Some(fields)) =
                        (spec.provider_item_id.as_ref(), call_item.as_object_mut())
                    {
                        fields.insert("id".to_owned(), Value::String(item_id.as_str().to_owned()));
                    }
                    out_items.push(call_item);
                }

                idx += 1;
            }

            MessageRole::Tool => {
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_msg) = messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(result) = block {
                            grouped_results.push(result);
                        }
                    }
                    idx += 1;
                }
                emit_ordered_responses_tool_results(
                    &grouped_results,
                    call_id_by_logical,
                    &expected_call_order,
                    out_items,
                )?;
                expected_call_order.clear();
            }
        }
    }

    Ok(())
}

fn emit_ordered_responses_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    out_items: &mut Vec<Value>,
) -> Result<(), XaiError> {
    for (native_id, result) in
        order_native_tool_results(results, call_id_by_logical, expected_call_order)?
    {
        out_items.push(json!({
            "type": "function_call_output",
            "call_id": native_id,
            "output": encode_tool_outcome(&result.outcome),
        }));
    }
    Ok(())
}
