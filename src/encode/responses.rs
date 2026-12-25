//! Responses (`/v1/responses`) request body.

use std::collections::HashMap;

use oms_contracts::{
    CanonicalMessage, ContentBlock, ExecutionOwner, LogicalCallId, MessageRole,
    ModelRequestOptions, ProviderCallId, ProviderRequestPlan, SamplingParams, ToolCallSpec,
    ToolDescriptor, ToolResultBlock,
};
use oms_provider_support::{
    ImagePayloadResolver, ResolvedContributions, encode_tool_outcome, extract_host_call_order,
    join_instructions, scrub_error_label, turn_local_position,
};
use serde_json::{Map, Value, json};

use super::{
    request::{effective_model, encode_image_ref, image_placeholder_text, wire_service_tier},
    tool_results::order_native_tool_results,
};
use crate::{
    config::{XaiApiDialect, XaiConfig},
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

/// What a Responses request sends besides the plan.
pub(super) struct ResponsesInput<'a> {
    /// Response to continue, or `None` to send the full history.
    pub(super) previous_response_id: Option<String>,
    /// Index of the first message to send.
    pub(super) delta_start: usize,
    pub(super) contributions: &'a ResolvedContributions,
    pub(super) image_resolver: Option<&'a dyn ImagePayloadResolver>,
    pub(super) model_options: Option<&'a ModelRequestOptions>,
}

pub(super) fn encode_responses_body(
    config: &XaiConfig,
    plan: &ProviderRequestPlan,
    input: &ResponsesInput<'_>,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
) -> Result<Value, XaiError> {
    // xAI treats `developer` as `system`, so memory has the `user` role. Turn-local memory goes
    // after the earlier exchanges, next to the user message of the turn.
    let user_message = |text: &String| {
        json!({
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": text }],
        })
    };
    let mut input_items: Vec<Value> = input
        .contributions
        .prefix
        .iter()
        .map(user_message)
        .collect();

    let (known, new) = plan
        .messages
        .split_at_checked(input.delta_start)
        .unwrap_or((&[], plan.messages.as_slice()));
    let (earlier, current) = new
        .split_at_checked(turn_local_position(new))
        .unwrap_or((new, &[]));
    encode_responses_message_slice(
        earlier,
        call_id_by_logical,
        input.image_resolver,
        last_call_order(known),
        &mut input_items,
    )?;
    input_items.extend(input.contributions.turn_local.iter().map(user_message));
    encode_responses_message_slice(
        current,
        call_id_by_logical,
        input.image_resolver,
        last_call_order(earlier),
        &mut input_items,
    )?;

    let model = effective_model(config, plan);
    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.to_owned()));
    body.insert("input".to_owned(), Value::Array(input_items));
    body.insert("stream".to_owned(), Value::Bool(config.stream));

    if let Some(prev_id) = &input.previous_response_id {
        body.insert(
            "previous_response_id".to_owned(),
            Value::String(prev_id.clone()),
        );
    }

    if let Some(instr) = join_instructions(
        config.instructions_override.as_deref(),
        &input.contributions.system,
    ) {
        body.insert("instructions".to_owned(), Value::String(instr));
    }

    let sampling = input.model_options.and_then(|opts| opts.sampling.as_ref());

    let effective_max_tokens = sampling
        .and_then(SamplingParams::max_output_tokens)
        .or(config.max_output_tokens);
    if let Some(max_tokens) = effective_max_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_tokens));
    }

    if let Some(sampling) = sampling {
        if let Some(temperature) = sampling.temperature() {
            body.insert("temperature".to_owned(), json!(temperature));
        }
        if let Some(top_p) = sampling.top_p() {
            body.insert("top_p".to_owned(), json!(top_p));
        }
        if let Some(top_k) = sampling.top_k() {
            body.insert("top_k".to_owned(), json!(top_k));
        }
        if !sampling.stop_sequences().is_empty() {
            return Err(XaiError::UnsupportedSampling {
                parameter: "stop",
                model: model.to_owned(),
                dialect: XaiApiDialect::Responses,
                reason: "xAI Responses API does not support `stop` sequences".to_owned(),
            });
        }
    }

    if let Some(tier) = input
        .model_options
        .and_then(|opts| wire_service_tier(opts.service_tier))
    {
        body.insert("service_tier".to_owned(), Value::String(tier.to_owned()));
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

    Ok(Value::Object(body))
}

/// Call order of the last assistant message. Results in the messages that follow must have it, also
/// when the server has that message.
fn last_call_order(messages: &[CanonicalMessage]) -> Vec<(LogicalCallId, Option<ProviderCallId>)> {
    messages
        .iter()
        .rfind(|msg| msg.role == MessageRole::Assistant)
        .map_or_default(extract_host_call_order)
}

fn encode_responses_message_slice(
    messages: &[CanonicalMessage],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    image_resolver: Option<&dyn ImagePayloadResolver>,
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
                            if let Some(encoded) =
                                encode_image_ref(blob_ref, media_type, image_resolver)?
                            {
                                content_parts.push(encoded.to_openai_responses_input_image_block());
                            } else {
                                content_parts.push(json!({
                                    "type": "input_text",
                                    "text": image_placeholder_text(blob_ref, media_type),
                                }));
                            }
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
                    let native_call_id = call_id_by_logical
                        .get(&spec.logical_call_id)
                        .or(spec.provider_call_id.as_ref())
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
