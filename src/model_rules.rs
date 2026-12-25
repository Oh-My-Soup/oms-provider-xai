//! Rules for the models of this provider (RFC-0001 §4.4 Slot 1).

use oms_provider_support::{ModelRule, find_model_rule};

/// What the provider has to know about a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// Models of one family accept each other's replay state.
    pub family: &'static str,
    /// Whether the model accepts `stop` sequences on Chat Completions.
    ///
    /// xAI reasoning models (`grok-4`, `grok-3-mini`, `grok-code`) reject `stop` with HTTP 400.
    pub supports_stop: bool,
}

/// The first matching rule wins.
const MODEL_RULES: &[ModelRule<ModelCapabilities>] = &[
    rule("grok-code*", "grok-code", false),
    rule("grok-4*non-reasoning*", "grok-4", true),
    rule("grok-4*", "grok-4", false),
    rule("grok-3-mini*", "grok-3", false),
    rule("grok-3*", "grok-3", true),
    rule("grok-2*", "grok-2", true),
];

const fn rule(
    pattern: &'static str,
    family: &'static str,
    supports_stop: bool,
) -> ModelRule<ModelCapabilities> {
    ModelRule {
        pattern,
        capabilities: ModelCapabilities {
            family,
            supports_stop,
        },
    }
}

/// Family of `model` for the replay compatibility key. A model without a rule is its own family.
pub fn model_family(model: &str) -> String {
    find_model_rule(MODEL_RULES, model).map_or_else(
        || model.trim().to_ascii_lowercase(),
        |capabilities| capabilities.family.to_owned(),
    )
}

/// Whether `model` accepts `stop` sequences on xAI Chat Completions.
pub fn model_supports_stop(model: &str) -> bool {
    find_model_rule(MODEL_RULES, model).is_none_or(|capabilities| capabilities.supports_stop)
}
