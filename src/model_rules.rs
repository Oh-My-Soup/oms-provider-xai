//! Rules for the models of this provider (RFC-0001 §4.4 Slot 1).

use oms_provider_support::{ModelRule, find_model_rule};

/// What the provider has to know about a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// Models of one family accept each other's replay state.
    pub family: &'static str,
}

/// The first matching rule wins.
const MODEL_RULES: &[ModelRule<ModelCapabilities>] = &[
    rule("grok-code*", "grok-code"),
    rule("grok-4*", "grok-4"),
    rule("grok-3*", "grok-3"),
    rule("grok-2*", "grok-2"),
];

const fn rule(pattern: &'static str, family: &'static str) -> ModelRule<ModelCapabilities> {
    ModelRule {
        pattern,
        capabilities: ModelCapabilities { family },
    }
}

/// Family of `model` for the replay compatibility key. A model without a rule is its own family.
pub fn model_family(model: &str) -> String {
    find_model_rule(MODEL_RULES, model).map_or_else(
        || model.trim().to_ascii_lowercase(),
        |capabilities| capabilities.family.to_owned(),
    )
}
