//! xAI Grok regional endpoint resolution, dual wire dialect (`ChatCompletions` / `Responses`),
//! Live Search configuration, and RFC-0001 6-identity separation (`x-grok-conv-id`)
//! (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19, B5; faithful to upstream `xai-base-url.ts`).

use std::{
    fmt,
    str::FromStr,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    AuthorizationDomain, CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch,
    ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::error::XaiError;

/// Stable provider identifier returned by [`oms_sdk::Provider::provider_id`].
pub const PROVIDER_ID: &str = "xai";

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-xai";

/// Package version of `oms-provider-xai`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// Bundled default xAI API v1 base URL (matches upstream `XAI_DEFAULT_BASE_URL`).
pub const XAI_DEFAULT_BASE_URL: &str = "https://api.x.ai/v1";

/// xAI US East 1 regional API v1 base URL.
pub const XAI_US_EAST_1_BASE_URL: &str = "https://us-east-1.api.x.ai/v1";

/// xAI EU West 1 regional API v1 base URL.
pub const XAI_EU_WEST_1_BASE_URL: &str = "https://eu-west-1.api.x.ai/v1";

/// API family tag embedded in [`ReplayCompatibilityKey`] for `/v1/chat/completions`.
pub const XAI_CHAT_COMPLETIONS_API_FAMILY: &str = "xai_chat_completions";

/// API family tag embedded in [`ReplayCompatibilityKey`] for `/v1/responses`.
pub const XAI_RESPONSES_API_FAMILY: &str = "xai_responses";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "xai-grok-v1";

/// Default encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "xai-v1";

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Default ephemeral continuation TTL in milliseconds for Responses dialect (1 hour).
pub const DEFAULT_CONTINUATION_TTL_MS: u64 = 3_600_000;

/// xAI Grok conversation/cache routing header emitted strictly from
/// `ProviderRequestPlan::cache_routing_key`.
pub const XAI_CONVERSATION_HEADER: &str = "x-grok-conv-id";

/// Regional endpoint selector for xAI Grok APIs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(tag = "region", rename_all = "snake_case")]
pub enum XaiRegion {
    /// Global default endpoint (`https://api.x.ai/v1`).
    #[default]
    Default,
    /// US East 1 regional endpoint (`https://us-east-1.api.x.ai/v1`).
    UsEast1,
    /// EU West 1 regional endpoint (`https://eu-west-1.api.x.ai/v1`).
    EuWest1,
    /// Explicitly configured custom base URL (validated HTTP/HTTPS, no userinfo/query/fragment).
    Custom { base_url: String },
}

impl XaiRegion {
    /// Resolve and validate the base URL for this region (trailing slashes stripped).
    pub fn base_url(&self) -> Result<String, XaiError> {
        match self {
            Self::Default => Ok(XAI_DEFAULT_BASE_URL.to_owned()),
            Self::UsEast1 => Ok(XAI_US_EAST_1_BASE_URL.to_owned()),
            Self::EuWest1 => Ok(XAI_EU_WEST_1_BASE_URL.to_owned()),
            Self::Custom { base_url } => validate_and_normalize_base_url(base_url),
        }
    }
}

/// Authentication modality used with xAI base URL resolution (faithful to `xai-base-url.ts`).
///
/// Official `xai-oauth` credentials MUST NEVER be redirected to an ambient `XAI_BASE_URL`
/// override — they stay bound to the bundled official xAI endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum XaiAuthMode {
    /// Standard API key authentication (`xai`); allowed to follow validated `XAI_BASE_URL`.
    #[default]
    ApiKey,
    /// Official xAI OAuth bearer (`xai-oauth`); NEVER follows `XAI_BASE_URL` overrides.
    OAuth,
}

/// Resolve the effective xAI base URL faithfully following upstream `xai-base-url.ts`:
///
/// - Explicit regional (`UsEast1`, `EuWest1`) or non-default `Custom` base URLs ALWAYS win
///   over `env_base_url_override` (`XAI_BASE_URL`).
/// - Under [`XaiAuthMode::OAuth`], `env_base_url_override` is NEVER applied so official xAI
///   OAuth credentials cannot be diverted to an untrusted override host.
/// - Under [`XaiAuthMode::ApiKey`], when targeting the bundled default `https://api.x.ai/v1`,
///   a non-empty validated `env_base_url_override` redirects traffic (trailing slashes stripped).
pub fn resolve_xai_base_url(
    region: &XaiRegion,
    env_base_url_override: Option<&str>,
    auth_mode: XaiAuthMode,
) -> Result<String, XaiError> {
    let base = region.base_url()?;
    if base != XAI_DEFAULT_BASE_URL {
        return Ok(base);
    }
    if auth_mode == XaiAuthMode::OAuth {
        return Ok(base);
    }
    if let Some(raw_override) = env_base_url_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return validate_and_normalize_base_url(raw_override);
    }
    Ok(base)
}

/// Wire protocol dialect supported by xAI Grok endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum XaiApiDialect {
    /// OpenAI-compatible Chat Completions (`/v1/chat/completions`).
    #[default]
    ChatCompletions,
    /// OpenAI-compatible Responses API (`/v1/responses`).
    Responses,
}

impl XaiApiDialect {
    pub const fn api_family(self) -> &'static str {
        match self {
            Self::ChatCompletions => XAI_CHAT_COMPLETIONS_API_FAMILY,
            Self::Responses => XAI_RESPONSES_API_FAMILY,
        }
    }
}

impl fmt::Display for XaiApiDialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ChatCompletions => f.write_str("chat_completions"),
            Self::Responses => f.write_str("responses"),
        }
    }
}

/// Resolve a validated xAI base URL into the full endpoint URL for `dialect`.
pub fn resolve_xai_endpoint(base_url: &str, dialect: XaiApiDialect) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    match dialect {
        XaiApiDialect::ChatCompletions => {
            if trimmed.ends_with("/chat/completions") {
                trimmed.to_owned()
            } else if trimmed.ends_with("/v1") {
                format!("{trimmed}/chat/completions")
            } else {
                format!("{trimmed}/v1/chat/completions")
            }
        }
        XaiApiDialect::Responses => {
            if trimmed.ends_with("/responses") {
                trimmed.to_owned()
            } else if trimmed.ends_with("/v1") {
                format!("{trimmed}/responses")
            } else {
                format!("{trimmed}/v1/responses")
            }
        }
    }
}

/// Grok reasoning effort selector (`"low"` or `"high"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum XaiReasoningEffort {
    Low,
    High,
}

impl XaiReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
        }
    }
}

impl fmt::Display for XaiReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for XaiReasoningEffort {
    type Err = XaiError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            other => Err(XaiError::InvalidConfig(format!(
                "unsupported xAI reasoning_effort `{other}`; expected `low` or `high`"
            ))),
        }
    }
}

/// Live Search mode for xAI `search_parameters.mode` (`"auto" | "on" | "off"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum LiveSearchMode {
    #[default]
    Auto,
    On,
    Off,
}

impl LiveSearchMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }
}

impl fmt::Display for LiveSearchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// xAI Live Search request configuration emitted under `"search_parameters"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveSearchConfig {
    pub mode: LiveSearchMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_citations: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_search_results: Option<u32>,
}

impl LiveSearchConfig {
    pub const fn new(mode: LiveSearchMode) -> Self {
        Self {
            mode,
            return_citations: None,
            max_search_results: None,
        }
    }

    pub const fn with_return_citations(mut self, return_citations: bool) -> Self {
        self.return_citations = Some(return_citations);
        self
    }

    pub const fn with_max_search_results(mut self, max_results: u32) -> Self {
        self.max_search_results = Some(max_results);
        self
    }
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde `default` for an `Option<u64>` field must return the field type"
)]
const fn default_continuation_ttl_ms() -> Option<u64> {
    Some(DEFAULT_CONTINUATION_TTL_MS)
}

const fn default_true() -> bool {
    true
}

/// Configuration for [`crate::XaiProvider`].
///
/// Enforces RFC-0001 security boundaries:
/// - Strictly holds an opaque [`SecretHandleId`] (redacted in [`fmt::Debug`]) via
///   [`oms_sdk::HttpCredentialBroker`] with default [`RedirectPolicy::DenyAll`] (`R19`, `B5`).
/// - Strictly separates all 6 RFC-0001 identities: `x-grok-conv-id` is derived exclusively
///   from `ProviderRequestPlan::cache_routing_key`, never from `secret_handle`, and distinct
///   [`AuthorizationDomain`]s never share continuations or pinned credentials.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiConfig {
    /// Regional endpoint selector (`Default`, `UsEast1`, `EuWest1`, or validated `Custom`).
    #[serde(default)]
    pub region: XaiRegion,
    /// Authentication modality (`ApiKey` vs `OAuth`) governing `XAI_BASE_URL` override rules.
    #[serde(default)]
    pub auth_mode: XaiAuthMode,
    /// Optional validated `XAI_BASE_URL` environment override (never applied for `OAuth` or
    /// explicit regional/custom URLs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url_override: Option<String>,
    /// Wire protocol dialect (`ChatCompletions` or `Responses`).
    #[serde(default)]
    pub dialect: XaiApiDialect,
    /// Default Grok model identifier (used when `plan.model` is empty).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered secret handle (NEVER raw API key bytes; redacted in `Debug`).
    pub secret_handle: SecretHandleId,
    /// Optional pinned [`AuthorizationDomain`]; when set, requests from any other domain
    /// are rejected fail-closed with [`XaiError::AuthorizationDomainMismatch`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_domain: Option<AuthorizationDomain>,
    /// Optional Grok reasoning effort (`"low"` or `"high"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<XaiReasoningEffort>,
    /// Optional xAI Live Search configuration (`"search_parameters"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search_parameters: Option<LiveSearchConfig>,
    /// Strip historical thinking blocks when replaying prior assistant turns (default `true`).
    #[serde(default = "default_true")]
    pub strip_thinking_history: bool,
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional explicit output token ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional system instructions override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_override: Option<String>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Request timeout in milliseconds passed to the HTTP broker.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Optional TTL in milliseconds for ephemeral [`oms_contracts::Continuation`] handles
    /// emitted under [`XaiApiDialect::Responses`].
    #[serde(default = "default_continuation_ttl_ms")]
    pub continuation_ttl_ms: Option<u64>,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Whether to include `"stream_options": { "include_usage": true }` for Chat Completions.
    #[serde(default = "default_true")]
    pub include_stream_usage: bool,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "`instructions_override` holds prompt text and is left out of Debug output"
)]
impl fmt::Debug for XaiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("XaiConfig")
            .field("region", &self.region)
            .field("auth_mode", &self.auth_mode)
            .field("base_url_override", &self.base_url_override)
            .field("dialect", &self.dialect)
            .field("model", &self.model)
            .field("account_affinity", &self.account_affinity)
            .field("secret_handle", &"<REDACTED>")
            .field("authorization_domain", &self.authorization_domain)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("search_parameters", &self.search_parameters)
            .field("strip_thinking_history", &self.strip_thinking_history)
            .field("compat_class", &self.compat_class)
            .field("encoding_rev", &self.encoding_rev)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("redirect_policy", &self.redirect_policy)
            .field("timeout_ms", &self.timeout_ms)
            .field("continuation_ttl_ms", &self.continuation_ttl_ms)
            .field("stream", &self.stream)
            .field("include_stream_usage", &self.include_stream_usage)
            .finish()
    }
}

impl XaiConfig {
    /// Create a new xAI configuration targeting `region` with secure defaults
    /// (`RedirectPolicy::DenyAll`, `XaiApiDialect::ChatCompletions`, SSE streaming enabled).
    pub fn new(
        region: XaiRegion,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            region,
            auth_mode: XaiAuthMode::ApiKey,
            base_url_override: None,
            dialect: XaiApiDialect::ChatCompletions,
            model: model.into(),
            account_affinity,
            secret_handle,
            authorization_domain: None,
            reasoning_effort: None,
            search_parameters: None,
            strip_thinking_history: true,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_output_tokens: None,
            instructions_override: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            continuation_ttl_ms: Some(DEFAULT_CONTINUATION_TTL_MS),
            stream: true,
            include_stream_usage: true,
        }
    }

    /// Resolve the validated base URL (`https://api.x.ai/v1`, regional, or custom).
    pub fn resolved_base_url(&self) -> Result<String, XaiError> {
        resolve_xai_base_url(
            &self.region,
            self.base_url_override.as_deref(),
            self.auth_mode,
        )
    }

    /// Resolve the full target endpoint URL (`/chat/completions` or `/responses`).
    pub fn resolved_endpoint_url(&self) -> Result<String, XaiError> {
        let base = self.resolved_base_url()?;
        Ok(resolve_xai_endpoint(&base, self.dialect))
    }

    pub fn with_auth_mode(mut self, auth_mode: XaiAuthMode) -> Self {
        self.auth_mode = auth_mode;
        self
    }

    pub fn with_base_url_override(mut self, override_url: impl Into<String>) -> Self {
        self.base_url_override = Some(override_url.into());
        self
    }

    pub fn with_dialect(mut self, dialect: XaiApiDialect) -> Self {
        self.dialect = dialect;
        self
    }

    pub fn with_authorization_domain(mut self, domain: AuthorizationDomain) -> Self {
        self.authorization_domain = Some(domain);
        self
    }

    pub fn with_reasoning_effort(mut self, effort: XaiReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub fn with_search_parameters(mut self, search: LiveSearchConfig) -> Self {
        self.search_parameters = Some(search);
        self
    }

    pub fn with_strip_thinking_history(mut self, strip: bool) -> Self {
        self.strip_thinking_history = strip;
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    pub fn with_instructions_override(mut self, instructions: impl Into<String>) -> Self {
        self.instructions_override = Some(instructions.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_continuation_ttl_ms(mut self, ttl_ms: Option<u64>) -> Self {
        self.continuation_ttl_ms = ttl_ms;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub fn with_include_stream_usage(mut self, include: bool) -> Self {
        self.include_stream_usage = include;
        self
    }

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), XaiError> {
        let _ = self.resolved_endpoint_url()?;
        if self.model.trim().is_empty() {
            return Err(XaiError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
        }
        if self.compat_class.trim().is_empty() {
            return Err(XaiError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(XaiError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(XaiError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        if let Some(ref search) = self.search_parameters {
            if let Some(max_res) = search.max_search_results {
                if max_res == 0 {
                    return Err(XaiError::InvalidConfig(
                        "search_parameters.max_search_results must be greater than zero".to_owned(),
                    ));
                }
            }
        }
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(XaiError::InvalidConfig(
                    "xAI provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the [`ReplayCompatibilityKey`] explicitly scoped to `authorization_domain` so
    /// durable replay attachments and continuations can NEVER be merged across distinct
    /// [`AuthorizationDomain`]s (RFC-0001 6-identity separation).
    pub fn compatibility_key_for(
        &self,
        authorization_domain: &AuthorizationDomain,
    ) -> Result<ReplayCompatibilityKey, XaiError> {
        let endpoint = self.resolved_endpoint_url()?;
        Ok(ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: self.dialect.api_family().to_owned(),
            endpoint,
            account_scope: self.account_affinity.clone(),
            model_compat_class: self.compat_class.clone(),
            encoding_rev: format!(
                "{}:domain={}",
                self.encoding_rev,
                authorization_domain.as_str()
            ),
        })
    }
}

fn validate_and_normalize_base_url(raw: &str) -> Result<String, XaiError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(XaiError::InvalidConfig(
            "xAI base_url must not be empty".to_owned(),
        ));
    }
    let parsed = Url::parse(trimmed).map_err(|error| {
        XaiError::InvalidConfig(format!("invalid xAI base_url `{trimmed}`: {error}"))
    })?;
    match parsed.scheme() {
        "https" | "http" => {}
        other => {
            return Err(XaiError::InvalidConfig(format!(
                "xAI base_url scheme `{other}` is forbidden; expected https or http"
            )));
        }
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(XaiError::InvalidConfig(
            "xAI base_url must not contain embedded URL userinfo".to_owned(),
        ));
    }
    if parsed.host_str().is_none() {
        return Err(XaiError::InvalidConfig(
            "xAI base_url is missing a host".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(XaiError::InvalidConfig(
            "xAI base_url must not include query parameters or fragments".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Snapshot of runtime fencing epochs stamped onto every [`oms_contracts::HttpBrokerRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for EpochSnapshot {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Live source of runtime fencing epochs forwarded to [`oms_sdk::HttpCredentialBroker`].
pub trait EpochProvider: Send + Sync {
    fn current_epochs(&self) -> EpochSnapshot;
}

/// Fixed epoch provider returning a constant [`EpochSnapshot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticEpochProvider {
    snapshot: EpochSnapshot,
}

impl StaticEpochProvider {
    pub const fn new(snapshot: EpochSnapshot) -> Self {
        Self { snapshot }
    }
}

impl EpochProvider for StaticEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        self.snapshot
    }
}

/// Thread-safe mutable epoch provider suitable for live runtime integration.
#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "fields mirror the `EpochSnapshot` names and appear in Debug output"
)]
pub struct AtomicEpochProvider {
    lease_epoch: AtomicU64,
    policy_epoch: AtomicU64,
    capability_epoch: AtomicU64,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            lease_epoch: AtomicU64::new(initial.lease_epoch.as_u64()),
            policy_epoch: AtomicU64::new(initial.policy_epoch.as_u64()),
            capability_epoch: AtomicU64::new(initial.capability_epoch.as_u64()),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        self.lease_epoch
            .store(snapshot.lease_epoch.as_u64(), Ordering::Release);
        self.policy_epoch
            .store(snapshot.policy_epoch.as_u64(), Ordering::Release);
        self.capability_epoch
            .store(snapshot.capability_epoch.as_u64(), Ordering::Release);
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            lease_epoch: LeaseEpoch::new(self.lease_epoch.load(Ordering::Acquire)),
            policy_epoch: PolicyEpoch::new(self.policy_epoch.load(Ordering::Acquire)),
            capability_epoch: CapabilityEpoch::new(self.capability_epoch.load(Ordering::Acquire)),
        }
    }
}

/// Time source abstraction used for acknowledgment timestamps and continuation expiry.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;
}

/// Wall-clock [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Deterministic controllable [`Clock`] for tests.
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicU64,
}

impl FixedClock {
    pub const fn new(initial_unix_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_unix_ms),
        }
    }

    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.now_ms.store(unix_ms, Ordering::Release);
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        let mut current = self.now_ms.load(Ordering::Acquire);
        loop {
            let next = current.saturating_add(delta_ms);
            match self.now_ms.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

impl Clock for FixedClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

/// Checked, monotonic, non-wrapping allocator for internal [`LogicalCallId`]s (RFC-0001 §2.2, B4).
#[derive(Debug)]
pub struct LogicalCallIdAllocator {
    next_id: AtomicU64,
}

impl LogicalCallIdAllocator {
    pub const fn new(first_id: LogicalCallId) -> Self {
        Self {
            next_id: AtomicU64::new(first_id.as_u64()),
        }
    }

    pub fn allocate(&self) -> Result<LogicalCallId, XaiError> {
        let mut current = self.next_id.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(XaiError::IdOverflow(
                    "logical_call_id counter exhausted (u64::MAX reached)".to_owned(),
                ));
            }
            let next = current.checked_add(1).unwrap_or(0);
            match self.next_id.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(LogicalCallId::new(current)),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Default for LogicalCallIdAllocator {
    fn default() -> Self {
        Self::new(LogicalCallId::initial())
    }
}
