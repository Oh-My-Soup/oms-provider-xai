//! [`XaiProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1, `provider_id = "xai"`)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary with regional
//! endpoints, Chat Completions + Responses wire dialects, Live Search citations, and
//! RFC-0001 6-identity `x-grok-conv-id` separation (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ProjectionConstraints,
    ProviderEvent, ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{
    ProjectionOutline, ReplayPayloadStore, ResponseBody, estimate_plan_tokens,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, LogicalCallIdAllocator, PROVIDER_ID, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock, XaiConfig,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedXaiRequest, RequestReplayStrategy,
        encode_xai_request_with_options,
    },
    error::{ERROR_FORMAT, XaiError},
    parse::{
        ParseContext, ThinkingCallback, XaiFrameParser, XaiTurnOutcome, parse_xai_body_with_store,
    },
};

/// xAI Grok streaming provider implementing [`oms_sdk::Provider`] (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5, 6-Identity Separation)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw API keys or bearer tokens.
/// - Delegates `Authorization: Bearer <secret>` injection exclusively to the host broker
///   with explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
/// - Emits `x-grok-conv-id` exclusively from `ProviderRequestPlan::cache_routing_key` and
///   never merges credentials or continuations across distinct `AuthorizationDomain`s.
pub struct XaiProvider {
    config: XaiConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    thinking_callback: Option<ThinkingCallback>,
    replay_store: Option<Arc<dyn ReplayPayloadStore>>,
    connection_epoch: AtomicU64,
    logical_call_ids: LogicalCallIdAllocator,
}

impl XaiProvider {
    /// Construct a validated [`XaiProvider`] bound to the host [`HttpCredentialBroker`].
    pub fn new(
        config: XaiConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, XaiError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            thinking_callback: None,
            replay_store: None,
            connection_epoch: AtomicU64::new(ConnectionEpoch::initial().as_u64()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped onto every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g. [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Attach an optional live [`ThinkingCallback`] invoked on every extracted reasoning delta.
    pub fn with_thinking_callback(mut self, callback: ThinkingCallback) -> Self {
        self.thinking_callback = Some(callback);
        self
    }

    /// Keep the payloads of replay attachments in `store`.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = Some(store);
        self
    }

    /// Override the initial [`ConnectionEpoch`].
    pub fn with_connection_epoch(self, epoch: ConnectionEpoch) -> Self {
        self.connection_epoch
            .store(epoch.as_u64(), Ordering::Release);
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID.
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &XaiConfig {
        &self.config
    }

    /// Return the provider's active [`ConnectionEpoch`].
    pub fn connection_epoch(&self) -> ConnectionEpoch {
        ConnectionEpoch::new(self.connection_epoch.load(Ordering::Acquire))
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded xAI request.
    ///
    /// Strictly delegates credential injection to [`HttpCredentialBroker`] via
    /// [`XaiConfig::secret_handle`] and NEVER embeds raw secrets in `headers` or `body`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedXaiRequest,
    ) -> Result<HttpBrokerRequest, XaiError> {
        let body_bytes =
            serde_json::to_vec(&encoded.body).map_err(|error| XaiError::Json(error.to_string()))?;
        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers: encoded.headers.clone(),
            body: body_bytes,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, protected spans, and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let mut outline = ProjectionOutline::new(&plan.messages);
        outline.mark_exchange_ends();
        let estimated_input_cost = estimate_plan_tokens(
            plan,
            self.config.instructions_override.as_deref(),
            !self.config.strip_thinking_history,
        );
        outline.into_constraints(
            &[
                "preserve_atomic_tool_call_result_pairs",
                "require_unique_non_empty_native_call_ids",
                "isolate_x_grok_conv_id_and_authorization_domain",
            ],
            estimated_input_cost,
        )
    }

    /// Execute a streaming xAI turn returning both canonical [`ProviderTurnResult`] and
    /// xAI Live Search `citations` / durable `XaiReplayPayload`.
    ///
    /// Events are sent as the response arrives. When the server no longer has the previous
    /// response, the full history is sent once instead, before any event.
    pub async fn stream_turn_detailed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<XaiTurnOutcome, XaiError> {
        let conn_epoch = self.connection_epoch();
        let mut encoded = self.encode(&plan, false)?;
        let mut opened = self.open_response(&encoded).await?;
        let server_lost_response = encoded.strategy == RequestReplayStrategy::Continuation
            && opened.as_ref().is_err_and(|rejection| {
                is_continuation_expired_http_error(rejection.status, &rejection.body)
            });
        if server_lost_response {
            encoded = self.encode(&plan, true)?;
            opened = self.open_response(&encoded).await?;
        }
        let mut response = opened.map_err(HttpRejection::into_error)?;

        let parse_ctx = ParseContext {
            dialect: encoded.dialect,
            connection_epoch: conn_epoch,
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            delivered_injection_ids: encoded.delivered_injection_ids,
            authorization_domain: plan.authorization_domain,
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: self.config.continuation_ttl_ms,
        };
        let thinking_callback = self.thinking_callback.as_ref();
        let replay_store = self.replay_store.as_deref();

        if !response.is_sse().await? {
            return parse_xai_body_with_store(
                &response.read_to_end().await?,
                &parse_ctx,
                &self.logical_call_ids,
                &event_tx,
                thinking_callback,
                replay_store,
            )
            .await;
        }
        let mut parser = XaiFrameParser::new(
            &parse_ctx,
            &self.logical_call_ids,
            &event_tx,
            thinking_callback,
            replay_store,
        );
        let mut frames = response.into_frames();
        while let Some(frame) = frames.next_frame().await? {
            if parser.push(&frame).await? {
                break;
            }
        }
        parser.finish().await
    }

    fn encode(
        &self,
        plan: &ProviderRequestPlan,
        force_full_history: bool,
    ) -> Result<EncodedXaiRequest, XaiError> {
        let mut options = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(self.connection_epoch())
            .with_force_full_history_fallback(force_full_history);
        if let Some(resolver) = &self.contribution_resolver {
            options = options.with_contribution_resolver(resolver.as_ref());
        }
        encode_xai_request_with_options(&self.config, plan, &options)
    }

    /// Send the request and wait for the start of the response.
    async fn open_response(
        &self,
        encoded: &EncodedXaiRequest,
    ) -> Result<Result<ResponseBody, HttpRejection>, XaiError> {
        let request = self.build_http_request(encoded)?;
        let response = ResponseBody::new(self.http_broker.execute_http_stream(request).await?);
        let status = response.status();
        if (200..300).contains(&status) {
            return Ok(Ok(response));
        }
        let body = response.read_error_body().await;
        Ok(Err(HttpRejection { status, body }))
    }

    /// Execute a streaming xAI turn returning the strongly typed [`XaiError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, XaiError> {
        self.stream_turn_detailed(plan, event_tx)
            .await
            .map(|outcome| outcome.turn)
    }
}

#[async_trait]
impl Provider for XaiProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

/// Response with an error status.
struct HttpRejection {
    status: u16,
    body: Vec<u8>,
}

impl HttpRejection {
    fn into_error(self) -> XaiError {
        let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&self.body);
        XaiError::HttpStatus {
            status: self.status,
            provider_code,
            body_excerpt,
        }
    }
}

/// Whether an error response means that the server does not have the response of a
/// `previous_response_id` (RFC-0001 Scenario 12).
pub fn is_continuation_expired_http_error(status: u16, body: &[u8]) -> bool {
    if status != 404 && status != 400 {
        return false;
    }
    let (code, message) = ERROR_FORMAT.read_http_error(body);
    let code = code.unwrap_or_default().to_ascii_lowercase();
    let message = message.to_ascii_lowercase();
    code == "previous_response_not_found"
        || code == "response_not_found"
        || message.contains("previous_response")
        || message.contains("previous response")
        || (status == 404 && (message.contains("not found") || message.contains("expired")))
}
