//! [`XaiProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1, `provider_id = "xai"`)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary with regional
//! endpoints, Chat Completions + Responses wire dialects, Live Search citations, and
//! RFC-0001 6-identity `x-grok-conv-id` separation (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions,
    ProjectionConstraints, ProviderEvent, ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{
    ImagePayloadResolver, PreDeltaAttemptOutcome, PreDeltaRetryError, ProjectionOutline,
    ReplayPayloadStore, ResponseBody, RetryPolicy, RetryableHttpOutcome, classify_http_response,
    estimate_plan_tokens, evaluate_empty_completion_retry, execute_pre_delta_with_retry,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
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
        ParseContext, StagedTurnOutcome, ThinkingCallback, XaiFrameParser, XaiTurnOutcome,
        parse_xai_body_staged,
    },
};

type RetrySleepFuture = Pin<Box<dyn Future<Output = ()> + Send>>;
type RetrySleepFn = Arc<dyn Fn(Duration) -> RetrySleepFuture + Send + Sync>;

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
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    thinking_callback: Option<ThinkingCallback>,
    replay_store: Option<Arc<dyn ReplayPayloadStore>>,
    cancel_signal: CancelSignal,
    retry_sleep: Option<RetrySleepFn>,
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
            image_resolver: None,
            thinking_callback: None,
            replay_store: None,
            cancel_signal: CancelSignal::never(),
            retry_sleep: None,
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

    /// Supply an optional [`ImagePayloadResolver`] for multimodal
    /// [`oms_contracts::ContentBlock::ImageRef`] payloads.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Override the bounded pre-delta transient HTTP and empty-completion [`RetryPolicy`].
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
        self
    }

    /// Attach a cooperative [`CancelSignal`] checked before retry attempts and during retry waits.
    pub fn with_cancel_signal(mut self, cancel_signal: CancelSignal) -> Self {
        self.cancel_signal = cancel_signal;
        self
    }

    /// Inject a custom async sleep function for retry backoff delays (defaults to
    /// `tokio::time::sleep`). Useful for deterministic, instant tests of `Retry-After` waits.
    pub fn with_retry_sleep<F, Fut>(mut self, sleep: F) -> Self
    where
        F: Fn(Duration) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.retry_sleep = Some(Arc::new(move |delay| Box::pin(sleep(delay))));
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
    /// Events are sent as the response arrives. Transient HTTP errors (`408`/`424`/`429`/
    /// `500`/`502`/`503`/`504`/`529`) and benign empty completions retry strictly before any
    /// assistant delta is emitted (`R9`, `R13`). When the server no longer has the previous
    /// response, the full history is sent once instead, before any event.
    pub async fn stream_turn_detailed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<XaiTurnOutcome, XaiError> {
        self.stream_turn_detailed_with_options(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Like [`Self::stream_turn_detailed`], applying Wave 0 [`ModelRequestOptions`]
    /// (`SamplingParams`, `ServiceTier`, `CacheRetention`).
    pub async fn stream_turn_detailed_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<XaiTurnOutcome, XaiError> {
        options.validate()?;
        let conn_epoch = self.connection_epoch();
        let initial_encoded = self.encode(&plan, &options, false)?;
        let policy = self.config.retry_policy;
        let state = RetryAttemptState {
            plan: &plan,
            options: &options,
            conn_epoch,
            encoded: Mutex::new(initial_encoded),
            empty_retries_used: AtomicU32::new(0),
            cumulative_wait_ms: AtomicU64::new(0),
            policy,
            event_tx: &event_tx,
        };

        let staged = execute_pre_delta_with_retry(
            &policy,
            &self.cancel_signal,
            self.clock.as_ref(),
            |delay| {
                let delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
                saturating_add_u64(&state.cumulative_wait_ms, delay_ms);
                self.sleep_for_retry(delay)
            },
            |_attempt_num| self.run_single_attempt(&state),
        )
        .await
        .map_err(|retry_err| match retry_err {
            PreDeltaRetryError::Cancelled => XaiError::Broker(SdkError::Cancelled(
                "xAI turn cancelled during pre-delta retry".to_owned(),
            )),
            PreDeltaRetryError::Attempt(err) => err,
        })?;

        staged.commit(&event_tx, self.replay_store.as_deref()).await
    }

    async fn run_single_attempt(
        &self,
        state: &RetryAttemptState<'_>,
    ) -> PreDeltaAttemptOutcome<StagedTurnOutcome, XaiError> {
        let mut encoded = state
            .encoded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();

        let opened = match self.open_response(&encoded).await {
            Ok(outcome) => outcome,
            Err(err) => return classify_attempt_error(err, false),
        };

        let server_lost_response = encoded.strategy == RequestReplayStrategy::Continuation
            && opened.as_ref().is_err_and(|rejection| {
                is_continuation_expired_http_error(rejection.status, &rejection.body)
            });

        let opened = if server_lost_response {
            let fallback_encoded = match self.encode(state.plan, state.options, true) {
                Ok(reencoded) => reencoded,
                Err(err) => return PreDeltaAttemptOutcome::FatalError(err),
            };
            *state.encoded.lock().unwrap_or_else(PoisonError::into_inner) =
                fallback_encoded.clone();
            encoded = fallback_encoded;
            match self.open_response(&encoded).await {
                Ok(outcome) => outcome,
                Err(err) => return classify_attempt_error(err, false),
            }
        } else {
            opened
        };

        let mut response = match opened {
            Ok(resp) => resp,
            Err(rejection) => {
                let now_unix_ms = self.clock.now_unix_ms();
                return match classify_http_response(
                    rejection.status,
                    &rejection.headers,
                    now_unix_ms,
                    &state.policy,
                ) {
                    RetryableHttpOutcome::Retryable { retry_after, .. } => {
                        PreDeltaAttemptOutcome::RetryableError {
                            error: rejection.into_error(),
                            emitted_any_delta: false,
                            retry_after,
                        }
                    }
                    RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                        PreDeltaAttemptOutcome::FatalError(rejection.into_error())
                    }
                };
            }
        };

        let parse_ctx = ParseContext {
            dialect: encoded.dialect,
            connection_epoch: state.conn_epoch,
            turn_id: state.plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            delivered_injection_ids: encoded.delivered_injection_ids,
            authorization_domain: state.plan.authorization_domain.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: self.config.continuation_ttl_ms,
        };
        let thinking_callback = self.thinking_callback.as_ref();

        let is_sse = match response.is_sse().await {
            Ok(flag) => flag,
            Err(sdk_err) => return classify_attempt_error(XaiError::Broker(sdk_err), false),
        };

        let (staged, emitted_any_delta) = if is_sse {
            let mut parser = XaiFrameParser::new_retry_aware(
                &parse_ctx,
                &self.logical_call_ids,
                state.event_tx,
                thinking_callback,
            );
            let mut frames = response.into_frames();
            loop {
                match frames.next_frame().await {
                    Ok(Some(frame)) => match parser.push(&frame).await {
                        Ok(true) => break,
                        Ok(false) => {}
                        Err(err) => {
                            return classify_attempt_error(err, parser.emitted_any_delta());
                        }
                    },
                    Ok(None) => break,
                    Err(frame_err) => {
                        return classify_attempt_error(
                            XaiError::from(frame_err),
                            parser.emitted_any_delta(),
                        );
                    }
                }
            }
            let emitted = parser.emitted_any_delta();
            match parser.finish_staged() {
                Ok(staged) => (staged, emitted),
                Err(err) => return classify_attempt_error(err, emitted),
            }
        } else {
            let body_bytes = match response.read_to_end().await {
                Ok(bytes) => bytes,
                Err(sdk_err) => return classify_attempt_error(XaiError::Broker(sdk_err), false),
            };
            let (staged_res, emitted) = parse_xai_body_staged(
                &body_bytes,
                &parse_ctx,
                &self.logical_call_ids,
                state.event_tx,
                thinking_callback,
            )
            .await;
            match staged_res {
                Ok(staged) => (staged, emitted),
                Err(err) => return classify_attempt_error(err, emitted),
            }
        };

        let used = state.empty_retries_used.load(Ordering::Acquire);
        let waited = Duration::from_millis(state.cumulative_wait_ms.load(Ordering::Acquire));
        if evaluate_empty_completion_retry(
            &staged.outcome.turn,
            emitted_any_delta,
            used,
            waited,
            &state.policy,
            0.0,
        )
        .should_retry()
        {
            saturating_inc_u32(&state.empty_retries_used);
            PreDeltaAttemptOutcome::EmptyCompletion {
                result: staged,
                emitted_any_delta,
            }
        } else {
            PreDeltaAttemptOutcome::Completed(staged)
        }
    }

    fn sleep_for_retry(&self, delay: Duration) -> RetrySleepFuture {
        if let Some(ref custom_sleep) = self.retry_sleep {
            custom_sleep(delay)
        } else {
            Box::pin(tokio::time::sleep(delay))
        }
    }

    fn encode(
        &self,
        plan: &ProviderRequestPlan,
        model_options: &ModelRequestOptions,
        force_full_history: bool,
    ) -> Result<EncodedXaiRequest, XaiError> {
        let mut options = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(self.connection_epoch())
            .with_model_options(model_options)
            .with_force_full_history_fallback(force_full_history);
        if let Some(resolver) = &self.contribution_resolver {
            options = options.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(image_resolver) = &self.image_resolver {
            options = options.with_image_resolver(image_resolver.as_ref());
        }
        encode_xai_request_with_options(&self.config, plan, &options)
    }

    /// Send the request and wait for the start of the response.
    async fn open_response(
        &self,
        encoded: &EncodedXaiRequest,
    ) -> Result<Result<ResponseBody, HttpRejection>, XaiError> {
        let request = self.build_http_request(encoded)?;
        let mut stream_response = self.http_broker.execute_http_stream(request).await?;
        let status = stream_response.status;
        if (200..300).contains(&status) {
            return Ok(Ok(ResponseBody::new(stream_response)));
        }
        let headers = std::mem::take(&mut stream_response.headers);
        let body = ResponseBody::new(stream_response).read_error_body().await;
        Ok(Err(HttpRejection {
            status,
            headers,
            body,
        }))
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

    /// Execute a streaming xAI turn with [`ModelRequestOptions`], returning the strongly typed
    /// [`XaiError`].
    pub async fn stream_turn_typed_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, XaiError> {
        self.stream_turn_detailed_with_options(plan, options, event_tx)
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

    async fn stream_turn_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed_with_options(plan, options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

struct RetryAttemptState<'a> {
    plan: &'a ProviderRequestPlan,
    options: &'a ModelRequestOptions,
    conn_epoch: ConnectionEpoch,
    encoded: Mutex<EncodedXaiRequest>,
    empty_retries_used: AtomicU32,
    cumulative_wait_ms: AtomicU64,
    policy: RetryPolicy,
    event_tx: &'a mpsc::Sender<ProviderEvent>,
}

fn classify_attempt_error(
    error: XaiError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<StagedTurnOutcome, XaiError> {
    if is_retryable_transport_error(&error) {
        PreDeltaAttemptOutcome::RetryableError {
            error,
            emitted_any_delta,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(error)
    }
}

const fn is_retryable_transport_error(error: &XaiError) -> bool {
    matches!(
        error,
        XaiError::Broker(SdkError::TimedOut(_) | SdkError::ConnectionLost(_))
    )
}

fn saturating_add_u64(counter: &AtomicU64, delta: u64) {
    let mut current = counter.load(Ordering::Acquire);
    while let Err(observed) = counter.compare_exchange_weak(
        current,
        current.saturating_add(delta),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        current = observed;
    }
}

fn saturating_inc_u32(counter: &AtomicU32) {
    let mut current = counter.load(Ordering::Acquire);
    while let Err(observed) = counter.compare_exchange_weak(
        current,
        current.saturating_add(1),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        current = observed;
    }
}

/// Response with an error status.
struct HttpRejection {
    status: u16,
    headers: BTreeMap<String, String>,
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
