//! [`XaiProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1, `provider_id = "xai"`)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary with regional
//! endpoints, Chat Completions + Responses wire dialects, Live Search citations, and
//! RFC-0001 6-identity `x-grok-conv-id` separation (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{
    collections::BTreeMap,
    future::Future,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions,
    ProjectionConstraints, ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan,
    ProviderTurnResult, TokenUsage,
};
use oms_provider_support::{
    EventGate, ImagePayloadResolver, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError,
    ProjectionOutline, ReplayPayloadStore, ResponseBody, RetryPolicy, RetrySleeper,
    RetryableHttpOutcome, TokioRetrySleeper, TurnAckTracker, classify_http_response,
    estimate_plan_tokens, is_benign_empty_completion, is_retryable_sdk_error, run_pre_delta_turn,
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

/// [`RetrySleeper`] that waits with a closure.
struct SleepFn<F>(F);

#[async_trait]
impl<F, Fut> RetrySleeper for SleepFn<F>
where
    F: Fn(Duration) -> Fut + Send + Sync,
    Fut: Future<Output = ()> + Send,
{
    async fn sleep(&self, duration: Duration) {
        (self.0)(duration).await;
    }
}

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
    retry_sleeper: Arc<dyn RetrySleeper>,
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
            retry_sleeper: Arc::new(TokioRetrySleeper),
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

    /// Inject a custom async sleep function for retry backoff delays (defaults to
    /// [`TokioRetrySleeper`]). Useful for deterministic, instant tests of `Retry-After` waits.
    pub fn with_retry_sleep<F, Fut>(mut self, sleep: F) -> Self
    where
        F: Fn(Duration) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.retry_sleeper = Arc::new(SleepFn(sleep));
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

    /// Like [`Self::stream_turn_detailed`], applying [`ModelRequestOptions`]
    /// (`SamplingParams`, `ServiceTier`, `CacheRetention`).
    ///
    /// Closing the receiver of `event_tx` stops a running request at once.
    pub async fn stream_turn_detailed_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<XaiTurnOutcome, XaiError> {
        options.validate()?;
        let conn_epoch = self.connection_epoch();
        let initial_encoded = Arc::new(self.encode(&plan, &options, false)?);
        let policy = self.config.retry_policy;
        let cancel = CancelSignal::never();
        let state = RetryAttemptState {
            plan: &plan,
            options: &options,
            conn_epoch,
            encoded: Mutex::new(initial_encoded),
            selected: Mutex::new(None),
            discarded_usage: Mutex::new(None),
            event_tx: &event_tx,
        };

        run_pre_delta_turn(
            &policy,
            &cancel,
            self.clock.as_ref(),
            self.retry_sleeper.as_ref(),
            &event_tx,
            |retry_err| match retry_err {
                PreDeltaRetryError::Cancelled => XaiError::Broker(SdkError::Cancelled(
                    "xAI turn cancelled during pre-delta retry".to_owned(),
                )),
                PreDeltaRetryError::Attempt(err) => err,
            },
            XaiError::from,
            |_attempt_num, ack_tracker| self.run_single_attempt(&state, ack_tracker),
        )
        .await?;

        let mut selected = state
            .selected
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .ok_or_else(|| {
                XaiError::MalformedResponse("xAI turn ended without a reply".to_owned())
            })?;
        selected.outcome.discarded_empty_usage = state
            .discarded_usage
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        selected
            .commit(&event_tx, self.replay_store.as_deref())
            .await
    }

    async fn run_single_attempt(
        &self,
        state: &RetryAttemptState<'_>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, XaiError> {
        state.discard_selected();

        let (staged, emitted_any_delta) = match self.execute_attempt(state, ack_tracker).await {
            Ok(reply) => reply,
            Err(AttemptFailure::Retryable { error, retry_after }) => {
                return PreDeltaAttemptOutcome::RetryableError {
                    error,
                    emitted_any_delta: false,
                    retry_after,
                };
            }
            Err(AttemptFailure::Fatal(error)) => return PreDeltaAttemptOutcome::FatalError(error),
        };

        let is_empty = is_benign_empty_completion(&staged.outcome.turn, emitted_any_delta);
        // No events here: `StagedTurnOutcome::commit` sends them after it has stored the replay
        // payload that they refer to.
        let commit = PendingTurnCommit::new(staged.outcome.turn.clone(), Vec::new());
        *state
            .selected
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(staged);

        if is_empty {
            PreDeltaAttemptOutcome::EmptyCompletion {
                result: commit,
                emitted_any_delta,
            }
        } else {
            PreDeltaAttemptOutcome::Completed(commit)
        }
    }

    async fn execute_attempt(
        &self,
        state: &RetryAttemptState<'_>,
        ack_tracker: TurnAckTracker,
    ) -> Result<(StagedTurnOutcome, bool), AttemptFailure> {
        let mut encoded = Arc::clone(&state.encoded.lock().unwrap_or_else(PoisonError::into_inner));
        let opened = self.open_response_or_classify(&encoded).await?;

        let server_lost_response = encoded.strategy == RequestReplayStrategy::Continuation
            && opened.as_ref().is_err_and(|rejection| {
                is_continuation_expired_http_error(rejection.status, &rejection.body)
            });

        let opened = if server_lost_response {
            let fallback_encoded = Arc::new(
                self.encode(state.plan, state.options, true)
                    .map_err(AttemptFailure::Fatal)?,
            );
            *state.encoded.lock().unwrap_or_else(PoisonError::into_inner) =
                Arc::clone(&fallback_encoded);
            encoded = fallback_encoded;
            self.open_response_or_classify(&encoded).await?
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
                ) {
                    RetryableHttpOutcome::Retryable { retry_after, .. } => {
                        Err(AttemptFailure::Retryable {
                            error: rejection.into_error(true, retry_after),
                            retry_after,
                        })
                    }
                    RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                        Err(AttemptFailure::Fatal(rejection.into_error(false, None)))
                    }
                };
            }
        };

        let parse_ctx = ParseContext {
            dialect: encoded.dialect,
            connection_epoch: state.conn_epoch,
            turn_id: state.plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            delivered_injection_ids: encoded.delivered_injection_ids.clone(),
            authorization_domain: state.plan.authorization_domain.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: self.config.continuation_ttl_ms,
        };
        let thinking_callback = self.thinking_callback.as_ref();

        // Once the HTTP response has started, transport and parsing errors are final so an
        // in-flight turn is never replayed blindly (`R9`, RFC-0001 §2.2).
        let is_sse = response
            .is_sse()
            .await
            .map_err(|sdk_err| AttemptFailure::Fatal(XaiError::Broker(sdk_err)))?;

        if is_sse {
            let mut parser = XaiFrameParser::new_retry_aware(
                &parse_ctx,
                &self.logical_call_ids,
                state.event_tx,
                ack_tracker,
                thinking_callback,
            );
            let mut frames = response.into_frames();
            while let Some(frame) = frames
                .next_frame()
                .await
                .map_err(|frame_err| AttemptFailure::Fatal(XaiError::from(frame_err)))?
            {
                if parser.push(&frame).await.map_err(AttemptFailure::Fatal)? {
                    break;
                }
            }
            let emitted = parser.emitted_any_delta();
            let staged = parser.finish_staged().map_err(AttemptFailure::Fatal)?;
            Ok((staged, emitted))
        } else {
            let body_bytes = response
                .read_to_end()
                .await
                .map_err(|sdk_err| AttemptFailure::Fatal(XaiError::Broker(sdk_err)))?;
            let gate = EventGate::pre_delta_with_ack(state.event_tx, ack_tracker);
            parse_xai_body_staged(
                &body_bytes,
                &parse_ctx,
                &self.logical_call_ids,
                gate,
                thinking_callback,
            )
            .await
            .map_err(AttemptFailure::Fatal)
        }
    }

    async fn open_response_or_classify(
        &self,
        encoded: &EncodedXaiRequest,
    ) -> Result<Result<ResponseBody, HttpRejection>, AttemptFailure> {
        self.open_response(encoded).await.map_err(|error| {
            let XaiError::Broker(sdk_err) = &error else {
                return AttemptFailure::Fatal(error);
            };
            if !is_retryable_sdk_error(sdk_err) {
                return AttemptFailure::Fatal(error);
            }

            let retry_after = match sdk_err {
                SdkError::ProviderRejected { retry_after, .. } => *retry_after,
                _ => None,
            };
            AttemptFailure::Retryable { error, retry_after }
        })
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
    pub async fn stream_turn_with_options_typed(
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
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        envelope.validate()?;
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

enum AttemptFailure {
    Retryable {
        error: XaiError,
        retry_after: Option<Duration>,
    },
    Fatal(XaiError),
}

struct RetryAttemptState<'a> {
    plan: &'a ProviderRequestPlan,
    options: &'a ModelRequestOptions,
    conn_epoch: ConnectionEpoch,
    encoded: Mutex<Arc<EncodedXaiRequest>>,
    /// Whole outcome of the last completed attempt, because [`run_pre_delta_turn`] returns only the
    /// canonical turn.
    selected: Mutex<Option<StagedTurnOutcome>>,
    /// Usage of the empty replies that were retried.
    discarded_usage: Mutex<Option<TokenUsage>>,
    event_tx: &'a mpsc::Sender<ProviderEvent>,
}

impl RetryAttemptState<'_> {
    /// Drop the reply of the attempt before this one, and count its usage.
    fn discard_selected(&self) {
        let discarded = self
            .selected
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let Some(usage) = discarded
            .map(|staged| staged.outcome.turn.usage)
            .filter(|usage| *usage != TokenUsage::default())
        else {
            return;
        };

        let mut total = self
            .discarded_usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let total = total.get_or_insert_default();
        total.input_tokens = total.input_tokens.saturating_add(usage.input_tokens);
        total.output_tokens = total.output_tokens.saturating_add(usage.output_tokens);
        total.cached_input_tokens = total
            .cached_input_tokens
            .saturating_add(usage.cached_input_tokens);
        total.reasoning_tokens = total
            .reasoning_tokens
            .saturating_add(usage.reasoning_tokens);
    }
}

/// Response with an error status.
struct HttpRejection {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

impl HttpRejection {
    fn into_error(self, retryable: bool, retry_after: Option<Duration>) -> XaiError {
        let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&self.body);
        XaiError::HttpStatus {
            status: self.status,
            provider_code,
            body_excerpt,
            retryable,
            retry_after,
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
