//! Closed receivers, image limits of a request, and error codes of `oms-provider-xai`.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage, ContentBlock,
    ContentDigest, HttpBrokerRequest, HttpBrokerResponse, MessageRole, ProviderAccountAffinity,
    ProviderRequestPlan, RunId, SecretHandleId, SessionId, TurnId,
};
use oms_provider_xai::{
    EncodeOptions, InMemoryImagePayloadResolver, XaiApiDialect, XaiConfig, XaiError, XaiProvider,
    XaiRegion, encode_xai_request_with_options,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use serde_json::Value;
use tokio::sync::{Notify, mpsc};

const MIB: usize = 1024 * 1024;

type BodyChunk = Result<Vec<u8>, SdkError>;

/// Broker whose response never ends, or never starts when `response` is `None`.
struct StalledBroker {
    response: Option<(u16, &'static [u8])>,
    started: Notify,
    open_bodies: Mutex<Vec<mpsc::Sender<BodyChunk>>>,
}

#[async_trait]
impl HttpCredentialBroker for StalledBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("the reply must be streamed".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.started.notify_one();
        let Some((status, body)) = self.response else {
            return std::future::pending().await;
        };

        let (sender, chunks) = mpsc::channel(1);
        sender.try_send(Ok(body.to_vec())).unwrap();
        self.open_bodies.lock().unwrap().push(sender);
        Ok(HttpBrokerStreamResponse {
            status,
            headers: BTreeMap::new(),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

fn config(dialect: XaiApiDialect) -> XaiConfig {
    XaiConfig::new(
        XaiRegion::Default,
        "grok-4",
        ProviderAccountAffinity::new("account").unwrap(),
        SecretHandleId::new("xai-api-key").unwrap(),
    )
    .with_dialect(dialect)
}

/// Plan with one user message for each block, oldest first.
fn plan(blocks: impl IntoIterator<Item = ContentBlock>) -> ProviderRequestPlan {
    let messages = (1..)
        .zip(blocks)
        .map(|(entry_id, block)| CanonicalMessage {
            entry_id,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![block],
            created_at_unix_ms: 1,
            injection_receipts: Vec::new(),
        })
        .collect();
    ProviderRequestPlan {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::new(1),
        model: "grok-4".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

/// Encode one message for each image of `sizes`, oldest first. Returns which images are sent.
fn sent_images(dialect: XaiApiDialect, sizes: &[usize]) -> Vec<bool> {
    let mut resolver = InMemoryImagePayloadResolver::new();
    let blocks: Vec<ContentBlock> = (0u8..)
        .zip(sizes)
        .map(|(seed, size)| {
            let bytes = vec![seed; *size];
            let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
            resolver.insert(blob_ref.clone(), bytes);
            ContentBlock::ImageRef {
                blob_ref,
                media_type: "image/png".to_owned(),
            }
        })
        .collect();
    let options = EncodeOptions::new(1).with_image_resolver(&resolver);
    let encoded =
        encode_xai_request_with_options(&config(dialect), &plan(blocks), &options).unwrap();

    let messages = match dialect {
        XaiApiDialect::ChatCompletions => &encoded.body["messages"],
        XaiApiDialect::Responses => &encoded.body["input"],
    };
    messages.as_array().unwrap().iter().map(is_image).collect()
}

/// Whether `message` has an image. Otherwise it must have the placeholder text.
fn is_image(message: &Value) -> bool {
    let content = &message["content"];
    let part = &content[0];
    if part.get("image_url").is_some() {
        return true;
    }
    let placeholder = content.as_str().or_else(|| part["text"].as_str()).unwrap();
    assert!(placeholder.starts_with("[image_ref: image/png blob:"));
    false
}

#[tokio::test]
async fn a_closed_receiver_stops_a_running_request() {
    let first_frame =
        b"data: {\"id\":\"r1\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n";
    for response in [
        None,
        Some((503, b"{\"error\":".as_slice())),
        Some((200, first_frame.as_slice())),
    ] {
        let broker = Arc::new(StalledBroker {
            response,
            started: Notify::new(),
            open_bodies: Mutex::default(),
        });
        let provider = XaiProvider::new(
            config(XaiApiDialect::ChatCompletions),
            Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
        )
        .unwrap();

        let (events, receiver) = mpsc::channel(4);
        let request = plan([ContentBlock::Text {
            text: "hello".to_owned(),
        }]);
        let turn = tokio::time::timeout(
            Duration::from_secs(5),
            provider.stream_turn_typed(request, events),
        );
        let cancel = async {
            broker.started.notified().await;
            drop(receiver);
        };
        let (result, ()) = tokio::join!(turn, cancel);

        let error = result
            .expect("the turn must end when its receiver is dropped")
            .unwrap_err();
        assert_eq!(error, XaiError::StreamReceiverClosed);
    }
}

#[test]
fn a_request_has_only_the_newest_images_up_to_the_count_limit() {
    let mut expected = vec![false; 2];
    expected.extend([true; 100]);
    for dialect in [XaiApiDialect::ChatCompletions, XaiApiDialect::Responses] {
        assert_eq!(sent_images(dialect, &[64; 102]), expected);
    }
}

#[test]
fn an_image_that_does_not_fit_takes_nothing_from_older_images() {
    let sizes = [1024, 9 * MIB, 8 * MIB, 9 * MIB];
    assert_eq!(
        sent_images(XaiApiDialect::ChatCompletions, &sizes),
        [true, false, true, true]
    );
}

#[test]
fn error_codes_of_a_stream_keep_their_meaning() {
    let convert = |code: &str, message: &str| {
        SdkError::from(XaiError::ProviderError {
            code: Some(code.to_owned()),
            message: message.to_owned(),
        })
    };

    // A number that is no HTTP error status must not be reported as one.
    for code in ["0", "200", "1001"] {
        assert!(matches!(
            convert(code, "failed"),
            SdkError::ProviderRejected { status: 500, .. }
        ));
    }

    // Throttling is not a full context, also when the message is about a token limit.
    assert!(matches!(
        convert(
            "tokens_per_minute_limit_exceeded",
            "Request exceeds the token limit"
        ),
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            context_overflow: false,
            ..
        }
    ));
}
