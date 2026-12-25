# oms-provider-xai

xAI Grok provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It supports the Chat Completions and Responses APIs, with streaming replies and tool calls.

## Use

```bash
oms-next module enable xai --apply
```

`grok` also works as the module name. Select it with `--provider xai`. The default model is `grok-4`.

| Variable | Purpose |
| --- | --- |
| `XAI_API_KEY` | API key (required) |
| `XAI_REGION` | Optional. `us-east-1` or `eu-west-1`. Any other value uses `https://api.x.ai` |
| `XAI_BASE_URL` | Optional. Custom endpoint, used instead of `XAI_REGION` |

Chat Completions is used by default. An endpoint ending in `/responses` switches to the Responses API.

## Behavior

- Replies are streamed as they arrive. `timeout_ms` limits the wait for each attempt without new data; timeouts and errors after a response has started are treated as unknown outcomes (RFC-0001 §2.2) and are not retried automatically.
- Before any response or assistant output delta is emitted, transient HTTP failures (`408`, `424`, `429`, `500`, `502`, `503`, `504`, `529`, honoring `Retry-After`), connections lost before a response starts, and benign empty completions are retried under `XaiConfig::retry_policy`, so a turn can wait for a minute or longer before failing.
- Canonical `ImageRef` blocks in user messages are resolved via `ImagePayloadResolver` into native `image_url` (Chat Completions) or `input_image` (Responses) blocks for PNG, JPEG, and WebP images. When no resolver is configured or the MIME type is unsupported, the block degrades to `[image_ref: ...]` placeholder text without a check of its address. With a resolver and a supported type, a missing, empty or too large image degrades to placeholder text, while digest mismatches and non-content-addressed refs fail closed.
- One request has at most 100 images, 20 MiB for each before base64 encoding and 33 MiB for all of them after it. The newest images are sent first, and the others degrade to placeholder text.
- `ModelRequestOptions` forwards supported sampling parameters (`temperature`, `top_p`, `max_tokens`/`max_output_tokens`, `top_k` on Responses, and up to 4 `stop` sequences on non-reasoning Chat Completions models) and maps `ServiceTier::Fast`/`UltraFast` to `"service_tier": "priority"`. Unsupported parameters return `XaiError::UnsupportedSampling` (`SdkError::InvalidArgument`).
- With a `/v1/responses` endpoint, later turns send only what the server does not have. If the server lost the previous response, the full history is sent once.
- A session can continue after a switch from a provider without call IDs. Its calls get an ID of the form `oms_call_<n>` in the request only.
- Memory is sent as user messages. Only system instructions have the system role.

## Permissions

- Network: `https://api.x.ai`, `https://us-east-1.api.x.ai`, `https://eu-west-1.api.x.ai`
- Secret: `xai-api-key`, for all three hosts above

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
