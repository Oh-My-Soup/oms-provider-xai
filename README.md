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
