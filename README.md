# pi-claude-auth

A [Pi](https://github.com/earendil-works/pi) extension that uses your existing **Claude Code OAuth credentials** to authenticate with Anthropic — no separate API key or `/login` required.

It reads tokens from `~/.claude/.credentials.json` (Linux/Windows) or the macOS Keychain, injects them into every Anthropic request Pi makes, and handles the full token lifecycle (refresh, write-back).

Based on [opencode-claude-auth](https://github.com/griffinmartin/opencode-claude-auth), adapted for Pi's extension system.

## Prerequisites

- [Pi](https://github.com/earendil-works/pi) installed
- [Claude Code](https://claude.ai/code) installed and authenticated (`claude` CLI must have run at least once)

## Installation

### Option 1: Reference directly (recommended for development)

```sh
pi -e /path/to/pi-claude-auth
```

### Option 2: Add to your Pi config

In `.pi/config.json` (project-level) or `~/.pi/config.json` (global):

```json
{
  "extensions": ["/path/to/pi-claude-auth"]
}
```

## How it works

1. On startup, reads Claude Code OAuth tokens from:
   - **macOS**: system Keychain (`Claude Code-credentials` entries)
   - **Linux/Windows**: `~/.claude/.credentials.json`
2. Registers a custom `anthropic` provider override with Pi that uses those tokens
3. For every LLM request, injects the correct OAuth headers and billing payload that Anthropic's API expects for Claude Code clients
4. Automatically refreshes tokens before they expire (first tries direct OAuth refresh, falls back to running `claude -p . --model haiku`)
5. Writes refreshed tokens back to the Keychain / credentials file to stay in sync with the Claude CLI

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `CLAUDE_AUTH_DEBUG` | unset | Set to `1` to log debug info to `~/.pi/agent/claude-auth-debug.log`, or to a file path |
| `ANTHROPIC_BETA_FLAGS` | (built-in list) | Override the comma-separated list of Anthropic beta flags sent with each request |
| `ANTHROPIC_ENABLE_1M_CONTEXT` | `false` | Set to `true` to enable 1M token context (requires Claude Max subscription) |
| `ANTHROPIC_CLI_VERSION` | `2.1.112` | Override the Claude CLI version reported in billing headers |
| `PI_CLAUDE_AUTH_MAX_RETRY_MS` | `30000` | Max retry-after delay (ms) before surfacing rate-limit errors |

## Project structure

```
pi-claude-auth/
├── index.ts           # Pi extension entry point — registers the anthropic provider
├── src/
│   ├── betas.ts       # Beta flag management per model
│   ├── credentials.ts # Token caching, refresh logic
│   ├── keychain.ts    # macOS Keychain + credentials file reading/writing
│   ├── logger.ts      # Structured debug logging with secret redaction
│   ├── model-config.ts # Beta flags and model overrides config
│   └── signing.ts     # Billing header computation (SHA-256 based)
├── package.json
└── tsconfig.json
```

## Differences from opencode-claude-auth

| Feature | opencode-claude-auth | pi-claude-auth |
|---|---|---|
| Target | OpenCode (plugin system) | Pi (extension system) |
| Auth hook | `auth.loader` fetch override | `pi.registerProvider` + `streamSimple` |
| Body transforms | SSE stream post-processing | Anthropic SDK handles streaming natively |
| Tool name mangling | Manual (`mcp_` prefix + strip) | CC tool lookup table (matches Pi's built-in approach) |
| System prompt injection | Via OpenCode plugin hook | Injected in `buildSystemAndMessages` |
| Multi-account switching | Via `opencode auth login` | Not yet implemented (uses first account) |
