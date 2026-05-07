/**
 * pi-claude-auth
 *
 * A Pi extension that uses your existing Claude Code OAuth credentials
 * to authenticate with Anthropic — no separate API key or login needed.
 *
 * It reads tokens from ~/.claude/.credentials.json (Linux/Windows) or the
 * macOS Keychain, injects them into every Anthropic request Pi makes, and
 * handles the full token lifecycle (refresh, write-back).
 *
 * Usage:
 *   pi -e /path/to/pi-claude-auth
 *
 * Or add to your .pi/config.json:
 *   { "extensions": ["/path/to/pi-claude-auth"] }
 */

import Anthropic from "@anthropic-ai/sdk"
import type {
  ContentBlockParam,
  MessageCreateParamsStreaming,
} from "@anthropic-ai/sdk/resources/messages.js"
import {
  calculateCost,
  createAssistantMessageEventStream,
  type Api,
  type AssistantMessage,
  type AssistantMessageEventStream,
  type Context,
  type ImageContent,
  type Message,
  type Model,
  type OAuthCredentials,
  type OAuthLoginCallbacks,
  type SimpleStreamOptions,
  type StopReason,
  type TextContent,
  type ThinkingContent,
  type Tool,
  type ToolCall,
  type ToolResultMessage,
} from "@mariozechner/pi-ai"
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent"
import crypto from "node:crypto"
import { initLogger, log } from "./src/logger.js"
import { config, getModelOverride } from "./src/model-config.js"
import {
  addExcludedBeta,
  getExcludedBetas,
  getModelBetas,
  getNextBetaToExclude,
  isLongContextError,
  LONG_CONTEXT_BETAS,
} from "./src/betas.js"
import { buildBillingHeaderValue } from "./src/signing.js"
import {
  readAllClaudeAccounts,
  type ClaudeAccount,
} from "./src/keychain.js"
import {
  initAccounts,
  setActiveAccountSource,
  getCachedCredentials,
  refreshAccountsList,
  type ClaudeCredentials,
} from "./src/credentials.js"

// ============================================================================
// Constants
// ============================================================================

const SYSTEM_IDENTITY =
  "You are Claude Code, Anthropic's official CLI for Claude."

const BILLING_PREFIX = "x-anthropic-billing-header"

// Stable per-process session ID, mirroring Claude Code's X-Claude-Code-Session-Id
const SESSION_ID = crypto.randomUUID()

// Claude Code canonical tool names (case-sensitive)
const CLAUDE_CODE_TOOLS = [
  "Read", "Write", "Edit", "Bash", "Grep", "Glob",
  "AskUserQuestion", "EnterPlanMode", "ExitPlanMode", "KillShell",
  "NotebookEdit", "Skill", "Task", "TaskOutput", "TodoWrite",
  "WebFetch", "WebSearch",
]
const CC_TOOL_LOOKUP = new Map(CLAUDE_CODE_TOOLS.map((t) => [t.toLowerCase(), t]))

const toClaudeCodeName = (name: string): string =>
  CC_TOOL_LOOKUP.get(name.toLowerCase()) ?? name

const fromClaudeCodeName = (name: string, tools?: Tool[]): string => {
  if (tools && tools.length > 0) {
    const lower = name.toLowerCase()
    const match = tools.find((t) => t.name.toLowerCase() === lower)
    if (match) return match.name
  }
  return name
}

// ============================================================================
// Helper utilities
// ============================================================================

function getCliVersion(): string {
  return process.env.ANTHROPIC_CLI_VERSION ?? config.ccVersion
}

function getUserAgent(): string {
  return (
    process.env.ANTHROPIC_USER_AGENT ??
    `claude-cli/${getCliVersion()} (external, sdk-cli)`
  )
}

function sanitizeSurrogates(text: string): string {
  return text.replace(/[\uD800-\uDFFF]/g, "\uFFFD")
}

function mapStopReason(reason: string): StopReason {
  switch (reason) {
    case "end_turn":
    case "pause_turn":
    case "stop_sequence":
      return "stop"
    case "max_tokens":
      return "length"
    case "tool_use":
      return "toolUse"
    default:
      return "error"
  }
}

// Maximum retry delay before surfacing quota/usage-limit errors
const DEFAULT_MAX_RETRY_DELAY_MS = 30_000

function getMaxRetryDelayMs(): number {
  const env = process.env.PI_CLAUDE_AUTH_MAX_RETRY_MS
  if (env) {
    const parsed = parseInt(env, 10)
    if (!Number.isNaN(parsed) && parsed > 0) return parsed
  }
  return DEFAULT_MAX_RETRY_DELAY_MS
}

async function fetchWithRetry(
  input: string | URL,
  init?: RequestInit,
  retries = 3,
): Promise<Response> {
  for (let i = 0; i < retries; i++) {
    const res = await fetch(input, init)
    if ((res.status === 429 || res.status === 529) && i < retries - 1) {
      const retryAfter = res.headers.get("retry-after")
      const parsed = retryAfter ? parseInt(retryAfter, 10) : NaN
      const delay = Number.isNaN(parsed) ? (i + 1) * 2000 : parsed * 1000
      if (delay > getMaxRetryDelayMs()) {
        log("fetch_rate_limited_quota", {
          status: res.status,
          retryAfter: retryAfter ?? "none",
          delayMs: delay,
        })
        return res
      }
      log("fetch_rate_limited", {
        status: res.status,
        attempt: i + 1,
        retryAfter: retryAfter ?? "none",
        delayMs: delay,
      })
      await new Promise((r) => setTimeout(r, delay))
      continue
    }
    return res
  }
  return fetch(input, init)
}

// ============================================================================
// Message / content conversion (Pi types → Anthropic SDK types)
// ============================================================================

function convertContentBlocks(
  content: (TextContent | ImageContent)[],
): string | ContentBlockParam[] {
  const hasImages = content.some((c) => c.type === "image")
  if (!hasImages) {
    return sanitizeSurrogates(
      content.map((c) => (c as TextContent).text).join("\n"),
    )
  }

  const blocks: ContentBlockParam[] = content.map((block) => {
    if (block.type === "text") {
      return { type: "text" as const, text: sanitizeSurrogates(block.text) }
    }
    return {
      type: "image" as const,
      source: {
        type: "base64" as const,
        media_type: block.mimeType as
          | "image/jpeg"
          | "image/png"
          | "image/gif"
          | "image/webp",
        data: block.data,
      },
    }
  })

  if (!blocks.some((b) => b.type === "text")) {
    blocks.unshift({ type: "text" as const, text: "(see attached image)" })
  }

  return blocks
}

type AnthropicMessage = {
  role: "user" | "assistant"
  content: string | ContentBlockParam[]
}

function convertToAnthropicMessages(messages: Message[]): AnthropicMessage[] {
  const params: AnthropicMessage[] = []

  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]

    if (msg.role === "user") {
      if (typeof msg.content === "string") {
        if (msg.content.trim()) {
          params.push({ role: "user", content: sanitizeSurrogates(msg.content) })
        }
      } else {
        const blocks: ContentBlockParam[] = (msg.content as (TextContent | ImageContent)[]).map(
          (item) =>
            item.type === "text"
              ? { type: "text" as const, text: sanitizeSurrogates(item.text) }
              : {
                  type: "image" as const,
                  source: {
                    type: "base64" as const,
                    media_type: item.mimeType as
                      | "image/jpeg"
                      | "image/png"
                      | "image/gif"
                      | "image/webp",
                    data: item.data,
                  },
                },
        )
        if (blocks.length > 0) {
          params.push({ role: "user", content: blocks })
        }
      }
    } else if (msg.role === "assistant") {
      const blocks: ContentBlockParam[] = []
      for (const block of msg.content) {
        if (block.type === "text" && block.text.trim()) {
          blocks.push({ type: "text", text: sanitizeSurrogates(block.text) })
        } else if (block.type === "thinking" && block.thinking.trim()) {
          const thinkingBlock = block as ThinkingContent
          if (thinkingBlock.thinkingSignature) {
            blocks.push({
              type: "thinking" as unknown as "text",
              // eslint-disable-next-line @typescript-eslint/no-explicit-any
              ...(({ thinking: sanitizeSurrogates(thinkingBlock.thinking), signature: thinkingBlock.thinkingSignature }) as any),
            } as unknown as ContentBlockParam)
          } else {
            blocks.push({
              type: "text",
              text: sanitizeSurrogates(thinkingBlock.thinking),
            })
          }
        } else if (block.type === "toolCall") {
          const toolCallBlock = block as ToolCall
          blocks.push({
            type: "tool_use",
            id: toolCallBlock.id,
            name: toClaudeCodeName(toolCallBlock.name),
            input: toolCallBlock.arguments,
          })
        }
      }
      if (blocks.length > 0) {
        params.push({ role: "assistant", content: blocks })
      }
    } else if (msg.role === "toolResult") {
      const toolResults: ContentBlockParam[] = []
      const toolMsg = msg as ToolResultMessage
      toolResults.push({
        type: "tool_result",
        tool_use_id: toolMsg.toolCallId,
        content: convertContentBlocks(toolMsg.content),
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        is_error: toolMsg.isError as any,
      } as unknown as ContentBlockParam)

      // Batch consecutive toolResult messages into a single user turn
      let j = i + 1
      while (j < messages.length && messages[j].role === "toolResult") {
        const next = messages[j] as ToolResultMessage
        toolResults.push({
          type: "tool_result",
          tool_use_id: next.toolCallId,
          content: convertContentBlocks(next.content),
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          is_error: next.isError as any,
        } as unknown as ContentBlockParam)
        j++
      }
      i = j - 1
      params.push({ role: "user", content: toolResults })
    }
  }

  // Add cache_control to the last user message's last block
  if (params.length > 0) {
    const last = params[params.length - 1]
    if (last.role === "user" && Array.isArray(last.content)) {
      const lastBlock = last.content[last.content.length - 1] as unknown as Record<string, unknown>
      if (lastBlock) {
        lastBlock.cache_control = { type: "ephemeral" }
      }
    }
  }

  return params
}

function convertTools(tools: Tool[]): Anthropic.Messages.Tool[] {
  return tools.map((tool) => ({
    name: toClaudeCodeName(tool.name),
    description: tool.description,
    input_schema: {
      type: "object" as const,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      properties: (tool.parameters as any).properties ?? {},
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      required: (tool.parameters as any).required ?? [],
    },
  }))
}

// ============================================================================
// Billing / system prompt helpers
// ============================================================================

/**
 * Build the system array that Anthropic's OAuth validation expects:
 *   [0] billing header (no cache_control)
 *   [1] identity string (no cache_control)
 *   [2] user system prompt (with cache_control, moved to user msg if present)
 *
 * Non-identity system content is prepended to the first user message instead
 * of placed in system[], to avoid Anthropic's system-prompt billing check.
 */
function buildSystemAndMessages(
  systemPrompt: string | undefined,
  piMessages: Message[],
  modelId: string,
): {
  system: Anthropic.Messages.TextBlockParam[]
  messages: AnthropicMessage[]
} {
  const version = getCliVersion()
  const entrypoint = process.env.CLAUDE_CODE_ENTRYPOINT ?? "sdk-cli"

  // Build a simplified Message[] shape for the billing header computation
  const messagesForBilling = piMessages.map((m) => ({
    role: m.role,
    content:
      typeof m.content === "string"
        ? m.content
        : Array.isArray(m.content)
          ? (m.content as (TextContent | ImageContent)[]).map((b) => ({
              type: b.type,
              text: b.type === "text" ? b.text : undefined,
            }))
          : m.content,
  }))

  const billingHeader = buildBillingHeaderValue(
    messagesForBilling as Parameters<typeof buildBillingHeaderValue>[0],
    version,
    entrypoint,
  )

  const system: Anthropic.Messages.TextBlockParam[] = [
    { type: "text", text: billingHeader },
    { type: "text", text: SYSTEM_IDENTITY },
  ]

  let messages = convertToAnthropicMessages(piMessages)

  // Prepend non-identity system content to first user message
  if (systemPrompt && systemPrompt.trim().length > 0) {
    const firstUser = messages.find((m) => m.role === "user")
    if (firstUser) {
      const prefix = sanitizeSurrogates(systemPrompt.trim())
      if (typeof firstUser.content === "string") {
        firstUser.content = prefix + "\n\n" + firstUser.content
      } else if (Array.isArray(firstUser.content)) {
        firstUser.content.unshift({ type: "text", text: prefix })
      }
    }
  }

  return { system, messages }
}

// ============================================================================
// Core streaming function
// ============================================================================

function streamWithClaudeAuth(
  model: Model<Api>,
  context: Context,
  options?: SimpleStreamOptions,
): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream()

  ;(async () => {
    const output: AssistantMessage = {
      role: "assistant",
      content: [],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: Date.now(),
    }

    try {
      const creds = getCachedCredentials()
      if (!creds) {
        throw new Error(
          "Claude Code credentials are unavailable or expired. Run `claude` to re-authenticate.",
        )
      }

      const modelId = model.id
      const excluded = getExcludedBetas(modelId)
      const betas = getModelBetas(modelId, excluded)
      const override = getModelOverride(modelId)

      log("stream_start", {
        modelId,
        betas,
        accessToken: creds.accessToken,
        expiresAt: creds.expiresAt,
      })

      // Build Anthropic client with OAuth stealth headers
      const client = new Anthropic({
        apiKey: null as unknown as string,
        authToken: creds.accessToken,
        baseURL: "https://api.anthropic.com",
        dangerouslyAllowBrowser: true,
        defaultHeaders: {
          accept: "application/json",
          "anthropic-version": "2023-06-01",
          "anthropic-beta": betas.join(","),
          "anthropic-dangerous-direct-browser-access": "true",
          "x-app": "cli",
          "user-agent": getUserAgent(),
          "x-client-request-id": crypto.randomUUID(),
          "X-Claude-Code-Session-Id": SESSION_ID,
          "x-stainless-arch": process.arch === "arm64" ? "arm64" : process.arch,
          "x-stainless-lang": "js",
          "x-stainless-os":
            process.platform === "darwin" ? "MacOS" : process.platform,
          "x-stainless-package-version": "0.81.0",
          "x-stainless-retry-count": "0",
          "x-stainless-runtime": "node",
          "x-stainless-runtime-version": process.version,
          "x-stainless-timeout": "600",
        },
      })

      const { system, messages } = buildSystemAndMessages(
        context.systemPrompt,
        context.messages,
        modelId,
      )

      const params: MessageCreateParamsStreaming = {
        model: modelId,
        messages: messages as Anthropic.Messages.MessageParam[],
        system,
        max_tokens: options?.maxTokens ?? Math.floor(model.maxTokens / 3),
        stream: true,
      }

      if (context.tools && context.tools.length > 0) {
        params.tools = convertTools(context.tools)
      }

      // Extended thinking / effort
      if (options?.reasoning && model.reasoning) {
        // For newer models that support effort-based thinking
        if (!override?.disableEffort) {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          ;(params as any).thinking = { type: "enabled", effort: options.reasoning }
        } else {
          const defaultBudgets: Record<string, number> = {
            minimal: 1024,
            low: 4096,
            medium: 10240,
            high: 20480,
          }
          const budget =
            options.thinkingBudgets?.[
              options.reasoning as keyof typeof options.thinkingBudgets
            ] ?? defaultBudgets[options.reasoning] ?? 10240
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          ;(params as any).thinking = { type: "enabled", budget_tokens: budget }
        }
      }

      // Strip effort for models that don't support it
      if (override?.disableEffort) {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const p = params as any
        if (p.thinking && "effort" in p.thinking) {
          delete p.thinking.effort
          if (Object.keys(p.thinking as object).length === 0) {
            delete p.thinking
          }
        }
      }

      const anthropicStream = client.messages.stream(params, {
        signal: options?.signal ?? undefined,
      })

      stream.push({ type: "start", partial: output })

      type Block = (ThinkingContent | TextContent | (ToolCall & { partialJson: string })) & {
        index: number
      }
      const blocks = output.content as Block[]

      for await (const event of anthropicStream) {
        if (event.type === "message_start") {
          output.usage.input = event.message.usage.input_tokens ?? 0
          output.usage.output = event.message.usage.output_tokens ?? 0
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          output.usage.cacheRead = (event.message.usage as any).cache_read_input_tokens ?? 0
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          output.usage.cacheWrite = (event.message.usage as any).cache_creation_input_tokens ?? 0
          output.usage.totalTokens =
            output.usage.input +
            output.usage.output +
            output.usage.cacheRead +
            output.usage.cacheWrite
          calculateCost(model, output.usage)
        } else if (event.type === "content_block_start") {
          if (event.content_block.type === "text") {
            output.content.push({ type: "text", text: "", index: event.index } as unknown as Block)
            stream.push({
              type: "text_start",
              contentIndex: output.content.length - 1,
              partial: output,
            })
          } else if (event.content_block.type === "thinking") {
            output.content.push({
              type: "thinking",
              thinking: "",
              thinkingSignature: "",
              index: event.index,
            } as unknown as Block)
            stream.push({
              type: "thinking_start",
              contentIndex: output.content.length - 1,
              partial: output,
            })
          } else if (event.content_block.type === "tool_use") {
            output.content.push({
              type: "toolCall",
              id: event.content_block.id,
              name: fromClaudeCodeName(event.content_block.name, context.tools),
              arguments: {},
              partialJson: "",
              index: event.index,
            } as unknown as Block)
            stream.push({
              type: "toolcall_start",
              contentIndex: output.content.length - 1,
              partial: output,
            })
          }
        } else if (event.type === "content_block_delta") {
          const idx = blocks.findIndex((b) => b.index === event.index)
          const block = blocks[idx]
          if (!block) continue

          if (event.delta.type === "text_delta" && block.type === "text") {
            ;(block as TextContent).text += event.delta.text
            stream.push({
              type: "text_delta",
              contentIndex: idx,
              delta: event.delta.text,
              partial: output,
            })
          } else if (
            event.delta.type === "thinking_delta" &&
            block.type === "thinking"
          ) {
            ;(block as ThinkingContent).thinking += event.delta.thinking
            stream.push({
              type: "thinking_delta",
              contentIndex: idx,
              delta: event.delta.thinking,
              partial: output,
            })
          } else if (
            event.delta.type === "input_json_delta" &&
            block.type === "toolCall"
          ) {
            const toolBlock = block as ToolCall & { partialJson: string; index: number }
            toolBlock.partialJson += event.delta.partial_json
            try {
              toolBlock.arguments = JSON.parse(toolBlock.partialJson)
            } catch {
              // partial JSON — keep accumulating
            }
            stream.push({
              type: "toolcall_delta",
              contentIndex: idx,
              delta: event.delta.partial_json,
              partial: output,
            })
          } else if (
            event.delta.type === "signature_delta" &&
            block.type === "thinking"
          ) {
            const thinkBlock = block as ThinkingContent & { index: number }
            thinkBlock.thinkingSignature =
              // eslint-disable-next-line @typescript-eslint/no-explicit-any
              (thinkBlock.thinkingSignature ?? "") + (event.delta as any).signature
          }
        } else if (event.type === "content_block_stop") {
          const idx = blocks.findIndex((b) => b.index === event.index)
          const block = blocks[idx]
          if (!block) continue

          delete (block as unknown as Record<string, unknown>).index

          if (block.type === "text") {
            stream.push({
              type: "text_end",
              contentIndex: idx,
              content: (block as TextContent).text,
              partial: output,
            })
          } else if (block.type === "thinking") {
            stream.push({
              type: "thinking_end",
              contentIndex: idx,
              content: (block as ThinkingContent).thinking,
              partial: output,
            })
          } else if (block.type === "toolCall") {
            const toolBlock = block as ToolCall & { partialJson: string }
            try {
              toolBlock.arguments = JSON.parse(toolBlock.partialJson)
            } catch {
              // use whatever we have
            }
            delete (toolBlock as unknown as Record<string, unknown>).partialJson
            stream.push({
              type: "toolcall_end",
              contentIndex: idx,
              toolCall: toolBlock,
              partial: output,
            })
          }
        } else if (event.type === "message_delta") {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          const delta = event.delta as any
          if (delta.stop_reason) {
            output.stopReason = mapStopReason(delta.stop_reason)
          }
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          const usage = event.usage as any
          output.usage.input = usage.input_tokens ?? output.usage.input
          output.usage.output = usage.output_tokens ?? output.usage.output
          output.usage.cacheRead =
            usage.cache_read_input_tokens ?? output.usage.cacheRead
          output.usage.cacheWrite =
            usage.cache_creation_input_tokens ?? output.usage.cacheWrite
          output.usage.totalTokens =
            output.usage.input +
            output.usage.output +
            output.usage.cacheRead +
            output.usage.cacheWrite
          calculateCost(model, output.usage)
        }
      }

      if (options?.signal?.aborted) {
        throw new Error("Request was aborted")
      }

      stream.push({
        type: "done",
        reason: output.stopReason as "stop" | "length" | "toolUse",
        message: output,
      })
      stream.end()

      log("stream_done", {
        modelId,
        stopReason: output.stopReason,
        inputTokens: output.usage.input,
        outputTokens: output.usage.output,
      })
    } catch (error) {
      // Clean up index fields
      for (const block of output.content) {
        delete (block as unknown as Record<string, unknown>).index
      }

      output.stopReason = options?.signal?.aborted ? "aborted" : "error"
      output.errorMessage =
        error instanceof Error ? error.message : JSON.stringify(error)

      log("stream_error", {
        error: output.errorMessage,
        aborted: options?.signal?.aborted ?? false,
      })

      stream.push({ type: "error", reason: output.stopReason, error: output })
      stream.end()
    }
  })()

  return stream
}

// ============================================================================
// Extension entry point
// ============================================================================

export default function piClaudeAuth(pi: ExtensionAPI): void {
  initLogger()

  // Read Claude Code credentials at startup
  let accounts: ClaudeAccount[] = []
  try {
    accounts = readAllClaudeAccounts()
  } catch (err) {
    const error = err instanceof Error ? err.message : String(err)
    log("init_error", { error })
    console.warn(
      "[pi-claude-auth] Failed to read Claude Code credentials:",
      error,
    )
    return
  }

  if (accounts.length === 0) {
    console.warn(
      "[pi-claude-auth] No Claude Code credentials found.\n" +
        "  Run `claude` to authenticate, then restart pi.",
    )
    return
  }

  initAccounts(accounts)
  setActiveAccountSource(accounts[0].source)

  log("init", {
    accountCount: accounts.length,
    sources: accounts.map((a) => a.source),
    activeSource: accounts[0].source,
  })

  // Verify credentials are accessible
  const initialCreds = getCachedCredentials()
  if (!initialCreds) {
    console.warn(
      "[pi-claude-auth] Claude credentials are expired and could not be refreshed.\n" +
        "  Run `claude` to re-authenticate.",
    )
    return
  }

  console.log(
    `[pi-claude-auth] Loaded ${accounts[0].label} credentials (expires ${new Date(initialCreds.expiresAt).toLocaleString()})`,
  )

  // Register the anthropic provider override with our OAuth streaming implementation.
  //
  // Key requirements for Pi's model-registry to show models without a login prompt:
  //   1. apiKey must be a non-empty string — Pi's storeProviderRequestConfig skips
  //      empty/falsy values, and hasConfiguredAuth() only returns true when the stored
  //      apiKey is !== undefined.  We use a sentinel value; the actual token is injected
  //      at request time inside streamSimple via getCachedCredentials().
  //   2. models must be non-empty — Pi replaces the built-in anthropic model list
  //      with whatever we provide here, and only those models will use our streamSimple.
  //   3. api must be set to "anthropic-messages" — required when streamSimple is provided.
  //   4. baseUrl must be set when models are provided.
  pi.registerProvider("anthropic", {
    baseUrl: "https://api.anthropic.com",
    // Sentinel value — the actual OAuth token is injected inside streamSimple.
    // Must be non-empty so Pi's hasConfiguredAuth() passes without requiring a login.
    apiKey: "claude-code-oauth",
    api: "anthropic-messages",

    // Full model list — mirrors Pi's built-in anthropic models so the /model picker
    // shows all Claude models. When models is provided, Pi replaces the built-in list,
    // which is what wires up our streamSimple to every model.
    models: [
      {
        id: "claude-opus-4-7",
        name: "Claude Opus 4.7",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 5, output: 25, cacheRead: 0.5, cacheWrite: 6.25 },
        contextWindow: 1000000,
        maxTokens: 128000,
      },
      {
        id: "claude-opus-4-6",
        name: "Claude Opus 4.6",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 5, output: 25, cacheRead: 0.5, cacheWrite: 6.25 },
        contextWindow: 1000000,
        maxTokens: 128000,
      },
      {
        id: "claude-opus-4-5",
        name: "Claude Opus 4.5 (latest)",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 5, output: 25, cacheRead: 0.5, cacheWrite: 6.25 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-opus-4-5-20251101",
        name: "Claude Opus 4.5",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 5, output: 25, cacheRead: 0.5, cacheWrite: 6.25 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-opus-4-1",
        name: "Claude Opus 4.1 (latest)",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
        contextWindow: 200000,
        maxTokens: 32000,
      },
      {
        id: "claude-opus-4-1-20250805",
        name: "Claude Opus 4.1",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
        contextWindow: 200000,
        maxTokens: 32000,
      },
      {
        id: "claude-opus-4-0",
        name: "Claude Opus 4 (latest)",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
        contextWindow: 200000,
        maxTokens: 32000,
      },
      {
        id: "claude-opus-4-20250514",
        name: "Claude Opus 4",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
        contextWindow: 200000,
        maxTokens: 32000,
      },
      {
        id: "claude-sonnet-4-6",
        name: "Claude Sonnet 4.6",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
        contextWindow: 1000000,
        maxTokens: 64000,
      },
      {
        id: "claude-sonnet-4-5",
        name: "Claude Sonnet 4.5 (latest)",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-sonnet-4-5-20250929",
        name: "Claude Sonnet 4.5",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-sonnet-4-0",
        name: "Claude Sonnet 4 (latest)",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-sonnet-4-20250514",
        name: "Claude Sonnet 4",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-haiku-4-5",
        name: "Claude Haiku 4.5 (latest)",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 1, output: 5, cacheRead: 0.1, cacheWrite: 1.25 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-haiku-4-5-20251001",
        name: "Claude Haiku 4.5",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 1, output: 5, cacheRead: 0.1, cacheWrite: 1.25 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-3-7-sonnet-20250219",
        name: "Claude Sonnet 3.7",
        reasoning: true,
        input: ["text", "image"],
        cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
        contextWindow: 200000,
        maxTokens: 64000,
      },
      {
        id: "claude-3-5-sonnet-20241022",
        name: "Claude Sonnet 3.5 v2",
        reasoning: false,
        input: ["text", "image"],
        cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
        contextWindow: 200000,
        maxTokens: 8192,
      },
      {
        id: "claude-3-5-sonnet-20240620",
        name: "Claude Sonnet 3.5",
        reasoning: false,
        input: ["text", "image"],
        cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
        contextWindow: 200000,
        maxTokens: 8192,
      },
      {
        id: "claude-3-5-haiku-20241022",
        name: "Claude Haiku 3.5",
        reasoning: false,
        input: ["text", "image"],
        cost: { input: 0.8, output: 4, cacheRead: 0.08, cacheWrite: 1 },
        contextWindow: 200000,
        maxTokens: 8192,
      },
      {
        id: "claude-3-5-haiku-latest",
        name: "Claude Haiku 3.5 (latest)",
        reasoning: false,
        input: ["text", "image"],
        cost: { input: 0.8, output: 4, cacheRead: 0.08, cacheWrite: 1 },
        contextWindow: 200000,
        maxTokens: 8192,
      },
      {
        id: "claude-3-opus-20240229",
        name: "Claude Opus 3",
        reasoning: false,
        input: ["text", "image"],
        cost: { input: 15, output: 75, cacheRead: 1.5, cacheWrite: 18.75 },
        contextWindow: 200000,
        maxTokens: 4096,
      },
      {
        id: "claude-3-haiku-20240307",
        name: "Claude Haiku 3",
        reasoning: false,
        input: ["text", "image"],
        cost: { input: 0.25, output: 1.25, cacheRead: 0.03, cacheWrite: 0.3 },
        contextWindow: 200000,
        maxTokens: 4096,
      },
    ],

    streamSimple: streamWithClaudeAuth,
  })
}
