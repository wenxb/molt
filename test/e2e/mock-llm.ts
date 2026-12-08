import type { Server } from "bun";

export type MockProtocol =
  | "openai-completions"
  | "openai-responses"
  | "anthropic-messages";

export interface RecordedRequest {
  seq: number;
  timestamp: number;
  protocol: MockProtocol;
  method: string;
  path: string;
  headers: Record<string, string>;
  body: Record<string, unknown>;
  rawBody: string;
}

export interface MockToolCallSpec {
  id?: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface MockUsageSpec {
  /** Total prompt tokens (= uncached + cached + cacheWrite). */
  promptTokens?: number;
  /** Explicit uncached input tokens for Anthropic (optional; derived if omitted). */
  uncachedInputTokens?: number;
  /** Prompt cache read tokens (OpenAI cached_tokens / Anthropic cache_read_input_tokens). */
  cachedTokens?: number;
  /** Prompt cache creation tokens (Anthropic cache_creation_input_tokens). */
  cacheWriteTokens?: number;
  /** Completion / output tokens (default 40). */
  outputTokens?: number;
}

export interface MockResponseSpec {
  /** HTTP status code (default 200). Use 400 / 500 for error injection. */
  status?: number;
  /** JSON error body when status >= 400. */
  errorBody?: Record<string, unknown>;
  /** Optional raw error text when status >= 400 and errorBody is omitted. */
  errorMessage?: string;
  /** Optional custom HTTP response headers. */
  responseHeaders?: Record<string, string>;
  /** Assistant text response. */
  text?: string;
  /** Optional reasoning_content delta (OpenAI completions reasoning models, e.g. DeepSeek). */
  reasoningContent?: string;
  /** Tool calls to emit in this assistant turn (single or parallel). */
  toolCalls?: MockToolCallSpec[];
  /** Custom token usage to report on the wire. */
  usage?: MockUsageSpec;
  /** Optional delay before responding (ms). */
  delayMs?: number;
}

export type DynamicMockHandler = (
  req: RecordedRequest
) => MockResponseSpec | Promise<MockResponseSpec>;

function isInferenceRequest(method: string, pathname: string): boolean {
  if (method.toUpperCase() !== "POST") return false;
  return (
    pathname.endsWith("/chat/completions") ||
    pathname.endsWith("/responses") ||
    pathname.endsWith("/messages")
  );
}

function detectProtocol(pathname: string): MockProtocol {
  if (pathname.includes("/anthropic") || pathname.endsWith("/messages")) {
    return "anthropic-messages";
  }
  if (pathname.includes("/responses") || pathname.endsWith("/responses")) {
    return "openai-responses";
  }
  return "openai-completions";
}

function estimateTokensFromRawBody(rawBody: string): number {
  return Math.max(200, Math.ceil(rawBody.length / 4));
}

function resolveUsage(spec: MockUsageSpec | undefined, rawBody: string): {
  promptTokens: number;
  uncachedInputTokens: number;
  cachedTokens: number;
  cacheWriteTokens: number;
  outputTokens: number;
} {
  const outputTokens = spec?.outputTokens ?? 40;
  const cachedTokens = Math.max(0, spec?.cachedTokens ?? 0);
  const cacheWriteTokens = Math.max(0, spec?.cacheWriteTokens ?? 0);
  const promptTokens =
    spec?.promptTokens !== undefined
      ? Math.max(0, spec.promptTokens)
      : spec?.uncachedInputTokens !== undefined
        ? spec.uncachedInputTokens + cachedTokens + cacheWriteTokens
        : Math.max(estimateTokensFromRawBody(rawBody), cachedTokens + cacheWriteTokens + 50);
  const uncachedInputTokens =
    spec?.uncachedInputTokens !== undefined
      ? Math.max(0, spec.uncachedInputTokens)
      : Math.max(0, promptTokens - cachedTokens - cacheWriteTokens);
  return {
    promptTokens,
    uncachedInputTokens,
    cachedTokens,
    cacheWriteTokens,
    outputTokens,
  };
}

function buildOpenAICompletionsSSE(
  req: RecordedRequest,
  spec: MockResponseSpec,
  callSeq: number
): string {
  const id = `chatcmpl_mock_${callSeq}`;
  const model = typeof req.body.model === "string" ? req.body.model : "mock-gpt";
  const created = Math.floor(Date.now() / 1000);
  const usage = resolveUsage(spec.usage, req.rawBody);
  const chunks: string[] = [];

  const pushChunk = (obj: Record<string, unknown>) => {
    chunks.push(`data: ${JSON.stringify(obj)}\n\n`);
  };

  let sentRole = false;
  if (spec.reasoningContent !== undefined && spec.reasoningContent.length > 0) {
    pushChunk({
      id,
      object: "chat.completion.chunk",
      created,
      model,
      choices: [
        {
          index: 0,
          delta: {
            ...(sentRole ? {} : { role: "assistant" }),
            reasoning_content: spec.reasoningContent,
          },
          finish_reason: null,
        },
      ],
    });
    sentRole = true;
  }
  if (spec.text !== undefined && spec.text.length > 0) {
    pushChunk({
      id,
      object: "chat.completion.chunk",
      created,
      model,
      choices: [
        {
          index: 0,
          delta: {
            ...(sentRole ? {} : { role: "assistant" }),
            content: spec.text,
          },
          finish_reason: null,
        },
      ],
    });
    sentRole = true;
  }

  const toolCalls = spec.toolCalls ?? [];
  for (let i = 0; i < toolCalls.length; i++) {
    const tc = toolCalls[i]!;
    const tcId = tc.id ?? `call_mock_${callSeq}_${i}`;
    const argsJson = JSON.stringify(tc.arguments);
    pushChunk({
      id,
      object: "chat.completion.chunk",
      created,
      model,
      choices: [
        {
          index: 0,
          delta: {
            ...(sentRole ? {} : { role: "assistant" }),
            tool_calls: [
              {
                index: i,
                id: tcId,
                type: "function",
                function: {
                  name: tc.name,
                  arguments: argsJson,
                },
              },
            ],
          },
          finish_reason: null,
        },
      ],
    });
    sentRole = true;
  }

  if (!sentRole) {
    pushChunk({
      id,
      object: "chat.completion.chunk",
      created,
      model,
      choices: [
        {
          index: 0,
          delta: { role: "assistant", content: "OK." },
          finish_reason: null,
        },
      ],
    });
  }

  const finishReason = toolCalls.length > 0 ? "tool_calls" : "stop";
  pushChunk({
    id,
    object: "chat.completion.chunk",
    created,
    model,
    choices: [
      {
        index: 0,
        delta: {},
        finish_reason: finishReason,
      },
    ],
  });

  pushChunk({
    id,
    object: "chat.completion.chunk",
    created,
    model,
    choices: [],
    usage: {
      prompt_tokens: usage.promptTokens,
      completion_tokens: usage.outputTokens,
      total_tokens: usage.promptTokens + usage.outputTokens,
      prompt_tokens_details: {
        cached_tokens: usage.cachedTokens,
      },
    },
  });

  chunks.push("data: [DONE]\n\n");
  return chunks.join("");
}

function buildOpenAIResponsesSSE(
  req: RecordedRequest,
  spec: MockResponseSpec,
  callSeq: number
): string {
  const respId = `resp_mock_${callSeq}`;
  const model = typeof req.body.model === "string" ? req.body.model : "mock-gpt-responses";
  const usage = resolveUsage(spec.usage, req.rawBody);
  const chunks: string[] = [];
  let seqNum = 0;

  const pushEvent = (eventType: string, payload: Record<string, unknown>) => {
    const full = { type: eventType, sequence_number: seqNum++, ...payload };
    chunks.push(`event: ${eventType}\ndata: ${JSON.stringify(full)}\n\n`);
  };

  pushEvent("response.created", {
    response: {
      id: respId,
      object: "response",
      status: "in_progress",
      model,
      output: [],
    },
  });

  const outputItems: Record<string, unknown>[] = [];
  let outputIndex = 0;
  const toolCalls = spec.toolCalls ?? [];
  const textToSend =
    spec.text !== undefined
      ? spec.text
      : toolCalls.length === 0
        ? "OK."
        : undefined;

  if (textToSend !== undefined && textToSend.length > 0) {
    const msgId = `msg_mock_${callSeq}_${outputIndex}`;
    const itemInProgress = {
      id: msgId,
      type: "message",
      role: "assistant",
      status: "in_progress",
      content: [],
    };
    pushEvent("response.output_item.added", {
      output_index: outputIndex,
      item: itemInProgress,
    });
    pushEvent("response.content_part.added", {
      output_index: outputIndex,
      item_id: msgId,
      content_index: 0,
      part: { type: "output_text", text: "" },
    });
    pushEvent("response.output_text.delta", {
      output_index: outputIndex,
      item_id: msgId,
      content_index: 0,
      delta: textToSend,
    });
    pushEvent("response.output_text.done", {
      output_index: outputIndex,
      item_id: msgId,
      content_index: 0,
      text: textToSend,
    });
    const itemDone = {
      id: msgId,
      type: "message",
      role: "assistant",
      status: "completed",
      content: [{ type: "output_text", text: textToSend }],
    };
    pushEvent("response.output_item.done", {
      output_index: outputIndex,
      item: itemDone,
    });
    outputItems.push(itemDone);
    outputIndex++;
  }

  for (let i = 0; i < toolCalls.length; i++) {
    const tc = toolCalls[i]!;
    const callId = tc.id ?? `call_resp_${callSeq}_${i}`;
    const itemId = `fc_mock_${callSeq}_${i}`;
    const argsJson = JSON.stringify(tc.arguments);

    pushEvent("response.output_item.added", {
      output_index: outputIndex,
      item: {
        id: itemId,
        type: "function_call",
        call_id: callId,
        name: tc.name,
        arguments: "",
        status: "in_progress",
      },
    });
    pushEvent("response.function_call_arguments.delta", {
      output_index: outputIndex,
      item_id: itemId,
      delta: argsJson,
    });
    pushEvent("response.function_call_arguments.done", {
      output_index: outputIndex,
      item_id: itemId,
      arguments: argsJson,
    });
    const fcDone = {
      id: itemId,
      type: "function_call",
      call_id: callId,
      name: tc.name,
      arguments: argsJson,
      status: "completed",
    };
    pushEvent("response.output_item.done", {
      output_index: outputIndex,
      item: fcDone,
    });
    outputItems.push(fcDone);
    outputIndex++;
  }

  pushEvent("response.completed", {
    response: {
      id: respId,
      object: "response",
      status: "completed",
      model,
      output: outputItems,
      usage: {
        input_tokens: usage.promptTokens,
        output_tokens: usage.outputTokens,
        total_tokens: usage.promptTokens + usage.outputTokens,
        input_tokens_details: {
          cached_tokens: usage.cachedTokens,
        },
        output_tokens_details: {
          reasoning_tokens: 0,
        },
      },
    },
  });

  return chunks.join("");
}

function buildAnthropicMessagesSSE(
  req: RecordedRequest,
  spec: MockResponseSpec,
  callSeq: number
): string {
  const msgId = `msg_anth_mock_${callSeq}`;
  const model = typeof req.body.model === "string" ? req.body.model : "mock-claude";
  const usage = resolveUsage(spec.usage, req.rawBody);
  const chunks: string[] = [];

  const pushEvent = (eventType: string, payload: Record<string, unknown>) => {
    chunks.push(`event: ${eventType}\ndata: ${JSON.stringify({ type: eventType, ...payload })}\n\n`);
  };

  pushEvent("message_start", {
    message: {
      id: msgId,
      type: "message",
      role: "assistant",
      model,
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: {
        input_tokens: usage.uncachedInputTokens,
        cache_creation_input_tokens: usage.cacheWriteTokens,
        cache_read_input_tokens: usage.cachedTokens,
        output_tokens: 1,
      },
    },
  });

  const toolCalls = spec.toolCalls ?? [];
  let blockIndex = 0;
  const textToSend =
    spec.text !== undefined
      ? spec.text
      : toolCalls.length === 0
        ? "OK."
        : undefined;

  if (textToSend !== undefined && textToSend.length > 0) {
    pushEvent("content_block_start", {
      index: blockIndex,
      content_block: { type: "text", text: "" },
    });
    pushEvent("content_block_delta", {
      index: blockIndex,
      delta: { type: "text_delta", text: textToSend },
    });
    pushEvent("content_block_stop", { index: blockIndex });
    blockIndex++;
  }

  for (let i = 0; i < toolCalls.length; i++) {
    const tc = toolCalls[i]!;
    const tcId = tc.id ?? `toolu_mock_${callSeq}_${i}`;
    const argsJson = JSON.stringify(tc.arguments);
    pushEvent("content_block_start", {
      index: blockIndex,
      content_block: {
        type: "tool_use",
        id: tcId,
        name: tc.name,
        input: {},
      },
    });
    pushEvent("content_block_delta", {
      index: blockIndex,
      delta: { type: "input_json_delta", partial_json: argsJson },
    });
    pushEvent("content_block_stop", { index: blockIndex });
    blockIndex++;
  }

  pushEvent("message_delta", {
    delta: {
      stop_reason: toolCalls.length > 0 ? "tool_use" : "end_turn",
      stop_sequence: null,
    },
    usage: {
      output_tokens: usage.outputTokens,
    },
  });

  pushEvent("message_stop", {});
  return chunks.join("");
}

export class MockLLMServer {
  private server: Server<unknown> | null = null;
  private queue: MockResponseSpec[] = [];
  private dynamicHandler: DynamicMockHandler | null = null;
  private reqSeq = 0;
  public readonly requests: RecordedRequest[] = [];

  public get port(): number {
    if (!this.server || typeof this.server.port !== "number") {
      throw new Error("MockLLMServer is not started");
    }
    return this.server.port;
  }

  public get baseUrl(): string {
    return `http://127.0.0.1:${this.port}`;
  }

  public start(): void {
    if (this.server) return;
    this.server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch: async (request: Request) => {
        const url = new URL(request.url);
        if (!isInferenceRequest(request.method, url.pathname)) {
          return new Response(JSON.stringify({ error: "not_found" }), {
            status: 404,
            headers: { "content-type": "application/json" },
          });
        }
        const rawBody = await request.text();
        let body: Record<string, unknown> = {};
        if (rawBody.trim().length > 0) {
          try {
            const parsed: unknown = JSON.parse(rawBody);
            if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
              body = parsed as Record<string, unknown>;
            }
          } catch {
            body = { _raw: rawBody };
          }
        }

        const headers: Record<string, string> = {};
        request.headers.forEach((v, k) => {
          headers[k.toLowerCase()] = v;
        });

        // Answer omp's localhost reasoning capability probe ("What is 17 times 23?")
        // transparently without consuming test queue items or polluting `this.requests`.
        if (
          Array.isArray(body.messages) &&
          body.messages.length === 1 &&
          typeof (body.messages[0] as Record<string, unknown>)?.content === "string" &&
          String((body.messages[0] as Record<string, unknown>).content).includes(
            "17 times 23"
          )
        ) {
          const probeSse = buildOpenAICompletionsSSE(
            {
              seq: 0,
              timestamp: Date.now(),
              protocol: "openai-completions",
              method: request.method,
              path: url.pathname,
              headers,
              body,
              rawBody,
            },
            { text: "391", usage: { promptTokens: 16, cachedTokens: 0, outputTokens: 2 } },
            0
          );
          return new Response(probeSse, {
            status: 200,
            headers: {
              "content-type": "text/event-stream; charset=utf-8",
              "cache-control": "no-cache",
              connection: "keep-alive",
            },
          });
        }

        const seq = ++this.reqSeq;
        const protocol = detectProtocol(url.pathname);
        const recorded: RecordedRequest = {
          seq,
          timestamp: Date.now(),
          protocol,
          method: request.method,
          path: url.pathname,
          headers,
          body,
          rawBody,
        };
        this.requests.push(recorded);

        let spec: MockResponseSpec;
        if (this.queue.length > 0) {
          spec = this.queue.shift()!;
        } else if (this.dynamicHandler) {
          spec = await this.dynamicHandler(recorded);
        } else {
          spec = { text: `Mock default reply #${seq}` };
        }

        if (spec.delayMs && spec.delayMs > 0) {
          await Bun.sleep(spec.delayMs);
        }

        const status = spec.status ?? 200;
        if (status >= 400) {
          const errorPayload =
            spec.errorBody ??
            (protocol === "anthropic-messages"
              ? {
                  type: "error",
                  error: {
                    type: status === 400 ? "invalid_request_error" : "api_error",
                    message: spec.errorMessage ?? `Mock HTTP ${status} error`,
                  },
                }
              : {
                  error: {
                    type: status === 400 ? "invalid_request_error" : "server_error",
                    code: status === 400 ? "context_length_exceeded" : "internal_error",
                    message: spec.errorMessage ?? `Mock HTTP ${status} error`,
                  },
                });
          return new Response(JSON.stringify(errorPayload), {
            status,
            headers: {
              "content-type": "application/json",
              "x-should-retry": "false",
              ...(spec.responseHeaders ?? {}),
            },
          });
        }

        let sse: string;
        if (protocol === "anthropic-messages") {
          sse = buildAnthropicMessagesSSE(recorded, spec, seq);
        } else if (protocol === "openai-responses") {
          sse = buildOpenAIResponsesSSE(recorded, spec, seq);
        } else {
          sse = buildOpenAICompletionsSSE(recorded, spec, seq);
        }

        return new Response(sse, {
          status: 200,
          headers: {
            "content-type": "text/event-stream; charset=utf-8",
            "cache-control": "no-cache",
            connection: "keep-alive",
          },
        });
      },
    });
  }

  public enqueue(...specs: MockResponseSpec[]): void {
    this.queue.push(...specs);
  }

  public setHandler(handler: DynamicMockHandler | null): void {
    this.dynamicHandler = handler;
  }

  public clearQueue(): void {
    this.queue.length = 0;
  }

  public clearRequests(): void {
    this.requests.length = 0;
    this.reqSeq = 0;
  }

  public reset(): void {
    this.clearQueue();
    this.clearRequests();
    this.dynamicHandler = null;
  }

  public stop(): void {
    if (this.server) {
      this.server.stop(true);
      this.server = null;
    }
  }
}

// ============================================================================
// Deterministic Byte-Level Prompt Cache LCP & Wire Inspection Utilities
// ============================================================================

export function stripCacheControl<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((item) => stripCacheControl(item)) as unknown as T;
  }
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      if (k === "cache_control") continue;
      out[k] = stripCacheControl(v);
    }
    return out as T;
  }
  return value;
}

export function extractWireMessages(req: RecordedRequest): unknown[] {
  if (req.protocol === "openai-responses") {
    const input = req.body.input;
    return Array.isArray(input) ? input : [];
  }
  const msgs = req.body.messages;
  return Array.isArray(msgs) ? msgs : [];
}

export function extractWireSystem(req: RecordedRequest): unknown {
  if (req.protocol === "anthropic-messages") {
    return req.body.system;
  }
  if (req.protocol === "openai-responses") {
    return req.body.instructions;
  }
  const msgs = extractWireMessages(req);
  return msgs.filter((m) => {
    const role = (m as Record<string, unknown> | undefined)?.role;
    return role === "system" || role === "developer";
  });
}

export function extractWireSystemText(req: RecordedRequest): string {
  const sys = extractWireSystem(req);
  if (typeof sys === "string") return sys;
  if (Array.isArray(sys)) {
    return sys.map((item) => extractMessageText(item)).join("\n");
  }
  return "";
}

export function extractMessageText(msg: unknown): string {
  if (typeof msg === "string") return msg;
  if (!msg || typeof msg !== "object") return "";
  const rec = msg as Record<string, unknown>;
  if (typeof rec.text === "string") return rec.text;
  if (typeof rec.output === "string") return rec.output;
  if (typeof rec.content === "string") return rec.content;
  if (Array.isArray(rec.content)) {
    return rec.content
      .map((part) => {
        if (typeof part === "string") return part;
        if (part && typeof part === "object") {
          const p = part as Record<string, unknown>;
          if (typeof p.text === "string") return p.text;
          if (typeof p.content === "string") return p.content;
          if (Array.isArray(p.content)) {
            return p.content
              .map((sub) =>
                sub && typeof sub === "object" && typeof (sub as Record<string, unknown>).text === "string"
                  ? String((sub as Record<string, unknown>).text)
                  : ""
              )
              .join("");
          }
        }
        return "";
      })
      .join("");
  }
  return "";
}

export function serializeNormalizedMessage(
  msg: unknown,
  protocol: MockProtocol
): string {
  const normalized = protocol === "anthropic-messages" ? stripCacheControl(msg) : msg;
  return JSON.stringify(normalized);
}

export function computeMessageLcpCount(
  prevReq: RecordedRequest,
  nextReq: RecordedRequest
): number {
  const prevMsgs = extractWireMessages(prevReq);
  const nextMsgs = extractWireMessages(nextReq);
  const limit = Math.min(prevMsgs.length, nextMsgs.length);
  let lcp = 0;
  for (let i = 0; i < limit; i++) {
    const a = serializeNormalizedMessage(prevMsgs[i], prevReq.protocol);
    const b = serializeNormalizedMessage(nextMsgs[i], nextReq.protocol);
    if (a !== b) break;
    lcp++;
  }
  return lcp;
}

export function assertPrefixByteIdentical(
  prevReq: RecordedRequest,
  nextReq: RecordedRequest,
  prefixCount: number,
  options?: {
    checkSystem?: boolean;
    checkTools?: boolean;
    checkPromptCacheKey?: boolean;
    label?: string;
  }
): void {
  const label = options?.label ?? `req#${prevReq.seq}->req#${nextReq.seq}`;
  if (prevReq.protocol !== nextReq.protocol) {
    throw new Error(
      `[${label}] Protocol mismatch: ${prevReq.protocol} vs ${nextReq.protocol}`
    );
  }

  if (options?.checkSystem !== false) {
    const prevSys = JSON.stringify(
      prevReq.protocol === "anthropic-messages"
        ? stripCacheControl(extractWireSystem(prevReq))
        : extractWireSystem(prevReq)
    );
    const nextSys = JSON.stringify(
      nextReq.protocol === "anthropic-messages"
        ? stripCacheControl(extractWireSystem(nextReq))
        : extractWireSystem(nextReq)
    );
    if (prevSys !== nextSys) {
      throw new Error(
        `[${label}] System prompt diverged!\nprev=${prevSys.slice(0, 300)}\nnext=${nextSys.slice(0, 300)}`
      );
    }
  }

  if (options?.checkTools !== false) {
    const prevTools = JSON.stringify(
      prevReq.protocol === "anthropic-messages"
        ? stripCacheControl(prevReq.body.tools)
        : prevReq.body.tools
    );
    const nextTools = JSON.stringify(
      nextReq.protocol === "anthropic-messages"
        ? stripCacheControl(nextReq.body.tools)
        : nextReq.body.tools
    );
    if (prevTools !== nextTools) {
      throw new Error(`[${label}] Tools definition diverged!`);
    }
  }

  if (
    options?.checkPromptCacheKey !== false &&
    prevReq.protocol === "openai-completions"
  ) {
    const prevKey = prevReq.body.prompt_cache_key;
    const nextKey = nextReq.body.prompt_cache_key;
    if (prevKey !== nextKey) {
      throw new Error(
        `[${label}] prompt_cache_key changed: ${String(prevKey)} vs ${String(nextKey)}`
      );
    }
  }

  const prevMsgs = extractWireMessages(prevReq);
  const nextMsgs = extractWireMessages(nextReq);
  if (prevMsgs.length < prefixCount || nextMsgs.length < prefixCount) {
    throw new Error(
      `[${label}] Expected at least ${prefixCount} messages, got prev=${prevMsgs.length}, next=${nextMsgs.length}`
    );
  }

  for (let i = 0; i < prefixCount; i++) {
    const a = serializeNormalizedMessage(prevMsgs[i], prevReq.protocol);
    const b = serializeNormalizedMessage(nextMsgs[i], nextReq.protocol);
    if (a !== b) {
      throw new Error(
        `[${label}] Byte mismatch at message[${i}] (prefixCount=${prefixCount}):\n  prev: ${a.slice(0, 400)}\n  next: ${b.slice(0, 400)}`
      );
    }
  }
}

function hasCacheControlDeep(node: unknown): boolean {
  if (!node || typeof node !== "object") return false;
  if (Array.isArray(node)) {
    return node.some((item) => hasCacheControlDeep(item));
  }
  const rec = node as Record<string, unknown>;
  if (rec.cache_control !== undefined) return true;
  return Object.values(rec).some((v) => hasCacheControlDeep(v));
}

export interface AnthropicCacheBreakpoints {
  systemBreakpointIndices: number[];
  messageBreakpointIndices: number[];
  messageCount: number;
  systemBlockCount: number;
}

export function findAnthropicCacheControlIndices(
  req: RecordedRequest
): AnthropicCacheBreakpoints {
  if (req.protocol !== "anthropic-messages") {
    throw new Error(
      `findAnthropicCacheControlIndices requires anthropic-messages, got ${req.protocol}`
    );
  }
  const sysArr = Array.isArray(req.body.system) ? req.body.system : [];
  const msgArr = Array.isArray(req.body.messages) ? req.body.messages : [];
  const systemBreakpointIndices: number[] = [];
  const messageBreakpointIndices: number[] = [];

  for (let i = 0; i < sysArr.length; i++) {
    if (hasCacheControlDeep(sysArr[i])) {
      systemBreakpointIndices.push(i);
    }
  }
  for (let i = 0; i < msgArr.length; i++) {
    if (hasCacheControlDeep(msgArr[i])) {
      messageBreakpointIndices.push(i);
    }
  }

  return {
    systemBreakpointIndices,
    messageBreakpointIndices,
    messageCount: msgArr.length,
    systemBlockCount: sysArr.length,
  };
}
