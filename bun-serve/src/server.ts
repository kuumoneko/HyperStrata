/** bun-serve/src/server.ts  –  Bun HTTP server on port 8082. */

import { StrataEngine } from "./engine";
import { OutputParser, type OpenAIChunk, type ResponsesDelta } from "./parser";
import { spawn } from "bun:child_process";
import { resolve } from "node:path";
import { existsSync } from "node:fs";

// ── CLI parsing ────────────────────────────────────────────────────────

interface CliOpts {
  port: number;
  config: string | undefined;
  exe: string;
  model: string | undefined;
  tokenizer: string | undefined;
  arch: string | undefined;
  python: string | undefined;
  cwd: string | undefined;
}

function parseCli(): CliOpts {
  const args = process.argv.slice(2);
  let port = 8082;
  let config: string | undefined;
  let exe = "strata-poly.exe";
  let model: string | undefined;
  let tokenizer: string | undefined;
  let arch: string | undefined;
  let python: string | undefined;
  let cwd: string | undefined;

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === "--port" || a === "-p") {
      port = parseInt(args[++i] ?? "8082", 10) || 8082;
    } else if (a === "--config" || a === "-c") {
      config = args[++i];
    } else if (a === "--exe") {
      exe = args[++i] ?? exe;
    } else if (a === "--model") {
      model = args[++i];
    } else if (a === "--tokenizer") {
      tokenizer = args[++i];
    } else if (a === "--arch") {
      arch = args[++i];
    } else if (a === "--python") {
      python = args[++i];
    } else if (a === "--cwd") {
      cwd = args[++i];
    } else if (a === "--help" || a === "-h") {
      console.log(`Usage: bun run server.ts [--port PORT] [--config FILE] [--exe EXE] [--model PATH] [--tokenizer DIR] [--arch ARCH] [--python PYTHON_EXE] [--cwd WORKDIR]`);
      process.exit(0);
    }
  }
  return { port, config, exe, model, tokenizer, arch, python, cwd };
}

// ── Settings / config loading ──────────────────────────────────────────

interface ServerSettings {
  // Flat settings file keys (qwen36-q4.json style)
  port?: number;
  exe?: string;
  cwd?: string;
  tokenizer?: string;
  model_name?: string;
  display_name?: string;
  arch?: string;
  log?: string;
  args?: string[];
  env?: Record<string, string>;
  sampling?: Record<string, unknown>;
  reasoning_budget_tokens?: number;
  reasoning_loop_recovery?: string;
  preserve_thinking?: boolean;
  // Legacy nested keys for backward compat
  engine?: { exe?: string; model?: string; tokenizer?: string; arch?: string };
  codec?: { tokenizer?: string; arch?: string };
}

function loadConfig(path: string): Partial<ServerSettings> {
  try {
    const raw = Bun.readFileSync(path, "utf-8");
    return JSON.parse(raw) as Partial<ServerSettings>;
  } catch {
    return {};
  }
}

function mergeSettings(cli: CliOpts): { settings: Partial<ServerSettings>; finalPort: number; exe: string; tokenizer: string | undefined; arch: string | undefined; python: string | undefined; cwd: string | undefined } {
  let settings: Partial<ServerSettings> = {};
  if (cli.config) {
    // Try reading the config file. Use a couple of sensible locations so it works no matter where you run from.
    const candidates: string[] = [
      cli.config,                                    // as-is (cwd-relative)
      new URL(`../../${cli.config}`, import.meta.url).href,  // two levels up from server.ts → project root
    ];
    for (const candidate of candidates) {
      try {
        const raw = Bun.readFileSync(candidate, "utf-8");
        const parsed: Record<string, unknown> = JSON.parse(raw);
        Object.assign(settings, parsed);
        break;
      } catch { /* try next candidate */ }
    }
  }
  const port = cli.port !== 8082 ? cli.port : (typeof settings.port === "number" ? settings.port : 8082);
  const exe = cli.exe !== "strata-poly.exe" ? cli.exe : (typeof settings.exe === "string" ? settings.exe : undefined)
    ?? (typeof settings.engine?.exe === "string" ? settings.engine.exe : undefined)
    ?? "strata-poly.exe";
  const tokenizer = cli.tokenizer
    ?? (typeof settings.tokenizer === "string" ? settings.tokenizer : undefined)
    ?? (typeof settings.codec?.tokenizer === "string" ? settings.codec.tokenizer : undefined)
    ?? (typeof settings.engine?.tokenizer === "string" ? settings.engine.tokenizer : undefined);
  const arch = cli.arch
    ?? (typeof settings.arch === "string" ? settings.arch : undefined)
    ?? (typeof settings.codec?.arch === "string" ? settings.codec.arch : undefined)
    ?? (typeof settings.engine?.arch === "string" ? settings.engine.arch : undefined);
  return { settings, finalPort: port, exe, tokenizer, arch, python: cli.python, cwd: cli.cwd };
}

// ── Codec worker (Python subprocess over stdin/stdout JSON-RPC) ────────

interface CodecHandle {
  proc: Bun.Process;
  _pending: Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; timer: ReturnType<typeof setTimeout> }>;
  _nextId: number;
}

const CODEC_TIMEOUT_MS = 15_000;

function spawnCodec(tokenizerDir: string, arch: string | undefined, pythonExe: string | undefined): CodecHandle {
  const args = ["codec_worker.py", "--tokenizer-dir", tokenizerDir];
  if (arch) args.push("--arch", arch);
  // Resolve Python executable: explicit path > auto-detect from PATH > "python" fallback
  let pyCmd = pythonExe ?? "python";
  // Try to find a real Python on Windows (avoid Windows Store stubs)
  if (!pythonExe && process.platform === "win32") {
    try {
      const whereResult = Bun.spawnSync(["where.exe", "python"]);
      const lines = Buffer.from(whereResult.stdout).toString().trim().split("\n");
      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed && !trimmed.includes("WindowsApps")) {
          pyCmd = trimmed;
          break;
        }
      }
    } catch { /* fall back to default */ }
  }
  const proc = Bun.spawn(
    [pyCmd, "-u", ...args],
    { stdin: "pipe", stdout: "pipe", stderr: "inherit", cwd: new URL("../", import.meta.url).pathname.replace(/\/$/, "") }
  );

  const handle: CodecHandle = {
    proc,
    _pending: new Map(),
    _nextId: 1,
  };

  // Read responses from stdout
  const reader = proc.stdout!.getReader();
  let buf = "";
  const loop = (async () => {
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += new TextDecoder().decode(value);
        for (;;) {
          const nl = buf.indexOf("\n");
          if (nl === -1) break;
          const line = buf.slice(0, nl).replace(/\r$/, "");
          buf = buf.slice(nl + 1);
          try {
            const resp = JSON.parse(line);
            const rid = resp.id;
            const pending = handle._pending.get(rid);
            if (pending) {
              clearTimeout(pending.timer);
              handle._pending.delete(rid);
              if (resp.error) pending.reject(new Error(resp.error.message || resp.error));
              else pending.resolve(resp.result);
            }
          } catch { /* ignore parse errors */ }
        }
      }
    } finally { reader.releaseLock(); }
  })();

  return handle;
}

function codecCall(h: CodecHandle, method: string, params: Record<string, unknown>): Promise<any> {
  const id = h._nextId++;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      h._pending.delete(id);
      reject(new Error(`Codec timeout: method=${method}, id=${id}`));
    }, CODEC_TIMEOUT_MS);
    h._pending.set(id, { resolve, reject, timer });
    const req = JSON.stringify({ jsonrpc: "2.0", method, params, id });
    const w = h.proc.stdin!.getWriter();
    w.write(new TextEncoder().encode(req + "\n")).then(() => w.releaseLock()).catch(() => {});
  });
}

function closeCodec(h: CodecHandle): void {
  for (const [, p] of h._pending) {
    clearTimeout(p.timer);
    p.reject(new Error("Codec closed"));
  }
  h._pending.clear();
  try { h.proc.stdin!.destroy(); } catch { /* already closed */ }
}

// ── Request types ──────────────────────────────────────────────────────

interface ChatCompletionRequest {
  model?: string;
  messages?: Array<{ role: string; content?: string; tool_calls?: any[] }>;
  tools?: any[];
  stream?: boolean;
  max_tokens?: number;
  max_completion_tokens?: number;
  temperature?: number;
  top_p?: number;
  seed?: number;
  stop?: string | string[];
  presence_penalty?: number;
  frequency_penalty?: number;
  repetition_penalty?: number;
  logprobs?: boolean;
  top_logprobs?: number;
  response_format?: any;
}

interface ResponsesRequest {
  model?: string;
  input?: any;
  tools?: any[];
  max_output_tokens?: number;
  reasoning?: any;
  text?: any;
  metadata?: Record<string, unknown>;
}

// ── /v1/responses input-to-messages mapping (inline, no Python import) ─

function responsesInputToMessages(input: any): Array<{ role: string; content?: string }> {
  if (!input) return [];

  // Single string input → user message
  if (typeof input === "string") {
    return [{ role: "user", content: input }];
  }

  // Array of objects or strings
  if (Array.isArray(input)) {
    const msgs: Array<{ role: string; content?: string }> = [];
    for (const item of input) {
      if (typeof item === "string") {
        msgs.push({ role: "user", content: item });
      } else if (typeof item === "object" && item !== null) {
        const role = (item.role as string) || "user";
        let content: string | undefined;
        if (typeof item.content === "string") {
          content = item.content;
        } else if (Array.isArray(item.content)) {
          // Content block array — flatten to string
          content = item.content
            .filter((b: any) => b.type === "text")
            .map((b: any) => b.text)
            .join("\n");
          if (!content) content = undefined;
        } else if (item.input instanceof Uint8Array || ArrayBuffer.isView(item.input)) {
          content = new TextDecoder().decode(item.input);
        } else {
          content = String(item.content ?? "");
        }
        if (content !== undefined) {
          msgs.push({ role, content });
        }
      }
    }
    return msgs;
  }

  // Object with a single key
  if (typeof input === "object" && input !== null) {
    const keys = Object.keys(input);
    if (keys.length === 1) {
      return responsesInputToMessages(input[keys[0]]);
    }
  }

  return [];
}

function responsesToolsToInternal(tools: any[]): any[] {
  if (!tools || !Array.isArray(tools)) return [];
  return tools.map((t: any) => {
    if (t.type === "function") {
      return { function: t.function || t };
    }
    return t;
  });
}

function responsesTemplateKwargs(req: ResponsesRequest): Record<string, unknown> {
  const kw: Record<string, unknown> = {};
  if (req.max_output_tokens) kw.max_new_tokens = req.max_output_tokens;
  if (req.reasoning) kw.reasoning = req.reasoning;
  if (req.text) kw.text = req.text;
  return kw;
}

// ── Sampling kwargs builder ────────────────────────────────────────────

function buildSampling(req: ChatCompletionRequest | ResponsesRequest): Record<string, unknown> {
  const s: Record<string, unknown> = {};
  const temp = (req as ChatCompletionRequest).temperature;
  if (typeof temp === "number") s.temperature = temp;
  const tp = (req as ChatCompletionRequest).top_p;
  if (typeof tp === "number") s.top_p = tp;
  const seed = (req as ChatCompletionRequest).seed;
  if (typeof seed === "number") s.seed = seed;
  const rp = (req as ChatCompletionRequest).repetition_penalty;
  if (typeof rp === "number") s.repetition_penalty = rp;
  const pf = (req as ChatCompletionRequest).frequency_penalty;
  if (typeof pf === "number") s.frequency_penalty = pf;
  const pp = (req as ChatCompletionRequest).presence_penalty;
  if (typeof pp === "number") s.presence_penalty = pp;
  const mct = (req as ResponsesRequest).max_output_tokens;
  if (mct) s.max_new_tokens = mct;
  return s;
}

// ── SSE helpers ────────────────────────────────────────────────────────

function sseChunk(ev: OpenAIChunk | ResponsesDelta): string {
  return `data: ${JSON.stringify(ev)}\n\n`;
}

async function* streamToSSE(
  gen: AsyncGenerator<OpenAIChunk | ResponsesDelta>,
): AsyncGenerator<string> {
  for await (const chunk of gen) {
    yield sseChunk(chunk);
  }
}

// Emit exact OpenAI Responses API (Events) format that @ai-sdk/openai expects.
async function* streamResponsesToSSE(
  gen: AsyncGenerator<OpenAIChunk | ResponsesDelta>,
  requestId: string,
  model: string,
): AsyncGenerator<string> {
  const created = Math.floor(Date.now() / 1000);
  const baseResponse = () => ({
    id: requestId,
    object: "response",
    created_at: created,
    model,
    status: "in_progress",
    output: [],
  });

  // 1. response.created
  yield `event: response.created\ndata: ${JSON.stringify({ type: "response.created", response: baseResponse() })}\n\n`;

  let contentAccumulated = "";
  let reasoningAccumulated = "";
  for await (const chunk of gen) {
    const c: any = chunk;
    // Reasoning deltas (from parser text_delta with item_id "reasoning")
    if (c.type === "text_delta" && c.item_id === "reasoning" && typeof c.text === "string") {
      reasoningAccumulated += c.text;
      yield `event: response.reasoning_text.delta\ndata: ${JSON.stringify({ type: "response.reasoning_text.delta", delta: c.text, item_id: "reasoning" })}\n\n`;
      continue;
    }
    // Content text: ResponsesDelta.text or OpenAI chunk delta.content
    const text: string | undefined = (typeof c.text === "string" ? c.text : undefined)
      ?? c.choices?.[0]?.delta?.content;
    if (text) {
      contentAccumulated += text;
      yield `event: response.output_text.delta\ndata: ${JSON.stringify({ type: "response.output_text.delta", delta: text, item_id: "msg_0", output_index: 0, content_index: 0 })}\n\n`;
    }
  }

  // 2. response.completed with final assembled output
  const completedResponse = {
    id: requestId,
    object: "response",
    created_at: created,
    model,
    status: "completed",
    output: [
      {
        id: "msg_0",
        type: "message",
        role: "assistant",
        status: "completed",
        content: [{ type: "output_text", text: contentAccumulated, annotations: [] }],
      },
    ],
  };
  yield `event: response.completed\ndata: ${JSON.stringify({ type: "response.completed", response: completedResponse })}\n\n`;
  yield `data: [DONE]\n\n`;
}

// ── Request validation ──────────────────────────────────────────────────

function validateMessages(messages: any[]): string | null {
  if (!Array.isArray(messages) || messages.length === 0) {
    return "messages must be a non-empty array";
  }
  const validRoles = new Set(["system", "user", "assistant", "tool"]);
  for (const msg of messages) {
    if (!msg.role || !validRoles.has(msg.role)) {
      return `invalid role: "${msg?.role}". Must be one of: system, user, assistant, tool`;
    }
    if (msg.role === "tool" && (!msg.tool_call_id || typeof msg.tool_call_id !== "string")) {
      return 'tool messages require a non-empty "tool_call_id" string';
    }
  }
  return null;
}

// ── Async mutex for FIFO serialization ──────────────────────────

class Mutex {
  private locked = false;
  private waiting: Array<() => void> = [];

  async acquire(): Promise<void> {
    return new Promise((resolve) => {
      if (!this.locked) {
        this.locked = true;
        resolve();
      } else {
        this.waiting.push(resolve);
      }
    });
  }

  release(): void {
    if (this.waiting.length > 0) {
      const next = this.waiting.shift()!;
      next();
    } else {
      this.locked = false;
    }
  }
}

const requestMutex = new Mutex();

// ── Main server ────────────────────────────────────────────────────────

const BUILD_VERSION = "1.0.0";

async function main() {
  const cli = parseCli();
  const { finalPort, exe, tokenizer, arch, python, cwd } = mergeSettings(cli);

  // Load settings for model path
  const modelPath = cli.model ?? (cli.config ? loadConfig(cli.config).engine?.model : undefined);

  // Start codec worker
  if (!tokenizer) {
    console.error("FATAL: --tokenizer is required");
    process.exit(1);
  }

  const codec = spawnCodec(tokenizer, arch, python);
  let engine: StrataEngine | undefined;

  try {
    // Pre-flight: encode a test message to get the arch from the codec
    const archResolved = arch || "qwen4exp";
    const testResult: any = await codecCall(codec, "encode", {
      messages: [{ role: "user", content: "test" }],
      tools: null,
      kwargs: {},
    });
    const promptText = testResult?.prompt_text || "";

    // Build engine args
    const engineArgs: string[] = [];
    if (modelPath) engineArgs.push("--model", modelPath);
    engineArgs.push("--native", tokenizer);
    engineArgs.push("--pack", tokenizer);
    engineArgs.push("--log", "bun-serve/engine.log");

    engine = new StrataEngine(exe, engineArgs, { cwd: new URL("../..", import.meta.url).pathname.replace(/\/$/, "") });
    await new Promise<void>((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error("Engine startup timeout")), 30_000);
      const check = setInterval(() => {
        if (engine && !engine.ended && engine.maxContext > 0) {
          clearInterval(check);
          clearTimeout(timeout);
          resolve();
        }
      }, 500);
    });

    console.log(`Server listening on http://localhost:${finalPort}  [engine: ${exe}]`);
    console.log(`  max_context: ${engine.maxContext}, flags: ${engine.canStop ? "stop" : ""} ${engine.canHold ? "hold" : ""}`);

    // ── HTTP Server ────────────────────────────────────────────────

    const server = Bun.serve({
      port: finalPort,
      fetch(req, serverInfo) {
        const url = new URL(req.url);
        const method = req.method;

        // GET /health
        if (method === "GET" && url.pathname === "/health") {
          if (!engine.alive()) {
            return jsonError503("Engine not available");
          }
          return new Response(
            JSON.stringify({ status: "ok", version: BUILD_VERSION, model: modelPath || "unknown" }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }

        // GET /v1/models
        if (method === "GET" && url.pathname === "/v1/models") {
          return new Response(
            JSON.stringify({
              data: [{ id: modelPath || "qwen4", object: "model", created: Math.floor(Date.now() / 1000), owned_by: "hyperstrata" }],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }

        // POST /v1/chat/completions
        if (method === "POST" && url.pathname === "/v1/chat/completions") {
          return await (async () => {
            await requestMutex.acquire();
            try {
              return await handleChatCompletions(req, engine, codec, archResolved, modelPath);
            } finally {
              requestMutex.release();
            }
          })();
        }

        // POST /v1/responses
        if (method === "POST" && url.pathname === "/v1/responses") {
          return await (async () => {
            await requestMutex.acquire();
            try {
              return await handleResponses(req, engine, codec, archResolved, modelPath);
            } finally {
              requestMutex.release();
            }
          })();
        }

        // 404
        return new Response(JSON.stringify({ error: "not found" }), { status: 404, headers: { "Content-Type": "application/json" } });
      },
    });

    // Graceful shutdown
    const shutdown = () => {
      console.log("Shutting down...");
      closeCodec(codec);
      if (engine) engine.quit();
      server.stop(true);
    };

    process.on("SIGTERM", shutdown);
    process.on("SIGINT", shutdown);
  } catch (err: any) {
    console.error(`Failed to start: ${err.message}`);
    closeCodec(codec);
    process.exit(1);
  }
}

// ── Handler: /v1/chat/completions ──────────────────────────────────────

async function handleChatCompletions(
  req: Request,
  engine: StrataEngine,
  codec: CodecHandle,
  arch: string | null,
  modelId: string | undefined
): Promise<Response> {
  let body: ChatCompletionRequest;
  try {
    body = await req.json();
  } catch {
    return jsonError(400, "Invalid JSON body");
  }

  const messages = body.messages;
  const tools = body.tools;
  const stream = !!body.stream;
  const maxTokens = body.max_tokens ?? body.max_completion_tokens ?? 2560;
  const sampling = buildSampling(body);

  // Validate
  const msgErr = validateMessages(messages);
  if (msgErr) return jsonError(400, msgErr);

  // Strip tool_choice:"none" → remove tools
  const effectiveTools = (body as any).tool_choice === "none" ? undefined : tools;

  // Encode prompt
  const encodeResult: any = await codecCall(codec, "encode", {
    messages,
    tools: effectiveTools,
    kwargs: {},
  });
  if (encodeResult?.error) return jsonError(400, `Encoding error: ${encodeResult.error}`);
  const tokenIds: number[] = encodeResult.tokens;
  if (!tokenIds.length) return jsonError(400, "Empty token sequence from encoder");

  const model = body.model || modelId || "qwen4";

  // Run engine and process output
  const parser = new OutputParser({ arch: arch as "qwen4exp" | null, stream });

  if (stream) {
    // Streaming: yield initial chunk, then stream tokens decoded in batches
    const gen = runStreaming(engine, codec, tokenIds, maxTokens, sampling, parser);
    const headers: Record<string, string> = {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      "Connection": "keep-alive",
    };
    return new Response(streamToSSE(gen), { headers });
  } else {
    // Non-streaming: collect all events, decode once, feed through parser
    const generatedTokens: number[] = [];
    for await (const ev of engine.run(tokenIds, maxTokens, sampling)) {
      if (ev.type === "token") {
        generatedTokens.push(ev.id);
      } else {
        for (const chunk of parser.feed(ev)) { /* consume */ }
      }
    }
    // Decode the full generated text and feed it to the parser
    if (generatedTokens.length > 0) {
      try {
        const decoded: any = await codecCall(codec, "decode", { ids: generatedTokens });
        const text = typeof decoded === "object" ? (decoded.text ?? "") : String(decoded);
        for (const chunk of parser.processText(text)) { /* consume */ }
      } catch { /* ignore transient decode errors */ }
    }
    for (const _c of parser.flush()) { /* consume */ }
    // Build response from parser's accumulated state
    const result = parser.finalize();
    const finishReason = parser.finished ? "stop" : "error";
    const resp: any = {
      id: `chatcmpl-${Date.now()}`,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model,
      choices: [{ index: 0, message: { role: "assistant" }, finish_reason: finishReason }],
      usage: parser.usage,
    };
    if (result.content) (resp.choices[0].message as any).content = result.content;
    if (result.tool_calls && result.tool_calls.length > 0) {
      (resp.choices[0].message as any).tool_calls = result.tool_calls.map((tc: any, i: number) => ({
        id: tc.id, type: "function", function: { name: tc.function?.name || tc.name, arguments: tc.function?.arguments || tc.arguments }, index: i,
      }));
    }
    if (result.reasoning) (resp.choices[0].message as any).reasoning_content = result.reasoning;
    return json200(resp);
  }
}

// ── Engine stream runners ──────────────────────────────────────────────

const DECODE_BATCH_SIZE = 32;

function* makeOpenAIDeltaChunk(text: string): OpenAIChunk {
  return {
    id: `evt_${Date.now()}`,
    object: "chat.completion.chunk",
    created: Math.floor(Date.now() / 1000),
    model: "",
    choices: [{ delta: { content: text }, finish_reason: null, index: 0 }],
  };
}

/** Stream mode: accumulate tokens from the engine, decode in batches, feed through the parser. */
async function* runStreaming(
  engine: StrataEngine,
  codec: CodecHandle,
  promptTokens: number[],
  maxNew: number,
  sampling: Record<string, unknown>,
  parser: OutputParser
): AsyncGenerator<OpenAIChunk | ResponsesDelta> {
  // Yield initial chunk with role
  yield { id: `evt_${Date.now()}`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: { role: "assistant" }, finish_reason: null, index: 0 }] };

  const allTokens: number[] = [];
  let lastFullDecoded = "";

  for await (const ev of engine.run(promptTokens, maxNew, sampling)) {
    if (ev.type === "token") {
      allTokens.push(ev.id);
      // Periodically: decode full accumulated sequence, find delta, feed to parser
      if (allTokens.length % DECODE_BATCH_SIZE === 0) {
        try {
          const fullText: any = await codecCall(codec, "decode", { ids: [...allTokens] });
          const decoded = typeof fullText === "object" ? (fullText.text ?? "") : String(fullText);
          const delta = decoded.slice(lastFullDecoded.length);
          if (delta) {
            for (const chunk of parser.processText(delta)) {
              if (chunk) yield chunk;
            }
            lastFullDecoded = decoded;
          }
        } catch { /* ignore transient decode errors */ }
      }
    } else if (ev.type === "pp" || ev.type === "resume") {
      // Forward progress events directly
      for (const chunk of parser.feed(ev)) {
        if (chunk) yield chunk;
      }
    } else if (ev.type === "done") {
      // Flush remaining tokens that weren't part of a full batch (< DECODE_BATCH_SIZE)
      if (allTokens.length > 0) {
        try {
          const fullText: any = await codecCall(codec, "decode", { ids: [...allTokens] });
          const decoded = typeof fullText === "object" ? (fullText.text ?? "") : String(fullText);
          const delta = decoded.slice(lastFullDecoded.length);
          if (delta) {
            for (const chunk of parser.processText(delta)) {
              if (chunk) yield chunk;
            }
            lastFullDecoded = decoded;
          }
        } catch { /* ignore transient decode errors */ }
      }
    }
  }
  // Flush any trailing buffered text before finalizing
  for (const chunk of parser.flush()) {
    if (chunk) yield chunk;
  }
  // Finalize the parser state
  for (const chunk of parser.feed({ type: "done", generated: 0, promptTokens: 0, promptMs: 0, decodeMs: 0, finish: "stop" })) {
    if (chunk) yield chunk;
  }
}

// ── Handler: /v1/responses ──────────────────────────────────────────────

async function handleResponses(
  req: Request,
  engine: StrataEngine,
  codec: CodecHandle,
  arch: string | null,
  modelId: string | undefined
): Promise<Response> {
  let body: ResponsesRequest;
  try {
    body = await req.json();
  } catch {
    return jsonError(400, "Invalid JSON body");
  }

  // Convert responses input to messages
  const messages = responsesInputToMessages(body.input);
  const tools = responsesToolsToInternal(body.tools ?? []);
  const kwargs = responsesTemplateKwargs(body);
  const maxTokens = body.max_output_tokens ?? 2560;
  const sampling = buildSampling(body);

  if (!messages.length) return jsonError(400, "input must be a non-empty array or string");

  // Encode prompt
  const encodeResult: any = await codecCall(codec, "encode", { messages, tools, kwargs });
  if (encodeResult?.error) return jsonError(400, `Encoding error: ${encodeResult.error}`);
  const tokenIds: number[] = encodeResult.tokens;
  if (!tokenIds.length) return jsonError(400, "Empty token sequence from encoder");

  const stream = true; // Responses API defaults to streaming
  const parser = new OutputParser({ arch: arch as "qwen4exp" | null, stream: true });

  // Run engine and stream proper OpenAI Responses API (Events) format
  const gen = runStreaming(engine, codec, tokenIds, maxTokens, sampling, parser);
  const headers: Record<string, string> = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
  };
  return new Response(streamResponsesToSSE(gen, `resp_${Date.now()}`, modelId || "qwen4"), { headers });
}

// ── Response helpers ────────────────────────────────────────────────────

function json200(obj: unknown): Response {
  return new Response(JSON.stringify(obj), { status: 200, headers: { "Content-Type": "application/json" } });
}

function jsonError(status: number, message: string): Response {
  return new Response(
    JSON.stringify({ error: { message, type: "invalid_request_error", code: null } }),
    { status, headers: { "Content-Type": "application/json" } }
  );
}

// ── Entry point ────────────────────────────────────────────────────────

main().catch((err) => {
  console.error(`Fatal: ${err.message}`);
  process.exit(1);
});