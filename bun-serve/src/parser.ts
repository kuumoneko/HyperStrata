import { EngineEvent } from "./engine";

export interface OpenAIDelta {
  role?: string; content?: string; reasoning_content?: string;
  tool_calls?: Array<{ id: string; index: number; function?: { name?: string; arguments?: string }; type?: string }> | undefined;
  refusal?: string; logprobs?: unknown;
}

export interface OpenAIChunk {
  id: string; object: "chat.completion.chunk" | "completion.chunk";
  created: number; model: string;
  choices: Array<{ delta: OpenAIDelta; finish_reason?: string | null; index: number; logprobs?: unknown; stop_sequence?: string | null; finish_details?: { type: string; tokens: number } | null }>;
}

export interface ResponsesDelta {
  type: "text_delta" | "input_added" | "output_added" | "tool_calls_delta";
  item_id?: string; text?: string; delta?: string;
  index?: number; output_index?: number; choice_index?: number;
  done?: boolean; prefix?: boolean;
  finish_reason?: string | null;
  logprob_scores?: number[][] | null;
  top_logprobs?: ({ token: string; logprob: number; bytes?: number[] }[])[] | null;
  finish_details?: { type: string; tokens: number } | null;
  content_filter_results?: Record<string, unknown>[] | null;
  context_filter_results?: Record<string, unknown>[] | null;
  finish_logprobs?: unknown[] | null;
  finish_sequence?: string | null;
  [k: string]: unknown;
}

// Qwen4 XML helpers (inline, no external deps).
const TOOL_CALL_RE = /<tool_call>\s*(?:<function=([\w]+)\s*>\s*(.*?)\s*<\/function>)?\s*<\/tool_call>/gs;
const THINK_OPEN_RE = /<think>\s*/g;
const THINK_CLOSE_RE = /<\/think>\s*/g;

// All known tags for _hold computation
const KNOWN_TAGS = [
  "<think>", "</think>", "<tool_call>", "</tool_call>",
  "<function=", "<arg_key>", "<arg_value>",
  "<deepseek_tool_call>", "call:",
];

function _hold(text: string): string {
  // Find the longest suffix of text that is a proper prefix of any known tag.
  let best = "";
  for (let len = 1; len <= Math.min(16, text.length); len++) {
    const suffix = text.slice(-len);
    if (KNOWN_TAGS.some((tag) => tag.startsWith(suffix) && tag.length > suffix.length)) {
      best = suffix;
    } else {
      break;
    }
  }
  return best;
}

function _isQuotedThinkEnd(text: string, closeIdx: number): boolean {
  // A </think> is treated as content (not ending reasoning) if:
  // - preceded by quote/backtick characters, OR
  // - followed immediately by non-newline content
  const before = text.slice(0, closeIdx);
  const after = text.slice(closeIdx + 8); // skip past closing tag
  // Check if preceded by quotes/backticks
  const lastQuote = before.search(/[`"'\\]]$/);
  if (lastQuote >= 0 && lastQuote === before.length - 1) return true;
  // Check if followed immediately by non-newline
  if (after.length > 0 && after[0] !== "\n" && after[0] !== "\r") return true;
  return false;
}

const PARAM_TO_FUNC: Record<string, string[]> = {
  path: ["read","glob","edit","write"],
  pattern: ["grep"],
  command: ["shell"],
  code: ["execute"],
  question: ["question"],
  id: ["skill"],
  prompt: ["subagent"],
  url: ["webfetch"],
  query: ["websearch"],
  old_string: ["edit"],
  new_string: ["edit"],
  content: ["write"],
  file_path: ["read","edit","write"],
  files: ["glob","grep","edit","write"],
  text: ["write","edit"],
};

function inferFuncName(attrs: string): string | undefined {
  const candidates: string[] = [];
  const lowerAttrs = attrs.toLowerCase();
  for (const [param, funcs] of Object.entries(PARAM_TO_FUNC)) {
    if (lowerAttrs.includes(param + "=") || lowerAttrs.includes(param + " ")) {
      candidates.push(...funcs);
    }
  }
  // Deduplicate
  const unique = [...new Set(candidates)];
  return unique.length === 1 ? unique[0] : undefined;
}

function stripEmptyToolCalls(text: string): string {
  let prev: string;
  do {
    prev = text;
    text = text.replace(/<tool_call>\s*<\/tool_call>/g, "");
    text = text.replace(/<tool_call>\s*<function>\s*<\/function>\s*<\/tool_call>/gs, "");
  } while (prev !== text);
  return text;
}

function extractThinking(text: string): { thinking: string; rest: string } {
  const openM = text.match(THINK_OPEN_RE);
  if (!openM) return { thinking: "", rest: text };
  let closeIdx = text.indexOf("</think>");
  // Skip past any quoted </think> instances
  while (closeIdx >= 0 && _isQuotedThinkEnd(text, closeIdx)) {
    const nextIdx = text.indexOf("</think>", closeIdx + 8);
    if (nextIdx === -1) break;
    closeIdx = nextIdx;
  }
  if (closeIdx === -1) return { thinking: "", rest: text };
  const afterOpen = text.slice(openM.index! + openM[0].length);
  const beforeClose = afterOpen.slice(0, closeIdx - openM.index! - openM[0].length);
  const rest = text.slice(closeIdx + 8);
  return { thinking: beforeClose, rest };
}

function extractToolCalls(text: string): Array<{ id: string; name: string; args: string }> {
  const results: Array<{ id: string; name: string; args: string }> = [];
  const seenRanges: Set<number> = new Set();

  function markRange(start: number, end: number) {
    for (let i = start; i < end; i++) seenRanges.add(i);
  }

  function addResult(name: string, args: string, start: number, end: number) {
    const idMatch = text.match(/<tool_call_id>([^<]+)<\/tool_call_id>/);
    const tcId = idMatch ? idMatch[1] : `tcall_${results.length}_${Date.now()}`;
    results.push({ id: tcId, name, args: args.trim() });
    markRange(start, end);
  }

  // Format 1: XML form — <tool_call><function=NAME>...args...
  let match: RegExpExecArray | null;
  TOOL_CALL_RE.lastIndex = 0;
  while ((match = TOOL_CALL_RE.exec(text)) !== null) {
    const funcMatch = match[1];
    const args = match[2] || "";
    const name = funcMatch || inferFuncName(args);
    if (name) addResult(name, args, match.index!, match.index! + match[0].length);
  }

  // Format 2: GLM — <arg_key>name<arg_key><arg_value>{...}<arg_value>
  const glmRe = /<arg_key>(\w+)<arg_key>\s*<arg_value>(.*?)<arg_value>/gs;
  let glmMatch: RegExpExecArray | null;
  glmRe.lastIndex = 0;
  const glmCalls: Map<string, { name: string; args: string; start: number; end: number }> = new Map();
  while ((glmMatch = glmRe.exec(text)) !== null) {
    const key = glmMatch[1];
    const val = glmMatch[2]?.trim() || "";
    if (key === "name") {
      glmCalls.set(val, { name: val, args: "", start: glmMatch.index!, end: glmMatch.index! + glmMatch[0].length });
    } else if (key === "arguments" || key === "args") {
      for (const [n, c] of glmCalls.entries()) {
        if (!seenRanges.has(c.start) && !seenRanges.has(c.end - 1)) {
          c.args = val;
          addResult(n, val, c.start, c.end);
          break;
        }
      }
    }
  }

  // Format 3: Gemma — call:NAME{...}
  const gemmaRe = /call:(\w+)\s*\{(.*?)\}/gs;
  let gemmaMatch: RegExpExecArray | null;
  gemmaRe.lastIndex = 0;
  while ((gemmaMatch = gemmaRe.exec(text)) !== null) {
    const name = gemmaMatch[1];
    const args = gemmaMatch[2] || "";
    if (!seenRanges.has(gemmaMatch.index!)) {
      addResult(name, args, gemmaMatch.index!, gemmaMatch.index! + gemmaMatch[0].length);
    }
  }

  // Format 4: DeepSeek DSML — <deepseek_tool_call>\n<function=NAME>\n<parameter=PARAM>VALUE</parameter>\n</function>\n</deepseek_tool_call>
  const dsmlRe = /<deepseek_tool_call>\s*<function=(\w+) >\s*<parameter=(\w+)(.*?)<\/parameter>\s*<\/function>\s*<\/deepseek_tool_call>/gs;
  let dsmlMatch: RegExpExecArray | null;
  dsmlRe.lastIndex = 0;
  while ((dsmlMatch = dsmlRe.exec(text)) !== null) {
    const name = dsmlMatch[1];
    const param = dsmlMatch[2];
    const val = dsmlMatch[3]?.trim() || "";
    if (!seenRanges.has(dsmlMatch.index!)) {
      addResult(name, `${param}=${val}`, dsmlMatch.index!, dsmlMatch.index! + dsmlMatch[0].length);
    }
  }

  return results;
}

// OutputParser: state machine mapping engine events to API chunks.
export class OutputParser {
  readonly arch: "qwen4exp" | null;
  readonly stream: boolean;
  private _deltaBuffer = "";
  private _reasoning = false;
  private _thinkingDone = false;
  private _finished = false;
  private _toolCallIndex = 0;
  private _toolCalls: Array<{ id: string; name: string; args: string }> = [];
  private _partialThink = "";
  private _partialToolCall = "";
  private _lastFullText = "";
  private _nsContent = "";
  private _nsReasoning = "";
  private _nsToolCalls: typeof this._toolCalls = [];
  private _usage: { promptTokens?: number; completionTokens?: number; totalTokens?: number } = {};

  constructor(opts?: { arch?: "qwen4exp" | null; stream?: boolean }) {
    this.arch = opts?.arch ?? null;
    this.stream = opts?.stream !== false;
  }

  reset(): void {
    this._deltaBuffer = ""; this._reasoning = false; this._thinkingDone = false;
    this._finished = false; this._toolCallIndex = 0; this._toolCalls = [];
    this._partialThink = ""; this._partialToolCall = ""; this._lastFullText = "";
    this._nsContent = ""; this._nsReasoning = ""; this._nsToolCalls = []; this._usage = {};
  }

  get finished(): boolean { return this._finished; }
  get reasoning(): boolean { return this._reasoning; }
  get toolCalls(): typeof this._toolCalls { return this._toolCalls; }
  get reasoningContent(): string { return this._nsReasoning; }
  get content(): string { return this._nsContent; }
  get usage(): typeof this._usage { return this._usage; }

  *feed(event: EngineEvent): Generator<OpenAIChunk | ResponsesDelta, void, unknown> {
    if (event.type === "pp") {
      if (this.stream) {
        const ev: OpenAIChunk = { id: `evt_${Date.now()}`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: {}, finish_reason: null, index: 0 }] };
        if (event.readTokens !== undefined && event.totalTokens !== undefined) {
          (ev.choices[0] as any).prompt_tokens = event.readTokens;
          (ev.choices[0] as any).completion_tokens = 0;
        }
        yield ev;
      }
    } else if (event.type === "token") {
      // Token events are processed via processText at a higher level.
    } else if (event.type === "done") {
      this._finished = true;
      this._usage = { promptTokens: event.promptTokens, completionTokens: event.generated, totalTokens: (event.promptTokens || 0) + (event.generated || 0) };
      if (this.stream) {
        const ev: OpenAIChunk = { id: `evt_final`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: {}, finish_reason: event.finish || "stop", index: 0 }] };
        (ev.choices[0] as any).usage = this._usage;
        yield ev;
      } else {
        const content = stripEmptyToolCalls(this._nsContent);
        const toolCalls = extractToolCalls(content);
        const resp: any = { id: `resp_${Date.now()}`, object: "chat.completion", created: Math.floor(Date.now() / 1000), model: "", choices: [{ index: 0, message: { role: "assistant" }, finish_reason: event.finish || "stop" }], usage: this._usage };
        if (this._nsReasoning) (resp.choices[0].message as any).reasoning_content = this._nsReasoning;
        if (toolCalls.length > 0) {
          (resp.choices[0].message as any).tool_calls = toolCalls.map((tc, i) => ({ id: tc.id, type: "function", function: { name: tc.name, arguments: tc.args }, index: i }));
        } else {
          (resp.choices[0].message as any).content = content;
        }
        return;
      }
    } else if (event.type === "badm" || event.type === "err" || event.type === "eof") {
      this._finished = true;
      if (this.stream && event.type !== "eof") {
        const ev: OpenAIChunk = { id: `evt_err`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: {}, finish_reason: "error", index: 0 }] };
        if ((event as any).message) (ev.choices[0] as any).error = { message: (event as any).message, type: "engine_error" };
        yield ev;
      }
    }
  }

  *processText(text: string): Generator<OpenAIChunk | ResponsesDelta> {
    // Apply partial tag buffering: hold back any suffix that's a prefix of a known tag
    const heldSuffix = _hold(text);
    const processable = heldSuffix ? text.slice(0, text.length - heldSuffix.length) : text;
    const remaining = heldSuffix ? text.slice(text.length - heldSuffix.length) : "";

    const combined = this._lastFullText + processable;
    this._lastFullText = combined;
    const hasThinkOpen = combined.includes("<think>");
    const hasThinkClose = combined.includes("</think>");
    // Started mid-<think>: no opening tag but close present — prefix is reasoning
    if (this.arch === "qwen4exp" && !hasThinkOpen && hasThinkClose) {
      const closeIdx = combined.indexOf("</think>");
      if (closeIdx >= 0) {
        const thinkPart = combined.slice(0, closeIdx);
        const rest = combined.slice(closeIdx + 9);
        this._reasoning = true;
        this._nsReasoning += thinkPart;
        if (this.stream && thinkPart) {
          yield ({ type: "text_delta", item_id: "reasoning", text: thinkPart }) as ResponsesDelta;
        }
        const cleanRest = rest.replace(THINK_OPEN_RE, "").replace(THINK_CLOSE_RE, "");
        if (cleanRest) {
          this._nsContent += cleanRest;
          if (this.stream) {
            const ev: OpenAIChunk = { id: `evt_${Date.now()}`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: { content: cleanRest }, finish_reason: null, index: 0 }] };
            yield ev;
          }
        }
        if (remaining) this._lastFullText = remaining;
        return;
      }
    }
    if (this.arch === "qwen4exp") {
      if (!hasThinkClose && hasThinkOpen) {
        const lastThinkOpen = combined.lastIndexOf("<think>");
        if (lastThinkOpen >= 0) {
          const thoughtText = combined.slice(lastThinkOpen + "<think>".length);
          this._nsReasoning += thoughtText;
          return;
        }
      }
      if (text.includes("<tool_call>")) text = stripEmptyToolCalls(text);
    }
    if (hasThinkOpen && hasThinkClose) {
      const { thinking, rest } = extractThinking(combined);
      if (thinking) {
        this._reasoning = true;
        this._nsReasoning += thinking;
        if (this.stream) {
          yield ({ type: "text_delta", item_id: "reasoning", text: thinking }) as ResponsesDelta;
        }
      }
      if (rest && rest !== combined) {
        const cleanRest = rest.replace(THINK_OPEN_RE, "").replace(THINK_CLOSE_RE, "");
        // Check if the </think> is quoted — if so, treat it as content, not end-of-reasoning
        const closeIdx = combined.indexOf("</think>");
        if (closeIdx >= 0 && _isQuotedThinkEnd(combined, closeIdx)) {
          // Don't split on this closing tag; just add everything as content
          this._nsContent += cleanRest;
          if (this.stream && cleanRest) {
            const d: OpenAIDelta = { content: cleanRest };
            const ev: OpenAIChunk = { id: `evt_${Date.now()}`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: d, finish_reason: null, index: 0 }] };
            yield ev;
          }
        } else {
          this._nsContent += cleanRest;
          if (this.stream && cleanRest) {
            const d: OpenAIDelta = { content: cleanRest };
            const ev: OpenAIChunk = { id: `evt_${Date.now()}`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: d, finish_reason: null, index: 0 }] };
            yield ev;
          }
        }
      }
    } else {
      this._nsContent += processable;
      if (this.stream && processable) {
        const ev: OpenAIChunk = { id: `evt_${Date.now()}`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: { content: processable }, finish_reason: null, index: 0 }] };
        yield ev;
      }
    }

    // Store the held suffix for the next call
    if (remaining) {
      this._lastFullText = remaining;
    }
  }

  *flush(): Generator<OpenAIChunk | ResponsesDelta> {
    const leftover = this._lastFullText;
    this._lastFullText = "";
    if (!leftover) return;
    const clean = leftover.replace(THINK_OPEN_RE, "").replace(THINK_CLOSE_RE, "");
    if (!clean) return;
    this._nsContent += clean;
    if (this.stream) {
      const ev: OpenAIChunk = { id: `evt_${Date.now()}`, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: "", choices: [{ delta: { content: clean }, finish_reason: null, index: 0 }] };
      yield ev;
    }
  }

  finalize(): { content: string; tool_calls?: Array<{ id: string; name: string; arguments: string }>; reasoning?: string } {
    const content = stripEmptyToolCalls(this._nsContent);
    const toolCalls = extractToolCalls(content);
    const result: any = { content: toolCalls.length > 0 ? "" : content };
    if (toolCalls.length > 0) {
      result.tool_calls = toolCalls.map((tc, i) => ({ id: tc.id, function: { name: tc.name, arguments: tc.args }, index: i }));
    }
    if (this._nsReasoning) result.reasoning = this._nsReasoning;
    return result;
  }
}
