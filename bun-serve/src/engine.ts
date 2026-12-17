/** bun-serve/src/engine.ts  –  StrataEngine: wraps strata-poly.exe --serve. */

export interface EngineEvent {
  type: "pp" | "token" | "resume" | "done" | "badm" | "err" | "eof";
  readTokens?: number;
  totalTokens?: number;
  ms?: number;
  tokS?: number;
  id?: number;
  generated?: number;
  promptTokens?: number;
  promptMs?: number;
  decodeMs?: number;
  finish?: string;
  slot?: number;
  message?: string;
  draftsAccepted?: number;
  draftsOffered?: number;
  reused?: number;
  hits?: number;
  lookups?: number;
  ramBlobs?: number;
  fileBlobs?: number;
  fileMb?: number;
  promptRead?: number;
  offloaded?: number;
  chunk?: number;
  expertsStreamed?: number;
  [k: string]: unknown;
}

const DRAIN_TIMEOUT_S = 300;

function parseDone(f: string[]): Partial<EngineEvent & { type: "done" }> {
  const ev: any = { type: "done" };
  if (f.length >= 6) {
    ev.generated = parseInt(f[1], 10);
    ev.promptTokens = parseInt(f[2], 10);
    ev.promptMs = parseFloat(f[3]);
    ev.decodeMs = parseFloat(f[4]);
    ev.finish = f[5];
  }
  if (f.length >= 9) {
    ev.draftsAccepted = parseInt(f[6], 10);
    ev.draftsOffered = parseInt(f[7], 10);
    ev.reused = parseInt(f[8], 10);
  }
  if (f.length >= 11) {
    ev.hits = parseInt(f[9], 10);
    ev.lookups = parseInt(f[10], 10);
  }
  if (f.length >= 14) {
    ev.ramBlobs = parseInt(f[11], 10);
    ev.fileBlobs = parseInt(f[12], 10);
    ev.fileMb = parseFloat(f[13]);
  }
  if (f.length >= 15) ev.promptRead = parseInt(f[14], 10);
  if (f.length >= 16) ev.offloaded = parseInt(f[15], 10);
  for (let i = 16; i < f.length; i++) {
    const eq = f[i].indexOf("=");
    if (eq > 0) {
      const k = f[i].slice(0, eq),
        v = f[i].slice(eq + 1);
      if (
        (k === "chunk" || k === "experts_streamed") &&
        !isNaN(parseInt(v, 10))
      )
        ev[k] = parseInt(v, 10);
    }
  }
  return ev;
}

function parseReady(
  line: string,
): { maxContext: number; flags: string[] } | null {
  const f = line.split(/\s+/);
  if (f[0] !== "READY" || !/^\d+$/.test(f[1])) return null;
  return { maxContext: parseInt(f[1], 10), flags: f.slice(2) };
}

function samplingKeys(sampling: Record<string, unknown>, hy4 = false): string {
  let keys = "";
  const t = sampling.temperature;
  if (typeof t === "number" && t > 0.0) keys += ` temperature=${String(t)}`;
  const tp = sampling.top_p;
  if (typeof tp === "number" && tp < 1.0) keys += ` top_p=${String(tp)}`;
  const tk = sampling.top_k;
  if (typeof tk === "number" && !Number.isInteger(tk) === false && tk >= 0) {
    const v = Math.max(1, Math.min(64, Math.round(tk)));
    keys += ` top_k=${String(v)}`;
  }
  const mp = sampling.min_p;
  if (typeof mp === "number" && mp > 0.0 && mp <= 1.0)
    keys += ` min_p=${String(mp)}`;
  const rp = sampling.repetition_penalty;
  const pf = sampling.frequency_penalty;
  const pp = sampling.presence_penalty;
  if (typeof rp === "number" && rp !== 1.0)
    keys += ` penalty_repeat=${String(rp)}`;
  if (typeof pf === "number" && pf !== 0.0)
    keys += ` penalty_freq=${String(pf)}`;
  if (typeof pp === "number" && pp !== 0.0)
    keys += ` penalty_present=${String(pp)}`;
  if (
    (typeof rp === "number" && rp !== 1.0) ||
    (typeof pf === "number" && pf !== 0.0) ||
    (typeof pp === "number" && pp !== 0.0)
  ) {
    const pln = sampling.penalty_last_n as number;
    keys += ` penalty_last_n=${typeof pln === "number" && pln > 0 ? String(Math.round(pln)) : "64"}`;
  }
  const seed = sampling.seed;
  if (typeof seed === "number" && !Number.isInteger(seed) === false && seed > 0)
    keys += ` seed=${String(seed)}`;
  return keys;
}

function parseLine(line: string): EngineEvent | null {
  if (line.startsWith("T ")) {
    const id = parseInt(line.slice(2), 10);
    return isNaN(id) ? null : { type: "token", id };
  }
  if (line.startsWith("PP ")) {
    const f = line.split(/\s+/);
    if (
      f.length >= 4 &&
      !isNaN(parseInt(f[1], 10)) &&
      !isNaN(parseInt(f[2], 10))
    ) {
      const ev: EngineEvent = {
        type: "pp",
        readTokens: parseInt(f[1], 10),
        totalTokens: parseInt(f[2], 10),
      };
      if (f.length >= 5) ev.ms = parseFloat(f[3]);
      if (f.length >= 6) ev.tokS = parseFloat(f[4]);
      return ev;
    }
  }
  if (line.startsWith("RESUME ")) {
    const t = parseInt(line.split(/\s+/)[1], 10);
    return !isNaN(t) ? { type: "resume", tokens: t } : null;
  }
  if (line.startsWith("DONE")) {
    return { ...parseDone(line.split(/\s+/)), type: "done" } as EngineEvent;
  }
  if (line.startsWith("BADM ")) {
    const fields = line.split(/\s+/);
    const ev: any = { ...parseDone(fields), type: "badm" };
    if (fields.length >= 3) ev.slot = parseInt(fields[1], 10);
    return ev;
  }
  if (line.startsWith("ERR "))
    return { type: "err", message: line.slice(4).trim() };
  return null;
}

export class StrataEngine {
  readonly proc: Bun.Process;
  maxContext = 0;
  canStop = false;
  canHold = false;
  canHoldBatch = false;
  info: Record<string, string | number> = {};
  processExited = false;
  turnDone = false;

  constructor(exe: string, args: string[] = [], opts?: { cwd?: string }) {
    this.proc = Bun.spawn([exe, "--serve", ...args], {
      stdin: "pipe",
      stdout: "pipe",
      stderr: "inherit",
      cwd: opts?.cwd,
    });
    // Start the unified event loop in the background
    this._loop();
  }

  alive(): boolean {
    return !this.processExited && this.proc.pid !== undefined;
  }

  private async _loop() {
    const reader = this.proc.stdout!.getReader();
    let buf = "";
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const text = new TextDecoder().decode(value);
        buf += text;
        // Process complete lines until buffer runs short
        for (;;) {
          const nl = buf.indexOf("\n");
          if (nl === -1) break;
          const line = buf.slice(0, nl).replace(/\r$/, "");
          buf = buf.slice(nl + 1);
          // Pre-Ready phase: only process INFO and READY lines
          if (!this.maxContext) {
            if (line.startsWith("INFO ")) {
              const parts = line.slice(5).split(/\s+/);
              for (const kv of parts) {
                const eq = kv.indexOf("=");
                if (eq > 0) {
                  const k = kv.slice(0, eq),
                    v = kv.slice(eq + 1);
                  (this.info as any)[k] = isNaN(parseInt(v, 10))
                    ? v
                    : parseInt(v, 10);
                }
              }
              continue;
            }
            const ready = parseReady(line);
            if (ready) {
              this.maxContext = ready.maxContext;
              this.canStop = ready.flags.includes("stop");
              this.canHold = ready.flags.includes("hold");
              this.canHoldBatch = ready.flags.includes("holdb");
              // Fall through to event parsing for the READY line too
            } else {
              // Unknown pre-Ready line — skip it
              continue;
            }
          }
          // Post-Ready: parse protocol line into an event
          const ev = parseLine(line);
          if (ev) {
            // turnDone is set by run() after yielding the final event
            this._enqueue(ev);
          }
        }
      }
    } finally {
      reader.releaseLock();
    }
    // EOF without DONE → eof event
    if (!this.processExited) {
      this.processExited = true;
      this._enqueue({ type: "eof" });
    }
  }

  private _events: EngineEvent[] = [];
  private _resolveNext: (() => void) | null = null;

  private _enqueue(ev: EngineEvent) {
    this._events.push(ev);
    if (this._resolveNext) {
      const r = this._resolveNext;
      this._resolveNext = null;
      r();
    }
  }

  private async _dequeue(): Promise<EngineEvent> {
    return new Promise((resolve) => {
      if (this._events.length > 0) {
        resolve(this._events.shift()!);
        return;
      }
      this._resolveNext = () => {
        resolve(this._events.shift()!);
      };
    });
  }

  /** Send GEN and stream events until DONE/BADM/ERR/EOF. */
  private async _drain(timeoutMs: number): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline && !this.turnDone && !this.processExited) {
      const ev = await this._dequeue();
      if (
        ev.type === "done" ||
        ev.type === "badm" ||
        ev.type === "err" ||
        ev.type === "eof"
      )
        break;
    }
    if (!this.turnDone && !this.processExited) {
      try {
        this.proc.kill("SIGKILL");
      } catch {
        /* already gone */
      }
    }
  }

  async *run(
    promptTokens: number[],
    maxNew: number,
    sampling: Record<string, unknown> = {},
    signal?: AbortSignal,
  ): AsyncGenerator<EngineEvent> {
    const keys = samplingKeys(sampling);
    const cmd = `GEN ${maxNew}${keys} ${promptTokens.join(",")}`;
    if (this.processExited) return; // prevent writing to dead process
    this.turnDone = false;
    this.proc.stdin!.write(cmd + "\n");

    if (signal) {
      signal.addEventListener(
        "abort",
        () => {
          this.proc.stdin!.write("STOP\n");
        },
        { once: true },
      );
    }
    // try { await w.write(new TextEncoder().encode(cmd + "\n")); } finally { w.releaseLock(); }

    // Handle cancellation via STOP with drain control
    if (signal) {
      signal.addEventListener(
        "abort",
        () => {
          const sw = this.proc.stdin!.getWriter();
          sw.write(new TextEncoder().encode("STOP\n"))
            .then(() => sw.releaseLock())
            .catch(() => {});
        },
        { once: true },
      );
    }

    // Drain events from the queue
    try {
      while (!this.turnDone && !this.processExited) {
        const ev = await this._dequeue();
        if (
          ev.type === "done" ||
          ev.type === "badm" ||
          ev.type === "err" ||
          ev.type === "eof"
        ) {
          this.turnDone = true;
          break;
        }
        yield ev;
      }
    } finally {
      // If we're still running (e.g., aborted mid-stream), do a controlled drain
      if (!this.turnDone && !this.processExited) {
        await this._drain(DRAIN_TIMEOUT_S * 1000);
      }
    }
  }

  stop(): void {
    this.proc.stdin!.write("STOP\n");
  }

  /** Decode a list of token IDs into text using the codec worker. */
  private _codec: CodecHandle | undefined;

  setCodec(c: CodecHandle): void {
    this._codec = c;
  }

  async decode(ids: number[]): Promise<string> {
    if (!this._codec) return "";
    const result: any = await codecCall(this._codec, "decode", { ids });
    return result?.text ?? "";
  }

  async quit(): Promise<void> {
    this.proc.stdin!.write("QUIT\n");
    this.proc.stdin!.end();
    try {
      await this.proc.exited;
    } catch {
      /* already exited */
    }
  }
}
