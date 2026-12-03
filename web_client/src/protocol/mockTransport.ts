import { decodeValue, parseFrame, type DecodedArray } from "./decode";
import { TransportError, type DownloadBody, type DownloadOffer, type EventHandlers, type Transport } from "./transport";
import type {
  EngineState,
  Envelope,
  FailedEnvelope,
  Hello,
  JobEndEnvelope,
  JobEnvelope,
  Registry,
  Script,
  ServerEvent,
  ShutdownEnvelope,
  StopResult,
} from "./types";

// A recorded request/response pair (web_client/fixtures/<name>.json). A job
// fixture also carries "final": the data of the job_end event the server
// sends when the job ends.
export interface Fixture {
  request: { method: string; path: string; body?: { name: string; args: Record<string, unknown> } };
  response: unknown;
  final?: JobEndEnvelope;
}

export interface MockRequest {
  method: string;
  path: string;
  body?: unknown;
}

export interface MockOptions {
  // When set, a submitted job ends by itself after this many milliseconds;
  // when null (tests), it ends on finishJob().
  jobDelayMs?: number | null;
  // The engine state to start from; the recorded /api/state when absent.
  state?: EngineState;
}

function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const ka = Object.keys(a as object);
  const kb = Object.keys(b as object);
  if (ka.length !== kb.length) return false;
  return ka.every((k) => deepEqual((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k]));
}

// Commands whose recorded answer stands for any call of them: the client's
// save of the active preference profile carries the viewer's whole
// preferences and layout, which differ in every test; the answer only says
// where they were saved.
const ANY_ARGS: ReadonlySet<string> = new Set(["prefs.save"]);

function copy<T>(v: T): T {
  return JSON.parse(JSON.stringify(v)) as T;
}

// Replays recorded fixtures through the Transport interface, for tests and
// for working without a server. It answers only requests that were
// recorded, exactly (command name and arguments); any other request gets a
// failed envelope that says no fixture was recorded for it. The engine state
// it reports is the state carried by the last answer it gave.
export class MockTransport implements Transport {
  readonly label = "mock transport (recorded fixtures)";
  readonly requests: MockRequest[] = [];
  private current: EngineState;
  private handlers: EventHandlers | null = null;
  private pending: Fixture | null = null;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private readonly jobDelayMs: number | null;

  constructor(
    private readonly fixtures: Record<string, Fixture>,
    private readonly frames: Record<string, ArrayBuffer>,
    opts: MockOptions = {},
  ) {
    this.jobDelayMs = opts.jobDelayMs ?? null;
    this.current = opts.state !== undefined ? copy(opts.state) : (this.get("/api/state") as EngineState);
  }

  private find(pred: (f: Fixture) => boolean): Fixture | undefined {
    return Object.values(this.fixtures).find(pred);
  }

  private get(path: string): unknown {
    this.requests.push({ method: "GET", path });
    const f = this.find((x) => x.request.method === "GET" && x.request.path === path);
    if (f === undefined) throw new TransportError(`mock: no recorded fixture for GET ${path}`, 404);
    return decodeValue(copy(f.response));
  }

  private unrecorded(path: string, name: string, args: Record<string, unknown>): FailedEnvelope {
    return {
      ok: false,
      kind: "failed",
      command: name,
      type: "MockTransport",
      message: `no recorded fixture for POST ${path} ${name} ${JSON.stringify(args)}; the mock replays only recorded requests`,
    };
  }

  private match(path: string, name: string, args: Record<string, unknown>): Fixture | undefined {
    return this.find(
      (x) =>
        x.request.method === "POST" &&
        x.request.path === path &&
        x.request.body?.name === name &&
        (ANY_ARGS.has(name) || deepEqual(x.request.body?.args ?? {}, args)),
    );
  }

  // A query reads only, and a setting that writes a file (the viewer's
  // preference profiles) changes nothing the session's state holds: the
  // state either carries is the recording's, not this mock's. A session
  // setting (session.set_options) changes the state's options, so its
  // recorded state is taken as any command's is.
  private keepsState(name: string): boolean {
    const reg = this.find((x) => x.request.method === "GET" && x.request.path === "/api/registry");
    const cmds = (reg?.response as Registry | undefined)?.commands ?? [];
    return cmds.some((c) => c.name === name && (c.query || (c.setting === true && c.effect)));
  }

  private emit(ev: ServerEvent): void {
    this.handlers?.onEvent(ev);
  }

  private adopt(state: EngineState | undefined): void {
    if (state === undefined) return;
    this.current = state;
    this.emit({ event: "state", data: copy(state) });
  }

  async hello(): Promise<Hello> {
    return this.get("/api/hello") as Hello;
  }

  async registry(): Promise<Registry> {
    return this.get("/api/registry") as Registry;
  }

  async state(): Promise<EngineState> {
    this.requests.push({ method: "GET", path: "/api/state" });
    return copy(this.current);
  }

  async script(): Promise<Script> {
    return this.get("/api/script") as Script;
  }

  async command(name: string, args: Record<string, unknown>): Promise<Envelope> {
    this.requests.push({ method: "POST", path: "/api/command", body: { name, args } });
    const f = this.match("/api/command", name, args);
    if (f === undefined) return this.unrecorded("/api/command", name, args);
    const env = decodeValue(copy(f.response)) as Envelope;
    if (!env.ok) return env;
    // A query or a preference write changes no state: its recorded state
    // belongs to the moment it was recorded, so the mock answers with its own
    // current state instead.
    if (this.keepsState(name)) {
      if (env.state !== undefined) env.state = copy(this.current);
      return env;
    }
    this.adopt(env.state);
    return env;
  }

  async job(name: string, args: Record<string, unknown>): Promise<JobEnvelope> {
    this.requests.push({ method: "POST", path: "/api/job", body: { name, args } });
    const f = this.match("/api/job", name, args);
    if (f === undefined) return this.unrecorded("/api/job", name, args);
    this.pending = f;
    if (this.jobDelayMs !== null) this.timer = setTimeout(() => this.finishJob(), this.jobDelayMs);
    return decodeValue(copy(f.response)) as JobEnvelope;
  }

  // Ends the submitted job as recorded: the job_end event whose data is the
  // fixture's "final" envelope (it carries the state after the job).
  finishJob(): void {
    const f = this.pending;
    this.pending = null;
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    if (f?.final === undefined) return;
    const final = decodeValue(copy(f.final)) as JobEndEnvelope;
    this.current = final.state;
    this.emit({ event: "job_end", data: final });
  }

  // Ends the submitted job as stopped, with a job_end of the mock's own
  // making (no stop was recorded): no result, the state unchanged. Returns
  // the job's name, or null when none was running.
  private endStopped(reason: string): string | null {
    const f = this.pending;
    if (f === null) return null;
    this.pending = null;
    if (this.timer !== null) clearTimeout(this.timer);
    this.timer = null;
    const name = f.request.body?.name ?? "job";
    this.emit({
      event: "job_end",
      data: {
        ok: true,
        command: name,
        job: { name, status: "stopped", stop_reason: reason, error: null, progress: {} },
        state: copy(this.current),
      },
    });
    return name;
  }

  async stopJob(): Promise<StopResult> {
    this.requests.push({ method: "POST", path: "/api/job/stop" });
    return { stopped: this.endStopped("stopped from the client (mock transport)") !== null };
  }

  // Answers as the server's shutdown route does (its wording is copied
  // here; no quit was recorded): a refusal naming the running job unless
  // forced; otherwise the job is stopped, every stream gets the shutdown
  // event, and the answer names the stopped job.
  async shutdown(force: boolean): Promise<ShutdownEnvelope> {
    this.requests.push({ method: "POST", path: "/api/shutdown", body: { force } });
    const running = this.pending?.request.body?.name ?? null;
    if (running !== null && !force) {
      return {
        ok: false,
        kind: "refused",
        command: "shutdown",
        message: `shutdown: ${running} is running; quitting stops it (send force: true), or wait for it to end`,
      };
    }
    const stopped = this.endStopped("the server is shutting down");
    this.emit({ event: "shutdown", data: { text: `the ion_gym server is shutting down${stopped ? ` (stopped ${stopped})` : ""}` } });
    return { ok: true, command: "shutdown", stopped_job: stopped };
  }

  // The server serves downloads (GET /api/download/<token>): an unknown
  // token answers 404, so the probe finds the route served.
  async downloadsRefused(): Promise<string | null> {
    this.requests.push({ method: "GET", path: "/api/download/probe" });
    return null;
  }

  // A link of the mock's own making (no download was recorded): a file
  // inside the recorded folders gets one, as the server's would.
  async offerDownload(path: string): Promise<DownloadOffer> {
    this.requests.push({ method: "POST", path: "/api/download", body: { path } });
    const filename = path.split("/").pop() ?? path;
    return { ok: true, url: `/api/download/mock-${this.requests.length}`, filename, n_bytes: 0, expires_s: 300 };
  }

  // Records the link the browser would follow (tests read it).
  followDownload(url: string, filename: string): void {
    this.requests.push({ method: "GET", path: url, body: { filename } });
  }

  // The bytes a fetched download link streams, by link (no download is
  // recorded: a test sets the chunks it wants counted); an unknown link is
  // refused as the server refuses a used one.
  readonly downloadChunks = new Map<string, Uint8Array[]>();

  async fetchDownload(url: string, signal: AbortSignal): Promise<DownloadBody> {
    this.requests.push({ method: "GET", path: url, body: { fetched: true } });
    const chunks = this.downloadChunks.get(url);
    if (chunks === undefined) throw new TransportError(`/api/download: no such download: the link is unknown or was used already (mock: no chunks set for ${url})`, 404);
    let i = 0;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (signal.aborted) {
          controller.error(new DOMException("stopped", "AbortError"));
          return;
        }
        const next = chunks[i];
        i += 1;
        if (next === undefined) controller.close();
        else controller.enqueue(next);
      },
    });
    return { total: chunks.reduce((n, c) => n + c.byteLength, 0), body };
  }

  // A recorded upload answers the same file names, in the same order (the
  // fixture's request body is {files: [names]}); any other is unrecorded.
  async upload(files: File[]): Promise<Envelope> {
    const names = files.map((f) => f.name);
    this.requests.push({ method: "POST", path: "/api/upload", body: names });
    const f = this.find((x) => x.request.method === "POST" && x.request.path === "/api/upload" && deepEqual((x.request.body as { files?: unknown } | undefined)?.files, names));
    if (f === undefined) return this.unrecorded("/api/upload", "deck.load_json", { files: names });
    const env = decodeValue(copy(f.response)) as Envelope;
    if (env.ok) this.adopt(env.state);
    return env;
  }

  async array(id: string): Promise<DecodedArray> {
    this.requests.push({ method: "GET", path: `/api/array/${id}` });
    const frame = this.frames[id];
    if (frame === undefined) throw new TransportError(`mock: array '${id}': no recorded frame`, 404);
    return parseFrame(frame.slice(0));
  }

  events(handlers: EventHandlers): () => void {
    this.handlers = handlers;
    handlers.onConnection("mock");
    return () => {
      this.handlers = null;
    };
  }

  // Sends the recorded event sequence (fixtures/events.json), in order.
  replayRecordedEvents(): void {
    const evs = this.get("/api/events") as ServerEvent[];
    for (const ev of evs) this.push(ev);
  }

  // Sends one event as the server would (tests).
  push(ev: ServerEvent): void {
    if (ev.event === "state") this.current = ev.data;
    if (ev.event === "job_end") this.current = ev.data.state;
    this.emit(ev);
  }
}
