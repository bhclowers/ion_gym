import { parseFrame, parseJson, type DecodedArray } from "./decode";
import { SseParser } from "./sse";
import { TransportError, isEnvelope, type DownloadBody, type DownloadOffer, type EventHandlers, type Transport } from "./transport";
import type {
  EngineState,
  Envelope,
  Hello,
  JobEnvelope,
  Registry,
  Script,
  ServerEvent,
  ShutdownEnvelope,
  StopResult,
} from "./types";

// Reads the access token from the address fragment ("#t=<token>") once and
// removes the fragment from the address bar, so it is neither bookmarked nor
// shown. The token then lives only in memory.
export function takeTokenFromLocation(loc: Location, hist: History): string | null {
  const hash = loc.hash.startsWith("#") ? loc.hash.slice(1) : loc.hash;
  if (hash === "") return null;
  const token = new URLSearchParams(hash).get("t");
  if (token === null || token === "") return null;
  hist.replaceState(hist.state, "", loc.pathname + loc.search);
  return token;
}

const RECONNECT_MS = [500, 1000, 2000, 5000, 10000];

// The transport to a running ion_gym server: plain fetch with the token in
// an Authorization header on every /api/ request.
export class HttpTransport implements Transport {
  readonly label = "ion_gym server";

  constructor(
    private readonly token: string,
    private readonly base: string = "",
  ) {}

  private headers(extra: Record<string, string> = {}): Record<string, string> {
    return { Authorization: `Bearer ${this.token}`, ...extra };
  }

  private async send(path: string, init: RequestInit = {}): Promise<Response> {
    try {
      return await fetch(this.base + path, {
        ...init,
        headers: { ...this.headers(), ...((init.headers as Record<string, string>) ?? {}) },
        credentials: "omit",
        cache: "no-store",
      });
    } catch (e) {
      throw new TransportError(`no answer from the server for ${path}: ${String(e)}`, null);
    }
  }

  private async bodyText(res: Response, path: string): Promise<string> {
    try {
      return await res.text();
    } catch (e) {
      throw new TransportError(`${path}: the answer could not be read: ${String(e)}`, res.status);
    }
  }

  // A JSON answer to a GET (or to stop): only 200 carries data; any other
  // status is a TransportError carrying the server's own text.
  private async getJson(path: string, init: RequestInit = {}): Promise<unknown> {
    const res = await this.send(path, init);
    const text = await this.bodyText(res, path);
    if (!res.ok) throw new TransportError(`${path}: HTTP ${res.status}: ${messageOf(text)}`, res.status);
    try {
      return parseJson(text);
    } catch (e) {
      throw new TransportError(`${path}: the answer is not protocol JSON: ${String(e)}`, res.status);
    }
  }

  // An envelope answer (command, job, upload): 200, 422 and 500 all carry
  // an envelope; anything else, or a body that is not one, is a
  // TransportError.
  private async envelope(path: string, init: RequestInit): Promise<unknown> {
    const res = await this.send(path, init);
    const text = await this.bodyText(res, path);
    let body: unknown;
    try {
      body = parseJson(text);
    } catch (e) {
      throw new TransportError(`${path}: HTTP ${res.status}: the answer is not protocol JSON: ${String(e)}`, res.status);
    }
    if (!isEnvelope(body)) {
      throw new TransportError(`${path}: HTTP ${res.status}: ${messageOf(text)}`, res.status);
    }
    return body;
  }

  hello(): Promise<Hello> {
    return this.getJson("/api/hello") as Promise<Hello>;
  }

  registry(): Promise<Registry> {
    return this.getJson("/api/registry") as Promise<Registry>;
  }

  state(): Promise<EngineState> {
    return this.getJson("/api/state") as Promise<EngineState>;
  }

  script(): Promise<Script> {
    return this.getJson("/api/script") as Promise<Script>;
  }

  command(name: string, args: Record<string, unknown>): Promise<Envelope> {
    return this.envelope("/api/command", jsonPost({ name, args })) as Promise<Envelope>;
  }

  job(name: string, args: Record<string, unknown>): Promise<JobEnvelope> {
    return this.envelope("/api/job", jsonPost({ name, args })) as Promise<JobEnvelope>;
  }

  stopJob(): Promise<StopResult> {
    return this.getJson("/api/job/stop", { method: "POST" }) as Promise<StopResult>;
  }

  upload(files: File[]): Promise<Envelope> {
    const form = new FormData();
    for (const f of files) form.append(f.name.toLowerCase().endsWith(".json") ? "deck" : "meshes", f, f.name);
    return this.envelope("/api/upload", { method: "POST", body: form }) as Promise<Envelope>;
  }

  shutdown(force: boolean): Promise<ShutdownEnvelope> {
    return this.envelope("/api/shutdown", jsonPost({ force })) as Promise<ShutdownEnvelope>;
  }

  // A server that serves no downloads answers 501 with its reason; any
  // other answer to an unknown token (404) means the route is served.
  async downloadsRefused(): Promise<string | null> {
    const path = "/api/download/probe";
    const res = await this.send(path);
    return res.status === 501 ? messageOf(await this.bodyText(res, path)) : null;
  }

  offerDownload(path: string): Promise<DownloadOffer> {
    return this.envelope("/api/download", jsonPost({ path })) as Promise<DownloadOffer>;
  }

  // A link the browser follows itself: a download link carries its own
  // one-use token, so no header is needed (nor could a link send one).
  followDownload(url: string, filename: string): void {
    const a = document.createElement("a");
    a.href = this.base + url;
    a.download = filename;
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // The link fetched as a stream, with no Authorization header (the link's
  // own token is its authorization, as when the browser follows it).
  async fetchDownload(url: string, signal: AbortSignal): Promise<DownloadBody> {
    let res: Response;
    try {
      res = await fetch(this.base + url, { credentials: "omit", cache: "no-store", signal });
    } catch (e) {
      if (signal.aborted) throw e;
      throw new TransportError(`no answer from the server for the download: ${String(e)}`, null);
    }
    if (!res.ok || res.body === null) {
      throw new TransportError(messageOf(await this.bodyText(res, "/api/download")), res.status);
    }
    const length = res.headers.get("Content-Length");
    const total = length !== null && /^\d+$/.test(length) ? Number(length) : null;
    return { total, body: res.body };
  }

  async array(id: string): Promise<DecodedArray> {
    const path = `/api/array/${encodeURIComponent(id)}`;
    const res = await this.send(path);
    if (!res.ok) throw new TransportError(`${path}: HTTP ${res.status}: ${messageOf(await this.bodyText(res, path))}`, res.status);
    return parseFrame(await res.arrayBuffer());
  }

  events(handlers: EventHandlers): () => void {
    const stream = new EventStream(this.base, this.headers({ Accept: "text/event-stream" }), handlers);
    stream.start();
    return () => stream.close();
  }
}

function jsonPost(body: unknown): RequestInit {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

// The server's refusal text, when the body is {message: ...}; else the body.
function messageOf(text: string): string {
  try {
    const o = JSON.parse(text) as unknown;
    if (typeof o === "object" && o !== null && typeof (o as Record<string, unknown>)["message"] === "string") {
      return (o as Record<string, string>)["message"] as string;
    }
  } catch {
    // not JSON: the text itself is the message
  }
  return text.trim() === "" ? "(empty answer)" : text.trim();
}

class EventStream {
  private controller: AbortController | null = null;
  private closed = false;
  private attempt = 0;
  private opened = false;

  constructor(
    private readonly base: string,
    private readonly headers: Record<string, string>,
    private readonly handlers: EventHandlers,
  ) {}

  start(): void {
    void this.run();
  }

  close(): void {
    this.closed = true;
    this.controller?.abort();
    this.handlers.onConnection("closed");
  }

  private async run(): Promise<void> {
    while (!this.closed) {
      this.handlers.onConnection("connecting");
      try {
        await this.readOnce();
      } catch (e) {
        if (this.closed) return;
        this.handlers.onEvent({ event: "log", data: { text: `event stream: ${String(e)}` } });
      }
      if (this.closed) return;
      this.handlers.onConnection("closed");
      const wait = RECONNECT_MS[Math.min(this.attempt, RECONNECT_MS.length - 1)] ?? 10000;
      this.attempt += 1;
      await new Promise((r) => setTimeout(r, wait));
    }
  }

  private async readOnce(): Promise<void> {
    this.controller = new AbortController();
    const res = await fetch(this.base + "/api/events", {
      headers: this.headers,
      signal: this.controller.signal,
      credentials: "omit",
      cache: "no-store",
    });
    if (!res.ok || res.body === null) {
      throw new Error(`/api/events: HTTP ${res.status}: ${messageOf(await res.text())}`);
    }
    if (this.opened) this.handlers.onReconnect();
    this.opened = true;
    this.attempt = 0;
    this.handlers.onConnection("open");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    const parser = new SseParser();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      for (const raw of parser.feed(decoder.decode(value, { stream: true }))) {
        this.handlers.onEvent({ event: raw.event, data: parseJson(raw.data) } as ServerEvent);
        // The server is exiting: the stream ends for good, with no reconnect.
        if (raw.event === "shutdown") {
          this.closed = true;
          this.controller?.abort();
          this.handlers.onConnection("closed");
          return;
        }
      }
    }
  }
}
