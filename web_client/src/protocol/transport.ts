import type { DecodedArray } from "./decode";
import {
  PROTOCOL_VERSION,
  type ConnectionState,
  type EngineState,
  type Envelope,
  type Hello,
  type JobEnvelope,
  type Registry,
  type Script,
  type ServerEvent,
  type ShutdownEnvelope,
  type StopResult,
} from "./types";

// The answer to POST /api/download: the link, or the server's refusal.
export type DownloadOffer =
  | { ok: true; url: string; filename: string; n_bytes: number; expires_s: number }
  | { ok: false; kind: "refused" | "failed"; command: string; message: string };

// A download link fetched by the client itself (to write it where the
// person chose in the system's Save dialog): its length as the server
// states it (null when it states none) and its body, read as it arrives.
export interface DownloadBody {
  total: number | null;
  body: ReadableStream<Uint8Array>;
}

// A failure below the envelope level: no answer, an HTTP status the
// protocol does not wrap in an envelope (401, 403, 404, ...), or a body that
// is not the protocol's JSON. Shown to the user like a failed envelope.
export class TransportError extends Error {
  override name = "TransportError";
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
  }
}

export interface EventHandlers {
  onEvent: (ev: ServerEvent) => void;
  onConnection: (state: ConnectionState) => void;
  // Called after the stream reopens: events are not replayed, so the
  // client catches up with /api/state and /api/script.
  onReconnect: () => void;
}

export interface Transport {
  // What the status bar names as the engine connection.
  readonly label: string;
  hello(): Promise<Hello>;
  registry(): Promise<Registry>;
  state(): Promise<EngineState>;
  command(name: string, args: Record<string, unknown>): Promise<Envelope>;
  job(name: string, args: Record<string, unknown>): Promise<JobEnvelope>;
  stopJob(): Promise<StopResult>;
  script(): Promise<Script>;
  array(id: string): Promise<DecodedArray>;
  upload(files: File[]): Promise<Envelope>;
  // Quits the server (POST /api/shutdown); force stops a running job.
  shutdown(force: boolean): Promise<ShutdownEnvelope>;
  // Why the server serves no downloads (/api/download), in its own words;
  // null when it serves them.
  downloadsRefused(): Promise<string | null>;
  // A one-use download link for a file in the allowed folders (POST
  // /api/download), or the server's refusal.
  offerDownload(path: string): Promise<DownloadOffer>;
  // Has the browser follow a download link, saving the file under its name.
  followDownload(url: string, filename: string): void;
  // Fetches a download link as a stream (the link carries its own one-use
  // token); a refusal (an expired or used link) is a TransportError in the
  // server's words. `signal` stops it.
  fetchDownload(url: string, signal: AbortSignal): Promise<DownloadBody>;
  // Opens the event stream; returns the function that closes it.
  events(handlers: EventHandlers): () => void;
}

// The protocol check every connection starts with: a server speaking another
// version is refused by name.
export async function checkProtocol(transport: Transport): Promise<Hello> {
  const hello = await transport.hello();
  if (hello.protocol !== PROTOCOL_VERSION) {
    throw new TransportError(
      `protocol mismatch: this client speaks ion_gym web protocol ${PROTOCOL_VERSION}, ` +
        `the server (ion_gym ${String(hello.ion_gym)}) speaks protocol ${String(hello.protocol)}; ` +
        `use the client shipped with that server`,
      null,
    );
  }
  return hello;
}

export function isEnvelope(v: unknown): v is Envelope {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  if (typeof o["ok"] !== "boolean" || typeof o["command"] !== "string") return false;
  if (o["ok"]) return true;
  return (o["kind"] === "refused" || o["kind"] === "failed") && typeof o["message"] === "string";
}
