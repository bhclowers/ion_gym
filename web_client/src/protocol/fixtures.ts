// The recorded protocol fixtures (web_client/fixtures), bundled for the mock
// transport. Imported only by tests and by the development mock; the shipped
// client never imports this module.
import { MockTransport, type Fixture, type MockOptions } from "./mockTransport";

const jsonModules = import.meta.glob<unknown>("../../fixtures/*.json", { eager: true, import: "default" });
const binModules = import.meta.glob<string>("../../fixtures/arrays/*.bin", {
  eager: true,
  import: "default",
  query: "?inline",
});

function baseName(path: string, ext: string): string {
  const file = path.slice(path.lastIndexOf("/") + 1);
  return file.endsWith(ext) ? file.slice(0, -ext.length) : file;
}

function bytesOfDataUrl(url: string): ArrayBuffer {
  const comma = url.indexOf(",");
  if (!url.startsWith("data:") || comma < 0 || !url.slice(0, comma).endsWith(";base64")) {
    throw new Error(`fixture array is not an inline base64 data URL: ${url.slice(0, 40)}`);
  }
  const text = atob(url.slice(comma + 1));
  const out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
  return out.buffer;
}

export const recordedFixtures: Record<string, Fixture> = Object.fromEntries(
  Object.entries(jsonModules).map(([p, m]) => [baseName(p, ".json"), m as Fixture]),
);

export const recordedFrames: Record<string, ArrayBuffer> = Object.fromEntries(
  Object.entries(binModules).map(([p, url]) => [baseName(p, ".bin"), bytesOfDataUrl(url)]),
);

// `extra`: further request/response pairs (a test's own scenario), answered
// before the recorded ones.
export function createMockTransport(opts: MockOptions = {}, extra: Fixture[] = []): MockTransport {
  const mine = Object.fromEntries(extra.map((f, i) => [`extra_${i}`, f]));
  return new MockTransport({ ...mine, ...recordedFixtures }, recordedFrames, opts);
}
