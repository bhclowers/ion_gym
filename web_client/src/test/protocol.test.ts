import { describe, expect, it, vi } from "vitest";
import { ArrayRef, BytesRef, ProtocolError, decodeValue, parseFrame, type WireDtype } from "../protocol/decode";
import { recordedFixtures, recordedFrames } from "../protocol/fixtures";
import { HttpTransport, takeTokenFromLocation } from "../protocol/httpTransport";
import { SseParser } from "../protocol/sse";
import { TransportError, checkProtocol, type Transport } from "../protocol/transport";

function collectRefs(v: unknown, out: ArrayRef[] = []): ArrayRef[] {
  if (v instanceof ArrayRef) out.push(v);
  else if (Array.isArray(v)) v.forEach((x) => collectRefs(x, out));
  else if (typeof v === "object" && v !== null) Object.values(v).forEach((x) => collectRefs(x, out));
  return out;
}

function makeFrame(header: Record<string, unknown>, data: ArrayBufferView): ArrayBuffer {
  const h = new TextEncoder().encode(JSON.stringify(header));
  const buf = new ArrayBuffer(4 + h.length + data.byteLength);
  new DataView(buf).setUint32(0, h.length, true);
  new Uint8Array(buf, 4, h.length).set(h);
  new Uint8Array(buf, 4 + h.length).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  return buf;
}

describe("decodeValue", () => {
  it("turns $num tokens into NaN and the infinities, at any depth", () => {
    const v = decodeValue({ a: { $num: "NaN" }, b: [{ $num: "Infinity" }, { c: { $num: "-Infinity" } }], d: 1.5 }) as {
      a: number;
      b: [number, { c: number }];
      d: number;
    };
    expect(Number.isNaN(v.a)).toBe(true);
    expect(v.b[0]).toBe(Number.POSITIVE_INFINITY);
    expect(v.b[1].c).toBe(Number.NEGATIVE_INFINITY);
    expect(v.d).toBe(1.5);
  });

  it("refuses an unknown $num token by name", () => {
    expect(() => decodeValue({ $num: "nan" })).toThrow(ProtocolError);
    expect(() => decodeValue({ $num: "nan" })).toThrow(/unknown \$num token "nan"/);
  });

  it("turns $bytes into a BytesRef and leaves look-alikes with more keys alone", () => {
    expect(decodeValue({ $bytes: 12 })).toEqual(new BytesRef(12));
    expect(decodeValue({ $num: "NaN", other: 1 })).toEqual({ $num: "NaN", other: 1 });
  });

  it("leaves a Plotly typed array as it is", () => {
    const p = { dtype: "f8", bdata: "AAAAAAAA8D8=" };
    expect(decodeValue({ x: p })).toEqual({ x: p });
  });

  it("decodes every $array reference in the analysis.plot fixture with its unit", () => {
    const env = decodeValue(recordedFixtures["analysis_plot"]?.response) as { result: unknown };
    const refs = collectRefs(env.result);
    expect(refs.map((r) => r.id).sort()).toEqual(["a1", "a2", "a3", "a4", "a5", "a6"]);
    for (const r of refs) {
      expect(r.dtype).toBe("f8");
      expect(r.unit).toBe("mm");
      expect(r.shape).toHaveLength(1);
    }
  });

  it("refuses an $array reference with an unknown dtype", () => {
    expect(() => decodeValue({ $array: "a9", shape: [2], dtype: "c16", unit: null })).toThrow(/unknown dtype "c16"/);
  });
});

describe("parseFrame", () => {
  const plotRefs = collectRefs((decodeValue(recordedFixtures["analysis_plot"]?.response) as { result: unknown }).result);

  // Every $array reference in every recorded fixture, by id; the recorder
  // numbers arrays across the whole recording, so an id names one array.
  const allRefs = new Map<string, ArrayRef>();
  for (const [name, f] of Object.entries(recordedFixtures)) {
    for (const r of collectRefs(decodeValue(f))) {
      const seen = allRefs.get(r.id);
      if (seen !== undefined && JSON.stringify([seen.shape, seen.dtype, seen.unit]) !== JSON.stringify([r.shape, r.dtype, r.unit])) {
        throw new Error(`array ${r.id} is referenced with two descriptions (fixture ${name})`);
      }
      allRefs.set(r.id, r);
    }
  }

  it("reads every recorded frame in fixtures/arrays, one per $array reference the fixtures hold", () => {
    const ids = Object.keys(recordedFrames).sort();
    expect(ids.length).toBeGreaterThan(0);
    expect(ids).toEqual([...allRefs.keys()].sort());
    expect(plotRefs.every((r) => ids.includes(r.id))).toBe(true);
    for (const id of ids) {
      const { header, data } = parseFrame((recordedFrames[id] as ArrayBuffer).slice(0));
      const ref = allRefs.get(id);
      expect(header.id).toBe(id);
      expect(header.dtype, id).toBe(ref?.dtype);
      expect(header.unit, id).toBe(ref?.unit);
      expect(header.order).toBe("C");
      expect(header.shape, id).toEqual(ref?.shape);
      expect(data.length, id).toBe(ref?.length);
      if (header.dtype === "f8") {
        expect(data).toBeInstanceOf(Float64Array);
        expect(Array.from(data as Float64Array).every(Number.isFinite), id).toBe(true);
      }
    }
  });

  it("views every recorded frame in place: elements start 8-byte aligned in the fetched buffer", () => {
    for (const [id, frame] of Object.entries(recordedFrames)) {
      const buf = frame.slice(0);
      const headerLength = new DataView(buf).getUint32(0, true);
      const { data } = parseFrame(buf);
      expect(data.buffer, id).toBe(buf);
      expect(data.byteOffset, id).toBe(4 + headerLength);
      expect(data.byteOffset % 8, id).toBe(0);
    }
  });

  it("reads the first recorded value exactly (a1 starts at 1.0 mm)", () => {
    const { data } = parseFrame((recordedFrames["a1"] as ArrayBuffer).slice(0));
    expect(data[0]).toBe(1.0);
  });

  const cases: [WireDtype, ArrayBufferView, (d: unknown) => unknown[]][] = [
    ["f8", new Float64Array([1.5, -2.25, 1e-300]), (d) => Array.from(d as Float64Array)],
    ["f4", new Float32Array([1.5, -2.25]), (d) => Array.from(d as Float32Array)],
    ["i8", new BigInt64Array([1n, -(2n ** 62n)]), (d) => Array.from(d as BigInt64Array)],
    ["i4", new Int32Array([7, -2147483648]), (d) => Array.from(d as Int32Array)],
    ["i2", new Int16Array([3, -32768]), (d) => Array.from(d as Int16Array)],
    ["u1", new Uint8Array([0, 255, 9]), (d) => Array.from(d as Uint8Array)],
  ];
  for (const [dtype, data, list] of cases) {
    it(`maps ${dtype} onto its typed array, aligned or not`, () => {
      const n = (data as unknown as { length: number }).length;
      for (const pad of ["", " ", "  ", "   "]) {
        const header = { id: "x", shape: [n], dtype, unit: pad === "" ? "V" : null, order: "C", provenance: pad };
        const out = parseFrame(makeFrame(header, data));
        expect(list(out.data)).toEqual(list(data));
        expect(out.header.unit).toBe(pad === "" ? "V" : null);
      }
    });
  }

  it("refuses a frame whose bytes do not match its shape", () => {
    const f = makeFrame({ id: "x", shape: [3], dtype: "f8", unit: null, order: "C", provenance: null }, new Float64Array([1, 2]));
    expect(() => parseFrame(f)).toThrow(/16 data bytes, but shape \[3\] of f8 needs 24/);
  });

  it("refuses a frame too short to hold its header", () => {
    const f = new ArrayBuffer(8);
    new DataView(f).setUint32(0, 100, true);
    expect(() => parseFrame(f)).toThrow(/runs past the frame/);
  });
});

describe("SseParser", () => {
  it("assembles events across chunk boundaries and line endings", () => {
    const p = new SseParser();
    const out = [
      ...p.feed("event: st"),
      ...p.feed('ate\ndata: {"a":'),
      ...p.feed("1}\r\n\r"),
      ...p.feed("\n: a comment\nevent: log\ndata: line one\ndata: line two\n\n"),
      ...p.feed("data: no name\n\n"),
    ];
    expect(out).toEqual([
      { event: "state", data: '{"a":1}' },
      { event: "log", data: "line one\nline two" },
      { event: "message", data: "no name" },
    ]);
  });
});

describe("checkProtocol", () => {
  const stub = (protocol: number) => ({ hello: async () => ({ protocol, ion_gym: "999" }) }) as unknown as Transport;

  it("accepts protocol 1", async () => {
    await expect(checkProtocol(stub(1))).resolves.toEqual({ protocol: 1, ion_gym: "999" });
  });

  it("refuses another version by name", async () => {
    await expect(checkProtocol(stub(2))).rejects.toThrow(/protocol mismatch: this client speaks ion_gym web protocol 1, the server \(ion_gym 999\) speaks protocol 2/);
  });
});

describe("takeTokenFromLocation", () => {
  it("reads the token once and removes it from the address bar", () => {
    const replace = vi.fn();
    const loc = { hash: "#t=abc-DEF_123", pathname: "/", search: "" } as Location;
    const token = takeTokenFromLocation(loc, { state: null, replaceState: replace } as unknown as History);
    expect(token).toBe("abc-DEF_123");
    expect(replace).toHaveBeenCalledWith(null, "", "/");
  });

  it("returns null when there is no token and leaves the address alone", () => {
    const replace = vi.fn();
    expect(takeTokenFromLocation({ hash: "", pathname: "/", search: "" } as Location, { replaceState: replace } as unknown as History)).toBeNull();
    expect(replace).not.toHaveBeenCalled();
  });
});

describe("HttpTransport", () => {
  function fakeFetch(status: number, body: unknown) {
    return vi.fn(async () => ({
      ok: status >= 200 && status < 300,
      status,
      text: async () => (typeof body === "string" ? body : JSON.stringify(body)),
    }));
  }

  it("sends the token as a Bearer header and the command as JSON", async () => {
    const f = fakeFetch(200, recordedFixtures["drive_set_dc"]?.response);
    vi.stubGlobal("fetch", f);
    const env = await new HttpTransport("tok").command("drive.set_dc", { electrode: "centre", volts: 60 });
    expect(env.ok).toBe(true);
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/command");
    expect((init.headers as Record<string, string>)["Authorization"]).toBe("Bearer tok");
    expect(JSON.parse(init.body as string)).toEqual({ name: "drive.set_dc", args: { electrode: "centre", volts: 60 } });
    vi.unstubAllGlobals();
  });

  it("returns a refusal envelope from HTTP 422 as an envelope", async () => {
    vi.stubGlobal("fetch", fakeFetch(422, recordedFixtures["refusal_unknown_electrode"]?.response));
    const env = await new HttpTransport("tok").command("drive.set_dc", { electrode: "middle", volts: 1 });
    expect(env).toMatchObject({ ok: false, kind: "refused" });
    vi.unstubAllGlobals();
  });

  it("raises a TransportError naming the status for a 401", async () => {
    vi.stubGlobal("fetch", fakeFetch(401, { message: "missing or wrong token" }));
    const err = await new HttpTransport("bad").state().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(TransportError);
    expect((err as TransportError).status).toBe(401);
    expect((err as Error).message).toMatch(/HTTP 401: missing or wrong token/);
    vi.unstubAllGlobals();
  });
});
