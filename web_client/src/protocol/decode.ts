// Decoding of the wire forms the server writes (ion_gym.web.protocol):
//   {"$num": "NaN" | "Infinity" | "-Infinity"}  a number JSON cannot carry
//   {"$array": id, "shape", "dtype", "unit"}    a reference to a binary array
//   {"$bytes": n}                               bytes held by the server
//   {"$bytes": n, "$download": url, "filename", "expires_s"}
//                                               ... with a one-use download link
// and of the binary array frame served by GET /api/array/{id}.

export class ProtocolError extends Error {
  override name = "ProtocolError";
}

export const WIRE_DTYPES = ["f8", "f4", "i8", "i4", "i2", "u1"] as const;
export type WireDtype = (typeof WIRE_DTYPES)[number];

export type TypedArray =
  | Float64Array
  | Float32Array
  | BigInt64Array
  | Int32Array
  | Int16Array
  | Uint8Array;

const ITEM_SIZE: Record<WireDtype, number> = { f8: 8, f4: 4, i8: 8, i4: 4, i2: 2, u1: 1 };

// A reference to an array the server keeps; fetched with Transport.array(id).
export class ArrayRef {
  constructor(
    readonly id: string,
    readonly shape: number[],
    readonly dtype: WireDtype,
    readonly unit: string | null,
  ) {}

  get length(): number {
    return this.shape.reduce((a, b) => a * b, 1);
  }
}

// A one-use link to bytes the server holds for a download.
export interface DownloadLink {
  url: string;
  filename: string;
  expiresS: number;
}

// Bytes a command produced; the server holds them for a download, at the
// link it gives (null: it gave none).
export class BytesRef {
  constructor(
    readonly size: number,
    readonly download: DownloadLink | null = null,
  ) {}
}

function decodeBytes(v: Record<string, unknown>): BytesRef {
  const n = v["$bytes"];
  if (typeof n !== "number") throw new ProtocolError(`$bytes size is not a number: ${JSON.stringify(n)}`);
  if (!("$download" in v)) return new BytesRef(n);
  const url = v["$download"];
  const filename = v["filename"];
  const expires = v["expires_s"];
  if (typeof url !== "string" || typeof filename !== "string" || typeof expires !== "number") {
    throw new ProtocolError(`$bytes download is not {url, filename, expires_s}: ${JSON.stringify(v)}`);
  }
  return new BytesRef(n, { url, filename, expiresS: expires });
}

export function isWireDtype(x: unknown): x is WireDtype {
  return typeof x === "string" && (WIRE_DTYPES as readonly string[]).includes(x);
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function hasExactKeys(o: Record<string, unknown>, keys: string[]): boolean {
  const own = Object.keys(o);
  return own.length === keys.length && keys.every((k) => k in o);
}

function decodeNum(token: unknown): number {
  if (token === "NaN") return Number.NaN;
  if (token === "Infinity") return Number.POSITIVE_INFINITY;
  if (token === "-Infinity") return Number.NEGATIVE_INFINITY;
  throw new ProtocolError(
    `unknown $num token ${JSON.stringify(token)}; known: "NaN", "Infinity", "-Infinity"`,
  );
}

function decodeArrayRef(o: Record<string, unknown>): ArrayRef {
  const id = o["$array"];
  const shape = o["shape"];
  const dtype = o["dtype"];
  const unit = o["unit"];
  if (typeof id !== "string") throw new ProtocolError(`$array id is not a string: ${JSON.stringify(id)}`);
  if (!Array.isArray(shape) || !shape.every((n) => Number.isInteger(n) && n >= 0)) {
    throw new ProtocolError(`$array ${id}: shape is not a list of sizes: ${JSON.stringify(shape)}`);
  }
  if (!isWireDtype(dtype)) {
    throw new ProtocolError(`$array ${id}: unknown dtype ${JSON.stringify(dtype)}; known: ${WIRE_DTYPES.join(", ")}`);
  }
  if (unit !== null && typeof unit !== "string") {
    throw new ProtocolError(`$array ${id}: unit is neither text nor null`);
  }
  return new ArrayRef(id, shape as number[], dtype, unit);
}

// Walks a parsed JSON value and replaces the wire forms with their decoded
// values. A Plotly typed array ({dtype, bdata}) is left as it is.
export function decodeValue(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(decodeValue);
  if (!isPlainObject(v)) return v;
  if ("$num" in v && hasExactKeys(v, ["$num"])) return decodeNum(v["$num"]);
  if ("$bytes" in v && (hasExactKeys(v, ["$bytes"]) || hasExactKeys(v, ["$bytes", "$download", "filename", "expires_s"]))) {
    return decodeBytes(v);
  }
  if ("$array" in v && hasExactKeys(v, ["$array", "shape", "dtype", "unit"])) return decodeArrayRef(v);
  const out: Record<string, unknown> = {};
  for (const [k, x] of Object.entries(v)) out[k] = decodeValue(x);
  return out;
}

export function parseJson(text: string): unknown {
  return decodeValue(JSON.parse(text));
}

export interface ArrayHeader {
  id: string;
  shape: number[];
  dtype: WireDtype;
  unit: string | null;
  order: string;
  provenance: unknown;
}

export interface DecodedArray {
  header: ArrayHeader;
  data: TypedArray;
}

const LITTLE_ENDIAN_HOST = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

function viewOf(dtype: WireDtype, buf: ArrayBuffer, offset: number, n: number): TypedArray {
  switch (dtype) {
    case "f8":
      return new Float64Array(buf, offset, n);
    case "f4":
      return new Float32Array(buf, offset, n);
    case "i8":
      return new BigInt64Array(buf, offset, n);
    case "i4":
      return new Int32Array(buf, offset, n);
    case "i2":
      return new Int16Array(buf, offset, n);
    case "u1":
      return new Uint8Array(buf, offset, n);
  }
}

// Reads little-endian elements one by one; used only on a big-endian host.
function readSwapped(dtype: WireDtype, buf: ArrayBuffer, offset: number, n: number): TypedArray {
  const dv = new DataView(buf, offset, n * ITEM_SIZE[dtype]);
  const out = viewOf(dtype, new ArrayBuffer(n * ITEM_SIZE[dtype]), 0, n);
  for (let i = 0; i < n; i++) {
    const at = i * ITEM_SIZE[dtype];
    switch (dtype) {
      case "f8":
        out[i] = dv.getFloat64(at, true);
        break;
      case "f4":
        out[i] = dv.getFloat32(at, true);
        break;
      case "i8":
        (out as BigInt64Array)[i] = dv.getBigInt64(at, true);
        break;
      case "i4":
        out[i] = dv.getInt32(at, true);
        break;
      case "i2":
        out[i] = dv.getInt16(at, true);
        break;
      case "u1":
        out[i] = dv.getUint8(at);
        break;
    }
  }
  return out;
}

function validHeader(h: unknown): ArrayHeader {
  if (!isPlainObject(h)) throw new ProtocolError("array frame header is not a JSON object");
  const ref = decodeArrayRef({ $array: h["id"], shape: h["shape"], dtype: h["dtype"], unit: h["unit"] ?? null });
  if (h["order"] !== "C") throw new ProtocolError(`array ${ref.id}: order ${JSON.stringify(h["order"])} is not "C"`);
  return { id: ref.id, shape: ref.shape, dtype: ref.dtype, unit: ref.unit, order: "C", provenance: h["provenance"] ?? null };
}

// One binary array frame: a 4-byte little-endian header length L, L bytes of
// UTF-8 JSON header, then the raw little-endian C-order elements. The typed
// array views the frame's buffer when the element offset is aligned, and
// copies the elements otherwise (a typed array view must be aligned).
export function parseFrame(buf: ArrayBuffer): DecodedArray {
  if (buf.byteLength < 4) throw new ProtocolError(`array frame of ${buf.byteLength} bytes has no header length`);
  const headerLength = new DataView(buf).getUint32(0, true);
  const start = 4 + headerLength;
  if (start > buf.byteLength) {
    throw new ProtocolError(`array frame header length ${headerLength} runs past the frame (${buf.byteLength} bytes)`);
  }
  const headerText = new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(buf, 4, headerLength));
  const header = validHeader(JSON.parse(headerText));
  const size = ITEM_SIZE[header.dtype];
  const nBytes = buf.byteLength - start;
  const expected = header.shape.reduce((a, b) => a * b, 1);
  if (nBytes !== expected * size) {
    throw new ProtocolError(
      `array ${header.id}: ${nBytes} data bytes, but shape [${header.shape.join(", ")}] of ${header.dtype} needs ${expected * size}`,
    );
  }
  if (!LITTLE_ENDIAN_HOST && size > 1) return { header, data: readSwapped(header.dtype, buf, start, expected) };
  if (start % size === 0) return { header, data: viewOf(header.dtype, buf, start, expected) };
  return { header, data: viewOf(header.dtype, buf.slice(start), 0, expected) };
}
