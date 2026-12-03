// A readout of an engine value: numbers at the preferred precision with the
// unit the engine gave (a result's own "units" map, or an array reference's
// unit), arrays held by the server as references, and nothing computed.

import { formatNumber } from "../format";
import { ArrayRef, BytesRef } from "../protocol/decode";

type Units = Record<string, unknown> | null;

const MAX_INLINE = 12;
const MAX_DEPTH = 5;

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v) && !(v instanceof ArrayRef) && !(v instanceof BytesRef);
}

function isFigure(v: unknown): v is { data: unknown[]; layout: unknown } {
  return isObject(v) && Array.isArray(v["data"]) && isObject(v["layout"]);
}

function unitFor(key: string | null, units: Units): string | null {
  if (key === null || units === null) return null;
  const u = units[key];
  return typeof u === "string" ? u : null;
}

export function Scalar({ value, unit, precision }: { value: unknown; unit: string | null; precision: number }) {
  if (value === null || value === undefined) return <span className="null">null</span>;
  if (typeof value === "number") {
    return (
      <span className="value">
        <span className="num">{formatNumber(value, precision)}</span>
        {unit !== null && <span className="unit"> {unit}</span>}
      </span>
    );
  }
  if (typeof value === "boolean") return <span className="value">{String(value)}</span>;
  if (typeof value === "string") return <span className="value text">{value === "" ? <span className="null">(empty)</span> : value}</span>;
  if (value instanceof ArrayRef) {
    return (
      <span className="value" data-array={value.id}>
        array {value.id}: shape [{value.shape.join(", ")}], {value.dtype}
        {value.unit !== null ? <span className="unit"> {value.unit}</span> : <span className="null"> (no unit given)</span>}
      </span>
    );
  }
  if (value instanceof BytesRef) return <span className="value">{value.size} bytes, held by the server for download</span>;
  return <code className="value">{JSON.stringify(value)}</code>;
}

export function Readout({ value, precision, units = null, name = null, depth = 0 }: {
  value: unknown;
  precision: number;
  units?: Units;
  name?: string | null;
  depth?: number;
}) {
  if (isFigure(value)) {
    return (
      <span className="value">
        Plotly figure, {value.data.length} trace{value.data.length === 1 ? "" : "s"}, drawn in its result tab
      </span>
    );
  }
  if (Array.isArray(value)) {
    const simple = value.every((x) => x === null || ["number", "string", "boolean"].includes(typeof x));
    if (simple && value.length <= MAX_INLINE) {
      return (
        <span className="value list">
          [
          {value.map((x, i) => (
            <span key={i}>
              {i > 0 && ", "}
              <Scalar value={x} unit={null} precision={precision} />
            </span>
          ))}
          ]{unitFor(name, units) !== null && <span className="unit"> {unitFor(name, units)}</span>}
        </span>
      );
    }
    if (depth >= MAX_DEPTH) return <span className="value">list of {value.length}</span>;
    return (
      <ol className="readout-list" start={0}>
        {value.slice(0, 50).map((x, i) => (
          <li key={i}>
            <Readout value={x} precision={precision} units={units} name={name} depth={depth + 1} />
          </li>
        ))}
        {value.length > 50 && <li className="muted">and {value.length - 50} more</li>}
      </ol>
    );
  }
  if (isObject(value)) {
    if (depth >= MAX_DEPTH) return <code className="value">{JSON.stringify(value).slice(0, 200)}</code>;
    const own = isObject(value["units"]) ? (value["units"] as Record<string, unknown>) : units;
    const entries = Object.entries(value).filter(([k, v]) => !(k === "units" && isObject(v)));
    if (entries.length === 0) return <span className="null">(empty)</span>;
    return (
      <dl className="readout">
        {entries.map(([k, v]) => (
          <div key={k} className="readout-row">
            <dt>{k}</dt>
            <dd>
              <Readout value={v} precision={precision} units={own} name={k} depth={depth + 1} />
            </dd>
          </div>
        ))}
      </dl>
    );
  }
  return <Scalar value={value} unit={unitFor(name, units)} precision={precision} />;
}
