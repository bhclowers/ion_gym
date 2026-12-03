// analysis.plot's series off the wire in either form. A long series sends
// its x and y as binary frames (1024 bytes or more, protocol
// ARRAY_MIN_BYTES); a short one (an end point, a short path, a small
// histogram) sends them inline as JSON lists. The table and the CSV read
// both the same. On the recorded toy r-z lens, its frames re-sent as lists.
// The other results' tables (board R11 Result tabs): the engine's columns,
// labels and units, and the CSV's "#" lines.

import { describe, expect, it } from "vitest";
import { ArrayRef, ProtocolError, decodeValue } from "../protocol/decode";
import { createMockTransport, recordedFixtures } from "../protocol/fixtures";
import { csvOf, hasTables, plotTableOf, resultTablesOf } from "../plot/PlotData";

const transport = createMockTransport();

function recordedResult(): Record<string, unknown> {
  const env = decodeValue(recordedFixtures["analysis_plot"]?.response) as { result: Record<string, unknown> };
  return env.result;
}

// The series with every frame replaced by the list of its values.
async function asLists(series: Record<string, unknown>[]): Promise<Record<string, unknown>[]> {
  return Promise.all(
    series.map(async (s) => {
      const out: Record<string, unknown> = { ...s };
      for (const [k, v] of Object.entries(s)) if (v instanceof ArrayRef) out[k] = Array.from((await transport.array(v.id)).data, Number);
      return out;
    }),
  );
}

describe("the plot table's series", () => {
  it("reads x and y the same as frames, as lists and mixed", async () => {
    const r = recordedResult();
    const series = r["series"] as Record<string, unknown>[];
    expect(series[0]?.["x"]).toBeInstanceOf(ArrayRef);
    const framed = await plotTableOf(transport, r);
    const listed = await asLists(series);
    const asList = await plotTableOf(transport, { ...r, series: listed });
    const mixed = await plotTableOf(transport, { ...r, series: [listed[0], ...series.slice(1)] });
    expect(framed.columns).toContain(r["x_label"]);
    expect(framed.columns).toContain(r["y_label"]);
    expect(framed.rows.length).toBeGreaterThan(1);
    expect(asList).toEqual(framed);
    expect(mixed).toEqual(framed);
  });

  it("takes every column any series holds, not the first series' only; a series without one shows an empty cell", async () => {
    const r = recordedResult();
    const series = await asLists(r["series"] as Record<string, unknown>[]);
    expect(series.length).toBeGreaterThan(1);
    const full = await plotTableOf(transport, { ...r, series });
    // the first series sends no y and no mass; the others still fill theirs
    const { y: _y, mz: _mz, ...bare } = series[0] as Record<string, unknown>;
    const t = await plotTableOf(transport, { ...r, series: [{ ...bare, mz: null }, ...series.slice(1)] });
    expect(t.columns).toEqual(full.columns);
    const yCol = t.columns.indexOf(String(r["y_label"]));
    // the engine names the mass column (series_columns), not its code name
    const mzCol = t.columns.indexOf("Mass (Da)");
    expect(yCol).toBeGreaterThan(-1);
    expect(mzCol).toBeGreaterThan(-1);
    expect(t.columns).not.toContain("mz");
    const n0 = (series[0]?.["x"] as number[]).length;
    expect(t.rows.slice(0, n0).every((row) => row[yCol] === null && row[mzCol] === null)).toBe(true);
    expect(t.rows.slice(n0)).toEqual(full.rows.slice(n0));
    expect(t.rows.slice(0, n0).map((row) => row.filter((_v, j) => j !== yCol && j !== mzCol))).toEqual(full.rows.slice(0, n0).map((row) => row.filter((_v, j) => j !== yCol && j !== mzCol)));
  });

  it("refuses a series whose array is neither form, naming the field", async () => {
    const r = recordedResult();
    const series = await asLists(r["series"] as Record<string, unknown>[]);
    const bad = [...series.slice(0, 1), { ...series[1], y: "not an array" }];
    await expect(plotTableOf(transport, { ...r, series: bad })).rejects.toThrow(ProtocolError);
    await expect(plotTableOf(transport, { ...r, series: bad })).rejects.toThrow(/series\[1\]\.y/);
  });

  it("refuses a plot whose columns the engine does not name, rather than showing code names", async () => {
    const { series_columns: _c, ...r } = recordedResult();
    await expect(plotTableOf(transport, r)).rejects.toThrow(/series_columns/);
  });
});

function recorded(name: string): Record<string, unknown> {
  return (decodeValue(recordedFixtures[name]?.response) as { result: Record<string, unknown> }).result;
}

describe("a result's tables (board R11 Result tabs)", () => {
  it("reads the hot-spot map's cells under the engine's labels and units, every row, frames and lists alike", async () => {
    const r = recorded("analysis_hotspots");
    expect(hasTables("analysis.hotspots", r)).toBe(true);
    const [t, ...more] = await resultTablesOf(transport, "analysis.hotspots", r);
    expect(more).toEqual([]);
    const sent = (r["tables"] as Record<string, unknown>[])[0] as Record<string, unknown>;
    expect(t?.title).toBe(sent["title"]);
    expect(t?.caption).toBe(sent["caption"]);
    // the toy r-z lens under the default Radial choice: signed x
    expect(t?.columns).toEqual(["z (mm)", "x (mm)", "Max KE (eV)", "Hot"]);
    expect(t?.rows.length).toBe(sent["n_rows"]);
    // a cell is hot at or above the floor, as n_hot counts
    const floor = r["threshold_ev"] as number;
    expect(t?.rows.every((row) => row[3] === ((row[2] as number) >= floor ? "yes" : "no"))).toBe(true);
    expect(t?.rows.filter((row) => row[3] === "yes").length).toBe(r["n_hot"]);
  });

  it("writes the CSV with the command, the run and each note as '#' lines, then every table, the estimators first", async () => {
    const r = recorded("analysis_thermal");
    const tables = await resultTablesOf(transport, "analysis.thermal", r);
    expect(tables.map((t) => t.title)).toEqual(["Estimators", "Plotted values"]);
    expect(tables[0]?.rows.map((row) => row[0])).toEqual(["x", "y", "z"]);
    const csv = csvOf(tables, ["analysis.thermal · run “r”", "a note"]).split("\n");
    expect(csv.slice(0, 3)).toEqual(["# analysis.thermal · run “r”", "# a note", `# Estimators: ${String(tables[0]?.caption)}`]);
    expect(csv[3]).toBe(tables[0]?.columns.join(","));
    const second = csv.indexOf(`# Plotted values: ${String(tables[1]?.caption)}`);
    expect(csv[second - 1]).toBe("");
    expect(csv[second + 1]).toBe("Axis,Panel,Bin center,Unit,Count");
    expect(csv.length - 1 - (second + 2)).toBe(tables[1]?.rows.length);
    // a value the engine does not give (null) is an empty field
    expect(csvOf({ title: null, caption: null, columns: ["a", "b"], rows: [[null, "x,y"]] })).toBe('a,b\n,"x,y"\n');
  });

  it("starts every line of a multi-line head with '# ' and quotes a field holding a carriage return", () => {
    const name = 'run\nTWO, "a"\r\nthree';
    const csv = csvOf({ title: null, caption: null, columns: ["Ion", "Run"], rows: [[1, name], [2, "a\rb"]] }, [`analysis.plot · run “${name}”`]);
    const lines = csv.split("\n");
    expect(lines.slice(0, 3)).toEqual(["# analysis.plot · run “run", '# TWO, "a"', "# three”"]);
    // the first line a CSV reader sees as not a comment is the column heads
    expect(lines.find((l) => !l.startsWith("#"))).toBe("Ion,Run");
    expect(csv).toContain('1,"run\nTWO, ""a""\r\nthree"\n');
    expect(csv).toContain('2,"a\rb"\n');
  });
});
