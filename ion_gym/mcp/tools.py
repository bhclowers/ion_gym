"""Tools: the registry as MCP tool definitions, and what a tool returns.

One tool per registered command, generated: the name is the command's
with the dot replaced ('fly.run' -> 'fly_run'), the description is the
command's docstring plus one line saying how it runs, the input schema is
Registry.json_schema. Nothing here names a command: what a command is
(a query, an effect, destructive, a job) comes from its registration, so
a new command appears as a tool without touching this package.

Plain data only (no MCP library import), so the tool list and the result
shaping are testable without the SDK; server.py turns these into the
SDK's types.
"""
from __future__ import annotations

import dataclasses
import enum
import re
import time
from pathlib import Path

from ion_gym.engine.confine import path_args

# the tool name alphabet clients and model APIs accept
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# a job tool's extra argument: how long the call waits for the job
WAIT_ARG = "wait_s"
WAIT_DEFAULT_S = 60.0
WAIT_MAX_S = 3600.0

# results are trimmed for a model's context: a list or array longer than
# this is replaced by its length and its first LIST_HEAD items
LIST_MAX = 50
LIST_HEAD = 5

SESSION_TOOLS = {
    "session_state": (
        "The session: the loaded deck's name, each pipeline stage fresh or "
        "stale (with the reason), undo and redo, the deck's capabilities, "
        "the stored runs and the active one, the running job, the number "
        "of recorded commands.", True),
    "session_export_script": (
        "The session's history as a script: a JSON list of {cmd, args} "
        "that `ion-gym run` replays headless to the same deck, flights "
        "and statistics. Queries are not in it; effects are, and a replay "
        "skips them unless asked.", True),
    "job_status": (
        "The running job (field_solve or fly_run) with its latest "
        "progress, or the last job's outcome and result once it ended.",
        True),
    "job_stop": (
        "Stop the running job. A stopped flight keeps the ions that flew "
        "(stored as a run); a stopped solve keeps nothing.", False),
    "command_list": (
        "Every command tool by namespace, one line each, with how it runs "
        "(query, setting, recorded, undoable, effect, destructive, job).",
        True),
}


def tool_name(command: str) -> str:
    return command.replace(".", "_")


def kind_line(spec) -> str:
    """How the command runs, in one line, for its description."""
    if spec.query:
        s = "Query: reads only; not recorded in the session history."
    elif spec.setting and spec.effect:
        s = ("Setting: changes the viewer's preferences only (the "
             "preferences file, or a profile file it names; no deck or "
             "result); not recorded in the session history.")
    elif spec.setting:
        s = ("Setting: changes a session setting only (no deck, result or "
             "file); not recorded in the session history.")
    elif spec.effect:
        s = ("Effect: writes outside the session (files or the field "
             "cache); recorded, and a replayed script skips it unless "
             "asked.")
    elif spec.edits_deck:
        s = "Edits the deck: recorded in the session history; undoable."
    else:
        s = "Recorded in the session history."
    if spec.destructive:
        s += " Destructive: deletes what cannot be got back."
    if spec.job:
        s += (f" Runs as a job: the call waits up to {WAIT_ARG} seconds "
              f"(default {WAIT_DEFAULT_S:g}) and then returns the result, "
              f"or the job's progress while it still runs (poll "
              f"job_status, or job_stop).")
    return s


def strict_schema(schema: dict) -> dict:
    """A command's JSON Schema without the registry's "x-" keywords, which
    some MCP clients refuse (they validate schemas strictly). "x-unit" is
    already in the description; "x-display" says how a screen shows the
    value, which a model, reading and writing base units, does not need,
    and "x-label" is a screen's short name for the argument, which the
    argument's own name and description already give a model; "x-empty"
    is a selector's short form of what an empty value means, whose full
    meaning the description carries; "x-parts" names a fixed-length list's
    values for a field's prompt, which the description and the standard
    "minItems"/"maxItems" (kept) already give a model; "x-simple" says how
    a screen's short form lays the argument out and "x-applies" when a
    screen dims it, both presentation (the description says which
    distributions read a field); "x-label-when" is a screen's short name
    for the argument under another argument's value, which the
    description already gives a model; "x-choice-labels" is a screen's short
    name for each value of an enum, which the values and the description
    already give a model; "x-list" says a screen writes a list of ranges
    as "0-99, 7", and the standard "items" (kept) and the description give
    a model the [first, last] pairs it sends; "x-note-from" names the note
    a screen shows beside a field, which a model reads from deck.values;
    "x-choices-from" moves into the description as "one of the deck's
    <source> (deck.choices)", so a model still knows where the values come
    from."""
    props = {}
    for name, p in schema["properties"].items():
        p = dict(p)
        p.pop("x-unit", None)
        p.pop("x-display", None)
        p.pop("x-label", None)
        p.pop("x-empty", None)
        p.pop("x-parts", None)
        p.pop("x-simple", None)
        p.pop("x-applies", None)
        p.pop("x-label-when", None)
        p.pop("x-choice-labels", None)
        p.pop("x-list", None)
        p.pop("x-note-from", None)
        src = p.pop("x-choices-from", None)
        if src is not None:
            note = f"one of the deck's {src} (deck.choices)"
            p["description"] = (f"{p['description']} Takes {note}."
                                if p.get("description") else f"Takes {note}.")
        props[name] = p
    return dict(schema, properties=props)


def command_tools(registry, *, read_only=False) -> dict:
    """{tool name: definition} for every command; read_only leaves out the
    effect commands. A definition is plain data: command, description,
    input_schema, annotations. Refuses a name that does not map one to
    one, collides with a session tool, or uses characters clients refuse;
    and a job command that already has an argument named WAIT_ARG."""
    path_args(registry)          # refuses a path argument it cannot confine
    out = {}
    for cmd in registry.names():
        spec = registry.get(cmd)
        if read_only and spec.effect:
            continue
        name = tool_name(cmd)
        if not _TOOL_NAME.match(name):
            raise ValueError(f"command {cmd!r}: tool name {name!r} uses "
                             f"characters MCP clients refuse")
        if name in out or name in SESSION_TOOLS:
            raise ValueError(f"command {cmd!r}: tool name {name!r} is "
                             f"already taken")
        schema = strict_schema(registry.json_schema(cmd))
        if spec.job:
            if WAIT_ARG in schema["properties"]:
                raise ValueError(f"command {cmd!r} has an argument named "
                                 f"{WAIT_ARG!r}, which the job tool adds")
            schema["properties"][WAIT_ARG] = {
                "type": "number", "minimum": 0, "maximum": WAIT_MAX_S,
                "default": WAIT_DEFAULT_S,
                "description": "seconds to wait for the job before "
                               "returning its progress (unit: s)"}
        out[name] = dict(
            command=cmd,
            description=f"{spec.doc}\n\n{kind_line(spec)}".strip(),
            input_schema=schema,
            annotations=dict(
                title=cmd, read_only_hint=spec.query,
                destructive_hint=spec.destructive,
                # a setting that writes a file (a new profile, an
                # export) does not give the same outcome twice
                idempotent_hint=spec.query or (spec.setting
                                               and not spec.effect),
                open_world_hint=False))
    return out


def session_tools() -> dict:
    """{tool name: definition} for the session tools (no arguments)."""
    return {name: dict(command=None, description=desc,
                       input_schema={"type": "object", "properties": {},
                                     "additionalProperties": False},
                       annotations=dict(title=name, read_only_hint=ro,
                                        destructive_hint=False,
                                        idempotent_hint=ro,
                                        open_world_hint=False))
            for name, (desc, ro) in SESSION_TOOLS.items()}


def command_list(registry, tools: dict) -> dict:
    """The command tools by namespace: {namespace: [{tool, summary, kind}]}."""
    out: dict = {}
    for name, t in sorted(tools.items()):
        if t["command"] is None:
            continue
        spec = registry.get(t["command"])
        kinds = [k for k, on in (("query", spec.query),
                                 ("setting", spec.setting),
                                 ("undoable", spec.edits_deck),
                                 ("effect", spec.effect),
                                 ("destructive", spec.destructive),
                                 ("job", spec.job)) if on]
        out.setdefault(t["command"].split(".")[0], []).append(dict(
            tool=name, summary=spec.summary,
            kind=", ".join(kinds) or "recorded"))
    return out


# ----------------------------------------------------------------- results
def plain(o, *, trim=True):
    """JSON-safe form of a command result: numpy to numbers and lists,
    dataclasses to dicts, enums to their names, bytes named by size (never
    inlined), Paths to text. With trim, a list or array longer than
    LIST_MAX becomes {"count", "first", ...} (numbers also get min and
    max), so a result cannot flood a model's context. Anything else
    becomes its repr, marked with its type."""
    import numpy as np
    if o is None or isinstance(o, (bool, int, str)):
        return o
    if isinstance(o, float):
        return o if np.isfinite(o) else str(o)       # NaN, inf as text
    if isinstance(o, np.generic):
        return plain(o.item(), trim=trim)
    if isinstance(o, enum.Enum):
        return o.name
    if isinstance(o, (bytes, bytearray)):
        return f"<{len(o)} bytes>"
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {f.name: plain(getattr(o, f.name), trim=trim)
                for f in dataclasses.fields(o)}
    if isinstance(o, dict):
        return {str(k): plain(v, trim=trim) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return _seq(o.ravel() if o.ndim > 1 else o, trim, shape=o.shape)
    if isinstance(o, (list, tuple, set, frozenset)):
        return _seq(sorted(o, key=repr) if isinstance(o, (set, frozenset))
                    else list(o), trim)
    return f"<{type(o).__name__}: {o!r:.200}>"


def _seq(seq, trim, shape=None):
    import numpy as np
    n = len(seq)
    if not trim or n <= LIST_MAX:
        return [plain(v, trim=trim) for v in seq]
    out = dict(count=n, first=[plain(v, trim=trim) for v in seq[:LIST_HEAD]],
               note=f"trimmed: {n} items, first {LIST_HEAD} shown")
    if shape is not None and len(shape) > 1:
        out["shape"] = list(shape)
    try:
        arr = np.asarray(seq, dtype=float)
    except (TypeError, ValueError):
        return out
    fin = arr[np.isfinite(arr)]
    if fin.size:
        out.update(min=float(fin.min()), max=float(fin.max()))
    return out


def figure_summary(fig: dict) -> dict:
    """What a Plotly figure dict shows, in words a model can read: the
    title, the axis titles, the traces (type and name; the first 10)."""
    lay = fig.get("layout") or {}

    def _text(t):
        return (t or {}).get("text") if isinstance(t, dict) else t

    axes = {k: _text((v or {}).get("title")) for k, v in sorted(lay.items())
            if re.match(r"^[xyz]axis\d*$", k) and isinstance(v, dict)}
    data = fig.get("data") or []
    return dict(title=_text(lay.get("title")),
                axes={k: v for k, v in axes.items() if v},
                n_traces=len(data),
                traces=[dict(type=d.get("type"), name=d.get("name"))
                        for d in data[:10]])


# A figure page's true-scale fit, run in the page once Plotly has drawn the
# figure ({plot_id} is the figure's element, filled in by plotly.io). It is
# viz_core.pane_size_for's rule, as the web client applies it to its result
# tab: one px-per-mm scale on both axes, the largest whose plot area fits
# the window, each axis's span over its domain fraction, with the margins
# Plotly drew (grown for tick labels, axis titles and the colorbar) added
# around it, in whole pixels rounded down. A relayout can move the margins,
# so the fit is checked against the drawn layout and repeated, at most
# PASSES times. The window's resize refits (the page turns off Plotly's own
# responsive resize, which would stretch the plot to the window again).
# Nothing anchors an axis, so the box zoom stays free, and Plotly's reset
# returns the stated ranges and with them the true-scale view. A statement
# that cannot be read, or a window too small for the margins, is shown
# across the top of the page and logged, and the figure is left as drawn.
_TRUE_SCALE_FIT_JS = r"""
var gd = document.getElementById("{plot_id}");
var room = gd.parentElement;
var noteId = "{plot_id}-true-scale-note";
function isObj(v) {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}
function isNum(v) {
  return typeof v === "number" && isFinite(v);
}
function statement() {
  var meta = gd.layout.meta;
  var s = isObj(meta) ? meta[KEY] : undefined;
  var e = isObj(s) ? s.extent : undefined;
  var ok = isObj(s) && typeof s.xaxis === "string" &&
    typeof s.yaxis === "string" && Array.isArray(e) && e.length === 4 &&
    e.every(isNum) && e[1] > e[0] && e[3] > e[2];
  if (!ok) {
    throw new Error("the figure's true-scale statement (layout.meta." + KEY +
      ") is not {xaxis, yaxis, extent: [x0, x1, y0, y1]} with x1 > x0 and " +
      "y1 > y0: " + JSON.stringify(s));
  }
  return s;
}
function domainFraction(axis) {
  var d = isObj(gd.layout[axis]) ? gd.layout[axis].domain : undefined;
  if (d === undefined) return 1;
  if (!Array.isArray(d) || d.length !== 2 || !d.every(isNum) || !(d[1] > d[0])) {
    throw new Error("the figure's " + axis + ".domain is not two numbers " +
      "rising within [0, 1]: " + JSON.stringify(d));
  }
  return d[1] - d[0];
}
function drawn() {
  var full = gd._fullLayout;
  var m = full ? full._size : undefined;
  if (!full || !m || !isNum(full.width) || !isNum(full.height) ||
      !isNum(m.l) || !isNum(m.r) || !isNum(m.t) || !isNum(m.b)) {
    throw new Error("Plotly did not report the drawn figure's size and " +
      "margins (_fullLayout), so its plot area cannot be sized");
  }
  return {width: full.width, height: full.height, l: m.l, r: m.r, t: m.t, b: m.b};
}
function fitted(s, w, h, m) {
  var fx = domainFraction(s.xaxis);
  var fy = domainFraction(s.yaxis);
  var e = s.extent;
  var plotW = w - m.l - m.r;
  var plotH = h - m.t - m.b;
  if (!(plotW > 0 && plotH > 0)) {
    throw new Error("no room for the plot at true scale: the window is " + w +
      " x " + h + " px and the figure's margins take " + (m.l + m.r) +
      " x " + (m.t + m.b) + " px");
  }
  var scale = Math.min(plotW * fx / (e[1] - e[0]), plotH * fy / (e[3] - e[2]));
  return {
    width: Math.floor((e[1] - e[0]) * scale / fx + m.l + m.r),
    height: Math.floor((e[3] - e[2]) * scale / fy + m.t + m.b)
  };
}
function fit() {
  var s = statement();
  var pass = 0;
  function step() {
    var d = drawn();
    var box = fitted(s, room.clientWidth, room.clientHeight, d);
    var done = (Math.abs(box.width - d.width) < 1 &&
                Math.abs(box.height - d.height) < 1) || pass >= PASSES;
    // the element is the size of the figure Plotly draws in it, so the
    // window centers the figure itself
    var size = done ? d : box;
    gd.style.width = size.width + "px";
    gd.style.height = size.height + "px";
    if (done) return null;
    pass += 1;
    return Plotly.relayout(gd, {width: box.width, height: box.height}).then(step);
  }
  return step();
}
function say(why) {
  var note = document.getElementById(noteId);
  if (why === null) {
    if (note) note.remove();
    return;
  }
  if (!note) {
    note = document.createElement("div");
    note.id = noteId;
    note.setAttribute("role", "alert");
    note.style.cssText = "position:fixed;top:0;left:0;right:0;z-index:10;" +
      "padding:6px 10px;font:13px sans-serif;background:#fff3cd;color:#3d2e00";
    document.body.appendChild(note);
  }
  note.textContent = "Not drawn at true scale: " + why;
  console.error("true scale: " + why);
}
var queue = Promise.resolve();
function refit() {
  queue = queue.then(fit).then(function () { say(null); }, function (e) {
    say(e instanceof Error ? e.message : String(e));
  });
  return queue;
}
document.body.style.margin = "0";
room.style.cssText = "position:fixed;top:0;right:0;bottom:0;left:0;" +
  "display:flex;align-items:center;justify-content:center;overflow:hidden";
gd.style.flex = "none";
var timer = null;
window.addEventListener("resize", function () {
  clearTimeout(timer);
  timer = setTimeout(refit, RESIZE_MS);
});
return refit();
"""

# how many fits a page makes against the drawn layout before it stops (the
# margins settle in one or two), and how long a window resize must pause
# before the page refits
TRUE_SCALE_FIT_PASSES = 4
TRUE_SCALE_RESIZE_MS = 100


def true_scale_of(fig: dict) -> dict | None:
    """The figure's true-scale statement (layout.meta[TRUE_SCALE_META], as
    viz_core.apply_zoom_policy writes it), or None when it makes none. A
    statement that is not {xaxis, yaxis, extent} with a box of some width
    and height is refused (VizError), since a page drawn stretched would
    hide that the claim could not be read."""
    from ion_gym.viz.viz_core import (TRUE_SCALE_META, VizError,
                                      true_scale_statement)
    meta = (fig.get("layout") or {}).get("meta")
    if not isinstance(meta, dict) or TRUE_SCALE_META not in meta:
        return None
    said = meta[TRUE_SCALE_META]
    if not (isinstance(said, dict) and set(said) == {"xaxis", "yaxis",
                                                     "extent"}
            and isinstance(said["xaxis"], str)
            and isinstance(said["yaxis"], str)):
        raise VizError(f"the figure's true-scale statement (layout.meta."
                       f"{TRUE_SCALE_META}) is not {{xaxis, yaxis, extent}} "
                       f"with the axes named: {said!r}")
    return true_scale_statement(said["extent"], xaxis=said["xaxis"],
                                yaxis=said["yaxis"])


def true_scale_script() -> str:
    """The page script that fits a true-scale figure to the window (see
    _TRUE_SCALE_FIT_JS), as plotly.io's post_script."""
    import json

    from ion_gym.viz.viz_core import TRUE_SCALE_META
    return (f"return (function (KEY, PASSES, RESIZE_MS) {{"
            f"{_TRUE_SCALE_FIT_JS}}})({json.dumps(TRUE_SCALE_META)}, "
            f"{TRUE_SCALE_FIT_PASSES}, {TRUE_SCALE_RESIZE_MS});")


def write_figure(fig: dict, folder: Path, stem: str) -> Path:
    """Write a Plotly figure dict as an HTML page (plotly.js from its CDN,
    so the page is small; no browser is started) and return its path. The
    page fills the browser window, except a figure that states it is true
    scale (true_scale_of): its plot area is drawn at one px-per-mm scale on
    both axes, the largest that fits the window, centered, and refitted
    when the window is resized (true_scale_script); the box zoom stays
    free."""
    import plotly.io as pio
    stated = true_scale_of(fig)
    folder.mkdir(parents=True, exist_ok=True)
    base = f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}"
    path, n = folder / f"{base}.html", 1
    while path.exists():
        n += 1
        path = folder / f"{base}_{n}.html"
    if stated is None:
        pio.write_html(fig, str(path), include_plotlyjs="cdn", full_html=True)
    else:
        # the page's fit is the one authority over the figure's size: Plotly's
        # responsive resize would stretch the plot to the window again
        pio.write_html(fig, str(path), include_plotlyjs="cdn", full_html=True,
                       config={"responsive": False},
                       post_script=true_scale_script())
    return path


# the key a result states the arguments under that ask the same command for
# its picture (a PNG answer), and the key the server puts that answer under
PICTURE_ARGS = "picture_args"
PICTURE = "picture"
# the file ending of a picture answer: bytes under 'data' with this
# 'filename' ending are written to the figure folder
PICTURE_SUFFIX = ".png"


def picture_args(result) -> dict | None:
    """The arguments a result states for asking its command again for a
    picture of it, or None when it states none."""
    if not isinstance(result, dict):
        return None
    a = result.get(PICTURE_ARGS)
    if a is None:
        return None
    if not isinstance(a, dict):
        raise TypeError(f"{PICTURE_ARGS} is {{argument: value}}, got {a!r}")
    return a


def is_picture(result) -> bool:
    """Whether a result is a picture answer: PNG bytes under 'data' with a
    'filename' ending in PICTURE_SUFFIX."""
    return (isinstance(result, dict)
            and isinstance(result.get("data"), (bytes, bytearray))
            and str(result.get("filename", "")).endswith(PICTURE_SUFFIX))


def write_picture(data: bytes, folder: Path, filename: str) -> Path:
    """Write a picture's bytes into the figure folder under a time-stamped
    name made from its own (as write_figure names a page); its path."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    base = f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}"
    path, n = folder / f"{base}{PICTURE_SUFFIX}", 1
    while path.exists():
        n += 1
        path = folder / f"{base}_{n}{PICTURE_SUFFIX}"
    path.write_bytes(bytes(data))
    return path


def is_file_answer(result) -> bool:
    """Whether a result is a file answer that is not a picture: bytes under
    'data' with the 'filename' they are offered under (a CSV, a deck, a
    trajectory file: what the web client offers as a download)."""
    return (isinstance(result, dict)
            and isinstance(result.get("data"), (bytes, bytearray))
            and isinstance(result.get("filename"), str)
            and not is_picture(result))


def write_answer_file(data: bytes, folder: Path, filename: str) -> Path:
    """Write a file answer's bytes into the figure folder under a
    time-stamped name made from its own, keeping its whole ending (".csv",
    ".traj.npz"), as write_picture names a picture; its path."""
    folder.mkdir(parents=True, exist_ok=True)
    name = Path(filename).name
    stem, dot, ending = name.partition(".")
    ending = dot + ending
    base = f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}"
    path, n = folder / f"{base}{ending}", 1
    while path.exists():
        n += 1
        path = folder / f"{base}_{n}{ending}"
    path.write_bytes(bytes(data))
    return path


def _answer_file(answer: dict, figure_dir: Path | None) -> dict:
    """A file answer's file: written to figure_dir, its path and size; with
    no figure_dir, no file and the reason (the bytes are never handed back
    as a placeholder)."""
    if figure_dir is None:
        return dict(file=None, file_bytes=len(answer["data"]),
                    file_note="not written: the server has no figure folder")
    return dict(file=str(write_answer_file(answer["data"], Path(figure_dir),
                                           answer["filename"])),
                file_bytes=len(answer["data"]))


def _picture_file(picture: dict, figure_dir: Path | None) -> dict:
    """A picture answer's file: written to figure_dir, its path and what
    was drawn; with no figure_dir, no file and the reason."""
    if figure_dir is None:
        return dict(figure_file=None,
                    figure_note="not written: the server has no figure folder")
    out = dict(figure_file=str(write_picture(picture["data"], Path(figure_dir),
                                             picture["filename"])))
    if "drawn" in picture:
        out["figure_drawn"] = picture["drawn"]
    return out


def shape_result(command: str, result, figure_dir: Path | None) -> dict:
    """A command's result as a tool returns it: plain, trimmed data; a
    figure written to figure_dir as HTML, replaced by its path and a
    summary of what it shows; a picture (PNG bytes with their file name,
    the result itself or the answer the server asked for under PICTURE)
    written to figure_dir, replaced by its path; any other file answer
    (bytes under 'data' with their 'filename': a CSV, a deck) written to
    figure_dir under its own name and ending, replaced by its path and
    size. With no figure_dir, the figure or file is left out and the
    result says so. A command that returned
    nothing is a defect in that command (every command returns what it
    did; the engine's test_no_command_is_silent holds it), so it raises:
    the call fails loudly instead of reporting a success it cannot show."""
    if result is None:
        raise RuntimeError(f"{command} returned nothing: every command must "
                           f"return what it did; this is a defect in the "
                           f"command")
    if not isinstance(result, dict):
        return dict(result=plain(result))
    out = dict(result)
    out.pop(PICTURE_ARGS, None)
    if is_picture(out):
        out.update(_picture_file(out, figure_dir))
        out.pop("data")
    elif is_file_answer(out):
        out.update(_answer_file(out, figure_dir))
        out.pop("data")
    picture = out.pop(PICTURE, None)
    if is_picture(picture):
        out.update(_picture_file(picture, figure_dir))
    elif picture is not None:
        raise TypeError(f"{command}: the {PICTURE} asked for is not PNG bytes "
                        f"with a file name ending {PICTURE_SUFFIX}")
    fig = out.pop("figure", None)
    if isinstance(fig, dict):
        out["figure_summary"] = figure_summary(fig)
        if figure_dir is not None:
            out["figure_file"] = str(write_figure(fig, Path(figure_dir),
                                                  tool_name(command)))
        else:
            out["figure_file"] = None
            out["figure_note"] = "not written: the server has no figure folder"
    return plain(out)
