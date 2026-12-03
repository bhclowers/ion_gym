"""Scripts: a session's history as a replayable JSON list of commands.

A script is a JSON list of {"cmd": name, "args": {...}}, applied in order
to a fresh session (its first command is normally deck.load). A session
exports its history as a script; replaying it reproduces the session's
deck and, because the commands that build and fly record the seed they
used, the same flights and statistics.
"""
from __future__ import annotations

import json
from pathlib import Path

__all__ = ["export_script", "load_script", "replay", "shown_script",
           "to_json"]


def export_script(session) -> list:
    """The session's history as a script (a copy)."""
    return json.loads(json.dumps(session.history, default=_plain))


def shown_script(session, paths=None) -> list:
    """The session's script (export_script) as a front end's History shows
    it on screen: an entry whose path arguments lie in folders the session
    confines to (deckfile.confinement) also carries `shown`, {argument: the
    path named from its folder} (engine.confine.Confinement.shown_path, e.g.
    'examples/einzel_round_r-z.json'), so a line on screen, and a picture
    of it, carries no home folder. A path in no such folder has no shown
    form and is shown as sent. `paths`: {command: its path argument names}
    (engine.confine.path_args); None reads them from the session's registry.

    The short form is for the screen only. Every entry's args stay the exact
    arguments the command ran with: a replay, the exported script and the
    MCP server's session_export_script read export_script, never this, and
    a History line's tooltip and its copy keep the exact command."""
    from ion_gym.engine.confine import path_args
    from ion_gym.engine.deckfile import confinement
    if paths is None:
        paths = path_args(session.registry)
    conf = confinement(session)
    names = conf.shown_names()
    out = export_script(session)
    for entry in out:
        args = entry["args"]
        shown = {n: conf.shown_path(args[n], names)
                 for n in paths.get(entry["cmd"], ())
                 if isinstance(args.get(n), str)}
        shown = {n: s for n, s in shown.items() if s is not None}
        # an entry with no path to name carries no `shown`: it is shown as
        # sent, as the protocol's optional key says
        entry.update({"shown": shown} if shown else {})
    return out


def load_script(path) -> list:
    """A script from a JSON file, checked for shape; refuses by name."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: a script is a JSON list of commands, got "
                         f"{type(data).__name__}")
    for i, step in enumerate(data):
        if not (isinstance(step, dict) and isinstance(step.get("cmd"), str)
                and isinstance(step.get("args", {}), dict)):
            raise ValueError(f"{path}: step {i} is not "
                             f'{{"cmd": name, "args": {{...}}}}: {step!r}')
    return data


def replay(script, session=None, *, effects=False) -> tuple:
    """Run every command of `script` on `session` (a new Session when
    None); returns (session, [result of each command]). The first command
    that fails stops the replay and raises.

    effects: also run the commands that write outside the session (save
    a run or a field, export, cache actions). By default they are skipped
    (their result is None), so replaying a session does not overwrite
    the files it wrote; every command that changes the session still
    runs."""
    from ion_gym.engine.session import Session
    s = session or Session()
    out = []
    for step in script:
        if not effects and s.registry.get(step["cmd"]).effect:
            out.append(None)
            continue
        out.append(s.execute(step["cmd"], step.get("args") or {}))
    return s, out


def _plain(o):
    """JSON form of what json cannot write itself: numpy scalars and
    arrays, sets, paths (as text) and dataclass instances (as their
    fields: a save's deckfile.SentFile). Anything else refuses by type."""
    import dataclasses

    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, (bytes, bytearray)):
        return f"<{len(o)} bytes>"        # an export's payload: its size
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    raise TypeError(f"no JSON form for {type(o).__name__}: {o!r}")


def to_json(obj) -> str:
    """Sorted JSON. Keys are written as text first (JSON keys are text
    anyway): a statistics result mixes integer fate codes and text keys,
    which cannot be sorted together and made `ion-gym run --out` fail."""
    return json.dumps(_text_keys(obj), default=_plain, indent=1,
                      sort_keys=True)


def _text_keys(o):
    if isinstance(o, dict):
        return {str(k): _text_keys(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_text_keys(v) for v in o]
    return o
