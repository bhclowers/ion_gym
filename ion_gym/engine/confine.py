"""Path confinement for front ends whose arguments come from a client
they do not fully trust (the MCP server, the web server): every path a
client passes is checked before the engine sees it. In the engine so both
front ends share it (front ends may not import each other).

A command argument holds a path when the last part of its name is one of
PATH_PARTS (deck.load path, cache.export out_dir, deck.load_json
loaded_from, field.list directory, ...). Each is resolved (relative paths
against the working folder, as the engine resolves them; symlinks and
'..' followed) and refused, by name, unless it lies under an allowed
folder. The resolved path is what the engine receives, so the path that
was checked is the path that is used.

The shipped examples are allowed for reading only: an effect command
(one that writes) may not name a path inside them, as the app's own
writers refuse (io.paths.is_shipped_example).

The files a deck names inside its own JSON are confined too, when the
deck arrives through such a front end: deck_files lists them (the STL
meshes, source.births_file, a scene3d deck's import_path), each resolved
as the code that reads it resolves it (a relative one beside the deck's
own file, as today), and Confinement.check_deck refuses, by name, a deck
naming one outside the allowed folders. The engine applies it to every
deck that enters a confined session (one whose Session.allowed a server
set: engine.deckfile.confine_deck), before anything reads those files:
deck.load, deck.load_json (and so an upload), deck.check, field.open,
session.revert_launch, every stage of assembly.load, and the deck a run
file's provenance records (run.load).

A path in an allowed folder is also named for a screen from that folder
(Confinement.shown_path: 'examples/einzel_round_r-z.json'), so a line a
front end shows, and a picture of it, carries no home folder; the path a
command receives and a script records stays exact.

The engine itself stays unconfined: notebooks and the CLI are trusted
callers, and a deck they load from the user's own disk may
name files anywhere (Session.allowed is None there).
"""
from __future__ import annotations

import os
import typing
from dataclasses import dataclass, field, fields
from pathlib import Path

from ion_gym.engine.registry import CommandRefused

# the last underscore-separated part of an argument name that marks a path
PATH_PARTS = ("path", "dir", "directory", "file", "from")


def is_path_arg(name: str) -> bool:
    return name.rsplit("_", 1)[-1] in PATH_PARTS


def path_args(registry) -> dict:
    """{command: (path argument names)} over the registry. Refuses, naming
    each, a path argument whose type is not str or str | None: it could
    not be checked as a path, so a server must not start with it."""
    out, bad = {}, []
    for name in registry.names():
        cls = registry.get(name).args_cls
        hints = typing.get_type_hints(cls)
        mine = []
        for f in fields(cls):
            if not is_path_arg(f.name):
                continue
            if hints[f.name] not in (str, str | None, typing.Optional[str]):
                bad.append(f"{name}.{f.name} ({hints[f.name]})")
            mine.append(f.name)
        if mine:
            out[name] = tuple(mine)
    if bad:
        raise TypeError(f"path arguments that are not str cannot be "
                        f"confined: {bad}")
    return out


def default_folders(deck: str | None = None) -> list[Path]:
    """The folders allowed without --allow-dir: the example decks, the
    saved fields, the saved trajectories, the outputs folder, and the
    folder of the deck the server was started with."""
    from ion_gym.io import paths
    out = [paths.examples_dir(), paths.fields_dir(),
           paths.trajectories_dir(), paths.outputs_dir()]
    if deck is not None:
        out.append(Path(deck).resolve().parent)
    return out


def deck_files(spec) -> list:
    """[(field, path)]: every file a deck names inside its own JSON, each
    resolved as the code that reads it resolves it, so the file checked is
    the file read:
      geometry.electrodes[i].stl   the mesh, in io.stl_resolve.
                                   resolve_stl_dir (geometry.stl_dir,
                                   relative to the deck's own file)
      source.births_file           io.births.births_path
      import_path                  a scene3d deck's legacy scene file
                                   (physics.build_scene3d.scene_of: a
                                   path, against the working folder; text
                                   that starts with '{' is the scene itself)
      scene                        a string in place of the inline scene
                                   (scene3d.GeomScene.from_json opens it,
                                   against the working folder, unless it
                                   starts with '{'); SimSpec refuses one,
                                   and it is listed too
    A file is listed whether or not it exists and whether or not the
    deck's settings read it now (an edit can make them read it)."""
    from ion_gym.io.births import births_path
    from ion_gym.io.stl_resolve import resolve_stl_dir
    out = []
    els = [(i, el) for i, el in enumerate(spec.geometry.electrodes)
           if getattr(el, "stl", None)]
    if els:
        d = resolve_stl_dir(spec)
        out += [(f"geometry.electrodes[{i}].stl ({el.name!r}, in stl_dir "
                 f"{spec.geometry.stl_dir!r})", d / el.stl) for i, el in els]
    bf = births_path(spec)
    if bf is not None:
        out.append(("source.births_file", bf))
    src = str(getattr(spec, "import_path", "") or "")
    if src and len(src) < 4096 and "\n" not in src and not (
            src.lstrip().startswith("{") and not Path(src).exists()):
        out.append(("import_path", Path(src)))
    sc = getattr(spec, "scene", None)
    if isinstance(sc, os.PathLike):
        sc = os.fspath(sc)
    if isinstance(sc, str) and sc and not sc.lstrip().startswith("{"):
        # SimSpec refuses a string scene (scene_error); listed as well, so
        # a spec that skipped that check still cannot name a file here
        out.append(("scene", Path(sc)))
    return out


@dataclass
class Confinement:
    """allowed: folders a path may lie under. read_only: folders inside
    them that an effect command may not write to."""
    allowed: list = field(default_factory=list)
    read_only: list = field(default_factory=list)

    def __post_init__(self):
        self.allowed = _unique(Path(p).resolve() for p in self.allowed)
        self.read_only = _unique(Path(p).resolve() for p in self.read_only)

    @classmethod
    def default(cls, *, deck=None, extra=()):
        from ion_gym.io import paths
        return cls(allowed=default_folders(deck) + [Path(p) for p in extra],
                   read_only=[paths.examples_dir()])

    def allows(self, path) -> bool:
        """True when `path`, resolved (links and '..' followed), lies
        under an allowed folder. A path that cannot be resolved (a NUL in
        it) lies under none."""
        p = _resolved(path)
        return p is not None and any(p.is_relative_to(a)
                                     for a in self.allowed)

    def is_read_only(self, path) -> bool:
        """True when `path`, resolved, lies inside a read-only folder."""
        p = _resolved(path)
        return p is not None and any(p.is_relative_to(r)
                                     for r in self.read_only)

    def ordered(self) -> list:
        """The allowed folders in their order, the read-only ones last."""
        return ([a for a in self.allowed if not self.is_read_only(a)]
                + [a for a in self.allowed if self.is_read_only(a)])

    def labels(self) -> str:
        """The allowed folders by label (place_label), read-only last,
        joined for a sentence."""
        return ", ".join(place_label(a) for a in self.ordered())

    def shown_names(self) -> list:
        """[(folder, name)]: each allowed folder with the name a path in it
        is shown by on screen (shown_path), the deepest folder first, so a
        path takes the name of the innermost folder it lies in.

        A folder under the output root is named as files.list labels it
        (place_label: 'examples', 'fields', 'uploads/decks'), so the same
        folder reads the same in the Files workspace and in a History line.
        Any other folder (one added with --allow-dir, the folder of the deck
        the server started with), which files.list labels by its full path,
        is named by its own last part. A last-part name that another folder
        is already named by, or that two such folders share, names neither
        of those folders: one name never stands for two places, and a path
        in them is shown as sent. The file system's root has no last part
        and gets no name."""
        labelled = [(a, place_label(a)) for a in self.allowed]
        under = [(a, n) for a, n in labelled if n != str(a)]
        bare = [(a, a.name) for a, n in labelled if n == str(a) and a.name]
        taken = {n for _a, n in under}
        twice = {n for _a, n in bare if sum(m == n for _b, m in bare) > 1}
        bare = [(a, n) for a, n in bare if n not in taken and n not in twice]
        return sorted(under + bare, key=lambda an: len(an[0].parts),
                      reverse=True)

    def shown_path(self, path, names=None) -> str | None:
        """`path` as a person reads it on screen: the name of the innermost
        allowed folder it lies in (shown_names; `names` is a list already
        read from it), then its path inside that folder, e.g.
        'examples/einzel_round_r-z.json'. None when it is not an absolute
        path or lies in no named folder: it is then shown as sent, never
        guessed at. The comparison is on the text as given (a server
        records each path resolved: check), so nothing is read from disk.

        Display only. Commands, scripts (session.export_script) and the MCP
        server keep the exact path; a front end shows this form on screen
        and keeps the exact path in the line's tooltip and its copy."""
        p = Path(path)
        if not p.is_absolute():
            return None
        for folder, name in (self.shown_names() if names is None else names):
            if p.is_relative_to(folder):
                rest = p.relative_to(folder).as_posix()
                return name if rest == "." else f"{name}/{rest}"
        return None

    def outside_words(self, path) -> str:
        """Why `path` may not be used: it lies outside every allowed
        folder, which are named by label."""
        return (f"{path} is outside the allowed folders ({self.labels()}); "
                f"the server's --allow-dir adds a folder")

    @staticmethod
    def read_only_words(path) -> str:
        """Why nothing may be written at `path`: it lies inside the shipped
        examples."""
        return (f"{path} is inside the shipped examples, which are "
                f"read-only; write under another allowed folder")

    def check_deck(self, command: str, spec, *, where: str = "the deck"):
        """Refuse (CommandRefused, in the engine's words) a deck that names
        a file outside the allowed folders inside its own JSON
        (deck_files), naming each field and the path it resolves to.
        Nothing is read: the check is on the paths alone."""
        bad = [(f, p) for f, p in deck_files(spec) if not self.allows(p)]
        if bad:
            named = "; ".join(f"{f} -> {_resolved(p) or repr(str(p))}"
                              for f, p in bad)
            raise CommandRefused(
                command, f"{where} names {len(bad)} file(s) outside the "
                         f"allowed folders ({self.labels()}): "
                         f"{named}. A deck opened through this server may "
                         f"read files only there (a relative path is read "
                         f"beside the deck's own file); the server's "
                         f"--allow-dir adds a folder")

    def check(self, command: str, args: dict, names, *, writes: bool) -> dict:
        """args with each named path argument resolved, or CommandRefused
        naming the argument, the path and the allowed folders."""
        out = dict(args)
        for n in names:
            v = out.get(n)
            if v is None:
                continue
            if not isinstance(v, str) or not v.strip():
                raise CommandRefused(command, f"argument {n!r} must be a "
                                              f"path, got {v!r}")
            p = _resolved(v)
            if p is None:
                raise CommandRefused(command, f"argument {n!r} names no "
                                              f"file: it holds a NUL "
                                              f"character")
            if not self.allows(p):
                raise CommandRefused(
                    command, f"argument {n!r}: {self.outside_words(p)}")
            if writes and self.is_read_only(p):
                raise CommandRefused(
                    command, f"argument {n!r}: {self.read_only_words(p)}")
            out[n] = str(p)
        return out


def place_label(folder) -> str:
    """How an allowed folder is named to a person: its path under the
    output root when it lies there ('outputs', 'outputs/toy_decks',
    'uploads/decks'), else its full path."""
    from ion_gym.io import paths
    a = Path(folder).resolve()
    root = Path(paths.outputs_dir()).resolve().parent
    if a != root and a.is_relative_to(root):
        return a.relative_to(root).as_posix()
    # the output root itself, or a folder elsewhere: its full path
    return str(a)


def _resolved(path):
    """Path(path).resolve(), or None when it cannot be resolved (a NUL in
    it: no file can have that name)."""
    try:
        return Path(path).resolve()
    except ValueError:
        return None


def _unique(paths) -> list:
    out = []
    for p in paths:
        if p not in out:
            out.append(p)
    return out
