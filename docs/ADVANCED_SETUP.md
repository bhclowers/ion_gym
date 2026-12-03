# ion_gym: advanced setup and use

The README covers the common path: Miniconda, one environment, the web
client. This page holds everything else: other ways to make the Python
environment, the optional parts of the install, the web client's
options, where files go, the MCP server for AI clients, scripting from
the command line, and the tests.

## Other ways to make the environment

ion_gym needs **Python 3.11 or newer** (3.12 is a good choice) and a web
browser. No Node.js is needed: the built client ships inside the
package.

Keep the environment **outside** the checkout: the repository's text
checks scan the tree, and an environment inside it would be scanned too.

**venv, macOS and Linux (bash or zsh):**

    python3 -m venv ~/.venvs/ion_gym
    source ~/.venvs/ion_gym/bin/activate
    python -m pip install --upgrade pip

**venv, Windows PowerShell:**

    py -3.12 -m venv $HOME\.venvs\ion_gym
    $HOME\.venvs\ion_gym\Scripts\Activate.ps1
    python -m pip install --upgrade pip

If PowerShell refuses to run `Activate.ps1` ("running scripts is
disabled on this system"), allow local scripts for your user once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate
again.

**venv, Windows Command Prompt (cmd):**

    py -3.12 -m venv %USERPROFILE%\.venvs\ion_gym
    %USERPROFILE%\.venvs\ion_gym\Scripts\activate.bat
    python -m pip install --upgrade pip

With conda or mamba, create a named environment rather than installing
into `base`: installing into `base` works until the first dependency
conflict with something else you have, and is then hard to undo.

## What the install includes

From the root of the checkout, with the environment active, either of
these installs the same thing:

    python -m pip install -r requirements.txt
    python -m pip install -e ".[all,web]"

This is an editable install (changes to the source take effect without
reinstalling) with everything a user needs: the web client's server,
the notebooks with JupyterLab, and the test tools. Keep the quotes in
the second form: zsh and PowerShell otherwise read the brackets
themselves.

The optional parts are pip *extras*; combine them in one install:

| Extra | Adds | Needed for |
|---|---|---|
| `web` | starlette, uvicorn, python-multipart | the web client (`ion-gym ui`) |
| `mcp` | the MCP Python SDK | the MCP server (`ion-gym mcp`) |
| `notebooks` | cma, nbformat, jupyterlab | the notebooks |
| `gates` | pytest, networkx | the test suite |
| `export` | kaleido (and a Chrome/Chromium binary) | exporting PE-surface frames as images |
| `cad` | cadquery, jupytercad-core, kiutils | CAD and KiCad export (a heavy install) |
| `all` | notebooks, gates and export together | everything but `web`, `mcp` and `cad` |

For example, to add the MCP server:

    python -m pip install -e ".[all,web,mcp]"

A plain `python -m pip install -e .` installs the core toolkit only
(solvers, flights, figures from Python).

If your shell cannot find `ion-gym`, the environment is not active, or
its scripts folder is not on your PATH; `python -m ion_gym` is the same
command in module form (for example `python -m ion_gym ui`).

## The web client's options

    ion-gym ui

starts a local server on 127.0.0.1 and opens the client in your browser.
The terminal prints the address, which carries the session's access
token (`ion_gym web client: http://127.0.0.1:<port>/#t=<token>`). The
simulation state (the deck, the solved field, stored runs) lives in the
server process, not the page: if the page is closed or loses its
connection, open that address again and the session is still there.

| Option | Effect |
|---|---|
| `--deck PATH` | load a deck at start (its folder may then be opened from) |
| `--port N` | serve on port N (default 0: any free port) |
| `--no-browser` | print the address only; do not open a browser |
| `--allow-dir DIR` | add a folder the client may open and save files in (repeatable) |
| `--no-prewarm` | skip compiling the flight kernels in the background at start |
| `--record-budget-gb GB` | the memory a flight's trajectory record may use (default: from this machine's RAM) |

For example, from the checkout:

    ion-gym ui --deck examples/einzel_round_r-z.json

Every command, where the client places it and its arguments with their
labels, units and help text are listed in `docs/UI_REFERENCE.md`.

A long solve or flight runs as a job: its progress shows beside Stop in
the top bar, and Stop ends it (a stopped flight keeps the ions that
flew). Every log line of the session is in the Activity panel (the
status bar's log line opens it); Copy diagnostics in the ion_gym menu
gathers what to send with a report.

## Where files go

| What | Where | Change it with |
|---|---|---|
| Solved fields (cached per geometry, so a voltage change never re-solves) and compiled kernels | `~/.ion_gym_cache` (on Windows, `.ion_gym_cache` in your user folder) | `ION_GYM_CACHE` |
| Figures and reports | `outputs/` in the checkout | — |
| Fields and trajectories you save | `fields/` and `trajectories/` in the checkout | `ION_GYM_FIELDS`, `ION_GYM_TRAJECTORIES` |
| Uploaded decks and meshes | `uploads/` under the data root | `ION_GYM_DATA` |

Deleting the cache folder is always safe: fields are solved again and
kernels recompiled on next use. The Solve workspace's field-cache dialog
lists, exports and removes entries. To put the cache elsewhere (a large
local disk, say), set the variable before starting ion_gym:

    export ION_GYM_CACHE=/data/ion_gym_cache             # bash or zsh
    $env:ION_GYM_CACHE = "D:\ion_gym_cache"              # PowerShell
    set ION_GYM_CACHE=D:\ion_gym_cache                   # cmd

`docs/DATA_LAYOUT.md` gives every path ion_gym reads and writes, and how
an installed package (not a checkout) differs.

## The MCP server (AI clients)

With the `mcp` extra installed, an MCP host (an AI assistant that
supports the Model Context Protocol) drives the same engine through:

    ion-gym mcp --deck examples/einzel_round_r-z.json

The host launches this command itself and talks to it over stdio, so you
register it in the host's MCP settings rather than run it in a terminal.
Give the full path to the environment's `ion-gym` (for a conda
environment, `ion-gym` in that environment's `bin` folder, or `Scripts`
on Windows; `conda env list` shows where each environment lives) and the
arguments `mcp` and any options. Many hosts take an entry of this form:

    {"mcpServers": {"ion-gym": {
        "command": "/home/you/miniconda3/envs/ion_gym/bin/ion-gym",
        "args": ["mcp", "--deck", "/home/you/ion_gym/examples/einzel_round_r-z.json"]}}}

Each engine command becomes one tool (`deck_load`, `field_solve`,
`fly_run`, `analysis_stats`, ...). Solves and flights run as jobs that
report progress; figures are written as HTML files under
`outputs/mcp_figures` and returned with a text summary. Options:
`--allow-dir DIR` (folders path arguments may name), `--read-only`
(leave out the commands that write files or clear the cache),
`--figure-dir DIR`, and `--no-prewarm` and `--record-budget-gb` as for
the web client.

## Scripts and the command line

    ion-gym validate examples/einzel_round_r-z.json

checks a deck without solving it (exit status 0 valid, 1 refused, 2 the
file cannot be read), printing any refusals and advisories.

A script is a JSON list of engine commands. This one solves the field,
flies the deck's ions and computes their statistics:

    [
      {"cmd": "field.solve", "args": {}},
      {"cmd": "fly.run", "args": {}},
      {"cmd": "analysis.stats", "args": {}}
    ]

Saved as `script.json`, it replays headless against a deck:

    ion-gym run script.json --deck examples/einzel_round_r-z.json --out results.json

`--out` writes every command's result as JSON. Commands that write
files (saves, exports, cache actions) are skipped unless you add
`--effects`. The web client's History panel shows the current session
as such a script, so any result from the client can be reproduced from
the command line. From Python, the engine's `Session` runs the same
commands; `notebooks/12_engine_session.ipynb` walks through it (load a
deck, edit it, solve, fly, analyze, export the session as a script).

## Reference documents

In `docs/`: start with `docs/SETUP_GUIDE.md` (how a deck is put
together, which route it flies, and a worked example in Python). Then
GLOSSARY, MODULES (architecture map), PUBLIC_API (which names scripts
should use, and what may change), DATA_LAYOUT (where files are read and
written), UI_REFERENCE (the web client's workspaces and every engine
command), SDS_MODEL, and RELATED_SOFTWARE (where ion_gym sits among
related simulation packages, with references).

## Running the tests

With the `gates` extra (included in `all`), from the checkout:

    python -m pytest                       # the fast suite (the default)
    python -m pytest -m slow               # the expensive physics gates
    python tests/run_gates.py --tier 1     # the quick script gates

`python tests/run_gates.py` with no option runs every tier of script
gates, including the numerical certification runs, which solve and fly
full instruments and take much longer.

The web client has its own tests, needed only if you change the client.
They need Node.js 20 or newer; from `web_client/`, run `npm ci` once,
then `npm run typecheck`, `npm test` and `npm run build` (the build
writes the bundle the package serves, `ion_gym/web/static/`).

## Physics provenance

The SDS collision model implements the published algorithm of
Appelhans & Dahl, *Int. J. Mass Spectrom.* 244 (2005) 1–14
(doi:10.1016/j.ijms.2005.03.010), written from the paper's equations;
`docs/SDS_MODEL.md` states the model, its assumptions and where it
departs from the paper. Its one data table, the diffusion-jump
statistics (`ion_gym/physics/sds_jump_icdf.dat`), is an ion_gym
artifact: a Monte Carlo of the paper's published procedure, made by
`tools/regen_sds_tables.py` (the recipe and seed are in the file's
header). No mobility table ships: mobilities are declared per species
in the deck or estimated from the ion's mass. No external simulator
files are included.
