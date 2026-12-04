"""ion_gym — independent ion-optics simulation toolkit.

Copyright (C) 2026 Brian Clowers / Washington State University.
Licensed under the GNU General Public License v3 (see LICENSE).

Support for this work was provided in part by NIGMS R35GM161833.

Importing this package has NO side effects: no solves, no I/O, no path
mutation. Subpackages (physics, io, viz, engine, mcp, web, cad, projects)
are imported explicitly by their absolute dotted paths. The example decks are
JSON data, not code: ion_gym.io.paths.examples_dir() finds them in a
checkout or an installed package.

The public API -- the command line and the `__all__` of the modules listed
in docs/PUBLIC_API.md -- is what scripts and notebooks should use;
everything else is internal and can change without notice.
"""

# SINGLE VERSION AUTHORITY. This string IS the release number -- the vNNN
# in the delivered zip name. pyproject.toml derives from it (dynamic
# version, tool.setuptools.dynamic), and the web client shows it, read
# live from the engine, in its About window and in Copy diagnostics, so
# the number on the zip, the installed metadata and the app can never
# disagree. Bump it when cutting a zip, nowhere else; the release packer
# REFUSES to cut a zip whose target tag disagrees with this string, so a
# forgotten hand bump stops the cut instead of shipping a tree whose
# version trails its zip name (which reads as "did my upload take?").
__version__ = "594"

# The About texts, kept here once: the engine's session.about query serves
# them (the web client's About window, the MCP tool), and README's
# Copyright, Acknowledgment and License sections carry the same words (an
# engine test compares them). Each is (heading, paragraphs). The year is a
# fixed part of the notice, never the clock's year: the notice changes
# only with a release.
COPYRIGHT = ("Copyright", (
    "Copyright (C) 2026 Brian Clowers / Washington State University.",))
ACKNOWLEDGMENT = ("Acknowledgment", (
    "Support for this work was provided in part by NIGMS R35GM161833.",))
LICENSE_NOTICE = ("License", (
    "GPL v3 — see LICENSE.",
    "This program is free software: you can redistribute it and/or modify "
    "it under the terms of the GNU General Public License as published by "
    "the Free Software Foundation, either version 3 of the License, or (at "
    "your option) any later version. It is distributed WITHOUT ANY "
    "WARRANTY; without even the implied warranty of MERCHANTABILITY or "
    "FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License "
    "for details."))
