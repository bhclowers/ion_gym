"""The engine's commands, one module per namespace. Importing this package
registers every command in ion_gym.engine.registry.REGISTRY."""
from ion_gym.engine.commands import (analysis, assembly,  # noqa: F401
                                     beam, cache, deck, drive, field, files,
                                     fly, grid, meshes, physics, prefs, run,
                                     sections, session_cmds, view)
