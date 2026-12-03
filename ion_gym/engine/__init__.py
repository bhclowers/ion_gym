"""The ion_gym engine: sessions, the command registry, pipeline state and
capability queries, shared by every front end (the web client, the CLI
and the MCP server).

Layering: the engine imports the core (physics, io, viz) and nothing
above it; the core never imports the engine (tests/test_layers.py).

    from ion_gym.engine import Session
    s = Session()
    s.execute("deck.load", {"path": "examples/einzel_round_r-z.json"})
    s.execute("drive.set_dc", {"electrode": "middle", "volts": 40.0})
    s.state()["pipeline"]
"""
from ion_gym.engine import commands  # noqa: F401  (registers the commands)
from ion_gym.engine.capabilities import capabilities
from ion_gym.engine.pipeline import PipelineState, Stage, signatures
from ion_gym.engine.registry import (REGISTRY, CommandRefused, Registry,
                                     command)
from ion_gym.engine.session import UNDO_DEPTH_DEFAULT, Session

__all__ = ["REGISTRY", "CommandRefused", "PipelineState", "Registry",
           "Session", "Stage", "UNDO_DEPTH_DEFAULT", "capabilities",
           "command", "signatures"]
