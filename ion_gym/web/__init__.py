"""ion_gym's web front end: a local server (Starlette, on 127.0.0.1 behind
a per-launch token) that serves the browser client and runs the engine's
registered commands for it. `protocol` is the wire format both sides
share. A front end like the MCP server: it imports the
engine and the core, never another front end, and nothing but the CLI
imports it (tests/test_layers.py).
"""
