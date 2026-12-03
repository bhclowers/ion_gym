"""ion_gym's MCP server: the engine's registered commands as Model Context
Protocol tools, for an AI client (Claude Code, Claude Desktop, any MCP
client). Started by `ion-gym mcp`; needs the optional `[mcp]` extra.

A front end like the web server: it imports the engine (and io.paths for
its folders), never another front end, and nothing but the CLI imports
it (tests/test_layers.py).
"""
