# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the mcp SDK camelCase→snake_case rename (rapid-desktop#604).

mcp 2.x exposes typed model fields in snake_case (``protocol_version``,
``input_schema``, ``is_error``); JSON wire keys keep their camelCase spelling.
The client reads the SDK attributes directly. The first two tests use SDK-shaped
objects; the last is a real end-to-end stdio round-trip against the installed
SDK.
"""

from __future__ import annotations

import sys
import textwrap
from types import SimpleNamespace

import pytest

from rapid_mlx.mcp.client import MCPClient
from rapid_mlx.mcp.types import MCPServerConfig, MCPTransport

# --- helper compat shim -----------------------------------------------------


class _FakeSession:
    """Minimal stand-in for mcp.ClientSession returning mcp-2.0-shaped objects."""

    def __init__(self, *, init_result=None, tools_result=None):
        self._init_result = init_result
        self._tools_result = tools_result

    async def initialize(self):
        return self._init_result

    async def list_tools(self):
        return self._tools_result


@pytest.mark.asyncio
async def test_initialize_session_reads_mcp2_snake_case():
    """Old code did ``result.protocolVersion`` — AttributeError under mcp 2.0."""
    client = MCPClient(MCPServerConfig(name="t", command="python3"))
    client._session = _FakeSession(
        init_result=SimpleNamespace(
            protocol_version="2025-11-25",  # snake only (mcp>=2.0)
            server_info=SimpleNamespace(name="dogfood"),
        )
    )
    # Must not raise (old camelCase access raised AttributeError here).
    await client._initialize_session()


@pytest.mark.asyncio
async def test_discover_tools_reads_mcp2_snake_case_input_schema():
    """Old code fell back to ``{}`` for a snake_case-only ``input_schema``."""
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    client = MCPClient(MCPServerConfig(name="t", command="python3"))
    client._session = _FakeSession(
        tools_result=SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="get_weather",
                    description="weather",
                    input_schema=schema,  # snake only (mcp>=2.0); no inputSchema
                )
            ]
        )
    )
    await client._discover_tools()
    assert len(client.tools) == 1
    # The whole point: the schema survives the SDK rename, not dropped to {}.
    assert client.tools[0].input_schema == schema


# --- real end-to-end stdio round-trip against the installed SDK -------------

_STDIO_SERVER = textwrap.dedent(
    """
    import sys, json
    TOOLS = [{"name": "get_secret_word",
              "description": "Return the secret word.",
              "inputSchema": {"type": "object", "properties": {}, "required": []}},
             {"name": "add",
              "description": "Add a and b.",
              "inputSchema": {"type": "object",
                              "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                              "required": ["a", "b"]}}]
    def dispatch(name, args):
        if name == "get_secret_word": return "PLATYPUS-42"
        if name == "add": return str(int(args.get("a", 0)) + int(args.get("b", 0)))
        raise ValueError(name)
    def send(o): sys.stdout.write(json.dumps(o) + "\\n"); sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        m = json.loads(line); method = m.get("method"); mid = m.get("id")
        if method == "initialize":
            pv = (m.get("params") or {}).get("protocolVersion", "2025-06-18")
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": pv, "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "dogfood-raw", "version": "1.0.0"}}})
        elif method in ("notifications/initialized", "initialized"):
            pass
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            p = m.get("params") or {}
            try:
                send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": dispatch(p.get("name"), p.get("arguments") or {})}],
                    "isError": False}})
            except Exception as e:
                send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": str(e)}], "isError": True}})
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid,
                  "error": {"code": -32601, "message": "method not found"}})
    """
)


@pytest.mark.asyncio
async def test_real_stdio_server_discovers_and_calls_tools(tmp_path):
    """End-to-end: real subprocess stdio server + real mcp SDK.

    Exercises connect → initialize → tools/list → tools/call through the whole
    client against whatever mcp version is installed. Bypasses the command
    allowlist via ``skip_security_validation`` because the test runner's
    interpreter basename (e.g. ``python3.12``) is not on the allowlist.
    """
    pytest.importorskip("mcp")
    server = tmp_path / "stdio_server.py"
    server.write_text(_STDIO_SERVER)

    client = MCPClient(
        MCPServerConfig(
            name="dogfood",
            transport=MCPTransport.STDIO,
            command=sys.executable,
            args=[str(server)],
            skip_security_validation=True,
        )
    )
    try:
        connected = await client.connect()
        assert connected is True, f"connect failed: {client.get_status()}"
        names = sorted(t.name for t in client.tools)
        assert names == ["add", "get_secret_word"]
        # tool schema survives the discovery path
        add = next(t for t in client.tools if t.name == "add")
        assert add.input_schema.get("properties", {}).keys() == {"a", "b"}
        # and a real call round-trips
        result = await client.call_tool("add", {"a": 20, "b": 22})
        assert result.is_error is False
        assert "42" in str(result.content)
    finally:
        await client.disconnect()
