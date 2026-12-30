from __future__ import annotations

from typing import Any

import discord
from starlette.testclient import TestClient

from main import create_mcp_app
from main import create_mcp_server


def _make_client() -> discord.Client:
    """Create a Discord client without connecting to Discord.

    Returns:
        A disconnected Discord client.
    """
    return discord.Client(intents=discord.Intents.none())


def test_mcp_server_registers_tools() -> None:
    """The MCP server exposes the expected bot tools."""
    server = create_mcp_server(_make_client())

    # ruff: ignore[private-member-access]
    tool_names = {tool.name for tool in server._tool_manager.list_tools()}

    assert tool_names == {
        "list_servers",
        "list_members",
        "list_channels",
        "send_direct_message",
        "send_channel_message",
        "get_direct_messages",
        "get_channel_messages",
    }


def test_mcp_app_handles_initialize() -> None:
    """The Streamable HTTP app accepts an MCP initialize request."""
    app = create_mcp_app(_make_client())
    payload: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1.0"},
        },
    }

    with TestClient(app) as client:
        response = client.post(
            "/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json=payload,
        )

    assert response.status_code == 200
    assert '"tools"' in response.text
    assert "anewdawn" in response.text
