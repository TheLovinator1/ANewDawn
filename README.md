# ANewDawn

<p align="center">
  <img src="https://github.com/thelovinator1/ANewDawn/blob/master/.github/logo.jpg?raw=true" title="A New Dawn" alt="A New Dawn" width="300" height="300" loading="lazy">
</p>

A shit Discord bot.

## Web UI

The bot starts a small web UI (default `http://<server>:18423`) where you can pick a member from any server the bot is in and send them a direct message.

- Set `WEB_HOST` (default `0.0.0.0`) and `WEB_PORT` (default `18423`) to change the bind address.
- Enable the **Server Members Intent** for the bot in the Discord Developer Portal so the member list is populated.
- The web UI has no authentication; restrict access with a firewall or put it behind a reverse proxy with auth.

## MCP server

The bot also runs an MCP server over Streamable HTTP at `http://<server>:18424/mcp`.

Available tools:

- `list_servers` - list Discord servers the bot is in.
- `list_members` - list non-bot members, optionally filtered by `guild_id`.
- `list_channels` - list text channels, optionally filtered by `guild_id`.
- `send_direct_message` - send a DM to a member of one of the bot's servers.
- `send_channel_message` - send a message to a text channel.

Set `MCP_HOST` (default `0.0.0.0`) and `MCP_PORT` (default `18424`) to change the bind address.
Set `MCP_AUTH_TOKEN` to require `Authorization: Bearer <token>` on MCP requests; leaving it empty disables authentication.
