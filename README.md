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
