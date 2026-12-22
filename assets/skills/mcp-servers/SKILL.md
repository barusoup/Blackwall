---
name: mcp-servers
description: Add, update, reload, enable, disable, or remove Blackwall's own MCP servers live with manage_mcp.
---
# Blackwall MCP servers

Blackwall has its own built-in MCP registry. You can add, change, enable, disable, reload, and remove its servers live with the `manage_mcp` tool. Never tell the user to restart Blackwall or edit its config by hand for these changes, and do not hand-edit Blackwall's `config.json` when `manage_mcp` is available.

## Adding a server

When the user asks for an MCP server to be added, worked out or given:

1. Find the exact launcher: one executable and its arguments, one argument per array element. Do not put flags or package names inside `command`. If you are unsure of a package name or launcher, verify it with `web_search`; do not invent one.
2. Call `manage_mcp` with `action: "add"`, a short `name` (letters, digits, `_`, `-`, `.`; no `__`), `command`, `args`, and optional `env` object. New servers are enabled by default.
3. Read the returned `server`:
   - `status: "running"` means Blackwall spawned it, completed the MCP handshake, and loaded its tools. Its tools are available immediately, even in this same turn, as `mcp__<name>__<tool>` (shown in each tool's `call_as`). If the user asked you to use the new capability, call those tools on your next step.
   - `status: "error"` includes the spawn/handshake error. Fix the command, arguments, or environment with `action: "update"` and retry; if it still cannot start, remove it or report the exact failure instead of claiming success.
   - `status: "disabled"` means it was saved but intentionally not started.
4. Report what was added, whether it is live, and its tool names. Do not dump raw JSON or secrets.

The server process keeps running across turns. Only changed servers restart, so adding one does not disturb the others.

## Launcher examples

These are shapes, not guarantees of a package name; confirm the package and flags when unsure.

- On Windows prefer `npx.cmd` (not bare `npx`) for npm-launched servers, e.g. command `"npx.cmd"`, args `["-y", "<package>", ...]`. Other good Windows executables are `uvx`, `uv.exe`, `node.exe`, and `python.exe`.
- On macOS/Linux use `npx`, `uvx`, `node`, or `python3` as appropriate.
- Use the `env` object for server-specific tokens/settings, e.g. `{"GITHUB_PERSONAL_ACCESS_TOKEN": "..."}`. It is added to the inherited environment. Never echo secret values back to the user.
- Pass paths as separate args exactly as the server expects. On Windows include the drive and backslashes in the JSON string (escaping them as needed).

## Managing existing servers

- `{"action":"list"}` shows every configured Blackwall MCP server with command, args, enabled flag, status (`running`, `disabled`, `error`, or `stopped`), error if any, and tool names. `env_keys` lists variable names only.
- `{"action":"update","name":"...", ...}` changes only the supplied fields: `command`, `args`, `env` (replaces the whole env map), or `enabled`. The module restarts automatically if its launch definition changed.
- `{"action":"disable","name":"..."}` stops that server and hides its tools. `{"action":"enable","name":"..."}` starts it and restores its tools. Both save immediately.
- `{"action":"remove","name":"..."}` stops the server and deletes it from Blackwall's configuration.
- `{"action":"reload","name":"..."}` force-restarts one server; omit `name` to restart all enabled servers. Use this if a server's own tool list or credentials changed without changing its launch definition.

All mutations are persisted immediately to Blackwall's user config and reconciled into the live registry without restarting the app. If a server is edited externally in `config.json`, the registry also detects that and reloads it automatically.

## Behavior

- Perform requested MCP changes directly. If the user is only asking whether MCP works or what is configured, `list` is enough.
- Use only the tools and env values relevant to the task. Do not print tokens or other secrets in replies or tool arguments you do not need.
- If a tool name from a newly added server is not shown yet, read the add/update result's `tools`/`call_as` list instead of guessing.
