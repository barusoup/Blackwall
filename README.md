# Blackwall

A desktop AI app in native Rust, built on [Dream](https://github.com/barusoup/Dream). You bring your own providers.

## Features

- Chat with any OpenAI-compatible provider you configure. No presets.
- Streaming replies, reasoning traces, and tool calls. Built-in tools read and edit files, run commands, and search the web.
- No artificial turn limits: the harness does not cap tool-call steps, repeated calls are always executed, model output has no fixed token ceiling, and `run_command` returns complete stdout/stderr with no harness timeout unless you explicitly pass `timeout_secs`. If a provider's output limit cuts a model off mid-thinking, mid-answer, or mid-tool-call, the harness automatically continues the same turn (lowering hidden reasoning effort for the continuation) instead of stopping. An incomplete tool call is never executed. Replies that end after reasoning without an answer are continued, while a completely silent response or a provider-reported backend failure (an `ERR …` diagnostic field) is surfaced once with an actionable message instead of being mistaken for a blank answer and retried in a storm. Provider stream/HTTP errors include their real message, and reasoning aliases such as `reasoning`, `thinking`, and `reasoning_details` are captured. Local providers that return raw `<tool_call>` XML as plain content have those calls parsed, executed, and returned to the model like native tool calls, while the control markup stays hidden from the chat UI and fenced code examples remain ordinary text.
- Real context compaction: once a turn reaches ~75% of the model's context window, the same model compacts its own older context into an information-dense rolling checkpoint while recent messages (including whole tool-call/result groups) stay verbatim. The checkpoint persists across turns, carries preserved details forward, and the exact pre-compaction transcript is archived under Blackwall's data directory (`context-archives/`) for recovery. Context windows are auto-detected from provider metadata/runtime and can be overridden per model with `context_window` in config.
- Chat QoL: typing or pasting while the conversation pane has focus automatically jumps into the prompt bar (without stealing keys from modals/settings). User prompts and final assistant Markdown can be drag-selected with the mouse, highlighted in place, and copied as plain text with Ctrl/Cmd+C (`Ctrl/Cmd+A` selects all rendered conversation text while the main pane owns focus). Working narration a model streams before its final reply fades and collapses away smoothly at turn completion, leaving only the final answer in the stored/visible transcript. Working/Worked tool blocks use the same measured, wrapped, scrollable and sticky-header presentation as Thinking/Thought blocks, with a live collapsed preview and the latest finished log kept visible.
- Thread-safe turns: every submission runs as its own turn with an isolated event stream, cancellation token, status and pending buffers. Stopping or switching threads never redirects output, narration, tool events, errors or prompts into another thread; different threads can generate independently and background completions stay on their originating thread.
- Skills (`SKILL.md` / `AGENTS.md`) and MCP servers are supported.
- Live MCP management: a built-in `mcp-servers` skill and `manage_mcp` tool let the agent add, update, enable/disable, reload, or remove Blackwall's own MCP servers mid-conversation. Changes persist to config, only affected servers restart, external config edits auto-reload, and newly added `mcp__<server>__<tool>` tools are usable on the next step without restarting the app.
- Live skill management: a built-in `skill-manager` skill and `manage_skills` tool let the agent inspect, author, import from GitHub/raw URLs, update, enable/disable, reload, or remove its own managed skills. Skills live under Blackwall's data directory, are re-read from disk before every model step, and new or edited skills enter the system prompt immediately without restarting the app; built-in, project, and user-configured skills stay read-only.
- Native 3D engine (`model3d` tool): agents model parts with exact booleans, bevels, gears/threads, procedural PBR materials and textures, animation, and a built-in path tracer - exporting GLB/STL/OBJ, PNG previews and GIFs. Every part comes back with watertight/volume/bbox checks so the agent can self-correct. See `examples/model3d/` and ask the agent for `model3d` action `spec`.
- Optional built-in local model (NVIDIA Nemotron 3.5 Bolt E2B), downloaded on request.

## Media uploads

Attach images, GIFs, and video. Blackwall checks what the selected model can take as input:

- Models with vision get images natively. Models with video input get video too.
- Models that see images but not video view video through a frames tool that extracts timestamped stills.
- Text-only models refuse media uploads up front.

Uploads are copied into Blackwall-owned storage beside the thread (`threads/<id>/attachments/`). The original file stops mattering once attached, and the copy is deleted with the thread. Images, GIFs, and video are downscaled on first send to cut token cost.

## Providers

Add a provider in Settings: display name, base URL, optional API key. Model lists, reasoning levels, and input types (text, image, video, audio) are detected from the provider's `/models` endpoint when it reports them. If it does not, Blackwall guesses from the model name and otherwise assumes text-only.

Local servers can use lifecycle hooks (`start_cmd`, `health_url`, `load_url`, `unload_url`, `shutdown_url`) if you do not want to manage them yourself.

## Updates

Updates are silent. The app checks GitHub releases as soon as it starts (then hourly), downloads a newer build, verifies its checksum, and swaps to it with a native helper that waits only as long as the old process takes to exit. Your place is kept: active thread, composer draft, and model selection carry over, and a thread that was mid-reply resumes on its own.

Set `BLACKWALL_NO_UPDATE=1` to turn updates off. Debug builds never update.

Version numbers are `major.minor.hotfix` (for example `0.1.0`). A release carries `blackwall-windows-x64.exe` plus a `.sha256` file with its checksum.

Release binaries should be Authenticode-signed with a trusted code-signing certificate to avoid Windows Defender/SmartScreen false positives. The release workflow signs automatically when signing secrets are configured and otherwise warns and publishes unsigned assets; see [packaging/SIGNING.md](packaging/SIGNING.md) for certificate options, GitHub secrets, and Microsoft Defender false-positive submission.

## Install

Run `Blackwall-<version>-Setup.exe` from the releases page. It installs for your user only (no admin rights), adds Start Menu and Desktop shortcuts, and registers an uninstall entry. Remove it any time from Windows Settings under Apps, or with `uninstall.exe` in the install folder. The portable `blackwall-windows-x64.exe` also works on its own.

## Configuration

Settings and threads live in `%APPDATA%\Blackwall` on Windows (`config.json`, `store.json`), or `~/.config/blackwall` elsewhere.

Attachment copies live under the same directory in `threads/`.

## Build

```sh
cargo run --release
```

## License

Source-available under the [Blackwall License, Version 1.1](LICENSE). See [LICENSE](LICENSE) for the full terms.

Short version: you can fork Blackwall, edit it, and publish your own version. Public forks must credit Blackwall by barusoup (https://github.com/barusoup/Blackwall), stay public in source form under the same license, and cannot be sold or offered for money. You may not charge anyone to use it, and you may not lock any feature behind a paywall.
