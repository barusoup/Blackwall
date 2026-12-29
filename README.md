# Blackwall

A desktop AI app in native Rust, built on [Dream](https://github.com/barusoup/Dream). You bring your own providers.

## Features

- Chat with any OpenAI-compatible provider you configure. No presets.
- Streaming replies, reasoning traces, and tool calls. Built-in tools read and edit files, run commands, and search the web.
- Prompt-cache-first request architecture: a static system prompt and canonical tool schemas lead every request; workspace, OS, date, and the skill catalog live in a trailing user-role runtime snapshot, and mid-turn changes append an update instead of rewriting history. Each thread's full API transcript (tool calls, results, and reasoning included) persists under `threads/<id>/api_transcript.json` and is replayed so subsequent turns extend the previous request's prefix. Stable per-thread `prompt_cache_key`, `stream_options.include_usage`, cached-token parsing across OpenAI/DeepSeek/Anthropic/Kimi field shapes, and per-step metrics in `logs/harness-metrics.jsonl` make cache hit rate and token use measurable. Tool schemas and `read_file`/`search` caps are compact, and skill bodies load on demand from a small catalog instead of being resent on every step.
- Resilient harness loop: no artificial step ceiling. Requested tool calls are executed, except an exact consecutive read-only batch is reused from the previous step when its result is guaranteed unchanged; repeated identical tool batches receive progress nudges and stalled read-only loops terminate early instead of burning the context budget. `run_command` has no harness timeout unless you explicitly pass `timeout_secs`; cancellation or an explicit timeout stops the direct process and its whole Windows process tree, including detached descendants. stdout/stderr are captured through private temp files rather than lifetime-coupled pipes, so a command that leaves a background server running returns immediately when the command itself finishes instead of blocking forever on inherited handles. Tool results reach the model in full — there is no inline character cap or head/tail truncation that can cut a screenshot, JSON payload, or tool result in half. A generous answer budget is auto-detected or configurable per model and adaptively negotiated if a gateway rejects a request field. If a provider's output limit cuts a model off mid-thinking, mid-answer, or mid-tool-call — or a stream drops mid-reply — the harness continues the same turn with a task-specific recovery prompt (shorter whole answer, shorter/split tool call, lowered hidden reasoning effort) instead of stopping. A model that collapses into repeating a handful of phrases (a common Qwen4 hidden-reasoning failure) is stopped early and retried with hidden thinking turned down instead of burning the whole output and context budget. Incomplete or interrupted tool calls are never executed. Recovery is progress-driven with no fixed attempt ceiling: empty replies, interrupted streams, output-limit cutoffs, and transient HTTP 429/5xx or connection failures keep retrying — with visible status and backoff honoring `Retry-After` — until the provider answers or you cancel. Explicit provider errors, refusals, and `ERR …` backend diagnostics surface once without retry storms. Non-SSE JSON completions, raw `<tool_call>` XML/JSON markup, Qwen4 `<invoke name="…"><parameter name="…">` tool blocks, and Qwen4 function-tag calls such as `<read_file><path>…</path></read_file>` are all handled. Final-chunk engine diagnostics such as `basalt_stats` are honored for the real stop reason and token counts, and local servers that read a top-level `enable_thinking` switch receive it so `off` and recovery downgrades really stop hidden reasoning.
- Real, cache-friendly context compaction: when a turn reaches ~80% of the model's working context window (capped at 300k even when a provider advertises a 1M-token window, to keep per-step latency and cost sane), the same model compacts older context into an information-dense rolling checkpoint while a bounded recent tail (~16% of the window, capped at 24k tokens; whole tool-call/result groups preserved) stays verbatim. The summary call replays the exact routed prefix plus one trailing instruction so most input hits the provider cache, with a thinking-free, tool-result-clipped isolated fallback for context-overflow or rejected warm calls. Truncated (`finish_reason=length`), empty, or tool-calling summaries are rejected and the old context is kept intact. The checkpoint is stored as a conversation message after the static system prompt so system+tools stay warm across compaction, persists across turns, carries preserved details forward, and the exact pre-compaction transcript is archived under `context-archives/` for recovery. Context windows and output caps are auto-detected and can be overridden per model with `context_window` / `max_output_tokens` in config.
- Chat QoL: typing or pasting while the conversation pane has focus automatically jumps into the prompt bar (without stealing keys from modals/settings). User prompts and final assistant Markdown can be drag-selected with the mouse, highlighted in place, and copied as plain text with Ctrl/Cmd+C (`Ctrl/Cmd+A` selects all rendered conversation text while the main pane owns focus). Working narration a model streams before its final reply fades and collapses away smoothly at turn completion, leaving only the final answer in the stored/visible transcript. Working/Worked tool blocks use the same measured, wrapped, scrollable and sticky-header presentation as Thinking/Thought blocks, with a live collapsed preview and the latest finished log kept visible.
- Prompt bar editing: click-to-place caret, wrapped Up/Down arrow navigation, Shift/drag selection, Home/End, and copy/cut all use the same monochrome selection highlight as the rest of the app. New projects automatically start with one empty New thread, thread rows fade in with their expanding project, and overlays fade both in and out without handing input to the UI underneath.
- Autonomous completion guards: the static prompt requires end-to-end ownership of actionable requests instead of stopping at plans or asking permission to continue. If a model still ends with an explicit continuation offer or unfinished next steps, the harness automatically continues with a bounded nudge; a failed tool batch gets one recovery attempt; and the model is told to diagnose and adjust rather than hand the task back.
- Thread-safe turns and per-thread model settings: every submission runs as its own turn with an isolated event stream, cancellation token, status and pending buffers, and each thread keeps its own provider, model, and reasoning level so switching threads restores that thread's controls instead of sharing one model across the app. Stopping or switching threads never redirects output, narration, tool events, errors or prompts into another thread; different threads can generate independently and background completions stay on their originating thread.
- Skills (`SKILL.md` / `AGENTS.md`) and MCP servers are supported.
- Live MCP management: a built-in `mcp-servers` skill and `manage_mcp` tool let the agent add, update, enable/disable, reload, or remove Blackwall's own MCP servers mid-conversation. Changes persist to config, only affected servers restart, external config edits auto-reload, and newly added `mcp__<server>__<tool>` tools are usable on the next step without restarting the app.
- Live skill management: a built-in `skill-manager` skill and `manage_skills` tool let the agent inspect, author, import from GitHub/raw URLs, update, enable/disable, reload, or remove its own managed skills. Skills live under Blackwall's data directory, are re-read before every model step, appear immediately in the compact runtime skill catalog, and their full instructions load on demand with `manage_skills action=get` so unused bodies never tax every request; built-in, project, and user-configured skills stay read-only. `AGENTS.md` workspace instructions remain always active.
- Native 3D engine (`model3d` tool): agents model parts with exact booleans, bevels, gears/threads, procedural PBR materials and textures, animation, and a built-in path tracer - exporting GLB/STL/OBJ, PNG previews and GIFs. Every part comes back with watertight/volume/bbox checks so the agent can self-correct. See `examples/model3d/` and ask the agent for `model3d` action `spec`.
- Optional built-in local models, downloaded on request: NVIDIA Nemotron 3.5 Bolt E2B (64K context) and Loyal **Pack of Pups** — a 35B ternary Qwen4 mixture-of-experts model built for fast local assistant work. Blackwall uses the bit-exact ternary GGUF repack of the official [LoyalAI/Pack-of-Pups](https://huggingface.co/LoyalAI/Pack-of-Pups) weights with the Aidevgen Qwen4/PTQ1_S runtime; context is selected from device memory up to ~252K tokens.

## Media uploads

Attach images, GIFs, and video. Blackwall checks what the selected model can take as input:

- Models with vision get images natively. Models with video input get video too.
- Models that see images but not video view video through a frames tool that extracts timestamped stills.
- Text-only models refuse media uploads up front.

Uploads are copied into Blackwall-owned storage beside the thread (`threads/<id>/attachments/`). The original file stops mattering once attached, and the copy is deleted with the thread. Images, GIFs, and video are downscaled on first send to cut token cost.

## Providers

Add a provider in Settings: display name, base URL, optional API key. Model lists, reasoning levels, and input types (text, image, video, audio) are detected from the provider's `/models` endpoint when it reports them. If it does not, Blackwall guesses from the model name and otherwise assumes text-only.

Local servers can use lifecycle hooks (`start_cmd`, `start_args`, `working_dir`, `health_url`, `load_url`, `load_body`, `unload_url`, `shutdown_url`, `auto_start`, `auto_shutdown`) if you do not want to manage them yourself. With `auto_start`, Blackwall starts a stopped server, loads its model when `/health` reports `loaded: false`, reloads it if it unloads between steps, and restarts it on connection failures. A health endpoint that reports `loaded: false` requires `load_url`.

Some local wrappers accept `tools` on paper but drop it before the model sees it. Set `"inline_tools": true` on that provider to place the exact tool names, descriptions, and JSON parameter schemas in the static system prompt in the model's native call format and omit the redundant native `tools` array from requests. Blackwall still executes those calls through the normal tool pipeline and still parses every raw tool-call markup variant above.

## Updates

Updates are silent. The app checks GitHub releases as soon as it starts (then hourly), downloads a newer build, verifies its checksum, and applies it once every active turn has finished and its results are stored. An in-flight reply or tool batch is never cancelled or re-answered by an update. Your place is kept: active thread, composer draft, and model selection carry over.

Set `BLACKWALL_NO_UPDATE=1` to turn updates off. Debug builds never update.

Version numbers are `major.minor.hotfix` (for example `0.1.0`). A release carries `blackwall-windows-x64.exe` plus a `.sha256` file with its checksum.

Release binaries should be Authenticode-signed with a trusted code-signing certificate to avoid Windows Defender/SmartScreen false positives. The release workflow signs automatically when signing secrets are configured and otherwise warns and publishes unsigned assets; see [packaging/SIGNING.md](packaging/SIGNING.md) for certificate options, GitHub secrets, and Microsoft Defender false-positive submission.

## Install

Run `Blackwall-<version>-Setup.exe` from the releases page. It installs for your user only (no admin rights), adds Start Menu and Desktop shortcuts, and registers an uninstall entry. Remove it any time from Windows Settings under Apps, or with `uninstall.exe` in the install folder. The portable `blackwall-windows-x64.exe` also works on its own.

## Configuration

Settings and threads live in `%APPDATA%\Blackwall` on Windows (`config.json`, `store.json`), or `~/.config/blackwall` elsewhere. Per-thread API transcripts and attachments live under `threads/<id>/`; pre-compaction archives live under `context-archives/`; privacy-preserving per-turn usage/cache/recovery metrics are appended to `logs/harness-metrics.jsonl`.

Attachment copies live under the same directory in `threads/`.

## Build

```sh
cargo run --release
```

## License

Source-available under the [Blackwall License, Version 1.1](LICENSE). See [LICENSE](LICENSE) for the full terms.

Short version: you can fork Blackwall, edit it, and publish your own version. Public forks must credit Blackwall by barusoup (https://github.com/barusoup/Blackwall), stay public in source form under the same license, and cannot be sold or offered for money. You may not charge anyone to use it, and you may not lock any feature behind a paywall.
