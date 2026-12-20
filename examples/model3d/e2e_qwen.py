#!/usr/bin/env python3
"""E2E test: local Qwen (Pleiades) drives the Blackwall 3D engine via bw3d.

The Pleiades server build has no OpenAI `tools` support (ChatRequest has no
tools field), so this driver uses a text tool-call protocol: the model emits
a fenced ```tool JSON block; the driver executes it with the bw3d CLI and
returns the result as the next user message. This exercises exactly what the
in-app model3d tool does (same engine, same checks) end-to-end with the model.

Usage: python e2e_qwen.py [--bw3d PATH] [--out DIR] [--tasks 1|2|3?]
Server: http://127.0.0.1:8080/v1 (model auto-detected from /v1/models)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

SYSTEM = """You are Blackwall, a coding agent. You have ONE tool named model3d for 3D modeling/rendering.
To call it, reply with ONLY a fenced block like:
```tool
{"action": "spec"}
```
Actions: spec(topic), eval(source, out, render, preview, frames, fps, vars), batch(scripts, sets, out_dir, ext), inspect(path), texture(kind, out, size, seed).
eval source is a Blackwall 3D script (metres, Z-up). First call {"action":"spec"} to learn the DSL.
Results come back as TOOL RESULT messages with per-part checks (WT=watertight ok/near, vol, bbox) and file paths.
Fix warnings (cut misses, leaks) and re-run until checks pass. Always include camera() and light() in scripts, framed close on the subject (distance ~2-4x subject size). Be terse: no prose around tool calls."""


def chat_stream(messages, model):
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
        "max_tokens": 4096,
        "temperature": 0.7,
        "enable_thinking": False,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    content = []
    reasoning = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
    return "".join(content), "".join(reasoning)


def run_bw3d(bw3d, args, cwd):
    p = subprocess.run([bw3d] + args, cwd=cwd, capture_output=True, text=True, timeout=900)
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()
    return p.returncode, out, err


def execute_tool(call, bw3d, workdir):
    action = call.get("action", "spec")
    if action == "spec":
        topic = call.get("topic")
        args = ["spec"] + ([topic] if topic else [])
        code, out, err = run_bw3d(bw3d, args, workdir)
        return out or err
    if action == "inspect":
        path = call.get("path", "")
        code, out, err = run_bw3d(bw3d, ["inspect", path], workdir)
        return out or err
    if action == "texture":
        kind = call.get("kind", "wood")
        out_dir = call.get("out", "textures")
        size = str(call.get("size", 512))
        seed = str(call.get("seed", 1))
        code, out, err = run_bw3d(bw3d, ["texture", kind, out_dir, size, kind, seed], workdir)
        return out or err
    if action == "eval":
        source = call.get("source", "")
        path = call.get("path")
        if path:
            script = path
        else:
            script = os.path.join(workdir, "scene.pipe")
            with open(script, "w") as f:
                f.write(source)
        args = ["eval"]
        if call.get("scene", True):
            args.append("--scene")
        if call.get("preview", True):
            args.append("--preview")
        if call.get("out"):
            args += ["--out", call["out"]]
        if call.get("render"):
            args += ["--render", str(call["render"])]
        if call.get("frames"):
            args += ["--frames", str(call["frames"])]
        if call.get("fps"):
            args += ["--fps", str(call["fps"])]
        for k, v in (call.get("vars") or {}).items():
            args += ["--set", f"{k}={v}"]
        args.append(script)
        code, out, err = run_bw3d(bw3d, args, workdir)
        lines = [out]
        if err:
            lines.append(err)
        if code != 0:
            lines.append(f"(bw3d exit {code})")
        return "\n".join(x for x in lines if x)
    return f"error: unknown action {action}"


def extract_tool(text):
    m = re.search(r"```tool\s*(\{.*?\})\s*```", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bw3d", default=os.path.join("target", "release", "bw3d.exe"))
    ap.add_argument("--out", default=os.path.join("out", "e2e_qwen"))
    args = ap.parse_args()
    bw3d = os.path.abspath(args.bw3d)
    workdir = os.path.abspath(args.out)
    os.makedirs(workdir, exist_ok=True)

    with urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=10) as r:
        models = json.loads(r.read().decode())["data"]
    model = models[0]["id"]
    print(f"model={model} bw3d={bw3d} workdir={workdir}")

    tasks = [
        "Create a ceramic coffee mug with a handle standing on a wooden table using model3d. Render a preview image (preview=true, render mug.png) and export the whole scene as mug.glb. Keep the mug watertight - fix it if checks say otherwise.",
        "Now edit the mug script (scene.pipe in the workspace): make the mug BLUE with a THICKER handle, re-render preview mug.png and re-export mug.glb. Keep checks clean.",
        "Animate: make the mug spin slowly around the vertical axis using t (rot z by 90*t degrees over the clip), render 24 frames at 12 fps as a looping GIF mug.gif (preview size).",
    ]
    messages = [{"role": "system", "content": SYSTEM}]
    total_chars = 0
    total_steps = 0
    t_start = time.time()
    for ti, task in enumerate(tasks):
        messages.append({"role": "user", "content": task})
        steps = 0
        while steps < 14:
            steps += 1
            total_steps += 1
            content, reasoning = chat_stream(messages, model)
            total_chars += len(content) + len(reasoning)
            call = extract_tool(content)
            print(f"[task {ti+1} step {steps}] content_chars={len(content)} reasoning_chars={len(reasoning)} tool={call.get('action') if call else None}")
            if call is None:
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": "Reply with ONLY a ```tool fenced JSON call to model3d, no prose."})
                continue
            result = execute_tool(call, bw3d, workdir)
            print(f"  -> {result[:300].replace(chr(10), ' | ')}")
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": f"TOOL RESULT ({call.get('action')}):\n{result}"})
            if ti == 2 and call.get("action") == "eval" and str(call.get("render", "")).endswith(".gif"):
                break
            if ti < 2 and "WT=ok" in result and "WT=LEAK" not in result and "WT=near" not in result:
                print(f"  task {ti+1} satisfied (all WT=ok)")
                break
        print(f"task {ti+1} done in steps={steps}")

    elapsed = time.time() - t_start
    approx_tokens = total_chars / 3.5
    print(f"E2E DONE steps={total_steps} chars={total_chars} approx_tokens={approx_tokens:.0f} elapsed={elapsed:.1f}s")
    for name in ["mug.glb", "mug.png", "mug.gif", "scene.pipe"]:
        p = os.path.join(workdir, name)
        print(f"  {name}: {'exists ' + str(os.path.getsize(p)) + ' bytes' if os.path.exists(p) else 'MISSING'}")
    ok = all(os.path.exists(os.path.join(workdir, n)) for n in ["mug.glb", "mug.gif"])
    print("RESULT:", "PASS" if ok else "INCOMPLETE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
