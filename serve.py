# Copyright 2026 Google LLC
# Licensed under the Apache License, Version 2.0

"""Domain-aware Plan-Work-Verify-Audit harness for Physical-Engineering's Last Exam."""

import asyncio
import json
import os
import re
import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
WRAP_UP_SEC = 240
WRAP_UP = {"role": "user", "content": "Time is up for this step. Stop and reply with your answer."}
RESULT_CHARS = 24_000
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1200
MAX_NUDGES = 3
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()
PLAN_SHARE = 0.14
CHECK_SHARE = 0.28
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = 3

client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

PLANNER = """You are a principal physical engineer planning a complex engineering deliverable in a Linux container with no internet access. Bash starts in {workdir}.
1. Inventory ALL files in the workspace (PDFs, drawings, spreadsheets, specs, scripts, CAD/IFC models) without modifying anything.
2. Identify the engineering discipline (structural, civil, electrical, or mechanical), governing codes/standards, unit systems (SI vs Imperial), and exact deliverable paths and formats required.
3. Produce a step-by-step verification-first execution plan listing every required output file, calculation check, and unit/tolerance constraint."""

WORKER = """You are a licensed senior engineer executing a task in a Linux container with no internet access (bash starts in {workdir}). Follow the plan and correct any discrepancies found in the project files.
Mandatory Engineering Rules:
- Never compute engineering formulas by hand; write and run Python scripts for all calculations, unit conversions, geometry/clash checks, and spreadsheet generation.
- Cross-check all drawing callouts, soil/load tables, feeder ratings, and code clauses against source files.
- Create required deliverable directories early and write complete deliverables in the exact requested format.
- Before finishing, run a Python verification script to inspect every deliverable's file path, non-zero size, schema/headers, unit consistency, and boundary conditions.
When finished, reply without tool calls summarizing each deliverable path and key verified numerical results."""

VERIFIER = """You are an independent peer-review engineer auditing deliverables in a Linux container (bash starts in {workdir}). Do not create or modify any file.
1. Inspect every required deliverable path and format against the task prompt.
2. Recompute key engineering numbers, unit conversions, code limits, and spatial/clash constraints via Python in bash.
3. Check for truncated files, missing sections, NaN/null values, or wrong units.
If every requirement and number passes strict engineering review, reply with the single word PASS and nothing else. Otherwise, reply with a numbered list of concrete, actionable defects to fix."""


def tool(name, description, **params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }

TOOLS = [
    tool("bash", "Run a bash command (120 s limit) and return its exit code and output.", command="string"),
    tool("read_file", "Read a text file.", path="string"),
    tool("write_file", "Create or overwrite a file; parent folders are created.", path="string", content="string"),
]
READ_ONLY = TOOLS[:2]

def clip(text):
    if len(text) <= RESULT_CHARS:
        return text
    half = RESULT_CHARS // 2
    return f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut ...]\n{text[-half:]}"

def marked(messages):
    if not CACHE_MARK:
        return messages
    out = list(messages)
    for i in {0, len(out) - 1}:
        m, content = out[i], out[i].get("content")
        if isinstance(content, str) and content:
            out[i] = {**m, "content": [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]}
        else:
            out[i] = {**m, "cache_control": {"type": "ephemeral"}}
    return out

async def run_tool(session, fn):
    name = fn["name"]
    try:
        args = json.loads(fn["arguments"] or "{}")
        if not isinstance(args, dict):
            raise TypeError("not a JSON object")
    except (json.JSONDecodeError, TypeError) as e:
        fn["arguments"] = "{}"
        return f"invalid tool arguments: {e}"
    fn["arguments"] = json.dumps(args)
    try:
        if name == "bash":
            res = await session.bash(args["command"])
            return clip(f"exit {res.exit_code}\n{res.output}")
        if name == "read_file":
            return clip(await session.read_file(args["path"]))
        if name == "write_file":
            await session.write_file(args["path"], args["content"])
            return "ok"
    except Exception as e:
        return f"tool error: {e}"
    return f"unknown tool: {name}"

def shrink(messages):
    for m in messages:
        if m.get("role") == "tool" and len(m.get("content", "")) > CUT_KEEP:
            m["content"] = m["content"][:CUT_KEEP] + "\n[... cut for context ...]"

async def complete(messages, tools):
    kwargs = {"model": MODEL, "messages": marked(messages), "tools": tools, "max_tokens": MAX_OUTPUT_TOKENS}
    if EFFORT:
        kwargs["reasoning_effort"] = EFFORT
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            return await client.chat.completions.create(**kwargs)
        except openai.BadRequestError as e:
            if CONTEXT_FULL.search(str(e)):
                shrink(messages)
                continue
            raise
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError):
            if attempt == len(RETRY_WAITS):
                raise
            await asyncio.sleep(RETRY_WAITS[attempt])

async def agent(session, prompt, tools, reserve_sec, final=False):
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": session.prompt}]
    nudges = 0
    while True:
        if session.remaining() <= reserve_sec:
            if not final:
                return ""
            messages.append(WRAP_UP)
            resp = await complete(messages, [])
            return resp.choices[0].message.content or ""
        resp = await complete(messages, tools)
        choice = resp.choices[0]
        msg = choice.message
        tcalls = [
            {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
            for tc in (msg.tool_calls or [])
        ]
        entry = {"role": "assistant", "content": msg.content or ""}
        if tcalls:
            entry["tool_calls"] = tcalls
        messages.append(entry)
        if tcalls:
            nudges = 0
            for tc in tcalls:
                out = await run_tool(session, tc["function"])
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            continue
        if choice.finish_reason == "length" or not (msg.content or "").strip():
            nudges += 1
            if nudges > MAX_NUDGES:
                return msg.content or ""
            messages.append({"role": "user", "content": "Continue."})
            continue
        return msg.content or ""

async def solve(session):
    work = session.workdir
    total = session.remaining()
    plan = await agent(session, PLANNER.format(workdir=work), READ_ONLY, total * (1 - PLAN_SHARE))
    worker_sys = WORKER.format(workdir=work) + (f"\n\nExecution Plan:\n{plan}" if plan else "")
    summary = await agent(session, worker_sys, TOOLS, total * CHECK_SHARE, final=True)
    for _ in range(MAX_FIX_ROUNDS):
        if session.remaining() <= WRAP_UP_SEC + MIN_STEP_SEC:
            break
        verdict = await agent(
            session,
            VERIFIER.format(workdir=work) + (f"\n\nPlan:\n{plan}" if plan else "") + f"\n\nWorker Summary:\n{summary}",
            READ_ONLY,
            WRAP_UP_SEC,
        )
        if verdict.strip() == "PASS":
            break
        if session.remaining() <= WRAP_UP_SEC + MIN_STEP_SEC:
            break
        fix_prompt = worker_sys + f"\n\nPrevious Summary:\n{summary}\n\nPeer Review Defects:\n{verdict}\nFix all defects and re-verify."
        summary = await agent(session, fix_prompt, TOOLS, WRAP_UP_SEC, final=True)
    return summary or session.final_message

if __name__ == "__main__":
    taskbridge.run(solve)
R.format(workdir=work) + (f"\n\nExecution Plan:\n{plan}" if plan else "")
    summary = await agent(session, worker_sys, TOOLS, total * CHECK_SHARE, final=True)
    for _ in range(MAX_FIX_ROUNDS):
        if session.remaining() <= WRAP_UP_SEC + MIN_STEP_SEC:
            break
        verdict = await agent(
            session,
            VERIFIER.format(workdir=work) + (f"\n\nPlan:\n{plan}" if plan else "") + f"\n\nWorker Summary:\n{summary}",
            READ_ONLY,
            WRAP_UP_SEC,
        )
        if verdict.strip() == "PASS":
            break
        if session.remaining() <= WRAP_UP_SEC + MIN_STEP_SEC:
            break
        fix_prompt = worker_sys + f"\n\nPrevious Summary:\n{summary}\n\nPeer Review Defects:\n{verdict}\nFix all defects and re-verify."
        summary = await agent(session, fix_prompt, TOOLS, WRAP_UP_SEC, final=True)
    return summary or session.final_message

if __name__ == "__main__":
    taskbridge.run(solve)
R.format(workdir=work) + (f"\n\nExecution Plan:\n{plan}" if plan else "")
    summary = await agent(session, worker_sys, TOOLS, total * CHECK_SHARE, final=True)
    for _ in range(MAX_FIX_ROUNDS):
        if session.remaining() <= WRAP_UP_SEC + MIN_STEP_SEC:
            break
        verdict = await agent(
            session,
            VERIFIER.format(workdir=work) + (f"\n\nPlan:\n{plan}" if plan else "") + f"\n\nWorker Summary:\n{summary}",
            READ_ONLY,
            WRAP_UP_SEC,
        )
        if verdict.strip() == "PASS":
            break
        if session.remaining() <= WRAP_UP_SEC + MIN_STEP_SEC:
            break
        fix_prompt = worker_sys + f"\n\nPrevious Summary:\n{summary}\n\nPeer Review Defects:\n{verdict}\nFix all defects and re-verify."
        summary = await agent(session, fix_prompt, TOOLS, WRAP_UP_SEC, final=True)
    return summary or session.final_message

if __name__ == "__main__":
    taskbridge.run(solve)
