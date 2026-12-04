#!/usr/bin/env python3
"""6-check retention probe: DSML tool-calling, strict JSON, non-thinking chat, and multi-turn recall."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any


def http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 300) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def run_retention_probe(base_url: str, model: str, arm: str, api_key: str | None, out_path: Path | None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    key = (api_key or os.environ.get("API_KEY", "")).strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    chat_url = base_url.rstrip("/") + "/v1/chat/completions"
    checks: list[dict[str, Any]] = []

    # 1. Single-tool DSML call
    tools_weather = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    t0 = time.perf_counter()
    resp = http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is the current weather in Tokyo in celsius? Call the tool."}],
            "tools": tools_weather,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {"thinking": False},
        },
        headers,
    )
    dt = time.perf_counter() - t0
    msg = resp["choices"][0].get("message") or {}
    tcs = msg.get("tool_calls") or []
    ok, parsed_args = False, None
    if tcs and (tcs[0].get("function") or {}).get("name") == "get_weather":
        try:
            parsed_args = json.loads((tcs[0]["function"].get("arguments") or "{}"))
            ok = "tokyo" in str(parsed_args.get("city", "")).lower()
        except Exception:
            ok = False
    checks.append({"id": "tool_call_weather", "passed": ok, "wall_s": round(dt, 3), "parsed_args": parsed_args})

    # 2. Multi-tool typed DSML call
    tools_multi = [
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search workspace files by glob and pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "max_results": {"type": "integer"},
                        "case_sensitive": {"type": "boolean"},
                    },
                    "required": ["pattern", "max_results"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_database",
                "description": "Drop a database table.",
                "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]},
            },
        },
    ]
    t0 = time.perf_counter()
    resp = http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Find up to 5 occurrences of 'LoopedTailModel' in the codebase (case sensitive). Use the appropriate tool.",
                }
            ],
            "tools": tools_multi,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {"thinking": False},
        },
        headers,
    )
    dt = time.perf_counter() - t0
    msg = resp["choices"][0].get("message") or {}
    tcs = msg.get("tool_calls") or []
    ok, parsed_args = False, None
    if tcs and (tcs[0].get("function") or {}).get("name") == "search_files":
        try:
            parsed_args = json.loads((tcs[0]["function"].get("arguments") or "{}"))
            ok = (
                parsed_args.get("pattern") == "LoopedTailModel"
                and int(parsed_args.get("max_results", -1)) == 5
                and parsed_args.get("case_sensitive") is True
            )
        except Exception:
            ok = False
    checks.append({"id": "tool_call_search_files", "passed": ok, "wall_s": round(dt, 3), "parsed_args": parsed_args})

    # 3. Strict raw JSON
    t0 = time.perf_counter()
    resp = http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a single raw JSON object with no markdown fences or extra text. "
                        'Schema: {"language": string, "year": integer, "tags": list of 3 strings} '
                        "describing the Rust programming language (first appeared 2010)."
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {"thinking": False},
        },
        headers,
    )
    dt = time.perf_counter() - t0
    content = (resp["choices"][0].get("message") or {}).get("content") or ""
    ok, parsed = False, None
    try:
        parsed = json.loads(content.strip())
        ok = (
            isinstance(parsed, dict)
            and isinstance(parsed.get("language"), str)
            and "rust" in parsed["language"].lower()
            and isinstance(parsed.get("year"), int)
            and parsed["year"] == 2010
            and isinstance(parsed.get("tags"), list)
            and len(parsed["tags"]) == 3
            and all(isinstance(x, str) for x in parsed["tags"])
        )
    except Exception:
        ok = False
    checks.append({"id": "strict_json_raw", "passed": ok, "wall_s": round(dt, 3), "parsed": parsed})

    # 4. JSON with thinking
    t0 = time.perf_counter()
    resp = http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        'Respond with valid JSON ONLY: {"items": [{"name": ..., "prime": bool}]} '
                        'for the integers 2, 4, and 7 (use string names "2", "4", "7").'
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1024,
            "chat_template_kwargs": {"thinking": True, "reasoning_effort": "low"},
        },
        headers,
    )
    dt = time.perf_counter() - t0
    msg = resp["choices"][0].get("message") or {}
    content = msg.get("content") or ""
    ok, parsed = False, None
    try:
        parsed = json.loads(strip_code_fences(content))
        items = parsed.get("items") if isinstance(parsed, dict) else None
        if isinstance(items, list) and len(items) == 3:
            got = {str(x.get("name")): x.get("prime") for x in items if isinstance(x, dict)}
            ok = got == {"2": True, "4": False, "7": True} and bool(content.strip())
    except Exception:
        ok = False
    checks.append({"id": "json_with_thinking", "passed": ok, "wall_s": round(dt, 3), "parsed": parsed})

    # 5. Non-thinking chat coherence + no <think> leak
    t0 = time.perf_counter()
    resp = http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "Explain in 2 short sentences why HTTPS uses both asymmetric and symmetric encryption."}
            ],
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {"thinking": False},
        },
        headers,
    )
    dt = time.perf_counter() - t0
    content = (resp["choices"][0].get("message") or {}).get("content") or ""
    leaked = ("<think>" in content) or ("</think>" in content)
    ok = (
        len(content.strip()) >= 40
        and not leaked
        and ("asymmetric" in content.lower() or "public" in content.lower())
        and ("symmetric" in content.lower() or "session" in content.lower())
    )
    checks.append({"id": "chat_no_think_leak", "passed": ok, "wall_s": round(dt, 3), "leaked_tag": leaked})

    # 6. Multi-turn recall
    t0 = time.perf_counter()
    resp = http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "Remember two codewords: alpha=Cobalt, beta=Saffron. Just say OK."},
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "What was beta? Reply with only the single word."},
            ],
            "temperature": 0.0,
            "max_tokens": 64,
            "chat_template_kwargs": {"thinking": False},
        },
        headers,
    )
    dt = time.perf_counter() - t0
    content = ((resp["choices"][0].get("message") or {}).get("content") or "").strip()
    ok = content.strip(".! \n").lower() == "saffron" and "<think>" not in content
    checks.append({"id": "chat_multiturn_recall", "passed": ok, "wall_s": round(dt, 3), "raw": content})

    n_pass = sum(1 for c in checks if c["passed"])
    summary = {"arm": arm, "model": model, "passed": n_pass, "total": len(checks), "all_passed": n_pass == len(checks), "checks": checks}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[retention:{arm}] {n_pass}/{len(checks)} passed -> " + ", ".join(f"{c['id']}={'PASS' if c['passed'] else 'FAIL'}" for c in checks))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="6-check retention probe (DSML tools, strict JSON, chat)")
    p.add_argument("--base-url", default="http://127.0.0.1:8002")
    p.add_argument("--model", default="dsv41-loop")
    p.add_argument("--arm", default="arm")
    p.add_argument("--api-key", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    run_retention_probe(args.base_url, args.model, args.arm, args.api_key, Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
