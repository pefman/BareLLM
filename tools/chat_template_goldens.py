#!/usr/bin/env python3
"""Generate chat-template golden fixtures for the Rust port (BareLLM v1.0 Task 1).

Source of truth: the checkpoint-shipped Jinja template
    models/nvfp4-official/tokenizer-compat/chat_template.jinja
(repo nvidia/Qwen4-35B-A3B-NVFP4, campaign revision
00b1f612ea8c24739c2fc38d010d92ce54349e22).

Rendering path (fidelity ruling, SDD ledger 2026-12-18):
`AutoTokenizer.from_pretrained` is blocked by the checkpoint's xgrammar
modeling dependency (unrelated to chat rendering), so goldens are generated
through `transformers.utils.chat_template_utils.render_jinja_template` +
`_normalize_chat_messages` — the exact code path `apply_chat_template`
(tokenize=False) runs internally, with the same sandboxed Jinja environment
(trim_blocks/lstrip_blocks, HF `tojson` = json.dumps(ensure_ascii=False,
separators=(", ", ": "), sort_keys=False), `raise_exception` global,
AssistantTracker `generation` block). Byte-identical rendering.

Fixture shape (consumed by crates/barellm-cli/src/chat_template.rs tests):
    {case_name: {messages, tools, add_generation_prompt, enable_thinking, expected}}

Payload convention: `tool_calls[].arguments` and `tools[].parameters` (nested
or flat) are stored as JSON *strings* — exactly what the Rust side receives
from OpenAI-style requests and what `render()` consumes. The generator
json.loads them into dicts (document order preserved, Python 3.7+) before
handing them to HF, mirroring how vLLM/transformers serve the same payload.

Never hand-edit the output; rerun this script.
"""

import json
import sys
from pathlib import Path

from transformers.utils.chat_template_utils import (
    _normalize_chat_messages,
    render_jinja_template,
)

REPO = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO / "models" / "nvfp4-official" / "tokenizer-compat" / "chat_template.jinja"
OUT_PATH = REPO / "crates" / "barellm-cli" / "tests" / "fixtures" / "chat_template_goldens.json"

# --- shared payload pieces -------------------------------------------------

# Nested (OpenAI chat-completions) tool spec; `parameters` key order is
# deliberately non-alphabetical (units before city) to pin insertion-order
# preservation through json.loads -> tojson.
WEATHER_PARAMS = json.dumps(
    {
        "type": "object",
        "properties": {
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            "city": {"type": "string", "description": "City name"},
        },
        "required": ["city"],
    }
)
TOOL_NESTED = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": WEATHER_PARAMS,
    },
}
# Flat form (Responses/Anthropic style): template wraps as
# {'type': 'function', 'function': tool} (template line 65).
TOOL_FLAT = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": WEATHER_PARAMS,
}

# --- fixture matrix ---------------------------------------------------------
# Order = brief's 10 cases, then 5 additions pinning semantics the Rust port
# must reproduce (unresolved tool-result runs, empty arguments, non-string
# argument value rendering, effort=off with reasoning history, flat tool wrap).

CASES = {
    # (1) single user, no tools, prompt=true, thinking on
    "single_user_thinking_on": {
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (2) same, enable_thinking=False
    "single_user_thinking_off": {
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": False,
    },
    # (3) system + user, prompt=true
    "system_user": {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hi"},
        ],
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (4) multi-turn user/assistant/user (assistant history: no reasoning key)
    "multi_turn": {
        "messages": [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "And Germany?"},
        ],
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (5) assistant with tool_calls + tool-result message (explicit tool_call_id)
    "assistant_tool_call_history": {
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_0", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": "Sunny, 22C"},
        ],
        "tools": [TOOL_NESTED],
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (6) user + tools, prompt=true
    "user_tools": {
        "messages": [{"role": "user", "content": "Weather in London?"}],
        "tools": [TOOL_NESTED],
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (7) tools + full round-trip history; tool results deliberately REVERSED
    # (call_1 before call_0) to pin the template's text-only reorder pass
    # (template lines 126-174: sort runs by matching assistant call position).
    "tool_round_trip_reordered": {
        "messages": [
            {"role": "user", "content": "Weather in Paris and London?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_0", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                    {
                        "id": "call_1",
                        "name": "get_weather",
                        "arguments": "{\"city\":\"London\",\"units\":\"celsius\"}",
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "London: rain, 12C"},
            {"role": "tool", "tool_call_id": "call_0", "content": "Paris: sunny, 22C"},
            {"role": "user", "content": "Thanks! Which one is warmer?"},
        ],
        "tools": [TOOL_NESTED],
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (8) empty-content user message
    "empty_content_user": {
        "messages": [{"role": "user", "content": ""}],
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (9) content with newlines/unicode
    "unicode_newlines": {
        "messages": [
            {"role": "user", "content": "Line1\nLine2 — café 你好"},
            {"role": "assistant", "content": "Réponse: oui — 好\nsecond line"},
        ],
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (10) assistant history carrying reasoning_content (with surrounding
    # whitespace to pin the template's `| trim`, and the no-separator quirk:
    # reasoning + '</think>' + content concatenate directly).
    "reasoning_history": {
        "messages": [
            {"role": "user", "content": "Why is the sky blue?"},
            {
                "role": "assistant",
                "content": "Because of Rayleigh scattering.",
                "reasoning_content": "  Rayleigh scattering.  ",
            },
            {"role": "user", "content": "Thanks"},
        ],
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    # (11) ADDITION — unresolved tool-result run keeps input order: mixed run
    # (one resolvable cid, one unknown cid, one with NO tool_call_id key which
    # _normalize_chat_messages leaves absent) must NOT be sorted.
    "unresolved_tool_results": {
        "messages": [
            {"role": "user", "content": "Check two things."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_0", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": "A-resolved"},
            {"role": "tool", "tool_call_id": "call_99", "content": "B-unknown"},
            {"role": "tool", "content": "C-no-id"},
        ],
        "tools": [TOOL_NESTED],
        "add_generation_prompt": False,
        "enable_thinking": True,
    },
    # (12) ADDITION — empty-dict and empty-string arguments render no
    # <parameter> blocks and must NOT raise (template line 88 branch).
    "empty_arguments": {
        "messages": [
            {"role": "user", "content": "Do nothing."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_0", "name": "noop", "arguments": "{}"},
                    {"id": "call_1", "name": "noop2", "arguments": ""},
                ],
            },
        ],
        "tools": None,
        "add_generation_prompt": False,
        "enable_thinking": True,
    },
    # (13) ADDITION — non-string argument values render via HF tojson
    # (json.dumps, ensure_ascii=False, ", "/": " separators, insertion order);
    # key order deliberately non-alphabetical.
    "mixed_argument_types": {
        "messages": [
            {"role": "user", "content": "echo"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "name": "echo_back",
                        "arguments": json.dumps(
                            {
                                "s": "x",
                                "n": 3,
                                "b": True,
                                "f": 1.5,
                                "nil": None,
                                "arr": [1, 2, "three"],
                                "obj": {"k": "v", "z": 1},
                            }
                        ),
                    }
                ],
            },
        ],
        "tools": None,
        "add_generation_prompt": False,
        "enable_thinking": True,
    },
    # (14) ADDITION — effort=off with reasoning present in history: template
    # lines 201-206 still render the reasoning inside <think>; generation
    # prompt closes with <think></think> (lines 224-226).
    "thinking_off_with_reasoning_history": {
        "messages": [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "Hello!",
                "reasoning_content": "hidden plan",
            },
        ],
        "tools": None,
        "add_generation_prompt": True,
        "enable_thinking": False,
    },
    # (15) ADDITION — flat tool spec (no "type" key): template wraps as
    # {'type': 'function', 'function': tool} (line 65).
    "flat_tool_spec": {
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [TOOL_FLAT],
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
}


def _arguments_for_hf(a):
    """arguments payload -> HF form. Template line 88: an empty/whitespace
    string renders no <parameter> blocks without raising; anything else must
    be a dict (json.loads preserves document order)."""
    if isinstance(a, str) and a.strip() == "":
        return a
    return json.loads(a)


def to_hf_messages(messages):
    """Fixture messages -> HF dicts: arguments strings become dicts
    (document order preserved), everything else passes through."""
    out = []
    for m in messages:
        m2 = dict(m)
        if "tool_calls" in m2:
            m2["tool_calls"] = [
                {**tc, "arguments": _arguments_for_hf(tc["arguments"])} for tc in m2["tool_calls"]
            ]
        out.append(m2)
    return out


def to_hf_tools(tools):
    """Fixture tools -> HF dicts: parameters strings become dicts."""
    if tools is None:
        return None
    out = []
    for t in tools:
        if t.get("type") == "function":
            fn = {**t["function"], "parameters": json.loads(t["function"]["parameters"])}
            out.append({"type": "function", "function": fn})
        else:
            out.append({**t, "parameters": json.loads(t["parameters"])})
    return out


def render_case(case, template_text):
    msgs = to_hf_messages(case["messages"])
    norm = _normalize_chat_messages(msgs)
    rendered, _ = render_jinja_template(
        conversations=[norm],
        tools=to_hf_tools(case["tools"]),
        documents=None,
        chat_template=template_text,
        return_assistant_tokens_mask=False,
        continue_final_message=False,
        add_generation_prompt=case["add_generation_prompt"],
        enable_thinking=case["enable_thinking"],
    )
    return rendered[0]


def main():
    template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
    out = {}
    for name, case in CASES.items():
        out[name] = {**case, "expected": render_case(case, template_text)}

    # --- self-checks (Step 2 expectations) ---
    assert len(out) >= 10, f"expected >=10 cases, got {len(out)}"
    c1 = out["single_user_thinking_on"]["expected"]
    assert "<|im_start|>" in c1, "case 1 missing im_start markers"
    assert "Reasoning effort is set to high." in c1, "case 1 missing default effort line"
    assert c1.endswith("<|im_start|>assistant\n<think>"), "case 1 generation prompt wrong"
    c2 = out["single_user_thinking_off"]["expected"]
    assert "Reasoning effort is set to off." in c2, "case 2 effort line wrong"
    assert c2.endswith("<|im_start|>assistant\n<think></think>"), "case 2 prompt close wrong"
    # reorder pass actually reordered case 7 (call_0 result before call_1 result)
    c7 = out["tool_round_trip_reordered"]["expected"]
    assert c7.index("Paris: sunny") < c7.index("London: rain"), "case 7 not reordered"
    # case 13 pins json.dumps rendering of non-string values
    c13 = out["mixed_argument_types"]["expected"]
    for frag in (
        "<parameter=s>\nx\n</parameter",
        "<parameter=n>\n3\n</parameter",
        "<parameter=b>\ntrue\n</parameter",
        "<parameter=f>\n1.5\n</parameter",
        "<parameter=nil>\nnull\n</parameter",
        '<parameter=arr>\n[1, 2, "three"]\n</parameter',
        '<parameter=obj>\n{"k": "v", "z": 1}\n</parameter',
    ):
        assert frag in c13, f"case 13 missing {frag!r}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} cases to {OUT_PATH.relative_to(REPO)}")
    print("self-checks: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
