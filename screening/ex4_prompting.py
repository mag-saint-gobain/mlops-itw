from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import json


class MockLLM:
    """Toy model that decides whether to emit a tool call based on pre‑filled policies.
    - If prompt contains "[POLICY] FORCE_CALC", it must emit: TOOL:calc {json}
    - If prompt contains "[POLICY] FORCE_NONE", it must emit: FINAL: <answer>
    - Otherwise AUTO: it may emit a tool call if the question looks numeric.
    """
    def complete(self, prompt: str) -> str:
        p = prompt.lower()
        question = _extract_between(prompt, "[QUESTION]", "[/QUESTION]").strip()
        if "force_calc" in p:
            op, a, b = _detect_arith(question)
            if op is None:
                return "TOOL:calc {\"op\":\"add\",\"a\":2,\"b\":2}"
            return f"TOOL:calc {{\"op\":\"{op}\",\"a\":{a},\"b\":{b}}}"
        if "force_none" in p:
            return "FINAL: Using mental math only, no tools were called."
        # AUTO
        op, a, b = _detect_arith(question)
        if op is not None:
            return f"TOOL:calc {{\"op\":\"{op}\",\"a\":{a},\"b\":{b}}}"
        return "FINAL: No computation needed."




def _extract_between(s: str, start: str, end: str) -> str:
    i = s.find(start)
    j = s.find(end)
    if i == -1 or j == -1 or j <= i:
        return ""
    return s[i+len(start):j]




def _detect_arith(q: str) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    """Detect simple a<op>b where op in + - * /. Return (op_name, a, b) or (None, None, None)."""
    expr = q.replace(" ", "")
    for sym, name in (("+","add"),("-","sub"),("*","mul"),("/","div")):
        if sym in expr:
            parts = expr.split(sym, 1)
    if parts[0].isdigit() and parts[1].isdigit():
        return name, int(parts[0]), int(parts[1])
    return None, None, None


# Simple tool executor


def calc_tool(params: Dict[str, Any]) -> float:
    op = params.get("op"); a = float(params.get("a", 0)); b = float(params.get("b", 0))
    if op == "add": 
        return a + b
    if op == "sub": 
        return a - b
    if op == "mul": 
        return a * b
    if op == "div": 
        return a / b if b else float("inf")
    return a + b


# TODO 1: Implement call_manager(question, mode) where mode in {"auto","force_calc","force_none"}
# - Build a prompt with a pre‑filled policy header like: [POLICY] FORCE_CALC or FORCE_NONE.
# - Wrap the user question as: [QUESTION] ... [/QUESTION].
# - Send to MockLLM.complete and parse its output:
# * If it starts with "TOOL:calc ", parse the JSON, execute calc_tool, then produce a FINAL answer string.
# * If it starts with "FINAL:", return it as the final answer.
# - Return a dict: {"mode": str, "raw": str, "tool": str|None, "tool_result": Any|None, "final": str}


# TODO 2: Write 3 assertions:
# - auto on "What is 7*6?" yields a calc tool call and final=42
# - force_none on same question yields no tool call (raw startswith "FINAL:")
# - force_calc on "2+2" yields tool call and final=4


# TODO 3: (discussion) How would you do this with a real API?
# - Compare prompt pre‑fill vs. explicit API flags (e.g., tool_choice=required/none/auto)
# - Telemetry: track mode, whether a tool was called, latency of tool vs. model
# - Safety: ensure JSON schema validation; timeouts and retries on tool execution