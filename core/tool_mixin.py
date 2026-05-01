"""
core/tool_mixin.py — Fix for Qwen ReAct JSON parsing bug.

When using Qwen with the LangChain ReAct agent, the model sometimes
wraps the entire JSON object as a string inside the first field:

  CORRECT:   {"start_date": "2024-06-01", "end_date": "2024-06-07"}
  QWEN BUG:  {"start_date": '{"start_date": "2024-06-01", "end_date": "2024-06-07"}'}

QwenToolMixin overrides _parse_input() to detect and unwrap this pattern
before Pydantic validation runs. Apply to every BaseTool subclass.
"""

# core/tool_mixin.py
from __future__ import annotations
import json


class QwenToolMixin:
    def _parse_input(self, tool_input, tool_call_id=None):
        # 1. raw string → try JSON parse
        if isinstance(tool_input, str):
            stripped = tool_input.strip()
            if stripped.startswith("{"):
                try:
                    tool_input = json.loads(stripped)
                except json.JSONDecodeError:
                    pass

        # 2. dict with ONE key whose value is a JSON string → unwrap
        if isinstance(tool_input, dict) and len(tool_input) == 1:
            only_value = next(iter(tool_input.values()))
            if isinstance(only_value, str) and only_value.strip().startswith("{"):
                try:
                    tool_input = json.loads(only_value.strip())
                except json.JSONDecodeError:
                    pass

        # 3. comma-separated string → convert to list
        if isinstance(tool_input, dict):
            for key, val in tool_input.items():
                if isinstance(val, str) and "," in val and not val.strip().startswith("{"):
                    tool_input[key] = [v.strip() for v in val.split(",")]

        return super()._parse_input(tool_input, tool_call_id)
