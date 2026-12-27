"""Offline scoring demo; no model, API, token or real tool execution."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline_eval import score

row = {
    "row_id": 1,
    "tools": [{"function": {"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}},
        "required": ["city"], "additionalProperties": False,
    }}}],
    "target": {"decision": "call", "tool": "weather", "arguments": {"city": "Lagos"}},
}
for city in ["Lagos", "Abuja"]:
    output = f"<start_function_call>call:weather{{city:<escape>{city}<escape>}}<end_function_call>"
    result = score(row, output)
    print(f"{city}: {'PASS' if result['exact_full_call'] else 'FAIL'} (tool name correct={result['exact_tool']}, arguments exact={result['exact_full_call']})")
