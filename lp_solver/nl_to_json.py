#!/usr/bin/env python3
"""
nl_to_lp_json_ollama.py

Convert a natural-language linear programming problem into a JSON schema using
Ollama.

This version is strict:
- No heuristic fallback
- No regex-based parsing of the LP text
- If Ollama fails or returns invalid JSON, the script exits with an error
- -o writes reliably to the requested file path

Install:
    pip install requests

Example:
    python nl_to_lp_json_ollama.py -i prob.txt --pretty
    python nl_to_lp_json_ollama.py -i prob.txt -o prob.json --pretty
    cat prob.txt | python nl_to_lp_json_ollama.py --stdin --pretty

Environment:
    OLLAMA_URL   default: http://localhost:11434
    OLLAMA_MODEL default: smollm:latest
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional
from urllib import error, request

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")


def read_input(path: Optional[str], use_stdin: bool) -> str:
    if use_stdin or path == "-":
        return sys.stdin.read()
    if not path:
        raise ValueError("Provide --input PATH or --stdin.")
    return Path(path).read_text(encoding="utf-8")


def ollama_generate_json(
    *,
    model: str,
    prompt: str,
    system_prompt: str,
    base_url: str,
    timeout: int = 1200,
) -> Dict[str, Any]:
    """
    Call Ollama's /api/generate endpoint and return the model's JSON output.

    We use /api/generate because it matches completion-style models such as
    smollm:latest.
    """
    url = base_url.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "prompt": f"{system_prompt}\n\n{prompt}",
        "options": {
            "temperature": 0,
        },
    }

    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"})

    try:
        with request.urlopen(req, timeout=timeout) as resp:
            outer = json.loads(resp.read().decode("utf-8"))
    except error.URLError as e:
        raise RuntimeError(
            f"Could not reach Ollama at {base_url!r}. Make sure the server is running. ({e})"
        ) from e

    response_text = outer.get("response", "")
    if not response_text:
        raise RuntimeError(f"Ollama returned an empty response: {outer}")

    try:
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            "Ollama did not return valid JSON.\n"
            f"Raw response:\n{response_text}"
        ) from e


def _to_float(value, field_name: str = "value") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not boolean")

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", value.strip())
        if m:
            return float(m.group(0))
        raise ValueError(f"{field_name} must be numeric, got string {value!r}")

    if isinstance(value, dict):
        for key in ("value", "coef", "coeff", "coefficient", "rhs", "number"):
            if key in value:
                return _to_float(value[key], f"{field_name}.{key}")

        # If the dict itself is already a coefficient map, don't coerce here.
        raise ValueError(f"{field_name} is a nested mapping, not a scalar: {value!r}")

    raise ValueError(f"{field_name} must be numeric, got {type(value).__name__}")


def _unwrap_coeff_map(obj):
    """
    Accept:
      {"S": 40, "P": 65}
      {"coeffs": {"S": 40, "P": 65}}
      {"coeffs": {"coeffs": {"S": 40, "P": 65}}}
    and return the inner coefficient map.
    """
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a coefficient object, got {type(obj).__name__}")

    while set(obj.keys()) == {"coeffs"} and isinstance(obj["coeffs"], dict):
        obj = obj["coeffs"]

    return obj


def normalize_schema(spec: dict, raw_text: str = "") -> dict:
    spec = dict(spec)

    spec["name"] = str(spec.get("name", "natural_language_lp"))
    spec["sense"] = str(spec.get("sense", "max")).strip().lower()
    if spec["sense"] not in {"max", "min"}:
        raise ValueError("sense must be 'max' or 'min'")

    # Objective
    obj = spec.get("objective", {})
    if isinstance(obj, dict):
        obj = _unwrap_coeff_map(obj)
    else:
        raise ValueError("objective must be a mapping")

    spec["objective"] = {str(k): _to_float(v, f"objective[{k}]") for k, v in obj.items()}

    inferred_vars = set(spec["objective"].keys())
    constraints = []

    for i, c in enumerate(spec.get("constraints", []), start=1):
        if not isinstance(c, dict):
            raise ValueError(f"constraint {i} must be an object")

        coeffs_raw = c.get("coeffs", {})
        coeffs_raw = _unwrap_coeff_map(coeffs_raw)

        # If the model gave something like {"coeffs": {"S": 40}}, flatten it.
        coeffs = {str(k): _to_float(v, f"constraint {i} coeffs[{k}]") for k, v in coeffs_raw.items()}
        inferred_vars.update(coeffs.keys())

        constraints.append(
            {
                "name": str(c.get("name", f"c{i}")),
                "coeffs": coeffs,
                "sense": str(c["sense"]).strip(),
                "rhs": _to_float(c["rhs"], f"constraint {i} rhs"),
                "relaxable": bool(c.get("relaxable", True)),
                "weight": _to_float(c.get("weight", 1.0), f"constraint {i} weight"),
                "raw_text": str(c.get("raw_text", "")),
            }
        )

    spec["constraints"] = constraints

    variables = spec.get("variables", {}) or {}
    normalized_vars = {}
    for v, info in variables.items():
        if not isinstance(info, dict):
            raise ValueError(f"variable {v!r} metadata must be an object")

        normalized_vars[str(v)] = {
            "lowBound": None if info.get("lowBound", None) is None else _to_float(info["lowBound"], f"variables[{v}].lowBound"),
            "upBound": None if info.get("upBound", None) is None else _to_float(info["upBound"], f"variables[{v}].upBound"),
            "cat": str(info.get("cat", "Continuous")),
        }
        inferred_vars.add(str(v))

    if not normalized_vars:
        for v in sorted(inferred_vars):
            normalized_vars[v] = {"lowBound": None, "upBound": None, "cat": "Continuous"}

    spec["variables"] = normalized_vars
    if raw_text:
        spec["raw_text"] = raw_text

    return spec

def convert_text_to_schema(text: str, model: str, base_url: str) -> Dict[str, Any]:
    system_prompt = """
You convert natural-language linear programming problems into strict JSON.

Return JSON only. No markdown. No explanation. No code fences.

Schema:
{
  "name": string,
  "sense": "max" | "min",
  "objective": {variable: coefficient, ...} OR {"coeffs": {...}},
  "variables": {
    var: {"lowBound": number|null, "upBound": number|null, "cat": "Continuous"}
  },
  "constraints": [
    {
      "name": string,
      "coeffs": {var: coefficient, ...},
      "sense": "<=|>=|=",
      "rhs": number,
      "relaxable": boolean,
      "weight": number,
      "raw_text": string
    }
  ]
}

Rules:
- Infer all variables mentioned in the problem.
- Use numeric coefficients only.
- Include non-negativity as variable lower bounds when clearly stated.
- Mark clearly non-negotiable constraints as relaxable=false.
- Keep soft preferences relaxable=true and assign a reasonable weight.
- In each constraint, sense must be exactly one of "<=", ">=", or "=".
- Do not output the string "<=|>=|=".
"""
    user_prompt = (
        "Convert this linear programming problem into the exact JSON schema.\n\n"
        f"{text}"
    )
    spec = ollama_generate_json(
        model=model,
        prompt=user_prompt,
        system_prompt=system_prompt,
        base_url=base_url,
    )
    return normalize_schema(spec, raw_text=text)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert natural-language LP text into a JSON schema via Ollama."
    )
    parser.add_argument("-i", "--input", help="Path to input text file. Use - for stdin.")
    parser.add_argument("--stdin", action="store_true", help="Read natural-language LP from stdin.")
    parser.add_argument("-o", "--output", help="Write JSON to this path instead of stdout.")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON with indentation.")
    args = parser.parse_args()

    text = read_input(args.input, args.stdin)
    if not text.strip():
        print("Input is empty.", file=sys.stderr)
        return 2

    spec = convert_text_to_schema(text=text, model=args.model, base_url=args.ollama_url)

    if args.pretty:
        output_text = json.dumps(spec, indent=2, ensure_ascii=False)
    else:
        output_text = json.dumps(spec, ensure_ascii=False)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text + "\n", encoding="utf-8")
    else:
        print(output_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())