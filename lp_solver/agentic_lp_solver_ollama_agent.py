#!/usr/bin/env python3
"""agentic_lp_solver_ollama.py

Standalone LP solver with an Ollama-backed natural-language front end and an
agentic repair loop for infeasible models.

What this script does
---------------------
1) Reads either a JSON LP spec or a natural-language LP description.
2) Uses Ollama (/api/generate) to convert natural language into LP JSON.
3) Normalizes and validates the JSON.
4) Solves the LP strictly with SciPy.
5) If infeasible, computes a deterministic weighted relaxation diagnostic.
6) Uses Ollama to propose a minimal repair.
7) Re-solves and repeats for a small number of iterations.

Install
-------
    pip install numpy scipy matplotlib

Environment
-----------
    OLLAMA_URL   default: http://localhost:11434
    OLLAMA_MODEL default: smollm:latest

Examples
--------
    python cleaned_agentic_lp_solver_ollama.py -i prob.txt --pretty
    python cleaned_agentic_lp_solver_ollama.py -i lp.json --plot
    python cleaned_agentic_lp_solver_ollama.py -i prob.txt --max-iters 4
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib import error, request

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

TOL = 1e-8
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")


# -----------------------------------------------------------------------------
# Data structures
# -----------------------------------------------------------------------------


@dataclass
class Constraint:
    name: str
    coeffs: Dict[str, float]
    sense: str  # "<=", ">=", "="
    rhs: float
    relaxable: bool = True
    weight: float = 1.0
    raw_text: str = ""


@dataclass
class ParsedLP:
    name: str
    sense: str  # "max" or "min"
    objective_coeffs: Dict[str, float]
    constraints: List[Constraint]
    variables: Dict[str, dict]
    source_kind: str = "json"
    raw_text: str = ""


@dataclass
class SolveResult:
    status: str
    objective_value: Optional[float]
    solution: Dict[str, float]
    slack_values: Dict[str, float]
    min_relaxation: Optional[float] = None


@dataclass
class RepairPlan:
    iteration: int
    reasoning: str
    repaired_lp: Optional[dict] = None
    changed_constraints: Optional[List[str]] = None
    source: str = "ollama"
    raw_response: Optional[dict] = None


# -----------------------------------------------------------------------------
# Input loading
# -----------------------------------------------------------------------------


def load_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_input(path: str):
    txt = load_text(path)
    if Path(path).suffix.lower() == ".json":
        return json.loads(txt)
    return txt


# -----------------------------------------------------------------------------
# Ollama helpers
# -----------------------------------------------------------------------------


def ollama_generate_json(
    *,
    model: str,
    prompt: str,
    system_prompt: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 180,
) -> dict:
    """Call Ollama's /api/generate endpoint and parse the model's JSON response."""
    url = base_url.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "prompt": f"{system_prompt}\n\n{prompt}",
        "options": {"temperature": 0},
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"})

    try:
        with request.urlopen(req, timeout=timeout) as resp:
            outer = json.loads(resp.read().decode("utf-8"))
    except error.URLError as e:
        raise RuntimeError(f"Could not reach Ollama at {base_url!r}. ({e})") from e

    content = outer.get("response", "")
    if not content:
        raise RuntimeError(f"Empty Ollama response: {outer}")

    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Ollama response was not valid JSON. Raw response:\n{content}") from e


# -----------------------------------------------------------------------------
# JSON normalization
# -----------------------------------------------------------------------------


def _to_float(value: Any, field_name: str = "value") -> float:
    """Convert common numeric JSON shapes into float."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not boolean")

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        s = value.strip()
        try:
            return float(s)
        except ValueError:
            pass
        for token in s.replace(",", " ").split():
            try:
                return float(token)
            except ValueError:
                continue
        raise ValueError(f"{field_name} must be numeric, got string {value!r}")

    if isinstance(value, dict):
        for key in ("value", "coef", "coeff", "coefficient", "rhs", "number"):
            if key in value:
                return _to_float(value[key], f"{field_name}.{key}")
        raise ValueError(f"{field_name} is a dict but does not contain a numeric field: {value!r}")

    raise ValueError(f"{field_name} must be numeric, got {type(value).__name__}")


def _unwrap_coeff_map(obj: Any) -> Dict[str, Any]:
    """Accept coeff maps like {'S': 2} or {'coeffs': {'S': 2}} or nested versions."""
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a mapping for coefficients, got {type(obj).__name__}")
    while set(obj.keys()) == {"coeffs"} and isinstance(obj["coeffs"], dict):
        obj = obj["coeffs"]
    return obj


def normalize_spec(spec: dict, *, source_kind: str = "json", raw_text: str = "") -> ParsedLP:
    spec = dict(spec)

    name = str(spec.get("name", "custom_lp"))
    sense = str(spec.get("sense", "max")).strip().lower()
    if sense not in {"max", "min"}:
        raise ValueError("sense must be 'max' or 'min'")

    # Objective
    obj = spec.get("objective", {})
    if not isinstance(obj, dict):
        raise ValueError("objective must be a mapping")
    obj = _unwrap_coeff_map(obj)
    objective_coeffs = {str(k): _to_float(v, f"objective[{k}]") for k, v in obj.items()}

    # Constraints
    constraints: List[Constraint] = []
    inferred_vars = set(objective_coeffs.keys())
    for i, c in enumerate(spec.get("constraints", []), start=1):
        if not isinstance(c, dict):
            raise ValueError(f"constraint {i} must be an object")

        coeffs_raw = _unwrap_coeff_map(c.get("coeffs", {}))
        coeffs = {str(k): _to_float(v, f"constraint {i} coeffs[{k}]") for k, v in coeffs_raw.items()}
        inferred_vars.update(coeffs.keys())

        sense_c = str(c.get("sense", "")).strip()
        if sense_c not in {"<=", ">=", "="}:
            raise ValueError(f"constraint {i} has invalid sense: {sense_c!r}")

        rhs = c.get("rhs", None)
        if rhs is None:
            raise ValueError(f"constraint {i} is missing rhs")

        constraints.append(
            Constraint(
                name=str(c.get("name", f"c{i}")),
                coeffs=coeffs,
                sense=sense_c,
                rhs=_to_float(rhs, f"constraint {i} rhs"),
                relaxable=bool(c.get("relaxable", True)),
                weight=_to_float(c.get("weight", 1.0), f"constraint {i} weight"),
                raw_text=str(c.get("raw_text", "")),
            )
        )

    # Variables
    variables = spec.get("variables", {}) or {}
    normalized_vars: Dict[str, dict] = {}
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

    return ParsedLP(
        name=name,
        sense=sense,
        objective_coeffs=objective_coeffs,
        constraints=constraints,
        variables=normalized_vars,
        source_kind=source_kind,
        raw_text=raw_text,
    )


# -----------------------------------------------------------------------------
# Natural language -> LP JSON using Ollama
# -----------------------------------------------------------------------------


def infer_lp_with_ollama(text: str, *, model: str, base_url: str) -> ParsedLP:
    system_prompt = """
You convert natural-language linear programs into strict JSON.
Return JSON only.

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
- Preserve the meaning of the user's LP.
- Infer variables from the text.
- Use relaxable=false for hard requirements.
- Prefer small weights for soft preferences and larger weights for important constraints.
- Keep coeffs flat: each constraint coeffs must be a simple object like {"S": 2, "P": 3, "D": 5}.
- Do not nest coeffs inside coeffs.
""".strip()

    user_prompt = "Convert this linear program description into the schema exactly. Input:\n" + text
    spec = ollama_generate_json(
        model=model,
        base_url=base_url,
        system_prompt=system_prompt,
        prompt=user_prompt,
    )
    return normalize_spec(spec, source_kind="ollama", raw_text=text)


# -----------------------------------------------------------------------------
# Core LP helpers
# -----------------------------------------------------------------------------


def parsed_to_jsonable(parsed: ParsedLP) -> dict:
    return {
        "name": parsed.name,
        "sense": parsed.sense,
        "objective": parsed.objective_coeffs,
        "variables": parsed.variables,
        "constraints": [
            {
                "name": c.name,
                "coeffs": c.coeffs,
                "sense": c.sense,
                "rhs": c.rhs,
                "relaxable": c.relaxable,
                "weight": c.weight,
                "raw_text": c.raw_text,
            }
            for c in parsed.constraints
        ],
    }


def variable_order(parsed: ParsedLP) -> List[str]:
    return sorted(parsed.variables.keys())


def bounds_list(parsed: ParsedLP, var_order: Sequence[str]) -> List[Tuple[Optional[float], Optional[float]]]:
    bounds = []
    for v in var_order:
        info = parsed.variables.get(v, {})
        if str(info.get("cat", "Continuous")).lower() != "continuous":
            raise NotImplementedError("This script currently solves continuous LPs only.")
        bounds.append((info.get("lowBound", None), info.get("upBound", None)))
    return bounds


def objective_vector(parsed: ParsedLP, var_order: Sequence[str]) -> np.ndarray:
    return np.array([parsed.objective_coeffs.get(v, 0.0) for v in var_order], dtype=float)


def constraint_matrices(parsed: ParsedLP, var_order: Sequence[str]):
    idx = {v: i for i, v in enumerate(var_order)}
    A_ub, b_ub, A_eq, b_eq = [], [], [], []

    for c in parsed.constraints:
        row = np.zeros(len(var_order), dtype=float)
        for var, coef in c.coeffs.items():
            if var in idx:
                row[idx[var]] = coef

        if c.sense == "<=":
            A_ub.append(row)
            b_ub.append(c.rhs)
        elif c.sense == ">=":
            A_ub.append(-row)
            b_ub.append(-c.rhs)
        elif c.sense == "=":
            A_eq.append(row)
            b_eq.append(c.rhs)
        else:
            raise ValueError(f"Unknown constraint sense: {c.sense!r}")

    return (
        np.array(A_ub, dtype=float) if A_ub else None,
        np.array(b_ub, dtype=float) if b_ub else None,
        np.array(A_eq, dtype=float) if A_eq else None,
        np.array(b_eq, dtype=float) if b_eq else None,
    )


# -----------------------------------------------------------------------------
# Strict solve
# -----------------------------------------------------------------------------


def solve_strict(parsed: ParsedLP) -> SolveResult:
    var_order = variable_order(parsed)
    c = objective_vector(parsed, var_order)
    A_ub, b_ub, A_eq, b_eq = constraint_matrices(parsed, var_order)
    bounds = bounds_list(parsed, var_order)

    lp_c = -c if parsed.sense == "max" else c
    res = linprog(lp_c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    sol = {v: float(x) for v, x in zip(var_order, res.x)} if res.success else {}
    obj = float(c @ res.x) if res.success else None
    return SolveResult(status=res.message, objective_value=obj, solution=sol, slack_values={})


# -----------------------------------------------------------------------------
# Deterministic relaxation diagnostic
# -----------------------------------------------------------------------------


def normalized_slack_weight(constraint: Constraint) -> float:
    scale = max(1.0, abs(constraint.rhs), sum(abs(v) for v in constraint.coeffs.values()))
    return constraint.weight / scale


def build_elastic_diagnostic(parsed: ParsedLP, var_order: Sequence[str]):
    """Weighted elastic LP that reveals a minimal relaxation pattern."""
    n = len(var_order)
    x_bounds = bounds_list(parsed, var_order)
    bounds: List[Tuple[Optional[float], Optional[float]]] = list(x_bounds)

    c = [0.0] * n
    A_ub: List[List[float]] = []
    b_ub: List[float] = []
    A_eq: List[List[float]] = []
    b_eq: List[float] = []
    slack_map: Dict[str, List[Tuple[int, float]]] = {}

    def extend_row(base_row: List[float]) -> List[float]:
        return base_row + [0.0] * (len(bounds) - n)

    for cst in parsed.constraints:
        row = [0.0] * n
        for var, coef in cst.coeffs.items():
            if var in var_order:
                row[var_order.index(var)] = coef

        w = normalized_slack_weight(cst)

        if not cst.relaxable:
            if cst.sense == "<=":
                A_ub.append(row)
                b_ub.append(cst.rhs)
            elif cst.sense == ">=":
                A_ub.append([-v for v in row])
                b_ub.append(-cst.rhs)
            elif cst.sense == "=":
                A_eq.append(row)
                b_eq.append(cst.rhs)
            slack_map[cst.name] = []
            continue

        if cst.sense == "<=":
            idx = len(bounds)
            bounds.append((0.0, None))
            row_ext = extend_row(row)
            row_ext[idx] = -1.0
            A_ub.append(row_ext)
            b_ub.append(cst.rhs)
            c.append(w)
            slack_map[cst.name] = [(idx, w)]
        elif cst.sense == ">=":
            idx = len(bounds)
            bounds.append((0.0, None))
            row_ext = extend_row(row)
            row_ext[idx] = 1.0
            A_ub.append([-v for v in row_ext])
            b_ub.append(-cst.rhs)
            c.append(w)
            slack_map[cst.name] = [(idx, w)]
        elif cst.sense == "=":
            sp_idx = len(bounds)
            bounds.append((0.0, None))
            sn_idx = len(bounds)
            bounds.append((0.0, None))
            row_ext = extend_row(row)
            row_ext[sp_idx] = 1.0
            row_ext[sn_idx] = -1.0
            A_eq.append(row_ext)
            b_eq.append(cst.rhs)
            c.extend([w, w])
            slack_map[cst.name] = [(sp_idx, w), (sn_idx, w)]
        else:
            raise ValueError(f"Unknown sense {cst.sense!r}")

    final_dim = len(bounds)

    def pad_rows(rows: List[List[float]]) -> Optional[np.ndarray]:
        if not rows:
            return None
        return np.array([row + [0.0] * (final_dim - len(row)) for row in rows], dtype=float)

    stage1_c = np.array(c + [0.0] * (final_dim - len(c)), dtype=float)
    return (
        stage1_c,
        pad_rows(A_ub),
        np.array(b_ub, dtype=float) if b_ub else None,
        pad_rows(A_eq),
        np.array(b_eq, dtype=float) if b_eq else None,
        bounds,
        slack_map,
    )


def solve_elastic_diagnostic(parsed: ParsedLP) -> SolveResult:
    var_order = variable_order(parsed)
    stage1_c, A_ub, b_ub, A_eq, b_eq, bounds, slack_map = build_elastic_diagnostic(parsed, var_order)

    stage1 = linprog(stage1_c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not stage1.success:
        return SolveResult(
            status=f"Elastic diagnostic failed: {stage1.message}",
            objective_value=None,
            solution={},
            slack_values={},
            min_relaxation=None,
        )

    x = stage1.x
    base_n = len(var_order)
    original_c = objective_vector(parsed, var_order)

    slacks: Dict[str, float] = {}
    for cst in parsed.constraints:
        relax = 0.0
        for idx, _w in slack_map.get(cst.name, []):
            relax += max(0.0, float(x[idx]))
        slacks[cst.name] = relax

    return SolveResult(
        status=stage1.message,
        objective_value=float(original_c @ x[:base_n]),
        solution={v: float(val) for v, val in zip(var_order, x[:base_n])},
        slack_values=slacks,
        min_relaxation=float(stage1.fun),
    )


# -----------------------------------------------------------------------------
# Agentic repair loop
# -----------------------------------------------------------------------------


def constraint_summary(parsed: ParsedLP) -> List[dict]:
    return [
        {
            "name": c.name,
            "coeffs": c.coeffs,
            "sense": c.sense,
            "rhs": c.rhs,
            "relaxable": c.relaxable,
            "weight": c.weight,
            "raw_text": c.raw_text,
        }
        for c in parsed.constraints
    ]


def summarize_diagnostic(parsed: ParsedLP, diag: SolveResult, max_items: int = 8) -> List[dict]:
    items = []
    ranked = sorted(
        ((name, val) for name, val in diag.slack_values.items() if val > 1e-10),
        key=lambda kv: kv[1],
        reverse=True,
    )
    for name, val in ranked[:max_items]:
        c = next((c for c in parsed.constraints if c.name == name), None)
        if c is None:
            continue
        if c.sense == "<=":
            suggested_rhs = c.rhs + val
            direction = f"increase rhs by {val:.10g}"
        elif c.sense == ">=":
            suggested_rhs = c.rhs - val
            direction = f"decrease rhs by {val:.10g}"
        else:
            suggested_rhs = c.rhs
            direction = f"allow symmetric adjustment totaling {val:.10g}"
        items.append(
            {
                "name": c.name,
                "sense": c.sense,
                "current_rhs": c.rhs,
                "suggested_rhs": suggested_rhs,
                "relaxation_amount": val,
                "direction": direction,
                "relaxable": c.relaxable,
                "weight": c.weight,
                "raw_text": c.raw_text,
            }
        )
    return items


def apply_repaired_lp(parsed: ParsedLP, repaired_lp: dict) -> ParsedLP:
    repaired = normalize_spec(repaired_lp, source_kind="ollama-repair", raw_text=parsed.raw_text)
    # Preserve the original objective even if the model drifts.
    repaired.objective_coeffs = dict(parsed.objective_coeffs)
    return repaired


def ask_ollama_for_repair(
    parsed: ParsedLP,
    diag: SolveResult,
    iteration: int,
    *,
    model: str,
    base_url: str,
    history: List[dict],
) -> RepairPlan:
    current_lp = parsed_to_jsonable(parsed)
    diag_summary = summarize_diagnostic(parsed, diag)

    system_prompt = """
You are an LP repair agent.
Your job is to repair an infeasible linear program with the smallest possible changes.
Return JSON only.

Schema:
{
  "reasoning": string,
  "changed_constraints": [string, ...],
  "repaired_lp": {
    "name": string,
    "sense": "max" | "min",
    "objective": {variable: coefficient, ...},
    "variables": {var: {"lowBound": number|null, "upBound": number|null, "cat": "Continuous"}},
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
}

Rules:
- Preserve the objective exactly.
- Change as few constraints as possible.
- Prefer relaxing rhs only; do not change coefficients unless absolutely necessary.
- Prefer the diagnostic suggestions, especially the constraints with the largest suggested relaxations.
- If a constraint is relaxable=false, keep it unchanged unless the whole problem would otherwise be impossible.
- Keep the repaired LP as close as possible to the user's intent.
- Keep coeffs flat; do not nest coeffs inside coeffs.
""".strip()

    user_payload = {
        "iteration": iteration,
        "current_lp": current_lp,
        "strict_status": diag.status,
        "min_weighted_relaxation": diag.min_relaxation,
        "diagnostic_slacks": diag_summary,
        "previous_repairs": history,
        "task": "Return a minimally modified repaired_lp that is likely feasible under a strict solve.",
    }

    resp = ollama_generate_json(
        model=model,
        base_url=base_url,
        system_prompt=system_prompt,
        prompt=json.dumps(user_payload, indent=2),
    )

    repaired = resp.get("repaired_lp")
    if not isinstance(repaired, dict):
        return RepairPlan(iteration=iteration, reasoning="Ollama response missing repaired_lp", source="ollama-invalid", raw_response=resp)

    changed = resp.get("changed_constraints", [])
    if not isinstance(changed, list):
        changed = []

    return RepairPlan(
        iteration=iteration,
        reasoning=str(resp.get("reasoning", "")),
        repaired_lp=repaired,
        changed_constraints=[str(x) for x in changed],
        raw_response=resp,
    )


def maybe_use_diagnostic_fallback(parsed: ParsedLP, diag: SolveResult) -> ParsedLP:
    """Deterministic repair: apply the suggested rhs changes from the elastic diagnostic."""
    new_spec = parsed_to_jsonable(parsed)
    for item in summarize_diagnostic(parsed, diag):
        for c in new_spec["constraints"]:
            if c["name"] == item["name"]:
                c["rhs"] = float(item["suggested_rhs"])
                break
    return normalize_spec(new_spec, source_kind="diagnostic-fallback", raw_text=parsed.raw_text)


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------


def print_model_summary(parsed: ParsedLP) -> None:
    print("=" * 78)
    print(f"Model: {parsed.name}")
    print(f"Sense: {parsed.sense}")
    print(f"Source: {parsed.source_kind}")
    print("Variables:", ", ".join(sorted(parsed.variables.keys())))
    print("Objective:")
    for var, coeff in sorted(parsed.objective_coeffs.items()):
        print(f"  {coeff:+.10g} * {var}")
    print("Constraints:")
    for c in parsed.constraints:
        expr = " + ".join(f"{coef:+.10g}*{var}" for var, coef in sorted(c.coeffs.items())) or "0"
        tag = "hard" if not c.relaxable else f"soft(w={c.weight:g})"
        print(f"  {c.name}: {expr} {c.sense} {c.rhs:.10g}   [{tag}]")


def print_result(title: str, result: SolveResult) -> None:
    print(f"\n{title}")
    print(f"Status: {result.status}")
    if result.min_relaxation is not None:
        print(f"Minimum weighted relaxation: {result.min_relaxation:.10g}")
    if result.objective_value is not None:
        print(f"Objective: {result.objective_value:.10g}")
    if result.slack_values:
        print("Relaxations used:")
        any_relaxed = False
        for name, val in result.slack_values.items():
            if abs(val) > 1e-8:
                any_relaxed = True
                print(f"  {name}: {val:.10g}")
        if not any_relaxed:
            print("  None required.")
    if result.solution:
        print("Solution:")
        for var in sorted(result.solution):
            print(f"  {var} = {result.solution[var]:.10g}")


# -----------------------------------------------------------------------------
# 2D plot helper
# -----------------------------------------------------------------------------


def point_feasible_2d(x: float, y: float, constraints: List[Constraint], vars_info: Dict[str, dict]) -> bool:
    xb = vars_info.get("x", {})
    yb = vars_info.get("y", {})
    if xb.get("lowBound", None) is not None and x < xb["lowBound"] - TOL:
        return False
    if xb.get("upBound", None) is not None and x > xb["upBound"] + TOL:
        return False
    if yb.get("lowBound", None) is not None and y < yb["lowBound"] - TOL:
        return False
    if yb.get("upBound", None) is not None and y > yb["upBound"] + TOL:
        return False
    for c in constraints:
        a = c.coeffs.get("x", 0.0)
        b = c.coeffs.get("y", 0.0)
        lhs = a * x + b * y
        if c.sense == "<=" and lhs > c.rhs + TOL:
            return False
        if c.sense == ">=" and lhs < c.rhs - TOL:
            return False
        if c.sense == "=" and abs(lhs - c.rhs) > 1e-6:
            return False
    return True


def intersect_lines(l1: Tuple[float, float, float], l2: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        return None
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return float(x), float(y)


def collect_vertices(parsed: ParsedLP) -> List[Tuple[float, float]]:
    lines = []
    for c in parsed.constraints:
        lines.append((float(c.coeffs.get("x", 0.0)), float(c.coeffs.get("y", 0.0)), float(c.rhs)))
    for var in ["x", "y"]:
        info = parsed.variables.get(var, {})
        lb = info.get("lowBound", None)
        ub = info.get("upBound", None)
        if lb is not None:
            lines.append((1.0, 0.0, float(lb)) if var == "x" else (0.0, 1.0, float(lb)))
        if ub is not None:
            lines.append((1.0, 0.0, float(ub)) if var == "x" else (0.0, 1.0, float(ub)))

    verts = []
    for l1, l2 in itertools.combinations(lines, 2):
        p = intersect_lines(l1, l2)
        if p is None:
            continue
        if math.isfinite(p[0]) and math.isfinite(p[1]) and point_feasible_2d(p[0], p[1], parsed.constraints, parsed.variables):
            if not any(abs(p[0] - q[0]) <= 1e-6 and abs(p[1] - q[1]) <= 1e-6 for q in verts):
                verts.append(p)
    return verts


def plot_lp_2d(parsed: ParsedLP, solution: Dict[str, float]) -> None:
    if set(parsed.variables.keys()) != {"x", "y"}:
        print("\nPlot skipped: the plotter only supports exactly x and y.")
        return

    verts = collect_vertices(parsed)
    xs = [p[0] for p in verts] or [-10, 10]
    ys = [p[1] for p in verts] or [-10, 10]

    for var in ["x", "y"]:
        info = parsed.variables.get(var, {})
        for key in ["lowBound", "upBound"]:
            val = info.get(key, None)
            if val is not None:
                (xs if var == "x" else ys).append(float(val))

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    pad_x = 0.25 * (x_max - x_min) if x_max > x_min else 5.0
    pad_y = 0.25 * (y_max - y_min) if y_max > y_min else 5.0
    x_min, x_max = x_min - pad_x, x_max + pad_x
    y_min, y_max = y_min - pad_y, y_max + pad_y

    X, Y = np.meshgrid(np.linspace(x_min, x_max, 500), np.linspace(y_min, y_max, 500))
    feasible = np.ones_like(X, dtype=bool)
    for c in parsed.constraints:
        a = float(c.coeffs.get("x", 0.0))
        b = float(c.coeffs.get("y", 0.0))
        lhs = a * X + b * Y
        if c.sense == "<=":
            feasible &= lhs <= c.rhs + TOL
        elif c.sense == ">=":
            feasible &= lhs >= c.rhs - TOL
        else:
            feasible &= np.abs(lhs - c.rhs) <= 1e-3

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.contourf(X, Y, feasible.astype(int), levels=[0.5, 1.5], alpha=0.25)

    x_line = np.linspace(x_min, x_max, 600)
    y_line = np.linspace(y_min, y_max, 600)
    for c in parsed.constraints:
        a = float(c.coeffs.get("x", 0.0))
        b = float(c.coeffs.get("y", 0.0))
        rhs = float(c.rhs)
        if abs(b) > 1e-12:
            ax.plot(x_line, (rhs - a * x_line) / b, linewidth=1.2)
        elif abs(a) > 1e-12:
            ax.plot(np.full_like(y_line, rhs / a), y_line, linewidth=1.2)

    if verts:
        ax.scatter([p[0] for p in verts], [p[1] for p in verts], s=35, zorder=5, label="feasible vertices")

    if set(solution.keys()) >= {"x", "y"}:
        ax.scatter([solution["x"]], [solution["y"]], s=120, marker="*", zorder=6, label="solution")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Feasible Region: {parsed.name}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()


# -----------------------------------------------------------------------------
# Input parsing
# -----------------------------------------------------------------------------


def parse_input(path: str, *, use_ollama_for_nl: bool, ollama_model: str, ollama_url: str) -> ParsedLP:
    raw = load_input(path)
    if isinstance(raw, dict):
        return normalize_spec(raw, source_kind="json", raw_text=json.dumps(raw, indent=2))

    if not use_ollama_for_nl:
        raise RuntimeError(
            "This cleaned-up version does not include a heuristic text parser. "
            "Provide JSON input or enable Ollama."
        )

    return infer_lp_with_ollama(raw, model=ollama_model, base_url=ollama_url)


# -----------------------------------------------------------------------------
# Agent loop
# -----------------------------------------------------------------------------


def agentic_solve(
    parsed: ParsedLP,
    *,
    use_ollama_repair: bool,
    ollama_model: str,
    ollama_url: str,
    max_iters: int,
) -> Tuple[ParsedLP, SolveResult, List[RepairPlan]]:
    history: List[RepairPlan] = []
    current = parsed

    for iteration in range(max_iters + 1):
        strict = solve_strict(current)
        if strict.solution and strict.objective_value is not None:
            return current, strict, history

        diag = solve_elastic_diagnostic(current)
        if iteration == max_iters:
            return current, diag, history

        if not diag.slack_values:
            return current, strict, history

        if use_ollama_repair:
            plan = ask_ollama_for_repair(
                current,
                diag,
                iteration,
                model=ollama_model,
                base_url=ollama_url,
                history=[
                    {
                        "iteration": h.iteration,
                        "reasoning": h.reasoning,
                        "changed_constraints": h.changed_constraints,
                    }
                    for h in history
                ],
            )
            history.append(plan)

            if plan.repaired_lp is not None:
                try:
                    current = apply_repaired_lp(current, plan.repaired_lp)
                    continue
                except Exception as e:
                    print(f"[warn] Ollama repair was invalid; applying deterministic fallback. ({e})")

        current = maybe_use_diagnostic_fallback(current, diag)

    final = solve_strict(current)
    return current, final, history


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone LP solver with Ollama-backed agentic repair and minimal constraint relaxation."
    )
    parser.add_argument("-i", "--input", required=True, help="Path to JSON or natural-language LP description.")
    parser.add_argument("--plot", action="store_true", help="Plot feasible region when variables are x and y.")
    parser.add_argument("--max-iters", type=int, default=4, help="Maximum repair iterations.")
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument("--no-ollama", action="store_true", help="Disable Ollama-based NL parsing and repair.")
    parser.add_argument("--strict-only", action="store_true", help="Do not run the repair loop.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print the parsed JSON LP spec and exit.")
    args = parser.parse_args()

    parsed = parse_input(
        args.input,
        use_ollama_for_nl=not args.no_ollama,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )

    if args.pretty:
        print(json.dumps(parsed_to_jsonable(parsed), indent=2, ensure_ascii=False))
        return

    print_model_summary(parsed)

    if args.strict_only:
        strict = solve_strict(parsed)
        print_result("\nSTRICT SOLVE", strict)
        if args.plot and strict.solution:
            plot_lp_2d(parsed, strict.solution)
        return

    final_model, result, history = agentic_solve(
        parsed,
        use_ollama_repair=not args.no_ollama,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        max_iters=args.max_iters,
    )

    print_result("\nFINAL RESULT", result)

    if history:
        print("\nREPAIR HISTORY")
        for h in history:
            print(f"- Iteration {h.iteration}: {h.reasoning[:180]}")
            if h.changed_constraints:
                print(f"  Changed: {', '.join(h.changed_constraints)}")

    if args.plot and result.solution:
        plot_lp_2d(final_model, result.solution)


if __name__ == "__main__":
    main()
