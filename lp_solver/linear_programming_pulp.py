#!/usr/bin/env python3
"""
custom_lp_solver.py

Install:
    pip install pulp numpy matplotlib

Run:
    python custom_lp_solver.py -i lp.json --plot

JSON format example:
{
  "name": "demo_lp",
  "sense": "max",
  "objective": {"x": 3, "y": 2},
  "variables": {
    "x": {"lowBound": 0, "upBound": null},
    "y": {"lowBound": 0, "upBound": null}
  },
  "constraints": [
    {"name": "c1", "coeffs": {"x": 1, "y": 1}, "sense": "<=", "rhs": 4},
    {"name": "c2", "coeffs": {"x": 1, "y": 0}, "sense": "<=", "rhs": 3},
    {"name": "c3", "coeffs": {"x": 0, "y": 1}, "sense": "<=", "rhs": 2}
  ]
}
"""

from __future__ import annotations

import argparse
import json
import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
import pulp


TOL = 1e-7


@dataclass
class Constraint:
    name: str
    coeffs: Dict[str, float]
    sense: str   # "<=", ">=", "="
    rhs: float


def load_lp_spec(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_lp_spec(spec: dict) -> dict:
    """
    Flexible schema:
    - objective can be {"x": 3, "y": 2} or {"coeffs": {...}}
    - variables may be omitted and inferred from objective/constraints
    - constraints may omit names
    """
    spec = dict(spec)

    if "name" not in spec:
        spec["name"] = "custom_lp"

    if "sense" not in spec:
        spec["sense"] = "max"
    spec["sense"] = str(spec["sense"]).strip().lower()
    if spec["sense"] not in {"max", "min"}:
        raise ValueError("sense must be 'max' or 'min'")

    # Objective
    obj = spec.get("objective", {})
    if "coeffs" in obj:
        spec["objective_coeffs"] = {k: float(v) for k, v in obj["coeffs"].items()}
    else:
        spec["objective_coeffs"] = {k: float(v) for k, v in obj.items()}

    # Constraints
    constraints = []
    for i, c in enumerate(spec.get("constraints", []), start=1):
        name = c.get("name", f"c{i}")
        coeffs = c.get("coeffs", {})
        constraints.append(
            Constraint(
                name=name,
                coeffs={k: float(v) for k, v in coeffs.items()},
                sense=str(c["sense"]).strip(),
                rhs=float(c["rhs"]),
            )
        )
    spec["constraints_norm"] = constraints

    # Variables
    variables = spec.get("variables", {})
    spec["variables_norm"] = {}
    for var_name, vinfo in variables.items():
        spec["variables_norm"][var_name] = {
            "lowBound": vinfo.get("lowBound", None),
            "upBound": vinfo.get("upBound", None),
            "cat": vinfo.get("cat", "Continuous"),
        }

    # If variables omitted, infer them
    if not spec["variables_norm"]:
        names = set(spec["objective_coeffs"].keys())
        for c in constraints:
            names.update(c.coeffs.keys())
        for nm in sorted(names):
            spec["variables_norm"][nm] = {"lowBound": None, "upBound": None, "cat": "Continuous"}

    return spec


def build_pulp_model(spec: dict) -> Tuple[pulp.LpProblem, Dict[str, pulp.LpVariable]]:
    sense = pulp.LpMaximize if spec["sense"] == "max" else pulp.LpMinimize
    prob = pulp.LpProblem(spec["name"], sense)

    vars_dict: Dict[str, pulp.LpVariable] = {}
    for name, info in spec["variables_norm"].items():
        vars_dict[name] = pulp.LpVariable(
            name,
            lowBound=info.get("lowBound", None),
            upBound=info.get("upBound", None),
            cat=info.get("cat", "Continuous"),
        )

    # Objective
    obj_expr = pulp.lpSum(
        coeff * vars_dict[var]
        for var, coeff in spec["objective_coeffs"].items()
        if var in vars_dict
    )
    prob += obj_expr

    # Constraints
    for c in spec["constraints_norm"]:
        expr = pulp.lpSum(
            coeff * vars_dict[var]
            for var, coeff in c.coeffs.items()
            if var in vars_dict
        )
        if c.sense == "<=":
            prob += (expr <= c.rhs), c.name
        elif c.sense == ">=":
            prob += (expr >= c.rhs), c.name
        elif c.sense == "=":
            prob += (expr == c.rhs), c.name
        else:
            raise ValueError(f"Unknown constraint sense: {c.sense!r} in constraint {c.name!r}")

    return prob, vars_dict


def solve_lp(prob: pulp.LpProblem) -> int:
    solver = pulp.PULP_CBC_CMD(msg=False)
    return prob.solve(solver)


def get_solution_dict(vars_dict: Dict[str, pulp.LpVariable]) -> Dict[str, float]:
    sol = {}
    for name, v in vars_dict.items():
        val = v.value()
        sol[name] = float(val) if val is not None else float("nan")
    return sol


def print_solver_report(prob: pulp.LpProblem, spec: dict, vars_dict: Dict[str, pulp.LpVariable]) -> None:
    status_str = pulp.LpStatus[prob.status]
    print("=" * 72)
    print(f"Model: {spec['name']}")
    print(f"Status: {status_str}")

    if status_str == "Optimal":
        sol = get_solution_dict(vars_dict)
        obj_val = pulp.value(prob.objective)

        print("\nComment:")
        print("  The LP is feasible and bounded, so it is finitely optimal.")

        print("\nOptimal objective value:")
        print(f"  {obj_val:.10g}")

        print("\nOptimal solution:")
        for k in sorted(sol):
            print(f"  {k} = {sol[k]:.10g}")

    elif status_str == "Unbounded":
        print("\nComment:")
        print("  The LP is unbounded, so there is no finite optimal solution.")

    elif status_str == "Infeasible":
        print("\nComment:")
        print("  The LP is infeasible, so no feasible solution exists.")

    else:
        print("\nComment:")
        print("  Solver did not return a definitive status.")


def constraint_to_line(c: Constraint) -> Tuple[float, float, float]:
    """
    Return a, b, rhs for line a*x + b*y = rhs.
    Used only for 2D plotting.
    """
    a = float(c.coeffs.get("x", 0.0))
    b = float(c.coeffs.get("y", 0.0))
    return a, b, float(c.rhs)


def point_feasible_2d(x: float, y: float, constraints: List[Constraint], var_bounds: Dict[str, dict]) -> bool:
    xb = var_bounds.get("x", {})
    yb = var_bounds.get("y", {})

    if xb.get("lowBound", None) is not None and x < xb["lowBound"] - TOL:
        return False
    if xb.get("upBound", None) is not None and x > xb["upBound"] + TOL:
        return False
    if yb.get("lowBound", None) is not None and y < yb["lowBound"] - TOL:
        return False
    if yb.get("upBound", None) is not None and y > yb["upBound"] + TOL:
        return False

    for c in constraints:
        a = float(c.coeffs.get("x", 0.0))
        b = float(c.coeffs.get("y", 0.0))
        lhs = a * x + b * y
        if c.sense == "<=" and lhs > c.rhs + TOL:
            return False
        if c.sense == ">=" and lhs < c.rhs - TOL:
            return False
        if c.sense == "=" and abs(lhs - c.rhs) > 1e-6:
            return False
    return True


def intersect_lines(l1: Tuple[float, float, float], l2: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
    """
    Solve:
        a1*x + b1*y = c1
        a2*x + b2*y = c2
    """
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        return None
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return float(x), float(y)


def collect_candidate_vertices(spec: dict) -> List[Tuple[float, float]]:
    """
    Enumerate candidate vertices for 2D LP by intersecting all boundary lines,
    then filtering feasible points.
    """
    constraints = spec["constraints_norm"]
    var_bounds = spec["variables_norm"]

    lines: List[Tuple[float, float, float]] = []
    for c in constraints:
        lines.append(constraint_to_line(c))

    # Add bounds as boundary lines
    for var_name in ["x", "y"]:
        b = var_bounds.get(var_name, {})
        lb = b.get("lowBound", None)
        ub = b.get("upBound", None)
        if lb is not None:
            lines.append((1.0, 0.0, float(lb))) if var_name == "x" else lines.append((0.0, 1.0, float(lb)))
        if ub is not None:
            lines.append((1.0, 0.0, float(ub))) if var_name == "x" else lines.append((0.0, 1.0, float(ub)))

    candidates = []
    for l1, l2 in itertools.combinations(lines, 2):
        p = intersect_lines(l1, l2)
        if p is None:
            continue
        x, y = p
        if math.isfinite(x) and math.isfinite(y) and point_feasible_2d(x, y, constraints, var_bounds):
            candidates.append((x, y))

    # Deduplicate
    deduped = []
    for p in candidates:
        if not any(abs(p[0] - q[0]) <= 1e-6 and abs(p[1] - q[1]) <= 1e-6 for q in deduped):
            deduped.append(p)
    return deduped


def estimate_plot_window(spec: dict, vertices: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in vertices]
    ys = [p[1] for p in vertices]

    for var_name, idx in [("x", 0), ("y", 1)]:
        b = spec["variables_norm"].get(var_name, {})
        for key in ["lowBound", "upBound"]:
            val = b.get(key, None)
            if val is not None:
                if idx == 0:
                    xs.append(float(val))
                else:
                    ys.append(float(val))

    if not xs:
        xs = [-10, 10]
    if not ys:
        ys = [-10, 10]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    dx = xmax - xmin
    dy = ymax - ymin
    pad_x = 0.25 * dx if dx > 1e-9 else 5.0
    pad_y = 0.25 * dy if dy > 1e-9 else 5.0

    return xmin - pad_x, xmax + pad_x, ymin - pad_y, ymax + pad_y


def plot_lp_2d(spec: dict, prob: pulp.LpProblem, vars_dict: Dict[str, pulp.LpVariable]) -> None:
    if len(spec["variables_norm"]) != 2 or not {"x", "y"}.issubset(set(spec["variables_norm"].keys())):
        print("\nPlot skipped: feasible-region plotting is only supported for 2 variables named x and y.")
        return

    constraints = spec["constraints_norm"]
    vertices = collect_candidate_vertices(spec)
    x_min, x_max, y_min, y_max = estimate_plot_window(spec, vertices)

    X, Y = np.meshgrid(
        np.linspace(x_min, x_max, 500),
        np.linspace(y_min, y_max, 500),
    )

    feasible = np.ones_like(X, dtype=bool)

    xb = spec["variables_norm"].get("x", {})
    yb = spec["variables_norm"].get("y", {})

    if xb.get("lowBound", None) is not None:
        feasible &= (X >= xb["lowBound"] - TOL)
    if xb.get("upBound", None) is not None:
        feasible &= (X <= xb["upBound"] + TOL)
    if yb.get("lowBound", None) is not None:
        feasible &= (Y >= yb["lowBound"] - TOL)
    if yb.get("upBound", None) is not None:
        feasible &= (Y <= yb["upBound"] + TOL)

    for c in constraints:
        a = float(c.coeffs.get("x", 0.0))
        b = float(c.coeffs.get("y", 0.0))
        lhs = a * X + b * Y
        if c.sense == "<=":
            feasible &= (lhs <= c.rhs + TOL)
        elif c.sense == ">=":
            feasible &= (lhs >= c.rhs - TOL)
        elif c.sense == "=":
            feasible &= (np.abs(lhs - c.rhs) <= 1e-3)
        else:
            raise ValueError(f"Unknown sense {c.sense!r}")

    fig, ax = plt.subplots(figsize=(9, 7))

    # Feasible region shading
    ax.contourf(X, Y, feasible.astype(int), levels=[0.5, 1.5], alpha=0.25)

    # Constraint boundaries
    x_line = np.linspace(x_min, x_max, 600)
    y_line = np.linspace(y_min, y_max, 600)

    for c in constraints:
        a = float(c.coeffs.get("x", 0.0))
        b = float(c.coeffs.get("y", 0.0))
        rhs = float(c.rhs)

        if abs(b) > 1e-12:
            y_vals = (rhs - a * x_line) / b
            ax.plot(x_line, y_vals, linewidth=1.2)
        elif abs(a) > 1e-12:
            x_vals = np.full_like(y_line, rhs / a)
            ax.plot(x_vals, y_line, linewidth=1.2)

    # Feasible vertices
    if vertices:
        vx = [p[0] for p in vertices]
        vy = [p[1] for p in vertices]
        ax.scatter(vx, vy, s=35, zorder=5, label="feasible vertices")

    # Optimal point(s)
    if pulp.LpStatus[prob.status] == "Optimal":
        sol = get_solution_dict(vars_dict)
        opt_x = sol.get("x", None)
        opt_y = sol.get("y", None)
        if opt_x is not None and opt_y is not None and math.isfinite(opt_x) and math.isfinite(opt_y):
            ax.scatter([opt_x], [opt_y], s=120, marker="*", zorder=6, label="optimal solution")

        # Detect multiple optimal vertices
        if vertices:
            obj = spec["objective_coeffs"]
            vals = []
            for p in vertices:
                vals.append(obj.get("x", 0.0) * p[0] + obj.get("y", 0.0) * p[1])

            best = max(vals) if spec["sense"] == "max" else min(vals)
            opt_vertices = [p for p, v in zip(vertices, vals) if abs(v - best) <= 1e-6]

            if len(opt_vertices) > 1:
                ox = [p[0] for p in opt_vertices]
                oy = [p[1] for p in opt_vertices]
                ax.scatter(
                    ox, oy,
                    s=80,
                    marker="o",
                    facecolors="none",
                    edgecolors="red",
                    linewidths=2,
                    label="all optimal vertices"
                )
                if len(opt_vertices) == 2:
                    ax.plot(ox, oy, linestyle="--", linewidth=2, label="optimal edge")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Feasible Region: {spec['name']}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()


def print_optimal_vertices_2d(spec: dict, prob: pulp.LpProblem) -> None:
    if pulp.LpStatus[prob.status] != "Optimal":
        return

    vertices = collect_candidate_vertices(spec)
    if not vertices:
        print("\nNo vertex list found for 2D optimality check.")
        return

    obj = spec["objective_coeffs"]
    scores = []
    for p in vertices:
        scores.append(obj.get("x", 0.0) * p[0] + obj.get("y", 0.0) * p[1])

    best = max(scores) if spec["sense"] == "max" else min(scores)
    opt_vertices = [p for p, s in zip(vertices, scores) if abs(s - best) <= 1e-6]

    print("\nOptimal solution(s) in 2D vertex list:")
    for i, p in enumerate(opt_vertices, start=1):
        print(f"  {i}. (x, y) = ({p[0]:.10g}, {p[1]:.10g})")

    if len(opt_vertices) > 1:
        print("\nComment:")
        print("  There are multiple optimal vertices, so the LP has infinitely many optimal solutions")
        print("  along the edge/face connecting them.")
    else:
        print("\nComment:")
        print("  The optimal solution appears unique among feasible vertices.")


def main():
    parser = argparse.ArgumentParser(description="Custom LP solver with PuLP and optional 2D feasible-region plotting.")
    parser.add_argument("-i", "--input", required=True, help="Path to LP JSON file.")
    parser.add_argument("--plot", action="store_true", help="Plot feasible region if the LP has x and y.")
    args = parser.parse_args()

    spec = load_lp_spec(args.input)
    spec = normalize_lp_spec(spec)

    prob, vars_dict = build_pulp_model(spec)
    solve_lp(prob)

    print_solver_report(prob, spec, vars_dict)

    if pulp.LpStatus[prob.status] == "Optimal" and len(spec["variables_norm"]) == 2 and {"x", "y"}.issubset(set(spec["variables_norm"].keys())):
        print_optimal_vertices_2d(spec, prob)

    if args.plot:
        plot_lp_2d(spec, prob, vars_dict)


if __name__ == "__main__":
    main()