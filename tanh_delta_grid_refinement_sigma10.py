# -*- coding: utf-8 -*-
"""Grid-refinement pilot for the optimal tanh width at sigma_max = 15.

The script compares N = 500, 2000 and 4000.  At every fixed delta it
optimizes xi_c, while the pressure ratio is determined analytically from

    integral_0^1 sigma(xi) dxi = 1,
    max_[0,1] sigma(xi) = 10.

The continuous profile is converted to exact finite-volume cell averages.
Exit velocity is interpolated at xi_p = 4 by the universal function from
functions_2.py.

Search stages:
  1. coarse logarithmic delta grid on [1e-4, 1e-2];
  2. a finer grid between the coarse neighbours of the best point;
  3. one verification at a quadratic vertex, when that vertex is admissible.

Completed (N, delta) tasks are saved after every task and reused on restart.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import functions_2 as kernel
from functions_2 import (
    compute_fluxes_muscl,
    cons_to_prim,
    prim_to_cons,
    step_moving_mesh_pc,
)


# ---------------------------------------------------------------------------
# 1. Problem and search parameters
# ---------------------------------------------------------------------------
GAMMA = 1.4
MU = 10.0
SIGMA_MAX = 10.0
N_LIST = (500, 2000, 4000)
CFL = 0.5
XI_INITIAL = 1.0
XI_EXIT = 4.0
T_END_MAX = 8.0

XI_C_MIN = 0.02
XI_C_MAX = 0.30
PRESSURE_RATIO_MIN = 1.0e-10

# Includes the old bound 10**(-2.5) exactly.
COARSE_LOG_DELTA = np.linspace(-4.0, -2.0, 9)
FINE_POINTS = 9

XI_XATOL = 1.0e-5
XI_MAXITER = 60
MAX_STEPS = 5_000_000
N_WORKERS = 4

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "tanh_delta_grid_refinement_sigma10_results"
RESULTS_CSV = OUT_DIR / "delta_results.csv"
TRACE_CSV = OUT_DIR / "xi_optimization_trace.csv"
BEST_CSV = OUT_DIR / "best_by_grid.csv"
CONFIG_JSON = OUT_DIR / "config.json"


# ---------------------------------------------------------------------------
# 2. Reproducibility and atomic files
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def atomic_csv(rows, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_json(data, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


KERNEL_PATH = Path(kernel.__file__).resolve()
KERNEL_SHA256 = sha256_file(KERNEL_PATH)


def configuration() -> dict:
    return {
        "gamma": GAMMA,
        "mu": MU,
        "sigma_max": SIGMA_MAX,
        "N_list": list(N_LIST),
        "CFL": CFL,
        "xi_initial": XI_INITIAL,
        "xi_exit": XI_EXIT,
        "t_end_max": T_END_MAX,
        "xi_c_bounds": [XI_C_MIN, XI_C_MAX],
        "pressure_ratio_min": PRESSURE_RATIO_MIN,
        "coarse_log_delta": COARSE_LOG_DELTA.tolist(),
        "fine_points": FINE_POINTS,
        "xi_xatol": XI_XATOL,
        "xi_maxiter": XI_MAXITER,
        "workers": N_WORKERS,
        "profile_normalization": "analytic continuous integral",
        "cell_initialization": "exact finite-volume cell averages",
        "exit_interpolation": "functions_2.interpolate_state_at_position",
        "kernel_path": str(KERNEL_PATH),
        "kernel_sha256": KERNEL_SHA256,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": package_version("numpy"),
        "scipy": package_version("scipy"),
        "pandas": package_version("pandas"),
        "matplotlib": package_version("matplotlib"),
    }


# ---------------------------------------------------------------------------
# 3. Analytically normalized tanh profile
# ---------------------------------------------------------------------------
def log_cosh(z):
    z = np.asarray(z, dtype=float)
    return np.logaddexp(z, -z) - np.log(2.0)


def transition_antiderivative(x, xi_c, delta):
    x = np.asarray(x, dtype=float)
    z = (x - xi_c) / delta
    return 0.5 * (x - delta * log_cosh(z))


def transition_integral(a, b, xi_c, delta):
    return transition_antiderivative(b, xi_c, delta) - (
        transition_antiderivative(a, xi_c, delta)
    )


def transition_value(x, xi_c, delta):
    z = np.clip((np.asarray(x, dtype=float) - xi_c) / delta, -350.0, 350.0)
    return 0.5 * (1.0 - np.tanh(z))


def pressure_ratio_for_constraints(xi_c, delta):
    integral_s = float(transition_integral(0.0, 1.0, xi_c, delta))
    s0 = float(transition_value(0.0, xi_c, delta))
    numerator = SIGMA_MAX * integral_s - s0
    denominator = (1.0 - s0) - SIGMA_MAX * (1.0 - integral_s)
    if not np.isfinite(denominator) or abs(denominator) < 1.0e-14:
        return np.nan
    return float(numerator / denominator)


def make_profile(xi_c, delta, n_cells, make_q=True):
    ratio = pressure_ratio_for_constraints(xi_c, delta)
    if not np.isfinite(ratio) or not (PRESSURE_RATIO_MIN <= ratio < 1.0):
        raise ValueError("Infeasible positive pressure ratio")

    integral_s = float(transition_integral(0.0, 1.0, xi_c, delta))
    normalization = ratio + (1.0 - ratio) * integral_s
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("Invalid normalization factor")

    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    s_average = (
        transition_antiderivative(faces[1:], xi_c, delta)
        - transition_antiderivative(faces[:-1], xi_c, delta)
    ) / dx
    sigma = (ratio + (1.0 - ratio) * s_average) / normalization

    sigma_at_zero = (
        ratio + (1.0 - ratio) * transition_value(0.0, xi_c, delta)
    ) / normalization
    sigma_at_one = (
        ratio + (1.0 - ratio) * transition_value(1.0, xi_c, delta)
    ) / normalization

    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise FloatingPointError("Nonphysical cell pressure")
    if not np.isclose(np.mean(sigma), 1.0, rtol=0.0, atol=3.0e-12):
        raise FloatingPointError("Cell averages do not preserve normalization")
    if not np.isclose(sigma_at_zero, SIGMA_MAX, rtol=0.0, atol=3.0e-10):
        raise FloatingPointError("Maximum pressure constraint is not satisfied")

    q0 = None
    if make_q:
        q0 = prim_to_cons(
            MU * sigma,
            np.zeros(n_cells, dtype=float),
            sigma,
            GAMMA,
        )

    return {
        "q0": q0,
        "ratio_raw": float(ratio),
        "normalization": float(normalization),
        "sigma_continuous_min": float(sigma_at_one),
        "sigma_cell_min": float(np.min(sigma)),
        "sigma_cell_max": float(np.max(sigma)),
        "sigma_cell_mean": float(np.mean(sigma)),
    }


def feasible_xi_interval(delta):
    grid = np.linspace(XI_C_MIN, XI_C_MAX, 20001)
    ratios = np.array([pressure_ratio_for_constraints(xi, delta) for xi in grid])
    mask = np.isfinite(ratios) & (ratios >= PRESSURE_RATIO_MIN) & (ratios < 1.0)
    if not np.any(mask):
        return None
    indices = np.flatnonzero(mask)
    lo = float(grid[indices[0]])
    hi = float(grid[indices[-1]])
    if hi - lo < 2.0 * XI_XATOL:
        return None
    margin = min(0.25 * XI_XATOL, 0.1 * (hi - lo))
    return lo + margin, hi - margin


# ---------------------------------------------------------------------------
# 4. Gas dynamics and exact exit event
# ---------------------------------------------------------------------------
def run_to_exit(q0, n_cells):
    q = np.asarray(q0, dtype=float).copy()
    xi_p = XI_INITIAL
    u_p = 0.0
    tau = 0.0
    steps = 0

    while xi_p < XI_EXIT - 1.0e-12 and tau < T_END_MAX - 1.0e-15:
        rho, u_gas, pressure = cons_to_prim(q, GAMMA)
        if (
            not np.all(np.isfinite(q))
            or np.any(~np.isfinite(rho))
            or np.any(~np.isfinite(u_gas))
            or np.any(~np.isfinite(pressure))
            or np.any(rho <= 0.0)
            or np.any(pressure <= 0.0)
        ):
            return {
                "status": "nonphysical_state",
                "u_exit": np.nan,
                "tau_exit": np.nan,
                "steps": steps,
                "theta_exit": np.nan,
            }

        dx = xi_p / n_cells
        sound_speed = np.sqrt(GAMMA * pressure / rho)
        denominator = float(
            np.max(np.abs(u_gas) + sound_speed + abs(u_p))
        )
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise FloatingPointError("Invalid CFL denominator")
        dt = min(CFL * dx / denominator, T_END_MAX - tau)
        if not np.isfinite(dt) or dt <= 0.0:
            raise FloatingPointError("Invalid time step")

        q_new, xi_new, u_new, _ = step_moving_mesh_pc(
            q,
            xi_p,
            u_p,
            dt,
            GAMMA,
            n_cells,
            flux_fn=compute_fluxes_muscl,
        )
        tau_new = tau + dt
        steps += 1

        if xi_new >= XI_EXIT:
            q_exit, xi_exact, u_exit, tau_exit, theta_exit = (
                kernel.interpolate_state_at_position(
                    q,
                    xi_p,
                    u_p,
                    tau,
                    q_new,
                    xi_new,
                    u_new,
                    tau_new,
                    XI_EXIT,
                    n_cells,
                )
            )
            if not np.all(np.isfinite(q_exit)) or xi_exact != XI_EXIT:
                raise FloatingPointError("Invalid interpolated exit state")
            return {
                "status": "reached_exit",
                "u_exit": float(u_exit),
                "tau_exit": float(tau_exit),
                "steps": steps,
                "theta_exit": float(theta_exit),
            }

        q = q_new
        xi_p = float(xi_new)
        u_p = float(u_new)
        tau = float(tau_new)
        if steps >= MAX_STEPS:
            return {
                "status": "step_limit",
                "u_exit": np.nan,
                "tau_exit": np.nan,
                "steps": steps,
                "theta_exit": np.nan,
            }

    return {
        "status": "time_limit",
        "u_exit": np.nan,
        "tau_exit": np.nan,
        "steps": steps,
        "theta_exit": np.nan,
    }


# ---------------------------------------------------------------------------
# 5. Optimize xi_c at a fixed (N, delta)
# ---------------------------------------------------------------------------
def optimize_fixed_delta(task):
    n_cells, delta, stage = task
    n_cells = int(n_cells)
    delta = float(delta)
    started = time.perf_counter()
    trace = []
    cache = {}

    interval = feasible_xi_interval(delta)
    if interval is None:
        return {
            "N": n_cells,
            "delta": delta,
            "log10_delta": float(np.log10(delta)),
            "stage": stage,
            "status": "no_feasible_xi_interval",
            "xi_c": np.nan,
            "u_exit": np.nan,
            "tau_exit": np.nan,
            "steps": 0,
            "theta_exit": np.nan,
            "ratio_raw": np.nan,
            "normalization": np.nan,
            "sigma_continuous_min": np.nan,
            "sigma_cell_min": np.nan,
            "sigma_cell_max": np.nan,
            "sigma_cell_mean": np.nan,
            "transition_cells_10_90": 2.197224577 * delta * n_cells,
            "xi_evaluations": 0,
            "optimizer_success": False,
            "optimizer_message": "no feasible xi interval",
            "task_seconds": time.perf_counter() - started,
        }, trace

    xi_lo, xi_hi = interval

    def evaluate_xi(xi_c):
        key = round(float(xi_c), 14)
        if key in cache:
            return cache[key]

        row = {
            "N": n_cells,
            "delta": delta,
            "log10_delta": float(np.log10(delta)),
            "stage": stage,
            "xi_c": float(xi_c),
            "status": "unknown",
            "u_exit": np.nan,
            "tau_exit": np.nan,
            "steps": 0,
            "theta_exit": np.nan,
            "ratio_raw": np.nan,
            "normalization": np.nan,
            "sigma_continuous_min": np.nan,
            "sigma_cell_min": np.nan,
            "sigma_cell_max": np.nan,
            "sigma_cell_mean": np.nan,
        }
        try:
            profile = make_profile(xi_c, delta, n_cells, make_q=True)
            row.update({k: profile[k] for k in (
                "ratio_raw",
                "normalization",
                "sigma_continuous_min",
                "sigma_cell_min",
                "sigma_cell_max",
                "sigma_cell_mean",
            )})
            simulation = run_to_exit(profile["q0"], n_cells)
            row.update(simulation)
            objective = (
                -float(simulation["u_exit"])
                if simulation["status"] == "reached_exit"
                else 1000.0
            )
        except Exception as exc:
            row["status"] = f"error:{type(exc).__name__}"
            row["error"] = str(exc)[:300]
            objective = 1000.0

        row["objective"] = float(objective)
        row["evaluation_in_task"] = len(trace) + 1
        trace.append(row)
        cache[key] = (float(objective), row)
        return cache[key]

    result = minimize_scalar(
        lambda xi: evaluate_xi(xi)[0],
        bounds=(xi_lo, xi_hi),
        method="bounded",
        options={"xatol": XI_XATOL, "maxiter": XI_MAXITER},
    )
    evaluate_xi(xi_lo)
    evaluate_xi(xi_hi)
    evaluate_xi(float(result.x))

    successful = [r for r in trace if r["status"] == "reached_exit"]
    if not successful:
        return {
            "N": n_cells,
            "delta": delta,
            "log10_delta": float(np.log10(delta)),
            "stage": stage,
            "status": "no_successful_simulation",
            "xi_c": np.nan,
            "u_exit": np.nan,
            "tau_exit": np.nan,
            "steps": 0,
            "theta_exit": np.nan,
            "ratio_raw": np.nan,
            "normalization": np.nan,
            "sigma_continuous_min": np.nan,
            "sigma_cell_min": np.nan,
            "sigma_cell_max": np.nan,
            "sigma_cell_mean": np.nan,
            "transition_cells_10_90": 2.197224577 * delta * n_cells,
            "xi_evaluations": len(trace),
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message),
            "task_seconds": time.perf_counter() - started,
        }, trace

    best = max(successful, key=lambda row: row["u_exit"])
    summary = {
        "N": n_cells,
        "delta": delta,
        "log10_delta": float(np.log10(delta)),
        "stage": stage,
        "status": "ok",
        "xi_c": best["xi_c"],
        "u_exit": best["u_exit"],
        "tau_exit": best["tau_exit"],
        "steps": best["steps"],
        "theta_exit": best["theta_exit"],
        "ratio_raw": best["ratio_raw"],
        "normalization": best["normalization"],
        "sigma_continuous_min": best["sigma_continuous_min"],
        "sigma_cell_min": best["sigma_cell_min"],
        "sigma_cell_max": best["sigma_cell_max"],
        "sigma_cell_mean": best["sigma_cell_mean"],
        "transition_cells_10_90": 2.197224577 * delta * n_cells,
        "xi_evaluations": len(trace),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "task_seconds": time.perf_counter() - started,
    }
    return summary, trace


# ---------------------------------------------------------------------------
# 6. Adaptive delta grids
# ---------------------------------------------------------------------------
def task_key(n_cells, delta):
    return f"{int(n_cells)}|{float(delta):.14e}"


def coarse_tasks():
    tasks = []
    # Largest grids first improve parallel load balancing.
    for n_cells in sorted(N_LIST, reverse=True):
        for log_delta in COARSE_LOG_DELTA:
            tasks.append((n_cells, 10.0 ** float(log_delta), "coarse"))
    return tasks


def fine_tasks(results):
    df = pd.DataFrame(results)
    tasks = []
    for n_cells in N_LIST:
        part = df[
            (df["N"] == n_cells)
            & (df["stage"] == "coarse")
            & (df["status"] == "ok")
        ].sort_values("log10_delta")
        if part.empty:
            continue
        values = part.reset_index(drop=True)
        best_pos = int(values["u_exit"].astype(float).idxmax())
        left_pos = max(0, best_pos - 1)
        right_pos = min(len(values) - 1, best_pos + 1)
        lo = float(values.loc[left_pos, "log10_delta"])
        hi = float(values.loc[right_pos, "log10_delta"])
        if hi <= lo:
            continue
        for log_delta in np.linspace(lo, hi, FINE_POINTS):
            tasks.append((n_cells, 10.0 ** float(log_delta), "fine"))
    return tasks


def quadratic_vertex_tasks(results):
    df = pd.DataFrame(results)
    tasks = []
    for n_cells in N_LIST:
        part = df[
            (df["N"] == n_cells) & (df["status"] == "ok")
        ].copy()
        if len(part) < 3:
            continue
        # Remove duplicate delta values produced by coarse/fine overlap.
        part = (
            part.sort_values("stage")
            .drop_duplicates(subset="log10_delta", keep="last")
            .sort_values("log10_delta")
            .reset_index(drop=True)
        )
        best_pos = int(part["u_exit"].astype(float).idxmax())
        if best_pos == 0 or best_pos == len(part) - 1:
            continue
        three = part.iloc[best_pos - 1:best_pos + 2]
        x = three["log10_delta"].to_numpy(dtype=float)
        y = three["u_exit"].to_numpy(dtype=float)
        coefficients = np.polyfit(x, y, 2)
        a, b, _ = coefficients
        if not np.isfinite(a) or a >= 0.0 or abs(a) < 1.0e-14:
            continue
        vertex = float(-b / (2.0 * a))
        if x[0] < vertex < x[-1]:
            tasks.append((n_cells, 10.0 ** vertex, "quadratic_vertex"))
    return tasks


# ---------------------------------------------------------------------------
# 7. Restartable stage execution
# ---------------------------------------------------------------------------
def load_rows(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    return pd.read_csv(path).to_dict("records")


def execute_stage(tasks, results, traces, completed_keys, stage_name):
    unique_pending = []
    seen = set()
    for task in tasks:
        key = task_key(task[0], task[1])
        if key not in completed_keys and key not in seen:
            unique_pending.append(task)
            seen.add(key)

    if not unique_pending:
        print(f"[{stage_name}] nothing to calculate")
        return results, traces

    print(f"[{stage_name}] pending tasks: {len(unique_pending)}")
    started = time.perf_counter()
    completed_now = 0

    with mp.Pool(processes=N_WORKERS) as pool:
        for summary, task_trace in pool.imap_unordered(
            optimize_fixed_delta, unique_pending, chunksize=1
        ):
            results.append(summary)
            traces.extend(task_trace)
            completed_now += 1
            completed_keys.add(task_key(summary["N"], summary["delta"]))

            results.sort(key=lambda r: (int(r["N"]), float(r["delta"])))
            atomic_csv(results, RESULTS_CSV)
            atomic_csv(traces, TRACE_CSV)

            elapsed = time.perf_counter() - started
            average = elapsed / completed_now
            remaining = len(unique_pending) - completed_now
            eta_hours = average * remaining / 3600.0
            print(
                f"[{stage_name} {completed_now:2d}/{len(unique_pending)}] "
                f"N={summary['N']}, delta={summary['delta']:.8g}, "
                f"status={summary['status']}, xi_c={summary['xi_c']:.9g}, "
                f"u={summary['u_exit']:.12g}, "
                f"cells10-90={summary['transition_cells_10_90']:.3f}, "
                f"ETA~{eta_hours:.2f} h",
                flush=True,
            )
    return results, traces


# ---------------------------------------------------------------------------
# 8. Final tables and plots
# ---------------------------------------------------------------------------
def build_best_table(results):
    df = pd.DataFrame(results)
    rows = []
    for n_cells in N_LIST:
        part = df[(df["N"] == n_cells) & (df["status"] == "ok")]
        if part.empty:
            continue
        best = part.loc[part["u_exit"].astype(float).idxmax()]
        rows.append(
            {
                "N": int(n_cells),
                "dx_initial": 1.0 / n_cells,
                "delta_best_tested": float(best["delta"]),
                "log10_delta_best_tested": float(best["log10_delta"]),
                "xi_c": float(best["xi_c"]),
                "u_exit": float(best["u_exit"]),
                "tau_exit": float(best["tau_exit"]),
                "steps": int(best["steps"]),
                "sigma_continuous_min": float(best["sigma_continuous_min"]),
                "transition_cells_10_90": float(
                    best["transition_cells_10_90"]
                ),
                "source_stage": best["stage"],
                "at_lower_delta_boundary": bool(
                    np.isclose(best["log10_delta"], COARSE_LOG_DELTA[0])
                ),
                "at_upper_delta_boundary": bool(
                    np.isclose(best["log10_delta"], COARSE_LOG_DELTA[-1])
                ),
            }
        )
    atomic_csv(rows, BEST_CSV)
    return rows


def make_plots(results, best_rows):
    df = pd.DataFrame(results)
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 5.8))
    for n_cells in N_LIST:
        part = (
            ok[ok["N"] == n_cells]
            .drop_duplicates(subset="delta", keep="last")
            .sort_values("delta")
        )
        ax.semilogx(
            part["delta"], part["u_exit"], "o-", label=fr"$N={n_cells}$"
        )
    ax.axvline(10.0 ** (-2.5), color="C3", ls="--", lw=1.2,
               label=r"old bound $10^{-2.5}$")
    ax.set_xlabel(r"$\delta$")
    ax.set_ylabel(r"$u_p(\xi_p=4)$")
    ax.set_title(r"Grid sensitivity of the optimal transition width, "
                 r"$\sigma_{\max}=10$")
    ax.grid(True, which="both", ls=":")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "velocity_vs_delta_by_grid.svg")
    fig.savefig(OUT_DIR / "velocity_vs_delta_by_grid.png", dpi=200)
    plt.close(fig)

    if best_rows:
        best = pd.DataFrame(best_rows).sort_values("N")
        fig, (ax_delta, ax_cells) = plt.subplots(1, 2, figsize=(12, 4.8))
        ax_delta.plot(best["N"], best["delta_best_tested"], "o-")
        ax_delta.set_xlabel(r"$N$")
        ax_delta.set_ylabel(r"best tested $\delta$")
        ax_delta.set_yscale("log")
        ax_delta.grid(True, which="both", ls=":")

        ax_cells.plot(best["N"], best["transition_cells_10_90"], "s-")
        ax_cells.axhline(8.0, color="C3", ls="--", lw=1.2, label="8 cells")
        ax_cells.set_xlabel(r"$N$")
        ax_cells.set_ylabel("Cells across 10-90% transition")
        ax_cells.grid(True, ls=":")
        ax_cells.legend()

        fig.tight_layout()
        fig.savefig(OUT_DIR / "optimal_delta_vs_grid.svg")
        fig.savefig(OUT_DIR / "optimal_delta_vs_grid.png", dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Main
# ---------------------------------------------------------------------------
def main():
    if not hasattr(kernel, "interpolate_state_at_position"):
        raise ImportError(
            "The local functions_2.py has no interpolate_state_at_position(). "
            "Use the updated kernel from the final Test 1."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = configuration()
    if CONFIG_JSON.exists():
        with CONFIG_JSON.open("r", encoding="utf-8") as stream:
            old_config = json.load(stream)
        if old_config != config:
            raise RuntimeError(
                "Configuration or functions_2.py changed. Use a new output "
                "directory instead of mixing incompatible calculations."
            )
    else:
        atomic_json(config, CONFIG_JSON)

    results = load_rows(RESULTS_CSV)
    traces = load_rows(TRACE_CSV)
    completed_keys = {
        task_key(row["N"], row["delta"]) for row in results
    }

    print("=" * 78)
    print("SIGMA_MAX = 10: GRID-REFINEMENT PILOT")
    print(f"N values: {N_LIST}; CFL={CFL}; workers={N_WORKERS}")
    print(f"coarse delta range: {10**COARSE_LOG_DELTA[0]:.1e} ... "
          f"{10**COARSE_LOG_DELTA[-1]:.1e}")
    print(f"kernel SHA256: {KERNEL_SHA256}")
    print(f"already completed tasks: {len(completed_keys)}")
    print("=" * 78)

    try:
        results, traces = execute_stage(
            coarse_tasks(), results, traces, completed_keys, "coarse"
        )
        results, traces = execute_stage(
            fine_tasks(results), results, traces, completed_keys, "fine"
        )
        results, traces = execute_stage(
            quadratic_vertex_tasks(results),
            results,
            traces,
            completed_keys,
            "quadratic_vertex",
        )
    except KeyboardInterrupt:
        print(
            "\n[interrupt] Completed (N, delta) tasks are saved. "
            "Run the same command to continue."
        )
        return 130

    best_rows = build_best_table(results)
    make_plots(results, best_rows)

    print("\nBest tested result on each grid:")
    for row in best_rows:
        print(
            f"  N={row['N']:4d}: delta={row['delta_best_tested']:.10g}, "
            f"xi_c={row['xi_c']:.10g}, u_exit={row['u_exit']:.12g}, "
            f"cells10-90={row['transition_cells_10_90']:.3f}, "
            f"stage={row['source_stage']}"
        )

    print("\nSaved:")
    print(f"  {RESULTS_CSV}")
    print(f"  {TRACE_CSV}")
    print(f"  {BEST_CSV}")
    print(f"  {OUT_DIR / 'velocity_vs_delta_by_grid.svg'}")
    print(f"  {OUT_DIR / 'optimal_delta_vs_grid.svg'}")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
