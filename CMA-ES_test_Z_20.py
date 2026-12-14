# -*- coding: utf-8 -*-
"""CMA-ES optimization of a 20-knot pressure profile.

This version is intended for the Variant-2 ALE kernel in ``functions_2.py``.
It uses the common ``interpolate_state_at_position`` function to evaluate the
piston velocity exactly at ``xi_p = XI_EXIT``.

Run normally (a new directory is used, so an old optimization is never mixed
with this one):

    python CMA-ES_test_m20_updated.py

If the run is interrupted, the same command resumes the last fully completed
generation.  To discard a checkpoint deliberately, rename or remove the
output directory first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import platform
import sys
import time
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cma
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

import functions_2 as kernel
from functions_2 import (
    compute_fluxes_muscl,
    cons_to_prim,
    prim_to_cons,
    step_moving_mesh_pc,
)


# ---------------------------------------------------------------------------
# 1. Physical, numerical and optimization parameters
# ---------------------------------------------------------------------------
GAMMA = 1.4
MU = 10.0
N = 500
CFL = 0.5
XI_EXIT = 4.0
T_END_MAX = 8.0

M_KNOTS = 20
XI_KNOTS = np.linspace(0.0, 1.0, M_KNOTS)

LOG_P_MIN = -2.0
LOG_P_MAX = 2.0
SIGMA_MAX = 10.0

SIGMA0 = 0.8
POPSIZE = 24
MAXITER = 250
N_WORKERS = 4
SEED = 42

# A checkpoint is written after every complete generation.  This changes only
# fault tolerance, not the optimization trajectory.
CHECKPOINT_EVERY = 1

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "opt_spline20_variant2"
CHECKPOINT = OUT_DIR / "checkpoint.pkl"
CANDIDATES_CSV = OUT_DIR / "candidates.csv"
GENERATIONS_CSV = OUT_DIR / "generations.csv"
BEST_KNOTS_CSV = OUT_DIR / "best_knots.csv"
BEST_PROFILE_CSV = OUT_DIR / "best_profile.csv"
BEST_SUMMARY_JSON = OUT_DIR / "best_summary.json"

PENALTY_INVALID = 1000.0
MAX_STEPS = 2_000_000


# ---------------------------------------------------------------------------
# 2. Reproducibility helpers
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


def optimization_config() -> dict:
    return {
        "gamma": GAMMA,
        "mu": MU,
        "N": N,
        "CFL": CFL,
        "xi_initial": 1.0,
        "xi_exit": XI_EXIT,
        "t_end_max": T_END_MAX,
        "m_knots": M_KNOTS,
        "xi_knots": XI_KNOTS.tolist(),
        "log_p_min": LOG_P_MIN,
        "log_p_max": LOG_P_MAX,
        "sigma_max": SIGMA_MAX,
        "sigma0": SIGMA0,
        "popsize": POPSIZE,
        "maxiter": MAXITER,
        "workers": N_WORKERS,
        "seed": SEED,
        "flux": "MUSCL/minmod on internal faces; first order on walls",
        "exit_interpolation": "functions_2.interpolate_state_at_position",
    }


def config_fingerprint(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


CONFIG = optimization_config()
CONFIG_FINGERPRINT = config_fingerprint(CONFIG)
KERNEL_PATH = Path(kernel.__file__).resolve()
KERNEL_SHA256 = sha256_file(KERNEL_PATH)


# ---------------------------------------------------------------------------
# 3. Pressure profile
# ---------------------------------------------------------------------------
def make_profile(log_params, n_cells=N, make_q=True):
    """Build the normalized PCHIP profile and its complete metadata.

    The optimized variables are x_k = log10(p_raw,k).  The interpolated raw
    cell-centre profile is divided by its discrete mean C.  Therefore the
    physical dimensionless pressure is sigma = p_raw / C, and the pressure
    constraint is applied to the actual normalized cell-centre profile.
    """
    x = np.asarray(log_params, dtype=float)
    if x.shape != (M_KNOTS,):
        raise ValueError(f"Expected {M_KNOTS} parameters, got shape {x.shape}")

    p_knots_raw = 10.0 ** x
    interpolator = PchipInterpolator(XI_KNOTS, p_knots_raw, extrapolate=True)
    xi_centers = (np.arange(n_cells, dtype=float) + 0.5) / n_cells
    p_cells_raw = np.maximum(interpolator(xi_centers), 1.0e-10)

    normalization = float(np.mean(p_cells_raw))
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise FloatingPointError("Invalid profile normalization factor")

    sigma_cells = p_cells_raw / normalization
    sigma_knots = p_knots_raw / normalization
    rho_cells = MU * sigma_cells

    q0 = None
    if make_q:
        q0 = prim_to_cons(
            rho_cells,
            np.zeros(n_cells, dtype=float),
            sigma_cells,
            GAMMA,
        )

    return {
        "q0": q0,
        "xi_centers": xi_centers,
        "p_knots_raw": p_knots_raw,
        "p_cells_raw": p_cells_raw,
        "normalization": normalization,
        "sigma_knots": sigma_knots,
        "sigma_cells": sigma_cells,
        "rho_cells": rho_cells,
        "sigma_min": float(np.min(sigma_cells)),
        "sigma_max": float(np.max(sigma_cells)),
        "sigma_mean": float(np.mean(sigma_cells)),
    }


# ---------------------------------------------------------------------------
# 4. Gas-dynamic calculation and exact exit event
# ---------------------------------------------------------------------------
def run_simulation(q0, n_cells=N, xi_exit=XI_EXIT):
    q = np.asarray(q0, dtype=float).copy()
    xi_p = 1.0
    u_p = 0.0
    tau = 0.0
    steps = 0

    while xi_p < xi_exit - 1.0e-12 and tau < T_END_MAX - 1.0e-15:
        rho, u_gas, pressure = cons_to_prim(q, GAMMA)
        if (
            not np.all(np.isfinite(q))
            or not np.all(np.isfinite(rho))
            or not np.all(np.isfinite(u_gas))
            or not np.all(np.isfinite(pressure))
            or np.any(rho <= 0.0)
            or np.any(pressure <= 0.0)
        ):
            return {
                "status": "nonphysical_state",
                "u_exit": np.nan,
                "tau_exit": np.nan,
                "steps": steps,
                "theta_exit": np.nan,
                "xi_last": xi_p,
                "tau_last": tau,
            }

        dx = xi_p / n_cells
        sound_speed = np.sqrt(GAMMA * pressure / rho)
        denominator = float(
            np.max(np.abs(u_gas) + sound_speed + abs(u_p))
        )
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise FloatingPointError("Invalid CFL denominator")

        dt = CFL * dx / denominator
        dt = min(dt, T_END_MAX - tau)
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

        if xi_new >= xi_exit:
            # Use exactly the same universal interpolation as in Test 1.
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
                    xi_exit,
                    n_cells,
                )
            )
            if not np.all(np.isfinite(q_exit)):
                raise FloatingPointError("Non-finite interpolated exit state")
            return {
                "status": "reached_exit",
                "u_exit": float(u_exit),
                "tau_exit": float(tau_exit),
                "steps": steps,
                "theta_exit": float(theta_exit),
                "xi_last": float(xi_exact),
                "tau_last": float(tau_exit),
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
                "xi_last": xi_p,
                "tau_last": tau,
            }

    return {
        "status": "time_limit",
        "u_exit": np.nan,
        "tau_exit": np.nan,
        "steps": steps,
        "theta_exit": np.nan,
        "xi_last": float(xi_p),
        "tau_last": float(tau),
    }


# ---------------------------------------------------------------------------
# 5. One CMA-ES objective evaluation (must remain a top-level worker function)
# ---------------------------------------------------------------------------
def empty_info(status, error=""):
    return {
        "status": status,
        "error": error,
        "u_exit": np.nan,
        "tau_exit": np.nan,
        "steps": 0,
        "theta_exit": np.nan,
        "xi_last": np.nan,
        "tau_last": np.nan,
        "normalization": np.nan,
        "sigma_min": np.nan,
        "sigma_max": np.nan,
        "sigma_mean": np.nan,
        "p_knots_raw": [np.nan] * M_KNOTS,
        "sigma_knots": [np.nan] * M_KNOTS,
    }


def evaluate_point(log_params):
    x = np.asarray(log_params, dtype=float)
    if x.shape != (M_KNOTS,) or not np.all(np.isfinite(x)):
        return PENALTY_INVALID, empty_info("invalid_parameters")
    if np.any(x < LOG_P_MIN) or np.any(x > LOG_P_MAX):
        return PENALTY_INVALID, empty_info("out_of_bounds")

    try:
        profile = make_profile(x, N, make_q=True)
        info = empty_info("profile_ready")
        info.update(
            {
                "normalization": profile["normalization"],
                "sigma_min": profile["sigma_min"],
                "sigma_max": profile["sigma_max"],
                "sigma_mean": profile["sigma_mean"],
                "p_knots_raw": profile["p_knots_raw"].tolist(),
                "sigma_knots": profile["sigma_knots"].tolist(),
            }
        )

        if not np.all(np.isfinite(profile["q0"])):
            info["status"] = "nonfinite_initial_state"
            return PENALTY_INVALID, info

        if profile["sigma_max"] > SIGMA_MAX:
            info["status"] = "pressure_constraint"
            penalty = 5.0 + 10.0 * (profile["sigma_max"] - SIGMA_MAX)
            return float(penalty), info

        simulation = run_simulation(profile["q0"], N, XI_EXIT)
        info.update(simulation)
        if simulation["status"] != "reached_exit":
            return PENALTY_INVALID, info
        if not np.isfinite(simulation["u_exit"]):
            info["status"] = "nonfinite_exit_speed"
            return PENALTY_INVALID, info

        return -float(simulation["u_exit"]), info

    except Exception as exc:  # Keep a bad candidate from terminating the run.
        info = empty_info(f"error:{type(exc).__name__}", str(exc)[:500])
        return PENALTY_INVALID, info


# ---------------------------------------------------------------------------
# 6. Logs and checkpoints
# ---------------------------------------------------------------------------
def candidate_row(generation, candidate, call, x, fitness, info):
    row = {
        "generation": generation,
        "candidate": candidate,
        "call": call,
        "status": info["status"],
        "error": info.get("error", ""),
        "fitness": float(fitness),
        "u_exit": info.get("u_exit", np.nan),
        "tau_exit": info.get("tau_exit", np.nan),
        "steps": info.get("steps", 0),
        "theta_exit": info.get("theta_exit", np.nan),
        "xi_last": info.get("xi_last", np.nan),
        "tau_last": info.get("tau_last", np.nan),
        "normalization": info.get("normalization", np.nan),
        "sigma_min_cells": info.get("sigma_min", np.nan),
        "sigma_max_cells": info.get("sigma_max", np.nan),
        "sigma_mean_cells": info.get("sigma_mean", np.nan),
    }
    p_raw = info.get("p_knots_raw", [np.nan] * M_KNOTS)
    sigma_knots = info.get("sigma_knots", [np.nan] * M_KNOTS)
    for k in range(M_KNOTS):
        row[f"x_{k + 1:02d}"] = float(x[k])
        row[f"p_raw_{k + 1:02d}"] = float(p_raw[k])
        row[f"sigma_node_{k + 1:02d}"] = float(sigma_knots[k])
    return row


def atomic_pickle(data, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def atomic_csv(rows, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def save_checkpoint(
    es,
    iteration_completed,
    eval_count,
    candidate_rows,
    generation_rows,
    best_u,
    best_x,
    best_info,
):
    state = {
        "format_version": 2,
        "es_dump": pickle.dumps(es, protocol=pickle.HIGHEST_PROTOCOL),
        "iteration_completed": iteration_completed,
        "eval_count": eval_count,
        "candidate_rows": list(candidate_rows),
        "generation_rows": list(generation_rows),
        "best_u": float(best_u),
        "best_x": None if best_x is None else np.asarray(best_x).copy(),
        "best_info": best_info,
        "config": CONFIG,
        "config_fingerprint": CONFIG_FINGERPRINT,
        "kernel_path": str(KERNEL_PATH),
        "kernel_sha256": KERNEL_SHA256,
        "timestamp": time.time(),
    }
    atomic_pickle(state, CHECKPOINT)
    atomic_csv(candidate_rows, CANDIDATES_CSV)
    atomic_csv(generation_rows, GENERATIONS_CSV)
    print(
        f"  [checkpoint] completed generation={iteration_completed}, "
        f"evaluations={eval_count}",
        flush=True,
    )


def load_checkpoint():
    if not CHECKPOINT.exists():
        return None
    with CHECKPOINT.open("rb") as stream:
        state = pickle.load(stream)

    if state.get("format_version") != 2:
        raise RuntimeError("Checkpoint format is incompatible with this script")
    if state.get("config_fingerprint") != CONFIG_FINGERPRINT:
        raise RuntimeError(
            "Checkpoint parameters differ from the current script. "
            "Use a new output directory for a new optimization."
        )
    if state.get("kernel_sha256") != KERNEL_SHA256:
        raise RuntimeError(
            "functions_2.py changed after the checkpoint was created. "
            "Do not mix results obtained with different kernels."
        )
    return state


# ---------------------------------------------------------------------------
# 7. Final result files
# ---------------------------------------------------------------------------
def save_final_results(best_x, best_u_from_search, verified_info, candidate_rows):
    profile = make_profile(best_x, N, make_q=False)

    knots = pd.DataFrame(
        {
            "k": np.arange(1, M_KNOTS + 1),
            "xi_k": XI_KNOTS,
            "x_k_log10_p_raw": best_x,
            "p_k_raw": profile["p_knots_raw"],
            "sigma_k_normalized": profile["sigma_knots"],
        }
    )
    knots.to_csv(BEST_KNOTS_CSV, index=False)

    profile_table = pd.DataFrame(
        {
            "cell": np.arange(1, N + 1),
            "xi_center": profile["xi_centers"],
            "p_raw": profile["p_cells_raw"],
            "sigma_normalized": profile["sigma_cells"],
            "rho_normalized": profile["rho_cells"],
        }
    )
    profile_table.to_csv(BEST_PROFILE_CSV, index=False)

    valid = [r for r in candidate_rows if r["status"] == "reached_exit"]
    summary = {
        "result": {
            "best_u_exit_search": float(best_u_from_search),
            "best_u_exit_verified": float(verified_info["u_exit"]),
            "tau_exit_verified": float(verified_info["tau_exit"]),
            "steps_verified": int(verified_info["steps"]),
            "theta_exit_verified": float(verified_info["theta_exit"]),
            "normalization": float(profile["normalization"]),
            "sigma_min_cells": float(profile["sigma_min"]),
            "sigma_max_cells": float(profile["sigma_max"]),
            "sigma_mean_cells": float(profile["sigma_mean"]),
            "best_log_parameters": np.asarray(best_x).tolist(),
            "raw_knot_pressures": profile["p_knots_raw"].tolist(),
            "normalized_knot_pressures": profile["sigma_knots"].tolist(),
            "successful_candidates": len(valid),
            "total_candidates": len(candidate_rows),
        },
        "configuration": CONFIG,
        "provenance": {
            "created_unix_time": time.time(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": package_version("numpy"),
            "scipy": package_version("scipy"),
            "pandas": package_version("pandas"),
            "matplotlib": package_version("matplotlib"),
            "cma": package_version("cma"),
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "kernel_path": str(KERNEL_PATH),
            "kernel_sha256": KERNEL_SHA256,
            "config_fingerprint": CONFIG_FINGERPRINT,
        },
    }
    tmp = BEST_SUMMARY_JSON.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    os.replace(tmp, BEST_SUMMARY_JSON)

    df = pd.DataFrame(candidate_rows)
    ok = df[df["status"] == "reached_exit"].copy()
    ok["best_so_far"] = ok["u_exit"].cummax()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(ok["call"], ok["best_so_far"], color="C0", lw=1.6)
    axes[0].set_xlabel("Objective evaluation")
    axes[0].set_ylabel(r"Best $u_p(\xi_p=4)$")
    axes[0].set_title("CMA-ES convergence")
    axes[0].grid(True, ls=":")

    axes[1].plot(
        profile["xi_centers"],
        profile["sigma_cells"],
        color="C3",
        lw=1.8,
        label="normalized cell-centre profile",
    )
    axes[1].plot(
        XI_KNOTS,
        profile["sigma_knots"],
        "o",
        color="C1",
        ms=4,
        label="normalized knots",
    )
    axes[1].axhline(SIGMA_MAX, color="black", ls="--", lw=1, label="limit")
    axes[1].set_xlabel(r"$\xi$")
    axes[1].set_ylabel(r"$\sigma$")
    axes[1].set_title("Best pressure profile")
    axes[1].grid(True, ls=":")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "cma_result.png", dpi=220)
    fig.savefig(OUT_DIR / "cma_result.svg")
    plt.close(fig)


def print_best_knots(best_x):
    profile = make_profile(best_x, N, make_q=False)
    print("\nBest pressure knots (copy also saved to best_knots.csv):")
    print(" k       xi_k       x_k=log10(p_raw)          p_raw       sigma_normalized")
    for k in range(M_KNOTS):
        print(
            f"{k + 1:2d}  {XI_KNOTS[k]:10.7f}  {best_x[k]:20.12g}  "
            f"{profile['p_knots_raw'][k]:13.8g}  "
            f"{profile['sigma_knots'][k]:21.12g}"
        )
    print(f"\nDiscrete normalization C = {profile['normalization']:.12g}")
    print(f"Actual cell-centre min     = {profile['sigma_min']:.12g}")
    print(f"Actual cell-centre max     = {profile['sigma_max']:.12g}")
    print(f"Actual cell-centre mean    = {profile['sigma_mean']:.12g}")


# ---------------------------------------------------------------------------
# 8. Main optimization loop
# ---------------------------------------------------------------------------
def check_kernel_interface():
    if not hasattr(kernel, "interpolate_state_at_position"):
        raise ImportError(
            "The local functions_2.py has no interpolate_state_at_position(). "
            "Copy the updated kernel used by the final Test 1 before running."
        )


def run_benchmark():
    """Run one uniform candidate and give a first local wall-time estimate."""
    check_kernel_interface()
    print("[benchmark] One uniform-profile gas-dynamic calculation...")
    started = time.perf_counter()
    fitness, info = evaluate_point(np.zeros(M_KNOTS, dtype=float))
    elapsed = time.perf_counter() - started

    print(f"status        : {info['status']}")
    print(f"wall time     : {elapsed:.3f} s")
    print(f"steps         : {info.get('steps', 0)}")
    print(f"u_exit        : {info.get('u_exit', np.nan):.12g}")
    print(f"tau_exit      : {info.get('tau_exit', np.nan):.12g}")
    print(f"fitness       : {fitness:.12g}")
    if info["status"] == "reached_exit":
        total_evaluations = POPSIZE * MAXITER
        ideal_hours = elapsed * total_evaluations / N_WORKERS / 3600.0
        print(
            f"idealized full-search estimate ({total_evaluations} evaluations, "
            f"{N_WORKERS} workers): {ideal_hours:.2f} h"
        )
        print(
            "For planning, allow roughly 1.15-1.35 times this value because "
            "candidate runtimes differ and there is multiprocessing/I/O overhead."
        )
    return 0


def main():
    check_kernel_interface()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = load_checkpoint()

    if state is None:
        x0 = np.zeros(M_KNOTS, dtype=float)
        es = cma.CMAEvolutionStrategy(
            x0,
            SIGMA0,
            {
                "bounds": [LOG_P_MIN, LOG_P_MAX],
                "popsize": POPSIZE,
                "verbose": -9,
                "seed": SEED,
            },
        )
        start_iteration = 0
        eval_count = 0
        candidate_rows = []
        generation_rows = []
        best_u = -np.inf
        best_x = None
        best_info = None
        print("[fresh] New search; old checkpoints are not used.")
    else:
        es = pickle.loads(state["es_dump"])
        start_iteration = int(state["iteration_completed"])
        eval_count = int(state["eval_count"])
        candidate_rows = list(state["candidate_rows"])
        generation_rows = list(state["generation_rows"])
        best_u = float(state["best_u"])
        best_x = state["best_x"]
        best_info = state["best_info"]
        print(
            f"[resume] completed generations={start_iteration}, "
            f"evaluations={eval_count}, best={best_u:.12g}"
        )

    print("=" * 78)
    print(
        f"CMA-ES: M={M_KNOTS}, N={N}, CFL={CFL}, popsize={POPSIZE}, "
        f"maxiter={MAXITER}, workers={N_WORKERS}, seed={SEED}"
    )
    print(
        f"log10(p_raw) in [{LOG_P_MIN}, {LOG_P_MAX}], "
        f"actual normalized sigma_max <= {SIGMA_MAX}"
    )
    print(f"Kernel: {KERNEL_PATH}")
    print(f"Kernel SHA256: {KERNEL_SHA256}")
    print(f"Output: {OUT_DIR}")
    print("=" * 78)

    wall_start = time.perf_counter()
    completed = start_iteration

    try:
        with mp.Pool(processes=N_WORKERS) as pool:
            for iteration in range(start_iteration, MAXITER):
                if es.stop():
                    print(f"[stop] CMA-ES stop condition before generation {iteration + 1}")
                    break

                generation = iteration + 1
                generation_start = time.perf_counter()
                points = es.ask()
                results = pool.map(evaluate_point, points, chunksize=1)
                fitness = [item[0] for item in results]
                infos = [item[1] for item in results]
                es.tell(points, fitness)

                generation_u = []
                generation_steps = []
                for candidate, (x, fit, info) in enumerate(
                    zip(points, fitness, infos), start=1
                ):
                    eval_count += 1
                    candidate_rows.append(
                        candidate_row(
                            generation, candidate, eval_count, x, fit, info
                        )
                    )
                    if info["status"] == "reached_exit":
                        u_exit = float(info["u_exit"])
                        generation_u.append(u_exit)
                        generation_steps.append(int(info["steps"]))
                        if u_exit > best_u:
                            best_u = u_exit
                            best_x = np.asarray(x, dtype=float).copy()
                            best_info = dict(info)

                generation_seconds = time.perf_counter() - generation_start
                elapsed_seconds = time.perf_counter() - wall_start
                completed = generation
                generation_rows.append(
                    {
                        "generation": generation,
                        "evaluations_total": eval_count,
                        "successful": len(generation_u),
                        "generation_best_u": (
                            max(generation_u) if generation_u else np.nan
                        ),
                        "generation_mean_u": (
                            float(np.mean(generation_u)) if generation_u else np.nan
                        ),
                        "global_best_u": best_u,
                        "mean_steps_successful": (
                            float(np.mean(generation_steps))
                            if generation_steps
                            else np.nan
                        ),
                        "generation_seconds": generation_seconds,
                        "elapsed_seconds_this_session": elapsed_seconds,
                    }
                )

                mean_generation = float(
                    np.mean([r["generation_seconds"] for r in generation_rows[-5:]])
                )
                eta_hours = mean_generation * (MAXITER - generation) / 3600.0
                print(
                    f"[gen {generation:3d}/{MAXITER}] evals={eval_count:5d}, "
                    f"ok={len(generation_u):2d}/{POPSIZE}, "
                    f"best={best_u:.10f}, gen={generation_seconds:.1f}s, "
                    f"ETA~{eta_hours:.2f}h",
                    flush=True,
                )

                if generation % CHECKPOINT_EVERY == 0:
                    save_checkpoint(
                        es,
                        completed,
                        eval_count,
                        candidate_rows,
                        generation_rows,
                        best_u,
                        best_x,
                        best_info,
                    )

    except KeyboardInterrupt:
        print(
            "\n[interrupt] The last fully completed generation is already saved. "
            "Run the script again to resume."
        )
        return 130

    save_checkpoint(
        es,
        completed,
        eval_count,
        candidate_rows,
        generation_rows,
        best_u,
        best_x,
        best_info,
    )

    if best_x is None:
        raise RuntimeError("No candidate reached the exit plane within the time limit")

    print("\n[verify] Recalculating the saved best candidate outside the worker pool...")
    verified_fitness, verified_info = evaluate_point(best_x)
    if verified_info["status"] != "reached_exit":
        raise RuntimeError(
            f"Final verification failed with status {verified_info['status']}"
        )
    if not np.isclose(
        verified_info["u_exit"], best_u, rtol=1.0e-12, atol=1.0e-12
    ):
        raise RuntimeError(
            "Final verification does not reproduce the saved best velocity: "
            f"search={best_u:.17g}, verification={verified_info['u_exit']:.17g}"
        )
    if not np.isclose(verified_fitness, -best_u, rtol=1.0e-12, atol=1.0e-12):
        raise RuntimeError("Verified objective value is inconsistent")

    save_final_results(best_x, best_u, verified_info, candidate_rows)

    print("\n" + "=" * 78)
    print("FINAL RESULT")
    print("=" * 78)
    print(f"Completed generations : {completed}")
    print(f"Objective evaluations : {eval_count}")
    print(f"Best u_exit at xi=4   : {best_u:.12g}")
    print(f"Exit time tau          : {verified_info['tau_exit']:.12g}")
    print(f"Steps in verification : {verified_info['steps']}")
    print_best_knots(best_x)
    print("\nSaved files:")
    for path in (
        CANDIDATES_CSV,
        GENERATIONS_CSV,
        BEST_KNOTS_CSV,
        BEST_PROFILE_CSV,
        BEST_SUMMARY_JSON,
        OUT_DIR / "cma_result.png",
        OUT_DIR / "cma_result.svg",
        CHECKPOINT,
    ):
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    parser = argparse.ArgumentParser(
        description="CMA-ES optimization of a 20-knot pressure profile"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="run one uniform candidate, validate the kernel and estimate runtime",
    )
    arguments = parser.parse_args()
    raise SystemExit(run_benchmark() if arguments.benchmark else main())
