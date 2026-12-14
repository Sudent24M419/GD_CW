# -*- coding: utf-8 -*-
"""Финальный свип профилей th и ступенчатых профилей при N = 500.

Для каждого целого значения sigma_max от 2 до 15 решаются две дискретные
оптимизационные задачи:

1. Профиль th: варьируются центр перехода xi_c и log10(delta).
2. Ступенчатый профиль: варьируется положение перехода xi_s.

В обоих случаях среднее начальное давление равно единице, а максимум
непрерывного профиля равен заданному sigma_max. Начальные значения в ячейках
вычисляются как точные средние непрерывного профиля. Выходная скорость
определяется только при достижении xi_p = 4 с помощью универсальной функции
functions_2.interpolate_state_at_position.

Задача намеренно рассматривается как дискретная при N = 500. Найденную delta
нельзя интерпретировать как сеточно-независимую физическую ширину перехода.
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
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

import functions_2 as kernel
from functions_2 import (
    compute_fluxes_muscl,
    cons_to_prim,
    prim_to_cons,
    step_moving_mesh_pc,
)


# ---------------------------------------------------------------------------
# 1. Постановка задачи
# ---------------------------------------------------------------------------
GAMMA = 1.4
MU = 10.0
N = 500
CFL = 0.5

XI_INITIAL = 1.0
XI_EXIT = 4.0
T_END_MAX = 8.0
MAX_STEPS = 2_000_000

SIGMA_MAX_LIST = np.arange(2.0, 16.0, 1.0)

# Расширенные границы двумерной задачи для профиля th.
XI_C_BOUNDS = (0.005, 0.95)
DELTA_BOUNDS = (1.0e-4, 0.5)
LOG_DELTA_BOUNDS = tuple(np.log10(DELTA_BOUNDS))
PRESSURE_RATIO_MIN = 1.0e-10

# Сначала выполняется обзорная сетка, затем несколько запусков Нелдера–Мида.
TH_COARSE_XI_COUNT = 7
TH_COARSE_DELTA_COUNT = 8
TH_N_STARTS = 3
TH_XATOL = 2.0e-5
TH_LOG_DELTA_XATOL = 2.0e-4
TH_FATOL = 2.0e-8
TH_MAXITER = 90

# Для ступени применяется обзорная одномерная сетка и локальное уточнение.
STEP_COARSE_COUNT = 31
STEP_XATOL = 2.0e-6
STEP_MAXITER = 60

N_WORKERS = 4
PROGRESS_EVERY = 10

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "th_sigma_sweep_final_results"
CONFIG_JSON = OUT_DIR / "config.json"
TH_SUMMARY_CSV = OUT_DIR / "th_summary.csv"
STEP_SUMMARY_CSV = OUT_DIR / "step_summary.csv"
TH_TRACE_CSV = OUT_DIR / "th_evaluations.csv"
STEP_TRACE_CSV = OUT_DIR / "step_evaluations.csv"
SWEEP_RESULTS_CSV = OUT_DIR / "sweep_results.csv"
PROFILE_SAMPLES_CSV = OUT_DIR / "optimized_profiles.csv"
FIT_INPUT_CSV = OUT_DIR / "empirical_fit_input.csv"
UNIFORM_JSON = OUT_DIR / "uniform_result.json"


# ---------------------------------------------------------------------------
# 2. Оформление и воспроизводимость
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "Times New Roman",
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 13,
        "legend.fontsize": 10.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


def fmt_ru(value, _position=None):
    """Форматирует деления осей с десятичной запятой."""
    if not np.isfinite(value):
        return ""
    if abs(value) < 5.0e-13:
        value = 0.0
    if np.isclose(value, round(value), rtol=0.0, atol=1.0e-10):
        return str(int(round(value)))
    return f"{value:g}".replace(".", ",")


COMMA_FORMATTER = FuncFormatter(fmt_ru)


def format_axis(ax):
    ax.xaxis.set_major_formatter(COMMA_FORMATTER)
    ax.yaxis.set_major_formatter(COMMA_FORMATTER)


def save_figure(fig, basename):
    """Сохраняет рисунок в SVG и PNG."""
    basename = Path(basename)
    for ax in fig.get_axes():
        if hasattr(ax, "xaxis"):
            ax.xaxis.set_major_formatter(COMMA_FORMATTER)
        if hasattr(ax, "yaxis"):
            ax.yaxis.set_major_formatter(COMMA_FORMATTER)
    fig.tight_layout()
    fig.savefig(basename.with_suffix(".svg"), format="svg", bbox_inches="tight")
    fig.savefig(basename.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def atomic_csv(rows, path):
    """Атомарно перезаписывает CSV, не повреждая предыдущий результат."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_json(data, path):
    """Атомарно перезаписывает JSON."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


KERNEL_PATH = Path(kernel.__file__).resolve()
KERNEL_SHA256 = sha256_file(KERNEL_PATH)
EXPECTED_KERNEL_SHA256 = (
    "c6e2a5a2109693fa2a5ae5eb2c242937623e439f73fe6f61fe7ed62a62857f87"
)


def configuration():
    return {
        "problem_interpretation": "discrete optimization at fixed N",
        "gamma": GAMMA,
        "mu": MU,
        "N": N,
        "CFL": CFL,
        "xi_initial": XI_INITIAL,
        "xi_exit": XI_EXIT,
        "time_safety_limit": T_END_MAX,
        "sigma_max_list": SIGMA_MAX_LIST.tolist(),
        "th_variables": ["xi_c", "log10_delta"],
        "xi_c_bounds": list(XI_C_BOUNDS),
        "delta_bounds": list(DELTA_BOUNDS),
        "log10_delta_bounds": list(LOG_DELTA_BOUNDS),
        "th_coarse_xi_count": TH_COARSE_XI_COUNT,
        "th_coarse_delta_count": TH_COARSE_DELTA_COUNT,
        "th_multistart_count": TH_N_STARTS,
        "th_optimizer": "multistart Nelder-Mead after coarse grid",
        "step_variable": "xi_s",
        "step_coarse_count": STEP_COARSE_COUNT,
        "step_optimizer": "coarse global scan and bounded local refinement",
        "profile_normalization": "analytic continuous integral",
        "cell_initialization": "exact finite-volume cell averages",
        "pressure_limit": "continuous maximum equals sigma_max",
        "exit_interpolation": "functions_2.interpolate_state_at_position",
        "workers": N_WORKERS,
        "kernel_path": str(KERNEL_PATH),
        "kernel_sha256": KERNEL_SHA256,
        "expected_kernel_sha256": EXPECTED_KERNEL_SHA256,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": package_version("numpy"),
        "scipy": package_version("scipy"),
        "pandas": package_version("pandas"),
        "matplotlib": package_version("matplotlib"),
    }


# ---------------------------------------------------------------------------
# 3. Нормированный профиль th
# ---------------------------------------------------------------------------
def log_cosh(z):
    """Устойчиво вычисляет log(cosh(z))."""
    z = np.asarray(z, dtype=float)
    return np.logaddexp(z, -z) - np.log(2.0)


def transition_antiderivative(x, xi_c, delta):
    """Первообразная S(x)=0.5*(1-th((x-xi_c)/delta))."""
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


def pressure_ratio_for_constraints(sigma_max, xi_c, delta):
    """Находит ненормированное отношение p_low/p_high из двух ограничений."""
    integral_s = float(transition_integral(0.0, 1.0, xi_c, delta))
    s0 = float(transition_value(0.0, xi_c, delta))
    numerator = sigma_max * integral_s - s0
    denominator = (1.0 - s0) - sigma_max * (1.0 - integral_s)
    if not np.isfinite(denominator) or abs(denominator) < 1.0e-14:
        return np.nan
    return float(numerator / denominator)


def make_th_profile(sigma_max, xi_c, delta, n_cells=N, make_q=True):
    """Строит точные средние по ячейкам нормированного профиля th."""
    if sigma_max <= 1.0 or delta <= 0.0:
        raise ValueError("Требуются sigma_max > 1 и delta > 0")

    ratio = pressure_ratio_for_constraints(sigma_max, xi_c, delta)
    if not np.isfinite(ratio) or not (PRESSURE_RATIO_MIN <= ratio < 1.0):
        raise ValueError("Недопустимое давление в разреженной области")

    integral_s = float(transition_integral(0.0, 1.0, xi_c, delta))
    normalization = ratio + (1.0 - ratio) * integral_s
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("Недопустимый коэффициент нормировки")

    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    s_average = (
        transition_antiderivative(faces[1:], xi_c, delta)
        - transition_antiderivative(faces[:-1], xi_c, delta)
    ) / dx
    sigma_cells = (ratio + (1.0 - ratio) * s_average) / normalization

    sigma_at_zero = (
        ratio + (1.0 - ratio) * transition_value(0.0, xi_c, delta)
    ) / normalization
    sigma_at_one = (
        ratio + (1.0 - ratio) * transition_value(1.0, xi_c, delta)
    ) / normalization

    if not np.all(np.isfinite(sigma_cells)) or np.any(sigma_cells <= 0.0):
        raise FloatingPointError("Нефизическое давление в ячейках")
    if not np.isclose(np.mean(sigma_cells), 1.0, rtol=0.0, atol=3.0e-12):
        raise FloatingPointError("Нарушена нормировка профиля th")
    if not np.isclose(sigma_at_zero, sigma_max, rtol=0.0, atol=3.0e-10):
        raise FloatingPointError("Нарушено ограничение максимального давления")

    q0 = None
    if make_q:
        q0 = prim_to_cons(
            MU * sigma_cells,
            np.zeros(n_cells, dtype=float),
            sigma_cells,
            GAMMA,
        )

    return {
        "q0": q0,
        "ratio_raw": float(ratio),
        "normalization": float(normalization),
        "sigma_cells": sigma_cells,
        "sigma_continuous_max": float(sigma_at_zero),
        "sigma_continuous_min": float(sigma_at_one),
        "sigma_cell_max": float(np.max(sigma_cells)),
        "sigma_cell_min": float(np.min(sigma_cells)),
        "sigma_cell_mean": float(np.mean(sigma_cells)),
    }


def evaluate_th_continuous(xi, sigma_max, xi_c, delta):
    """Вычисляет непрерывный нормированный профиль th."""
    ratio = pressure_ratio_for_constraints(sigma_max, xi_c, delta)
    integral_s = float(transition_integral(0.0, 1.0, xi_c, delta))
    normalization = ratio + (1.0 - ratio) * integral_s
    return (
        ratio + (1.0 - ratio) * transition_value(xi, xi_c, delta)
    ) / normalization


# ---------------------------------------------------------------------------
# 4. Нормированный ступенчатый профиль
# ---------------------------------------------------------------------------
def step_sigma_low(sigma_max, xi_s):
    """Вычисляет нижнее давление из условия среднего давления, равного 1."""
    return (1.0 - sigma_max * xi_s) / (1.0 - xi_s)


def step_xi_bounds(sigma_max):
    """Возвращает диапазон xi_s с положительным нижним давлением."""
    xi_min = 1.0e-5
    xi_max = (1.0 - PRESSURE_RATIO_MIN) / (
        sigma_max - PRESSURE_RATIO_MIN
    )
    xi_max -= 1.0e-8
    return xi_min, float(xi_max)


def make_step_profile(sigma_max, xi_s, n_cells=N, make_q=True):
    """Строит точные средние по ячейкам нормированной ступени."""
    sigma_low = float(step_sigma_low(sigma_max, xi_s))
    if not np.isfinite(sigma_low) or sigma_low < PRESSURE_RATIO_MIN:
        raise ValueError("Недопустимое давление за ступенью")

    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    high_fraction = np.clip((xi_s - faces[:-1]) / dx, 0.0, 1.0)
    sigma_cells = (
        high_fraction * sigma_max + (1.0 - high_fraction) * sigma_low
    )

    if not np.isclose(np.mean(sigma_cells), 1.0, rtol=0.0, atol=3.0e-12):
        raise FloatingPointError("Нарушена нормировка ступенчатого профиля")
    if np.any(sigma_cells <= 0.0):
        raise FloatingPointError("Нефизическое давление в ячейках")

    q0 = None
    if make_q:
        q0 = prim_to_cons(
            MU * sigma_cells,
            np.zeros(n_cells, dtype=float),
            sigma_cells,
            GAMMA,
        )

    return {
        "q0": q0,
        "sigma_low": sigma_low,
        "sigma_cells": sigma_cells,
        "sigma_continuous_max": float(sigma_max),
        "sigma_continuous_min": sigma_low,
        "sigma_cell_max": float(np.max(sigma_cells)),
        "sigma_cell_min": float(np.min(sigma_cells)),
        "sigma_cell_mean": float(np.mean(sigma_cells)),
    }


# ---------------------------------------------------------------------------
# 5. Газодинамический расчёт до точной выходной координаты
# ---------------------------------------------------------------------------
def run_to_exit(q0):
    """Интегрирует решение до xi_p=XI_EXIT и интерполирует выходное состояние."""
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
            return _failed_simulation("nonphysical_state", steps)

        dx = xi_p / N
        sound_speed = np.sqrt(GAMMA * pressure / rho)
        denominator = float(np.max(np.abs(u_gas) + sound_speed + abs(u_p)))
        if not np.isfinite(denominator) or denominator <= 0.0:
            return _failed_simulation("invalid_cfl_denominator", steps)

        dt = min(CFL * dx / denominator, T_END_MAX - tau)
        if not np.isfinite(dt) or dt <= 0.0:
            return _failed_simulation("invalid_time_step", steps)

        q_new, xi_new, u_new, _sigma_p = step_moving_mesh_pc(
            q,
            xi_p,
            u_p,
            dt,
            GAMMA,
            N,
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
                    N,
                )
            )
            if not np.all(np.isfinite(q_exit)):
                return _failed_simulation("invalid_exit_state", steps)
            if not np.isclose(xi_exact, XI_EXIT, rtol=0.0, atol=1.0e-12):
                return _failed_simulation("invalid_exit_position", steps)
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
            return _failed_simulation("step_limit", steps)

    return _failed_simulation("time_limit", steps)


def _failed_simulation(status, steps):
    return {
        "status": status,
        "u_exit": np.nan,
        "tau_exit": np.nan,
        "steps": int(steps),
        "theta_exit": np.nan,
    }


# ---------------------------------------------------------------------------
# 6. Оптимизация профиля th
# ---------------------------------------------------------------------------
def th_coarse_xi_grid(sigma_max):
    """Строит обзорную сетку xi_c вокруг естественного масштаба 1/sigma_max."""
    anchor = 1.0 / float(sigma_max)
    lo = max(XI_C_BOUNDS[0], 0.25 * anchor)
    hi = min(XI_C_BOUNDS[1], 1.60 * anchor)
    local = np.linspace(lo, hi, TH_COARSE_XI_COUNT)
    extra = np.array([XI_C_BOUNDS[0], XI_C_BOUNDS[1]], dtype=float)
    return np.unique(np.concatenate([local, extra]))


def optimize_th(sigma_max):
    sigma_max = float(sigma_max)
    started = time.perf_counter()
    trace = []
    cache = {}

    def evaluate(xi_c, log_delta, stage):
        xi_c = float(xi_c)
        log_delta = float(log_delta)
        key = (round(xi_c, 13), round(log_delta, 13))
        if key in cache:
            return cache[key]

        delta = 10.0 ** log_delta
        row = {
            "profile": "th",
            "sigma_max": sigma_max,
            "xi_c": xi_c,
            "log10_delta": log_delta,
            "delta": delta,
            "stage": stage,
            "evaluation": len(trace) + 1,
            "status": "not_evaluated",
            "u_exit": np.nan,
            "tau_exit": np.nan,
            "steps": 0,
            "theta_exit": np.nan,
            "ratio_raw": np.nan,
            "normalization": np.nan,
            "sigma_continuous_max": np.nan,
            "sigma_continuous_min": np.nan,
            "sigma_cell_max": np.nan,
            "sigma_cell_min": np.nan,
            "sigma_cell_mean": np.nan,
        }

        inside = (
            XI_C_BOUNDS[0] <= xi_c <= XI_C_BOUNDS[1]
            and LOG_DELTA_BOUNDS[0] <= log_delta <= LOG_DELTA_BOUNDS[1]
        )
        if not inside:
            row["status"] = "outside_bounds"
            objective = 1000.0
        else:
            try:
                profile = make_th_profile(sigma_max, xi_c, delta, N, True)
                row.update(
                    {
                        "ratio_raw": profile["ratio_raw"],
                        "normalization": profile["normalization"],
                        "sigma_continuous_max": profile["sigma_continuous_max"],
                        "sigma_continuous_min": profile["sigma_continuous_min"],
                        "sigma_cell_max": profile["sigma_cell_max"],
                        "sigma_cell_min": profile["sigma_cell_min"],
                        "sigma_cell_mean": profile["sigma_cell_mean"],
                    }
                )
                simulation = run_to_exit(profile["q0"])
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
        trace.append(row)
        cache[key] = (float(objective), row)
        if len(trace) % PROGRESS_EVERY == 0:
            print(
                f"[th sigma={sigma_max:g}] выполнено {len(trace)} расчётов",
                flush=True,
            )
        return cache[key]

    xi_grid = th_coarse_xi_grid(sigma_max)
    log_delta_grid = np.linspace(
        LOG_DELTA_BOUNDS[0],
        LOG_DELTA_BOUNDS[1],
        TH_COARSE_DELTA_COUNT,
    )
    for xi_c in xi_grid:
        for log_delta in log_delta_grid:
            evaluate(xi_c, log_delta, "coarse")

    successful = [row for row in trace if row["status"] == "reached_exit"]
    if not successful:
        return _empty_summary("th", sigma_max, trace, started), trace

    candidates = sorted(successful, key=lambda row: row["u_exit"], reverse=True)
    starts = []
    for row in candidates:
        point = np.array([row["xi_c"], row["log10_delta"]], dtype=float)
        if all(np.linalg.norm(point - old) > 2.0e-3 for old in starts):
            starts.append(point)
        if len(starts) >= TH_N_STARTS:
            break

    bounds = [XI_C_BOUNDS, LOG_DELTA_BOUNDS]
    optimizer_messages = []
    optimizer_success = []
    for start_index, start in enumerate(starts, 1):
        xi_step = min(0.02, 0.08 * (XI_C_BOUNDS[1] - XI_C_BOUNDS[0]))
        log_step = 0.16
        xi_second = start[0] + xi_step
        if xi_second > XI_C_BOUNDS[1]:
            xi_second = start[0] - xi_step
        log_second = start[1] + log_step
        if log_second > LOG_DELTA_BOUNDS[1]:
            log_second = start[1] - log_step
        simplex = np.array(
            [
                start,
                [np.clip(xi_second, *XI_C_BOUNDS), start[1]],
                [start[0], np.clip(log_second, *LOG_DELTA_BOUNDS)],
            ],
            dtype=float,
        )

        def objective(vector):
            return evaluate(vector[0], vector[1], f"nelder_mead_{start_index}")[0]

        result = minimize(
            objective,
            start,
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "initial_simplex": simplex,
                "xatol": min(TH_XATOL, TH_LOG_DELTA_XATOL),
                "fatol": TH_FATOL,
                "maxiter": TH_MAXITER,
                "adaptive": True,
            },
        )
        evaluate(result.x[0], result.x[1], f"nelder_mead_{start_index}_final")
        optimizer_success.append(bool(result.success))
        optimizer_messages.append(str(result.message))

    successful = [row for row in trace if row["status"] == "reached_exit"]
    best = max(successful, key=lambda row: row["u_exit"])
    summary = _summary_from_row("th", best, trace, started)
    summary.update(
        {
            "optimizer_success_any": any(optimizer_success),
            "optimizer_messages": " | ".join(optimizer_messages),
            "at_xi_c_lower_bound": _near_bound(best["xi_c"], XI_C_BOUNDS[0], XI_C_BOUNDS),
            "at_xi_c_upper_bound": _near_bound(best["xi_c"], XI_C_BOUNDS[1], XI_C_BOUNDS),
            "at_delta_lower_bound": _near_log_bound(best["delta"], DELTA_BOUNDS[0]),
            "at_delta_upper_bound": _near_log_bound(best["delta"], DELTA_BOUNDS[1]),
        }
    )
    return summary, trace


# ---------------------------------------------------------------------------
# 7. Оптимизация ступенчатого профиля
# ---------------------------------------------------------------------------
def optimize_step(sigma_max):
    sigma_max = float(sigma_max)
    started = time.perf_counter()
    trace = []
    cache = {}
    xi_lo, xi_hi = step_xi_bounds(sigma_max)

    def evaluate(xi_s, stage):
        xi_s = float(xi_s)
        key = round(xi_s, 13)
        if key in cache:
            return cache[key]

        row = {
            "profile": "step",
            "sigma_max": sigma_max,
            "xi_s": xi_s,
            "stage": stage,
            "evaluation": len(trace) + 1,
            "status": "not_evaluated",
            "u_exit": np.nan,
            "tau_exit": np.nan,
            "steps": 0,
            "theta_exit": np.nan,
            "sigma_low": np.nan,
            "sigma_continuous_max": np.nan,
            "sigma_continuous_min": np.nan,
            "sigma_cell_max": np.nan,
            "sigma_cell_min": np.nan,
            "sigma_cell_mean": np.nan,
        }
        try:
            profile = make_step_profile(sigma_max, xi_s, N, True)
            row.update(
                {
                    "sigma_low": profile["sigma_low"],
                    "sigma_continuous_max": profile["sigma_continuous_max"],
                    "sigma_continuous_min": profile["sigma_continuous_min"],
                    "sigma_cell_max": profile["sigma_cell_max"],
                    "sigma_cell_min": profile["sigma_cell_min"],
                    "sigma_cell_mean": profile["sigma_cell_mean"],
                }
            )
            simulation = run_to_exit(profile["q0"])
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
        trace.append(row)
        cache[key] = (float(objective), row)
        if len(trace) % PROGRESS_EVERY == 0:
            print(
                f"[ступень sigma={sigma_max:g}] выполнено {len(trace)} расчётов",
                flush=True,
            )
        return cache[key]

    coarse = np.linspace(xi_lo, xi_hi, STEP_COARSE_COUNT)
    for xi_s in coarse:
        evaluate(xi_s, "coarse")

    successful = [row for row in trace if row["status"] == "reached_exit"]
    if not successful:
        return _empty_summary("step", sigma_max, trace, started), trace

    best_coarse = max(successful, key=lambda row: row["u_exit"])
    index = int(np.argmin(np.abs(coarse - best_coarse["xi_s"])))
    bracket_lo = coarse[max(index - 1, 0)]
    bracket_hi = coarse[min(index + 1, len(coarse) - 1)]

    if bracket_hi - bracket_lo > STEP_XATOL:
        result = minimize_scalar(
            lambda xi: evaluate(xi, "bounded_refinement")[0],
            bounds=(bracket_lo, bracket_hi),
            method="bounded",
            options={"xatol": STEP_XATOL, "maxiter": STEP_MAXITER},
        )
        evaluate(result.x, "bounded_final")
        optimizer_success = bool(result.success)
        optimizer_message = str(result.message)
    else:
        optimizer_success = True
        optimizer_message = "coarse optimum at a collapsed bracket"

    evaluate(xi_lo, "lower_endpoint")
    evaluate(xi_hi, "upper_endpoint")
    successful = [row for row in trace if row["status"] == "reached_exit"]
    best = max(successful, key=lambda row: row["u_exit"])
    summary = _summary_from_row("step", best, trace, started)
    summary.update(
        {
            "xi_s_feasible_min": xi_lo,
            "xi_s_feasible_max": xi_hi,
            "optimizer_success_any": optimizer_success,
            "optimizer_messages": optimizer_message,
            "at_xi_s_lower_bound": _near_bound(best["xi_s"], xi_lo, (xi_lo, xi_hi)),
            "at_xi_s_upper_bound": _near_bound(best["xi_s"], xi_hi, (xi_lo, xi_hi)),
        }
    )
    return summary, trace


def _near_bound(value, bound, interval):
    tolerance = max(5.0e-5, 0.002 * (interval[1] - interval[0]))
    return bool(abs(float(value) - float(bound)) <= tolerance)


def _near_log_bound(value, bound):
    return bool(abs(np.log10(float(value)) - np.log10(float(bound))) <= 0.02)


def _summary_from_row(profile, row, trace, started):
    summary = dict(row)
    summary["profile"] = profile
    summary["status"] = "ok"
    summary["objective_evaluations"] = len(trace)
    summary["task_seconds"] = time.perf_counter() - started
    summary.pop("objective", None)
    summary.pop("evaluation", None)
    summary.pop("stage", None)
    summary.pop("error", None)
    return summary


def _empty_summary(profile, sigma_max, trace, started):
    return {
        "profile": profile,
        "sigma_max": float(sigma_max),
        "status": "no_successful_simulation",
        "u_exit": np.nan,
        "tau_exit": np.nan,
        "objective_evaluations": len(trace),
        "task_seconds": time.perf_counter() - started,
        "optimizer_success_any": False,
        "optimizer_messages": "no successful simulation",
    }


def run_optimization_task(task):
    """Выполняется дочерним процессом и возвращает сводку и трассу."""
    profile, sigma_max = task
    if profile == "th":
        return profile, optimize_th(sigma_max)
    if profile == "step":
        return profile, optimize_step(sigma_max)
    raise ValueError(f"Неизвестный профиль: {profile}")


# ---------------------------------------------------------------------------
# 8. Сводные таблицы и рисунки
# ---------------------------------------------------------------------------
def load_rows(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    return pd.read_csv(path).to_dict("records")


def result_key(profile, sigma_max):
    return f"{profile}|{float(sigma_max):.12g}"


def calculate_uniform_reference():
    sigma = np.ones(N, dtype=float)
    q0 = prim_to_cons(MU * sigma, np.zeros(N), sigma, GAMMA)
    result = run_to_exit(q0)
    result.update(
        {
            "profile": "uniform",
            "sigma_cell_mean": 1.0,
            "kernel_sha256": KERNEL_SHA256,
        }
    )
    return result


def build_combined_results(th_rows, step_rows, uniform):
    th = pd.DataFrame(th_rows)
    step = pd.DataFrame(step_rows)
    th = th[th["status"] == "ok"].copy()
    step = step[step["status"] == "ok"].copy()
    if th.empty or step.empty:
        return pd.DataFrame()

    keep_th = [
        "sigma_max", "xi_c", "delta", "u_exit", "tau_exit", "steps",
        "ratio_raw", "normalization", "sigma_continuous_max",
        "sigma_continuous_min", "sigma_cell_max", "sigma_cell_min",
        "sigma_cell_mean", "at_xi_c_lower_bound", "at_xi_c_upper_bound",
        "at_delta_lower_bound", "at_delta_upper_bound",
    ]
    keep_step = [
        "sigma_max", "xi_s", "sigma_low", "u_exit", "tau_exit", "steps",
        "sigma_continuous_max", "sigma_continuous_min", "sigma_cell_max",
        "sigma_cell_min", "sigma_cell_mean", "at_xi_s_lower_bound",
        "at_xi_s_upper_bound",
    ]
    th = th[[column for column in keep_th if column in th.columns]].add_prefix("th_")
    step = step[[column for column in keep_step if column in step.columns]].add_prefix("step_")
    combined = th.merge(
        step,
        left_on="th_sigma_max",
        right_on="step_sigma_max",
        how="inner",
    )
    combined.insert(0, "sigma_max", combined["th_sigma_max"])
    combined.drop(columns=["th_sigma_max", "step_sigma_max"], inplace=True)
    combined["u_uniform"] = float(uniform["u_exit"])
    combined["u_th_over_u_step"] = combined["th_u_exit"] / combined["step_u_exit"]
    combined["u_th_over_u_uniform"] = combined["th_u_exit"] / combined["u_uniform"]
    combined["th_advantage_over_step_percent"] = (
        combined["u_th_over_u_step"] - 1.0
    ) * 100.0
    return combined.sort_values("sigma_max")


def save_profile_samples(combined):
    xi = np.linspace(0.0, 1.0, 1001)
    rows = []
    for _, result in combined.iterrows():
        sigma_max = float(result["sigma_max"])
        th_values = evaluate_th_continuous(
            xi,
            sigma_max,
            float(result["th_xi_c"]),
            float(result["th_delta"]),
        )
        step_values = np.where(
            xi < float(result["step_xi_s"]),
            sigma_max,
            float(result["step_sigma_low"]),
        )
        rows.extend(
            {
                "sigma_max": sigma_max,
                "xi": float(xi_value),
                "sigma_th": float(th_value),
                "sigma_step": float(step_value),
            }
            for xi_value, th_value, step_value in zip(
                xi, th_values, step_values
            )
        )
    atomic_csv(rows, PROFILE_SAMPLES_CSV)


def make_plots(combined):
    if combined.empty:
        print("[предупреждение] Сводные рисунки не созданы: расчёт неполон.")
        return

    sigma = combined["sigma_max"].to_numpy()

    fig, ax_left = plt.subplots(figsize=(9.0, 5.4))
    line_left = ax_left.plot(
        sigma,
        combined["u_th_over_u_step"],
        "o-",
        color="C0",
        label=r"$u_{\mathrm{th,opt}}/u_{\mathrm{step,opt}}$",
    )[0]
    ax_left.axhline(1.0, color="black", ls=":", lw=1.0)
    ax_left.set_xlabel(r"$\sigma_{\max}$")
    ax_left.set_ylabel(r"$u_{\mathrm{th,opt}}/u_{\mathrm{step,opt}}$", color="C0")
    ax_left.tick_params(axis="y", colors="C0")
    ax_left.grid(True, ls=":", alpha=0.75)

    ax_right = ax_left.twinx()
    line_right = ax_right.plot(
        sigma,
        combined["u_th_over_u_uniform"],
        "s--",
        color="C3",
        label=r"$u_{\mathrm{th,opt}}/u_0$",
    )[0]
    ax_right.set_ylabel(r"$u_{\mathrm{th,opt}}/u_0$", color="C3")
    ax_right.tick_params(axis="y", colors="C3")
    ax_left.legend([line_left, line_right], [line_left.get_label(), line_right.get_label()])
    ax_left.set_title("Отношения выходных скоростей")
    format_axis(ax_left)
    format_axis(ax_right)
    save_figure(fig, OUT_DIR / "velocity_ratios")

    fig, (ax_xi, ax_delta) = plt.subplots(2, 1, figsize=(9.0, 8.0), sharex=True)
    ax_xi.plot(sigma, combined["th_xi_c"], "o-", label=r"$\xi_c$")
    ax_xi.plot(sigma, combined["step_xi_s"], "s--", label=r"$\xi_s$")
    ax_xi.set_ylabel("Положение перехода")
    ax_xi.grid(True, ls=":", alpha=0.75)
    ax_xi.legend()
    ax_delta.semilogy(sigma, combined["th_delta"], "o-", color="C2")
    ax_delta.axhline(DELTA_BOUNDS[0], color="C3", ls=":", lw=1.0)
    ax_delta.axhline(DELTA_BOUNDS[1], color="C3", ls=":", lw=1.0)
    ax_delta.set_xlabel(r"$\sigma_{\max}$")
    ax_delta.set_ylabel(r"$\delta$")
    ax_delta.grid(True, which="both", ls=":", alpha=0.75)
    format_axis(ax_xi)
    format_axis(ax_delta)
    save_figure(fig, OUT_DIR / "optimized_parameters")

    groups = np.array_split(combined.reset_index(drop=True), 5)
    xi_plot = np.linspace(0.0, 1.0, 1501)
    for group_index, group in enumerate(groups, 1):
        if group.empty:
            continue
        fig, axes = plt.subplots(
            len(group),
            1,
            figsize=(9.0, 3.1 * len(group)),
            sharex=True,
            squeeze=False,
        )
        for ax, (_, row) in zip(axes[:, 0], group.iterrows()):
            sigma_max = float(row["sigma_max"])
            sigma_th = evaluate_th_continuous(
                xi_plot,
                sigma_max,
                float(row["th_xi_c"]),
                float(row["th_delta"]),
            )
            sigma_step = np.where(
                xi_plot < float(row["step_xi_s"]),
                sigma_max,
                float(row["step_sigma_low"]),
            )
            ax.plot(xi_plot, sigma_th, color="C3", lw=1.8, label="Профиль th")
            ax.plot(xi_plot, sigma_step, color="C0", ls="--", lw=1.6, label="Ступень")
            ax.set_ylabel(r"$\sigma$")
            ax.set_title(fr"$\sigma_{{\max}}={sigma_max:g}$")
            ax.grid(True, ls=":", alpha=0.75)
            ax.legend()
            format_axis(ax)
        axes[-1, 0].set_xlabel(r"$\xi$")
        save_figure(fig, OUT_DIR / f"optimized_profiles_{group_index:02d}")


# ---------------------------------------------------------------------------
# 9. Главная функция с продолжением незавершённого расчёта
# ---------------------------------------------------------------------------
def main():
    if not hasattr(kernel, "interpolate_state_at_position"):
        raise ImportError(
            "В functions_2.py отсутствует interpolate_state_at_position(). "
            "Используйте актуальное ядро из окончательного теста 1."
        )
    if KERNEL_SHA256 != EXPECTED_KERNEL_SHA256:
        raise RuntimeError(
            "SHA-256 functions_2.py не совпадает с ядром пилотных расчётов. "
            f"Ожидался {EXPECTED_KERNEL_SHA256}, получен {KERNEL_SHA256}. "
            "Не смешивайте результаты разных версий ядра."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = configuration()
    if CONFIG_JSON.exists():
        with CONFIG_JSON.open("r", encoding="utf-8") as stream:
            previous = json.load(stream)
        if previous != config:
            raise RuntimeError(
                "Настройки или functions_2.py изменились. Удалять прежние "
                "результаты автоматически нельзя: задайте новую OUT_DIR."
            )
    else:
        atomic_json(config, CONFIG_JSON)

    if UNIFORM_JSON.exists():
        with UNIFORM_JSON.open("r", encoding="utf-8") as stream:
            uniform = json.load(stream)
    else:
        print("Расчёт равномерного опорного профиля...", flush=True)
        uniform = calculate_uniform_reference()
        if uniform["status"] != "reached_exit":
            raise RuntimeError("Равномерный профиль не достиг выходной координаты")
        atomic_json(uniform, UNIFORM_JSON)

    th_rows = load_rows(TH_SUMMARY_CSV)
    step_rows = load_rows(STEP_SUMMARY_CSV)
    th_trace = load_rows(TH_TRACE_CSV)
    step_trace = load_rows(STEP_TRACE_CSV)

    completed = {
        result_key("th", row["sigma_max"]) for row in th_rows
    } | {
        result_key("step", row["sigma_max"]) for row in step_rows
    }
    all_tasks = [
        (profile, float(sigma_max))
        for sigma_max in SIGMA_MAX_LIST
        for profile in ("th", "step")
    ]
    pending = [task for task in all_tasks if result_key(*task) not in completed]

    print("=" * 78)
    print("ФИНАЛЬНЫЙ ДИСКРЕТНЫЙ СВИП ПРОФИЛЕЙ th И СТУПЕНИ")
    print(f"N={N}, CFL={CFL}, sigma_max={SIGMA_MAX_LIST.tolist()}")
    print(f"xi_c in {XI_C_BOUNDS}, delta in {DELTA_BOUNDS}")
    print(f"Ядро: {KERNEL_PATH}")
    print(f"SHA-256 ядра: {KERNEL_SHA256}")
    print(f"Завершено задач: {len(completed)}/{len(all_tasks)}")
    print(f"Равномерный профиль: u_exit={uniform['u_exit']:.12g}")
    print("=" * 78, flush=True)

    if pending:
        session_start = time.perf_counter()
        completed_now = 0
        try:
            with mp.Pool(processes=N_WORKERS) as pool:
                for profile, (summary, trace) in pool.imap_unordered(
                    run_optimization_task,
                    pending,
                    chunksize=1,
                ):
                    if profile == "th":
                        th_rows.append(summary)
                        th_trace.extend(trace)
                        th_rows.sort(key=lambda row: float(row["sigma_max"]))
                        atomic_csv(th_rows, TH_SUMMARY_CSV)
                        atomic_csv(th_trace, TH_TRACE_CSV)
                    else:
                        step_rows.append(summary)
                        step_trace.extend(trace)
                        step_rows.sort(key=lambda row: float(row["sigma_max"]))
                        atomic_csv(step_rows, STEP_SUMMARY_CSV)
                        atomic_csv(step_trace, STEP_TRACE_CSV)

                    completed_now += 1
                    elapsed = time.perf_counter() - session_start
                    mean_task = elapsed / completed_now
                    remaining = len(pending) - completed_now
                    eta_hours = mean_task * remaining / 3600.0
                    print(
                        f"[готово {len(completed) + completed_now:02d}/"
                        f"{len(all_tasks)}] {profile}, "
                        f"sigma={summary['sigma_max']:g}, "
                        f"status={summary['status']}, "
                        f"u={summary.get('u_exit', np.nan):.10g}, "
                        f"расчётов={summary['objective_evaluations']}, "
                        f"ETA~{eta_hours:.2f} ч",
                        flush=True,
                    )
        except KeyboardInterrupt:
            print(
                "\nРасчёт прерван. Все полностью завершённые задачи сохранены; "
                "повторный запуск продолжит работу.",
                flush=True,
            )
            return 130

    combined = build_combined_results(th_rows, step_rows, uniform)
    if len(combined) == len(SIGMA_MAX_LIST):
        combined.to_csv(SWEEP_RESULTS_CSV, index=False)
        fit_columns = [
            "sigma_max", "th_xi_c", "th_delta", "th_u_exit",
            "step_xi_s", "step_sigma_low", "step_u_exit",
            "u_uniform", "u_th_over_u_step", "u_th_over_u_uniform",
        ]
        combined[[c for c in fit_columns if c in combined.columns]].to_csv(
            FIT_INPUT_CSV,
            index=False,
        )
        save_profile_samples(combined)
        make_plots(combined)
    else:
        print(
            f"Сводка пока неполна: {len(combined)}/{len(SIGMA_MAX_LIST)} "
            "значений sigma_max.",
            flush=True,
        )
        return 2

    print("\nИтоговые параметры:")
    for _, row in combined.iterrows():
        print(
            f"sigma={row['sigma_max']:g}: "
            f"th(xi_c={row['th_xi_c']:.8g}, delta={row['th_delta']:.8g}, "
            f"u={row['th_u_exit']:.10g}); "
            f"step(xi_s={row['step_xi_s']:.8g}, "
            f"sigma_low={row['step_sigma_low']:.8g}, "
            f"u={row['step_u_exit']:.10g})"
        )

    print(f"\nРезультаты сохранены в: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
