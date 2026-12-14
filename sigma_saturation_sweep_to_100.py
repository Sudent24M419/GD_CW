# -*- coding: utf-8 -*-
"""Ночной тест насыщения скорости для ступенчатых профилей до sigma_max=100.

Во всей серии фиксируется давление в области низкого давления:

    sigma_min = 0.1.

Для каждого sigma_max положение ступени однозначно определяется условием
нормировки среднего давления:

    sigma_max*xi_s + sigma_min*(1-xi_s) = 1,
    xi_s = (1-sigma_min)/(sigma_max-sigma_min).

Оптимизация в этом тесте не проводится. Начальные значения в ячейках являются
точными средними кусочно-постоянного профиля. Выходная скорость определяется
только при достижении xi_p=4 и интерполируется универсальной функцией
functions_2.interpolate_state_at_position.

Основная серия рассчитывается при N=2000. Для крайней точки sigma_max=100
дополнительно выполняется контроль на сетках N=500, 1000, 2000 и 4000.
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

import functions_2 as kernel
from functions_2 import (
    compute_fluxes_muscl,
    cons_to_prim,
    prim_to_cons,
    step_moving_mesh_pc,
)


# ---------------------------------------------------------------------------
# 1. Параметры серии
# ---------------------------------------------------------------------------
GAMMA = 1.4
MU = 10.0
CFL = 0.5

N_MAIN = 2000
N_WORKERS = 4
ENDPOINT_GRID_CHECKS = (500, 1000, 2000, 4000)

XI_INITIAL = 1.0
XI_EXIT = 4.0
T_END_MAX = 8.0
MAX_STEPS = 5_000_000

SIGMA_MIN = 0.1
SIGMA_MAX_LIST = np.array(
    [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        8.0,
        10.0,
        12.0,
        15.0,
        20.0,
        30.0,
        40.0,
        50.0,
        70.0,
        100.0,
    ],
    dtype=float,
)

EXPECTED_KERNEL_SHA256 = (
    "c6e2a5a2109693fa2a5ae5eb2c242937623e439f73fe6f61fe7ed62a62857f87"
)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "sigma_saturation_sweep_to_100_results"
CONFIG_JSON = OUT_DIR / "config.json"
RESULTS_CSV = OUT_DIR / "saturation_results.csv"
PROFILES_CSV = OUT_DIR / "initial_profiles.csv"
GRID_CHECK_CSV = OUT_DIR / "sigma100_grid_check.csv"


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
    """Форматирует подписи делений с десятичной запятой."""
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
    """Атомарно обновляет CSV после каждого законченного расчёта."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_json(data, path):
    """Атомарно сохраняет настройки серии."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


KERNEL_PATH = Path(kernel.__file__).resolve()
KERNEL_SHA256 = sha256_file(KERNEL_PATH)


def configuration():
    return {
        "test": "step-profile velocity saturation",
        "gamma": GAMMA,
        "mu": MU,
        "CFL": CFL,
        "N_main": N_MAIN,
        "workers": N_WORKERS,
        "endpoint_grid_checks": list(ENDPOINT_GRID_CHECKS),
        "xi_initial": XI_INITIAL,
        "xi_exit": XI_EXIT,
        "time_safety_limit": T_END_MAX,
        "sigma_min_fixed": SIGMA_MIN,
        "sigma_max_list": SIGMA_MAX_LIST.tolist(),
        "xi_s_formula": "(1-sigma_min)/(sigma_max-sigma_min)",
        "optimization": "none",
        "cell_initialization": "exact finite-volume cell averages",
        "exit_interpolation": "functions_2.interpolate_state_at_position",
        "kernel_path": str(KERNEL_PATH),
        "kernel_sha256": KERNEL_SHA256,
        "expected_kernel_sha256": EXPECTED_KERNEL_SHA256,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "matplotlib": package_version("matplotlib"),
    }


# ---------------------------------------------------------------------------
# 3. Ступенчатый профиль с фиксированной нижней полкой
# ---------------------------------------------------------------------------
def transition_coordinate(sigma_max):
    """Вычисляет xi_s из точного условия нормировки."""
    sigma_max = float(sigma_max)
    if sigma_max < 1.0:
        raise ValueError("Для нормированной серии требуется sigma_max >= 1")
    if sigma_max <= SIGMA_MIN:
        raise ValueError("Требуется sigma_max > sigma_min")
    return float((1.0 - SIGMA_MIN) / (sigma_max - SIGMA_MIN))


def make_step_profile(sigma_max, n_cells, make_q=True):
    """Строит точные средние по ячейкам заданной ступени."""
    sigma_max = float(sigma_max)
    n_cells = int(n_cells)
    xi_s = transition_coordinate(sigma_max)

    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    high_fraction = np.clip((xi_s - faces[:-1]) / dx, 0.0, 1.0)
    sigma = high_fraction * sigma_max + (1.0 - high_fraction) * SIGMA_MIN

    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise FloatingPointError("Получено нефизическое давление")
    if not np.isclose(np.mean(sigma), 1.0, rtol=0.0, atol=3.0e-12):
        raise FloatingPointError("Нарушена нормировка ступенчатого профиля")
    if np.max(sigma) > sigma_max + 3.0e-12:
        raise FloatingPointError("Нарушено ограничение максимального давления")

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
        "sigma": sigma,
        "xi_s": xi_s,
        "cells_in_high_pressure_region": float(n_cells * xi_s),
        "sigma_continuous_max": sigma_max,
        "sigma_continuous_min": SIGMA_MIN,
        "sigma_cell_max": float(np.max(sigma)),
        "sigma_cell_min": float(np.min(sigma)),
        "sigma_cell_mean": float(np.mean(sigma)),
    }


# ---------------------------------------------------------------------------
# 4. Прямой расчёт до точной выходной координаты
# ---------------------------------------------------------------------------
def failed_result(status, steps):
    return {
        "status": status,
        "u_exit": np.nan,
        "tau_exit": np.nan,
        "steps": int(steps),
        "theta_exit": np.nan,
    }


def run_to_exit(q0, n_cells):
    """Рассчитывает движение до xi_p=4 с интерполяцией выходного состояния."""
    n_cells = int(n_cells)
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
            return failed_result("nonphysical_state", steps)

        dx = xi_p / n_cells
        sound_speed = np.sqrt(GAMMA * pressure / rho)
        denominator = float(np.max(np.abs(u_gas) + sound_speed + abs(u_p)))
        if not np.isfinite(denominator) or denominator <= 0.0:
            return failed_result("invalid_cfl_denominator", steps)

        dt = min(CFL * dx / denominator, T_END_MAX - tau)
        if not np.isfinite(dt) or dt <= 0.0:
            return failed_result("invalid_time_step", steps)

        q_new, xi_new, u_new, _sigma_p = step_moving_mesh_pc(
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
            if not np.all(np.isfinite(q_exit)):
                return failed_result("invalid_exit_state", steps)
            if not np.isclose(xi_exact, XI_EXIT, rtol=0.0, atol=1.0e-12):
                return failed_result("invalid_exit_position", steps)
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
            return failed_result("step_limit", steps)

    return failed_result("time_limit", steps)


def calculate_case(task):
    """Рассчитывает одну пару (sigma_max, N) в дочернем процессе."""
    sigma_max, n_cells, series = task
    started = time.perf_counter()
    profile = make_step_profile(sigma_max, n_cells, make_q=True)
    simulation = run_to_exit(profile["q0"], n_cells)
    row = {
        "series": str(series),
        "sigma_max": float(sigma_max),
        "sigma_min": SIGMA_MIN,
        "xi_s": profile["xi_s"],
        "N": int(n_cells),
        "cells_in_high_pressure_region": profile[
            "cells_in_high_pressure_region"
        ],
        "sigma_continuous_max": profile["sigma_continuous_max"],
        "sigma_continuous_min": profile["sigma_continuous_min"],
        "sigma_cell_max": profile["sigma_cell_max"],
        "sigma_cell_min": profile["sigma_cell_min"],
        "sigma_cell_mean": profile["sigma_cell_mean"],
        "task_seconds": time.perf_counter() - started,
        "kernel_sha256": KERNEL_SHA256,
    }
    row.update(simulation)
    return row


# ---------------------------------------------------------------------------
# 5. Сохранение профилей и построение графиков
# ---------------------------------------------------------------------------
def load_rows(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    return pd.read_csv(path).to_dict("records")


def save_initial_profiles():
    """Сохраняет все дискретные начальные профили основной серии."""
    rows = []
    xi_centers = (np.arange(N_MAIN, dtype=float) + 0.5) / N_MAIN
    for sigma_max in SIGMA_MAX_LIST:
        profile = make_step_profile(sigma_max, N_MAIN, make_q=False)
        rows.extend(
            {
                "sigma_max": float(sigma_max),
                "sigma_min": SIGMA_MIN,
                "xi_s": profile["xi_s"],
                "cell": int(index),
                "xi_center": float(xi),
                "sigma_cell_average": float(sigma),
            }
            for index, (xi, sigma) in enumerate(
                zip(xi_centers, profile["sigma"])
            )
        )
    atomic_csv(rows, PROFILES_CSV)


def make_saturation_plots(results):
    """Строит графики скорости и геометрии ступени."""
    results = results.sort_values("sigma_max").copy()
    uniform = results[np.isclose(results["sigma_max"], 1.0)]
    if len(uniform) != 1:
        raise RuntimeError("Не найден единственный равномерный опорный расчёт")
    u0 = float(uniform.iloc[0]["u_exit"])
    results["u_over_u0"] = results["u_exit"] / u0
    results["velocity_gain_percent"] = (results["u_over_u0"] - 1.0) * 100.0
    results.to_csv(RESULTS_CSV, index=False)

    for logarithmic_x, suffix in ((False, "linear"), (True, "logarithmic")):
        fig, ax = plt.subplots(figsize=(9.2, 5.6))
        plot = ax.semilogx if logarithmic_x else ax.plot
        plot(
            results["sigma_max"],
            results["u_over_u0"],
            "o-",
            color="C0",
            lw=1.8,
        )
        ax.axhline(1.0, color="black", ls=":", lw=1.0)
        ax.set_xlabel(r"$\sigma_{\max}$")
        ax.set_ylabel(r"$u_{\mathrm{exit}}/u_0$")
        ax.set_title(
            r"Насыщение выходной скорости при $\sigma_{\min}=0{,}1$"
        )
        ax.grid(True, which="both", ls=":", alpha=0.75)
        format_axis(ax)
        save_figure(fig, OUT_DIR / f"velocity_saturation_{suffix}")

    fig, (ax_xi, ax_cells) = plt.subplots(2, 1, figsize=(9.2, 8.0), sharex=True)
    ax_xi.semilogx(
        results["sigma_max"],
        results["xi_s"],
        "o-",
        color="C1",
    )
    ax_xi.set_ylabel(r"$\xi_s$")
    ax_xi.grid(True, which="both", ls=":", alpha=0.75)
    ax_cells.semilogx(
        results["sigma_max"],
        results["cells_in_high_pressure_region"],
        "s-",
        color="C2",
    )
    ax_cells.axhline(8.0, color="C3", ls="--", lw=1.1, label="8 ячеек")
    ax_cells.set_xlabel(r"$\sigma_{\max}$")
    ax_cells.set_ylabel("Число ячеек в области высокого давления")
    ax_cells.grid(True, which="both", ls=":", alpha=0.75)
    ax_cells.legend()
    format_axis(ax_xi)
    format_axis(ax_cells)
    save_figure(fig, OUT_DIR / "step_geometry_vs_sigma")


def make_grid_check_plot(grid_results):
    """Строит контрольный график крайней точки на нескольких сетках."""
    grid_results = grid_results.sort_values("N").copy()
    reference = float(grid_results.iloc[-1]["u_exit"])
    grid_results["relative_to_finest_percent"] = (
        grid_results["u_exit"] / reference - 1.0
    ) * 100.0
    grid_results.to_csv(GRID_CHECK_CSV, index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(grid_results["N"], grid_results["u_exit"], "o-", color="C0")
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"$u_{\mathrm{exit}}(\xi_p=4)$")
    ax.set_title(r"Сеточная чувствительность при $\sigma_{\max}=100$")
    ax.grid(True, ls=":", alpha=0.75)
    format_axis(ax)
    save_figure(fig, OUT_DIR / "sigma100_grid_check")


# ---------------------------------------------------------------------------
# 6. Главная функция с продолжением прерванного запуска
# ---------------------------------------------------------------------------
def main():
    if not hasattr(kernel, "interpolate_state_at_position"):
        raise ImportError(
            "В functions_2.py отсутствует interpolate_state_at_position(). "
            "Используйте актуальное ядро из окончательного теста 1."
        )
    if KERNEL_SHA256 != EXPECTED_KERNEL_SHA256:
        raise RuntimeError(
            "SHA-256 functions_2.py не совпадает с актуальным ядром. "
            f"Ожидался {EXPECTED_KERNEL_SHA256}, получен {KERNEL_SHA256}."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = configuration()
    if CONFIG_JSON.exists():
        with CONFIG_JSON.open("r", encoding="utf-8") as stream:
            previous = json.load(stream)
        if previous != config:
            raise RuntimeError(
                "Настройки или ядро изменились. Задайте новый каталог "
                "результатов, чтобы не смешивать разные серии."
            )
    else:
        atomic_json(config, CONFIG_JSON)

    rows = load_rows(RESULTS_CSV)
    completed = {
        float(row["sigma_max"])
        for row in rows
        if int(row["N"]) == N_MAIN and row.get("series") == "main"
    }
    pending = [
        (float(sigma_max), N_MAIN, "main")
        for sigma_max in SIGMA_MAX_LIST
        if float(sigma_max) not in completed
    ]

    print("=" * 78)
    print("ТЕСТ НАСЫЩЕНИЯ СТУПЕНЧАТЫХ ПРОФИЛЕЙ ДО sigma_max=100")
    print(f"N={N_MAIN}, CFL={CFL}, sigma_min={SIGMA_MIN}")
    print(f"sigma_max: {SIGMA_MAX_LIST.tolist()}")
    print("Оптимизация отсутствует; xi_s вычисляется из нормировки.")
    print(f"SHA-256 ядра: {KERNEL_SHA256}")
    print(f"Завершено: {len(completed)}/{len(SIGMA_MAX_LIST)}")
    print("=" * 78, flush=True)

    if pending:
        started = time.perf_counter()
        completed_now = 0
        try:
            with mp.Pool(processes=N_WORKERS) as pool:
                for row in pool.imap_unordered(calculate_case, pending, chunksize=1):
                    rows.append(row)
                    rows.sort(key=lambda item: (int(item["N"]), float(item["sigma_max"])))
                    atomic_csv(rows, RESULTS_CSV)
                    completed_now += 1
                    elapsed = time.perf_counter() - started
                    mean_task = elapsed / completed_now
                    remaining = len(pending) - completed_now
                    eta_minutes = mean_task * remaining / 60.0
                    print(
                        f"[готово {len(completed) + completed_now:02d}/"
                        f"{len(SIGMA_MAX_LIST)}] "
                        f"sigma_max={row['sigma_max']:g}, "
                        f"xi_s={row['xi_s']:.8g}, "
                        f"ячеек={row['cells_in_high_pressure_region']:.3f}, "
                        f"u={row['u_exit']:.10g}, "
                        f"время={row['task_seconds']:.1f} с, "
                        f"ETA~{eta_minutes:.1f} мин",
                        flush=True,
                    )
        except KeyboardInterrupt:
            print(
                "\nРасчёт прерван. Завершённые точки сохранены; "
                "повторный запуск продолжит серию.",
                flush=True,
            )
            return 130

    main_results = pd.DataFrame(rows)
    main_results = main_results[
        (main_results["series"] == "main")
        & (main_results["N"].astype(int) == N_MAIN)
    ].copy()
    if len(main_results) != len(SIGMA_MAX_LIST):
        raise RuntimeError("Основная серия завершена не полностью")
    if not np.all(main_results["status"] == "reached_exit"):
        failed = main_results[main_results["status"] != "reached_exit"]
        raise RuntimeError(f"Не все профили достигли выхода:\n{failed}")

    make_saturation_plots(main_results)
    save_initial_profiles()

    grid_rows = load_rows(GRID_CHECK_CSV)
    completed_grids = {
        int(row["N"])
        for row in grid_rows
        if np.isclose(float(row["sigma_max"]), 100.0)
    }
    for n_cells in ENDPOINT_GRID_CHECKS:
        if n_cells in completed_grids:
            continue
        if n_cells == N_MAIN:
            source = main_results[np.isclose(main_results["sigma_max"], 100.0)]
            if len(source) != 1:
                raise RuntimeError("Не найдена основная точка sigma_max=100")
            row = source.iloc[0].to_dict()
            row["series"] = "endpoint_grid_check"
        else:
            print(f"Контроль sigma_max=100 на сетке N={n_cells}...", flush=True)
            row = calculate_case((100.0, n_cells, "endpoint_grid_check"))
        grid_rows.append(row)
        grid_rows.sort(key=lambda item: int(item["N"]))
        atomic_csv(grid_rows, GRID_CHECK_CSV)

    grid_results = pd.DataFrame(grid_rows)
    if not np.all(grid_results["status"] == "reached_exit"):
        raise RuntimeError("Не все контрольные сетки достигли выхода")
    make_grid_check_plot(grid_results)

    print("\nОсновная серия и сеточная проверка завершены.")
    print(f"Результаты: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
