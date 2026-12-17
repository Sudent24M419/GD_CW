# -*- coding: utf-8 -*-
"""Окончательное сравнение профилей и проверка сеточной сходимости.

Для каждого значения N все профили заново дискретизируются, нормируются
и рассчитываются актуальным газодинамическим ядром до xi_p = 4.
Сохранённые ранее выходные скорости не используются.

Сравниваемые варианты:
  1. равномерный профиль при xi_p,0 = 1;
  2. оптимизированный профиль th из итогового свипа при sigma_max = 10;
  3. эмпирический профиль th при sigma_max = 10;
  4. оптимизированный 20-узловой PCHIP-сплайн;
  5. оптимизированная ступень из итогового свипа при sigma_max = 10;
  6. равномерный профиль sigma = 10 в коротком ресивере xi_p,0 = 0,1.

По умолчанию используются сетки N = 500, 1000, 2000. После каждого
расчёта таблица результатов обновляется атомарно, поэтому прерванный
запуск можно безопасно продолжить.

Ожидаемая структура каталогов:

    final_comparison.py
    functions_2.py
    opt_spline20_variant2/
        best_knots.csv
        best_summary.json
    th_sigma_sweep_final_results/
        config.json
        step_summary.csv
        th_summary.csv

Запуск:

    python final_comparison_grid_convergence.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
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
# 1. Параметры задачи
# ---------------------------------------------------------------------------
GAMMA = 1.4
MU = 10.0
CFL = 0.5
XI_EXIT = 4.0
TIME_LIMIT = 8.0
MAX_STEPS = 4_000_000
SIGMA_MAX = 10.0

DEFAULT_GRIDS = (500, 1000, 2000)

# Эмпирические зависимости, используемые в диапазоне 3 <= sigma_max <= 15.
XI_C_COEFFICIENT = 0.921899660172
DELTA_FLOOR = 0.002
DELTA_AMPLITUDE = 0.039
DELTA_DECAY_BASE = 4.0

SCRIPT_DIR = Path(__file__).resolve().parent
SPLINE_DIR = SCRIPT_DIR / "opt_spline20_variant2"
BEST_KNOTS_CSV = SPLINE_DIR / "best_knots.csv"
BEST_SUMMARY_JSON = SPLINE_DIR / "best_summary.json"

SWEEP_DIR = SCRIPT_DIR / "th_sigma_sweep_final_results"
SWEEP_CONFIG_JSON = SWEEP_DIR / "config.json"
STEP_SUMMARY_CSV = SWEEP_DIR / "step_summary.csv"
TH_SUMMARY_CSV = SWEEP_DIR / "th_summary.csv"


PROFILE_ORDER = (
    "uniform",
    "th_optimized",
    "th_empirical",
    "spline20",
    "step_optimized",
    "short_receiver",
)

PROFILE_LABELS = {
    "uniform": "Равномерный профиль",
    "th_optimized": r"Оптимизированный профиль $\operatorname{th}$",
    "th_empirical": r"Эмпирический профиль $\operatorname{th}$",
    "spline20": "Оптимизированный сплайн, 20 узлов",
    "step_optimized": "Оптимизированная ступень",
    "short_receiver": "Короткий ресивер",
}

PROFILE_STYLES = {
    "uniform": dict(color="0.25", ls=(0, (1, 2)), lw=1.5),
    "th_optimized": dict(color="C1", ls="-", lw=1.8),
    "th_empirical": dict(color="C3", ls="-", lw=1.8),
    "spline20": dict(color="C4", ls="-.", lw=1.5),
    "step_optimized": dict(color="C0", ls="--", lw=1.5),
    "short_receiver": dict(color="C2", ls=":", lw = 3.0),
}


# ---------------------------------------------------------------------------
# 2. Оформление рисунков
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 15,
        "legend.fontsize": 11.5,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
    }
)


def decimal_tick(value, _position=None):
    """Подпись деления с десятичной запятой."""
    if not np.isfinite(value):
        return ""
    if abs(value) < 5.0e-14:
        value = 0.0
    if np.isclose(value, round(value), rtol=0.0, atol=1.0e-12):
        return str(int(round(value)))
    return f"{value:g}".replace(".", ",")


COMMA_FORMATTER = FuncFormatter(decimal_tick)


def format_axis(axis):
    axis.xaxis.set_major_formatter(COMMA_FORMATTER)
    axis.yaxis.set_major_formatter(COMMA_FORMATTER)
    axis.grid(True, linestyle=":", alpha=0.72)


def decimal_math(value, digits=4):
    return f"{float(value):.{digits}f}".replace(".", "{,}")


# ---------------------------------------------------------------------------
# 3. Служебные операции и контроль происхождения данных
# ---------------------------------------------------------------------------
def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(data, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def atomic_csv(rows, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, path)


def csv_boolean(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def validate_configuration(configuration, kernel_hash):
    expected = {
        "gamma": GAMMA,
        "mu": MU,
        "N": 500,
        "CFL": CFL,
        "xi_initial": 1.0,
        "xi_exit": XI_EXIT,
    }
    for name, expected_value in expected.items():
        actual_value = float(configuration[name])
        if not np.isclose(
            actual_value,
            float(expected_value),
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise RuntimeError(
                f"Параметр свипа {name}={actual_value} не совпадает "
                f"с ожидаемым значением {expected_value}."
            )
    if configuration["kernel_sha256"] != kernel_hash:
        raise RuntimeError(
            "Итоговый свип и текущий расчёт используют разные ядра.\n"
            f"Свип:   {configuration['kernel_sha256']}\n"
            f"Текущее: {kernel_hash}"
        )
    if configuration.get("step_variable") != "xi_s":
        raise RuntimeError("В свипе оптимизировался неожиданный параметр ступени.")
    if configuration.get("profile_normalization") != "analytic continuous integral":
        raise RuntimeError("В свипе использована другая нормировка профилей.")


def load_fixed_parameters(kernel_hash):
    """Загружает узлы сплайна и параметры оптимизированной ступени."""
    required_paths = (
        BEST_KNOTS_CSV,
        BEST_SUMMARY_JSON,
        SWEEP_CONFIG_JSON,
        STEP_SUMMARY_CSV,
        TH_SUMMARY_CSV,
    )
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Отсутствуют исходные файлы:\n" + "\n".join(missing))

    with BEST_SUMMARY_JSON.open("r", encoding="utf-8") as stream:
        spline_summary = json.load(stream)
    expected_spline_hash = spline_summary["provenance"]["kernel_sha256"]
    if expected_spline_hash != kernel_hash:
        raise RuntimeError(
            "Оптимизация сплайна и итоговый расчёт используют разные ядра."
        )
    spline_configuration = spline_summary["configuration"]
    expected_spline_configuration = {
        "gamma": GAMMA,
        "mu": MU,
        "N": 500,
        "CFL": CFL,
        "xi_initial": 1.0,
        "xi_exit": XI_EXIT,
        "sigma_max": SIGMA_MAX,
        "m_knots": 20,
    }
    for name, expected_value in expected_spline_configuration.items():
        actual_value = float(spline_configuration[name])
        if not np.isclose(
            actual_value,
            float(expected_value),
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise RuntimeError(
                f"Параметр оптимизации сплайна {name}={actual_value} "
                f"не совпадает с ожидаемым {expected_value}."
            )

    knots = pd.read_csv(BEST_KNOTS_CSV)
    required_knot_columns = {"xi_k", "x_k_log10_p_raw"}
    missing_columns = required_knot_columns.difference(knots.columns)
    if missing_columns:
        raise ValueError(
            f"В best_knots.csv отсутствуют столбцы: {sorted(missing_columns)}"
        )
    if len(knots) != 20:
        raise ValueError(f"Ожидалось 20 узлов сплайна, найдено {len(knots)}.")

    with SWEEP_CONFIG_JSON.open("r", encoding="utf-8") as stream:
        sweep_config = json.load(stream)
    validate_configuration(sweep_config, kernel_hash)

    th_table = pd.read_csv(TH_SUMMARY_CSV)
    required_th_columns = {
        "sigma_max",
        "xi_c",
        "delta",
        "u_exit",
        "tau_exit",
        "steps",
        "status",
        "optimizer_success_any",
        "at_xi_c_lower_bound",
        "at_xi_c_upper_bound",
        "at_delta_lower_bound",
        "at_delta_upper_bound",
    }
    missing_th_columns = required_th_columns.difference(th_table.columns)
    if missing_th_columns:
        raise ValueError(
            "В th_summary.csv отсутствуют столбцы: "
            f"{sorted(missing_th_columns)}"
        )
    th_selected = th_table[
        np.isclose(
            th_table["sigma_max"].to_numpy(float),
            SIGMA_MAX,
            rtol=0.0,
            atol=1.0e-12,
        )
    ]
    if len(th_selected) != 1:
        raise RuntimeError(
            f"Для sigma_max={SIGMA_MAX:g} ожидалась одна строка th-профиля, "
            f"найдено {len(th_selected)}."
        )
    th_row = th_selected.iloc[0]
    if str(th_row["status"]).strip().lower() != "ok":
        raise RuntimeError(
            f"Результат оптимизации th-профиля: {th_row['status']!r}."
        )
    if not csv_boolean(th_row["optimizer_success_any"]):
        raise RuntimeError("Оптимизатор th-профиля не сообщил об успешном завершении.")
    if (
        csv_boolean(th_row["at_xi_c_lower_bound"])
        or csv_boolean(th_row["at_xi_c_upper_bound"])
        or csv_boolean(th_row["at_delta_lower_bound"])
        or csv_boolean(th_row["at_delta_upper_bound"])
    ):
        raise RuntimeError("Оптимум th-профиля находится на границе поиска.")

    step_table = pd.read_csv(STEP_SUMMARY_CSV)
    required_step_columns = {
        "sigma_max",
        "xi_s",
        "sigma_low",
        "status",
        "optimizer_success_any",
        "at_xi_s_lower_bound",
        "at_xi_s_upper_bound",
    }
    missing_step_columns = required_step_columns.difference(step_table.columns)
    if missing_step_columns:
        raise ValueError(
            "В step_summary.csv отсутствуют столбцы: "
            f"{sorted(missing_step_columns)}"
        )
    selected = step_table[
        np.isclose(
            step_table["sigma_max"].to_numpy(float),
            SIGMA_MAX,
            rtol=0.0,
            atol=1.0e-12,
        )
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Для sigma_max={SIGMA_MAX:g} ожидалась одна строка ступени, "
            f"найдено {len(selected)}."
        )
    row = selected.iloc[0]
    if str(row["status"]).strip().lower() != "ok":
        raise RuntimeError(f"Результат оптимизации ступени: {row['status']!r}.")
    if not csv_boolean(row["optimizer_success_any"]):
        raise RuntimeError("Оптимизатор ступени не сообщил об успешном завершении.")
    if csv_boolean(row["at_xi_s_lower_bound"]) or csv_boolean(
        row["at_xi_s_upper_bound"]
    ):
        raise RuntimeError("Оптимум ступени находится на границе поиска.")

    return {
        "spline_xi_knots": knots["xi_k"].to_numpy(float),
        "spline_log10_raw_knots": knots[
            "x_k_log10_p_raw"
        ].to_numpy(float),
        "th_optimized_xi_c": float(th_row["xi_c"]),
        "th_optimized_delta": float(th_row["delta"]),
        "th_optimized_u_exit_reference": float(th_row["u_exit"]),
        "th_optimized_tau_exit_reference": float(th_row["tau_exit"]),
        "th_optimized_steps_reference": int(th_row["steps"]),
        "step_optimized_xi_s": float(row["xi_s"]),
        "step_optimized_sigma_low_reference": float(row["sigma_low"]),
        "source_spline_knots": str(BEST_KNOTS_CSV),
        "source_th_summary": str(TH_SUMMARY_CSV),
        "source_step_summary": str(STEP_SUMMARY_CSV),
    }


# ---------------------------------------------------------------------------
# 4. Непрерывные профили и точные средние по ячейкам
# ---------------------------------------------------------------------------
def log_cosh(value):
    value = np.asarray(value, dtype=float)
    return np.logaddexp(value, -value) - np.log(2.0)


def transition_antiderivative(xi, xi_c, delta):
    xi = np.asarray(xi, dtype=float)
    return 0.5 * (
        xi - delta * log_cosh((xi - xi_c) / delta)
    )


def transition_integral(a, b, xi_c, delta):
    return transition_antiderivative(b, xi_c, delta) - (
        transition_antiderivative(a, xi_c, delta)
    )


def transition_value(xi, xi_c, delta):
    argument = np.clip(
        (np.asarray(xi, dtype=float) - xi_c) / delta,
        -350.0,
        350.0,
    )
    return 0.5 * (1.0 - np.tanh(argument))


def pressure_ratio_for_constraints(sigma_max, xi_c, delta):
    """Отношение ненормированных нижней и верхней полок профиля th."""
    integral = float(transition_integral(0.0, 1.0, xi_c, delta))
    value_at_zero = float(transition_value(0.0, xi_c, delta))
    numerator = sigma_max * integral - value_at_zero
    denominator = (
        (1.0 - value_at_zero)
        - sigma_max * (1.0 - integral)
    )
    if not np.isfinite(denominator) or abs(denominator) < 1.0e-14:
        raise ValueError("Вырожденная нормировка профиля th.")
    ratio = float(numerator / denominator)
    if not np.isfinite(ratio) or not (0.0 < ratio < 1.0):
        raise ValueError(f"Недопустимое отношение давлений профиля th: {ratio}")
    return ratio


def make_th_profile(n_cells, xi_c, delta):
    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    ratio = pressure_ratio_for_constraints(SIGMA_MAX, xi_c, delta)
    integral = float(transition_integral(0.0, 1.0, xi_c, delta))
    normalization = ratio + (1.0 - ratio) * integral
    transition_average = (
        transition_antiderivative(faces[1:], xi_c, delta)
        - transition_antiderivative(faces[:-1], xi_c, delta)
    ) / dx
    sigma = (
        ratio + (1.0 - ratio) * transition_average
    ) / normalization
    continuous_max = float(
        (ratio + (1.0 - ratio) * transition_value(0.0, xi_c, delta))
        / normalization
    )
    continuous_min = float(
        (ratio + (1.0 - ratio) * transition_value(1.0, xi_c, delta))
        / normalization
    )
    return sigma, {
        "xi_initial": 1.0,
        "continuous_mean": 1.0,
        "continuous_integral": 1.0,
        "continuous_min": continuous_min,
        "continuous_max": continuous_max,
        "ratio_raw": ratio,
        "normalization": normalization,
        "xi_c": xi_c,
        "delta": delta,
    }


def step_sigma_low(sigma_max, xi_s):
    return (1.0 - sigma_max * xi_s) / (1.0 - xi_s)


def make_step_profile(n_cells, xi_s):
    sigma_low = float(step_sigma_low(SIGMA_MAX, xi_s))
    if not np.isfinite(sigma_low) or sigma_low <= 0.0:
        raise ValueError("Неположительная нижняя полка ступени.")
    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    high_fraction = np.clip((xi_s - faces[:-1]) / dx, 0.0, 1.0)
    sigma = high_fraction * SIGMA_MAX + (1.0 - high_fraction) * sigma_low
    return sigma, {
        "xi_initial": 1.0,
        "continuous_mean": 1.0,
        "continuous_integral": 1.0,
        "continuous_min": sigma_low,
        "continuous_max": SIGMA_MAX,
        "xi_s": xi_s,
        "sigma_low": sigma_low,
    }


def make_spline_profile(n_cells, fixed):
    xi_knots = fixed["spline_xi_knots"]
    raw_knots = 10.0 ** fixed["spline_log10_raw_knots"]
    interpolator = PchipInterpolator(xi_knots, raw_knots, extrapolate=False)
    normalization = float(interpolator.integrate(0.0, 1.0))
    antiderivative = interpolator.antiderivative()
    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    raw_cell_average = (
        antiderivative(faces[1:]) - antiderivative(faces[:-1])
    ) / dx
    sigma = raw_cell_average / normalization
    normalized_knots = raw_knots / normalization
    return sigma, {
        "xi_initial": 1.0,
        "continuous_mean": 1.0,
        "continuous_integral": 1.0,
        "continuous_min": float(np.min(normalized_knots)),
        "continuous_max": float(np.max(normalized_knots)),
        "normalization": normalization,
        "knot_count": len(xi_knots),
    }


def make_uniform_profile(n_cells, xi_initial, sigma_value):
    sigma = np.full(n_cells, sigma_value, dtype=float)
    pressure_integral = float(xi_initial * sigma_value)
    return sigma, {
        "xi_initial": float(xi_initial),
        "continuous_mean": float(sigma_value),
        "continuous_integral": pressure_integral,
        "continuous_min": float(sigma_value),
        "continuous_max": float(sigma_value),
    }


def audit_profile(profile_id, n_cells, sigma, metadata):
    xi_initial = float(metadata["xi_initial"])
    cell_mean = float(np.mean(sigma))
    pressure_integral = xi_initial * cell_mean
    row = {
        "profile": profile_id,
        "N": int(n_cells),
        "xi_initial": xi_initial,
        "continuous_mean": float(metadata["continuous_mean"]),
        "continuous_integral": float(metadata["continuous_integral"]),
        "continuous_min": float(metadata["continuous_min"]),
        "continuous_max": float(metadata["continuous_max"]),
        "cell_mean": cell_mean,
        "cell_min": float(np.min(sigma)),
        "cell_max": float(np.max(sigma)),
        "cell_pressure_integral": pressure_integral,
        "dimensionless_gas_mass": MU * pressure_integral,
        "normalization_error": pressure_integral - 1.0,
    }
    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise FloatingPointError(f"Нефизический профиль {profile_id}, N={n_cells}.")
    if not np.isclose(pressure_integral, 1.0, rtol=0.0, atol=5.0e-12):
        raise FloatingPointError(
            f"Нарушена нормировка {profile_id}, N={n_cells}: "
            f"интеграл={pressure_integral:.17g}."
        )
    if float(metadata["continuous_max"]) > SIGMA_MAX + 5.0e-10:
        raise FloatingPointError(
            f"Профиль {profile_id} превышает sigma_max={SIGMA_MAX:g}."
        )
    return row


def build_profiles(n_cells, fixed):
    xi_c = XI_C_COEFFICIENT / SIGMA_MAX
    delta = (
        DELTA_FLOOR
        + DELTA_AMPLITUDE / DELTA_DECAY_BASE ** (SIGMA_MAX - 3.0)
    )

    profiles = {}
    profiles["uniform"] = make_uniform_profile(n_cells, 1.0, 1.0)
    profiles["th_optimized"] = make_th_profile(
        n_cells,
        fixed["th_optimized_xi_c"],
        fixed["th_optimized_delta"],
    )
    profiles["th_empirical"] = make_th_profile(n_cells, xi_c, delta)
    profiles["spline20"] = make_spline_profile(n_cells, fixed)
    profiles["step_optimized"] = make_step_profile(
        n_cells,
        fixed["step_optimized_xi_s"],
    )
    profiles["short_receiver"] = make_uniform_profile(n_cells, 0.1, 10.0)

    audits = []
    for profile_id, (sigma, metadata) in profiles.items():
        audits.append(
            audit_profile(profile_id, n_cells, sigma, metadata)
        )
    return profiles, audits


# ---------------------------------------------------------------------------
# 5. Газодинамический расчёт до общей выходной плоскости
# ---------------------------------------------------------------------------
def make_conservative_state(sigma):
    sigma = np.asarray(sigma, dtype=float)
    return prim_to_cons(
        MU * sigma,
        np.zeros_like(sigma),
        sigma,
        GAMMA,
    )


def run_profile(profile_id, n_cells, sigma, metadata, keep_history):
    q = make_conservative_state(sigma)
    xi_p = float(metadata["xi_initial"])
    u_p = 0.0
    tau = 0.0
    steps = 0
    started = time.perf_counter()

    history = {"tau": [0.0], "xi_p": [xi_p], "u_p": [0.0]}

    while xi_p < XI_EXIT - 1.0e-12 and tau < TIME_LIMIT - 1.0e-15:
        rho, velocity, pressure = cons_to_prim(q, GAMMA)
        if (
            not np.all(np.isfinite(q))
            or np.any(~np.isfinite(rho))
            or np.any(~np.isfinite(velocity))
            or np.any(~np.isfinite(pressure))
            or np.any(rho <= 0.0)
            or np.any(pressure <= 0.0)
        ):
            raise RuntimeError(
                f"Нефизическое состояние: {profile_id}, N={n_cells}."
            )

        dx = xi_p / n_cells
        sound_speed = np.sqrt(GAMMA * pressure / rho)
        denominator = float(
            np.max(np.abs(velocity) + sound_speed + abs(u_p))
        )
        dt = min(CFL * dx / denominator, TIME_LIMIT - tau)
        if not np.isfinite(dt) or dt <= 0.0:
            raise RuntimeError(f"Недопустимый шаг времени: {profile_id}.")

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
            if not np.all(np.isfinite(q_exit)) or not np.isclose(
                xi_exact,
                XI_EXIT,
                rtol=0.0,
                atol=1.0e-13,
            ):
                raise RuntimeError(f"Ошибка интерполяции выхода: {profile_id}.")
            history["tau"].append(float(tau_exit))
            history["xi_p"].append(float(xi_exact))
            history["u_p"].append(float(u_exit))
            return {
                "profile": profile_id,
                "N": int(n_cells),
                "status": "reached_exit",
                "u_exit": float(u_exit),
                "tau_exit": float(tau_exit),
                "steps": int(steps),
                "theta_exit": float(theta_exit),
                "xi_initial": float(metadata["xi_initial"]),
                "travel": float(XI_EXIT - metadata["xi_initial"]),
                "task_seconds": float(time.perf_counter() - started),
                "history": history if keep_history else None,
            }

        q = q_new
        xi_p = float(xi_new)
        u_p = float(u_new)
        tau = float(tau_new)
        if keep_history:
            history["tau"].append(tau)
            history["xi_p"].append(xi_p)
            history["u_p"].append(u_p)

        if steps >= MAX_STEPS:
            raise RuntimeError(f"Превышено число шагов: {profile_id}, N={n_cells}.")

    raise RuntimeError(
        f"Профиль {profile_id}, N={n_cells} не достиг xi={XI_EXIT:g} "
        f"до tau={TIME_LIMIT:g}."
    )


# ---------------------------------------------------------------------------
# 6. Сохранение историй и таблиц
# ---------------------------------------------------------------------------
def history_file(output_dir, profile_id, n_cells):
    return output_dir / f"history_{profile_id}_N{n_cells}.csv"


def save_history(history, path):
    rows = [
        {"tau": tau, "xi_p": xi_p, "u_p": u_p}
        for tau, xi_p, u_p in zip(
            history["tau"],
            history["xi_p"],
            history["u_p"],
        )
    ]
    atomic_csv(rows, path)


def load_history(path):
    table = pd.read_csv(path)
    return {
        "tau": table["tau"].to_list(),
        "xi_p": table["xi_p"].to_list(),
        "u_p": table["u_p"].to_list(),
    }


def result_key(profile_id, n_cells):
    return profile_id, int(n_cells)


def load_existing_results(path):
    if not path.exists():
        return []
    table = pd.read_csv(path)
    return table.to_dict(orient="records")


def add_convergence_columns(results, finest_n):
    table = pd.DataFrame(results).copy()
    finest = (
        table[table["N"] == finest_n]
        .set_index("profile")["u_exit"]
        .to_dict()
    )
    table["u_finest"] = table["profile"].map(finest)
    table["relative_to_finest_percent"] = (
        table["u_exit"] / table["u_finest"] - 1.0
    ) * 100.0

    uniform = table[table["profile"] == "uniform"].set_index("N")[
        "u_exit"
    ].to_dict()
    table["u_uniform_same_N"] = table["N"].map(uniform)
    table["u_over_uniform_same_N"] = (
        table["u_exit"] / table["u_uniform_same_N"]
    )

    # КПД по формуле eta = (gamma - 1) * u_p^2 / 2.
    # Относительный КПД нормируется на однородный базовый случай
    # на той же расчётной сетке N.
    table["eta"] = 0.5 * (GAMMA - 1.0) * table["u_exit"] ** 2
    table["eta_uniform_same_N"] = (
        0.5 * (GAMMA - 1.0) * table["u_uniform_same_N"] ** 2
    )
    table["eta_over_uniform_same_N"] = (
        table["eta"] / table["eta_uniform_same_N"]
    )
    table["eta_percent"] = 100.0 * table["eta"]
    table["eta_gain_percent"] = 100.0 * (table["eta_over_uniform_same_N"] - 1.0)
    order = {name: index for index, name in enumerate(PROFILE_ORDER)}
    table["profile_order"] = table["profile"].map(order)
    table.sort_values(["profile_order", "N"], inplace=True)
    table.drop(columns=["profile_order"], inplace=True)
    return table



def save_report_table(result_table, finest_n, output_dir):
    """Таблица для РПЗ: КПД и прирост КПД в процентах."""
    labels = {
        "uniform": "Однородный (базовый)",
        "th_optimized": "Оптимизированный профиль th",
        "th_empirical": "Эмпирическая формула на основе th",
        "spline20": "Сплайн, 20 узлов",
        "step_optimized": "Кусочно-постоянный оптимизированный",
        "short_receiver": "Однородный, укороченный ресивер",
    }
    rows = result_table.loc[result_table["N"] == finest_n].set_index("profile")
    rows = rows.loc[list(PROFILE_ORDER)]
    report = pd.DataFrame({
        "Профиль": [labels[key] for key in rows.index],
        "u_p": rows["u_exit"].to_numpy(),
        "u_p/u_p0": rows["u_over_uniform_same_N"].to_numpy(),
        "eta, %": rows["eta_percent"].to_numpy(),
        "(eta-eta0)/eta0, %": rows["eta_gain_percent"].to_numpy(),
    })
    report.to_csv(output_dir / "report_table.csv", index=False,
                  sep=";", decimal=",", float_format="%.6f", encoding="utf-8-sig")
    print(f"\nТаблица для РПЗ: N={finest_n}, sigma_max={SIGMA_MAX:g}")
    print(report.to_string(index=False, float_format=lambda x: f"{x:.6f}".replace(".", ",")))


# ---------------------------------------------------------------------------
# 7. Рисунки
# ---------------------------------------------------------------------------
def save_initial_profiles(profiles, n_cells, output_dir):
    rows = []
    for profile_id in PROFILE_ORDER:
        sigma, metadata = profiles[profile_id]
        xi_initial = float(metadata["xi_initial"])
        centers = (np.arange(n_cells, dtype=float) + 0.5) * (
            xi_initial / n_cells
        )
        rows.extend(
            {
                "profile": profile_id,
                "N": n_cells,
                "xi": float(xi),
                "sigma": float(value),
            }
            for xi, value in zip(centers, sigma)
        )
    atomic_csv(rows, output_dir / f"initial_profiles_N{n_cells}.csv")


def make_final_comparison_figure(
    profiles,
    histories,
    result_table,
    finest_n,
    output_dir,
):
    figure, (axis_profile, axis_velocity) = plt.subplots(
        1,
        2,
        figsize=(16.0, 6.0),
    )

    plotted_profiles = (
        "uniform",
        "th_optimized",
        "th_empirical",
        "spline20",
        "step_optimized",
        "short_receiver",
    )

    finest_rows = result_table[result_table["N"] == finest_n].set_index(
        "profile"
    )
    uniform_speed = float(finest_rows.loc["uniform", "u_exit"])

    for profile_id in plotted_profiles:
        sigma, metadata = profiles[profile_id]
        xi_initial = float(metadata["xi_initial"])
        centers = (np.arange(finest_n, dtype=float) + 0.5) * (
            xi_initial / finest_n
        )
        style = PROFILE_STYLES[profile_id]
        label = PROFILE_LABELS[profile_id]
        axis_profile.plot(centers, sigma, label=label, **style)

        history = histories[profile_id]
        axis_velocity.plot(
            history["tau"],
            history["u_p"],
            label=label,
            **style,
        )

    axis_profile.set_xlim(0.0, 0.4)
    axis_profile.set_ylim(bottom=0.0)
    axis_profile.set_xlabel(r"$\xi$")
    axis_profile.set_ylabel(r"$\sigma$")
    axis_profile.set_title("а) Начальные профили давления")
    axis_profile.legend(loc="upper right", fontsize=14.0)
    format_axis(axis_profile)

    relative_axis = axis_velocity.twinx()
    maximum_speed = float(
        result_table[result_table["N"] == finest_n]["u_exit"].max()
    )
    axis_velocity.set_xlim(left=0.0)
    axis_velocity.set_ylim(0.0, 1.12 * maximum_speed)
    relative_axis.set_ylim(0.0, 1.12 * maximum_speed / uniform_speed)
    axis_velocity.set_xlabel(r"$\tau$")
    axis_velocity.set_ylabel(r"$u_p$")
    relative_axis.set_ylabel(r"$u_p/u_0$")
    axis_velocity.set_title(
        "б) Скорость поршня "
        f"($N={finest_n}$; $u_0={decimal_math(uniform_speed, 4)}$)"
    )
    axis_velocity.legend(loc="lower right", fontsize=14.0)
    format_axis(axis_velocity)
    relative_axis.yaxis.set_major_formatter(COMMA_FORMATTER)

    figure.tight_layout()
    figure.savefig(
        output_dir / "final_profile_comparison.svg",
        bbox_inches="tight",
    )
    figure.savefig(
        output_dir / "final_profile_comparison.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(figure)


def make_grid_convergence_figure(result_table, grids, output_dir):
    figure, axis_error = plt.subplots(
        1,
        1,
        figsize=(10.0, 5.0),
    )

    for profile_id in PROFILE_ORDER:
        selected = result_table[result_table["profile"] == profile_id].sort_values(
            "N"
        )
        style = PROFILE_STYLES[profile_id].copy()
        style["marker"] = "o"
        axis_error.plot(
            selected["N"],
            selected["relative_to_finest_percent"],
            label=PROFILE_LABELS[profile_id],
            **style,
        )

    axis_error.axhline(0.0, color="black", linewidth=1.0)
    axis_error.set_xlabel(r"$N$")
    axis_error.set_ylabel(
        "Отклонение от результата\n"
        f"при N = {max(grids)}, %"
    )
    axis_error.set_title("Сеточная сходимость: отклонение от результата при максимальном N")
    axis_error.set_xticks(grids)
    axis_error.legend(loc="best", fontsize=10.5, ncol=2)
    format_axis(axis_error)

    figure.tight_layout()
    figure.savefig(
        output_dir / "grid_convergence.svg",
        bbox_inches="tight",
    )
    figure.savefig(
        output_dir / "grid_convergence.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(figure)


# ---------------------------------------------------------------------------
# 8. Основной сценарий
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grids",
        nargs="+",
        type=int,
        default=list(DEFAULT_GRIDS),
        help="Числа ячеек; по умолчанию: 500 1000 2000.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_DIR / "final_comparison_results",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Не использовать ранее сохранённые результаты этого скрипта.",
    )
    arguments = parser.parse_args()

    grids = sorted(set(arguments.grids))
    if not grids or any(value < 50 for value in grids):
        parser.error("Все значения N должны быть целыми и не меньше 50.")
    finest_n = max(grids)
    output_dir = arguments.out_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not hasattr(kernel, "interpolate_state_at_position"):
        raise ImportError(
            "В functions_2.py отсутствует interpolate_state_at_position(). "
            "Используйте актуальное ядро после исправления теста 1."
        )

    kernel_path = Path(kernel.__file__).resolve()
    kernel_hash = sha256_file(kernel_path)
    fixed = load_fixed_parameters(kernel_hash)

    xi_c = XI_C_COEFFICIENT / SIGMA_MAX
    delta = (
        DELTA_FLOOR
        + DELTA_AMPLITUDE / DELTA_DECAY_BASE ** (SIGMA_MAX - 3.0)
    )
    optimized_sigma_low = step_sigma_low(
        SIGMA_MAX,
        fixed["step_optimized_xi_s"],
    )
    if not np.isclose(
        optimized_sigma_low,
        fixed["step_optimized_sigma_low_reference"],
        rtol=0.0,
        atol=2.0e-12,
    ):
        raise RuntimeError(
            "Нижняя полка оптимизированной ступени не воспроизводит "
            "результат свипа."
        )

    configuration = {
        "gamma": GAMMA,
        "mu": MU,
        "CFL": CFL,
        "xi_exit": XI_EXIT,
        "time_limit": TIME_LIMIT,
        "grids": grids,
        "sigma_max": SIGMA_MAX,
        "empirical_th": {
            "xi_c_formula": "0.921899660172 / sigma_max; 3 <= sigma_max <= 15",
            "xi_c": xi_c,
            "delta_formula": "0.002 + 0.039 / 4 ** (sigma_max - 3)",
            "delta": delta,
        },
        "th_optimized": {
            "source": fixed["source_th_summary"],
            "source_grid_N": 500,
            "xi_c": fixed["th_optimized_xi_c"],
            "delta": fixed["th_optimized_delta"],
            "u_exit_reference_N500": fixed["th_optimized_u_exit_reference"],
        },
        "step_optimized": {
            "xi_s": fixed["step_optimized_xi_s"],
            "sigma_low": optimized_sigma_low,
        },
        "short_receiver": {
            "xi_initial": 0.1,
            "sigma": 10.0,
            "travel": XI_EXIT - 0.1,
        },
        "main_receiver": {
            "xi_initial": 1.0,
            "travel": XI_EXIT - 1.0,
        },
        "normalization": (
            "one continuous pressure integral; exact finite-volume "
            "cell averages for every N"
        ),
        "spline_reconstruction": (
            "fixed raw CMA-ES knots; PCHIP; exact continuous integral; "
            "exact cell averages"
        ),
        "exit_interpolation": "functions_2.interpolate_state_at_position",
        "kernel_path": str(kernel_path),
        "kernel_sha256": kernel_hash,
        "source_spline_knots": fixed["source_spline_knots"],
        "source_th_summary": fixed["source_th_summary"],
        "source_step_summary": fixed["source_step_summary"],
    }
    atomic_json(configuration, output_dir / "config.json")

    results_path = output_dir / "grid_results_checkpoint.csv"
    audit_path = output_dir / "normalization_audit.csv"
    existing = [] if arguments.no_resume else load_existing_results(results_path)
    requested_keys = {
        result_key(profile_id, n_cells)
        for n_cells in grids
        for profile_id in PROFILE_ORDER
    }
    existing = [
        row for row in existing
        if (
            result_key(row["profile"], row["N"]) in requested_keys
            and row["profile"] not in {"th_empirical", "th_optimized"}
        )
    ]
    completed = {
        result_key(row["profile"], row["N"])
        for row in existing
        if row.get("status") == "reached_exit"
    }
    results = existing
    audits_by_key = {}
    histories = {}

    tasks = [
        (n_cells, profile_id)
        for n_cells in grids
        for profile_id in PROFILE_ORDER
    ]
    session_started = time.perf_counter()
    executed_now = 0

    print("=" * 86)
    print("Окончательное сравнение профилей")
    print(f"Сетки: {grids}; выходная координата xi_p={XI_EXIT:g}")
    print(
        "Эмпирический th: "
        f"xi_c={xi_c:.12g}; delta={delta:.12g}"
    )
    print(
        "Оптимизированный th из свипа N=500: "
        f"xi_c={fixed['th_optimized_xi_c']:.12g}; "
        f"delta={fixed['th_optimized_delta']:.12g}"
    )
    print(
        "Оптимизированная ступень: "
        f"xi_s={fixed['step_optimized_xi_s']:.12g}"
    )
    print("=" * 86)

    profile_cache = {}
    for n_cells in grids:
        profiles, audit_rows = build_profiles(n_cells, fixed)
        profile_cache[n_cells] = profiles
        for row in audit_rows:
            audits_by_key[result_key(row["profile"], row["N"])] = row

    atomic_csv(
        list(audits_by_key.values()),
        audit_path,
    )

    for task_index, (n_cells, profile_id) in enumerate(tasks, start=1):
        key = result_key(profile_id, n_cells)
        finest_history_path = history_file(output_dir, profile_id, n_cells)
        needs_history = n_cells == finest_n
        can_resume = (
            not arguments.no_resume
            and key in completed
            and (not needs_history or finest_history_path.exists())
        )
        if can_resume:
            print(
                f"[пропуск {task_index:02d}/{len(tasks):02d}] "
                f"{profile_id}, N={n_cells}"
            )
            if needs_history:
                histories[profile_id] = load_history(finest_history_path)
            continue

        sigma, metadata = profile_cache[n_cells][profile_id]
        print(
            f"[расчёт {task_index:02d}/{len(tasks):02d}] "
            f"{profile_id}, N={n_cells}"
        )
        result = run_profile(
            profile_id,
            n_cells,
            sigma,
            metadata,
            keep_history=needs_history,
        )
        history = result.pop("history")

        if profile_id == "th_optimized" and n_cells == 500:
            if not np.isclose(
                result["u_exit"],
                fixed["th_optimized_u_exit_reference"],
                rtol=1.0e-11,
                atol=1.0e-11,
            ):
                raise RuntimeError(
                    "Пересчёт оптимизированного th-профиля при N=500 не "
                    "воспроизводит th_summary.csv: "
                    f"ожидалось {fixed['th_optimized_u_exit_reference']:.17g}, "
                    f"получено {result['u_exit']:.17g}."
                )

        results = [
            row for row in results
            if result_key(row["profile"], row["N"]) != key
        ]
        results.append(result)
        results.sort(
            key=lambda row: (
                PROFILE_ORDER.index(row["profile"]),
                int(row["N"]),
            )
        )
        atomic_csv(results, results_path)

        if needs_history:
            save_history(history, finest_history_path)
            histories[profile_id] = history

        executed_now += 1
        elapsed = time.perf_counter() - session_started
        mean_task = elapsed / executed_now
        pending_count = sum(
            1
            for future_n, future_profile in tasks[task_index:]
            if result_key(future_profile, future_n) not in completed
        )
        print(
            f"  u_exit={result['u_exit']:.10f}; "
            f"tau_exit={result['tau_exit']:.10f}; "
            f"шагов={result['steps']}; "
            f"время={result['task_seconds']:.1f} с; "
            f"грубая ETA={pending_count * mean_task / 60.0:.1f} мин"
        )

    result_table = add_convergence_columns(results, finest_n)
    result_table.to_csv(output_dir / "grid_results.csv", index=False)

    profiles_finest = profile_cache[finest_n]
    for profile_id in PROFILE_ORDER:
        if profile_id not in histories:
            path = history_file(output_dir, profile_id, finest_n)
            if not path.exists():
                raise FileNotFoundError(f"Не найдена история: {path}")
            histories[profile_id] = load_history(path)

    save_initial_profiles(profiles_finest, finest_n, output_dir)
    make_final_comparison_figure(
        profiles_finest,
        histories,
        result_table,
        finest_n,
        output_dir,
    )
    make_grid_convergence_figure(
        result_table,
        grids,
        output_dir,
    )

    print("\n" + "=" * 132)
    print(
        f"{'Профиль':<24} {'N':>6} {'u_exit':>14} {'tau_exit':>14} "
        f"{'к Nmax, %':>12} {'u/u0':>12} {'eta, %':>14} {'d_eta, %':>12}"
    )
    print("-" * 132)
    for _, row in result_table.iterrows():
        print(
            f"{row['profile']:<24} {int(row['N']):>6d} "
            f"{row['u_exit']:>14.9f} {row['tau_exit']:>14.9f} "
            f"{row['relative_to_finest_percent']:>12.6f} "
            f"{row['u_over_uniform_same_N']:>12.8f} "
            f"{row['eta_percent']:>14.6f} "
            f"{row['eta_gain_percent']:>12.6f}"
        )
    print("=" * 132)
    save_report_table(result_table, finest_n, output_dir)
    print(f"Результаты сохранены в: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
