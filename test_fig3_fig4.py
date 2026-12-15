# -*- coding: utf-8 -*-
"""Актуализированный расчёт и построение рисунков 3 и 4.

Неравномерный профиль из статьи и равномерный опорный профиль рассчитываются
до достижения поршнем общей выходной координаты xi_p = 4. Величина T_MAX
служит только аварийным ограничением времени. Состояние в момент выхода
определяется универсальной функцией
functions_2.interpolate_state_at_position.

Снимки для диаграмм xi-tau интерполируются на точно заданные моменты времени.
Консервативные переменные газа интерполируются как интегралы q*dx по ячейкам,
что согласовано с движением сетки.
"""

from __future__ import annotations

import hashlib
import json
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
    compute_piston_wall_flux,
    cons_to_prim,
    prim_to_cons,
    step_moving_mesh_pc,
)


# ---------------------------------------------------------------------------
# 1. Параметры расчёта, сравниваемого со статьёй [1]
# ---------------------------------------------------------------------------
GAMMA = 1.4
MU = 10.0
N = 1000
CFL = 0.4

XI_INITIAL = 1.0
XI_EXIT = 4.0
T_MAX = 10.0  # Только аварийный предел; его достижение считается ошибкой.
MAX_STEPS = 5_000_000

XI_1 = 0.1
SIGMA_2 = 0.1
SIGMA_1 = 9.1

SNAPSHOT_DT = 0.02

# Окна используются только для численного определения первого и повторного
# прихода волны к поршню. Моменты находятся по максимуму d(sigma_p)/dt.
PISTON_ARRIVAL_WINDOWS = (
    (0.8, 1.3, "Первый приход волны"),
    (1.6, 2.2, "Повторный приход волны"),
)

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "fig3_fig4_updated"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Оформление графиков
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "Times New Roman",
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 13,
        "legend.fontsize": 14.0,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


def fmt_ru(value, _position=None):
    if not np.isfinite(value):
        return ""
    if abs(value) < 5.0e-13:
        value = 0.0
    if np.isclose(value, round(value), rtol=0.0, atol=1.0e-10):
        return str(int(round(value)))
    return f"{value:g}".replace(".", ",")


def decimal_comma(value, digits):
    return f"{float(value):.{digits}f}".replace(".", ",")


def decimal_math(value, digits):
    return f"{float(value):.{digits}f}".replace(".", "{,}")


COMMA_FORMATTER = FuncFormatter(fmt_ru)


def format_axis(ax):
    ax.xaxis.set_major_formatter(COMMA_FORMATTER)
    ax.yaxis.set_major_formatter(COMMA_FORMATTER)


def save_figure(fig, basename):
    basename = Path(basename)
    basename.parent.mkdir(parents=True, exist_ok=True)
    for ax in fig.get_axes():
        if hasattr(ax, "xaxis"):
            ax.xaxis.set_major_formatter(COMMA_FORMATTER)
        if hasattr(ax, "yaxis"):
            ax.yaxis.set_major_formatter(COMMA_FORMATTER)
    fig.tight_layout()
    svg = basename.with_suffix(".svg")
    png = basename.with_suffix(".png")
    fig.savefig(svg, format="svg", bbox_inches="tight")
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {svg}")
    print(f"Сохранено: {png}")


# ---------------------------------------------------------------------------
# 3. Средства обеспечения воспроизводимости
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


KERNEL_PATH = Path(kernel.__file__).resolve()
KERNEL_SHA256 = sha256_file(KERNEL_PATH)


# ---------------------------------------------------------------------------
# 4. Начальные профили
# ---------------------------------------------------------------------------
def exact_step_cell_averages(sigma_left, sigma_right, xi_transition, n_cells):
    """Точные средние по ячейкам для кусочно-постоянного профиля."""
    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    left_fraction = np.clip(
        (xi_transition - faces[:-1]) / dx,
        0.0,
        1.0,
    )
    return left_fraction * sigma_left + (1.0 - left_fraction) * sigma_right


def make_initial_state(sigma):
    sigma = np.asarray(sigma, dtype=float)
    return prim_to_cons(
        MU * sigma,
        np.zeros_like(sigma),
        sigma,
        GAMMA,
    )


def build_initial_states():
    expected_sigma_1 = (1.0 - SIGMA_2 * (1.0 - XI_1)) / XI_1
    if not np.isclose(SIGMA_1, expected_sigma_1, rtol=0.0, atol=1.0e-14):
        raise ValueError(
            f"SIGMA_1={SIGMA_1} violates normalization; "
            f"expected {expected_sigma_1}"
        )

    sigma_nonuniform = exact_step_cell_averages(
        SIGMA_1, SIGMA_2, XI_1, N
    )
    sigma_uniform = np.ones(N, dtype=float)

    if not np.isclose(np.mean(sigma_nonuniform), 1.0, atol=2.0e-13):
        raise RuntimeError("Nonuniform initial profile is not normalized")

    return (
        sigma_nonuniform,
        make_initial_state(sigma_nonuniform),
        sigma_uniform,
        make_initial_state(sigma_uniform),
    )


# ---------------------------------------------------------------------------
# 5. Интерполяция снимков на точные моменты времени
# ---------------------------------------------------------------------------
def interpolate_state_at_time(
    q_old,
    xi_old,
    u_old,
    tau_old,
    q_new,
    xi_new,
    u_new,
    tau_new,
    tau_target,
    n_cells,
):
    denominator = tau_new - tau_old
    if denominator <= 0.0:
        raise ValueError("Time did not increase during the step")
    theta = (tau_target - tau_old) / denominator
    if theta < -1.0e-12 or theta > 1.0 + 1.0e-12:
        raise ValueError("Snapshot time is outside the current time step")
    theta = float(np.clip(theta, 0.0, 1.0))

    xi_target = xi_old + theta * (xi_new - xi_old)
    u_target = u_old + theta * (u_new - u_old)

    dx_old = xi_old / n_cells
    dx_new = xi_new / n_cells
    dx_target = xi_target / n_cells
    integrals = (
        q_old * dx_old
        + theta * (q_new * dx_new - q_old * dx_old)
    )
    q_target = integrals / dx_target
    return q_target, float(xi_target), float(u_target), float(theta)


# ---------------------------------------------------------------------------
# 6. История расчёта и интегрирование до xi_p = XI_EXIT
# ---------------------------------------------------------------------------
def boundary_values(q, u_p):
    _rho, _u, pressure = cons_to_prim(q, GAMMA)
    pressure_fixed_wall = float(pressure[0])
    pressure_piston = float(compute_piston_wall_flux(q, GAMMA, u_p)[1])
    return pressure_fixed_wall, pressure_piston


def append_history(history, q, xi_p, u_p, tau):
    pressure_fixed, pressure_piston = boundary_values(q, u_p)
    history["tau"].append(float(tau))
    history["xi_p"].append(float(xi_p))
    history["u_p"].append(float(u_p))
    history["sigma_fixed"].append(pressure_fixed)
    history["sigma_piston"].append(pressure_piston)


def append_snapshot(snapshot, q, xi_p, u_p, tau):
    rho, u_gas, pressure = cons_to_prim(q, GAMMA)
    snapshot["tau"].append(float(tau))
    snapshot["xi_p"].append(float(xi_p))
    snapshot["u_p"].append(float(u_p))
    snapshot["pressure"].append(np.asarray(pressure).copy())
    snapshot["rho"].append(np.asarray(rho).copy())
    snapshot["u_gas"].append(np.asarray(u_gas).copy())


def run_to_exit(q0, case_name, record_snapshots=False, snapshot_dt=SNAPSHOT_DT):
    if record_snapshots and snapshot_dt <= 0.0:
        raise ValueError("snapshot_dt must be positive")

    q = np.asarray(q0, dtype=float).copy()
    xi_p = XI_INITIAL
    u_p = 0.0
    tau = 0.0
    steps = 0

    history = {
        "tau": [],
        "xi_p": [],
        "u_p": [],
        "sigma_fixed": [],
        "sigma_piston": [],
    }
    append_history(history, q, xi_p, u_p, tau)

    snapshot = None
    next_snapshot_tau = None
    if record_snapshots:
        snapshot = {
            "tau": [],
            "xi_p": [],
            "u_p": [],
            "pressure": [],
            "rho": [],
            "u_gas": [],
        }
        append_snapshot(snapshot, q, xi_p, u_p, tau)
        next_snapshot_tau = snapshot_dt

    while xi_p < XI_EXIT - 1.0e-12:
        if tau >= T_MAX - 1.0e-15:
            raise RuntimeError(
                f"{case_name}: piston did not reach xi={XI_EXIT} "
                f"before safety limit tau={T_MAX}; xi={xi_p}"
            )

        rho, u_gas, pressure = cons_to_prim(q, GAMMA)
        if (
            not np.all(np.isfinite(q))
            or np.any(~np.isfinite(rho))
            or np.any(~np.isfinite(u_gas))
            or np.any(~np.isfinite(pressure))
            or np.any(rho <= 0.0)
            or np.any(pressure <= 0.0)
        ):
            raise RuntimeError(f"{case_name}: nonphysical gas state")

        dx = xi_p / N
        sound_speed = np.sqrt(GAMMA * pressure / rho)
        denominator = float(
            np.max(np.abs(u_gas) + sound_speed + abs(u_p))
        )
        dt = min(CFL * dx / denominator, T_MAX - tau)
        if not np.isfinite(dt) or dt <= 0.0:
            raise RuntimeError(f"{case_name}: invalid time step {dt}")

        q_new, xi_new, u_new, _sigma_step = step_moving_mesh_pc(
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

        reached_exit = xi_new >= XI_EXIT
        if reached_exit:
            q_end, xi_end, u_end, tau_end, theta_exit = (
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
        else:
            q_end = q_new
            xi_end = float(xi_new)
            u_end = float(u_new)
            tau_end = float(tau_new)
            theta_exit = np.nan

        # Записываем все регулярные моменты снимков внутри текущего шага.
        if record_snapshots:
            while next_snapshot_tau <= tau_end + 1.0e-12:
                if np.isclose(next_snapshot_tau, tau_end, atol=1.0e-12):
                    q_snap = q_end
                    xi_snap = xi_end
                    u_snap = u_end
                else:
                    q_snap, xi_snap, u_snap, _theta = interpolate_state_at_time(
                        q,
                        xi_p,
                        u_p,
                        tau,
                        q_end,
                        xi_end,
                        u_end,
                        tau_end,
                        next_snapshot_tau,
                        N,
                    )
                append_snapshot(
                    snapshot,
                    q_snap,
                    xi_snap,
                    u_snap,
                    next_snapshot_tau,
                )
                next_snapshot_tau += snapshot_dt

        append_history(history, q_end, xi_end, u_end, tau_end)

        if reached_exit:
            # Добавляем точный снимок на выходе, если его ещё нет.
            if record_snapshots and (
                not np.isclose(snapshot["tau"][-1], tau_end, atol=1.0e-12)
            ):
                append_snapshot(snapshot, q_end, xi_end, u_end, tau_end)
            break

        q = q_end
        xi_p = xi_end
        u_p = u_end
        tau = tau_end

        if steps >= MAX_STEPS:
            raise RuntimeError(f"{case_name}: maximum number of steps reached")

    for key in history:
        history[key] = np.asarray(history[key])
    if record_snapshots:
        snapshot["tau"] = np.asarray(snapshot["tau"])
        snapshot["xi_p"] = np.asarray(snapshot["xi_p"])
        snapshot["u_p"] = np.asarray(snapshot["u_p"])
        snapshot["pressure"] = np.asarray(snapshot["pressure"])
        snapshot["rho"] = np.asarray(snapshot["rho"])
        snapshot["u_gas"] = np.asarray(snapshot["u_gas"])

    result = {
        "case": case_name,
        "status": "reached_exit",
        "history": history,
        "snapshot": snapshot,
        "u_exit": float(history["u_p"][-1]),
        "tau_exit": float(history["tau"][-1]),
        "steps": steps,
        "theta_exit": float(theta_exit),
    }
    print(
        f"{case_name}: выход достигнут; "
        f"tau={decimal_comma(result['tau_exit'], 8)}, "
        f"u={decimal_comma(result['u_exit'], 8)}, "
        f"steps={steps}, "
        f"snapshots={0 if snapshot is None else len(snapshot['tau'])}"
    )
    return result


def detect_piston_arrivals(nonuniform):
    """Определяет приходы волн по скорости роста давления на поршне."""
    history = nonuniform["history"]
    tau = history["tau"]
    pressure = history["sigma_piston"]

    dt = np.diff(tau)
    dp = np.diff(pressure)
    valid = np.isfinite(dt) & np.isfinite(dp) & (dt > 0.0)
    growth_rate = np.full_like(dp, np.nan, dtype=float)
    growth_rate[valid] = dp[valid] / dt[valid]
    midpoint_tau = 0.5 * (tau[1:] + tau[:-1])

    events = []
    for lower, upper, label in PISTON_ARRIVAL_WINDOWS:
        mask = (
            (midpoint_tau >= lower)
            & (midpoint_tau <= upper)
            & np.isfinite(growth_rate)
        )
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            raise RuntimeError(
                f"No pressure-history points in event window [{lower}, {upper}]"
            )
        index = int(indices[np.argmax(growth_rate[indices])])
        events.append(
            {
                "label": label,
                "tau": float(midpoint_tau[index]),
                "growth_rate": float(growth_rate[index]),
                "pressure_before": float(pressure[index]),
                "pressure_after": float(pressure[index + 1]),
                "xi_p": float(
                    0.5 * (history["xi_p"][index] + history["xi_p"][index + 1])
                ),
            }
        )
    return events


# ---------------------------------------------------------------------------
# 7. Рисунок 3: давления на границах и скорости поршня
# ---------------------------------------------------------------------------
def plot_figure3(nonuniform, uniform):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    h_non = nonuniform["history"]
    h_uni = uniform["history"]

    axes[0].plot(
        h_non["tau"], h_non["sigma_fixed"], "k-", lw=1.7,
        label="Неподвижная стенка",
    )
    axes[0].plot(
        h_non["tau"], h_non["sigma_piston"], "k--", lw=1.7,
        label="Поршень",
    )
    axes[0].set_xlabel(r"$\tau$")
    axes[0].set_ylabel(r"$\sigma$")
    axes[0].set_title("а) Давление на границах области")
    axes[0].set_xlim(0.0, nonuniform["tau_exit"])
    axes[0].set_ylim(bottom=0.0)
    axes[0].grid(True, ls=":", alpha=0.75)
    axes[0].legend(fontsize=14.0)
    format_axis(axes[0])

    axes[1].plot(
        h_non["tau"], h_non["u_p"], "k-", lw=1.7,
        label=(
            "Неравномерный профиль: "
            fr"$u_p="
            f"{decimal_math(nonuniform['u_exit'], 4)}$"
        ),
    )
    axes[1].plot(
        h_uni["tau"], h_uni["u_p"], "k--", lw=1.7,
        label=(
            "Равномерный профиль: "
            fr"$u_p="
            f"{decimal_math(uniform['u_exit'], 4)}$"
        ),
    )
    axes[1].set_xlabel(r"$\tau$")
    axes[1].set_ylabel(r"$u_p$")
    axes[1].set_title("б) Скорость поршня")
    axes[1].set_xlim(0.0, max(nonuniform["tau_exit"], uniform["tau_exit"]))
    axes[1].set_ylim(bottom=0.0)
    axes[1].grid(True, ls=":", alpha=0.75)
    axes[1].legend(fontsize=14.0)
    format_axis(axes[1])

    save_figure(fig, OUT_DIR / "figure3_article_comparison")


# ---------------------------------------------------------------------------
# 8. Рисунок 4: диаграммы xi-tau
# ---------------------------------------------------------------------------
def plot_figure4(nonuniform):
    snapshot = nonuniform["snapshot"]
    if snapshot is None:
        raise ValueError("No snapshots were recorded")

    tau = snapshot["tau"]
    xi_p = snapshot["xi_p"]
    pressure = snapshot["pressure"]
    rho = snapshot["rho"]

    cell_index = np.arange(N, dtype=float) + 0.5
    X = np.outer(xi_p / N, cell_index)
    T = np.repeat(tau[:, None], N, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.6))
    fields = (
        (
            np.log10(np.maximum(pressure, 1.0e-12)),
            "viridis",
            r"$\log_{10}\sigma$",
            "а) Давление",
        ),
        (
            np.log10(np.maximum(rho, 1.0e-12)),
            "magma",
            r"$\log_{10}\rho$",
            "б) Плотность",
        ),
    )

    for ax, (field, cmap, colorbar_label, title) in zip(axes, fields):
        mesh = ax.pcolormesh(X, T, field, shading="gouraud", cmap=cmap)
        colorbar = fig.colorbar(mesh, ax=ax, format=COMMA_FORMATTER)
        colorbar.set_label(colorbar_label)

        ax.axvline(
            XI_1, color="red", ls="--", lw=1.0, alpha=0.8,
            label=r"Начальный разрыв, $\xi_1=0{,}1$",
        )
        ax.plot(xi_p, tau, color="white", lw=1.4, label="Поршень")
        ax.set_xlim(0.0, XI_EXIT)
        ax.set_ylim(0.0, nonuniform["tau_exit"])
        ax.set_xlabel(r"$\xi$")
        ax.set_ylabel(r"$\tau$")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=14.0)
        format_axis(ax)

    save_figure(fig, OUT_DIR / "figure4_wave_diagrams")


# ---------------------------------------------------------------------------
# 9. Таблицы и сводка расчёта
# ---------------------------------------------------------------------------
def save_results(
    nonuniform,
    uniform,
    sigma_nonuniform,
    sigma_uniform,
    piston_arrivals,
):
    pd.DataFrame(nonuniform["history"]).to_csv(
        OUT_DIR / "history_nonuniform.csv", index=False
    )
    pd.DataFrame(uniform["history"]).to_csv(
        OUT_DIR / "history_uniform.csv", index=False
    )

    snapshot = nonuniform["snapshot"]
    pd.DataFrame(
        {
            "snapshot": np.arange(len(snapshot["tau"])),
            "tau": snapshot["tau"],
            "xi_p": snapshot["xi_p"],
            "u_p": snapshot["u_p"],
        }
    ).to_csv(OUT_DIR / "snapshot_times.csv", index=False)

    summary = {
        "parameters": {
            "gamma": GAMMA,
            "mu": MU,
            "N": N,
            "CFL": CFL,
            "xi_initial": XI_INITIAL,
            "xi_exit": XI_EXIT,
            "time_safety_limit": T_MAX,
            "xi_1": XI_1,
            "sigma_1": SIGMA_1,
            "sigma_2": SIGMA_2,
            "snapshot_dt": SNAPSHOT_DT,
        },
        "initial_profiles": {
            "nonuniform_mean": float(np.mean(sigma_nonuniform)),
            "nonuniform_min": float(np.min(sigma_nonuniform)),
            "nonuniform_max": float(np.max(sigma_nonuniform)),
            "uniform_mean": float(np.mean(sigma_uniform)),
        },
        "nonuniform": {
            "status": nonuniform["status"],
            "u_p": nonuniform["u_exit"],
            "tau_exit": nonuniform["tau_exit"],
            "steps": nonuniform["steps"],
            "theta_exit": nonuniform["theta_exit"],
        },
        "uniform": {
            "status": uniform["status"],
            "u_p": uniform["u_exit"],
            "tau_exit": uniform["tau_exit"],
            "steps": uniform["steps"],
            "theta_exit": uniform["theta_exit"],
        },
        "piston_wave_arrivals": piston_arrivals,
        "kernel": {
            "path": str(KERNEL_PATH),
            "sha256": KERNEL_SHA256,
        },
    }
    with (OUT_DIR / "run_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 10. Главная функция
# ---------------------------------------------------------------------------
def main():
    if not hasattr(kernel, "interpolate_state_at_position"):
        raise ImportError(
            "The local functions_2.py has no interpolate_state_at_position(). "
            "Use the updated kernel from the final Test 1."
        )

    (
        sigma_nonuniform,
        q0_nonuniform,
        sigma_uniform,
        q0_uniform,
    ) = build_initial_states()

    print("Расчёт неравномерного профиля до xi_p = 4...")
    nonuniform = run_to_exit(
        q0_nonuniform,
        "Неравномерный профиль",
        record_snapshots=True,
        snapshot_dt=SNAPSHOT_DT,
    )

    print("Расчёт равномерного профиля до xi_p = 4...")
    uniform = run_to_exit(
        q0_uniform,
        "Равномерный профиль",
        record_snapshots=False,
    )

    piston_arrivals = detect_piston_arrivals(nonuniform)
    print("Автоматически определённые моменты прихода волн к поршню:")
    for event in piston_arrivals:
        print(
            f"  {event['label']}: "
            f"tau={decimal_comma(event['tau'], 8)}, "
            f"xi_p={decimal_comma(event['xi_p'], 8)}, "
            f"d_sigma_p/d_tau={decimal_comma(event['growth_rate'], 5)}"
        )

    plot_figure3(nonuniform, uniform)
    plot_figure4(nonuniform)
    save_results(
        nonuniform,
        uniform,
        sigma_nonuniform,
        sigma_uniform,
        piston_arrivals,
    )

    print("=" * 72)
    print(f"SHA-256 ядра: {KERNEL_SHA256}")
    print(
        "Неравномерный профиль: "
        f"tau_exit={decimal_comma(nonuniform['tau_exit'], 10)}, "
        f"u_p={decimal_comma(nonuniform['u_exit'], 10)}"
    )
    print(
        "Равномерный профиль:   "
        f"tau_exit={decimal_comma(uniform['tau_exit'], 10)}, "
        f"u_p={decimal_comma(uniform['u_exit'], 10)}"
    )
    print(f"Результаты: {OUT_DIR}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
