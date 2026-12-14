# -*- coding: utf-8 -*-
"""Updated visualization for Figure 7.

Compared profiles:
  1. uniform pressure, sigma = 1;
  2. the optimized step profile from the final sigma sweep at sigma_max = 10;
  3. the best 20-knot PCHIP profile from the new CMA-ES calculation.

All three direct calculations use the current functions_2.py kernel and the
same universal interpolation at xi_p = 4.  Decimal commas are used in plot
ticks, legends and console output.

Expected directory layout:

    M20_visual_updated.py
    functions_2.py
    opt_spline20_variant2/
        best_knots.csv
        best_summary.json
    th_sigma_sweep_final_results/
        config.json
        step_summary.csv

Run:
    python M20_visual_updated.py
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
from scipy.interpolate import PchipInterpolator

import functions_2 as kernel
from functions_2 import (
    compute_fluxes_muscl,
    cons_to_prim,
    prim_to_cons,
    step_moving_mesh_pc,
)


# ---------------------------------------------------------------------------
# 1. Parameters
# ---------------------------------------------------------------------------
GAMMA = 1.4
MU = 10.0
N = 500
CFL = 0.5
XI_INITIAL = 1.0
XI_EXIT = 4.0
T_END_MAX = 8.0
MAX_STEPS = 2_000_000

# Максимальное давление сопоставляемой ступени.
STEP_SIGMA_MAX = 10.0

SCRIPT_DIR = Path(__file__).resolve().parent
SEARCH_DIR = SCRIPT_DIR / "opt_spline20_variant2"
BEST_KNOTS_CSV = SEARCH_DIR / "best_knots.csv"
BEST_SUMMARY_JSON = SEARCH_DIR / "best_summary.json"
SWEEP_DIR = SCRIPT_DIR / "th_sigma_sweep_final_results"
SWEEP_CONFIG_JSON = SWEEP_DIR / "config.json"
STEP_SUMMARY_CSV = SWEEP_DIR / "step_summary.csv"

OUT_DIR = SCRIPT_DIR / "figure7_updated"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Plot style and decimal comma
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 13,
        "legend.fontsize": 11.0,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
    }
)


def decimal_comma(value, digits):
    return f"{float(value):.{digits}f}".replace(".", ",")


def decimal_math(value, digits):
    """Decimal comma for a number placed inside a mathtext expression."""
    return f"{float(value):.{digits}f}".replace(".", "{,}")


def decimal_tick(value, _position=None):
    """Compact tick label with a decimal comma."""
    if not np.isfinite(value):
        return ""
    if abs(value) < 5.0e-13:
        value = 0.0
    if np.isclose(value, round(value), rtol=0.0, atol=1.0e-10):
        return str(int(round(value)))
    return f"{value:g}".replace(".", ",")


COMMA_FORMATTER = FuncFormatter(decimal_tick)


def apply_decimal_comma(ax):
    ax.xaxis.set_major_formatter(COMMA_FORMATTER)
    ax.yaxis.set_major_formatter(COMMA_FORMATTER)


# ---------------------------------------------------------------------------
# 3. Reproducibility checks and profile construction
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_spline_profile():
    if not BEST_KNOTS_CSV.exists():
        raise FileNotFoundError(
            f"Missing {BEST_KNOTS_CSV}. Copy the complete "
            "opt_spline20_variant2 directory next to this script."
        )
    if not BEST_SUMMARY_JSON.exists():
        raise FileNotFoundError(f"Missing {BEST_SUMMARY_JSON}")

    with BEST_SUMMARY_JSON.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)

    current_kernel_hash = sha256_file(Path(kernel.__file__).resolve())
    expected_kernel_hash = summary["provenance"]["kernel_sha256"]
    if current_kernel_hash != expected_kernel_hash:
        raise RuntimeError(
            "functions_2.py differs from the kernel used during CMA-ES.\n"
            f"Expected SHA256: {expected_kernel_hash}\n"
            f"Current  SHA256: {current_kernel_hash}"
        )

    config = summary["configuration"]
    expected = {
        "gamma": GAMMA,
        "mu": MU,
        "N": N,
        "CFL": CFL,
        "xi_initial": XI_INITIAL,
        "xi_exit": XI_EXIT,
    }
    for name, value in expected.items():
        if not np.isclose(float(config[name]), float(value), rtol=0.0, atol=1e-14):
            raise RuntimeError(
                f"Visualization parameter {name}={value} differs from "
                f"the CMA-ES value {config[name]}"
            )

    knots = pd.read_csv(BEST_KNOTS_CSV)
    required = {
        "k",
        "xi_k",
        "x_k_log10_p_raw",
        "p_k_raw",
        "sigma_k_normalized",
    }
    if not required.issubset(knots.columns):
        missing = sorted(required.difference(knots.columns))
        raise ValueError(f"Missing columns in best_knots.csv: {missing}")
    if len(knots) != 20:
        raise ValueError(f"Expected 20 knots, found {len(knots)}")

    xi_knots = knots["xi_k"].to_numpy(dtype=float)
    log_parameters = knots["x_k_log10_p_raw"].to_numpy(dtype=float)
    raw_knots = 10.0 ** log_parameters

    xi_centers = (np.arange(N, dtype=float) + 0.5) / N
    interpolator = PchipInterpolator(xi_knots, raw_knots, extrapolate=True)
    raw_cells = np.maximum(interpolator(xi_centers), 1.0e-10)
    normalization = float(np.mean(raw_cells))
    sigma_cells = raw_cells / normalization

    saved = summary["result"]
    if not np.isclose(
        normalization,
        float(saved["normalization"]),
        rtol=0.0,
        atol=2.0e-12,
    ):
        raise RuntimeError("Reconstructed spline normalization does not match")
    if not np.isclose(
        np.max(sigma_cells),
        float(saved["sigma_max_cells"]),
        rtol=0.0,
        atol=2.0e-12,
    ):
        raise RuntimeError("Reconstructed spline maximum does not match")
    if not np.isclose(np.mean(sigma_cells), 1.0, rtol=0.0, atol=2.0e-12):
        raise RuntimeError("Spline profile is not normalized")

    return xi_centers, sigma_cells, summary, current_kernel_hash


def _csv_boolean(value):
    """Преобразует логическое значение из CSV в bool."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_optimized_step(current_kernel_hash):
    """Загружает оптимальную ступень при sigma_max = 10 из свипа."""
    if not SWEEP_CONFIG_JSON.exists():
        raise FileNotFoundError(f"Missing {SWEEP_CONFIG_JSON}")
    if not STEP_SUMMARY_CSV.exists():
        raise FileNotFoundError(f"Missing {STEP_SUMMARY_CSV}")

    with SWEEP_CONFIG_JSON.open("r", encoding="utf-8") as stream:
        sweep_config = json.load(stream)

    expected_configuration = {
        "gamma": GAMMA,
        "mu": MU,
        "N": N,
        "CFL": CFL,
        "xi_initial": XI_INITIAL,
        "xi_exit": XI_EXIT,
    }
    for name, expected_value in expected_configuration.items():
        actual_value = float(sweep_config[name])
        if not np.isclose(
            actual_value,
            float(expected_value),
            rtol=0.0,
            atol=1.0e-14,
        ):
            raise RuntimeError(
                f"Sweep parameter {name}={actual_value} differs from "
                f"Figure 7 value {expected_value}."
            )

    if sweep_config["kernel_sha256"] != current_kernel_hash:
        raise RuntimeError(
            "The step sweep used another functions_2.py kernel.\n"
            f"Expected SHA256: {sweep_config['kernel_sha256']}\n"
            f"Current  SHA256: {current_kernel_hash}"
        )
    if sweep_config.get("step_variable") != "xi_s":
        raise RuntimeError("The sweep did not optimize the expected xi_s variable.")
    if sweep_config.get("profile_normalization") != "analytic continuous integral":
        raise RuntimeError("Unexpected step-profile normalization in sweep config.")

    table = pd.read_csv(STEP_SUMMARY_CSV)
    required_columns = {
        "sigma_max",
        "xi_s",
        "sigma_low",
        "u_exit",
        "tau_exit",
        "steps",
        "status",
        "optimizer_success_any",
        "at_xi_s_lower_bound",
        "at_xi_s_upper_bound",
    }
    missing_columns = required_columns.difference(table.columns)
    if missing_columns:
        raise ValueError(
            f"Missing columns in step_summary.csv: {sorted(missing_columns)}"
        )

    selected = table[
        np.isclose(
            table["sigma_max"].to_numpy(dtype=float),
            STEP_SIGMA_MAX,
            rtol=0.0,
            atol=1.0e-12,
        )
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one step result at sigma_max={STEP_SIGMA_MAX:g}, "
            f"found {len(selected)}."
        )

    row = selected.iloc[0]
    if str(row["status"]).strip().lower() != "ok":
        raise RuntimeError(f"Step optimization status is {row['status']!r}.")
    if not _csv_boolean(row["optimizer_success_any"]):
        raise RuntimeError("The step optimizer did not report success.")
    if _csv_boolean(row["at_xi_s_lower_bound"]) or _csv_boolean(
        row["at_xi_s_upper_bound"]
    ):
        raise RuntimeError("The optimized step lies on a search boundary.")

    return {
        "xi_s": float(row["xi_s"]),
        "sigma_low": float(row["sigma_low"]),
        "u_exit": float(row["u_exit"]),
        "tau_exit": float(row["tau_exit"]),
        "steps": int(row["steps"]),
        "source": str(STEP_SUMMARY_CSV),
    }


def make_step_profile(xi_s, n_cells=N):
    """Точные средние по ячейкам нормированного ступенчатого профиля."""
    if not (0.0 < xi_s < 1.0 / STEP_SIGMA_MAX):
        raise ValueError(
            "Координата перехода ступени должна быть меньше "
            "1 / STEP_SIGMA_MAX, иначе нижняя полка станет "
            "неположительной."
        )

    sigma_min = (
        1.0 - STEP_SIGMA_MAX * xi_s
    ) / (1.0 - xi_s)

    faces = np.linspace(0.0, 1.0, n_cells + 1)
    dx = 1.0 / n_cells
    high_fraction = np.clip(
        (xi_s - faces[:-1]) / dx,
        0.0,
        1.0,
    )
    sigma = (
        high_fraction * STEP_SIGMA_MAX
        + (1.0 - high_fraction) * sigma_min
    )

    if not np.isclose(np.mean(sigma), 1.0, rtol=0.0, atol=2.0e-13):
        raise RuntimeError("Step profile is not normalized")
    if np.max(sigma) > STEP_SIGMA_MAX + 2.0e-13:
        raise RuntimeError("Step profile violates the pressure limit")

    return sigma, float(sigma_min)


def make_conservative_state(sigma):
    sigma = np.asarray(sigma, dtype=float)
    return prim_to_cons(
        MU * sigma,
        np.zeros_like(sigma),
        sigma,
        GAMMA,
    )


# ---------------------------------------------------------------------------
# 4. Direct calculation with exact exit interpolation
# ---------------------------------------------------------------------------
def run_profile(sigma, profile_name):
    q = make_conservative_state(sigma)
    xi_p = XI_INITIAL
    u_p = 0.0
    tau = 0.0
    steps = 0

    history = {
        "tau": [tau],
        "xi_p": [xi_p],
        "u_p": [u_p],
    }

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
            raise RuntimeError(f"Nonphysical state for profile: {profile_name}")

        dx = xi_p / N
        sound_speed = np.sqrt(GAMMA * pressure / rho)
        denominator = float(
            np.max(np.abs(u_gas) + sound_speed + abs(u_p))
        )
        dt = min(CFL * dx / denominator, T_END_MAX - tau)

        q_new, xi_new, u_new, _ = step_moving_mesh_pc(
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
            if not np.all(np.isfinite(q_exit)) or xi_exact != XI_EXIT:
                raise RuntimeError(f"Invalid exit state for {profile_name}")
            history["tau"].append(float(tau_exit))
            history["xi_p"].append(float(xi_exact))
            history["u_p"].append(float(u_exit))
            return {
                "name": profile_name,
                "status": "reached_exit",
                "history": history,
                "u_exit": float(u_exit),
                "tau_exit": float(tau_exit),
                "steps": steps,
                "theta_exit": float(theta_exit),
            }

        q = q_new
        xi_p = float(xi_new)
        u_p = float(u_new)
        tau = float(tau_new)
        history["tau"].append(tau)
        history["xi_p"].append(xi_p)
        history["u_p"].append(u_p)

        if steps >= MAX_STEPS:
            raise RuntimeError(f"Step limit reached for {profile_name}")

    raise RuntimeError(
        f"Profile {profile_name} did not reach xi={XI_EXIT} "
        f"before tau={T_END_MAX}"
    )


# ---------------------------------------------------------------------------
# 5. Figure and output table
# ---------------------------------------------------------------------------
def main():
    if not hasattr(kernel, "interpolate_state_at_position"):
        raise ImportError(
            "The local functions_2.py has no interpolate_state_at_position(). "
            "Use the updated kernel from the final Test 1."
        )

    xi_centers, sigma_spline, search_summary, kernel_hash = (
        load_spline_profile()
    )
    optimized_step = load_optimized_step(kernel_hash)
    step_xi_s = optimized_step["xi_s"]
    sigma_step, sigma_step_min = make_step_profile(step_xi_s, N)
    if not np.isclose(
        sigma_step_min,
        optimized_step["sigma_low"],
        rtol=0.0,
        atol=2.0e-12,
    ):
        raise RuntimeError(
            "Reconstructed step sigma_min does not match step_summary.csv."
        )
    sigma_uniform = np.ones(N, dtype=float)

    result_uniform = run_profile(sigma_uniform, "uniform")
    result_step = run_profile(sigma_step, "step")
    result_spline = run_profile(sigma_spline, "spline20")

    # Контрольный пересчёт ступени должен воспроизводить результат свипа.
    if not np.isclose(
        result_step["u_exit"],
        optimized_step["u_exit"],
        rtol=1.0e-12,
        atol=1.0e-12,
    ):
        raise RuntimeError(
            "Step visualization run does not reproduce the final sweep: "
            f"expected {optimized_step['u_exit']:.17g}, "
            f"got {result_step['u_exit']:.17g}"
        )

    # Recalculation of the saved best profile must reproduce the search result.
    expected_u = float(search_summary["result"]["best_u_exit_verified"])
    if not np.isclose(
        result_spline["u_exit"], expected_u, rtol=1.0e-12, atol=1.0e-12
    ):
        raise RuntimeError(
            "Spline visualization run does not reproduce CMA-ES: "
            f"expected {expected_u:.17g}, got {result_spline['u_exit']:.17g}"
        )

    u0 = result_uniform["u_exit"]
    rows = [
        {
            "profile": "uniform",
            "u_p": result_uniform["u_exit"],
            "tau_exit": result_uniform["tau_exit"],
            "steps": result_uniform["steps"],
            "u_over_u0": 1.0,
            "sigma_min": float(np.min(sigma_uniform)),
            "sigma_max": float(np.max(sigma_uniform)),
            "sigma_mean": float(np.mean(sigma_uniform)),
            "xi_s": np.nan,
            "kernel_sha256": kernel_hash,
        },
        {
            "profile": "step",
            "u_p": result_step["u_exit"],
            "tau_exit": result_step["tau_exit"],
            "steps": result_step["steps"],
            "u_over_u0": result_step["u_exit"] / u0,
            "sigma_min": sigma_step_min,
            "sigma_max": float(np.max(sigma_step)),
            "sigma_mean": float(np.mean(sigma_step)),
            "xi_s": step_xi_s,
            "optimization_source": optimized_step["source"],
            "sweep_u_exit": optimized_step["u_exit"],
            "sweep_tau_exit": optimized_step["tau_exit"],
            "sweep_steps": optimized_step["steps"],
            "kernel_sha256": kernel_hash,
        },
        {
            "profile": "spline20",
            "u_p": result_spline["u_exit"],
            "tau_exit": result_spline["tau_exit"],
            "steps": result_spline["steps"],
            "u_over_u0": result_spline["u_exit"] / u0,
            "sigma_min": float(np.min(sigma_spline)),
            "sigma_max": float(np.max(sigma_spline)),
            "sigma_mean": float(np.mean(sigma_spline)),
            "xi_s": np.nan,
            "kernel_sha256": kernel_hash,
        },
    ]
    values_csv = OUT_DIR / "figure7_values.csv"
    pd.DataFrame(rows).to_csv(values_csv, index=False)

    print("=" * 94)
    print(
        f"{'Профиль':<24} {'u_p при xi=4':>14} {'tau выхода':>14} "
        f"{'u/u0':>12} {'sigma min':>14} {'sigma max':>14}"
    )
    print("-" * 94)
    names = {
        "uniform": "Равномерный",
        "step": "Ступень",
        "spline20": "Сплайн, 20 узлов",
    }
    for row in rows:
        print(
            f"{names[row['profile']]:<24} "
            f"{decimal_comma(row['u_p'], 8):>14} "
            f"{decimal_comma(row['tau_exit'], 8):>14} "
            f"{decimal_comma(row['u_over_u0'], 6):>12} "
            f"{decimal_comma(row['sigma_min'], 8):>14} "
            f"{decimal_comma(row['sigma_max'], 8):>14}"
        )
    print("-" * 94)
    print(
        "Параметры ступени: "
        f"sigma_max={decimal_comma(STEP_SIGMA_MAX, 2)}, "
        f"xi_s={decimal_comma(step_xi_s, 8)}, "
        f"sigma_min={decimal_comma(sigma_step_min, 8)}"
    )
    print(f"Параметры ступени загружены из: {optimized_step['source']}")
    print(f"SHA-256 ядра: {kernel_hash}")
    print("=" * 94)

    fig, (ax_profile, ax_velocity) = plt.subplots(
        1, 2, figsize=(15.5, 6.0)
    )

    # Panel (a): initial pressure profiles.
    ax_profile.plot(
        xi_centers,
        sigma_spline,
        color="C3",
        lw=2.1,
        label=(
            "Сплайн, 20 узлов "
            f"($u_p={decimal_math(result_spline['u_exit'], 4)}$)"
        ),
    )
    ax_profile.plot(
        xi_centers,
        sigma_step,
        color="C0",
        ls="--",
        lw=2.0,
        label=(
            "Ступень: "
            r"$\sigma_{\max}=10$, "
            rf"$\xi_s={decimal_math(step_xi_s, 4)}$ "
            f"($u_p={decimal_math(result_step['u_exit'], 4)}$)"
        ),
    )
    ax_profile.plot(
        xi_centers,
        sigma_uniform,
        color="C2",
        ls=":",
        lw=2.2,
        label=(
            "Равномерный профиль "
            f"($u_p={decimal_math(result_uniform['u_exit'], 4)}$)"
        ),
    )
    ax_profile.set_xlim(0.0, 1.0)
    ax_profile.set_ylim(bottom=0.0)
    ax_profile.set_xlabel(r"$\xi$")
    ax_profile.set_ylabel(r"$\sigma$")
    ax_profile.set_title("а) Начальные профили давления")
    ax_profile.grid(True, ls=":", alpha=0.75)
    ax_profile.legend(loc="upper right", fontsize=11.0)
    apply_decimal_comma(ax_profile)

    # Panel (b): piston velocities and a synchronized relative scale.
    ax_relative = ax_velocity.twinx()
    curves = (
        (result_spline, "C3", "-", "Сплайн, 20 узлов"),
        (result_step, "C0", "--", "Ступень"),
        (result_uniform, "C2", ":", "Равномерный профиль"),
    )
    for result, color, line_style, label in curves:
        history = result["history"]
        ratio = result["u_exit"] / u0
        ax_velocity.plot(
            history["tau"],
            history["u_p"],
            color=color,
            ls=line_style,
            lw=2.1,
            label=(
                f"{label}: $u_p={decimal_math(result['u_exit'], 4)}$; "
                f"$u_p/u_0={decimal_math(ratio, 4)}$"
            ),
        )

    u_max_plot = max(row["u_p"] for row in rows) * 1.12
    ax_velocity.set_ylim(0.0, u_max_plot)
    ax_relative.set_ylim(0.0, u_max_plot / u0)
    ax_velocity.set_xlim(left=0.0)
    ax_velocity.set_xlabel(r"$\tau$")
    ax_velocity.set_ylabel(r"$u_p$")
    ax_relative.set_ylabel(r"$u_p/u_0$")
    ax_velocity.set_title(
        "б) Скорость поршня "
        f"($u_0={decimal_math(u0, 4)}$)"
    )
    ax_velocity.grid(True, ls=":", alpha=0.75)
    ax_velocity.legend(loc="lower right", fontsize=11.0)
    apply_decimal_comma(ax_velocity)
    ax_relative.yaxis.set_major_formatter(COMMA_FORMATTER)

    fig.tight_layout()
    out_svg = OUT_DIR / "figure7_spline_step_uniform.svg"
    out_png = OUT_DIR / "figure7_spline_step_uniform.png"
    fig.savefig(out_svg, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Сохранено: {out_svg}")
    print(f"Сохранено: {out_png}")
    print(f"Сохранено: {values_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
