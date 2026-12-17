"""Построение эмпирических зависимостей xi_c(sigma_max) и delta(sigma_max).

Скрипт использует итоговую таблицу дискретной оптимизации профилей th.
Аппроксимируемые зависимости:

    xi_c = a / sigma_max,                         3 <= sigma_max <= 15;
    delta = 0.002 + 0.039 / 4**(sigma_max - 3),   3 <= sigma_max <= 15.

Для обеих зависимостей сохраняются отдельные SVG-графики с линейными осями.
Аппроксимация delta описывает оптимум дискретной задачи при N = 500 и не
трактуется как сеточно-независимая физическая зависимость.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DELTA_FLOOR = 0.002
DELTA_AMPLITUDE = 0.039
DELTA_DECAY_BASE = 4.0
CELL_COUNT = 500


def fixed_comma_formatter(value: float, decimals: int) -> str:
    """Форматирует число с заданным числом знаков и десятичной запятой."""
    return f"{value:.{decimals}f}".replace(".", ",")


def approximation_metrics(
        values: np.ndarray,
        fitted: np.ndarray,
        parameter_count: int,
) -> dict[str, float]:
    """Возвращает показатели качества аппроксимации."""
    residuals = values - fitted
    relative_errors_percent = 100.0 * np.abs(residuals / values)
    sse = float(np.sum(residuals**2))
    sst = float(np.sum((values - np.mean(values)) ** 2))
    count = len(values)

    r_squared = 1.0 - sse / sst if sst > 0.0 else np.nan
    rmse = float(np.sqrt(sse / count))
    max_absolute_error = float(np.max(np.abs(residuals)))
    max_relative_error = float(np.max(relative_errors_percent))
    mean_relative_error = float(np.mean(relative_errors_percent))
    aic = float(count * np.log(sse / count) + 2 * parameter_count)

    if count > parameter_count + 1:
        aicc = float(
            aic
            + 2 * parameter_count * (parameter_count + 1)
            / (count - parameter_count - 1)
        )
    else:
        aicc = np.nan

    return {
        "r_squared": r_squared,
        "rmse": rmse,
        "max_absolute_error": max_absolute_error,
        "max_relative_error_percent": max_relative_error,
        "mean_relative_error_percent": mean_relative_error,
        "aic": aic,
        "aicc": aicc,
    }


def fit_xi_c(
        sigma_max: np.ndarray,
        xi_c: np.ndarray,
) -> dict[str, object]:
    """Аппроксимирует xi_c зависимостью a / sigma_max."""
    inverse_sigma = 1.0 / sigma_max
    coefficient = float(
        np.dot(inverse_sigma, xi_c)
        / np.dot(inverse_sigma, inverse_sigma)
    )
    fitted = coefficient / sigma_max

    return {
        "coefficient_a": coefficient,
        "fitted": fitted,
        "metrics": approximation_metrics(xi_c, fitted, 1),
    }


def delta_approximation(sigma_max: np.ndarray) -> np.ndarray:
    """Возвращает значения принятой простой аппроксимации delta."""
    return (
        DELTA_FLOOR
        + DELTA_AMPLITUDE / DELTA_DECAY_BASE ** (sigma_max - 3.0)
    )


def evaluate_delta_approximation(
        sigma_max: np.ndarray,
        delta: np.ndarray,
) -> dict[str, object]:
    """Оценивает качество принятой зависимости delta(sigma_max)."""
    fitted = delta_approximation(sigma_max)
    return {
        "delta_0": DELTA_FLOOR,
        "amplitude_A": DELTA_AMPLITUDE,
        "decay_base": DELTA_DECAY_BASE,
        "fitted": fitted,
        "metrics": approximation_metrics(delta, fitted, 3),
    }


def save_approximation_svg(
        sigma: np.ndarray,
        values: np.ndarray,
        dense_sigma: np.ndarray,
        dense_values: np.ndarray,
        output_path: Path,
        *,
        title: str,
        y_label_svg: str,
        formula_svg: str,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        y_tick_step: float,
        y_tick_decimals: int,
) -> None:
    """Строит линейный SVG-график в оформлении, принятом в РПЗ."""
    width, height = 1200, 720
    left, right, top, bottom = 120, 45, 70, 105
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_coordinate(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def y_coordinate(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_height

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        (
            '<style>text{font-family:"Times New Roman",serif;fill:#111}'
            '.tick{font-size:22px}.label{font-size:28px}'
            '.title{font-size:32px}.legend{font-size:22px}</style>'
        ),
    ]

    y_tick_count = int(round((y_max - y_min) / y_tick_step))
    for index in range(y_tick_count + 1):
        tick = y_min + index * y_tick_step
        tick_y = y_coordinate(tick)
        label = fixed_comma_formatter(tick, y_tick_decimals)
        parts.append(
            f'<line x1="{left}" y1="{tick_y}" x2="{width-right}" '
            f'y2="{tick_y}" stroke="#b8b8b8" stroke-width="1" '
            'stroke-dasharray="2 5"/>'
        )
        parts.append(
            f'<text class="tick" x="{left-15}" y="{tick_y+7}" '
            f'text-anchor="end">{label}</text>'
        )

    for tick in range(int(x_min), int(x_max) + 1):
        tick_x = x_coordinate(float(tick))
        parts.append(
            f'<line x1="{tick_x}" y1="{top}" x2="{tick_x}" '
            f'y2="{height-bottom}" stroke="#c7c7c7" stroke-width="1" '
            'stroke-dasharray="2 5"/>'
        )
        parts.append(
            f'<text class="tick" x="{tick_x}" y="{height-bottom+38}" '
            f'text-anchor="middle">{tick}</text>'
        )

    parts.append(
        f'<rect x="{left}" y="{top}" width="{plot_width}" '
        f'height="{plot_height}" fill="none" stroke="#111" '
        'stroke-width="2"/>'
    )

    data_path = " ".join(
        f'{"L" if index else "M"} {x_coordinate(x_value):.2f} '
        f'{y_coordinate(y_value):.2f}'
        for index, (x_value, y_value) in enumerate(zip(sigma, values))
    )
    parts.append(
        f'<path d="{data_path}" fill="none" stroke="#d95f02" '
        'stroke-width="3"/>'
    )
    for x_value, y_value in zip(sigma, values):
        parts.append(
            f'<circle cx="{x_coordinate(x_value)}" '
            f'cy="{y_coordinate(y_value)}" r="6" fill="#d95f02" '
            'stroke="white" stroke-width="1.5"/>'
        )

    fit_path = " ".join(
        f'{"L" if index else "M"} {x_coordinate(x_value):.2f} '
        f'{y_coordinate(y_value):.2f}'
        for index, (x_value, y_value) in enumerate(
            zip(dense_sigma, dense_values)
        )
    )
    parts.append(
        f'<path d="{fit_path}" fill="none" stroke="#1f1f1f" '
        'stroke-width="3" stroke-dasharray="11 8"/>'
    )

    parts.append(
        f'<text class="title" x="{width/2}" y="42" '
        f'text-anchor="middle">{title}</text>'
    )
    parts.append(
        f'<text class="label" x="{left+plot_width/2}" y="{height-25}" '
        'text-anchor="middle">σ<tspan baseline-shift="sub" '
        'font-size="20">max</tspan></text>'
    )
    parts.append(
        f'<text class="label" transform="translate(34 '
        f'{top+plot_height/2}) rotate(-90)" '
        f'text-anchor="middle">{y_label_svg}</text>'
    )

    legend_x, legend_y, legend_width, legend_height = 695, 95, 445, 100
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="{legend_width}" '
        f'height="{legend_height}" rx="4" fill="white" '
        'fill-opacity="0.92" stroke="#999"/>'
    )
    parts.append(
        f'<line x1="{legend_x+20}" y1="{legend_y+32}" '
        f'x2="{legend_x+90}" y2="{legend_y+32}" stroke="#d95f02" '
        f'stroke-width="3"/><circle cx="{legend_x+55}" '
        f'cy="{legend_y+32}" r="6" fill="#d95f02"/>'
    )
    parts.append(
        f'<text class="legend" x="{legend_x+105}" '
        f'y="{legend_y+39}">Результаты оптимизации</text>'
    )
    parts.append(
        f'<line x1="{legend_x+20}" y1="{legend_y+72}" '
        f'x2="{legend_x+90}" y2="{legend_y+72}" stroke="#1f1f1f" '
        'stroke-width="3" stroke-dasharray="11 8"/>'
    )
    parts.append(
        f'<text class="legend" x="{legend_x+105}" '
        f'y="{legend_y+79}">{formula_svg}</text>'
    )
    parts.append('</svg>')

    output_path.write_text("\n".join(parts), encoding="utf-8")


def save_plot_xi_c(
        table: pd.DataFrame,
        coefficient: float,
        output_path: Path,
) -> None:
    """Сохраняет линейный SVG-график аппроксимации xi_c."""
    used = table["sigma_max"].between(3.0, 15.0)
    sigma = table.loc[used, "sigma_max"].to_numpy(float)
    xi_c = table.loc[used, "th_xi_c"].to_numpy(float)
    dense_sigma = np.linspace(3.0, 15.0, 600)
    dense_xi_c = coefficient / dense_sigma
    coefficient_text = fixed_comma_formatter(coefficient, 6)

    save_approximation_svg(
        sigma,
        xi_c,
        dense_sigma,
        dense_xi_c,
        output_path,
        title=f"Аппроксимация координаты центра перехода при N = {CELL_COUNT}",
        y_label_svg=(
            'ξ<tspan baseline-shift="sub" font-size="20">c</tspan>'
        ),
        formula_svg=(
            f'ξ<tspan baseline-shift="sub" font-size="16">c</tspan> '
            f'= {coefficient_text} / σ'
            '<tspan baseline-shift="sub" font-size="16">max</tspan>'
        ),
        x_min=3.0,
        x_max=15.0,
        y_min=0.0,
        y_max=0.5,
        y_tick_step=0.05,
        y_tick_decimals=2,
    )


def save_plot_delta(
        table: pd.DataFrame,
        delta_fit: dict[str, object],
        output_path: Path,
) -> None:
    """Сохраняет линейный SVG-график аппроксимации delta."""
    used = table["sigma_max"].between(3.0, 15.0)
    sigma = table.loc[used, "sigma_max"].to_numpy(float)
    delta = table.loc[used, "th_delta"].to_numpy(float)
    dense_sigma = np.linspace(3.0, 15.0, 600)
    dense_delta = delta_approximation(dense_sigma)

    delta_0 = fixed_comma_formatter(float(delta_fit["delta_0"]), 3)
    amplitude = fixed_comma_formatter(float(delta_fit["amplitude_A"]), 3)
    decay_base = int(round(float(delta_fit["decay_base"])))

    save_approximation_svg(
        sigma,
        delta,
        dense_sigma,
        dense_delta,
        output_path,
        title=f"Аппроксимация ширины перехода при N = {CELL_COUNT}",
        y_label_svg="δ",
        formula_svg=(
            f'δ = {delta_0} + {amplitude} / {decay_base}'
            '<tspan baseline-shift="super" font-size="16">'
            'σ<tspan baseline-shift="sub" font-size="13">max</tspan>−3'
            '</tspan>'
        ),
        x_min=3.0,
        x_max=15.0,
        y_min=0.0,
        y_max=0.045,
        y_tick_step=0.005,
        y_tick_decimals=3,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("empirical_fit_input.csv"),
        help="Итоговая таблица свипа.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("empirical_fit_results"),
        help="Каталог результатов.",
    )
    arguments = parser.parse_args()

    table = pd.read_csv(arguments.csv)
    required_columns = {"sigma_max", "th_xi_c", "th_delta"}
    missing_columns = required_columns - set(table.columns)
    if missing_columns:
        raise ValueError(
            f"В таблице отсутствуют столбцы: {sorted(missing_columns)}"
        )

    table = table.sort_values("sigma_max").reset_index(drop=True)
    xi_selection = table["sigma_max"].between(3.0, 15.0)
    delta_selection = table["sigma_max"].between(3.0, 15.0)

    sigma_xi = table.loc[xi_selection, "sigma_max"].to_numpy(float)
    xi_c = table.loc[xi_selection, "th_xi_c"].to_numpy(float)
    sigma_delta = table.loc[delta_selection, "sigma_max"].to_numpy(float)
    delta = table.loc[delta_selection, "th_delta"].to_numpy(float)

    xi_fit = fit_xi_c(sigma_xi, xi_c)
    delta_fit = evaluate_delta_approximation(sigma_delta, delta)

    arguments.out_dir.mkdir(parents=True, exist_ok=True)

    result_table = table.copy()
    result_table["xi_c_fit"] = np.where(
        xi_selection,
        float(xi_fit["coefficient_a"]) / result_table["sigma_max"],
        np.nan,
    )
    result_table["xi_c_residual"] = (
        result_table["th_xi_c"] - result_table["xi_c_fit"]
    )
    result_table["xi_c_relative_error_percent"] = (
        100.0
        * np.abs(result_table["xi_c_residual"] / result_table["th_xi_c"])
    )

    delta_0 = float(delta_fit["delta_0"])
    amplitude = float(delta_fit["amplitude_A"])
    decay_base = float(delta_fit["decay_base"])
    result_table["delta_fit"] = np.where(
        delta_selection,
        delta_approximation(result_table["sigma_max"].to_numpy(float)),
        np.nan,
    )
    result_table["delta_residual"] = (
        result_table["th_delta"] - result_table["delta_fit"]
    )
    result_table["delta_relative_error_percent"] = (
        100.0
        * np.abs(result_table["delta_residual"] / result_table["th_delta"])
    )
    result_table.to_csv(
        arguments.out_dir / "empirical_fit_table.csv",
        sep=";",
        decimal=",",
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "source": str(arguments.csv),
        "discrete_problem": {
            "cell_count": CELL_COUNT,
            "warning": (
                "delta описывает оптимум дискретной задачи и не является "
                "сеточно-независимой физической шириной перехода"
            ),
        },
        "xi_c": {
            "range": [3.0, 15.0],
            "formula": "xi_c = a / sigma_max",
            "fit_method": "ordinary least squares without an intercept",
            "coefficient_a": float(xi_fit["coefficient_a"]),
            **xi_fit["metrics"],
        },
        "delta": {
            "range": [3.0, 15.0],
            "formula": (
                "delta = delta_0 + "
                "A / decay_base ** (sigma_max - 3)"
            ),
            "delta_0": delta_0,
            "amplitude_A": amplitude,
            "decay_base": decay_base,
            **delta_fit["metrics"],
        },
    }
    with open(
        arguments.out_dir / "empirical_fit_parameters.json",
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(report, output_file, ensure_ascii=False, indent=2)

    save_plot_xi_c(
        table,
        float(xi_fit["coefficient_a"]),
        arguments.out_dir / "xi_c_empirical_fit_linear.svg",
    )
    save_plot_delta(
        table,
        delta_fit,
        arguments.out_dir / "delta_empirical_fit_linear.svg",
    )

    print("\nЭмпирические зависимости")
    print("=" * 72)
    print(
        f"xi_c = {xi_fit['coefficient_a']:.12g} / sigma_max, "
        "3 <= sigma_max <= 15"
    )
    print(
        f"R^2 = {xi_fit['metrics']['r_squared']:.8f}; "
        f"RMSE = {xi_fit['metrics']['rmse']:.8e}; "
        f"max relative error = "
        f"{xi_fit['metrics']['max_relative_error_percent']:.6f} %; "
        f"mean relative error = "
        f"{xi_fit['metrics']['mean_relative_error_percent']:.6f} %"
    )
    print()
    print(
        f"delta = {delta_0:.12g} + {amplitude:.12g} / "
        f"{decay_base:.12g} ** (sigma_max - 3), "
        "3 <= sigma_max <= 15"
    )
    print(
        f"R^2 = {delta_fit['metrics']['r_squared']:.8f}; "
        f"RMSE = {delta_fit['metrics']['rmse']:.8e}; "
        f"max relative error = "
        f"{delta_fit['metrics']['max_relative_error_percent']:.6f} %; "
        f"mean relative error = "
        f"{delta_fit['metrics']['mean_relative_error_percent']:.6f} %"
    )
    print()
    print(
        f"Сохранены SVG-графики с линейными осями для N = {CELL_COUNT}."
    )


if __name__ == "__main__":
    main()
