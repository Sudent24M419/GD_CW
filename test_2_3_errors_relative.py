import numpy as np
import pickle
import matplotlib.pyplot as plt
from functions_2 import (prim_to_cons, cons_to_prim, run_simulation_kinematic, load_style)
from matplotlib.ticker import FuncFormatter

load_style('sciart.mplstyle')

# ==========================================
# Количественное сравнение расчетной и эталонной кривых
# ==========================================
def calculate_errors(z_calc, f_calc, z_ref, f_ref):
    """L_inf, нормированные L1 и L2 и максимум |эталона| на общем интервале.

    Кривые интерполируются линейно между узлами.
    Повторяющиеся координаты допускаются для представления скачков:
    первое значение задает левый предел, последнее — правый.
    """
    def prepare(z, f):
        z = np.asarray(z, dtype=float).ravel()
        f = np.asarray(f, dtype=float).ravel()
        if z.size != f.size or z.size < 2:
            raise ValueError("Несогласованные размеры массивов сравнения.")
        if not (np.all(np.isfinite(z)) and np.all(np.isfinite(f))):
            raise ValueError("В данных сравнения присутствуют NaN или Inf.")
        order = np.argsort(z, kind='stable')
        z, f = z[order], f[order]
        nodes, first, counts = np.unique(z, return_index=True,
                                         return_counts=True)
        if nodes.size < 2:
            raise ValueError("Необходимы как минимум две разные координаты.")
        return nodes, f[first], f[first + counts - 1]

    zc, fc_left, fc_right = prepare(z_calc, f_calc)
    zr, fr_left, fr_right = prepare(z_ref, f_ref)

    a = max(zc[0], zr[0])
    b = min(zc[-1], zr[-1])
    if b <= a:
        raise ValueError("Нет общего интервала ненулевой длины.")

    # Объединение узлов двух кривых внутри общего интервала.
    z = np.unique(np.concatenate((
        [a, b], zc[(zc > a) & (zc < b)], zr[(zr > a) & (zr < b)]
    )))
    h = np.diff(z)

    def interval_values(nodes, left, right):
        # На каждом интервале используем его правый и левый пределы.
        k = np.searchsorted(nodes, z[:-1], side='right') - 1
        slope = (left[k + 1] - right[k]) / (nodes[k + 1] - nodes[k])
        f0 = right[k] + slope * (z[:-1] - nodes[k])
        f1 = right[k] + slope * (z[1:] - nodes[k])
        return f0, f1

    c0, c1 = interval_values(zc, fc_left, fc_right)
    r0, r1 = interval_values(zr, fr_left, fr_right)
    e0, e1 = c0 - r0, c1 - r1
    abs0, abs1 = np.abs(e0), np.abs(e1)

    # Максимум модуля линейной функции достигается на концах интервала.
    errors = np.concatenate((abs0, abs1))
    locations = np.concatenate((z[:-1], z[1:]))
    imax = np.argmax(errors)
    error_max = errors[imax]
    z_max = locations[imax]

    # Точный интеграл |e| для кусочно-линейной разности.
    # Если разность меняет знак, разбиваем трапецию в точке e=0.
    int_abs = 0.5 * h * (abs0 + abs1)
    crossing = ((e0 < 0) & (e1 > 0)) | ((e0 > 0) & (e1 < 0))
    A, B = abs0[crossing], abs1[crossing]
    int_abs[crossing] = 0.5 * h[crossing] * (A*A + B*B) / (A+B)
    error_mean = np.sum(int_abs) / (b - a)

    # Точный интеграл квадрата линейной разности на каждом интервале.
    int_sq = h * (e0*e0 + e0*e1 + e1*e1) / 3.0
    error_rms = np.sqrt(np.sum(int_sq) / (b - a))

    # Масштаб для относительных погрешностей: максимум модуля
    # эталонной кривой на том же интервале сравнения.
    ref_max = max(np.max(np.abs(r0)), np.max(np.abs(r1)))

    return error_max, error_mean, error_rms, z_max, a, b, ref_max


def print_errors(name, z_calc, f_calc, z_ref, f_ref, unit, z_unit):
    """Вывод трех абсолютных и относительных погрешностей (в %)."""
    print(f"\n{name}")
    try:
        emax, e1, e2, zmax, a, b, ref_max = calculate_errors(
            z_calc, f_calc, z_ref, f_ref
        )
    except ValueError as exc:
        print(f"  Погрешности не рассчитаны: {exc}")
        return
    print(f"  Интервал сравнения: [{a:.8g}; {b:.8g}] {z_unit}")
    print(f"  Максимальное абсолютное отклонение: {emax:.6g} {unit}")
    print(f"  Положение максимума: {zmax:.8g} {z_unit}")
    print(f"  Среднее интегральное отклонение: {e1:.6g} {unit}")
    print(f"  Среднеквадратичное отклонение: {e2:.6g} {unit}")

    print(f"  Максимум модуля эталонной величины: {ref_max:.6g} {unit}")
    if ref_max == 0.0:
        print("  Относительные погрешности не определены: максимум |эталона| равен нулю.")
    else:
        print(f"  Относительное максимальное отклонение: {100.0 * (emax / ref_max):.6g} %")
        print(f"  Относительное среднее интегральное отклонение: {100.0 * (e1 / ref_max):.6g} %")
        print(f"  Относительное среднеквадратичное отклонение: {100.0 * (e2 / ref_max):.6g} %")



# ==========================================
# 1. Физические параметры из методички
# ==========================================
d      = 0.03
x0     = 0.5
p0     = 5e6
T0     = 300.0
m      = 0.1
gamma  = 1.4
CFL    = 0.5
N      = 300

R_air  = 287.05
S      = np.pi * d**2 / 4.0
W0     = S * x0
rho0   = p0 / (R_air * T0)
mu     = (rho0 * W0) / m

v_scale = np.sqrt(p0 * W0 / m)
t_scale = x0 / v_scale

# Загрузка эталонных данных (решение при t = 0.0007 с)
with open('тестовые задачи.bin', 'rb') as f:
    res = pickle.load(f)

# ==========================================
# 2. Начальные условия (как в Тесте 1: однородный покой)
# ==========================================
dx0 = 1.0 / N
x_nd = (np.arange(N) + 0.5) * dx0
q0 = np.zeros((3, N))
for i in range(N):
    q0[:, i] = prim_to_cons(mu, 0.0, 1.0, gamma)

# ==========================================
# 3. Тест 2 (сжатие, v_p = -182 м/с)
# ==========================================
print("--- Запуск Теста 2 ---")
u_p_2 = -182.0 / v_scale
t_end_2 = 0.0007 / t_scale  # безразмерное время 0.7 мс

hist_2 = run_simulation_kinematic(q0.copy(), xi_p0=1.0, u_p=u_p_2, t_end_nd=t_end_2, gamma=gamma, N=N, CFL=CFL)

# Перевод результатов в размерный вид
q_2 = hist_2['q_list'][-1]
xi_p_2 = hist_2['xi_p'][-1]
x_end_2 = (np.arange(N) + 0.5) / N * xi_p_2 * x0
r_2, u_2, p_2 = cons_to_prim(q_2, gamma)

# ==========================================
# 4. Тест 3 (расширение, v_p = +213 м/с)
# ==========================================
print("--- Запуск Теста 3 ---")
u_p_3 = 213.0 / v_scale
t_end_3 = 0.0007 / t_scale

hist_3 = run_simulation_kinematic(q0.copy(), xi_p0=1.0, u_p=u_p_3, t_end_nd=t_end_3, gamma=gamma, N=N, CFL=CFL)

q_3 = hist_3['q_list'][-1]
xi_p_3 = hist_3['xi_p'][-1]
x_end_3 = (np.arange(N) + 0.5) / N * xi_p_3 * x0
r_3, u_3, p_3 = cons_to_prim(q_3, gamma)

# ==========================================
# 5. Построение графиков (сравнение с эталоном)
# ==========================================
# ==========================================
# Количественная оценка погрешностей тестов 2 и 3
# ==========================================
print("\n--- Погрешности теста 2 (сжатие) ---")
print_errors("Давление", x_end_2, p_2 * p0 / 1e6,
             res['x2'], np.asarray(res['p2']) / 1e6, "МПа", "м")
print_errors("Скорость газа", x_end_2, u_2 * v_scale,
             res['x2'], res['v2'], "м/с", "м")

print("\n--- Погрешности теста 3 (расширение) ---")
print_errors("Давление", x_end_3, p_3 * p0 / 1e6,
             res['x3'], np.asarray(res['p3']) / 1e6, "МПа", "м")
print_errors("Скорость газа", x_end_3, u_3 * v_scale,
             res['x3'], res['v3'], "м/с", "м")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# --- Тест 2: Давление ---
axes[0, 0].plot(res['x2'], res['p2'] / 1e6, 'k--', label='Эталон (0.7 мс)')
axes[0, 0].plot(x_end_2, p_2 * p0 / 1e6, 'r-', label='Расчет (0.7 мс)')
axes[0, 0].set_title('Тест 2: Давление (сжатие)')
axes[0, 0].set_xlabel('x, м'); axes[0, 0].set_ylabel('p, МПа')
axes[0, 0].legend()

# --- Тест 2: Скорость ---
axes[0, 1].plot(res['x2'], res['v2'], 'k--', label='Эталон (0.7 мс)')
axes[0, 1].plot(x_end_2, u_2 * v_scale, 'r-', label='Расчет (0.7 мс)')
axes[0, 1].set_title('Тест 2: Скорость (сжатие)')
axes[0, 1].set_xlabel('x, м'); axes[0, 1].set_ylabel('v, м/с')
axes[0, 1].legend()

# --- Тест 3: Давление ---
axes[1, 0].plot(res['x3'], res['p3'] / 1e6, 'k--', label='Эталон (0.7 мс)')
axes[1, 0].plot(x_end_3, p_3 * p0 / 1e6, 'b-', label='Расчет (0.7 мс)')
axes[1, 0].set_title('Тест 3: Давление (расширение)')
axes[1, 0].set_xlabel('x, м'); axes[1, 0].set_ylabel('p, МПа')
axes[1, 0].legend()

# --- Тест 3: Скорость ---
axes[1, 1].plot(res['x3'], res['v3'], 'k--', label='Эталон (0.7 мс)')
axes[1, 1].plot(x_end_3, u_3 * v_scale, 'b-', label='Расчет (0.7 мс)')
axes[1, 1].set_title('Тест 3: Скорость (расширение)')
axes[1, 1].set_xlabel('x, м'); axes[1, 1].set_ylabel('v, м/с')
axes[1, 1].legend()
# ==========================================
# Форматирование чисел с десятичной запятой
# ==========================================
def fmt_ru(value, pos=None):
    return f'{value:g}'.replace('.', ',')


for ax in fig.axes:
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_ru))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_ru))
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_text(text.get_text().replace('0.7', '0,7'))

plt.tight_layout()
plt.savefig('test2_3_corrected.png', dpi=300)
plt.show()
