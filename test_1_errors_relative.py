import numpy as np
import pickle
import matplotlib.pyplot as plt
from functions_2 import (prim_to_cons, cons_to_prim, run_simulation_test1, load_style)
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
d      = 0.03       # диаметр канала, м
x0     = 0.5        # начальная длина ресивера, м
xm     = 2.0        # длина ствола (дульный срез), м
p0     = 5e6        # начальное давление, Па (5 МПа)
T0     = 300.0      # начальная температура, К
m      = 0.1        # масса снаряда, кг
gamma  = 1.4
CFL    = 0.5
N      = 300

# Константы газа (воздух)
R_air  = 287.05     # Дж/(кг*К)
S      = np.pi * d**2 / 4.0
W0     = S * x0
rho0   = p0 / (R_air * T0)
M_gas  = rho0 * W0
mu     = M_gas / m

# Безразмерные масштабы
v_scale = np.sqrt(p0 * W0 / m)
t_scale = x0 / v_scale

print(f"--- Параметры задачи ---")
print(f"Площадь S = {S:.6e} м², Объем W0 = {W0:.6e} м³")
print(f"Плотность rho0 = {rho0:.3f} кг/м³, Масса газа = {M_gas*1000:.2f} г")
print(f"Коэффициент mu = {mu:.4f}")
print(f"Масштаб скорости = {v_scale:.2f} м/с, времени = {t_scale:.6f} с")

# ==========================================
# 2. Начальные условия (безразмерные)
# ==========================================
dx0 = 1.0 / N
x = (np.arange(N) + 0.5) * dx0
q0 = np.zeros((3, N))
for i in range(N):
    q0[:, i] = prim_to_cons(mu, 0.0, 1.0, gamma) # r=mu, u=0, sigma=1

# ==========================================
# 3. Запуск симуляции
# ==========================================
xi_m = xm / x0  # Безразмерная координата дульного среза (2.0 / 0.5 = 4.0)
q, xi_p, u_p, tau_end, n_steps, hist = run_simulation_test1(
    q0, xi_p0=1.0, u_p0=0.0, xi_m=xi_m, gamma=gamma, N=N, CFL=CFL)

print(f"\nРасчет завершен за {n_steps} шагов.")
print(f"Время вылета (безразм): {tau_end:.4f}, (размерное): {tau_end * t_scale * 1000:.3f} мс")
print(f"Скорость вылета: {u_p * v_scale:.2f} м/с")

# ==========================================
# 4. Загрузка эталонных данных и построение графиков
# ==========================================



try:
    with open('тестовые задачи.bin', 'rb') as f:
        res = pickle.load(f)
    has_ref = True
except FileNotFoundError:
    print("\n[!] Файл 'тестовые задачи.bin' не найден. Строим только свои графики.")
    has_ref = False

# Перевод наших данных в СИ
t_dim = np.array(hist['tau']) * t_scale * 1000      # в миллисекунды
v_dim = np.array(hist['u_p']) * v_scale             # в м/с
p_dno_dim = np.array(hist['sigma_dno']) * p0 / 1e6  # в МПа
p_p_dim = np.array(hist['sigma_p']) * p0 / 1e6      # в МПа

# ==========================================
# Количественная оценка погрешностей теста 1
# ==========================================
if has_ref:
    print("\n--- Погрешности теста 1 ---")
    t_ref = np.asarray(res['t1']) * 1000  # мс
    print_errors("Скорость поршня", t_dim, v_dim,
                 t_ref, res['v1'], "м/с", "мс")
    print_errors("Давление на неподвижной стенке", t_dim, p_dno_dim,
                 t_ref, np.asarray(res['p1_dno']) / 1e6, "МПа", "мс")
    print_errors("Давление на поршне", t_dim, p_p_dim,
                 t_ref, np.asarray(res['p1_porsh']) / 1e6, "МПа", "мс")
else:
    print("\nПогрешности не рассчитаны: отсутствуют эталонные данные.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# График скорости
axes[0].plot(t_dim, v_dim, 'r-', linewidth=2, label='Расчет')
if has_ref:
    axes[0].plot(res['t1'] * 1000, res['v1'], 'k--', linewidth=1.5, label='Эталон (bin)')
axes[0].set_xlabel(r'$t$, мс')
axes[0].set_ylabel(r'Скорость снаряда, м/с')
axes[0].set_title('Скорость снаряда')
axes[0].legend()

# График давлений
axes[1].plot(t_dim, p_dno_dim, 'b-', linewidth=2, label='Расчет: дно ствола')
axes[1].plot(t_dim, p_p_dim, 'g-', linewidth=2, label='Расчет: дно поршня')
if has_ref:
    axes[1].plot(res['t1'] * 1000, res['p1_dno'] / 1e6, 'b--', linewidth=1.5, label='Эталон: дно')
    axes[1].plot(res['t1'] * 1000, res['p1_porsh'] / 1e6, 'g--', linewidth=1.5, label='Эталон: поршень')
axes[1].set_xlabel(r'$t$, мс')
axes[1].set_ylabel(r'Давление, МПа')
axes[1].set_title('Давление на дно ствола и поршень')
axes[1].legend()
# ==========================================
# Форматирование чисел с десятичной запятой
# ==========================================
def fmt_ru(value, pos=None):
    return f'{value:g}'.replace('.', ',')


for ax in fig.axes:
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_ru))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_ru))

plt.tight_layout()
plt.savefig('test1_comparison.svg')
if has_ref:
    t_ref = np.asarray(res['t1']) * 1000  # мс
    v_ref = np.asarray(res['v1'])         # м/с

    # Общий интервал определения решений
    t_min = max(np.min(t_dim), np.min(t_ref))
    t_max = min(np.max(t_dim), np.max(t_ref))

    # Контрольный момент — конец общего интервала
    t_control = t_max

    # При необходимости можно задать момент вручную:
    # t_control = 10.0  # мс

    if t_min <= t_control <= t_max:

        # Интерполяция скоростей в контрольный момент
        v_calc_control = np.interp(
            t_control, t_dim, v_dim
        )

        v_ref_control = np.interp(
            t_control, t_ref, v_ref
        )

        # Абсолютная погрешность
        abs_error = abs(v_calc_control - v_ref_control)

        # Относительная погрешность, %
        if abs(v_ref_control) > 1e-12:
            rel_error = (
                abs_error / abs(v_ref_control) * 100
            )
        else:
            rel_error = np.nan

        print("\n--- Скорость поршня в контрольный момент ---")
        print(f"Контрольный момент: {t_control:.8f} мс")
        print(f"Расчетная скорость: {v_calc_control:.8f} м/с")
        print(f"Эталонная скорость: {v_ref_control:.8f} м/с")
        print(f"Абсолютная погрешность: {abs_error:.8g} м/с")
        print(f"Относительная погрешность: {rel_error:.8g} %")

    else:
        print("\nКонтрольный момент вне интервала сравнения.")
plt.show()
