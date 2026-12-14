"""Проверка энергетического баланса основного ядра MUSCL+minmod.

Используется тот же ``step_moving_mesh_pc``, что и в основных расчётах.
MUSCL применяется только на внутренних гранях, физические границы остаются
первого порядка. Уменьшение остатка проверяется серией по числу CFL.
"""

import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from functions_2 import (prim_to_cons, cons_to_prim, step_moving_mesh_pc,
                       compute_fluxes_muscl,
                       load_style)

load_style('sciart.mplstyle')

# Параметры
gamma, mu, xi_1, N, CFL = 1.4, 10.0, 0.02, 1200, 0.5
xi_m, t_end_max = 4.0, 15.0
E0 = 1.0 / (gamma - 1.0)


def make_spline_profile(N, xi_1, p_max_raw=100.0, p_min_raw=0.1, mu=10.0, gamma=1.4):
    xi_knots = np.array([0.0, xi_1 * 0.5, xi_1, (xi_1 + 1.0) * 0.5, 1.0])
    p_knots = np.array([p_max_raw, p_max_raw, p_min_raw, p_min_raw, p_min_raw])
    xi_knots = np.maximum.accumulate(xi_knots) + np.arange(5) * 1e-8
    interp = PchipInterpolator(xi_knots, p_knots, extrapolate=True)
    xi_c = (np.arange(N) + 0.5) / N
    p_raw = np.maximum(interp(xi_c), 1e-6)
    p = p_raw / np.mean(p_raw)
    r = mu * p
    q0 = np.zeros((3, N))
    for i in range(N):
        q0[:, i] = prim_to_cons(r[i], 0.0, p[i], gamma)
    return q0, p


def run_with_energy_log(q0_init, N, flux_fn, label, cfl_value=CFL):
    q = q0_init.copy()
    xi_p, u_p, tau = 1.0, 0.0, 0.0
    hist = {'tau': [], 'u_p': [], 'E_int': [], 'E_kin': [], 'E_pist': [], 'E_total': []}

    # Начальное состояние включается в историю явно.
    dx = xi_p / N
    E_int = np.sum(q[2] - 0.5 * q[1] ** 2 / q[0]) * dx
    E_kin = np.sum(0.5 * q[1] ** 2 / q[0]) * dx
    hist['tau'].append(tau)
    hist['u_p'].append(u_p)
    hist['E_int'].append(E_int)
    hist['E_kin'].append(E_kin)
    hist['E_pist'].append(0.0)
    hist['E_total'].append(E_int + E_kin)

    n_steps = 0
    while xi_p < xi_m - 1e-10 and tau < t_end_max:
        rho, u, p = cons_to_prim(q, gamma)
        dx = xi_p / N
        a = np.sqrt(gamma * p / rho)
        dt = cfl_value * dx / np.max(np.abs(u) + a + np.abs(u_p))
        dt = min(dt, t_end_max - tau)

        q, xi_p, u_p, sigma_p = step_moving_mesh_pc(
            q, xi_p, u_p, dt, gamma, N, flux_fn=flux_fn)
        tau += dt
        n_steps += 1

        dx_new = xi_p / N
        E_int = np.sum(q[2] - 0.5 * q[1] ** 2 / q[0]) * dx_new
        E_kin = np.sum(0.5 * q[1] ** 2 / q[0]) * dx_new
        E_pist = 0.5 * u_p ** 2
        E_total = E_int + E_kin + E_pist

        hist['tau'].append(tau)
        hist['u_p'].append(u_p)
        hist['E_int'].append(E_int)
        hist['E_kin'].append(E_kin)
        hist['E_pist'].append(E_pist)
        hist['E_total'].append(E_total)

    E_drift = (hist['E_total'][-1] - hist['E_total'][0]) / hist['E_total'][0]
    print(f"  [{label:<12}] u = {hist['u_p'][-1]:.4f}, "
          f"CFL = {cfl_value:.3f}, dE/E0 = {E_drift:+.6e}, "
          f"steps = {n_steps}, "
          f"tau = {hist['tau'][-1]:.3f}")
    return hist, E_drift, n_steps


# Запуск
print("=" * 60)
print(f"Проверка сохранения энергии: xi_1 = {xi_1}, N = {N}")
print(f"Теоретическое E0 = {E0}")
print("=" * 60)

q0, p_init = make_spline_profile(N, xi_1, mu=mu, gamma=gamma)

# Контроль нормировки
dx0 = 1.0 / N
E_int_0 = np.sum(q0[2] - 0.5 * q0[1] ** 2 / q0[0]) * dx0
print(f"\nE_int(0) = {E_int_0:.8f} (теория: {E0:.8f})")

print("\nЗапуск основного ядра MUSCL+minmod:")
hist_muscl, drift_muscl, steps_muscl = run_with_energy_log(
    q0, N, compute_fluxes_muscl, "MUSCL+minmod", CFL)

# Итог
dE_muscl = abs(hist_muscl['E_total'][-1] - E0) / E0

print(f"\nСводка:")
print(f"  MUSCL+minmod: dE/E0 = {dE_muscl:.2e}")

print("  Знак и величина остатка оцениваются вместе с серией по CFL ниже.")

# Проверка уменьшения энергетического остатка при уменьшении шага.
# Расчёт с CFL=0.5 повторно не запускается: используется hist_muscl.
sweep_rows = [{
    'CFL': CFL,
    'steps': steps_muscl,
    'u_final': hist_muscl['u_p'][-1],
    'tau_final': hist_muscl['tau'][-1],
    'signed_dE_over_E0': drift_muscl,
    'abs_dE_over_E0': abs(drift_muscl),
}]

for cfl_value in (0.25, 0.125):
    hist_sweep, drift_sweep, steps_sweep = run_with_energy_log(
        q0, N, compute_fluxes_muscl,
        f"MUSCL CFL={cfl_value:g}", cfl_value)
    sweep_rows.append({
        'CFL': cfl_value,
        'steps': steps_sweep,
        'u_final': hist_sweep['u_p'][-1],
        'tau_final': hist_sweep['tau'][-1],
        'signed_dE_over_E0': drift_sweep,
        'abs_dE_over_E0': abs(drift_sweep),
    })

sweep_rows.sort(key=lambda row: row['CFL'], reverse=True)
with open('energy_cfl_sweep.csv', 'w', newline='', encoding='utf-8-sig') as file:
    writer = csv.DictWriter(file, fieldnames=sweep_rows[0].keys(), delimiter=';')
    writer.writeheader()
    writer.writerows(sweep_rows)

print("\nСходимость энергетического остатка MUSCL:")
for row in sweep_rows:
    print(f"  CFL={row['CFL']:.3f}: dE/E0={row['signed_dE_over_E0']:+.6e}, "
          f"|dE|/E0={row['abs_dE_over_E0']:.6e}, steps={row['steps']}")

# Графики
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
ax.plot(hist_muscl['tau'], hist_muscl['E_total'], 'r-', label='MUSCL+minmod')
ax.axhline(E0, color='k', ls=':', label=f'$E_0$ = {E0}')
ax.set_xlabel(r'$\tau$');
ax.set_ylabel('$E_{total}$')
ax.set_title('Полная энергия')
ax.legend();
ax.grid(True, ls=':')

ax = axes[0, 1]
ax.plot(hist_muscl['tau'], [(e - E0) / E0 for e in hist_muscl['E_total']], 'r-', label='MUSCL+minmod')
ax.axhline(0, color='k', ls=':', lw=1)
ax.set_xlabel(r'$\tau$');
ax.set_ylabel(r'$\Delta E / E_0$')
ax.set_title('Отклонение энергии')
ax.legend();
ax.grid(True, ls=':')

ax = axes[1, 0]
ax.plot(hist_muscl['tau'], hist_muscl['u_p'], 'r-', label='MUSCL+minmod')
ax.set_xlabel(r'$\tau$');
ax.set_ylabel(r'$u_p$')
ax.set_title('Скорость поршня')
ax.legend();
ax.grid(True, ls=':')

ax = axes[1, 1]
ax.plot(hist_muscl['tau'], hist_muscl['E_int'], 'r-', label='$E_{int}$ (MUSCL)')
ax.plot(hist_muscl['tau'], hist_muscl['E_kin'], 'r--', label='$E_{kin}$ (MUSCL)')
ax.plot(hist_muscl['tau'], hist_muscl['E_pist'], 'r:', label='$E_{pist}$ (MUSCL)')
ax.set_xlabel(r'$\tau$');
ax.set_ylabel('Энергия')
ax.set_title('Распределение энергии по компонентам')
ax.legend(fontsize=8);
ax.grid(True, ls=':')

plt.tight_layout()
plt.savefig('energy_test_fixed.svg')
plt.close(fig)

fig_sweep, ax_sweep = plt.subplots(figsize=(7, 5))
cfl_plot = np.array([row['CFL'] for row in sweep_rows])
drift_plot = np.array([row['abs_dE_over_E0'] for row in sweep_rows])
ax_sweep.loglog(cfl_plot, drift_plot, 'o-', color='tab:red')
ax_sweep.set_xlabel('CFL')
ax_sweep.set_ylabel(r'$|\Delta E|/E_0$')
ax_sweep.set_title('Зависимость энергетического остатка от шага')
ax_sweep.grid(True, which='both', ls=':')
fig_sweep.tight_layout()
fig_sweep.savefig('energy_cfl_sweep.svg')
plt.close(fig_sweep)
