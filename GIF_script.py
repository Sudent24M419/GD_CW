"""
animate_waves.py — GIF-анимация эволюции профилей ρ(ξ) и p(ξ)
и x-t диаграмма давления для задачи с неоднородным заполнением
(μ = 10, ξ₁ = 0.1, σ₁ = 9.1, σ₂ = 0.1 — параметры статьи).

Газодинамический расчёт выполняется функциями из актуального
test_fig3_fig4_updated.py до достижения поршнем координаты ξ_p = 4.

Выходы:
  step_c_results/pressure_evolution.gif   — анимация (2 панели: ρ и p)
  step_c_results/xt_diagram.png           — x-t диаграмма давления
  step_c_results/waves_final_frame.png    — финальный кадр (для вставки)
"""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import test_fig3_fig4_updated as simulation
from functions_2 import load_style

load_style('sciart.mplstyle')

# ============================================================
#  Параметры
# ============================================================
GAMMA, MU, N, CFL = (
    simulation.GAMMA,
    simulation.MU,
    simulation.N,
    simulation.CFL,
)
XI_EXIT = simulation.XI_EXIT
XI_1, SIGMA_1, SIGMA_2 = (
    simulation.XI_1,
    simulation.SIGMA_1,
    simulation.SIGMA_2,
)
SAVE_DT = simulation.SNAPSHOT_DT
FPS = 15


# ============================================================
#  Начальное условие (ступенька, как в статье)
# ============================================================
def make_initial():
    _, q, _, _ = simulation.build_initial_states()
    return q


# ============================================================
#  Симуляция с записью кадров
# ============================================================
def run_with_history():
    q = make_initial()
    result = simulation.run_to_exit(
        q,
        'Неравномерный профиль для GIF',
        record_snapshots=True,
        snapshot_dt=SAVE_DT,
    )
    snapshot = result['snapshot']

    frames = []
    xt_t, xt_x, xt_p = [], [], []
    for i, tau in enumerate(snapshot['tau']):
        xi_p = snapshot['xi_p'][i]
        x = (np.arange(N) + 0.5) / N * xi_p
        frames.append({
            'tau': tau, 'xi_p': xi_p,
            'x': x.copy(),
            'rho': snapshot['rho'][i].copy(),
            'p': snapshot['pressure'][i].copy(),
        })
        xt_t.append(np.full(N, tau))
        xt_x.append(x.copy())
        xt_p.append(snapshot['pressure'][i].copy())

    print(
        f"Шагов: {result['steps']}, кадров: {len(frames)}, "
        f"τ_end = {result['tau_exit']:.3f}"
    )
    return frames, (np.array(xt_t), np.array(xt_x), np.array(xt_p))


# ============================================================
#  Анимация: обе кривые на одном графике (двойная ось Y)
# ============================================================
def make_gif(frames, filename='step_c_results/pressure_evolution.gif'):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax_rho = ax.twinx()      # правая ось — плотность

    # Кривые
    line_p, = ax.plot([], [], 'o', ms=2, color='C3', label=r'$p$')
    line_rho, = ax_rho.plot([], [], 'o', ms=1.5, color='C0',
                             alpha=0.7, label=r'$\rho$')

    # Левая ось — давление (линейная)
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 10.5)
    ax.set_xlabel(r'$\xi$')
    ax.set_ylabel(r'$p$ (давление)', color='C3')
    ax.tick_params(axis='y', labelcolor='C3')
    ax.grid(True, ls=':', alpha=0.5)

    # Правая ось — плотность (лог-шкала, т.к. меняется в ~100 раз)
    ax_rho.set_yscale('log')
    ax_rho.set_ylim(0.05, 150)
    ax_rho.set_ylabel(r'$\rho$ (плотность)', color='C0')
    ax_rho.tick_params(axis='y', labelcolor='C0')

    # Заголовок
    ax.set_title('Эволюция давления и плотности')

    # Текст-счётчик τ
    t_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                     fontsize=11, va='top',
                     bbox=dict(fc='w', ec='0.7', alpha=0.85))

    # Вертикальная линия — поршень
    piston = ax.axvline(1.0, color='k', lw=1.0, ls='--', alpha=0.5)

    # Легенда (обе кривые на одной панели)
    lines = [line_p, line_rho]
    labels = [r'$p$', r'$\rho$']
    ax.legend(lines, labels, loc='upper right', fontsize=10)

    def init():
        line_p.set_data([], [])
        line_rho.set_data([], [])
        t_text.set_text('')
        return line_p, line_rho, t_text, piston

    def update(i):
        f = frames[i]
        line_p.set_data(f['x'], f['p'])
        line_rho.set_data(f['x'], f['rho'])

        ax.set_xlim(0, f['xi_p'] * 1.05)
        ax_rho.set_xlim(0, f['xi_p'] * 1.05)
        piston.set_xdata([f['xi_p'], f['xi_p']])

        t_text.set_text(fr'$\tau$ = {f["tau"]:.2f}, '
                        fr'$\xi_p$ = {f["xi_p"]:.3f}')
        return line_p, line_rho, t_text, piston

    anim = animation.FuncAnimation(
        fig, update, frames=len(frames), init_func=init,
        interval=1000 // FPS, blit=False)

    plt.tight_layout()
    anim.save(filename, writer=animation.PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"Сохранено: {filename}")


# ============================================================
#  Финальный статический кадр (теперь тоже двойная ось Y)
# ============================================================
def make_final_frame(frames, filename='step_c_results/waves_final_frame.png'):
    f = frames[-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax_rho = ax.twinx()

    ax.plot(f['x'], f['p'], 'o', ms=3, color='C3', label=r'$p$')
    ax_rho.plot(f['x'], f['rho'], 'o', ms=2, color='C0',
                alpha=0.7, label=r'$\rho$')

    ax.set_xlim(0, f['xi_p'] * 1.05)
    ax.set_xlabel(r'$\xi$')
    ax.set_ylabel(r'$p$', color='C3')
    ax.tick_params(axis='y', labelcolor='C3')
    ax.grid(True, ls=':', alpha=0.5)

    ax_rho.set_yscale('log')
    ax_rho.set_ylim(0.05, 150)
    ax_rho.set_ylabel(r'$\rho$', color='C0')
    ax_rho.tick_params(axis='y', labelcolor='C0')

    ax.set_title(fr'Давление и плотность, $\tau$ = {f["tau"]:.2f}')

    # Позиция поршня
    ax.axvline(f['xi_p'], color='k', lw=1.0, ls='--', alpha=0.5)

    # Легенда
    lines = [ax.lines[0], ax_rho.lines[0]]
    labels = [r'$p$', r'$\rho$']
    ax.legend(lines, labels, loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close(fig)
    print(f"Сохранено: {filename}")


# ============================================================
#  Main
# ============================================================
if __name__ == '__main__':
    import os
    os.makedirs('step_c_results', exist_ok=True)

    print(f"Параметры: μ={MU}, ξ₁={XI_1}, σ₁={SIGMA_1}, σ₂={SIGMA_2}")
    print(f"Симуляция до ξ_p = {XI_EXIT}...")
    frames, xt_data = run_with_history()

    print("\nСоздание GIF...")
    make_gif(frames)

    print("\nСоздание финального кадра...")
    make_final_frame(frames)
