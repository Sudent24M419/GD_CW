"""
functions_2.py — газодинамическое ядро и вспомогательные функции.

Схема: HLLC приближённый решатель задачи Римана на подвижной сетке.
hllc_flux векторизован (принимает как скаляры, так и массивы).
"""

import numpy as np
from scipy.optimize import brentq


# ======================================================================
#  Взаимные преобразования переменных
# ======================================================================

def prim_to_cons(rho, u, p, gamma):
    """Примитивные (rho, u, p) -> консервативные (rho, rho*u, rho*E)."""
    e = p / ((gamma - 1.0) * rho)
    E = e + 0.5 * u * u
    return np.array([rho, rho * u, rho * E])


def cons_to_prim(q, gamma):
    """Консервативные -> примитивные. Работает и для массива (3, N)."""
    rho = q[0]
    u = q[1] / rho
    p = (gamma - 1.0) * (q[2] - 0.5 * rho * u * u)
    return rho, u, p


def sound_speed(rho, p, gamma):
    """Скорость звука."""
    return np.sqrt(gamma * p / rho)


# ======================================================================
#  HLLC-решатель (векторизованный)
# ======================================================================

def hllc_flux(rho_L, u_L, p_L, rho_R, u_R, p_R, gamma, w=0.0):
    """
    Векторизованный HLLC-решатель на подвижной сетке.

    Принимает либо скаляры (возвращает F shape (3,)),
    либо массивы длины n (возвращает F shape (3, n)).
    Параметр w может быть скаляром (broadcast) или массивом длины n.
    """
    rho_L_arr = np.asarray(rho_L, dtype=float)
    is_scalar = rho_L_arr.ndim == 0

    rho_L_a = np.atleast_1d(rho_L_arr)
    u_L_a   = np.atleast_1d(np.asarray(u_L, dtype=float))
    p_L_a   = np.atleast_1d(np.asarray(p_L, dtype=float))
    rho_R_a = np.atleast_1d(np.asarray(rho_R, dtype=float))
    u_R_a   = np.atleast_1d(np.asarray(u_R, dtype=float))
    p_R_a   = np.atleast_1d(np.asarray(p_R, dtype=float))
    w_a     = np.atleast_1d(np.asarray(w, dtype=float))

    n = rho_L_a.size
    if w_a.size == 1 and n > 1:
        w_a = np.full(n, w_a[0])
    elif w_a.size != n:
        raise ValueError(f"hllc_flux: w size {w_a.size} != n {n}")

    eps = 1e-12
    # определение скоростей распространения волн
    a_L = np.sqrt(gamma * p_L_a / rho_L_a)
    a_R = np.sqrt(gamma * p_R_a / rho_R_a)

    uL = u_L_a - w_a
    uR = u_R_a - w_a

    S_L = np.minimum(uL - a_L, uR - a_R)
    S_R = np.maximum(uL + a_L, uR + a_R)

    denom = rho_L_a * (S_L - uL) - rho_R_a * (S_R - uR)
    mask_degen = np.abs(denom) < eps
    denom_safe = np.where(mask_degen, 1.0, denom)

    # определение скорости волны контактного разрыва
    S_star = np.where(
        mask_degen,
        0.5 * (uL + uR),
        (p_R_a - p_L_a
         + rho_L_a * uL * (S_L - uL)
         - rho_R_a * uR * (S_R - uR)) / denom_safe,
    )

    e_L = p_L_a / ((gamma - 1.0) * rho_L_a)
    e_R = p_R_a / ((gamma - 1.0) * rho_R_a)
    # полные энергии
    E_L = e_L + 0.5 * u_L_a * u_L_a
    E_R = e_R + 0.5 * u_R_a * u_R_a

    q_L = np.stack([rho_L_a, rho_L_a * u_L_a, rho_L_a * E_L], axis=0)
    q_R = np.stack([rho_R_a, rho_R_a * u_R_a, rho_R_a * E_R], axis=0)

    F_L = np.stack([
        rho_L_a * uL,
        rho_L_a * u_L_a * uL + p_L_a,
        rho_L_a * E_L * uL + p_L_a * u_L_a,
    ], axis=0)
    F_R = np.stack([
        rho_R_a * uR,
        rho_R_a * u_R_a * uR + p_R_a,
        rho_R_a * E_R * uR + p_R_a * u_R_a,
    ], axis=0)

    S_star_lab = S_star + w_a
    fac_L = rho_L_a * (S_L - uL) / (S_L - S_star + eps)
    fac_R = rho_R_a * (S_R - uR) / (S_R - S_star + eps)

    # параметры справа и слева от контактного разрыва
    q_star_L = fac_L[None, :] * np.stack([
        np.ones_like(fac_L),
        S_star_lab,
        E_L + (S_star - uL) * (S_star_lab + p_L_a / (rho_L_a * (S_L - uL) + eps)),
    ], axis=0)

    q_star_R = fac_R[None, :] * np.stack([
        np.ones_like(fac_R),
        S_star_lab,
        E_R + (S_star - uR) * (S_star_lab + p_R_a / (rho_R_a * (S_R - uR) + eps)),
    ], axis=0)

    m1 = S_L >= 0.0
    m2 = (S_L < 0.0) & (S_star >= 0.0)
    m3 = (S_star < 0.0) & (S_R > 0.0)
    m4 = S_R <= 0.0

    F = F_L.copy()
    if np.any(m1):
        F[:, m1] = F_L[:, m1]
    if np.any(m2):
        F[:, m2] = F_L[:, m2] + S_L[m2][None, :] * (q_star_L[:, m2] - q_L[:, m2])
    if np.any(m3):
        F[:, m3] = F_R[:, m3] + S_R[m3][None, :] * (q_star_R[:, m3] - q_R[:, m3])
    if np.any(m4):
        F[:, m4] = F_R[:, m4]

    if is_scalar:
        return F[:, 0]
    return F


# ======================================================================
#  Потоки на всех гранях
# ======================================================================

def compute_fluxes(q, gamma, w_array=None):
    """HLLC-потоки на всех N+1 гранях (неподвижная сетка)."""
    N = q.shape[1]
    if w_array is None:
        w_array = np.zeros(N + 1)
    F = np.zeros((3, N + 1))
    for i in range(N + 1):
        if i == 0:
            iL, iR = 0, 0
        elif i == N:
            iL, iR = N - 1, N - 1
        else:
            iL, iR = i - 1, i
        rho_L, u_L, p_L = cons_to_prim(q[:, iL], gamma)
        rho_R, u_R, p_R = cons_to_prim(q[:, iR], gamma)
        F[:, i] = hllc_flux(rho_L, u_L, p_L, rho_R, u_R, p_R, gamma, w_array[i])
    return F


def step_forward_euler(q, dx, dt, gamma, w_array=None):
    F = compute_fluxes(q, gamma, w_array)
    return q - (dt / dx) * (F[:, 1:] - F[:, :-1])


# ======================================================================
#  Ограничитель, MUSCL, вспомогательные потоки
# ======================================================================

def minmod(a, b):
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))


def compute_fluxes_muscl(q, gamma, u_p, N):
    """
    MUSCL + minmod на внутренних гранях (ВЕКТОРИЗОВАНО).
    Границы — 1-й порядок, ghost cells симметричны.
    """
    F = np.zeros((3, N + 1))
    r, u, p = cons_to_prim(q, gamma)

    # Границы
    F[:, 0] = hllc_flux(r[0], -u[0], p[0], r[0], u[0], p[0], gamma, 0.0)
    F[:, N] = hllc_flux(r[-1], u[-1], p[-1],
                        r[-1], 2.0 * u_p - u[-1], p[-1], gamma, u_p)

    # Ghost cells
    r_ext = np.zeros(N + 2)
    u_ext = np.zeros(N + 2)
    p_ext = np.zeros(N + 2)
    r_ext[1:N+1] = r
    u_ext[1:N+1] = u
    p_ext[1:N+1] = p
    r_ext[0], u_ext[0], p_ext[0] = r[0], -u[0], p[0]
    r_ext[N+1], u_ext[N+1], p_ext[N+1] = r[-1], 2.0 * u_p - u[-1], p[-1]

    dr = minmod(r_ext[1:N+1] - r_ext[0:N], r_ext[2:N+2] - r_ext[1:N+1])
    du = minmod(u_ext[1:N+1] - u_ext[0:N], u_ext[2:N+2] - u_ext[1:N+1])
    dp = minmod(p_ext[1:N+1] - p_ext[0:N], p_ext[2:N+2] - p_ext[1:N+1])

    dr_ext = np.zeros(N + 2); dr_ext[1:N+1] = dr
    du_ext = np.zeros(N + 2); du_ext[1:N+1] = du
    dp_ext = np.zeros(N + 2); dp_ext[1:N+1] = dp

    # Векторизованные внутренние грани k = 1..N-1
    k_arr = np.arange(1, N)
    rL = r_ext[1:N]   + 0.5 * dr_ext[1:N]
    uL = u_ext[1:N]   + 0.5 * du_ext[1:N]
    pL = p_ext[1:N]   + 0.5 * dp_ext[1:N]
    rR = r_ext[2:N+1] - 0.5 * dr_ext[2:N+1]
    uR = u_ext[2:N+1] - 0.5 * du_ext[2:N+1]
    pR = p_ext[2:N+1] - 0.5 * dp_ext[2:N+1]

    rL = np.maximum(rL, 1e-10); pL = np.maximum(pL, 1e-10)
    rR = np.maximum(rR, 1e-10); pR = np.maximum(pR, 1e-10)

    w_arr = (k_arr / N) * u_p
    F[:, 1:N] = hllc_flux(rL, uL, pL, rR, uR, pR, gamma, w_arr)
    return F


def compute_fluxes_1st_order(q, gamma, u_p, N):
    F = np.zeros((3, N + 1))
    r, u, p = cons_to_prim(q, gamma)
    F[:, 0] = hllc_flux(r[0], -u[0], p[0], r[0], u[0], p[0], gamma, 0.0)
    for k in range(1, N):
        w = (k / N) * u_p
        F[:, k] = hllc_flux(r[k-1], u[k-1], p[k-1],
                            r[k],   u[k],   p[k], gamma, w)
    F[:, N] = hllc_flux(r[-1], u[-1], p[-1],
                        r[-1], 2.0*u_p - u[-1], p[-1], gamma, u_p)
    return F


def compute_piston_wall_flux(q, gamma, u_wall):
    """HLLC-поток на правой непроницаемой стенке.

    Состояние в фиктивной ячейке задаётся зеркально относительно скорости
    стенки ``u_wall``. Вторая компонента возвращаемого потока является
    численным давлением на поршень.
    """
    rho, u, p = cons_to_prim(q[:, -1], gamma)
    return hllc_flux(
        rho, u, p,
        rho, 2.0 * u_wall - u, p,
        gamma, u_wall,
    )


# ======================================================================
#  Шаг по времени и циклы (поршень)
# ======================================================================

def step_moving_mesh_pc(q, xi_p, u_p, dt, gamma, N,
                        flux_fn=compute_fluxes_muscl):
    """Один явный шаг с предиктором скорости поршня в середине шага.

    1. По состоянию в начале шага оценивается давление на поршень.
    2. По нему предсказывается скорость поршня в середине шага.
    3. Эта скорость используется и для ALE-потоков, и для перемещения сетки.
    4. Конечная скорость поршня обновляется по давлению из согласованного
       граничного потока.

    Благодаря этому скорость граней в потоках точно соответствует
    фактическому перемещению сетки за шаг. Схема остаётся явной.
    """
    dx_old = xi_p / N

    # Предиктор: давление и скорость поршня в середине временного шага.
    F_wall_old = compute_piston_wall_flux(q, gamma, u_p)
    sigma_p_old = F_wall_old[1]
    u_p_half = u_p + 0.5 * dt * sigma_p_old

    # Все грани движутся со скоростями, соответствующими u_p_half.
    F = flux_fn(q, gamma, u_p_half, N)
    sigma_p = F[1, N]

    u_p_new = u_p + dt * sigma_p
    xi_p_new = xi_p + dt * u_p_half
    dx_new = xi_p_new / N

    q_new = (dx_old / dx_new) * q - (dt / dx_new) * (F[:, 1:] - F[:, :-1])
    return q_new, xi_p_new, u_p_new, sigma_p


def step_moving_mesh_kinematic(q, xi_p, u_p, dt, gamma, N):
    dx_old = xi_p / N
    F = compute_fluxes_muscl(q, gamma, u_p, N)
    xi_p_new = xi_p + u_p * dt
    dx_new = xi_p_new / N
    q_new = (dx_old / dx_new) * q - (dt / dx_new) * (F[:, 1:] - F[:, :-1])
    return q_new, xi_p_new


# ======================================================================
#  Точное решение Соды (используется в других тестах)
# ======================================================================

def sod_exact(x, t, gamma=1.4, x0=0.5):
    rho_L, u_L, p_L = 1.0, 0.0, 1.0
    rho_R, u_R, p_R = 0.125, 0.0, 0.1
    a_L = np.sqrt(gamma * p_L / rho_L)
    a_R = np.sqrt(gamma * p_R / rho_R)

    def f_K(p, rho_K, p_K, a_K):
        if p > p_K:
            A = 2.0 / ((gamma + 1.0) * rho_K)
            B = (gamma - 1.0) / (gamma + 1.0) * p_K
            return (p - p_K) * np.sqrt(A / (p + B))
        return 2.0 * a_K / (gamma - 1.0) * (
            (p / p_K) ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0)

    p_star = brentq(
        lambda p: f_K(p, rho_L, p_L, a_L) + f_K(p, rho_R, p_R, a_R),
        1e-8, 10.0)
    u_star = 0.5 * (u_L + u_R) + 0.5 * (
        f_K(p_star, rho_R, p_R, a_R) - f_K(p_star, rho_L, p_L, a_L))

    rho_star_L = rho_L * (p_star / p_L) ** (1.0 / gamma)
    a_star_L = a_L * (p_star / p_L) ** ((gamma - 1.0) / (2.0 * gamma))
    S_head_L = u_L - a_L
    S_tail_L = u_star - a_star_L
    rho_star_R = rho_R * (
        (p_star / p_R + (gamma - 1.0) / (gamma + 1.0)) /
        ((gamma - 1.0) / (gamma + 1.0) * p_star / p_R + 1.0))
    S_shock_R = u_R + a_R * np.sqrt(
        (gamma + 1.0) / (2.0 * gamma) * p_star / p_R
        + (gamma - 1.0) / (2.0 * gamma))

    rho = np.zeros_like(x); u = np.zeros_like(x); p = np.zeros_like(x)
    for i, xi in enumerate(x):
        s = (xi - x0) / t
        if s < S_head_L:
            rho[i], u[i], p[i] = rho_L, u_L, p_L
        elif s < S_tail_L:
            u[i] = 2.0 / (gamma + 1.0) * (a_L + (gamma - 1.0) / 2.0 * u_L + s)
            a_i = 2.0 / (gamma + 1.0) * (a_L + (gamma - 1.0) / 2.0 * (u_L - s))
            rho[i] = rho_L * (a_i / a_L) ** (2.0 / (gamma - 1.0))
            p[i] = p_L * (a_i / a_L) ** (2.0 * gamma / (gamma - 1.0))
        elif s < u_star:
            rho[i], u[i], p[i] = rho_star_L, u_star, p_star
        elif s < S_shock_R:
            rho[i], u[i], p[i] = rho_star_R, u_star, p_star
        else:
            rho[i], u[i], p[i] = rho_R, u_R, p_R
    return rho, u, p

def run_simulation_kinematic(q0, xi_p0, u_p, t_end_nd, gamma, N, CFL=0.5):
    """
    Цикл интегрирования с заданной постоянной скоростью поршня.
    Останавливается при достижении безразмерного времени t_end_nd.
    """
    q = q0.copy()
    xi_p = xi_p0
    tau = 0.0
    n_steps = 0

    history = {'tau': [], 'xi_p': [], 'q_list': []}

    while tau < t_end_nd - 1e-15:
        history['tau'].append(tau)
        history['xi_p'].append(xi_p)
        history['q_list'].append(q.copy())

        dx = xi_p / N
        rho, u, p = cons_to_prim(q, gamma)
        a = np.sqrt(gamma * p / rho)

        # Учитываем скорость поршня в CFL-условии
        dt = CFL * dx / np.max(np.abs(u) + a + np.abs(u_p))
        dt = min(dt, t_end_nd - tau)

        q, xi_p = step_moving_mesh_kinematic(q, xi_p, u_p, dt, gamma, N)
        tau += dt
        n_steps += 1

    # Записываем последнее состояние
    history['tau'].append(tau)
    history['xi_p'].append(xi_p)
    history['q_list'].append(q.copy())

    return history

def interpolate_state_at_position(
        q_old, xi_old, u_old, tau_old,
        q_new, xi_new, u_new, tau_new,
        xi_target, N):
    """
    Линейная интерполяция состояния в момент достижения xi_target.

    Консервативные переменные интерполируются как интегральные
    количества в ячейках q * dx, поскольку q относятся к сеткам
    с разными размерами ячеек.
    """
    denominator = xi_new - xi_old

    if denominator <= 0.0:
        raise ValueError(
            "Координата поршня не увеличилась на временном шаге."
        )

    theta = (xi_target - xi_old) / denominator

    if theta < -1e-12 or theta > 1.0 + 1e-12:
        raise ValueError(
            "Целевая координата не находится внутри временного шага."
        )

    theta = float(np.clip(theta, 0.0, 1.0))

    tau_target = tau_old + theta * (tau_new - tau_old)
    u_target = u_old + theta * (u_new - u_old)

    # Интерполируем интегральные консервативные величины.
    dx_old = xi_old / N
    dx_new = xi_new / N
    dx_target = xi_target / N

    cell_integrals_old = q_old * dx_old
    cell_integrals_new = q_new * dx_new

    cell_integrals_target = (
        cell_integrals_old
        + theta * (cell_integrals_new - cell_integrals_old)
    )

    q_target = cell_integrals_target / dx_target

    return q_target, xi_target, u_target, tau_target, theta

def run_simulation_test1(
        q0, xi_p0, u_p0, xi_m,
        gamma, N, CFL=0.5):
    """
    Тест 1 с динамическим поршнем.

    Расчёт завершается интерполяцией состояния в момент точного
    достижения выходной координаты xi_p = xi_m.
    """
    q = q0.copy()
    xi_p = xi_p0
    u_p = u_p0
    tau = 0.0
    n_steps = 0

    history = {
        'tau': [],
        'xi_p': [],
        'u_p': [],
        'sigma_dno': [],
        'sigma_p': [],
    }

    while xi_p < xi_m:
        rho, u, p = cons_to_prim(q, gamma)
        sigma_dno = p[0]

        history['tau'].append(tau)
        history['xi_p'].append(xi_p)
        history['u_p'].append(u_p)
        history['sigma_dno'].append(sigma_dno)
        history['sigma_p'].append(0.0)

        dx = xi_p / N
        sound_speed = np.sqrt(gamma * p / rho)

        dt = (
            CFL * dx
            / np.max(np.abs(u) + sound_speed + abs(u_p))
        )

        q_new, xi_p_new, u_p_new, sigma_p = (
            step_moving_mesh_pc(
                q, xi_p, u_p, dt, gamma, N
            )
        )

        history['sigma_p'][-1] = sigma_p

        tau_new = tau + dt
        n_steps += 1

        if xi_p_new >= xi_m:
            (
                q_exit,
                xi_exit,
                u_exit,
                tau_exit,
                theta,
            ) = interpolate_state_at_position(
                q, xi_p, u_p, tau,
                q_new, xi_p_new, u_p_new, tau_new,
                xi_m, N,
            )

            # Добавляем в историю состояние точно при xi_p = xi_m.
            rho_exit, u_gas_exit, p_exit = cons_to_prim(
                q_exit, gamma
            )

            piston_flux_exit = compute_piston_wall_flux(
                q_exit, gamma, u_exit
            )

            history['tau'].append(tau_exit)
            history['xi_p'].append(xi_exit)
            history['u_p'].append(u_exit)
            history['sigma_dno'].append(p_exit[0])
            history['sigma_p'].append(piston_flux_exit[1])

            return (
                q_exit,
                xi_exit,
                u_exit,
                tau_exit,
                n_steps,
                history,
            )

        q = q_new
        xi_p = xi_p_new
        u_p = u_p_new
        tau = tau_new

    return q, xi_p, u_p, tau, n_steps, history


def load_style(path='sciart.mplstyle'):
    import os
    import matplotlib.pyplot as plt
    if os.path.exists(path):
        plt.style.use(path)
    else:
        print(f"[warning] '{path}' не найден — стиль по умолчанию.")
