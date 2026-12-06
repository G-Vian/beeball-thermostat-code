"""The hornet as a lumped body inside its environment (ball or bottle).

    dT_V/dt = (T_env(t) - T_V)/tau + s(t)

T_env : measured temperature next to the hornet (sensor on the side of the thorax in
        the ball; bottle air in the bottle experiment), or the ball model output.
tau   : thermal time constant of the hornet in that environment (s).
s(t)  : own heat production of the hornet divided by its heat capacity (K/s).

Maximum principle: with s = 0 the solution is a weighted average of past T_env,
    T_V(t) = T_V(0) e^{-t/tau} + int_0^t tau^-1 e^{-(t-u)/tau} T_env(u) du,
so T_V(t) <= max(T_V(0), max_{u<=t} T_env(u)). Exceeding that bound requires s > 0.
"""
import numpy as np
from scipy.integrate import solve_ivp


def source(t, kind, p):
    if kind == "none":
        return 0.0 * t
    if kind == "pulse":            # Gaussian burst: A exp(-(t-tp)^2/(2 sig^2))
        return p["A"] * np.exp(-0.5 * ((t - p["tp"]) / p["sig"]) ** 2)
    if kind == "constant":         # constant until death time td
        return np.where(t < p["td"], p["s0"], 0.0)
    raise ValueError(kind)


def response(t_s, T_env_func, *, tau, T0, kind="none", p=None, t_start=None):
    t_s = np.asarray(t_s, float)
    t_start = float(t_s.min()) if t_start is None else t_start
    p = p or {}

    def rhs(t, y):
        return [(T_env_func(t) - y[0]) / tau + source(t, kind, p)]

    sol = solve_ivp(rhs, (t_start, float(t_s.max()) + 1e-9), [T0], t_eval=t_s, method="LSODA",
                    rtol=1e-7, atol=1e-9, max_step=2.0)
    return sol.y[0]


def pulse_energy_K(A, sig):
    """Integral of the Gaussian source, in kelvin of hornet heat capacity: A sig sqrt(2 pi)."""
    return A * sig * np.sqrt(2.0 * np.pi)
