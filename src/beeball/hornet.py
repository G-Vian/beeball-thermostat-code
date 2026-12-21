import numpy as np
from scipy.integrate import solve_ivp


def source(t, kind, p):
    if kind == "none":
        return 0.0 * t
    if kind == "pulse":
        return p["A"] * np.exp(-0.5 * ((t - p["tp"]) / p["sig"]) ** 2)
    if kind == "constant":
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
    return A * sig * np.sqrt(2.0 * np.pi)
