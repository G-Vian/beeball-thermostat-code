import numpy as np
from scipy.integrate import solve_ivp


def _integrate(rhs, t_s, t0, T_init, max_step=2.0):
    t_s = np.asarray(t_s, float)
    out = np.full_like(t_s, T_init, dtype=float)
    mask = t_s >= t0
    if not mask.any():
        return out
    sol = solve_ivp(rhs, (t0, float(t_s[mask].max()) + 1e-9), [T_init], t_eval=t_s[mask],
                    method="LSODA", rtol=1e-7, atol=1e-9, max_step=max_step)
    out[mask] = sol.y[0]
    return out


def fixed_power(t_s, *, t0, a, kappa, T_inf, T_init):
    tt = np.clip(np.asarray(t_s, float) - t0, 0.0, None)
    return T_inf + (T_init - T_inf) * np.exp(-kappa * tt) + a / kappa * (1.0 - np.exp(-kappa * tt))


def heating_rate(T, t, *, t0, a, mu, Tref0, delta, law="saturated"):
    Tref = Tref0 - delta * np.maximum(t - t0, 0.0)
    if law == "proportional":
        return mu * (Tref - T)
    if law == "saturated":
        return np.clip(mu * (Tref - T), 0.0, a)
    raise ValueError(law)


def thermostat(t_s, *, t0, a, mu, Tref0, delta, kappa, T_inf, T_init, law="saturated"):
    def rhs(t, y):
        return [heating_rate(y[0], t, t0=t0, a=a, mu=mu, Tref0=Tref0, delta=delta, law=law)
                - kappa * (y[0] - T_inf)]
    return _integrate(rhs, t_s, t0, T_init)


def proportional_closed_form(t_s, *, t0, mu, Tref0, delta, kappa, T_inf, T_init):
    tt = np.clip(np.asarray(t_s, float) - t0, 0.0, None)
    s = mu + kappa
    Tstar = (mu * Tref0 + kappa * T_inf) / s
    return Tstar + (T_init - Tstar) * np.exp(-s * tt) - mu * delta / s * (tt - (1.0 - np.exp(-s * tt)) / s)


def saturated_closed_form(t_s, *, t0, a, mu, Tref0, kappa, T_inf, T_init):
    t_s = np.asarray(t_s, float)
    T_sw = Tref0 - a / mu
    T1 = fixed_power(t_s, t0=t0, a=a, kappa=kappa, T_inf=T_inf, T_init=T_init)
    arg = (a / kappa - (T_sw - T_inf)) / (a / kappa - (T_init - T_inf))
    if T_sw <= T_init:
        t_sw = t0
        T_start = T_init
    elif arg <= 0:
        return np.where(t_s < t0, T_init, T1), np.inf
    else:
        t_sw = t0 - np.log(arg) / kappa
        T_start = T_sw
    s = mu + kappa
    Tstar = (mu * Tref0 + kappa * T_inf) / s
    T2 = Tstar + (T_start - Tstar) * np.exp(-s * np.clip(t_s - t_sw, 0.0, None))
    out = np.where(t_s < t_sw, T1, T2)
    return np.where(t_s < t0, T_init, out), t_sw
