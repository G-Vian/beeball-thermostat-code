"""Well-mixed (lumped) bee-ball models.

Energy balance of the ball (temperature T, ambient T_inf):
    dT/dt = g(t, T)/(rho c) - kappa (T - T_inf),     kappa = 3 h / (b rho c)

Heat-production laws g/(rho c) (in K/s):
  * fixed power       : a                                    (no regulation)
  * proportional      : mu (T_ref(t) - T)                    (linear thermostat, analytic)
  * saturated         : clip(mu (T_ref(t) - T), 0, a)         (proportional with a ceiling a)
with an optional linear drift of the set point after onset,
    T_ref(t) = T_ref0 - delta (t - t0).
Before onset t0 the temperature stays at T_init.
"""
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
    """Closed form: T = T_inf + (T_init - T_inf) e^{-kappa t'} + (a/kappa)(1 - e^{-kappa t'})."""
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
    """Analytic solution of dT/dt = mu (T_ref0 - delta t' - T) - kappa (T - T_inf).

    With s = mu + kappa and T* = (mu T_ref0 + kappa T_inf)/s:
      T(t') = T* + (T_init - T*) e^{-s t'} - (mu delta / s) [ t' - (1 - e^{-s t'})/s ].
    """
    tt = np.clip(np.asarray(t_s, float) - t0, 0.0, None)
    s = mu + kappa
    Tstar = (mu * Tref0 + kappa * T_inf) / s
    return Tstar + (T_init - Tstar) * np.exp(-s * tt) - mu * delta / s * (tt - (1.0 - np.exp(-s * tt)) / s)


def saturated_closed_form(t_s, *, t0, a, mu, Tref0, kappa, T_inf, T_init):
    """Piecewise analytic solution of the saturated thermostat with delta = 0.

    Phase 1 (g = a): T rises as in fixed_power until T_sw, where mu (T_ref - T_sw) = a.
    Phase 2 (proportional): exponential approach to T* = (mu T_ref + kappa T_inf)/(mu + kappa).
    """
    t_s = np.asarray(t_s, float)
    T_sw = Tref0 - a / mu
    T1 = fixed_power(t_s, t0=t0, a=a, kappa=kappa, T_inf=T_inf, T_init=T_init)
    # switching time from phase-1 closed form
    arg = (a / kappa - (T_sw - T_inf)) / (a / kappa - (T_init - T_inf))
    if T_sw <= T_init:                      # starts already in the proportional band
        t_sw = t0
        T_start = T_init
    elif arg <= 0:                          # ceiling too low: never leaves phase 1
        return np.where(t_s < t0, T_init, T1), np.inf
    else:
        t_sw = t0 - np.log(arg) / kappa
        T_start = T_sw
    s = mu + kappa
    Tstar = (mu * Tref0 + kappa * T_inf) / s
    T2 = Tstar + (T_start - Tstar) * np.exp(-s * np.clip(t_s - t_sw, 0.0, None))
    out = np.where(t_s < t_sw, T1, T2)
    return np.where(t_s < t0, T_init, out), t_sw
