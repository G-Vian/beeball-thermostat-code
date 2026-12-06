"""Verification of the analytic solutions against finite volumes and closed forms.

Writes results/verification.csv and results/series_convergence.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams
from beeball import sphere, lumped

P = BallParams()
b, k, h, rhoc = P.b, P.k, P.h, P.rhoc
g = 1.5e5                          # W/m^3, order of the fitted ceiling
t = np.array([60.0, 300.0, 600.0, 1800.0, 7200.0])
rows = []

# 1) uniform generation: series (theta form) vs finite volumes vs steady state
th_series = sphere.theta_uniform_generation([0.0, b / 2, b], t, b=b, k=k, h=h, rhoc=rhoc, g=g, N=400)
fv_c, fv_cells, rc = sphere.sphere_fv(t, b=b, k=k, h=h, rhoc=rhoc, g_func=lambda tt, r, th: g + 0 * th, n=80)
for j, tj in enumerate(t):
    rows.append(dict(case="uniform g", quantity="centre", t_s=tj, series=th_series[0, j], reference=fv_c[j], ref_kind="FV n=80"))
ss = sphere.theta_steady_uniform([0.0, b], b=b, k=k, h=h, g=g)
th_inf = sphere.theta_uniform_generation([0.0, b], [1e6], b=b, k=k, h=h, rhoc=rhoc, g=g, N=400)
rows.append(dict(case="uniform g", quantity="centre", t_s=np.inf, series=th_inf[0, 0], reference=ss[0], ref_kind="steady closed form"))
rows.append(dict(case="uniform g", quantity="surface", t_s=np.inf, series=th_inf[1, 0], reference=ss[1], ref_kind="steady closed form"))

# 2) linear thermostat with drift: series vs finite volumes
mu, thref, delta = 0.01, 22.0, 0.002
th_lt = sphere.theta_linear_thermostat([0.0], t, b=b, k=k, h=h, rhoc=rhoc, mu=mu, theta_ref0=thref, delta=delta, N=400)
lam = mu * rhoc
fv_lt, _, _ = sphere.sphere_fv(t, b=b, k=k, h=h, rhoc=rhoc,
                               g_func=lambda tt, r, th: lam * ((thref - delta * tt) - th), n=80)
for j, tj in enumerate(t):
    rows.append(dict(case="linear thermostat + drift", quantity="centre", t_s=tj, series=th_lt[0, j], reference=fv_lt[j], ref_kind="FV n=80"))
# steady closed form (delta = 0)
th_lt_inf = sphere.theta_linear_thermostat([0.0, b], [1e6], b=b, k=k, h=h, rhoc=rhoc, mu=mu, theta_ref0=thref, delta=0.0, N=400)
ss_lt = sphere.theta_steady_linear_thermostat([0.0, b], b=b, k=k, h=h, mu=mu, alpha=k / rhoc, theta_ref=thref)
rows.append(dict(case="linear thermostat", quantity="centre", t_s=np.inf, series=th_lt_inf[0, 0], reference=ss_lt[0], ref_kind="steady closed form"))
rows.append(dict(case="linear thermostat", quantity="surface", t_s=np.inf, series=th_lt_inf[1, 0], reference=ss_lt[1], ref_kind="steady closed form"))

# 3) lumped: closed forms vs ODE integration
ts = np.linspace(0, 1800, 181)
kw = dict(t0=120.0, kappa=P.kappa, T_inf=22.0, T_init=22.0)
ode_p = lumped.thermostat(ts, a=np.inf, mu=0.01, Tref0=44.0, delta=0.002, law="proportional", **kw)
cf_p = lumped.proportional_closed_form(ts, mu=0.01, Tref0=44.0, delta=0.002, **kw)
ode_s = lumped.thermostat(ts, a=0.12, mu=0.05, Tref0=44.0, delta=0.0, law="saturated", **kw)
cf_s, tsw = lumped.saturated_closed_form(ts, a=0.12, mu=0.05, Tref0=44.0, **kw)
rows.append(dict(case="lumped proportional + drift", quantity="max |ODE - closed form|", t_s=np.nan,
                 series=float(np.max(np.abs(ode_p - cf_p))), reference=0.0, ref_kind="closed form"))
rows.append(dict(case="lumped saturated", quantity="max |ODE - closed form|", t_s=np.nan,
                 series=float(np.max(np.abs(ode_s - cf_s))), reference=0.0, ref_kind="closed form"))

V = pd.DataFrame(rows)
V["abs_diff"] = np.abs(V.series - V.reference)
(ROOT / "results").mkdir(exist_ok=True)
V.to_csv(ROOT / "results" / "verification.csv", index=False)

# 4) convergence of the centre series with N, theta form, at t = 600 s
conv = []
ref = sphere.theta_uniform_generation([0.0], [600.0], b=b, k=k, h=h, rhoc=rhoc, g=g, N=4000)[0, 0]
beta_all = sphere.eigenvalues(b, h * b / k, 4000)
for N in [5, 10, 20, 50, 100, 200, 500, 1000, 2000]:
    th = sphere.theta_uniform_generation([0.0], [600.0], b=b, k=k, h=h, rhoc=rhoc, g=g, N=N)[0, 0]
    # T-form of the original notebook (absolute temperature in kelvin): the initial condition
    # T(r,0) = T_inf and the boundary datum h T_inf are expanded in eigenfunctions as well:
    # T(0,t) = sum (beta/N_m) { e^{-a b^2 t} T_inf Phi + (1 - e^{-a b^2 t})/beta^2 [ g Phi/k + b h T_inf sin(beta b)/k ] }.
    # Both T_inf expansions converge to T_inf only like 1/N, with an amplitude of ~300 K.
    beta = beta_all[:N]
    Phi, Nm, C = sphere.modal_constants(b, beta)
    Tinf_K = 295.0
    E = np.exp(-k / rhoc * beta ** 2 * 600.0)
    Tform = np.sum(beta / Nm * (E * Tinf_K * Phi + (1 - E) / beta ** 2 * (g * Phi / k + b * h * Tinf_K * np.sin(beta * b) / k)))
    conv.append(dict(N=N, theta_form=th, theta_form_err=abs(th - ref), T_form_K=Tform,
                     T_form_err=abs((Tform - Tinf_K) - ref)))
pd.DataFrame(conv).to_csv(ROOT / "results" / "series_convergence.csv", index=False)

if __name__ == "__main__":
    pd.set_option("display.width", 160)
    print(V.round(6).to_string())
    print(pd.DataFrame(conv).to_string())
    print("Bi =", P.Bi, " alpha =", P.alpha, " kappa =", P.kappa, " rho c =", P.rhoc, " t_sw =", tsw)
