"""The hornet: model-free maximum-principle test and lumped fits with and without own heat.

Panels of Hosono et al. 2017 Fig. 2:
  A  bee ball (natural break-up)        environment = side-of-thorax sensor ('ball')
  B  bee ball broken by force           environment = same sensor, which stays on the hornet
  C  hornet alone in a ~45 degC bottle  environment = bottle air (window before the bottle is opened)

Model: dT_V/dt = (T_env(t) - T_V)/tau(t) + s(t), tau = tau1 before break-up, tau2 after.
Source s(t): none, or a Gaussian burst A exp(-(t - tp)^2 / (2 sig^2)).

Then the joint model for panel A: ball thermostat (M2) -> T_B(t) -> hornet with burst,
fitted to both sensors at once, with the burst either free or calibrated on panels B and C.

Writes results/hornet_maxprinciple.csv, results/hornet_fits.csv, results/hornet_curves.csv,
results/joint_fit.csv, results/joint_curves.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams
from beeball import lumped, data
from beeball.fitting import fit_multistart

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
P = BallParams()
C_TISSUE = P.c_tissue


def smooth(y, w=3):
    return pd.Series(y).rolling(w, center=True, min_periods=1).median().values


def panel(p):
    env = data.hosono(p, "ball")
    tho = data.hosono(p, "thorax")
    if p == "C":
        # the hornet enters the bottle at ~1.2 min (the bottle-air trace dips when the bottle is opened);
        # the bottle is opened again and the hornet tipped out after ~9.4 min
        cut = 9.4 * 60
        env, tho = env[env.t_s <= cut + 30], tho[(tho.t_s <= cut) & (tho.t_s >= 72.0)]
    t_break = {"A": 39.4 * 60, "B": 11.8 * 60, "C": np.inf}[p]
    return env.reset_index(drop=True), tho.reset_index(drop=True), t_break


def max_principle(p):
    env, tho, _ = panel(p)
    Te = np.interp(tho.t_s, env.t_s, env.T_C)
    run_max = np.maximum.accumulate(np.r_[tho.T_C.iloc[0], Te])[1:]
    excess = tho.T_C.values - run_max
    i = int(np.argmax(excess))
    return dict(panel=p, max_excess_K=float(excess[i]), t_min=float(tho.t_min[i]),
                T_thorax=float(tho.T_C[i]), running_max_env=float(run_max[i]))


def simulate(t_eval, env_t, env_T, *, T0, tau1, tau2, t_break, A=0.0, tp=0.0, sig=1.0, t_start=None):
    envf = lambda t: np.interp(t, env_t, env_T)
    t_start = float(t_eval.min()) if t_start is None else t_start

    def rhs(t, y):
        tau = tau1 if t < t_break else tau2
        return [(envf(t) - y[0]) / tau + A * np.exp(-0.5 * ((t - tp) / sig) ** 2)]

    sol = solve_ivp(rhs, (t_start, float(t_eval.max()) + 1e-9), [T0], t_eval=t_eval, method="LSODA",
                    rtol=1e-7, atol=1e-9, max_step=2.0)
    return sol.y[0]


def tau_from_early(p, t_max_min):
    """Passive fit restricted to the early part of a record, before any excess appears."""
    env, tho, _ = panel(p)
    et, eT = env.t_s.values, smooth(env.T_C.values)
    early = tho[tho.t_min <= t_max_min]
    t, y = early.t_s.values, early.T_C.values

    def res(xv):
        return simulate(t, et, eT, T0=float(y[0]), tau1=xv[0], tau2=xv[0], t_break=np.inf) - y

    fr = fit_multistart(res, ["tau1"], [10.0], [2000.0], n_random=6, seed=5)
    return fr["x"]["tau1"], fr["se"]["tau1"]


def fit_panel(p, kind, tau_fixed=None):
    env, tho, t_break = panel(p)
    et, eT = env.t_s.values, smooth(env.T_C.values)
    t, y = tho.t_s.values, tho.T_C.values
    T0 = float(y[0])
    has2 = np.isfinite(t_break) and t.max() > t_break
    free_tau = tau_fixed is None
    names = (["tau1"] if free_tau else []) + (["tau2"] if has2 else []) + (["A", "tp", "sig"] if kind == "burst" else [])
    lo = ([10.0] if free_tau else []) + ([10.0] if has2 else []) + ([0.0, 0.0, 10.0] if kind == "burst" else [])
    hi = ([2000.0] if free_tau else []) + ([3000.0] if has2 else []) + ([0.2, t.max(), 600.0] if kind == "burst" else [])

    def unpack(xv):
        x = dict(zip(names, xv))
        tau1 = x["tau1"] if free_tau else tau_fixed
        return dict(tau1=tau1, tau2=x.get("tau2", tau1), A=x.get("A", 0.0), tp=x.get("tp", 0.0),
                    sig=x.get("sig", 1.0)), x

    def res(xv):
        kw, _ = unpack(xv)
        return simulate(t, et, eT, T0=T0, t_break=t_break, **kw) - y

    fr = fit_multistart(res, names, lo, hi, n_random=14, seed=7)
    kw, x = unpack(list(fr["x"].values()))
    tg = np.linspace(t.min(), t.max(), 500)
    curve = simulate(tg, et, eT, T0=T0, t_break=t_break, **kw)
    der = {}
    if kind == "burst":
        der = dict(burst_energy_K=kw["A"] * kw["sig"] * np.sqrt(2 * np.pi),
                   peak_specific_power_W_per_kg=C_TISSUE * kw["A"], tp_min=kw["tp"] / 60, sig_min=kw["sig"] / 60)
    row = dict(panel=p, model=kind + ("" if free_tau else "_tau_from_early"), n=fr["n"], p=fr["p"], rmse=fr["rmse"],
               aic=fr["aic"], bic=fr["bic"], tau1_used=kw["tau1"],
               at_bound=";".join(fr["at_bound"]), **{f"x_{k}": v for k, v in x.items()},
               **{f"se_{k}": v for k, v in fr["se"].items()}, **der)
    return row, pd.DataFrame(dict(panel=p, model=kind, t_s=tg, T_C=curve))


def joint_A(calibrated=None):
    """Ball thermostat (M2) + hornet with burst, fitted to both sensors of panel A."""
    ball = data.hosono("A", "ball")
    tho = data.hosono("A", "thorax")
    T_inf = data.hosono("A", "air").T_C.mean()
    T_init = float(ball[ball.t_min < 1.5].T_C.median())
    imax = int(ball.T_C.idxmax())
    t_end = float(ball.loc[imax:][ball.loc[imax:].T_C < 40].t_s.iloc[0])
    b = ball[ball.t_s < t_end]
    h = tho[tho.t_s < t_end]
    tg = np.arange(0.0, t_end + 1, 5.0)
    names = ["t0", "a", "mu", "Tref0", "delta", "tau1", "tp"] + ([] if calibrated else ["A", "sig"])
    lo = [0, 1e-3, 1e-3, 35, 0.0, 10, 0] + ([] if calibrated else [0.0, 10])
    hi = [600, 1.0, 0.5, 55, 0.02, 1500, t_end] + ([] if calibrated else [0.2, 600])

    def model(xv):
        x = dict(zip(names, xv))
        A_ = calibrated["A"] if calibrated else x["A"]
        sig_ = calibrated["sig"] if calibrated else x["sig"]
        TB = lumped.thermostat(tg, t0=x["t0"], a=x["a"], mu=x["mu"], Tref0=x["Tref0"], delta=x["delta"],
                               kappa=P.kappa, T_inf=T_inf, T_init=T_init)
        TV = simulate(tg, tg, TB, T0=float(h.T_C.iloc[0]), tau1=x["tau1"], tau2=x["tau1"], t_break=np.inf,
                      A=A_, tp=x["tp"], sig=sig_)
        return x, TB, TV, A_, sig_

    def res(xv):
        _, TB, TV, _, _ = model(xv)
        return np.r_[np.interp(b.t_s, tg, TB) - b.T_C.values, np.interp(h.t_s, tg, TV) - h.T_C.values]

    fr = fit_multistart(res, names, lo, hi, n_random=14, seed=11)
    x, TB, TV, A_, sig_ = model(list(fr["x"].values()))
    rb = np.interp(b.t_s, tg, TB) - b.T_C.values
    rh = np.interp(h.t_s, tg, TV) - h.T_C.values
    tag = "calibrated_burst" if calibrated else "free_burst"
    row = dict(model=tag, n=fr["n"], p=fr["p"], rmse=fr["rmse"], aic=fr["aic"], rmse_ball=np.sqrt(np.mean(rb ** 2)),
               rmse_thorax=np.sqrt(np.mean(rh ** 2)), A=A_, sig=sig_, burst_energy_K=A_ * sig_ * np.sqrt(2 * np.pi),
               P_max_mW=1e3 * P.power_per_bee(x["a"]), at_bound=";".join(fr["at_bound"]),
               **{f"x_{k}": v for k, v in x.items()}, **{f"se_{k}": v for k, v in fr["se"].items()})
    cur = pd.DataFrame(dict(model=tag, t_s=tg, T_ball=TB, T_thorax=TV))
    return row, cur


if __name__ == "__main__":
    MP = pd.DataFrame([max_principle(p) for p in "ABC"])
    MP.to_csv(OUT / "hornet_maxprinciple.csv", index=False)
    print(MP.round(2).to_string(), flush=True)
    rows, curves = [], []
    for p in "ABC":
        for kind in ["passive", "burst"]:
            r, c = fit_panel(p, kind)
            rows.append(r); curves.append(c)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    # bottle (C): tau and burst trade off within the short window, so tau is taken from the
    # first 6.5 min, before the thorax approaches the bottle temperature, and held fixed.
    tauC, tauC_se = tau_from_early("C", 6.5)
    print("tau from early bottle record:", tauC, "+-", tauC_se, flush=True)
    r, c = fit_panel("C", "burst", tau_fixed=tauC)
    r["tau1_se_early"] = tauC_se
    rows.append(r); curves.append(c.assign(model="burst_tau_from_early"))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    H = pd.DataFrame(rows)
    H.to_csv(OUT / "hornet_fits.csv", index=False)
    pd.concat(curves).to_csv(OUT / "hornet_curves.csv", index=False)
    # burst calibration from B (free) and C (tau from early record): mean of A and sig
    cal = H[((H.panel == "B") & (H.model == "burst")) | ((H.panel == "C") & (H.model == "burst_tau_from_early"))]
    calibrated = dict(A=float(cal.x_A.mean()), sig=float(cal.x_sig.mean()))
    print("calibration from B, C:", calibrated, flush=True)
    jr, jc = [], []
    for c_ in [None, calibrated]:
        r, c = joint_A(c_)
        jr.append(r); jc.append(c)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(jr).to_csv(OUT / "joint_fit.csv", index=False)
    pd.concat(jc).to_csv(OUT / "joint_curves.csv", index=False)
