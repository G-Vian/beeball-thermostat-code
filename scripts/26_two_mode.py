import sys
import itertools
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams
from beeball import sphere
from beeball.fitting import fit_multistart

spec = importlib.util.spec_from_file_location("fit_ball", ROOT / "scripts" / "20_fit_ball.py")
fb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fb)

OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
NSHELL = 400
DT = 0.5
SPREAD = 0.2
NAMES = ["t0", "aH", "aM", "Ts"]
LO = [0.0, 1e-3, 0.0, 35.0]
HI = [600.0, 0.5, 0.5, 55.0]
AH_WIDE = 2.0
T0_MAX = 300.0
GRID_AH = np.geomspace(0.02, AH_WIDE, 25)
GRID_AM = np.array([0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03])
GRID_TS = np.arange(39.0, 48.01, 0.5)


def well_mixed(t, x, T_inf, T_init, kappa):
    t0, aH, aM, Ts = x["t0"], x["aH"], x["aM"], x["Ts"]
    tp = np.clip(t - t0, 0.0, None)
    th0 = T_init - T_inf
    thH = th0 * np.exp(-kappa * tp) + aH / kappa * (1 - np.exp(-kappa * tp))
    ths = Ts - T_inf
    if aH / kappa > ths and th0 < ths:
        tsw = -np.log((aH / kappa - ths) / (aH / kappa - th0)) / kappa
    elif th0 >= ths:
        tsw = 0.0
    else:
        tsw = np.inf
    u = np.clip(tp - tsw, 0.0, None)
    thM = ths * np.exp(-kappa * u) + aM / kappa * (1 - np.exp(-kappa * u))
    th = np.where(tp < tsw, thH, thM)
    out = T_inf + th
    return np.where(t < t0, T_init, out), t0 + tsw


class Ball:

    def __init__(self, P, n=NSHELL, dt=DT, uniform=False):
        b, k, h = P.b, P.k, P.h
        self.P, self.n, self.dt = P, n, dt
        xi = np.linspace(0.0, 1.0, n + 1)
        rf = b * xi if uniform else b * (1.0 - (1.0 - xi) ** 2)
        self.rf = rf
        self.rc = 0.5 * (rf[:-1] + rf[1:])
        self.V = 4.0 / 3.0 * np.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
        A = 4.0 * np.pi * rf ** 2
        Gin = k * A[1:-1] / (self.rc[1:] - self.rc[:-1])
        Gout = 1.0 / ((rf[-1] - self.rc[-1]) / (k * A[-1]) + 1.0 / (h * A[-1]))
        C = P.rhoc * self.V
        L = np.zeros((n, n))
        for i in range(n - 1):
            L[i, i] -= Gin[i]; L[i, i + 1] += Gin[i]
            L[i + 1, i + 1] -= Gin[i]; L[i + 1, i] += Gin[i]
        L[-1, -1] -= Gout
        self.L = L / C[:, None]
        self.Ainv = np.linalg.inv(np.eye(n) - dt * self.L)
        r1, r2 = self.rc[0], self.rc[1]
        self.w1, self.w2 = r2 ** 2 / (r2 ** 2 - r1 ** 2), -r1 ** 2 / (r2 ** 2 - r1 ** 2)

    def centre(self, th):
        return self.w1 * th[0] + self.w2 * th[1]

    def march(self, Q, tau_end, T_inf, spread=SPREAD, keep=False):
        Q = np.atleast_2d(np.asarray(Q, float))
        K = len(Q)
        aH, aM, lo = Q[:, 0], Q[:, 1], Q[:, 2] - T_inf - 0.5 * spread
        n_steps = int(np.ceil(tau_end / self.dt)) + 1
        th = np.zeros((self.n, K))
        tmax = np.zeros((self.n, K))
        cen = np.zeros((n_steps, K))
        states = [] if keep else None
        for j in range(1, n_steps):
            s0 = np.clip((tmax - lo) / spread, 0.0, 1.0)
            new = self.Ainv @ (th + self.dt * (aH + (aM - aH) * s0))
            s1 = np.clip((np.maximum(tmax, new) - lo) / spread, 0.0, 1.0)
            new = self.Ainv @ (th + self.dt * (aH + (aM - aH) * 0.5 * (s0 + s1)))
            tmax = np.maximum(tmax, new)
            th = new
            cen[j] = self.centre(th)
            if keep:
                states.append((j * self.dt, th[:, 0].copy(), np.clip((tmax[:, 0] - lo[0]) / spread, 0.0, 1.0)))
        return np.arange(n_steps) * self.dt, cen, states

    def run(self, x, t_end, T_inf, keep_inside=False, spread=SPREAD):
        t0 = x["t0"]
        tau, cen, states = self.march([[x["aH"], x["aM"], x["Ts"]]], max(t_end - t0, self.dt), T_inf, spread,
                                      keep_inside)
        inside = [(t0 + ti, th, sw) for ti, th, sw in states] if keep_inside else None
        return t0 + tau, T_inf + cen[:, 0], inside


X0 = {"Hosono2017_2A": [[73, 0.19, 0.0, 44.5], [73, 0.2, 0.005, 44.0], [80, 0.15, 0.01, 43.0]],
      "Ono1987": [[65, 0.25, 0.0, 46.0], [65, 0.3, 0.01, 45.0], [70, 0.2, 0.005, 46.5]]}


def fit_well_mixed(ds, D, t, y, n_random=16):
    P, T_inf, T_init = D["P"], D["T_inf"], D["T_init"]

    def res(xv):
        return well_mixed(t, dict(zip(NAMES, xv)), T_inf, T_init, P.kappa)[0] - y
    return fit_multistart(res, NAMES, LO, HI, x0_list=X0[ds], n_random=n_random, seed=3, diff_step=1e-3)


def rss_onsets(cen, dt, t, y, T_inf, onsets):
    tau = t[None, :] - np.asarray(onsets, float)[:, None]
    u = np.clip(tau, 0.0, None) / dt
    i0 = np.minimum(np.floor(u).astype(int), len(cen) - 2)
    w = (u - i0)[..., None]
    M = (cen[i0] * (1.0 - w) + cen[i0 + 1] * w) * (tau >= 0)[..., None] + T_inf
    return ((M - y[None, :, None]) ** 2).sum(axis=1)


def best_onsets(cen, dt, t, y, T_inf):
    coarse = np.arange(0.0, T0_MAX + 1e-9, 1.0)
    tb = coarse[rss_onsets(cen, dt, t, y, T_inf, coarse).argmin(axis=0)]
    t0, rss = np.empty(cen.shape[1]), np.empty(cen.shape[1])
    for j in range(cen.shape[1]):
        fine = np.clip(np.round(np.arange(tb[j] - 1.0, tb[j] + 1.0 + 1e-9, 0.01), 2), 0.0, T0_MAX)
        r = rss_onsets(cen[:, j:j + 1], dt, t, y, T_inf, fine)[:, 0]
        t0[j], rss[j] = fine[r.argmin()], r.min()
    return t0, rss


def compass(evaluate, z, t0, f, step, lo, hi, tol):
    z, step = np.array(z, float), np.array(step, float)
    while np.any(step > tol):
        cand = []
        for d in itertools.product((-1, 0, 1), repeat=3):
            if any(d):
                c = np.clip(z + np.array(d) * step, lo, hi)
                if np.any(np.abs(c - z) > 1e-12) and not any(np.allclose(c, o, rtol=0, atol=1e-12) for o in cand):
                    cand.append(c)
        t0c, fc = evaluate(np.array(cand))
        k = int(np.argmin(fc))
        if fc[k] < f * (1.0 - 1e-10):
            z, t0, f = cand[k], t0c[k], fc[k]
        else:
            step = step / 2.0
    return z, t0, f


def local_summary(ball, x, t, y, T_inf, aH_max, spread=SPREAD):
    names = NAMES
    xv = np.array([x[k] for k in names])

    def res(v):
        tt, c, _ = ball.run(dict(zip(names, v)), float(t.max()), T_inf, spread=spread)
        return np.interp(t, tt, c) - y
    r0 = res(xv)
    lo = np.array([0.0, LO[1], 0.0, LO[3]])
    hi = np.array([T0_MAX, aH_max, HI[2], HI[3]])
    J = np.empty((len(t), len(names)))
    for i, scale in enumerate([1.0, 0.01, 0.001, 1.0]):
        hstep = 1e-3 * max(abs(xv[i]), scale)
        v = xv.copy()
        if v[i] + hstep > hi[i]:
            hstep = -hstep
        v[i] += hstep
        J[:, i] = (res(v) - r0) / hstep
    n, p = len(t), len(names)
    rss = float(np.sum(r0 ** 2))
    try:
        se = np.sqrt(np.clip(np.diag(np.linalg.inv(J.T @ J) * rss / max(n - p, 1)), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    tol = 1e-6 * (hi - lo)
    at_bound = [nm for nm, v, l, h, tl in zip(names, xv, lo, hi, tol) if v - l < tl or h - v < tl]
    return dict(x=dict(zip(names, xv)), se=dict(zip(names, se)), n=n, p=p, rss=rss, rmse=float(np.sqrt(rss / n)),
                aic=float(n * np.log(rss / n) + 2 * p), bic=float(n * np.log(rss / n) + p * np.log(n)),
                at_bound=at_bound)


def fit_local(ball, t, y, T_inf, windows, n_best=3):
    Q = np.array(list(itertools.product(GRID_AH, GRID_AM, GRID_TS)))
    tau_end = float(t.max())
    grid = {w: (np.empty(len(Q)), np.empty(len(Q))) for w in windows}
    for i in range(0, len(Q), 150):
        _, cen, _ = ball.march(Q[i:i + 150], tau_end, T_inf)
        for w, m in windows.items():
            t0, rss = best_onsets(cen, ball.dt, t[m], y[m], T_inf)
            grid[w][0][i:i + 150], grid[w][1][i:i + 150] = t0, rss
    out = {}
    for w, m in windows.items():
        tw, yw = t[m], y[m]

        def evaluate(Z):
            _, cen, _ = ball.march(np.c_[np.exp(Z[:, 0]), Z[:, 1], Z[:, 2]], float(tw.max()), T_inf)
            return best_onsets(cen, ball.dt, tw, yw, T_inf)
        step = np.array([np.log(GRID_AH[1] / GRID_AH[0]), GRID_AM[1] - GRID_AM[0], GRID_TS[1] - GRID_TS[0]])
        tol = np.array([5e-4, 1e-5, 1e-3])
        g0, grss = grid[w]
        for tag, sel, aH_max in [("narrow", Q[:, 0] <= HI[1] * (1 + 1e-9), HI[1]),
                                 ("wide", Q[:, 0] > HI[1] * (1 + 1e-9), AH_WIDE)]:
            idx = np.where(sel)[0]
            idx = idx[np.argsort(grss[idx], kind="stable")]
            picks = []
            for i in idx:
                if all(abs(np.log(Q[i, 0] / Q[j, 0])) >= 0.25 or abs(Q[i, 2] - Q[j, 2]) >= 1.1 for j in picks):
                    picks.append(i)
                if len(picks) == n_best:
                    break
            lo = np.array([np.log(LO[1]), 0.0, LO[3]])
            hi = np.array([np.log(aH_max), HI[2], HI[3]])
            best = None
            for i in picks:
                z, t0, f = compass(evaluate, [np.log(Q[i, 0]), Q[i, 1], Q[i, 2]], g0[i], grss[i], step, lo, hi, tol)
                print(f"      L {w} {tag}: grid point rmse={np.sqrt(grss[i] / m.sum()):.4f} -> "
                      f"rmse={np.sqrt(f / m.sum()):.4f} t0={t0:.2f} aH={np.exp(z[0]):.5f} aM={z[1]:.5f} Ts={z[2]:.4f}",
                      flush=True)
                if best is None or f < best[2]:
                    best = (z, t0, f)
            if tag == "wide" and out[(w, "narrow")]["rss"] < best[2]:
                out[(w, "wide")] = out[(w, "narrow")]
                continue
            z, t0, f = best
            out[(w, tag)] = local_summary(ball, dict(t0=t0, aH=float(np.exp(z[0])), aM=float(z[1]), Ts=float(z[2])),
                                          tw, yw, T_inf, aH_max)
    return out


def refit_spread(ball, x, t, y, T_inf, spread):
    def evaluate(Z):
        _, cen, _ = ball.march(np.c_[np.exp(Z[:, 0]), Z[:, 1], Z[:, 2]], float(t.max()), T_inf, spread)
        return best_onsets(cen, ball.dt, t, y, T_inf)
    z0 = np.array([[np.log(x["aH"]), x["aM"], x["Ts"]]])
    t0, f = evaluate(z0)
    z, t0, f = compass(evaluate, z0[0], t0[0], f[0], np.array([0.05, 0.001, 0.1]),
                       np.array([np.log(LO[1]), 0.0, LO[3]]), np.array([np.log(HI[1]), HI[2], HI[3]]),
                       np.array([5e-4, 1e-5, 1e-3]))
    return float(np.sqrt(f / len(t))), dict(t0=t0, aH=float(np.exp(z[0])), aM=float(z[1]), Ts=float(z[2]))


def main():
    P0 = BallParams()
    rows, curves, inside_rows, prof_rows, ho_rows = [], [], [], [], []
    for ds, D in fb.datasets().items():
        d, t_end = fb.window(D["d"])
        t, y = d.t_s.values, d.T_C.values
        P, T_inf, T_init = D["P"], D["T_inf"], D["T_init"]
        tgrid = np.linspace(0, t_end, 500)
        m = t <= 20 * 60
        ball = Ball(P)
        print(f"{ds}: grid search for version L ({len(GRID_AH) * len(GRID_AM) * len(GRID_TS)} points)", flush=True)
        loc = fit_local(ball, t, y, T_inf, {"full": np.ones(len(t), bool), "holdout": m})
        for version in ["W", "L"]:
            fr = fit_well_mixed(ds, D, t, y) if version == "W" else loc[("full", "narrow")]
            x = fr["x"]
            info = {}
            if version == "W":
                yg, tsw = well_mixed(tgrid, x, T_inf, T_init, P.kappa)
                info["t_switch_centre_min"] = tsw / 60
                info["frac_switched_end"] = 1.0
                info["r_front_end_mm"] = 1e3 * P.b
            else:
                tt, c, inside = ball.run(x, t_end, T_inf, keep_inside=True)
                yg = np.interp(tgrid, tt, c)
                Vtot = ball.V.sum()
                for (ti, th, sw) in inside[::10]:
                    q = x["aH"] + (x["aM"] - x["aH"]) * sw
                    inside_rows.append(dict(dataset=ds, t_s=ti, T_centre=T_inf + ball.centre(th),
                                            T_surface=T_inf + th[-1], frac_high=float((ball.V * (1 - sw)).sum() / Vtot),
                                            r_front_mm=1e3 * float(ball.rc[sw >= 0.5].max()) if (sw >= 0.5).any() else 0.0,
                                            P_mean_mW=1e3 * P.power_per_bee(float((q * ball.V).sum() / Vtot))))
                times = np.array([ti for ti, _, _ in inside])
                for tmin in [5, 10, 15, 20, 25, 30]:
                    k = int(np.argmin(np.abs(times - tmin * 60)))
                    if abs(times[k] - tmin * 60) <= ball.dt:
                        ti, th, sw = inside[k]
                        for i in range(ball.n):
                            prof_rows.append(dict(dataset=ds, t_min=tmin, r_mm=1e3 * ball.rc[i], T_C=T_inf + th[i],
                                                  mode="high" if sw[i] < 0.5 else "maintain"))
                first = [ti for ti, _, sw in inside if (sw >= 0.5).any()]
                info["t_switch_centre_min"] = first[0] / 60 if first else np.nan
                ti, th, sw = inside[-1]
                info["frac_switched_end"] = float((ball.V * sw).sum() / ball.V.sum())
                info["r_front_end_mm"] = 1e3 * float(ball.rc[sw >= 0.5].max()) if (sw >= 0.5).any() else 0.0
                info["T_surface_15min"] = T_inf + inside[int(np.argmin(np.abs(times - 900)))][1][-1]
                for nn, dtt, uni in [(40, 1.0, True), (100, 0.5, False), (800, 0.5, False)]:
                    bb = Ball(P, n=nn, dt=dtt, uniform=uni)
                    tt2, c2, _ = bb.run(x, t_end, T_inf)
                    info[f"rmse_grid{nn}{'u' if uni else ''}"] = float(np.sqrt(np.mean((np.interp(t, tt2, c2) - y) ** 2)))
                info["spread"] = SPREAD
                for sp in [0.1, 0.4]:
                    rs, xs = refit_spread(ball, x, t, y, T_inf, sp)
                    info[f"rmse_spread{sp}"] = rs
                    print(f"      spread {sp} K: rmse={rs:.4f} x={ {k: round(v, 5) for k, v in xs.items()} }", flush=True)
                wd = loc[("full", "wide")]
                info.update(wide_aH_max=AH_WIDE, wide_rmse=wd["rmse"], wide_aH=wd["x"]["aH"], wide_Ts=wd["x"]["Ts"],
                            wide_P_high_mW=1e3 * P.power_per_bee(wd["x"]["aH"]), wide_at_bound=";".join(wd["at_bound"]))
            rows.append(dict(dataset=ds, version=version, n=fr["n"], p=fr["p"], rmse=fr["rmse"], aic=fr["aic"],
                             at_bound=";".join(fr["at_bound"]), **{f"x_{k}": v for k, v in x.items()},
                             **{f"se_{k}": v for k, v in fr["se"].items()},
                             P_high_mW=1e3 * P.power_per_bee(x["aH"]), P_maintain_mW=1e3 * P.power_per_bee(x["aM"]),
                             ratio_high_maintain=x["aH"] / x["aM"] if x["aM"] > 0 else np.inf,
                             hold_needed_mW=1e3 * P.power_per_bee(P.kappa * (x["Ts"] - T_inf)), **info))
            curves.append(pd.DataFrame(dict(dataset=ds, version=version, t_s=tgrid, T_C=yg)))
            print(f"{ds:14s} {version} rmse={fr['rmse']:.3f} aic={fr['aic']:.1f} "
                  f"x={ {k: round(v, 5) for k, v in x.items()} } at_bound={fr['at_bound']} {info}", flush=True)
            if version == "W":
                fr2 = fit_well_mixed(ds, D, t[m], y[m])
                pred = well_mixed(t[~m], fr2["x"], T_inf, T_init, P.kappa)[0]
            else:
                fr2 = loc[("holdout", "narrow")]
                tt, c, _ = ball.run(fr2["x"], float(t.max()), T_inf)
                pred = np.interp(t[~m], tt, c)
            e = pred - y[~m]
            ho_rows.append(dict(dataset=ds, version=version, cut_min=20, n_test=int((~m).sum()),
                                rmse_train=fr2["rmse"], rmse_test=float(np.sqrt(np.mean(e ** 2))), bias_test=float(np.mean(e)),
                                **{f"x_{k}": v for k, v in fr2["x"].items()}))
            print(f"   hold-out 20 min: test rmse={ho_rows[-1]['rmse_test']:.3f} bias={ho_rows[-1]['bias_test']:+.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "two_mode_fits.csv", index=False)
    kappa_free()
    pd.concat(curves).to_csv(OUT / "two_mode_curves.csv", index=False)
    pd.DataFrame(inside_rows).to_csv(OUT / "two_mode_inside.csv", index=False)
    pd.DataFrame(prof_rows).to_csv(OUT / "two_mode_profiles.csv", index=False)
    pd.DataFrame(ho_rows).to_csv(OUT / "two_mode_holdout.csv", index=False)


def kappa_free():
    names = NAMES + ["kappa"]
    rows = []
    for ds, D in fb.datasets().items():
        d, t_end = fb.window(D["d"])
        t, y = d.t_s.values, d.T_C.values
        P, T_inf, T_init = D["P"], D["T_inf"], D["T_init"]

        def res(xv):
            x = dict(zip(names, xv))
            return well_mixed(t, x, T_inf, T_init, x["kappa"])[0] - y
        fr = fit_multistart(res, names, LO + [1e-4], HI + [1e-2],
                            x0_list=[x0 + [kap] for x0 in X0[ds] for kap in (P.kappa, P.kappa / 5)],
                            n_random=48, seed=3, diff_step=1e-3)
        x = fr["x"]
        rows.append(dict(dataset=ds, rmse=fr["rmse"], at_bound=";".join(fr["at_bound"]),
                         **{f"x_{k}": v for k, v in x.items()}, kappa_physical=P.kappa,
                         h_implied=x["kappa"] * P.rhoc * P.b / 3, h_assumed=P.h, tau_min=1 / x["kappa"] / 60,
                         P_maintain_mW=1e3 * P.power_per_bee(x["aM"])))
        print(f"{ds:14s} W, kappa free: rmse={fr['rmse']:.3f} x={ {k: round(v, 5) for k, v in x.items()} } "
              f"at_bound={fr['at_bound']}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "two_mode_kappa_free.csv", index=False)


def check():
    P = BallParams(b=0.03)
    ball = Ball(P)
    x = dict(t0=0.0, aH=0.1, aM=0.1, Ts=99.0)
    tt, c, _ = ball.run(x, 1800.0, 0.0)
    ts = np.array([60.0, 300.0, 600.0, 1200.0, 1800.0])
    ser = sphere.theta_uniform_generation([0.0], ts, b=P.b, k=P.k, h=P.h, rhoc=P.rhoc, g=0.1 * P.rhoc, N=400)[0]
    fv = np.interp(ts, tt, c)
    out = pd.DataFrame(dict(t_s=ts, series=ser, fv=fv, diff=fv - ser))
    out.to_csv(OUT / "two_mode_check.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    check()
    if "--check" not in sys.argv:
        main()
