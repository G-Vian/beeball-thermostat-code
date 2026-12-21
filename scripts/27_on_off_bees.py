from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtri
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RHO_C = 360 * 3340.0
H = 11.0
NQ = 4000
DT = 1.0
WIDTH = 0.2
U = (np.arange(NQ) + 0.5) / NQ

REC = {"Am": dict(b=0.030, Tinf=21.8, t0=73.0, a=0.190, mu=0.0159, Tr=47.0, de=0.0029, end=31.6),
       "Ac": dict(b=0.0255, Tinf=25.0, t0=65.0, a=0.200, mu=0.0073, Tr=52.4, de=0.0051, end=33.3)}

def kappa0(r):
    return 3 * H / (r["b"] * RHO_C)

def grid(r):
    return np.arange(0.0, r["end"] * 60 + DT, DT)

def thermostat(r, t0, a, mu, Tr, de):
    g, k = grid(r), kappa0(r)
    y, th = np.empty(len(g)), 0.0
    for j, tj in enumerate(g):
        y[j] = th
        h = min(DT, tj + DT - t0)
        if h <= 0:
            continue
        q = min(a, max(0.0, mu * (Tr - de * max(0.0, tj - t0) - r["Tinf"] - th)))
        e = np.exp(-k * h)
        th = th * e + q / k * (1 - e)
    return g, r["Tinf"] + y

def bees(r, t0, a, thr, tau, leave=True, snaps=()):
    g, k0 = grid(r), kappa0(r)
    y, frac, w, th, out = np.empty(len(g)), np.ones(len(g)), np.ones(NQ), 0.0, {}
    for j, tj in enumerate(g):
        nu = w.mean() if leave else 1.0
        y[j], frac[j] = th, nu
        if tj in snaps:
            out[tj] = (w.copy(), r["Tinf"] + th)
        h = min(DT, tj + DT - t0)
        if h <= 0:
            continue
        on = np.clip((thr - r["Tinf"] - th) / WIDTH + 0.5, 0.0, 1.0)
        q = a * float(on @ w) / NQ / nu
        k = k0 * nu ** (-1.0 / 3.0)
        e = np.exp(-k * h)
        th = th * e + q / k * (1 - e)
        w *= np.exp(-on * h / tau)
    return g, r["Tinf"] + y, frac, out

def uniform(a, mu, Tr):
    return Tr - (a / mu) * (1 - U)

def relation(r):
    g, T = thermostat(r, r["t0"], r["a"], r["mu"], r["Tr"], r["de"])
    theta = T[g >= 600].mean() - r["Tinf"]
    k, mu, a = kappa0(r), r["mu"], r["a"]
    v = mu * r["de"] / (mu + k)
    chi = (k * theta - v) / mu
    phi = mu * chi / a
    stay = chi / (v * (1 + chi / theta))
    return dict(theta=theta, v=v, chi=chi, phi=phi, tau_leave=stay * (1 - 2 * phi / 3), tau_stay=stay)

def check_relation(r, fits):
    for leave, key in ((True, "leave"), (False, "stay")):
        t0, a, mu, Tr, tau = fits[key]
        thr = uniform(a, mu, Tr)
        times = [600.0, 900.0, 1200.0, 1500.0, 1800.0]
        g, y, _, snap = bees(r, t0, a, thr, tau, leave, snaps=tuple(times))
        for tt in times:
            w, Tb = snap[tt]
            nu = w.mean() if leave else 1.0
            on = np.clip((thr - Tb) / WIDTH + 0.5, 0, 1)
            heating = float(on @ w) / NQ
            eta = w[np.searchsorted(thr, Tb - 0.3)] / (a / mu)
            chi, phi, th = heating / eta, heating / nu, Tb - r["Tinf"]
            sim = (np.interp(tt - 60, g, y) - np.interp(tt + 60, g, y)) / 120
            pred = chi * (1 - (2 * phi / 3 if leave else 0)) / (tau * (1 + chi / th))
            print("  %-5s %2d min: cooling %.3f, relation %.3f K/min; chi %.2f K, phi %.3f" %
                  (key, tt // 60, 60 * sim, 60 * pred, chi, phi))

def fit_to_law(r, a_min):
    g, law = thermostat(r, r["t0"], r["a"], r["mu"], r["Tr"], r["de"])
    tg, L = g[::15], law[::15]
    R, res = relation(r), {}
    for leave, key in ((True, "leave"), (False, "stay")):
        f = lambda p: np.interp(tg, *bees(r, p[0], p[1], uniform(p[1], p[2], p[3]), p[4], leave)[:2]) - L
        best = None
        for x0 in ([r["t0"], r["a"], r["mu"], r["Tr"], R["tau_leave"]],
                   [r["t0"], 1.5 * r["a"], 0.8 * r["mu"], r["Tr"] + 1.5, 450.0]):
            s = least_squares(f, x0, bounds=([0, .05, .002, 38, 30], [200, 1.5, .2, 65, 6000]),
                              x_scale=[5, .02, .002, .5, 30], diff_step=2e-3, max_nfev=60)
            if best is None or s.cost < best.cost:
                best = s
        res[key] = best.x
        print("  %-5s refitted to the published curve: rms %.3f max %.2f K" %
              (key, np.sqrt(np.mean(best.fun ** 2)), np.abs(best.fun).max()), np.round(best.x, 4).tolist())
    return res

def main():
    d = np.loadtxt(ROOT / "data" / "digitized" / "hosono2017_fig2A_ball_redigitized.csv", delimiter=",", skiprows=1)
    t, T = d[:, 0] * 60, d[:, 1]
    keep = t <= REC["Am"]["end"] * 60
    t, T = t[keep], T[keep]
    rmse = lambda g, y: float(np.sqrt(np.mean((np.interp(t, g, y) - T) ** 2)))

    out = {}
    for name, r in REC.items():
        R = relation(r)
        print(name, {k: round(float(v), 5) for k, v in R.items()}, "tau(min)", R["tau_leave"] / 60, R["tau_stay"] / 60)
        law = thermostat(r, r["t0"], r["a"], r["mu"], r["Tr"], r["de"])
        thr = uniform(r["a"], r["mu"], r["Tr"])
        out[name] = dict(law=law, R=R)
        for leave, key in ((True, "leave"), (False, "stay")):
            g, y, frac, _ = bees(r, r["t0"], r["a"], thr, R["tau_" + key], leave)
            diff = y - law[1]
            out[name][key] = (g, y)
            print("  no fit, %-5s: vs law rms %.3f K max %.2f K (after 5 min %.2f)" %
                  (key, np.sqrt(np.mean(diff ** 2)), np.abs(diff).max(), np.abs(diff[g >= 300]).max()))
            if name == "Am":
                print("     vs record %.3f K; published law vs record %.3f K" % (rmse(g, y), rmse(*law)))

    r = REC["Am"]
    x0 = [73, 0.19, 0.0158, 47.0, 400.0]
    fits = {}
    for key, leave in (("leave", True), ("stay", False)):
        f = lambda p: np.interp(t, *bees(r, p[0], p[1], uniform(p[1], p[2], p[3]), p[4], leave)[:2]) - T
        s = least_squares(f, x0, bounds=([0, .05, .002, 38, 30], [200, .9, .2, 60, 6000]),
                          x_scale=[5, .02, .002, .5, 30], diff_step=2e-3, max_nfev=80)
        fits[key] = s.x
        print("fit", key, "rms %.3f" % np.sqrt(np.mean(s.fun ** 2)), np.round(s.x, 5).tolist())
    z = ndtri(U)
    f = lambda p: np.interp(t, *bees(r, p[0], p[1], p[2] + p[3] * z, p[4])[:2]) - T
    s = least_squares(f, [71, .195, 40.6, 4.9, 420], bounds=([0, .05, 30, .2, 30], [200, .9, 70, 15, 6000]),
                      x_scale=[5, .02, .5, .3, 30], diff_step=2e-3, max_nfev=80)
    print("fit normal thresholds, leave: rms %.3f" % np.sqrt(np.mean(s.fun ** 2)), np.round(s.x, 5).tolist())
    s = least_squares(lambda p: np.interp(t, *thermostat(r, *p)) - T, [73, .19, .0159, 47, .0029],
                      bounds=([0, .05, .002, 38, 0], [200, .9, .2, 60, .02]), x_scale=[5, .02, .002, .5, 5e-4],
                      diff_step=1.5e-3)
    print("thermostat refitted on the same points: rms %.3f" % np.sqrt(np.mean(s.fun ** 2)), np.round(s.x, 5).tolist())

    print("drift relation inside the simulation")
    check_relation(r, fits)
    print("Am: refits to the published curve")
    fit_to_law(r, r["a"])
    print("Ac: refits to the published curve")
    ac = fit_to_law(REC["Ac"], 0.2)

    p = fits["leave"]
    thr = uniform(p[1], p[2], p[3])
    g, y, frac, snap = bees(r, p[0], p[1], thr, p[4], True, snaps=(0.0, 300.0, 900.0, 1800.0))
    print("fraction of bees left at 5, 15, 30 min (fit, leave):", [round(float(np.interp(x, g, frac)), 2) for x in (300, 900, 1800)])

    teal, amber, plum, terra = "#1b7f79", "#d08c00", "#7b3f6e", "#c1502e"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(9.5, 7.0), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    A, B, C = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    A.plot(t / 60, T, "o", ms=2.8, mfc="none", mec="0.55", label="record")
    lg, ly = out["Am"]["law"]
    A.plot(lg / 60, ly, color=teal, lw=1.8, label="drifting thermostat (published parameters)")
    A.plot(out["Am"]["leave"][0] / 60, out["Am"]["leave"][1], color=terra, lw=1.6, ls=":",
           label="on-off bees, no fitting")
    A.plot(g / 60, y, color=plum, lw=1.6, ls="--", label="on-off bees, fitted")
    A.set(xlim=(0, r["end"]), ylim=(34, 47), xlabel="time (min)", ylabel=r"temperature ($^\circ$C)")
    A.set_title(r"(a) $\it{Apis\ mellifera}$", loc="left"); A.legend(frameon=False, loc="lower center")
    for (tj, (w, Tb)), c in zip(sorted(snap.items()), ("black", amber, teal, plum)):
        B.plot(thr, 100 * w, color=c, lw=1.6, label="%d min" % (tj // 60))
        if tj:
            B.axvline(Tb, color=c, lw=0.9, ls=":")
    B.set(xlim=(thr[0], thr[-1]), ylim=(0, 106), xlabel=r"switch-off temperature $\vartheta$ ($^\circ$C)",
          ylabel="bees still able to heat (%)")
    B.set_title("(b) bees that switch off high tire first", loc="left"); B.legend(frameon=False, loc="lower left")
    lg, ly = out["Ac"]["law"]
    C.plot(lg / 60, ly, color=teal, lw=1.8, label="drifting thermostat")
    C.plot(out["Ac"]["leave"][0] / 60, out["Ac"]["leave"][1], color=terra, lw=1.6, ls=":", label="on-off bees, no fitting")
    q = ac["stay"]
    gq, yq = bees(REC["Ac"], q[0], q[1], uniform(q[1], q[2], q[3]), q[4], False)[:2]
    C.plot(gq / 60, yq, color=plum, lw=1.6, ls="--", label="on-off bees, refitted to it (stay)")
    C.set(xlim=(0, REC["Ac"]["end"]), ylim=(34, 48), xlabel="time (min)", ylabel=r"temperature ($^\circ$C)")
    C.set_title(r"(c) $\it{Apis\ cerana}$: models only", loc="left"); C.legend(frameon=False, loc="lower center")
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "fig_on_off_bees.pdf")

if __name__ == "__main__":
    main()
