import sys, json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams, PHYSIOLOGY
from beeball import data

RES = ROOT / "results"
P = BallParams()
L = []
SEEN = {}


def m(name, value, fmt="{:.2f}"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    s = fmt.format(value) if not isinstance(value, str) else value
    if name in SEEN:
        assert SEEN[name] == s, f"macro {name} defined twice with different values: {SEEN[name]} vs {s}"
        return
    SEEN[name] = s
    L.append(f"\\newcommand{{\\{name}}}{{{s}}}")


def word(ds):
    return {"Hosono2017_2A": "Hos", "Ono1987": "Ono"}[ds]


MOD = {"M0_fixed_power_kappa_free": "Mzero", "M1_saturated": "Mone", "M2_saturated_drift": "Mtwo",
       "M3_linear_drift_closed_form": "Mthree", "S2_sphere_linear_drift_series": "Stwo"}

m("rhoc", P.rhoc / 1e6, "{:.2f}")
m("ctissue", P.c_tissue, "{:.0f}")
m("rhobulk", P.rho_bulk, "{:.0f}")
m("kball", P.k, "{:.2f}")
m("hball", P.h, "{:.0f}")
m("bball", P.b * 100, "{:.1f}")
m("mbee", P.m_bee * 1e3, "{:.1f}")
m("Biot", P.Bi, "{:.2f}")
m("alphaball", P.alpha * 1e7, "{:.2f}")
m("kappaball", P.kappa * 1e4, "{:.2f}")
m("tauintact", 1 / P.kappa / 60, "{:.1f}")
m("rhocnotebook", 360 * 1422, "{:,.0f}")
m("rhocratio", P.rhoc / (360 * 1422), "{:.2f}")
m("rhocratioten", P.rhoc / (360 * 1422 / 10), "{:.1f}")
for k, v in PHYSIOLOGY.items():
    tag = {"Esch 1960, pre-flight warm-up (0.5 cal/min)": "PwarmEsch", "Esch 1960, heat in flight (0.69 cal/min)": "PflightEsch",
           "Stabentheiner et al. 2012, forager (~150 uL O2/min)": "PforagerStab"}[k]
    m(tag, 1e3 * v, "{:.0f}")

HE = pd.read_csv(RES / "h_estimate.csv")
m("hconvMin", HE.h_conv.min(), "{:.1f}")
m("hconvMax", HE.h_conv.max(), "{:.1f}")
m("hradMin", HE.h_rad.min(), "{:.1f}")
m("hradMax", HE.h_rad.max(), "{:.1f}")
m("htotMin", HE.h_total.min(), "{:.1f}")
m("htotMax", HE.h_total.max(), "{:.1f}")
m("RaMin", HE.Ra.min() / 1e5, "{:.1f}")
m("RaMax", HE.Ra.max() / 1e5, "{:.1f}")

V = pd.read_csv(RES / "verification.csv")
m("verifFVmax", V[V.ref_kind.str.startswith("FV")].abs_diff.max(), "{:.3f}")
m("verifSteadyMax", V[V.ref_kind.str.startswith("steady")].abs_diff.max(), "{:.0e}")
m("verifLumpedMax", V[V.ref_kind == "closed form"].series.max(), "{:.0e}")
C = pd.read_csv(RES / "series_convergence.csv").set_index("N")
for N, tag in [(50, "Fifty"), (500, "FiveHundred"), (2000, "TwoThousand")]:
    m("errTheta" + tag, C.loc[N, "theta_form_err"], "{:.1e}")
    m("errT" + tag, C.loc[N, "T_form_err"], "{:.2f}")

F = pd.read_csv(RES / "ball_fits.csv")
for _, r in F.iterrows():
    w, mm = word(r.dataset), MOD[r.model]
    m(f"rmse{mm}{w}", r.rmse, "{:.2f}")
    m(f"aic{mm}{w}", r.aic, "{:.0f}")
    m(f"n{w}", r.n, "{:.0f}")
    m(f"tend{w}", r.t_end_min, "{:.1f}")
    m(f"Tinf{w}", r.T_inf, "{:.1f}")
    m(f"bfit{w}", r.b * 100, "{:.2f}")
    m(f"nbees{w}", r.n_bees, "{:.0f}")
    m3 = F[(F.dataset == r.dataset) & (F.model == "M3_linear_drift_closed_form")]
    ceiling_free = r.model == "M2_saturated_drift" and len(m3) and abs(r.rmse - m3.rmse.iloc[0]) < 1e-6 * r.rmse
    not_identified = set()
    for p in ["t0", "a", "mu", "Tref0", "delta", "kappa"]:
        col = f"x_{p}"
        if p == "a" and ceiling_free:
            m(f"a{mm}{w}", "n.i."); m(f"sea{mm}{w}", "n.i.")
            continue
        if col in r and pd.notna(r[col]):
            name = {"t0": "tzero", "a": "a", "mu": "mu", "Tref0": "Tref", "delta": "delta", "kappa": "kappafit"}[p]
            fmt = {"t0": "{:.0f}", "a": "{:.3f}", "mu": "{:.4f}", "Tref0": "{:.1f}", "delta": "{:.4f}", "kappa": "{:.4f}"}[p]
            se = r.get(f"se_{p}")
            if pd.notna(se) and se > abs(r[col]):
                m(f"{name}{mm}{w}", "n.i."); m(f"se{name}{mm}{w}", "n.i.")
                not_identified.add(p)
                continue
            m(f"{name}{mm}{w}", r[col], fmt)
            if pd.notna(se):
                m(f"se{name}{mm}{w}", se, fmt)
    for d_ in ["P_max_mW", "P_hold_mW", "P_initial_mW", "T_star", "mu_over_kappa", "h_implied", "kappa_over_physical"]:
        if (d_ == "P_max_mW" and ceiling_free) or (d_ == "mu_over_kappa" and "mu" in not_identified):
            m({"P_max_mW": "Pmax", "mu_over_kappa": "muoverkappa"}[d_] + f"{mm}{w}", "n.i.")
            continue
        if d_ in r and pd.notna(r[d_]):
            name = {"P_max_mW": "Pmax", "P_hold_mW": "Phold", "P_initial_mW": "Pinit", "T_star": "Tstar",
                    "mu_over_kappa": "muoverkappa", "h_implied": "himplied", "kappa_over_physical": "kapparatio"}[d_]
            m(f"{name}{mm}{w}", r[d_], "{:.0f}" if name in ("Pmax", "Pinit", "himplied") else "{:.1f}")
    if pd.notna(r.get("x_delta")):
        m(f"deltamin{mm}{w}", 60 * r.x_delta, "{:.2f}")
    if r.model == "M1_saturated":
        pass
for w in ["Hos", "Ono"]:
    a1 = F[(F.dataset.map(word) == w) & (F.model == "M1_saturated")].aic.iloc[0]
    a2 = F[(F.dataset.map(word) == w) & (F.model == "M2_saturated_drift")].aic.iloc[0]
    m(f"dAICdrift{w}", a1 - a2, "{:.0f}")

N_ = json.loads((RES / "thermostat_numbers.json").read_text())
for r in N_["counterfactual"]:
    w = word(r["dataset"])
    m(f"maxslope{w}", r["max_slope_K_per_min"], "{:.1f}")
    m(f"amin{w}", r["a_min_K_per_s"], "{:.3f}")
    m(f"Pmin{w}", r["P_bee_min_mW"], "{:.0f}")
    m(f"excessLumped{w}", r["unregulated_excess_lumped_K"], "{:.0f}")
    m(f"excessSphere{w}", r["unregulated_excess_sphere_centre_K"], "{:.0f}")
    m(f"tfifty{w}", r["time_to_50C_min"], "{:.1f}")
    m(f"Tplateau{w}", r["T_plateau_median_10_25min"], "{:.1f}")
    m(f"Phold{w}", r["P_hold_mW"], "{:.1f}")
    m(f"heatholdratio{w}", r["P_bee_min_mW"] / r["P_hold_mW"], "{:.0f}")
hv = pd.DataFrame(N_["hold_power_vs_radius"])
m("Pholdmin", hv.P_hold_mW.min(), "{:.1f}")
m("Pholdmax", hv.P_hold_mW.max(), "{:.1f}")
ab = pd.DataFrame(N_["abrol"])
m("abrolSDlo", ab.sd_pred_lumped_K.min(), "{:.1f}")
m("abrolSDhi", ab.sd_pred_sphere_K.max(), "{:.1f}")
m("abrolRangeLo", ab.range_pred_lumped_K.min(), "{:.1f}")
m("abrolRangeHi", ab.range_pred_lumped_K.max(), "{:.1f}")
su = pd.DataFrame(N_["sugahara"])
m("sugPredLo", su.T_pred_mandarinia_lumped.min(), "{:.1f}")
m("sugPredHi", su.T_pred_mandarinia_sphere.max(), "{:.1f}")
m("sugPredLumpedHi", su.T_pred_mandarinia_lumped.max(), "{:.1f}")
sp = pd.DataFrame(N_["species"]).set_index("species_group")
m("ceranaMean", sp.loc["A. cerana", "mean"], "{:.1f}")
m("ceranaMin", sp.loc["A. cerana", "min"], "{:.1f}")
m("ceranaMax", sp.loc["A. cerana", "max"], "{:.1f}")
m("melliferaMean", sp.loc["A. mellifera", "mean"], "{:.1f}")
m("melliferaMin", sp.loc["A. mellifera", "min"], "{:.1f}")
m("melliferaMax", sp.loc["A. mellifera", "max"], "{:.1f}")
bl = pd.DataFrame(N_["boundary_layer"])
for _, r in bl.iterrows():
    w = word(r.dataset); mm = MOD[r.model]
    m(f"ell{mm}{w}", r.ell_mm, "{:.1f}")
    m(f"Theta{mm}{w}", r.Theta, "{:.0f}")
    m(f"ratio{mm}{w}", r.surface_over_centre, "{:.2f}")
m("ratioUnreg", 1 / (1 + P.Bi / 2), "{:.2f}")

B = pd.read_csv(RES / "breakup_fits.csv")
for _, r in B.iterrows():
    tag = {("Hosono2017_2A", "ball"): "HosBall", ("Hosono2017_2A", "thorax"): "HosThorax", ("Ono1987", "ball"): "OnoBall"}[(r.dataset, r.series)]
    m(f"taubreak{tag}", r.tau_s / 60, "{:.1f}")

MP = pd.read_csv(RES / "hornet_maxprinciple.csv").set_index("panel")
for p in "ABC":
    m(f"excess{p}", MP.loc[p, "max_excess_K"], "{:.1f}")
    m(f"excessT{p}", MP.loc[p, "T_thorax"], "{:.1f}")
    m(f"excessEnv{p}", MP.loc[p, "running_max_env"], "{:.1f}")
H = pd.read_csv(RES / "hornet_fits.csv")
for _, r in H.iterrows():
    tag = r.panel + {"passive": "pas", "burst": "bur", "burst_tau_from_early": "burfix"}[r.model]
    m(f"rmse{tag}", r.rmse, "{:.2f}")
    m(f"aic{tag}", r.aic, "{:.0f}")
    m(f"tauone{tag}", float(f"{r.tau1_used:.2g}"), "{:.0f}")
    if pd.notna(r.get("x_tau2")):
        m(f"tautwo{tag}", float(f"{r.x_tau2:.2g}"), "{:.0f}")
    if pd.notna(r.get("burst_energy_K")):
        m(f"energy{tag}", r.burst_energy_K, "{:.1f}")
        m(f"pspec{tag}", r.peak_specific_power_W_per_kg, "{:.0f}")
        m(f"tp{tag}", r.tp_min, "{:.1f}")
        m(f"sig{tag}", r.sig_min, "{:.1f}")
        m(f"A{tag}", r.x_A, "{:.3f}")
for p, bm in [("A", "burst"), ("B", "burst"), ("C", "burst_tau_from_early")]:
    a_p = H[(H.panel == p) & (H.model == "passive")].aic.iloc[0]
    a_b = H[(H.panel == p) & (H.model == bm)].aic.iloc[0]
    m(f"dAIChornet{p}", a_p - a_b, "{:.0f}")
cerow = H[(H.panel == "C") & (H.model == "burst_tau_from_early")].iloc[0]
m("tauearlyCse", cerow.tau1_se_early, "{:.0f}")
J = pd.read_csv(RES / "joint_fit.csv").set_index("model")
for mdl, tag in [("free_burst", "free"), ("calibrated_burst", "cal")]:
    r = J.loc[mdl]
    m(f"jrmse{tag}", r.rmse, "{:.2f}")
    m(f"jrmseball{tag}", r.rmse_ball, "{:.2f}")
    m(f"jrmsethorax{tag}", r.rmse_thorax, "{:.2f}")
    m(f"jaic{tag}", r.aic, "{:.0f}")
    m(f"jtau{tag}", r.x_tau1, "{:.0f}")
    m(f"jtp{tag}", r.x_tp / 60, "{:.1f}")
    m(f"jenergy{tag}", r.burst_energy_K, "{:.1f}")
    m(f"jsig{tag}", r.sig / 60, "{:.1f}")
    m(f"jA{tag}", r.A, "{:.3f}")
    m(f"jPmax{tag}", r.P_max_mW, "{:.0f}")
    m(f"jmu{tag}", r.x_mu, "{:.4f}")
    m(f"jTref{tag}", r.x_Tref0, "{:.1f}")
    m(f"jdelta{tag}", 60 * r.x_delta, "{:.2f}")

BUR = H[(H.panel.isin(["A", "B"]) & (H.model == "burst")) | ((H.panel == "C") & (H.model == "burst_tau_from_early"))]
m("energyHornetMin", BUR.burst_energy_K.min(), "{:.0f}")
m("energyHornetMax", BUR.burst_energy_K.max(), "{:.0f}")
m("pspecHornetMin", BUR.peak_specific_power_W_per_kg.min(), "{:.0f}")
m("pspecHornetMax", BUR.peak_specific_power_W_per_kg.max(), "{:.0f}")
TAUS = pd.concat([BUR.tau1_used, BUR.x_tau2.dropna()]) / 60
m("tauHornetMin", TAUS.min(), "{:.1f}")
m("tauHornetMax", TAUS.max(), "{:.1f}")
for p in "AB":
    r = BUR[BUR.panel == p].iloc[0]
    th = data.hosono(p, "thorax")
    m(f"TthoraxTp{p}", float(np.interp(r.tp_min, th.t_min, th.T_C)), "{:.0f}")
for key, tag in [("Esch 1960, pre-flight warm-up (0.5 cal/min)", "pspecWarmEsch"),
                 ("Esch 1960, heat in flight (0.69 cal/min)", "pspecFlightEsch")]:
    m(tag, round(PHYSIOLOGY[key] / P.m_bee, -1), "{:.0f}")
m("CTmaxActKafer", 44.9, "{:.1f}")
m("CTmaxKafer", 45.3, "{:.1f}")
m("boutKafer", 2.5, "{:.1f}")
m("boutKaferMax", 3.6, "{:.1f}")

F = pd.read_csv(RES / "ball_fits.csv").set_index(["dataset", "model"])
m("dAICceilHos", F.loc[("Hosono2017_2A", "M3_linear_drift_closed_form"), "aic"]
  - F.loc[("Hosono2017_2A", "M2_saturated_drift"), "aic"], "{:.0f}")
for ds, mdl in [("Hosono2017_2A", "M2_saturated_drift"), ("Ono1987", "M3_linear_drift_closed_form")]:
    r = F.loc[(ds, mdl)]
    rec = data.hosono("A", "ball") if ds.startswith("Hosono") else data.ono("ball")
    t_peak = float(rec.t_min[rec.T_C.idxmax()])
    m(f"driftTot{word(ds)}", 60 * r.x_delta * (r.t_end_min - t_peak), "{:.1f}")
    m(f"droop{word(ds)}", r.kappa * (r.x_Tref0 - r.T_inf) / (r.x_mu + r.kappa), "{:.1f}")
CF = [r for r in N_["counterfactual"] if r["dataset"] == "Hosono2017_2A"][0]
for b, tag in [(0.034, "PminHosRlo"), (0.020, "PminHosRhi")]:
    kap = 3 * P.h / (b * P.rhoc)
    m(tag, 1e3 * P.c_tissue * P.m_bee * (CF["max_slope_K_per_min"] / 60 + kap * (CF["T_at_max_slope"] - CF["T_inf"])), "{:.0f}")

BL = pd.read_csv(RES / "boundary_layer.csv")
for ds in ["Hosono2017_2A", "Ono1987"]:
    r = BL[(BL.dataset == ds) & (BL.model == "S2_sphere_linear_drift_series")].iloc[0]
    m(f"dTcsStwo{word(ds)}", r.centre_excess - r.surface_excess, "{:.1f}")
    m(f"dTcsFix{word(ds)}", r.centre_excess * (1 - r.surface_over_centre_unregulated), "{:.1f}")

CORE_OUTER = [(44.2, 39.5), (42.1, 38.9), (43.2, 39.8)]
m("coreOuterMin", min(c - o for c, o in CORE_OUTER), "{:.1f}")
m("coreOuterMax", max(c - o for c, o in CORE_OUTER), "{:.1f}")

RS = pd.read_csv(RES / "regulation_schemes.csv")
STAG = {"local": "Local", "central": "Central", "twozone": "Twozone", "core": "Core"}
for _, r in RS.iterrows():
    s = STAG[r.scheme] + word(r.dataset)
    m(f"rsrmse{s}", r.rmse, "{:.2f}")
    m(f"rsaic{s}", r.aic, "{:.0f}")
    m(f"rsdelta{s}", r.delta_K_per_min, "{:.2f}")
    m(f"rsTref{s}", r.x_Tref0, "{:.1f}")
    m(f"rsPmax{s}", r.P_onset_max_mW, "{:.0f}")
    m(f"rsPmean{s}", r.P_plateau_mean_mW, "{:.1f}")
    m(f"rsPcore{s}", r.P_plateau_core_mW, "{:.1f}")
    m(f"rsPouter{s}", r.P_plateau_outer_mW, "{:.1f}")
    m(f"rsdT{s}", r.dT_centre_surface, "{:.1f}")
    m(f"rsTsurf{s}", r.T_surface_plateau, "{:.1f}")
    if r.scheme == "twozone":
        m(f"rsDelta{s}", r.x_Delta, "{:.1f}")
for ds in ["Hosono2017_2A", "Ono1987"]:
    q = RS[RS.dataset == ds].set_index("scheme")
    w = word(ds)
    m(f"rsrmseMin{w}", q.rmse.min(), "{:.2f}"); m(f"rsrmseMax{w}", q.rmse.max(), "{:.2f}")
    m(f"rsdeltaMin{w}", q.delta_K_per_min.min(), "{:.2f}"); m(f"rsdeltaMax{w}", q.delta_K_per_min.max(), "{:.2f}")
    m(f"rsTsurfMin{w}", q.T_surface_plateau.min(), "{:.0f}"); m(f"rsTsurfMax{w}", q.T_surface_plateau.max(), "{:.0f}")
    m(f"rsdTMin{w}", q.dT_centre_surface.min(), "{:.0f}"); m(f"rsdTMax{w}", q.dT_centre_surface.max(), "{:.0f}")
    m(f"rsdAICcoreLocal{w}", q.loc["local", "aic"] - q.loc["core", "aic"], "{:.0f}")
    m(f"rscutCore{w}", q.loc["core", "cut_factor_core"], "{:.0f}")
m("rsPmaxMin", RS.P_onset_max_mW.min(), "{:.0f}"); m("rsPmaxMax", RS.P_onset_max_mW.max(), "{:.0f}")
m("rsPmeanMin", RS.P_plateau_mean_mW.min(), "{:.1f}"); m("rsPmeanMax", RS.P_plateau_mean_mW.max(), "{:.1f}")
m("rsTrefMin", RS.x_Tref0.min(), "{:.0f}"); m("rsTrefMax", RS.x_Tref0.max(), "{:.0f}")
SEN = pd.read_csv(RES / "regulation_schemes_sensitivity.csv")
base = RS.set_index(["dataset", "scheme"]).rmse
m("rssensdRMSE", max(abs(r.rmse - base[(r.dataset, r.scheme)]) for _, r in SEN.iterrows()), "{:.2f}")
CHK = pd.read_csv(RES / "regulation_schemes_check.csv").iloc[0]
m("rscheckFV", CHK.max_abs_diff_K, "{:.4f}")
m("rsfloorEnd", CHK.diff_with_output_floor_at_zero_end_K, "{:.1f}")

AC = pd.read_csv(RES / "aic_autocorrelation.csv")
for ds, g in AC.groupby("dataset"):
    w = word(ds)
    m(f"rhoBest{w}", g.rho_best.iloc[0], "{:.2f}")
    m(f"nEff{w}", g.n_eff.iloc[0], "{:.0f}")
    nd = g[g.model.isin(["M0_fixed_power_kappa_free", "M1_saturated"])]
    m(f"rhoNoDriftMin{w}", nd.rho1.min(), "{:.2f}")
    m(f"rhoNoDriftMax{w}", nd.rho1.max(), "{:.2f}")
m("rhoBestMin", AC.rho_best.min(), "{:.2f}")
m("rhoBestMax", AC.rho_best.max(), "{:.2f}")
CMP = pd.read_csv(RES / "aic_comparisons.csv")
KEY = {"drift": "Drift", "ceiling": "Ceil", "fixed_power": "Fixed", "scheme_core_vs_local": "CoreLocal",
       "scheme_twozone_vs_local": "TwozoneLocal", "scheme_central_vs_local": "CentralLocal"}
for _, r in CMP.iterrows():
    k, w = KEY[r.comparison], word(r.dataset)
    fmt = "{:.0f}" if k in ("Drift", "Fixed") else "{:.1f}"
    m(f"dAICeff{k}{w}", abs(r.dAIC_eff) if k == "CentralLocal" else r.dAIC_eff, fmt)
sch = CMP[CMP.comparison.str.startswith("scheme")]
m("dAICeffSchemeMax", sch.dAIC_eff.abs().max(), "{:.1f}")
m("dAICeffSchemeSpread", max(np.ptp(np.r_[0.0, g.dAIC_eff.values]) for _, g in sch.groupby("dataset")), "{:.1f}")
HO = pd.read_csv(RES / "holdout_prediction.csv")
m("hoCut", 20, "{:.0f}")
m("hoCutMin", HO.cut_min.min(), "{:.0f}")
m("hoCutMax", HO.cut_min.max(), "{:.0f}")
for ds, g in HO.groupby("dataset"):
    w = word(ds)
    g20 = g[g.cut_min == 20]
    m(f"hoNtest{w}", g20.n_test.iloc[0], "{:.0f}")
    for _, r in g20.iterrows():
        mm = MOD[r.model]
        m(f"hoRmse{mm}{w}", r.rmse_test, "{:.2f}")
        m(f"hoBias{mm}{w}", r.bias_test, "{:+.1f}")
    dr = g[g.model.isin(["M2_saturated_drift", "M3_linear_drift_closed_form"])]
    nd = g[g.model.isin(["M0_fixed_power_kappa_free", "M1_saturated"])]
    m(f"hoDriftMin{w}", dr.rmse_test.min(), "{:.1f}"); m(f"hoDriftMax{w}", dr.rmse_test.max(), "{:.1f}")
    m(f"hoNoDriftMin{w}", nd.rmse_test.min(), "{:.1f}"); m(f"hoNoDriftMax{w}", nd.rmse_test.max(), "{:.1f}")
    m(f"hoBiasDriftMin{w}", dr.bias_test.min(), "{:+.1f}"); m(f"hoBiasDriftMax{w}", dr.bias_test.max(), "{:+.1f}")
    m(f"hoBiasNoDriftMin{w}", nd.bias_test.min(), "{:+.1f}"); m(f"hoBiasNoDriftMax{w}", nd.bias_test.max(), "{:+.1f}")

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("two_mode", ROOT / "scripts" / "26_two_mode.py")
TM = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(TM)
m("tmNshell", TM.NSHELL, "{:.0f}")
m("tmDt", TM.DT, "{:.1f}")
m("tmSpread", TM.SPREAD, "{:.1f}")
m("tmAhMax", TM.HI[1], "{:.1f}")
m("tmPhighMax", 1e3 * P.power_per_bee(TM.HI[1]), "{:.0f}")
m("tmAhWide", TM.AH_WIDE, "{:.0f}")
m("tmPhighWide", 1e3 * P.power_per_bee(TM.AH_WIDE), "{:.0f}")
m("tmTzeroMax", TM.T0_MAX, "{:.0f}")
m("tmGridPoints", len(TM.GRID_AH) * len(TM.GRID_AM) * len(TM.GRID_TS), "{:.0f}")
TF = pd.read_csv(RES / "two_mode_fits.csv")
TH = pd.read_csv(RES / "two_mode_holdout.csv")
TK = pd.read_csv(RES / "two_mode_kappa_free.csv")
TI = pd.read_csv(RES / "two_mode_inside.csv")
TC = pd.read_csv(RES / "two_mode_check.csv")
BFa = pd.read_csv(RES / "ball_fits.csv")
m("tmCheckMax", TC["diff"].abs().max(), "{:.3f}")
m("tmCheckT", TC.series.max(), "{:.0f}")
gd, sd, wd = [], [], []
for ds in ["Hosono2017_2A", "Ono1987"]:
    w = word(ds)
    base = BFa[(BFa.dataset == ds) & (BFa.model == "M1_saturated")].iloc[0]
    T_inf, kap = base.T_inf, base.kappa
    Wr = TF[(TF.dataset == ds) & (TF.version == "W")].iloc[0]
    Lr = TF[(TF.dataset == ds) & (TF.version == "L")].iloc[0]
    b_mm = Wr.r_front_end_mm
    m(f"tmRmseW{w}", Wr.rmse, "{:.2f}")
    m(f"tmRmseL{w}", Lr.rmse, "{:.2f}")
    m(f"tmTsW{w}", Wr.x_Ts, "{:.1f}")
    m(f"tmTsL{w}", Lr.x_Ts, "{:.1f}")
    m(f"tmGhW{w}", Wr.x_aH, "{:.3f}")
    m(f"tmGhL{w}", Lr.x_aH, "{:.3f}")
    m(f"tmGmW{w}", Wr.x_aM, "{:.3f}")
    m(f"tmGmL{w}", Lr.x_aM if Lr.x_aM >= 1e-3 else "$<0.001$", "{:.3f}")
    m(f"tmPmaintL{w}", Lr.P_maintain_mW if Lr.P_maintain_mW >= 0.5 else "$<0.5$", "{:.0f}")
    m(f"tmPhighW{w}", Wr.P_high_mW, "{:.0f}")
    m(f"tmPhighL{w}", Lr.P_high_mW, "{:.0f}")
    m(f"tmPmaintW{w}", Wr.P_maintain_mW, "{:.0f}")
    m(f"tmPholdW{w}", Wr.hold_needed_mW, "{:.0f}")
    m(f"tmHoldPctW{w}", 100 * Wr.P_maintain_mW / Wr.hold_needed_mW, "{:.0f}")
    m(f"tmTasymW{w}", T_inf + Wr.x_aM / kap, "{:.1f}")
    m(f"tmTau{w}", 1 / kap / 60, "{:.0f}")
    m(f"tmTswW{w}", Wr.t_switch_centre_min - Wr.x_t0 / 60, "{:.1f}")
    m(f"tmLayer{w}", b_mm - Lr.r_front_end_mm, "{:.1f}")
    q = P.rhoc * Lr.x_aH
    A2, B, Cc = P.h * q / (2 * P.k), q, -P.h * (Lr.x_Ts - T_inf)
    m(f"tmLayerAn{w}", 1e3 * (-B + np.sqrt(B * B - 4 * A2 * Cc)) / (2 * A2), "{:.1f}")
    m(f"tmFracHigh{w}", 100 * (1 - Lr.frac_switched_end), "{:.0f}")
    g = TI[TI.dataset == ds]
    late = g[g.t_s >= g.t_s.max() - 60]
    m(f"tmTcEndL{w}", late.T_centre.mean(), "{:.1f}")
    m(f"tmTsurfEndL{w}", late.T_surface.mean(), "{:.1f}")
    m(f"tmPendL{w}", late.P_mean_mW.mean(), "{:.0f}")
    for v in ["W", "L"]:
        h = TH[(TH.dataset == ds) & (TH.version == v)].iloc[0]
        m(f"tmHoRmse{v}{w}", h.rmse_test, "{:.2f}")
        m(f"tmHoBias{v}{w}", h.bias_test, "{:+.1f}")
    k = TK[TK.dataset == ds].iloc[0]
    m(f"tmKfRmse{w}", k.rmse, "{:.2f}")
    m(f"tmKfH{w}", k.h_implied, "{:.1f}")
    m(f"tmKfTau{w}", k.tau_min, "{:.0f}")
    m(f"tmGridFourty{w}", Lr.rmse_grid40u, "{:.2f}")
    m(f"tmGridHundred{w}", Lr.rmse_grid100, "{:.2f}")
    m(f"tmGridEighthundred{w}", Lr.rmse_grid800, "{:.2f}")
    gd.append(max(abs(Lr.rmse_grid40u - Lr.rmse), abs(Lr.rmse_grid100 - Lr.rmse), abs(Lr.rmse_grid800 - Lr.rmse)))
    sd.append(max(abs(Lr["rmse_spread0.1"] - Lr.rmse), abs(Lr["rmse_spread0.4"] - Lr.rmse)))
    m(f"tmSpreadLoRmse{w}", Lr["rmse_spread0.1"], "{:.2f}")
    m(f"tmSpreadHiRmse{w}", Lr["rmse_spread0.4"], "{:.2f}")
    m(f"tmWideRmseL{w}", Lr.wide_rmse, "{:.2f}")
    m(f"tmWidePhighL{w}", Lr.wide_P_high_mW, "{:.0f}")
    wd.append(Lr.rmse - Lr.wide_rmse)
m("tmGridDiffMax", np.ceil(100 * max(gd)) / 100, "{:.2f}")
m("tmSpreadDiffMax", np.ceil(100 * max(sd)) / 100, "{:.2f}")
m("tmWideGainMax", np.ceil(100 * max(max(wd), 0.0)) / 100, "{:.2f}")

rows = []
for s, f in [("ball", "hosono2017_fig2A_ball_manual.csv"), ("thorax", "hosono2017_fig2A_thorax_manual.csv")]:
    man = pd.read_csv(ROOT / "data" / "manual" / f)
    a = data.hosono("A", s)
    d = man.T_C.values - np.interp(man.t_min, a.t_min, a.T_C)
    shifts = np.linspace(-1, 1, 201)
    rms = [np.sqrt(np.mean((np.interp(man.t_min + sh, a.t_min, a.T_C) - man.T_C) ** 2)) for sh in shifts]
    i = int(np.argmin(rms))
    rows.append(dict(series=s, n_manual=len(man), median_abs=np.median(np.abs(d)), rms=np.sqrt(np.mean(d ** 2)),
                     best_shift_min=-shifts[i], rms_after_shift=rms[i]))
DC = pd.DataFrame(rows)
DC.to_csv(RES / "digitisation_check.csv", index=False)
for _, r in DC.iterrows():
    t = "Ball" if r.series == "ball" else "Thorax"
    m(f"digMed{t}", r.median_abs, "{:.2f}")
    m(f"digRms{t}", r.rms, "{:.2f}")
    m(f"digShift{t}", r.best_shift_min, "{:.2f}")
    m(f"digRmsShift{t}", r.rms_after_shift, "{:.2f}")
for p, s in [("A", "ball"), ("A", "thorax"), ("A", "air"), ("B", "ball"), ("B", "thorax"), ("C", "ball"), ("C", "thorax")]:
    m(f"npts{p}{s}", len(data.hosono(p, s)), "{:.0f}")
m("nptsOnoBall", len(data.ono("ball")), "{:.0f}")
m("TairHos", data.hosono("A", "air").T_C.mean(), "{:.1f}")
m("TairOno", data.ono("air").T_C.mean(), "{:.1f}")
m("TmaxOno", data.ono("ball").T_C.max(), "{:.1f}")

out = ROOT / "tex" / "numbers.tex"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(L) + "\n")
print(f"{len(L) - 1} macros written to {out}")
print(DC.round(3).to_string())
