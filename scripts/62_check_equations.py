import re as regex
import sys
from pathlib import Path

from sympy import (Eq, Function, Integral, N, Rational, Symbol, cos, cosh, diff, exp, expand, expand_log, expand_trig,
                   integrate, limit, log, oo, pi, series, simplify, sin, sinh, solve, sqrt, symbols, tan, together)

ROOT = Path(__file__).resolve().parents[1]

RESULTS = []


def check(section, description, condition):
    passed = bool(condition)
    RESULTS.append((section, description, passed))
    print(f"  {'PASS' if passed else 'FAIL'}  [{section:>4}]  {description}")


def is_zero(expr):
    expr = simplify(expr)
    return expr == 0 or simplify(expand(expr.rewrite(exp))) == 0


def heading(title):
    print(f"\n{title}\n{'-' * len(title)}")


r, b, k, h, rho_c, g, t, u, s, mu, kappa, a, delta, m_b, c, x, zeta, q = symbols(
    "r b k h rho_c g t u s mu kappa a delta m_b c x zeta q", positive=True)
T_inf, T_init, T_ref, T_1 = symbols("T_inf T_init T_ref T_1", real=True)
alpha = k / rho_c
Bi = h * b / k
H = (Bi - 1) / b
beta = x / b


def on_root(expr):
    expr = expand(expand_trig(expr)).subs(cos(x), (1 - Bi) * sin(x) / x)
    expr = expand(expr)
    return simplify(expr.subs(sin(x) ** 2, x ** 2 / (x ** 2 + (1 - Bi) ** 2)))


def appendix_A():
    heading("A  Conducting ball: series solution")
    U = Function("U")(r, t)
    check("A", "U = r*theta turns the sphere equation into the slab equation",
          is_zero(r * (alpha / r ** 2 * diff(r ** 2 * diff(U / r, r), r)) - alpha * diff(U, r, 2)))
    th_b, dth = symbols("th_b dth")
    check("A", "U' + H U = 0 is equivalent to -k theta' = h theta at r = b",
          is_zero((th_b + b * dth + H * b * th_b).subs(dth, -h * th_b / k)))
    check("A", "eigenvalues: psi' + H psi = 0  <=>  x cot x = 1 - Bi",
          is_zero((beta * cos(x) + H * sin(x)) - sin(x) / b * (x * cos(x) / sin(x) - (1 - Bi))))
    check("A", "x cot x decreases: derivative = (sin 2x - 2x) / (2 sin^2 x)",
          is_zero(diff(x * cos(x) / sin(x), x) - (sin(2 * x) - 2 * x) / (2 * sin(x) ** 2)))
    e, B = symbols("e B", positive=True)
    d = (B - 1) * e
    check("A", "asymptotic form of x_m, error O(m^-3)",
          series(-(1 / e + d) * tan(d) - (1 - B), e, 0, 2).removeO() == 0)
    N1 = integrate(sin(beta * r) ** 2, (r, 0, b))
    check("A", "N_m, first form", is_zero(N1 - (b / 2 - sin(2 * x) / (4 * beta))))
    check("A", "N_m, second form", on_root(N1 - (b * (beta ** 2 + H ** 2) + H) / (2 * (beta ** 2 + H ** 2))) == 0)
    Phi = integrate(r * sin(beta * r), (r, 0, b))
    check("A", "Phi_m, first form", is_zero(Phi - (sin(x) - x * cos(x)) / beta ** 2))
    check("A", "Phi_m, second form", on_root(Phi - Bi * sin(x) / beta ** 2) == 0)
    p, n_ = symbols("p n", positive=True)
    pm, pn, HH = symbols("pm pn HH")
    wronskian = (sin(p * r) * diff(sin(n_ * r), r) - sin(n_ * r) * diff(sin(p * r), r)) / (p ** 2 - n_ ** 2)
    check("A", "orthogonality of the modes",
          is_zero(diff(wronskian, r) - sin(p * r) * sin(n_ * r)) and is_zero(pm * (-HH * pn) - pn * (-HH * pm)))
    T_b = Symbol("T_b")
    check("A", "boundary term in the absolute temperature = b h T_inf / k",
          is_zero(T_b - b * h / k * (T_b - T_inf) + H * b * T_b - b * h * T_inf / k))
    G = Function("G")
    lam = Symbol("lam", positive=True)
    mode = exp(-lam * t) * Integral(exp(lam * u) * G(u), (u, 0, t)) / rho_c
    check("A", "solution of each mode (convolution)", is_zero(diff(mode, t) + lam * mode - G(t) / rho_c))
    ss = g * (b ** 2 - r ** 2) / (6 * k) + g * b / (3 * h)
    check("A", "steady state: heat equation", is_zero(k / r ** 2 * diff(r ** 2 * diff(ss, r), r) + g))
    check("A", "steady state: boundary condition", is_zero(-k * diff(ss, r).subs(r, b) - h * ss.subs(r, b)))
    check("A", "surface/centre ratio = 1/(1 + Bi/2)", is_zero(ss.subs(r, b) / ss.subs(r, 0) - 1 / (1 + Bi / 2)))
    check("A", "conduction fraction omega_c", is_zero(g * b ** 2 / (6 * k) / ss.subs(r, 0) - (Bi / 2) / (1 + Bi / 2)))
    check("A", "series = steady state (projection on each mode)",
          on_root(integrate(expand(ss * r * sin(beta * r)), (r, 0, b)) - g / k * Phi / beta ** 2) == 0)
    check("A", "term of the series at the centre = (g b^2/k) 2 Bi sin(x)/x^3 * (b/2)/N",
          on_root(g / k * Phi * beta / beta ** 2 - (g * b ** 2 / k) * 2 * Bi * sin(x) / x ** 3 * (b / 2)) == 0)
    return ss, Phi


def appendix_B(ss):
    heading("B  Single-temperature ball")
    check("B", "energy balance: area/volume = 3/b", is_zero(4 * pi * b ** 2 / (Rational(4, 3) * pi * b ** 3) - 3 / b))
    rho_bulk = Symbol("rho_bulk", positive=True)
    check("B", "power per bee P = c m_b g/(rho c)", is_zero(g / (rho_bulk / m_b) - c * m_b * g / (rho_bulk * c)))
    T_fixed = T_inf + (T_init - T_inf) * exp(-kappa * t) + a / kappa * (1 - exp(-kappa * t))
    check("B", "fixed output: differential equation", is_zero(diff(T_fixed, t) - (a - kappa * (T_fixed - T_inf))))
    check("B", "fixed output: initial value", is_zero(T_fixed.subs(t, 0) - T_init))
    E1 = (a / kappa - (T_1 - T_inf)) / (a / kappa - (T_init - T_inf))
    check("B", "time t'_1 to reach T_1", is_zero(T_inf + (T_init - T_inf) * E1 + a / kappa * (1 - E1) - T_1))
    S = mu + kappa
    T_star = (mu * T_ref + kappa * T_inf) / S
    T_closed = T_star + (T_init - T_star) * exp(-S * t) - mu * delta / S * (t - (1 - exp(-S * t)) / S)
    check("B", "closed form with drift: differential equation",
          is_zero(diff(T_closed, t) - (mu * (T_ref - delta * t - T_closed) - kappa * (T_closed - T_inf))))
    check("B", "closed form with drift: initial value", is_zero(T_closed.subs(t, 0) - T_init))
    check("B", "T* lies below the set point by kappa (T_ref - T_inf)/s",
          is_zero(T_ref - T_star - kappa * (T_ref - T_inf) / S))
    late = T_star - mu * delta / S * t + mu * delta / S ** 2
    check("B", "late straight line and cooling rate mu delta/s",
          is_zero(T_closed - late - (T_init - T_star - mu * delta / S ** 2) * exp(-S * t)))
    output = mu * (T_ref - delta * t - late)
    check("B", "output > 0  <=>  T_ref - T_inf > mu delta/(kappa s)",
          is_zero(output - mu * kappa / S * ((T_ref - delta * t - T_inf) - mu * delta / (kappa * S))))
    check("B", "after leaving the ceiling, T' + mu delta/s decays as exp(-s t)",
          is_zero((diff(T_closed, t) + mu * delta / S) - (diff(T_closed, t).subs(t, 0) + mu * delta / S) * exp(-S * t)))
    check("B", "centre excess of a fixed output = a [b^2/(6 alpha) + 1/kappa]",
          is_zero(ss.subs(r, 0).subs(g, a * rho_c) - a * (b ** 2 / (6 * alpha) + b * rho_c / (3 * h))))
    xi = Symbol("xi", positive=True)
    omega_c = (Bi / 2) / (1 + Bi / 2)
    centre = ss.subs(r, 0)
    check("B", "size scaling of the centre excess", is_zero(centre.subs(b, xi * b) / centre - ((1 - omega_c) * xi + omega_c * xi ** 2)))
    N_bees = Symbol("N", positive=True)
    check("B", "spread between balls = (1/3) SD(N)/N", is_zero(diff(log(N_bees ** Rational(1, 3)), N_bees) - 1 / (3 * N_bees)))
    return S, T_star, T_closed


def appendix_C(Phi):
    heading("C  Local thermostat")
    xx = zeta * b
    D = xx * cosh(xx) - sinh(xx) + Bi * sinh(xx)
    theta_ref = Symbol("theta_ref", positive=True)
    profile = theta_ref * (1 - h * b ** 2 / (k * (xx * cosh(xx) - sinh(xx)) + h * b * sinh(xx)) * sinh(zeta * r) / r)
    check("C", "steady profile: equation", is_zero(diff(r ** 2 * diff(profile, r), r) / r ** 2 - zeta ** 2 * (profile - theta_ref)))
    check("C", "steady profile: boundary condition", is_zero(-k * diff(profile, r).subs(r, b) - h * profile.subs(r, b)))
    c0 = limit(sinh(zeta * r) / r, r, 0)
    centre = theta_ref * (1 - h * b ** 2 / (k * (xx * cosh(xx) - sinh(xx)) + h * b * sinh(xx)) * c0)
    check("C", "excess at the centre", is_zero(centre / theta_ref - (1 - Bi * xx / D)))
    check("C", "excess at the surface", is_zero(profile.subs(r, b) / theta_ref - (xx * cosh(xx) - sinh(xx)) / D))
    y, B = symbols("y B", positive=True)
    DD = y * cosh(y) - sinh(y) + B * sinh(y)
    surface_ratio = (y * cosh(y) - sinh(y)) / DD
    small = series(y * cosh(y) - sinh(y), y, 0, 6).removeO() / series(DD - B * y, y, 0, 6).removeO()
    check("C", "small Theta limit: 1/(1 + Bi/2)", is_zero(limit(small, y, 0) - 1 / (1 + B / 2)))
    E = Symbol("E", positive=True)
    check("C", "large Theta limit: (x - 1)/(x - 1 + Bi)",
          is_zero(surface_ratio.subs({cosh(y): E / 2, sinh(y): E / 2}) - (y - 1) / (y - 1 + B)))
    check("C", "output surface/centre = sinh(x)/x", is_zero((sinh(xx) / b) / c0 - sinh(xx) / xx))
    mode = mu * Phi * (theta_ref * (1 - exp(-s * t)) / s - delta * (t / s - (1 - exp(-s * t)) / s ** 2))
    check("C", "mode with drifting set point: differential equation",
          is_zero(diff(mode, t) + s * mode - mu * (theta_ref - delta * t) * Phi) and mode.subs(t, 0) == 0)
    Z = Symbol("Z", positive=True)
    I1 = (beta * (-cos(x)) * sinh(Z * b) + Z * sin(x) * cosh(Z * b)) / (Z ** 2 + beta ** 2)
    antiderivative = (-beta * cos(beta * r) * sinh(Z * r) + Z * sin(beta * r) * cosh(Z * r)) / (Z ** 2 + beta ** 2)
    check("C", "auxiliary integral", is_zero(diff(antiderivative, r) - sinh(Z * r) * sin(beta * r)))
    projection = Phi - h * b ** 2 / (k * (Z * b * cosh(Z * b) - sinh(Z * b)) + h * b * sinh(Z * b)) * I1
    check("C", "series = steady profile (projection on each mode)",
          on_root(together(projection - Z ** 2 * Phi / (beta ** 2 + Z ** 2))) == 0)


def appendix_D():
    heading("D  Hornet")
    gg = Function("g")
    T_env, q_ = Function("T_env"), Function("q")
    T_V0 = Symbol("T_V0")
    T_V = exp(-gg(t)) * (exp(gg(0)) * T_V0 + Integral(exp(gg(u)) * (T_env(u) * diff(gg(u), u) + q_(u)), (u, 0, t)))
    check("D", "solution for the hornet with a time-varying tau(t)",
          is_zero(diff(T_V, t) - ((T_env(t) - T_V) * diff(gg(t), t) + q_(t))))
    w = exp(gg(u) - gg(t))
    check("D", "the weights sum to one",
          is_zero(w.subs(u, 0) + (w.subs(u, t) - w.subs(u, 0)) - 1) and is_zero(diff(w, u) - w * diff(gg(u), u)))
    A, sigma = symbols("A sigma", positive=True)
    check("D", "energy of the burst = A sigma sqrt(2 pi)",
          is_zero(integrate(A * exp(-u ** 2 / (2 * sigma ** 2)), (u, -oo, oo)) - A * sigma * sqrt(2 * pi)))


def appendix_G():
    heading("G  Model comparison")
    RSS, n = symbols("RSS n", positive=True)
    v = Symbol("v", positive=True)
    loglik = -n / 2 * log(2 * pi * v) - RSS / (2 * v)
    check("G", "AIC = n ln(RSS/n) + 2p, up to a constant",
          is_zero(diff(loglik, v).subs(v, RSS / n))
          and is_zero(expand_log(-2 * loglik.subs(v, RSS / n) - n * log(RSS / n) - n * log(2 * pi) - n, force=True)))
    rho = Symbol("rho", positive=True)

    def variance_factor(nn):
        return 1 + 2 * (rho / (1 - rho) - rho / (nn * (1 - rho) ** 2))

    exact = all(abs(N((1 + 2 * sum((1 - Rational(j, 200)) * rr ** j for j in range(1, 200)))
                      - variance_factor(200).subs(rho, rr))) < 1e-9
                for rr in (Rational(1, 2), Rational(3, 5), Rational(3, 4)))
    check("G", "n_eff = n (1 - rho)/(1 + rho)", exact and is_zero(limit(variance_factor(n), n, oo) - (1 + rho) / (1 - rho)))


def appendix_I():
    heading("I  Two-mode heating rule")
    theta_th, t_s = symbols("theta_th t_s", positive=True)
    T2 = theta_th * exp(-kappa * (t - t_s)) + a / kappa * (1 - exp(-kappa * (t - t_s)))
    check("I", "two modes: differential equation and value at the switch",
          is_zero(diff(T2, t) - a + kappa * T2) and is_zero(T2.subs(t, t_s) - theta_th))
    d_c, theta_M = symbols("d_c theta_M", positive=True)
    Q = rho_c * a
    depth_profile = theta_M - Q * r ** 2 / (2 * k)
    check("I", "thickness of the outer layer",
          is_zero((h * depth_profile.subs(r, d_c) - Q * d_c) - (h * theta_M - (Q * d_c + h * Q * d_c ** 2 / (2 * k))))
          and is_zero(-k * diff(depth_profile, r).subs(r, d_c) - Q * d_c) and is_zero(k * diff(depth_profile, r, 2) + Q))


def appendix_J():
    heading("J  On-off bees")
    vartheta = Symbol("vartheta", real=True)
    F = (vartheta - (T_ref - a / mu)) / (a / mu)
    check("J", "uniform switch-off temperatures reproduce the proportional law",
          is_zero(a * (1 - F) - mu * (T_ref - vartheta)) and F.subs(vartheta, T_ref) == 1 and is_zero(F.subs(vartheta, T_ref - a / mu)))
    Hh, eta_T, tau_e, nu, phi, chi, v, theta = symbols("H_ eta_T tau_e nu varphi chi v theta", positive=True)
    dH = -Hh / tau_e + eta_T * v
    check("J", "v = chi/tau_e + chi dlnH/dt", is_zero(v - (Hh / eta_T / tau_e + Hh / eta_T * dH / Hh)))
    check("J", "g/(rho c) = mu chi", is_zero(a * Hh / nu - (a * eta_T / nu) * (Hh / eta_T)))
    nu_t, theta_t = Function("nu")(t), Function("theta")(t)
    dlnphi = diff(log(kappa * nu_t ** Rational(-1, 3) * theta_t / a), t)
    dlnphi = simplify(dlnphi.subs({diff(nu_t, t): -nu_t * phi / tau_e, diff(theta_t, t): -v}).subs(theta_t, theta))
    check("J", "dln(phi)/dt = phi/(3 tau_e) - v/theta", is_zero(dlnphi - (phi / (3 * tau_e) - v / theta)))
    V_leave = solve(Eq(v, chi / tau_e + chi * (-phi / tau_e + phi / (3 * tau_e) - v / theta)), v)[0]
    check("J", "cooling rate (exhausted bees leave)", is_zero(V_leave - chi * (1 - 2 * phi / 3) / (tau_e * (1 + chi / theta))))
    V_stay = solve(Eq(v, chi / tau_e + chi * (-v / theta)), v)[0]
    check("J", "cooling rate (exhausted bees stay)", is_zero(V_stay - chi / (tau_e * (1 + chi / theta))))
    check("J", "radius b nu^(1/3) and loss rate kappa nu^(-1/3)",
          is_zero(3 * h / (b * nu ** Rational(1, 3) * rho_c) - 3 * h / (b * rho_c) * nu ** Rational(-1, 3)))
    check("J", "equivalent drift delta of the set point",
          is_zero(solve(Eq(delta / (1 + kappa / mu), V_leave.subs(theta, chi * mu / kappa)), delta)[0] - chi / tau_e * (1 - 2 * phi / 3)))
    return V_leave, chi, phi, tau_e, theta


def appendix_K():
    heading("K  Units in the table of symbols")
    m, sec, J, K = symbols("m sec J K_unit", positive=True)
    unit_X = 1 / m
    unit_N = unit_X ** 2 * m ** 2 * m
    unit_Phi = unit_X * m ** 2 * m
    check("K", "N_m in m, Phi_m in m^2, C_m in m", unit_N == m and unit_Phi == m ** 2 and unit_Phi / unit_N == m)
    check("K", "theta_m in K m^2, g_m in W/m", K * unit_X * m ** 3 == K * m ** 2 and J / sec / m ** 3 * unit_X * m ** 3 == J / sec / m)


def numbers_of_the_text(numbers_tex, S, T_closed):
    heading(f"num  Numbers of the text (from {numbers_tex})")
    macros = dict(regex.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", Path(numbers_tex).read_text(encoding="utf-8")))

    def against_macro(name, value, macro):
        if macro not in macros:
            check("num", f"{name}: macro \\{macro} missing", False)
            return
        printed = macros[macro].replace(",", "")
        decimals = len(printed.split(".")[1]) if "." in printed else 0
        check("num", f"{name}: {float(value):.4g} (text {printed})", abs(float(value) - float(printed)) <= 0.51 * 10 ** -decimals)

    def against_value(name, value, target, tol):
        check("num", f"{name}: {float(value):.4g} (text {target})", abs(float(value) - target) <= tol)

    radius = {"Hos": Rational(3, 100), "Ono": Rational(255, 10000)}
    k_, h_, rc_ = Rational(1, 5), 11, 360 * 3340
    against_macro("kappa x 1e4 (1/s)", 3 * h_ / (radius["Hos"] * rc_) * 10 ** 4, "kappaball")
    against_macro("Bi", h_ * radius["Hos"] / k_, "Biot")
    against_macro("alpha x 1e7 (m^2/s)", k_ / rc_ * 10 ** 7, "alphaball")
    against_macro("surface/centre ratio, no regulation", 1 / (1 + h_ * radius["Hos"] / k_ / 2), "ratioUnreg")
    against_macro("1/kappa (min)", radius["Hos"] * rc_ / (3 * h_) / 60, "tauintact")
    for rec in ("Hos", "Ono"):
        mu_ = float(macros["muStwo" + rec])
        X_ = float(radius[rec]) * (mu_ * rc_ / float(k_)) ** 0.5
        B_ = h_ * float(radius[rec]) / float(k_)
        den = X_ * cosh(X_) - sinh(X_) + B_ * sinh(X_)
        centre, surface = 1 - B_ * X_ / den, (X_ * cosh(X_) - sinh(X_)) / den
        against_macro(f"ell (mm), {rec}", 1000 * float(radius[rec]) / X_, "ellStwo" + rec)
        against_macro(f"Theta, {rec}", X_ ** 2, "ThetaStwo" + rec)
        against_macro(f"surface/centre ratio, {rec}", N(surface / centre), "ratioStwo" + rec)

    cases = (("Hos", "Mtwo", float(macros["aMtwoHos"]), 21.8, 73, 31.6, 1.02, 0.086, 5.6, 5.9),
             ("Ono", "Mthree", 0.2, 25.0, 65, 33.3, 2.18, 0.080, 6.9, 7.3))
    for rec, model, a_, air, t0_, t_end, chi_text, phi_text, tau_leave_text, tau_stay_text in cases:
        kappa_ = float(3 * h_ / (radius[rec] * rc_))
        mu_ = float(macros["mu" + model + rec])
        delta_ = float(macros["delta" + model + rec])
        cooling = mu_ * delta_ / (mu_ + kappa_)
        t1, t2 = 600 - t0_, t_end * 60 - t0_
        curve = T_closed.subs({mu: mu_, kappa: kappa_, delta: delta_, T_ref: float(macros["Tref" + model + rec]),
                               T_inf: air, T_init: air})
        theta_mean = float(integrate(curve, (t, t1, t2)) / (t2 - t1)) - air
        if rec == "Hos":
            against_value(f"mean theta on the plateau, {rec}", theta_mean, 20.8, 0.06)
        chi_ = (kappa_ * theta_mean - cooling) / mu_
        phi_ = (kappa_ * theta_mean - cooling) / a_
        against_value(f"chi, {rec}", chi_, chi_text, 0.03)
        against_value(f"varphi, {rec}", phi_, phi_text, 0.001)
        tau_stay = chi_ / (cooling * (1 + chi_ / theta_mean)) / 60
        against_value(f"tau_e, bees leave (min), {rec}", tau_stay * (1 - 2 * phi_ / 3), tau_leave_text, 0.06)
        against_value(f"tau_e, bees stay (min), {rec}", tau_stay, tau_stay_text, 0.06)


def wrong_formulas_are_rejected(ss, Phi, S, T_star, V_leave, chi, phi, tau_e, theta):
    heading("test  The checker rejects wrong formulas")
    wrong_closed = T_star + (T_init - T_star) * exp(-S * t) - mu * delta / S * (t + (1 - exp(-S * t)) / S)
    wrong = [diff(wrong_closed, t) - (mu * (T_ref - delta * t - wrong_closed) - kappa * (wrong_closed - T_inf)),
             ss.subs(r, b) / ss.subs(r, 0) - 1 / (1 + Bi / 3),
             V_leave - chi * (1 - phi / 3) / (tau_e * (1 + chi / theta))]
    check("test", "4 formulas that are wrong on purpose are rejected",
          not any(is_zero(w) for w in wrong) and on_root(Phi - 2 * Bi * sin(x) / beta ** 2) != 0)


def main():
    if len(sys.argv) > 1:
        numbers_tex = Path(sys.argv[1])
    else:
        numbers_tex = next((p for p in (ROOT / "tex" / "numbers.tex", Path("numbers.tex")) if p.exists()), None)
    if numbers_tex is None or not numbers_tex.exists():
        sys.exit("numbers.tex not found: run scripts/60_numbers_tex.py first, or give its path as an argument")

    print("Symbolic check of the equations of the manuscript")
    ss, Phi = appendix_A()
    S, T_star, T_closed = appendix_B(ss)
    appendix_C(Phi)
    appendix_D()
    appendix_G()
    appendix_I()
    V_leave, chi, phi, tau_e, theta = appendix_J()
    appendix_K()
    numbers_of_the_text(numbers_tex, S, T_closed)
    wrong_formulas_are_rejected(ss, Phi, S, T_star, V_leave, chi, phi, tau_e, theta)

    print("\nSummary")
    print("-------")
    sections = list(dict.fromkeys(sec for sec, _, _ in RESULTS))
    for sec in sections:
        rows = [ok for s_, _, ok in RESULTS if s_ == sec]
        print(f"  {sec:>4}: {sum(rows):3d} of {len(rows):3d} passed")
    passed = sum(ok for _, _, ok in RESULTS)
    print(f"  total: {passed} of {len(RESULTS)} checks passed")
    failed = [f"[{s_}] {d}" for s_, d, ok in RESULTS if not ok]
    if failed:
        print("\nFailed:\n  " + "\n  ".join(failed))
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
