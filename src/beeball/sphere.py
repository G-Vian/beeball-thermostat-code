"""Transient conduction in a sphere with volumetric generation and a Robin
boundary condition: eigenfunction series (finite integral transform) and a
finite-volume solver used to verify them.

Problem (theta = T - T_inf):
    rho c d(theta)/dt = k r^-2 d/dr (r^2 d(theta)/dr) + g(r, t, theta),   0 <= r < b
    -k d(theta)/dr = h theta                                           at r = b
    theta(r, 0) = 0

Eigenfunctions X_m(r) = sin(beta_m r)/r, with beta_m b cot(beta_m b) = 1 - Bi.
Norm N_m = int_0^b r^2 X_m^2 dr = b/2 - sin(2 beta_m b)/(4 beta_m).
Projection of a uniform field: Phi_m = int_0^b r^2 X_m dr = (sin beta_m b - beta_m b cos beta_m b)/beta_m^2.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp


# ----------------------------------------------------------------------------- eigenproblem
def eigenvalues(b: float, Bi: float, n: int) -> np.ndarray:
    """First n roots beta_m of x cos x + (Bi - 1) sin x = 0, x = beta b.

    The m-th root lies in ((m-1) pi, m pi) for Bi > 0.
    """
    f = lambda x: x * np.cos(x) + (Bi - 1.0) * np.sin(x)
    eps = 1e-12
    roots = [brentq(f, (m - 1) * np.pi + eps, m * np.pi - eps, xtol=1e-14) for m in range(1, n + 1)]
    return np.asarray(roots) / b


def modal_constants(b: float, beta: np.ndarray):
    """Return Phi_m, N_m and C_m = Phi_m / N_m."""
    Phi = (np.sin(beta * b) - beta * b * np.cos(beta * b)) / beta ** 2
    Nm = b / 2.0 - np.sin(2.0 * beta * b) / (4.0 * beta)
    return Phi, Nm, Phi / Nm


def X(beta: np.ndarray, r) -> np.ndarray:
    """Eigenfunctions sin(beta r)/r, with the limit beta at r = 0. Shape (len(r), len(beta))."""
    r = np.atleast_1d(np.asarray(r, dtype=float))[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(r > 0, np.sin(beta[None, :] * r) / np.where(r > 0, r, 1.0), beta[None, :])
    return out


# ----------------------------------------------------------------------------- series solutions
def theta_uniform_generation(r, t, *, b, k, h, rhoc, g, N=200, t0=0.0):
    """Excess temperature for a constant uniform source g (W/m^3) switched on at t0.

    theta(r,t) = sum_m C_m X_m(r) (g/rhoc) (1 - exp(-alpha beta_m^2 (t-t0))) / (alpha beta_m^2).
    Converges like sum m^-2 at the centre (theta formulation); returns array (len(r), len(t)).
    """
    alpha = k / rhoc
    beta = eigenvalues(b, h * b / k, N)
    _, _, C = modal_constants(b, beta)
    tt = np.clip(np.atleast_1d(np.asarray(t, float)) - t0, 0.0, None)
    lam = alpha * beta ** 2
    time_part = (g / rhoc) * (1.0 - np.exp(-np.outer(lam, tt))) / lam[:, None]  # (N, nt)
    return X(beta, r) @ (C[:, None] * time_part)


def theta_steady_uniform(r, *, b, k, h, g):
    """Steady profile for uniform g: g(b^2-r^2)/(6k) + g b/(3h)."""
    r = np.asarray(r, float)
    return g * (b ** 2 - r ** 2) / (6.0 * k) + g * b / (3.0 * h)


def theta_linear_thermostat(r, t, *, b, k, h, rhoc, mu, theta_ref0, delta=0.0, N=200, t0=0.0):
    """Local proportional thermostat g = lambda (T_ref(t) - T), mu = lambda/(rho c).

    T_ref(t) = T_ref0 - delta (t - t0) for t >= t0 (theta_ref0 = T_ref0 - T_inf, delta in K/s).
    The PDE stays linear: each mode obeys a' = -(alpha beta^2 + mu) a + C mu theta_ref(t), so

      a_m(t') = C_m mu [ theta_ref0 (1 - e^{-s t'})/s - delta ( t'/s - (1 - e^{-s t'})/s^2 ) ],
      s = alpha beta_m^2 + mu,   t' = t - t0.
    """
    alpha = k / rhoc
    beta = eigenvalues(b, h * b / k, N)
    _, _, C = modal_constants(b, beta)
    tt = np.clip(np.atleast_1d(np.asarray(t, float)) - t0, 0.0, None)
    s = alpha * beta ** 2 + mu
    E = 1.0 - np.exp(-np.outer(s, tt))
    a = C[:, None] * mu * (theta_ref0 * E / s[:, None] - delta * (tt[None, :] / s[:, None] - E / s[:, None] ** 2))
    return X(beta, r) @ a


def theta_steady_linear_thermostat(r, *, b, k, h, mu, alpha, theta_ref):
    """Closed-form steady state of the linear thermostat (delta = 0).

    theta = theta_ref + A sinh(zeta r)/r, zeta^2 = mu/alpha,
    A = - h theta_ref b^2 / [k (zeta b cosh zeta b - sinh zeta b) + h b sinh zeta b].
    """
    r = np.atleast_1d(np.asarray(r, float))
    z = np.sqrt(mu / alpha)
    A = -h * theta_ref * b ** 2 / (k * (z * b * np.cosh(z * b) - np.sinh(z * b)) + h * b * np.sinh(z * b))
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.where(r > 0, np.sinh(z * r) / np.where(r > 0, r, 1.0), z)
    return theta_ref + A * prof


# ----------------------------------------------------------------------------- finite volumes
def sphere_fv(t_eval, *, b, k, h, rhoc, g_func, n=60, theta0=0.0, rtol=1e-8, atol=1e-8):
    """Finite-volume solution with a general source g_func(t, r_c, theta) -> W/m^3.

    Uniform shells; the centre value is extrapolated as (9 theta_1 - theta_2)/8
    (quadratic in r with zero slope at r = 0). Returns (theta_centre(t), theta_cells(t), r_c).
    """
    dr = b / n
    rf = np.linspace(0.0, b, n + 1)
    rc = 0.5 * (rf[:-1] + rf[1:])
    V = 4.0 / 3.0 * np.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
    A = 4.0 * np.pi * rf ** 2
    G_in = k * A[1:-1] / dr                                   # conductance between cells i and i+1
    G_out = 1.0 / (0.5 * dr / (k * A[-1]) + 1.0 / (h * A[-1]))  # half cell + surface film
    C = rhoc * V

    def rhs(t, th):
        q = np.zeros_like(th)
        flux = G_in * (th[1:] - th[:-1])
        q[:-1] += flux
        q[1:] -= flux
        q[-1] -= G_out * th[-1]
        return (q + g_func(t, rc, th) * V) / C

    th0 = np.full(n, theta0, dtype=float)
    sol = solve_ivp(rhs, (0.0, float(np.max(t_eval))), th0, t_eval=t_eval, method="BDF",
                    rtol=rtol, atol=atol, max_step=5.0)
    th = sol.y
    centre = (9.0 * th[0] - th[1]) / 8.0
    return centre, th, rc
