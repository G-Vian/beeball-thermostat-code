import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp


def eigenvalues(b: float, Bi: float, n: int) -> np.ndarray:
    f = lambda x: x * np.cos(x) + (Bi - 1.0) * np.sin(x)
    eps = 1e-12
    roots = [brentq(f, (m - 1) * np.pi + eps, m * np.pi - eps, xtol=1e-14) for m in range(1, n + 1)]
    return np.asarray(roots) / b


def modal_constants(b: float, beta: np.ndarray):
    Phi = (np.sin(beta * b) - beta * b * np.cos(beta * b)) / beta ** 2
    Nm = b / 2.0 - np.sin(2.0 * beta * b) / (4.0 * beta)
    return Phi, Nm, Phi / Nm


def X(beta: np.ndarray, r) -> np.ndarray:
    r = np.atleast_1d(np.asarray(r, dtype=float))[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(r > 0, np.sin(beta[None, :] * r) / np.where(r > 0, r, 1.0), beta[None, :])
    return out


def theta_uniform_generation(r, t, *, b, k, h, rhoc, g, N=200, t0=0.0):
    alpha = k / rhoc
    beta = eigenvalues(b, h * b / k, N)
    _, _, C = modal_constants(b, beta)
    tt = np.clip(np.atleast_1d(np.asarray(t, float)) - t0, 0.0, None)
    lam = alpha * beta ** 2
    time_part = (g / rhoc) * (1.0 - np.exp(-np.outer(lam, tt))) / lam[:, None]
    return X(beta, r) @ (C[:, None] * time_part)


def theta_steady_uniform(r, *, b, k, h, g):
    r = np.asarray(r, float)
    return g * (b ** 2 - r ** 2) / (6.0 * k) + g * b / (3.0 * h)


def theta_linear_thermostat(r, t, *, b, k, h, rhoc, mu, theta_ref0, delta=0.0, N=200, t0=0.0):
    alpha = k / rhoc
    beta = eigenvalues(b, h * b / k, N)
    _, _, C = modal_constants(b, beta)
    tt = np.clip(np.atleast_1d(np.asarray(t, float)) - t0, 0.0, None)
    s = alpha * beta ** 2 + mu
    E = 1.0 - np.exp(-np.outer(s, tt))
    a = C[:, None] * mu * (theta_ref0 * E / s[:, None] - delta * (tt[None, :] / s[:, None] - E / s[:, None] ** 2))
    return X(beta, r) @ a


def theta_steady_linear_thermostat(r, *, b, k, h, mu, alpha, theta_ref):
    r = np.atleast_1d(np.asarray(r, float))
    z = np.sqrt(mu / alpha)
    A = -h * theta_ref * b ** 2 / (k * (z * b * np.cosh(z * b) - np.sinh(z * b)) + h * b * np.sinh(z * b))
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.where(r > 0, np.sinh(z * r) / np.where(r > 0, r, 1.0), z)
    return theta_ref + A * prof


def sphere_fv(t_eval, *, b, k, h, rhoc, g_func, n=60, theta0=0.0, rtol=1e-8, atol=1e-8):
    dr = b / n
    rf = np.linspace(0.0, b, n + 1)
    rc = 0.5 * (rf[:-1] + rf[1:])
    V = 4.0 / 3.0 * np.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
    A = 4.0 * np.pi * rf ** 2
    G_in = k * A[1:-1] / dr
    G_out = 1.0 / (0.5 * dr / (k * A[-1]) + 1.0 / (h * A[-1]))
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
