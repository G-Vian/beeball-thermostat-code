"""Least-squares helpers: multi-start fitting, information criteria, standard errors."""
import numpy as np
from scipy.optimize import least_squares


def fit_multistart(residual_fn, names, lo, hi, x0_list=None, n_random=12, seed=1, **kw):
    """Minimise sum(residual_fn(x)^2) within bounds from several starts; return a result dict."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    rng = np.random.default_rng(seed)
    starts = list(x0_list or [])
    starts += [lo + rng.random(len(lo)) * (hi - lo) for _ in range(n_random)]
    best = None
    opts = dict(method="trf", diff_step=1e-3, x_scale="jac", max_nfev=4000)
    opts.update(kw)
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, float), lo + 1e-12 * (hi - lo), hi - 1e-12 * (hi - lo))
        try:
            r = least_squares(residual_fn, x0, bounds=(lo, hi), **opts)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return summarise(best, names, lo, hi)


def summarise(r, names, lo=None, hi=None):
    res = r.fun
    n, p = res.size, r.x.size
    rss = float(np.sum(res ** 2))
    sigma2 = rss / max(n - p, 1)
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * sigma2
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    at_bound = []
    if lo is not None:
        tol = 1e-6 * (np.asarray(hi) - np.asarray(lo))
        at_bound = [nm for nm, x, l, h in zip(names, r.x, lo, hi) if (x - l) < tol[names.index(nm)] or (h - x) < tol[names.index(nm)]]
    return dict(x=dict(zip(names, r.x)), se=dict(zip(names, se)), n=n, p=p, rss=rss,
                rmse=float(np.sqrt(rss / n)), aic=float(n * np.log(rss / n) + 2 * p),
                bic=float(n * np.log(rss / n) + p * np.log(n)), at_bound=at_bound, raw=r)
