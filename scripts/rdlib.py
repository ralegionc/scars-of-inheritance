"""Shared border-regression code (round 1 and round 2 use the same estimator)."""
import numpy as np
import pandas as pd


def design(df, h, c=0.0, extra=()):
    x = (df.d.values - c) / 1000.0  # km
    m = np.abs(x) <= h / 1000.0
    sub = df[m]
    x = x[m]
    T = (x > 0).astype(float)
    cols = [np.ones_like(x), T, x, T * x, (sub.elev_mean.values - 200) / 100]
    names = ["const", "jump", "x", "Tx", "elev"]
    for e in extra:
        v = sub[e].values
        cols.append(np.nan_to_num(v, nan=np.nanmean(v))); names.append(e)
    segs = pd.get_dummies(sub.seg, drop_first=True, dtype=float)
    X = np.column_stack(cols + [segs.values]) if segs.shape[1] else np.column_stack(cols)
    w = 1 - np.abs(x) / (h / 1000.0)
    return sub, X, w


def blocks(sub, X, w, y):
    """Per-municipality X'WX and X'Wy so fits and bootstraps are cheap."""
    g = pd.factorize(sub.AGS.values)[0]
    G, k = g.max() + 1, X.shape[1]
    XtWX = np.zeros((G, k, k)); XtWy = np.zeros((G, k))
    Xw = X * w[:, None]
    for j in range(G):
        idx = g == j
        XtWX[j] = Xw[idx].T @ X[idx]
        XtWy[j] = Xw[idx].T @ y[idx]
    return g, XtWX, XtWy


def fit(sub, X, w, y):
    keep = np.isfinite(y)
    sub, X, w, y = sub[keep], X[keep], w[keep], y[keep]
    g, XtWX, XtWy = blocks(sub, X, w, y)
    M = XtWX.sum(0)
    beta = np.linalg.lstsq(M, XtWy.sum(0), rcond=None)[0]
    e = y - X @ beta
    S = np.zeros_like(M)
    for j in range(g.max() + 1):
        idx = g == j
        s = (X[idx] * (w[idx] * e[idx])[:, None]).sum(0)
        S += np.outer(s, s)
    G, n, k = g.max() + 1, len(y), X.shape[1]
    Minv = np.linalg.pinv(M)
    V = Minv @ S @ Minv * G / (G - 1) * (n - 1) / (n - k)
    se = np.sqrt(V[1, 1])
    return dict(jump=float(beta[1]), se=float(se), lo=float(beta[1] - 1.96 * se), hi=float(beta[1] + 1.96 * se),
                n=int(n), n_muni=int(G), n_treated_muni=int(sub.loc[sub.d > 0, "AGS"].nunique()),
                n_control_muni=int(sub.loc[sub.d <= 0, "AGS"].nunique())), (sub.AGS.values[np.unique(g, return_index=True)[1]], XtWX, XtWy)


R = {}


def run(label, df, y, h=10_000, c=0.0, extra=()):
    sub, X, w = design(df, h, c, extra)
    r, b = fit(sub, X, w, sub[y].values.astype(float))
    R[label] = r
    print(f"{label:38s} jump {r['jump']:+.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]  n={r['n']:,}  munis={r['n_muni']} ({r['n_treated_muni']} eq / {r['n_control_muni']} single)")
    return r, b


