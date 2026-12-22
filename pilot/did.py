"""추정기 공통 모듈: Callaway–Sant'Anna ATT(g,t)와 연속 노출 TWFE 이벤트 스터디."""
import numpy as np
import pandas as pd


def cs_att_gt(p, y, periods, unit="pi", min_ctrl=5):
    """p: unit, period, g(0=미처치), y. not-yet-treated + never-treated 통제."""
    wide = p.pivot_table(index=unit, columns="period", values=y, aggfunc="first")
    g = p.groupby(unit).g.first().reindex(wide.index)
    rows = []
    for gg in sorted(x for x in g.unique() if x > 0):
        for t in periods:
            base = gg - 1 if t >= gg else t - 1
            if base < periods[0] or base not in wide.columns or t not in wide.columns:
                continue
            d = wide[t] - wide[base]
            tr = d[g == gg].dropna()
            ctrl = d[(g == 0) | (g > max(t, base))].dropna()
            if len(tr) == 0 or len(ctrl) < min_ctrl:
                continue
            rows.append({"g": gg, "t": t, "e": t - gg, "att": tr.mean() - ctrl.mean(), "n": len(tr)})
    return pd.DataFrame(rows)


def cs_dynamic(p, y, periods, **kw):
    a = cs_att_gt(p, y, periods, **kw)
    if a.empty:
        return pd.Series(dtype=float)
    return a.groupby("e").apply(lambda d: np.average(d.att, weights=d.n), include_groups=False)


def cs_post(p, y, periods, emax=3, **kw):
    """사후 평균 ATT (e=0..emax, 셀 크기 가중)."""
    a = cs_att_gt(p, y, periods, **kw)
    a = a[(a.e >= 0) & (a.e <= emax)]
    return np.average(a.att, weights=a.n) if len(a) else np.nan


def demean_2way(df, y, a, b, tol=1e-8, maxit=200):
    """불균형 패널의 두 고정효과 제거(교대 사영)."""
    v = df[y].astype(float).copy()
    for _ in range(maxit):
        old = v.copy()
        v = v - v.groupby(df[a]).transform("mean")
        v = v - v.groupby(df[b]).transform("mean")
        if np.nanmax(np.abs(v - old)) < tol:
            break
    return v


def twfe_event(df, y, xcols, fe_a="pi", fe_b="fy", cluster="pi"):
    """Y = α_i + δ_(field×t) + Σ β_k X_k + ε, PI 군집 강건 표준오차."""
    d = df.dropna(subset=[y]).copy()
    Y = demean_2way(d, y, fe_a, fe_b).values
    X = np.column_stack([demean_2way(d, c, fe_a, fe_b).values for c in xcols])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ Y
    u = Y - X @ beta
    meat = np.zeros((len(xcols), len(xcols)))
    for _, idx in d.groupby(cluster).indices.items():
        s = X[idx].T @ u[idx]
        meat += np.outer(s, s)
    G = d[cluster].nunique()
    n, k = X.shape
    adj = G / (G - 1) * (n - 1) / (n - k - d[fe_a].nunique())
    V = XtX_inv @ meat @ XtX_inv * max(adj, 1.0)
    return pd.DataFrame({"term": xcols, "beta": beta, "se": np.sqrt(np.diag(V))})
