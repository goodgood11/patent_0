"""S14. 분야 노출도 설계(S9)의 배제 제약 점검.

노출도(사전기간 ML·코딩·NLP 논문 비중)가 LLM 사용을 거치지 않고 결과에 영향을 주면(예: AI 붐에 따른
주제·생산성 변화) 축약형을 LLM 효과로 읽을 수 없다. 세 가지로 점검한다.

A. 사전추세 허용
   A1. 노출도×선형추세 통제: Y = α_i + δ_(분야×연도) + γ·E·(t−2022) + Σ_(k≥2023) β_k·E·1[t=k]
   A2. 상대 크기 제약(Rambachan & Roth 2023의 Δ^RM 근사): 사후 연도 간 위반 변화가 사전 최대 변화의
       M̄배 이하라고 두면, 사후 평균 편향은 최대 2.5·M̄·Δpre. 효과가 0을 배제하는 최대 M̄(손익분기점)를 보고.
       (보수적 근사: Δpre의 추정 오차는 무시하고 표본 오차만 더함)
B. 비례성 검정: 배제 제약과 일정한 효과 아래 축약형 계수 RF_k = λ·FS_k (모든 k, 사전 포함).
   PI 군집 결합 공분산으로 최소거리 추정, J 통계량(자유도 6).
C. 노출도 분해: 언어·코딩(LLM과 보완적) vs 기타 ML(AI 붐) 키워드. 각 성분의 1단계와 축약형.
"""
import re

import numpy as np
import pandas as pd
from scipy import stats, optimize

import openalex as oa
from config import OUT, ROOT
from did import demean_2way

src = open(ROOT / "pilot" / "s9_exposure.py").read().split("OUTC = [")[0]
ns = {"__name__": "s9_prefix"}
exec(compile(src, "s9_exposure.py", "exec"), ns)
p, w, YEARS = ns["p"], ns["w"], ns["YEARS"]

# ---------- C용 성분 노출도 ----------
LANG = re.compile(r"\b(natural language|NLP|language model\w*|transformer\w*|BERT|python|github|source code|"
                  r"open-source software|software package|R package)\b", re.I)
OTHER = re.compile(r"\b(machine learning|deep learning|neural network\w*|artificial intelligence|convolutional|"
                   r"random forest|support vector|computational model\w*|algorithm\w*)\b", re.I)
pis = w.pi.unique().tolist()
comp = {}
for b in range(0, len(pis), 50):
    flt = "authorships.author.id:" + "|".join(pis[b:b + 50]) + ",publication_year:2019-2021,type:article"
    for x in oa.iter_works(flt, "id,topics,abstract_inverted_index,title"):
        k = x["id"].split("/")[-1]
        txt = (x.get("title") or "") + " " + oa.abstract_text(x.get("abstract_inverted_index"))
        cs = any(t["field"]["id"].endswith("/17") for t in (x.get("topics") or []))
        comp[k] = (bool(LANG.search(txt)), bool(OTHER.search(txt)) or cs)
pre = w[w.year <= 2021].copy()
pre["lang"] = pre.work_id.map(lambda k: comp.get(k, (np.nan, np.nan))[0])
pre["other"] = pre.work_id.map(lambda k: comp.get(k, (np.nan, np.nan))[1])
for c in ("lang", "other"):
    e = pre.groupby("pi")[c].mean()
    e = (e - e.mean()) / e.std()
    p[f"e_{c}"] = p.pi.map(e)
print("성분 노출도 상관:", round(p.groupby("pi")[["exposure", "e_lang", "e_other"]].first().corr().iloc[0, 1:], 3).to_dict())


def fit(d, y, xcols):
    """twfe_event와 같지만 군집별 영향함수(점수)도 돌려준다."""
    d = d.dropna(subset=[y] + xcols).copy()
    Y = demean_2way(d, y, "pi", "fy").values
    X = np.column_stack([demean_2way(d, c, "pi", "fy").values for c in xcols])
    A = np.linalg.pinv(X.T @ X)
    beta = A @ X.T @ Y
    u = Y - X @ beta
    G = d.pi.nunique(); n, k = X.shape
    adj = max(G / (G - 1) * (n - 1) / (n - k - G), 1.0)
    sc = {}
    for g, idx in d.groupby("pi").indices.items():
        sc[g] = A @ (X[idx].T @ u[idx]) * np.sqrt(adj)
    S = np.array(list(sc.values()))
    return beta, S.T @ S, sc


OUTC = ["n_papers", "topic_breadth", "cites_norm", "sim_pre_R1_full", "sim_pre_R2_content", "sim_pre_R3_refs"]
FS = "llm2_share"
PRE, POST = [2019, 2020, 2021], [2023, 2024, 2025, 2026]
EV = [f"x_{k}" for k in PRE + POST]
p["x_trend"] = p.exposure * (p.year - 2022)

rows = []
for sample, d in [("all", p), ("excl_AI", p[p.field != "AI_ref"])]:
    bF, VF, sF = fit(d, FS, EV)
    for y in [FS] + OUTC:
        b, V, s = fit(d, y, EV)
        post_w = np.r_[np.zeros(3), np.full(4, 0.25)]
        theta, se = post_w @ b, np.sqrt(post_w @ V @ post_w)
        dpre = np.max(np.abs(np.diff(np.r_[b[:3], 0.0])))
        pre_wald = b[:3] @ np.linalg.solve(V[:3, :3], b[:3])
        # A1 선형추세 통제
        bt, Vt, _ = fit(d, y, ["x_trend"] + [f"x_{k}" for k in POST])
        th_t, se_t = bt[1:].mean(), np.sqrt(np.full(4, 0.25) @ Vt[1:, 1:] @ np.full(4, 0.25))
        # A2 상대 크기 손익분기 M̄
        mbar = max(abs(theta) - 1.96 * se, 0) / (2.5 * dpre) if dpre > 0 else np.inf
        r = {"sample": sample, "outcome": y, "post_avg": theta, "se": se, "t": theta / se,
             "pre_wald_p": stats.chi2.sf(pre_wald, 3), "max_pre_step": dpre,
             "trend_gamma": bt[0], "trend_adj_post": th_t, "trend_adj_se": se_t, "trend_adj_t": th_t / se_t,
             "rm_breakdown_Mbar": mbar}
        # B 비례성 검정 (1단계 자신은 제외)
        if y != FS:
            common = sorted(set(s) & set(sF))
            C = sum(np.outer(s[g], sF[g]) for g in common)

            def J(lam):
                gvec = b - lam * bF
                Om = V - lam * (C + C.T) + lam ** 2 * VF
                return gvec @ np.linalg.solve(Om, gvec)
            lam0 = (bF @ b) / (bF @ bF)
            o = optimize.minimize_scalar(J, bracket=(lam0 - 5 * abs(lam0) - 1, lam0 + 5 * abs(lam0) + 1))
            r.update({"lambda_per_flagshare": o.x, "J": o.fun, "J_p": stats.chi2.sf(o.fun, 6),
                      "lambda_naive_ratio": theta / (post_w @ bF)})
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(OUT / "s14_exposure_exclusion.csv", index=False)
pd.set_option("display.width", 250)
print("\nA·B. 사후 평균(2023–26), 사전 결합검정, 추세 통제, 손익분기 M̄, 비례성 검정:\n",
      res.round(4).to_string(index=False))

# ---------- C. 성분별 ----------
crow = []
d = p.copy()
for c in ("e_lang", "e_other"):
    d[f"{c}_post"] = d[c] * (d.year >= 2023)
for y in [FS] + OUTC:
    b, V, _ = fit(d, y, ["e_lang_post", "e_other_post"])
    se = np.sqrt(np.diag(V))
    crow.append({"outcome": y, "lang_beta": b[0], "lang_t": b[0] / se[0], "other_beta": b[1], "other_t": b[1] / se[1]})
cr = pd.DataFrame(crow)
cr.to_csv(OUT / "s14_exposure_components.csv", index=False)
print("\nC. 노출도 성분 경주(사후 더미, 두 성분 동시 투입):\n", cr.round(4).to_string(index=False))
