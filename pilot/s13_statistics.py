"""S13: 통계 보강.

A. S10 하한 Δ_t의 부트스트랩 95% 구간 (평가용 절반, 분야×연도 안에서 문서 재표집, 1,000회).
   어휘 선정(선정용 절반)은 고정하므로 표본 추출 불확실성만 반영한다.
B. S8 기관 도입: 10개 결과의 다중검정 보정(Holm, Benjamini–Hochberg)과
   최소검출효과 MDE80 = (z_0.975 + z_0.80) × 순열분포 표준편차. 사전기간(2019–22) PI×반기 표준편차 대비로도 보고.
C. S9 노출도, S6 플래그 비교: 결과별 검정의 Holm·BH 보정.
D. S7 무작위 플래그 위약의 분포: 논문 수 결과에서 위약 200회를 뽑아 평균·표준편차·관측 ATT의 위약 분포 내 백분위.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from config import OUT, ROOT
from detector import TOK, is_english


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m); out[o] = np.minimum(adj, 1); return out


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p)[::-1]; m = len(p)
    adj = np.minimum.accumulate(p[o] * m / (m - np.arange(m)))
    out = np.empty(m); out[o] = np.minimum(adj, 1); return out


# ---------- A. 하한 부트스트랩 ----------
df = pd.read_csv(ROOT / ".corpus_abstracts.csv.gz")
df = df[df.text.map(is_english)].reset_index(drop=True)
rng = np.random.default_rng(0)
df["half"] = np.where(rng.random(len(df)) < 0.5, "select", "eval")
ev = df[df.half == "eval"].reset_index(drop=True)
rare = {int(k): set(v) for k, v in json.load(open(OUT / "s10_detector.json"))["rare"].items()}
toks = ev.text.map(lambda t: set(x.lower() for x in TOK.findall(t)))
fields = ev.field.unique()
B = 1000
brng = np.random.default_rng(13)
rows = []
for t in (2023, 2024, 2025, 2026):
    ind = np.array([bool(s & rare[t]) for s in toks])
    cells = {(f, y): ind[(ev.field == f).values & (ev.year == y).values] for f in fields for y in (2021, 2022, t)}

    def delta(get):
        pf = {y: np.mean([get(f, y).mean() for f in fields]) for y in (2021, 2022, t)}
        return pf[t] - (pf[2022] + (t - 2022) * max(pf[2022] - pf[2021], 0))

    est = delta(lambda f, y: cells[(f, y)])
    draws = [delta(lambda f, y: brng.choice(cells[(f, y)], len(cells[(f, y)]))) for _ in range(B)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    rows.append({"year": t, "lower_bound": est, "boot_lo95": lo, "boot_hi95": hi, "boot_se": np.std(draws)})
lbci = pd.DataFrame(rows)
lbci.to_csv(OUT / "s13_lower_bound_ci.csv", index=False)
print("A. 하한 Δ 부트스트랩 95% 구간:\n", (lbci.set_index("year") * 100).round(2).to_string())

# ---------- B. 기관 도입: 다중검정, MDE ----------
s8 = pd.read_csv(OUT / "s8_event_summary.csv")
pan = pd.read_csv(OUT / "s8_inst_panel.csv")
pre = pan[pan.period < 2023 * 2]
z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
s8["p_holm"] = holm(s8.ri_pvalue)
s8["p_bh"] = bh(s8.ri_pvalue)
s8["mde80"] = z * s8.perm_sd
s8["sd_pre"] = s8.outcome.map(lambda y: pre[y].std())
s8["mde80_in_sd"] = s8.mde80 / s8.sd_pre
s8.to_csv(OUT / "s13_s8_multiple_mde.csv", index=False)
print("\nB. 기관 도입 (RI p, Holm, BH, MDE80):\n", s8.round(4).to_string(index=False))

# ---------- C. S9, S6 다중검정 ----------
s9 = pd.read_csv(OUT / "s9_exposure_pooled.csv")
s9["p"] = 2 * stats.norm.sf(np.abs(s9.t))
s9["p_holm"] = s9.groupby("sample").p.transform(lambda p: holm(p))
s9["p_bh"] = s9.groupby("sample").p.transform(lambda p: bh(p))
s9.to_csv(OUT / "s13_s9_multiple.csv", index=False)
print("\nC1. 노출도 (Holm·BH, 표본별 10개 결과):\n",
      s9[["sample", "outcome", "beta", "t", "pre_max_abs_t", "p", "p_holm", "p_bh"]].round(4).to_string(index=False))
s6 = pd.read_csv(OUT / "s6_flag_vs_noflag.csv")
s6["p"] = 2 * stats.norm.sf(np.abs(s6.z))
s6["p_holm"] = holm(s6.p); s6["p_bh"] = bh(s6.p)
s6.to_csv(OUT / "s13_s6_multiple.csv", index=False)
print("\nC2. 플래그 vs 비플래그 동질화 (6개 검정):\n", s6.round(4).to_string(index=False))

# ---------- D. S7 위약 분포 ----------
src = open(ROOT / "pilot" / "s7_event_study.py").read().split("rng = np.random.default_rng(0)")[0]
ns = {}
exec(compile(src, "s7_event_study.py", "exec"), ns)
w, build_panel, dynamic = ns["w"], ns["build_panel"], ns["dynamic"]
prng = np.random.default_rng(77)
s7 = pd.read_csv(OUT / "s7_event_summary.csv").set_index(["flag", "outcome"])
rows = []
for flag in ("strict", "lenient"):
    rate = w[w.has_abstract].groupby("year")[flag].mean()
    pr = w.year.map(rate).fillna(0).values
    post = lambda s: s[[e for e in (0, 1, 2) if e in s.index]].mean()
    obs = post(dynamic(build_panel(w, flag), "n_papers"))
    plc = []
    for _ in range(200):
        wp = w.copy()
        wp[flag] = wp.has_abstract & (prng.random(len(wp)) < pr) & wp.post
        plc.append(post(dynamic(build_panel(wp, flag), "n_papers")))
    plc = np.array(plc)
    se_att = s7.loc[(flag, "n_papers"), "se_mean"]
    net = obs - plc.mean()
    rows.append({"flag": flag, "att": obs, "placebo_mean": plc.mean(), "placebo_sd": plc.std(),
                 "placebo_share_of_att": plc.mean() / obs if obs else np.nan,
                 "att_percentile_in_placebo": (plc < obs).mean(),
                 "net_att": net, "net_se": np.sqrt(se_att ** 2 + plc.std() ** 2 / len(plc)),
                 "net_z": net / np.sqrt(se_att ** 2 + plc.std() ** 2 / len(plc))})
pl = pd.DataFrame(rows)
pl.to_csv(OUT / "s13_s7_placebo_distribution.csv", index=False)
print("\nD. 논문 수: 관측 ATT와 위약 200회 분포:\n", pl.round(4).to_string(index=False))
