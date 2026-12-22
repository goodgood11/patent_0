"""S7. PI×연도 패널의 시차 이중차분(Callaway & Sant'Anna, 2021) 이벤트 스터디 파일럿.

- 처치: PI의 ChatGPT 이후 최초 LLM 플래그 논문 연도(g). strict / lenient 두 정의.
- 통제: 미처치 + 아직 처치되지 않은(not-yet-treated) PI.
- 사전기간 ATT(g,t)는 직전 연도 기준(varying base), 사후는 g-1 기준(long difference).
- 결과변수는 분야×연도 평균을 빼서(잔차화) 분야별 추세를 제거한다.
- 추론: PI 단위 부트스트랩.
- 위약 검정: 관측된 연도별 플래그율로 논문에 플래그를 '무작위' 재배정해 같은 추정을 반복.
  '플래그가 하나라도 있으면 처치'라는 정의는 논문을 많이 쓰는 PI일수록 일찍 처치되므로
  생산성 결과에 기계적 편향이 생기는데, 위약 추정치가 그 크기를 보여준다.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUT

YEARS = list(range(2019, 2027))
B = 200          # 부트스트랩 반복
NPLACEBO = 50    # 위약 반복

w = pd.read_csv(OUT / "s3_pi_works.csv", parse_dates=["pub_date"])
h = pd.read_csv(OUT / "s6_work_homogeneity.csv")[["work_id", "sim_pre_R1_full",
                                                   "sim_pre_R2_content", "sim_pre_R3_refs"]]
w = w.merge(h, on="work_id", how="left")
w["field"] = w.pi_field
thr = np.nanpercentile(w.loc[~w.post & w.has_abstract, "marker_per100"], 99)
w["strict"] = w.llm_flag
w["lenient"] = (w.marker_per100 > thr) & (w.n_distinct_markers >= 1)
w["cites_norm"] = w.cited_by / w.groupby(["field", "year"]).cited_by.transform("mean")

OUTCOMES = {
    "n_papers": "Papers per PI-year",
    "topic_breadth": "Mean # subfields in paper topics",
    "cites_norm": "Field-year normalized citations",
    "sim_pre_R1_full": "Sim. to 2019-21 centroid (full text)",
    "sim_pre_R2_content": "Sim. to centroid (content words)",
    "sim_pre_R3_refs": "Sim. to centroid (references)",
}


def build_panel(w, flag_col):
    pis = w.groupby("pi").field.first()
    idx = pd.MultiIndex.from_product([pis.index, YEARS], names=["pi", "year"])
    agg = w.groupby(["pi", "year"]).agg(
        n_papers=("work_id", "size"), topic_breadth=("n_topic_subfields", "mean"),
        cites_norm=("cites_norm", "mean"), sim_pre_R1_full=("sim_pre_R1_full", "mean"),
        sim_pre_R2_content=("sim_pre_R2_content", "mean"),
        sim_pre_R3_refs=("sim_pre_R3_refs", "mean"))
    p = agg.reindex(idx).reset_index()
    p["n_papers"] = p.n_papers.fillna(0)
    p["field"] = p.pi.map(pis)
    first = w[w.post & w[flag_col]].groupby("pi").year.min()
    p["g"] = p.pi.map(first).fillna(0).astype(int)
    # 사전·사후 각 2편 이상인 PI만 (S3과 동일)
    npre = w[~w.post].groupby("pi").size()
    npost = w[w.post].groupby("pi").size()
    ok = set(npre[npre >= 2].index) & set(npost[npost >= 2].index)
    p = p[p.pi.isin(ok)].copy()
    for y in OUTCOMES:   # 분야×연도 평균 제거
        p[y] = p[y] - p.groupby(["field", "year"])[y].transform("mean")
    return p


def att_gt(p, y):
    """ATT(g,t) 표: 처치군 ΔY 평균 − 통제군 ΔY 평균."""
    wide = p.pivot(index="pi", columns="year", values=y)
    g = p.groupby("pi").g.first().reindex(wide.index)
    rows = []
    for gg in sorted(x for x in g.unique() if x > 0):
        for t in YEARS:
            base = gg - 1 if t >= gg else t - 1
            if base < YEARS[0] or base == t:
                continue
            d = wide[t] - wide[base]
            tr = d[(g == gg)].dropna()
            ctrl = d[((g == 0) | (g > max(t, base)))].dropna()
            if len(tr) == 0 or len(ctrl) < 5:
                continue
            rows.append({"g": gg, "t": t, "e": t - gg, "att": tr.mean() - ctrl.mean(), "n": len(tr)})
    return pd.DataFrame(rows)


def dynamic(p, y):
    a = att_gt(p, y)
    if a.empty:
        return pd.Series(dtype=float)
    return a.groupby("e").apply(lambda d: np.average(d.att, weights=d.n), include_groups=False)


def boot(p, y, rng):
    pis = p.pi.unique()
    grp = {k: v for k, v in p.groupby("pi")}
    out = []
    for b in range(B):
        draw = rng.choice(pis, len(pis))
        s = pd.concat([grp[k].assign(pi=f"{k}_{i}") for i, k in enumerate(draw)])
        out.append(dynamic(s, y))
    return pd.DataFrame(out).std()


rng = np.random.default_rng(0)
# 위약용 연도별 플래그 확률
rates = {c: w[w.has_abstract].groupby("year")[c].mean() for c in ("strict", "lenient")}

results = []
for flag in ("strict", "lenient"):
    p = build_panel(w, flag)
    gcount = p.groupby("pi").g.first().value_counts().sort_index()
    print(f"\n[{flag}] PI {p.pi.nunique()}명, 코호트: {gcount.to_dict()}")
    for y in OUTCOMES:
        est = dynamic(p, y)
        se = boot(p, y, rng)
        # 위약: 같은 연도별 확률로 무작위 플래그 → 같은 추정
        plc = []
        for k in range(NPLACEBO):
            wp = w.copy()
            pr = wp.year.map(rates[flag]).fillna(0).values
            wp[flag] = wp.has_abstract & (rng.random(len(wp)) < pr) & wp.post
            plc.append(dynamic(build_panel(wp, flag), y))
        plc = pd.DataFrame(plc).mean()
        for e in est.index:
            results.append({"flag": flag, "outcome": y, "e": int(e), "att": est[e],
                            "se": se.get(e, np.nan), "placebo_att": plc.get(e, np.nan)})
    print("  완료")

r = pd.DataFrame(results)
r["att_minus_placebo"] = r.att - r.placebo_att
r.to_csv(OUT / "s7_event_study.csv", index=False)

# 사후 평균 요약(e=0..2)
summ = (r[r.e.between(0, 2)].groupby(["flag", "outcome"])
        .agg(att=("att", "mean"), placebo=("placebo_att", "mean"),
             se_mean=("se", "mean")).reset_index())
summ["att_minus_placebo"] = summ.att - summ.placebo
pre = r[r.e.between(-4, -2)].groupby(["flag", "outcome"]).att.apply(lambda s: s.abs().mean())
summ["mean_abs_pretrend"] = summ.set_index(["flag", "outcome"]).index.map(pre)
summ.to_csv(OUT / "s7_event_summary.csv", index=False)
print("\n사후(e=0..2) 평균 ATT, 위약 ATT, 사전추세(|e|=2..4 평균 절대값):\n",
      summ.round(4).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (y, lab) in zip(axes.flat, OUTCOMES.items()):
    for flag, c in (("strict", "#C44E52"), ("lenient", "#4C72B0")):
        d = r[(r.outcome == y) & (r.flag == flag) & r.e.between(-4, 3)].sort_values("e")
        off = -0.1 if flag == "strict" else 0.1
        ax.errorbar(d.e + off, d.att, yerr=1.96 * d.se, fmt="o-", color=c, ms=4, capsize=2, label=flag)
        ax.plot(d.e + off, d.placebo_att, ":", color=c, lw=1.2, label=f"{flag} placebo")
    ax.axhline(0, color="k", lw=0.6); ax.axvline(-0.5, color="grey", lw=0.6, ls="--")
    ax.set_title(lab, fontsize=10); ax.set_xlabel("Event time (years)")
axes[0, 0].legend(fontsize=7)
plt.suptitle("Callaway–Sant'Anna event study (PI x year, field-year demeaned); dotted = random-flag placebo")
plt.tight_layout(); plt.savefig(OUT / "s7_event_study.png", dpi=150)
