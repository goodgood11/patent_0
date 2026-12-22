"""S9. 노출도(Bartik형) 설계: '논문 유무에 의존하지 않는' 처치 강도.

Exposure_i = PI의 2019–2021 마지막저자 논문 중 ML/딥러닝/NLP/코딩 관련 논문 비중
            (초록 키워드 또는 Computer Science 분야 토픽). 표준화(평균 0, SD 1).
모형: Y_it = α_i + δ_(field×year) + Σ_(k≠2022) β_k·Exposure_i·1[year=k] + ε,  PI 군집 SE.
해석: ChatGPT 이후 LLM 도구의 효용이 큰(=사전 계산 친화적) PI에서 결과가 상대적으로 변했는가.
- 1단계(first stage): LLM 어휘 지표가 노출도에 따라 더 크게 증가하는가.
- 위협: 노출도 높은 PI는 AI 붐 자체(연구 주제 수요)의 영향도 받음 → AI_ref 제외 강건성.
"""
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import openalex as oa
from config import OUT
from did import twfe_event
from detector import Detector

ML_RE = re.compile(r"\b(machine learning|deep learning|neural network\w*|artificial intelligence|"
                   r"natural language|NLP|language model\w*|transformer\w*|BERT|python|github|"
                   r"source code|open-source software|convolutional|random forest|support vector|"
                   r"computational model\w*|algorithm\w*|software package|R package)\b", re.I)

w = pd.read_csv(OUT / "s3_pi_works.csv", parse_dates=["pub_date"])
h = pd.read_csv(OUT / "s6_work_homogeneity.csv")[["work_id", "sim_pre_R1_full", "sim_pre_R2_content",
                                                   "sim_pre_R3_refs"]]
w = w.merge(h, on="work_id", how="left")

# 1) 사전기간 논문의 토픽·초록 → 노출도
pis = w.pi.unique().tolist()
info = {}
for b in range(0, len(pis), 50):
    flt = "authorships.author.id:" + "|".join(pis[b:b + 50]) + ",publication_year:2019-2021,type:article"
    for x in oa.iter_works(flt, "id,topics,abstract_inverted_index,title"):
        k = x["id"].split("/")[-1]
        txt = (x.get("title") or "") + " " + oa.abstract_text(x.get("abstract_inverted_index"))
        cs = any(t["field"]["id"].endswith("/17") for t in (x.get("topics") or []))
        info[k] = bool(ML_RE.search(txt)) or cs
pre = w[w.year <= 2021].copy()
pre["ml"] = pre.work_id.map(info)
expo = pre.groupby("pi").ml.mean().rename("exposure_raw")
print(f"사전 논문 노출 판정 {pre.ml.notna().mean():.1%}; PI 노출도 분포:\n", expo.describe().round(3).to_string())
print("분야별 평균 노출도:\n", pre.groupby("pi_field").ml.mean().round(3).to_string())

# 1b) 전 기간 초록(S6과 같은 질의 → 캐시) + 새 탐지기(S10)
DET = Detector(OUT / "s10_detector.json")
txt = {}
for b in range(0, len(pis), 50):
    flt = ("authorships.author.id:" + "|".join(pis[b:b + 50]) +
           ",publication_year:2019-2026,type:article")
    for x in oa.iter_works(flt, "id,abstract_inverted_index,referenced_works"):
        txt[x["id"].split("/")[-1]] = oa.abstract_text(x.get("abstract_inverted_index"))
sc = [DET.score(txt.get(k, ""), y) for k, y in zip(w.work_id, w.year)]
w["llm2_score"] = [a for a, _ in sc]
w["llm2_flag"] = [float(b) if a == a else float("nan") for a, b in sc]

# 2) PI×연도 균형 패널
thr = np.nanpercentile(w.loc[~w.post & w.has_abstract, "marker_per100"], 99)
w["lenient"] = (w.marker_per100 > thr) & (w.n_distinct_markers >= 1)
w["cites_norm"] = w.cited_by / w.groupby(["pi_field", "year"]).cited_by.transform("mean")
npre = w[~w.post].groupby("pi").size(); npost = w[w.post].groupby("pi").size()
ok = sorted(set(npre[npre >= 2].index) & set(npost[npost >= 2].index))
YEARS = list(range(2019, 2027))
idx = pd.MultiIndex.from_product([ok, YEARS], names=["pi", "year"])
agg = w[w.pi.isin(ok)].groupby(["pi", "year"]).agg(
    n_papers=("work_id", "size"), marker_per100=("marker_per100", "mean"),
    llm2_score=("llm2_score", "mean"), llm2_share=("llm2_flag", "mean"),
    lenient_share=("lenient", "mean"), strict_share=("llm_flag", "mean"),
    topic_breadth=("n_topic_subfields", "mean"), cites_norm=("cites_norm", "mean"),
    sim_pre_R1_full=("sim_pre_R1_full", "mean"), sim_pre_R2_content=("sim_pre_R2_content", "mean"),
    sim_pre_R3_refs=("sim_pre_R3_refs", "mean"))
p = agg.reindex(idx).reset_index()
p["n_papers"] = p.n_papers.fillna(0)
p["field"] = p.pi.map(w.groupby("pi").pi_field.first())
p["fy"] = p.field + "_" + p.year.astype(str)
p["exposure"] = p.pi.map(expo)
p["exposure"] = (p.exposure - p.groupby("pi").exposure.first().mean()) / p.groupby("pi").exposure.first().std()
for k in YEARS:
    if k != 2022:
        p[f"x_{k}"] = p.exposure * (p.year == k)
p["x_post"] = p.exposure * (p.year >= 2023)

OUTC = ["llm2_score", "llm2_share", "marker_per100", "lenient_share", "n_papers", "topic_breadth", "cites_norm",
        "sim_pre_R1_full", "sim_pre_R2_content", "sim_pre_R3_refs"]
XS = [f"x_{k}" for k in YEARS if k != 2022]
res, pooled = [], []
for sample, d in [("all", p), ("excl_AI", p[p.field != "AI_ref"])]:
    for y in OUTC:
        ev = twfe_event(d, y, XS).assign(outcome=y, sample=sample)
        ev["year"] = ev.term.str[2:].astype(int)
        res.append(ev)
        pl = twfe_event(d, y, ["x_post"]).assign(outcome=y, sample=sample)
        prepl = ev[ev.year <= 2021]
        pl["pre_max_abs_t"] = (prepl.beta / prepl.se).abs().max()
        pl["n_pi"] = d.dropna(subset=[y]).pi.nunique()
        pooled.append(pl)
res = pd.concat(res); pooled = pd.concat(pooled)
pooled["t"] = pooled.beta / pooled.se
res.to_csv(OUT / "s9_exposure_event.csv", index=False)
pooled.to_csv(OUT / "s9_exposure_pooled.csv", index=False)
print("\n노출도 1SD당 사후(2023–26) 효과 (기준 2019–22), 사전 연도 최대 |t|:\n",
      pooled[["sample", "outcome", "beta", "se", "t", "pre_max_abs_t", "n_pi"]].round(4).to_string(index=False))

fig, axes = plt.subplots(2, 5, figsize=(21, 7.5))
for ax, y in zip(axes.flat, OUTC):
    for sample, c, off in (("all", "#4C72B0", -0.1), ("excl_AI", "#C44E52", 0.1)):
        d = res[(res.outcome == y) & (res["sample"] == sample)].sort_values("year")
        d = pd.concat([d, pd.DataFrame({"year": [2022], "beta": [0.0], "se": [0.0]})]).sort_values("year")
        ax.errorbar(d.year + off, d.beta, yerr=1.96 * d.se, fmt="o-", color=c, ms=4, capsize=2, label=sample)
    ax.axhline(0, color="k", lw=0.6); ax.axvline(2022.5, color="grey", ls="--", lw=0.6)
    ax.set_title(y, fontsize=10)
axes[0, 0].legend(fontsize=8)
plt.suptitle("Exposure design: β_k = effect of +1 SD pre-period ML/coding exposure × year (ref. 2022); PI & field×year FE")
plt.tight_layout(); plt.savefig(OUT / "s9_exposure_event.png", dpi=150)
