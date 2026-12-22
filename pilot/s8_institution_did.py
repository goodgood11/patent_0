"""S8. 기관 단위 LLM 도입 시점(엔터프라이즈/자체 플랫폼)을 처치로 하는 시차 DiD.

- 입력: data/institution_ai_adoption.csv (웹 조사, 출처 URL·신뢰도 포함)
- 표본: 도입 기관 소속 PI(2019–21 마지막 저자; 생명·물리·보건 영역)의 2019–2026 논문
- 처치: 소속 기관의 도입 반기(g). 의도-처치(ITT): '접근 가능'이지 '사용'이 아님
- 식별: 도입 시점 차이만 이용(통제 = 아직 도입하지 않은 기관의 PI). 미도입 기관 목록은 불확실하므로 쓰지 않음
- 결과: 반기별 논문 수, LLM 어휘(1단계), 주제 폭, 정규화 피인용, 동질화(R1–R3)
- 추론: 기관 간 도입일 무작위 순열(randomization inference, 200회) — 군집 수가 적기 때문
사용: python s8_institution_did.py [PI_per_inst=80]
"""
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import openalex as oa
from config import OUT, ROOT
from did import cs_dynamic, cs_post
from homog import sim_to_pre_centroid
from markers import last_author, marker_stats

K = int(sys.argv[1]) if len(sys.argv) > 1 else 80
NPERM = 200
rng = np.random.default_rng(0)

IDS = {  # openalex_query → OpenAlex 기관 ID (수동 확인); 시스템은 산하 캠퍼스로 확장
    "University of Michigan": ["I27837315"], "Harvard University": ["I136199984"],
    "University of Hong Kong": ["I889458895"], "City University of Hong Kong": ["I168719708"],
    "University of California, Irvine": ["I204250578"], "Arizona State University": ["I55732556"],
    "University of California, San Diego": ["I36258959"], "Yale University": ["I32971472"],
    "Stanford University": ["I97018004"],
    "California State University system": ["I118839592", "I135369504", "I142934699", "I149919469",
        "I157638225", "I158011677", "I184813773", "I192389796", "I194388944", "I197875241",
        "I226560621", "I230604491", "I26538001", "I27825529", "I290598920", "I36053171",
        "I43369023", "I43522216", "I51504820", "I59897056", "I67328108", "I71838634",
        "I98947143"],
    "Northeastern University": ["I12912129"],
    "London School of Economics and Political Science": ["I909854389"],
    "Duke University": ["I170897317"], "Politecnico di Torino": ["I177477856"],
    "University of Amsterdam": ["I887064364"], "Indiana University": ["I4210119109"],
    "Keimyung University": ["I52010207"], "Soongsil University": ["I141371507"],
    "Syracuse University": ["I70983195"], "University of Oxford": ["I40120149"],
    "University of Pittsburgh": ["I170201317"], "Chulalongkorn University": ["I158708052"],
    "University of Tartu": ["I56085075"], "Dartmouth College": ["I107672454"],
    "University of Utah": ["I223532165"],
    "University of Colorado system": ["I188538660", "I888729015", "I921990950"],
    "Drexel University": ["I72816309"],
}

adopt = pd.read_csv(ROOT / "data" / "institution_ai_adoption.csv", parse_dates=["adopt_date"])
adopt = adopt[adopt.researcher_access.isin(["yes", "partial"]) & adopt.adopt_date.notna()]
adopt = adopt[adopt.institution.isin(IDS)]


def half(ts):
    return ts.year * 2 + (ts.month > 6)          # 반기 인덱스


def half_label(h):
    return f"{h // 2}H{h % 2 + 1}"


# 1) 기관별 PI 표본
rows = []
for r in adopt.itertuples():
    ids = IDS[r.institution]
    flt = ("authorships.institutions.lineage:" + "|".join(ids) +
           ",publication_year:2019-2021,type:article,primary_topic.domain.id:1|3|4,has_abstract:true")
    ws = oa.sample_works(flt, "id,authorships", 1500, seed=11)
    seen = []
    for x in ws:
        a, insts = last_author(x)
        if a and set(insts) & set(ids) and a not in seen:
            seen.append(a)
    for a in seen[:K]:
        rows.append({"pi": a, "inst": r.institution, "g_half": half(r.adopt_date),
                     "adopt_date": r.adopt_date.date(), "source_type": r.source_type})
pis = pd.DataFrame(rows).drop_duplicates("pi")
print(f"PI {len(pis)}명 / 기관 {pis.inst.nunique()}곳\n", pis.inst.value_counts().to_string())

# 2) PI 논문 수집
SEL = ("id,publication_date,authorships,abstract_inverted_index,cited_by_count,topics,"
       "primary_topic,referenced_works")
inst_of = dict(zip(pis.pi, pis.inst))
recs = []
plist = pis.pi.tolist()
for b in range(0, len(plist), 50):
    flt = ("authorships.author.id:" + "|".join(plist[b:b + 50]) +
           ",publication_year:2019-2026,type:article")
    for x in oa.iter_works(flt, SEL):
        a, insts = last_author(x)
        if a not in inst_of:
            continue
        text = oa.abstract_text(x.get("abstract_inverted_index"))
        s, nd, nt = marker_stats(text)
        pt = x.get("primary_topic") or {}
        recs.append({
            "work_id": x["id"].split("/")[-1], "pi": a, "inst": inst_of[a],
            "at_inst": bool(set(insts) & set(IDS[inst_of[a]])),
            "pub_date": x.get("publication_date"), "text": text,
            "refs": " ".join(r.split("/")[-1] for r in (x.get("referenced_works") or [])),
            "marker_per100": s, "n_distinct": nd, "has_abstract": bool(text),
            "n_topic_subfields": len({t["subfield"]["id"] for t in (x.get("topics") or [])}),
            "field": (pt.get("field") or {}).get("display_name", "NA"),
            "cited_by": x.get("cited_by_count"),
        })
    print(f"  batch {b // 50 + 1}/{-(-len(plist) // 50)}: 논문 {len(recs)}")
w = pd.DataFrame(recs).drop_duplicates("work_id")
w["pub_date"] = pd.to_datetime(w.pub_date, errors="coerce")
w = w.dropna(subset=["pub_date"]).reset_index(drop=True)
w["year"] = w.pub_date.dt.year
w["period"] = w.pub_date.map(half)
w["post_chatgpt"] = w.pub_date > "2022-11-30"
thr = np.nanpercentile(w.loc[~w.post_chatgpt & w.has_abstract, "marker_per100"], 99)
w["lenient"] = (w.marker_per100 > thr) & (w.n_distinct >= 1)
w["strict"] = (w.marker_per100 > thr) & (w.n_distinct >= 2)
# PI의 주 분야(사전기간 최빈 분야)
pf = w[w.year <= 2021].groupby("pi").field.agg(lambda s: s.mode().iat[0])
w["pi_field"] = w.pi.map(pf).fillna("NA")
w["cites_norm"] = w.cited_by / w.groupby(["field", "year"]).cited_by.transform("mean")

# 3) 동질화 (PI 반분: 학습 PI 2019–21 → 공간·중심점, 평가 PI 전 기간 측정)
train_pi = set(rng.choice(pis.pi, len(pis) // 2, replace=False))
train = (w.year <= 2021).values & w.pi.isin(train_pi).values
evalm = ~w.pi.isin(train_pi).values
sims = sim_to_pre_centroid(w, "pi_field", train, evalm)
for k, v in sims.items():
    w[f"sim_pre_{k}"] = v

# 4) 머무름(stayer): 사후기간 마지막저자 논문의 50% 이상이 해당 기관
st = w[w.post_chatgpt].groupby("pi").at_inst.mean()
stay = set(st[st >= 0.5].index)
npre = w[w.year <= 2021].groupby("pi").size()
elig = set(npre[npre >= 2].index) & set(w[w.post_chatgpt].pi) & stay
print(f"\n분석 PI(사전 2편 이상·사후 논문 있음·기관 잔류): {len(elig)}명, 임계값 {thr:.3f}")

PERIODS = list(range(2019 * 2, 2026 * 2 + 2))
OUTC = ["n_papers", "marker_per100", "lenient_share", "topic_breadth", "cites_norm",
        "sim_pre_R1_full", "sim_pre_R2_content", "sim_pre_R3_refs"]
idx = pd.MultiIndex.from_product([sorted(elig), PERIODS], names=["pi", "period"])
agg = w[w.pi.isin(elig)].groupby(["pi", "period"]).agg(
    n_papers=("work_id", "size"), marker_per100=("marker_per100", "mean"),
    lenient_share=("lenient", "mean"), topic_breadth=("n_topic_subfields", "mean"),
    cites_norm=("cites_norm", "mean"), sim_pre_R1_full=("sim_pre_R1_full", "mean"),
    sim_pre_R2_content=("sim_pre_R2_content", "mean"), sim_pre_R3_refs=("sim_pre_R3_refs", "mean"))
p = agg.reindex(idx).reset_index()
p["n_papers"] = p.n_papers.fillna(0)
p["inst"] = p.pi.map(inst_of)
p["field"] = p.pi.map(pf).fillna("NA")
p["g"] = p.inst.map(pis.drop_duplicates("inst").set_index("inst").g_half)
for y in OUTC:   # 분야×반기 평균 제거
    p[y] = p[y] - p.groupby(["field", "period"])[y].transform("mean")

w.drop(columns=["text", "refs"]).to_csv(OUT / "s8_inst_works.csv", index=False)
p.to_csv(OUT / "s8_inst_panel.csv", index=False)
coh = p.groupby("pi")[["inst", "g"]].first().groupby(["g", "inst"]).size().rename("n_pi").reset_index()
coh["g_label"] = coh.g.map(half_label)
coh.to_csv(OUT / "s8_cohorts.csv", index=False)
print(coh.to_string(index=False))

# 5) CS 이벤트 스터디 + 순열 추론
inst_g = p.groupby("inst").g.first()
res, summ = [], []
for y in OUTC:
    est = cs_dynamic(p, y, PERIODS, min_ctrl=10)
    post = cs_post(p, y, PERIODS, emax=3, min_ctrl=10)
    perm_post, perm_dyn = [], []
    for _ in range(NPERM):
        newg = dict(zip(inst_g.index, rng.permutation(inst_g.values)))
        pp = p.assign(g=p.inst.map(newg))
        perm_post.append(cs_post(pp, y, PERIODS, emax=3, min_ctrl=10))
        perm_dyn.append(cs_dynamic(pp, y, PERIODS, min_ctrl=10))
    perm_post = np.array(perm_post)
    pd_ = pd.DataFrame(perm_dyn)
    pval = (np.sum(np.abs(perm_post) >= abs(post)) + 1) / (np.isfinite(perm_post).sum() + 1)
    summ.append({"outcome": y, "att_post_e0_3": post, "perm_sd": np.nanstd(perm_post),
                 "ri_pvalue": pval, "n_pi": p.dropna(subset=[y]).pi.nunique()})
    for e in est.index:
        res.append({"outcome": y, "e": int(e), "att": est[e],
                    "perm_lo": np.nanpercentile(pd_[e], 2.5) if e in pd_ else np.nan,
                    "perm_hi": np.nanpercentile(pd_[e], 97.5) if e in pd_ else np.nan})
    print(f"  {y}: 사후 ATT={post:.4f}, RI p={pval:.3f}")
res = pd.DataFrame(res); summ = pd.DataFrame(summ)
res.to_csv(OUT / "s8_event_study.csv", index=False)
summ.to_csv(OUT / "s8_event_summary.csv", index=False)
print("\n기관 도입 → 사후(도입 반기 포함 4개 반기) 평균 ATT, 순열 p값:\n", summ.round(4).to_string(index=False))

fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
for ax, y in zip(axes.flat, OUTC):
    d = res[(res.outcome == y) & res.e.between(-8, 5)].sort_values("e")
    ax.fill_between(d.e, d.perm_lo, d.perm_hi, color="grey", alpha=0.25, label="permutation 95%")
    ax.plot(d.e, d.att, "o-", color="#C44E52", ms=4, label="ATT(e)")
    ax.axhline(0, color="k", lw=0.6); ax.axvline(-0.5, color="grey", ls="--", lw=0.6)
    ax.set_title(y, fontsize=10); ax.set_xlabel("Event time (half-years)")
axes[0, 0].legend(fontsize=8)
plt.suptitle("Institutional LLM adoption (staggered, not-yet-treated controls, field×half-year demeaned)")
plt.tight_layout(); plt.savefig(OUT / "s8_event_study.png", dpi=150)
