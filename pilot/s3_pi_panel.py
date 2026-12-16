"""S3. 교신·책임저자(PI) 단위 패널 파일럿.

1) 2019–2021 분야별 무작위 표본에서 마지막 저자(PI) 추출
2) 해당 PI들의 2019–2026 전체 논문(마지막 저자인 것) 수집
3) 논문별 LLM marker 점수 → 사전기간 분포로 임계값 보정 → 'LLM 흔적' 플래그
4) PI 최초 도입 분기(처치 코호트), 미처치 PI 수, PI×연도 패널 생성

사용: python s3_pi_panel.py [PI_per_field=100] [seed_sample=1500]
"""
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

import openalex as oa
from config import CHATGPT_DATE, FIELDS, MARKERS, OUT

K = int(sys.argv[1]) if len(sys.argv) > 1 else 100
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
SEL = ("id,doi,publication_date,authorships,abstract_inverted_index,cited_by_count,"
       "referenced_works_count,primary_topic,topics")

# 형태 변형 포함 정규식 (delve/delves/delved/delving, underscore(s|d), ...)
STEM = {m: re.compile(r"\b" + re.escape(m[:-1] if m.endswith("e") else m) + r"\w*\b", re.I)
        for m in MARKERS}
TOKEN = re.compile(r"\b\w+\b")


def marker_stats(text):
    n_tok = len(TOKEN.findall(text)) or 1
    hits = {m: len(p.findall(text)) for m, p in STEM.items()}
    total = sum(hits.values())
    return total / n_tok * 100, sum(1 for v in hits.values() if v)


def last_author(w):
    au = w.get("authorships") or []
    if len(au) < 2:              # 단독저자 논문은 PI 식별에서 제외
        return None
    a = au[-1].get("author") or {}
    return a.get("id")


# 1) PI 표본
pis = {}
for name, sf in FIELDS.items():
    ws = oa.sample_works(f"primary_topic.subfield.id:{sf},publication_year:2019-2021,"
                         "type:article,has_abstract:true", "id,authorships", NSEED, seed=7)
    ids = [last_author(w) for w in ws]
    ids = [i for i in dict.fromkeys(ids) if i]
    for i in ids[:K]:
        pis.setdefault(i.split("/")[-1], name)
print(f"PI 표본: {len(pis)}명 ({Counter(pis.values())})")

# 2) PI별 논문 수집 (50명씩 OR 필터)
recs = []
ids = list(pis)
for b in range(0, len(ids), 50):
    batch = ids[b:b + 50]
    flt = ("authorships.author.id:" + "|".join(batch) +
           ",publication_year:2019-2026,type:article")
    for w in oa.iter_works(flt, SEL):
        la = last_author(w)
        if not la or la.split("/")[-1] not in pis:
            continue
        text = oa.abstract_text(w.get("abstract_inverted_index"))
        score, n_distinct = marker_stats(text) if text else (np.nan, 0)
        subs = {t["subfield"]["id"].split("/")[-1] for t in (w.get("topics") or [])}
        recs.append({
            "work_id": w["id"].split("/")[-1], "doi": w.get("doi"),
            "pi": la.split("/")[-1], "pi_field": pis[la.split("/")[-1]],
            "pub_date": w.get("publication_date"),
            "n_authors": len(w.get("authorships") or []),
            "has_abstract": bool(text), "n_tokens": len(TOKEN.findall(text)),
            "marker_per100": score, "n_distinct_markers": n_distinct,
            "n_topic_subfields": len(subs),
            "cited_by": w.get("cited_by_count"), "n_refs": w.get("referenced_works_count"),
        })
    print(f"  batch {b // 50 + 1}/{-(-len(ids) // 50)} 누적 논문 {len(recs)}")

df = pd.DataFrame(recs).drop_duplicates("work_id")
df["pub_date"] = pd.to_datetime(df.pub_date, errors="coerce")
df = df.dropna(subset=["pub_date"])
df["year"] = df.pub_date.dt.year
df["quarter"] = df.pub_date.dt.to_period("Q").astype(str)
df["post"] = df.pub_date > pd.Timestamp(CHATGPT_DATE)

# 3) 임계값: 사전기간(ChatGPT 이전) 초록의 99퍼센타일 + 서로 다른 marker 2개 이상
pre = df[~df.post & df.has_abstract]
thr = float(np.nanpercentile(pre.marker_per100, 99))
df["llm_flag"] = (df.marker_per100 > thr) & (df.n_distinct_markers >= 2)
fp_pre = df.loc[~df.post & df.has_abstract, "llm_flag"].mean()
print(f"\n임계값(사전 p99) = {thr:.3f} marker/100 tokens; 사전기간 플래그율(위양성 하한) = {fp_pre:.3%}")
print("연도별 플래그율:\n", df[df.has_abstract].groupby("year").llm_flag.mean().round(3).to_string())

# 민감도: 임계값 정의별 연도별 플래그율과 처치 PI 수
sens = []
for q in (90, 95, 99):
    t = float(np.nanpercentile(pre.marker_per100, q))
    for k in (1, 2):
        f = (df.marker_per100 > t) & (df.n_distinct_markers >= k)
        rate = f[df.has_abstract].groupby(df.year).mean()
        tp = df[df.post & f].pi.nunique()
        sens.append({"pctl": q, "min_distinct": k, "threshold": round(t, 3),
                     "pre_rate": round(f[~df.post & df.has_abstract].mean(), 4),
                     **{f"rate_{y}": round(rate.get(y, np.nan), 4) for y in range(2022, 2027)},
                     "n_treated_pi": tp})
sens = pd.DataFrame(sens)
sens.to_csv(OUT / "s3_threshold_sensitivity.csv", index=False)
print("\n임계값 민감도:\n", sens.to_string(index=False))

# 4) PI 처치 코호트
pi = (df.groupby("pi").agg(field=("pi_field", "first"),
                           n_pre=("post", lambda s: int((~s).sum())),
                           n_post=("post", "sum")))
first = df[df.post & df.llm_flag].groupby("pi").pub_date.min()
pi["first_adopt"] = first
pi["first_adopt_q"] = first.dt.to_period("Q").astype(str)
pi["pre_flag"] = df[~df.post & df.llm_flag].groupby("pi").size()
pi["pre_flag"] = pi.pre_flag.fillna(0).astype(int)
elig = pi[(pi.n_pre >= 2) & (pi.n_post >= 2)]
print(f"\nPI {len(pi)}명 중 사전·사후 각 2편 이상: {len(elig)}명")
print(f"  처치(최초 플래그 발생) PI: {elig.first_adopt.notna().sum()}명, "
      f"미처치 PI: {elig.first_adopt.isna().sum()}명, 사전기간 플래그 보유 PI: {(elig.pre_flag > 0).sum()}명")
print("\n분야별:\n", elig.assign(treated=elig.first_adopt.notna())
      .groupby("field").treated.agg(["sum", "count"]).to_string())
print("\n처치 코호트(최초 도입 분기):\n", elig.first_adopt_q.value_counts().sort_index().to_string())

# PI × 연도 패널
panel = (df.groupby(["pi", "year"]).agg(n_papers=("work_id", "size"),
                                         mean_cites=("cited_by", "mean"),
                                         mean_refs=("n_refs", "mean"),
                                         mean_authors=("n_authors", "mean"),
                                         mean_topic_subfields=("n_topic_subfields", "mean"),
                                         flag_share=("llm_flag", "mean"))
         .reset_index().merge(pi[["field", "first_adopt"]], left_on="pi", right_index=True))
panel["g"] = panel.first_adopt.dt.year          # CS(2021) 코호트 변수 (미처치=NaN→0)
panel["g"] = panel.g.fillna(0).astype(int)
panel["event_time"] = np.where(panel.g > 0, panel.year - panel.g, np.nan)

df.to_csv(OUT / "s3_pi_works.csv", index=False)
pi.to_csv(OUT / "s3_pi_cohorts.csv")
panel.to_csv(OUT / "s3_pi_year_panel.csv", index=False)
print(f"\n저장: s3_pi_works.csv ({len(df)}편), s3_pi_cohorts.csv, s3_pi_year_panel.csv ({len(panel)}행)")
