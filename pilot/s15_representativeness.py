"""S15. 표본 대표성 점검.

A. 초록 말뭉치(S10)
   A1. 모집단(7개 하위분야 article) 대비 OpenAlex 초록 확보율: 출판사별·연도별.
   A2. 평가용 절반에서 분야×연도당 300편을 뽑아 출판사·국가·OA 메타데이터를 받아
       모집단(초록 유무 무관 전체 article)과 구성 비교.
   A3. 출판사 구성을 전체 article 모집단에 맞춰 재가중했을 때 하한 Δ가 바뀌는가.
B. PI 패널(S3): 분석 포함 PI(사전·사후 각 2편 이상)와 제외 PI의 사전기간 특성 비교.
C. 기관 패널(S8): 기관의 국가·규모.
"""
import json

import numpy as np
import pandas as pd

import openalex as oa
from config import FIELDS, OUT, ROOT, YEARS
from detector import TOK, Detector, is_english

PUB = {"P4310320990": "Elsevier", "P4310319965": "Springer Nature", "P4310320595": "Wiley",
       "P4310310987": "MDPI", "P4310320527": "Frontiers", "P4310319808": "IEEE",
       "P4310320006": "ACS", "P4310319900": "Taylor & Francis"}


def pub_group(pid):
    return PUB.get(pid, "Other") if pid else "Unknown"


def grouped(flt, key):
    d = oa.get("works", {"filter": flt, "group_by": key})
    return {g["key"].split("/")[-1]: g["count"] for g in d["group_by"]}


# ---------- A1 ----------
rows = []
for name, sf in FIELDS.items():
    for y in YEARS:
        base = f"primary_topic.subfield.id:{sf},publication_year:{y},type:article"
        a = grouped(base, "primary_location.source.publisher_lineage")
        b = grouped(base + ",has_abstract:true", "primary_location.source.publisher_lineage")
        tot_a, tot_b = oa.count(base), oa.count(base + ",has_abstract:true")
        agg_a, agg_b = {}, {}
        for k, v in a.items():
            agg_a[pub_group(k)] = agg_a.get(pub_group(k), 0) + v
        for k, v in b.items():
            agg_b[pub_group(k)] = agg_b.get(pub_group(k), 0) + v
        # 출판사 정보 없는 논문 = 전체 − 출판사 있는 논문 (lineage는 다중일 수 있어 근사)
        for g in set(agg_a) | {"Unknown"}:
            rows.append({"field": name, "year": y, "publisher": g, "n_all": agg_a.get(g, 0),
                         "n_abstract": agg_b.get(g, 0), "field_total_all": tot_a, "field_total_abs": tot_b})
pop = pd.DataFrame(rows)
pop.to_csv(OUT / "s15_population_publishers.csv", index=False)
cov = pop.groupby(["publisher", "year"])[["n_all", "n_abstract"]].sum()
cov["abstract_share"] = cov.n_abstract / cov.n_all
pd.set_option("display.width", 220)
print("A1. 출판사별 초록 확보율(7개 분야 합):\n",
      cov.abstract_share.unstack("year").round(3).to_string())
tot = pop.groupby("year")[["field_total_all", "field_total_abs"]].first()  # placeholder
tot = pop.drop_duplicates(["field", "year"]).groupby("year")[["field_total_all", "field_total_abs"]].sum()
tot["share"] = tot.field_total_abs / tot.field_total_all
print("\n전체 초록 확보율:\n", tot.round(3).to_string())
share_all = cov.n_all.unstack("year")
print("\n출판사 구성(전체 article, %):\n", (100 * share_all / share_all.sum()).round(1).to_string())

# ---------- A2 ----------
df = pd.read_csv(ROOT / ".corpus_abstracts.csv.gz")
df = df[df.text.map(is_english)].reset_index(drop=True)
rng = np.random.default_rng(0)
df["half"] = np.where(rng.random(len(df)) < 0.5, "select", "eval")
ev = df[df.half == "eval"]
sub = ev.groupby(["field", "year"]).sample(n=300, random_state=15).reset_index(drop=True)
meta = {}
ids = sub.work_id.tolist()
for b in range(0, len(ids), 50):
    flt = "ids.openalex:" + "|".join(ids[b:b + 50])
    for x in oa.iter_works(flt, "id,primary_location,authorships,open_access,language"):
        pl = (x.get("primary_location") or {}).get("source") or {}
        lin = pl.get("host_organization_lineage") or []
        au = x.get("authorships") or []
        c_first = [c for c in ((au[0].get("countries") if au else None) or [])]
        c_any = {c for a in au for c in (a.get("countries") or [])}
        meta[x["id"].split("/")[-1]] = {
            "publisher": pub_group(lin[0].split("/")[-1] if lin else None),
            "first_country": c_first[0] if c_first else None, "countries": "|".join(sorted(c_any)),
            "oa": (x.get("open_access") or {}).get("is_oa")}
sub = sub.join(pd.DataFrame.from_dict(meta, orient="index"), on="work_id")
print(f"\nA2. 하위표본 {len(sub)}편, 메타데이터 확보 {sub.publisher.notna().mean():.1%}")

# 국가 비교: 모집단은 '해당 국가 저자가 한 명이라도 있는' 논문 수
CC = ["US", "CN", "GB", "DE", "IN", "KR", "JP"]
crow = []
for per, yrs in (("2019-2022", "2019-2022"), ("2023-2026", "2023-2026")):
    ya, yb = map(int, yrs.split("-"))
    s = sub[sub.year.between(ya, yb)]
    for name, sf in FIELDS.items():
        base = f"primary_topic.subfield.id:{sf},publication_year:{yrs},type:article"
        n = oa.count(base)
        gc = grouped(base, "authorships.institutions.country_code")
        ss = s[s.field == name]
        for c in CC:
            crow.append({"period": per, "field": name, "country": c, "pop_share": gc.get(c, 0) / n,
                         "corpus_share": ss.countries.fillna("").str.split("|").map(lambda l: c in l).mean()})
cty = pd.DataFrame(crow).groupby(["period", "country"])[["pop_share", "corpus_share"]].mean()
cty.to_csv(OUT / "s15_country_composition.csv")
print("\n국가 구성(해당 국가 저자 포함 논문 비율, 분야 평균):\n", (100 * cty).round(1).to_string())

# ---------- A3 재가중 하한 ----------
rare = {int(k): set(v) for k, v in json.load(open(OUT / "s10_detector.json"))["rare"].items()}
toks = sub.text.map(lambda t: set(x.lower() for x in TOK.findall(t)))
popw = pop.groupby(["field", "year", "publisher"]).n_all.sum()
popw = popw / popw.groupby(["field", "year"]).transform("sum")
sp = sub.groupby(["field", "year"]).publisher.value_counts(normalize=True)
sub["w"] = [popw.get((f, y, p), 0) / sp.get((f, y, p), np.nan) for f, y, p in zip(sub.field, sub.year, sub.publisher)]
sub["w"] = sub.w.fillna(0)
lb = []
for t in (2023, 2024, 2025, 2026):
    sub[f"r{t}"] = [bool(s & rare[t]) for s in toks]
    for wname in ("unweighted", "publisher_reweighted"):
        def share(y):
            vals = []
            for f in FIELDS:
                g = sub[(sub.field == f) & (sub.year == y)]
                wt = np.ones(len(g)) if wname == "unweighted" else g.w.values
                vals.append(np.average(g[f"r{t}"], weights=wt) if wt.sum() > 0 else np.nan)
            return np.nanmean(vals)
        s21, s22, st = share(2021), share(2022), share(t)
        lb.append({"year": t, "weights": wname, "lower_bound": st - (s22 + (t - 2022) * max(s22 - s21, 0))})
lb = pd.DataFrame(lb).pivot(index="year", columns="weights", values="lower_bound")
# 부트스트랩: 분야×연도 안 재표집으로 재가중−비가중 차이의 95% 구간
brng = np.random.default_rng(15)
cells = {k: g.index.values for k, g in sub.groupby(["field", "year"])}
draws = []
for _ in range(300):
    idx = np.concatenate([brng.choice(v, len(v)) for v in cells.values()])
    bs = sub.loc[idx]
    for t in (2023, 2024, 2025, 2026):
        out = {}
        for wname in ("unweighted", "publisher_reweighted"):
            def share(y):
                vals = []
                for f in FIELDS:
                    g = bs[(bs.field == f) & (bs.year == y)]
                    wt = np.ones(len(g)) if wname == "unweighted" else g.w.values
                    vals.append(np.average(g[f"r{t}"], weights=wt) if wt.sum() > 0 else np.nan)
                return np.nanmean(vals)
            s21, s22, st = share(2021), share(2022), share(t)
            out[wname] = st - (s22 + (t - 2022) * max(s22 - s21, 0))
        draws.append({"year": t, **out, "diff": out["publisher_reweighted"] - out["unweighted"]})
dr = pd.DataFrame(draws).groupby("year")
for c in ("unweighted", "publisher_reweighted", "diff"):
    lb[f"{c}_lo"] = dr[c].quantile(0.025); lb[f"{c}_hi"] = dr[c].quantile(0.975)
lb["diff"] = lb.publisher_reweighted - lb.unweighted
lb.to_csv(OUT / "s15_reweighted_lower_bound.csv")
print("\nA3. 출판사 구성 재가중 하한 (하위표본):\n", (100 * lb).round(1).to_string())

# 출판사별 flag 비율 (2024–26)
det = Detector(OUT / "s10_detector.json")
key = lambda y: str(min(max(int(y), 2023), 2026))
post = sub[sub.year >= 2024].copy()
post["flag"] = [det.raw_score(t, key(y)) > det.thr[key(y)] for t, y in zip(post.text, post.year)]
fp = post.groupby("publisher").agg(n=("flag", "size"), flag=("flag", "mean"))
fp.to_csv(OUT / "s15_flag_by_publisher.csv")
print("\n출판사별 플래그율(2024–26, 하위표본):\n", fp.round(3).to_string())

# ---------- B. PI 패널 ----------
w = pd.read_csv(OUT / "s3_pi_works.csv")
w["post"] = w.post.astype(str) == "True"
w["cites_norm"] = w.cited_by / w.groupby(["pi_field", "year"]).cited_by.transform("mean")
npre = w[~w.post].groupby("pi").size(); npost = w[w.post].groupby("pi").size()
allpi = w.pi.unique()
inc = set(npre[npre >= 2].index) & set(npost[npost >= 2].index)
pre = w[~w.post]
pi = pd.DataFrame({"pi": allpi})
pi["included"] = pi.pi.isin(inc)
g = pre.groupby("pi")
pi = pi.join(g.size().rename("pre_papers"), on="pi").join(g.n_authors.mean().rename("team"), on="pi") \
       .join(g.cites_norm.mean().rename("cites_norm"), on="pi") \
       .join(w.groupby("pi").pi_field.first().rename("field"), on="pi") \
       .join(npost.rename("post_papers"), on="pi")
pi["post_papers"] = pi.post_papers.fillna(0)
pi["no_post"] = pi.post_papers == 0
pb = pi.groupby("included").agg(n=("pi", "size"), pre_papers_mean=("pre_papers", "mean"),
                                pre_papers_median=("pre_papers", "median"), team=("team", "median"),
                                cites_norm=("cites_norm", "median"), no_post_share=("no_post", "mean"))
pb.to_csv(OUT / "s15_pi_selection.csv")
print("\nB. PI 표본: 분석 포함 vs 제외:\n", pb.round(3).to_string())
print("분야별 포함률:\n", pi.groupby("field").included.mean().round(3).to_string())

# ---------- C. 기관 ----------
ad = pd.read_csv(ROOT / "data" / "institution_ai_adoption.csv")
inst = []
for r in ad.itertuples():
    if not isinstance(r.openalex_ids, str):
        continue
    e = oa.get(f"institutions/{r.openalex_ids.split('|')[0]}", {})
    inst.append({"institution": r.institution, "country": r.country, "included": r.verified_2026_12,
                 "works_count": e.get("works_count"), "type": e.get("type")})
inst = pd.DataFrame(inst)
inst.to_csv(OUT / "s15_institutions.csv", index=False)
print("\nC. 기관: 국가별 수\n", inst.country.value_counts().to_string())
print("works_count 중앙값:", inst.works_count.median(), " 최소:", inst.works_count.min())
