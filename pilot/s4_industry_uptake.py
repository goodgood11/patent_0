"""S4. 빠르게 관측 가능한 상용화 대리지표: 출판 후 24개월 내 '기업 소속 저자'가 쓴 인용 논문 수.

특허 인용(H2)이 관측되기 전 단계의 파일럿. LLM 플래그 논문 vs 같은 PI 표본의 비플래그 논문을
기술통계로 비교한다(인과효과 아님).
사용: python s4_industry_uptake.py [n_per_group=150]
"""
import sys

import pandas as pd

import openalex as oa
from config import OUT

N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
df = pd.read_csv(OUT / "s3_pi_works.csv", parse_dates=["pub_date"])
win = df[(df.pub_date >= "2023-01-01") & (df.pub_date <= "2024-06-30") & df.has_abstract]

# 비교집단: 같은 분야·연도 분포를 맞춘 비플래그 논문
treat = win[win.llm_flag]
ctrl = (win[~win.llm_flag].groupby(["pi_field", win.pub_date.dt.year], group_keys=False)
        .apply(lambda g: g.sample(min(len(g), max(1, int(round(N / max(len(treat), 1) *
               (treat.pi_field.eq(g.name[0]) & treat.pub_date.dt.year.eq(g.name[1])).sum())))),
                                  random_state=1)))
sample = pd.concat([treat.head(N).assign(group="LLM_flag"), ctrl.head(N).assign(group="no_flag")])

rows = []
for r in sample.itertuples():
    end = (r.pub_date + pd.DateOffset(months=24)).strftime("%Y-%m-%d")
    base = f"cites:{r.work_id},to_publication_date:{end}"
    n_all = oa.count(base)
    n_co = oa.count(base + ",authorships.institutions.type:company")
    rows.append({"work_id": r.work_id, "group": r.group, "field": r.pi_field,
                 "year": r.pub_date.year, "cites_24m": n_all, "company_cites_24m": n_co})
out = pd.DataFrame(rows)
out["any_company_24m"] = out.company_cites_24m > 0
out.to_csv(OUT / "s4_industry_uptake.csv", index=False)
summ = out.groupby("group").agg(n=("work_id", "size"), mean_cites_24m=("cites_24m", "mean"),
                                mean_company_cites=("company_cites_24m", "mean"),
                                share_any_company=("any_company_24m", "mean"))
print(summ.round(3).to_string())
summ.to_csv(OUT / "s4_industry_uptake_summary.csv")
