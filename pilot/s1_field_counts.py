"""S1. 대상 분야별 연도별 논문 수와 초록 확보율 → 표본 규모 점검."""
import pandas as pd

import openalex as oa
from config import FIELDS, OUT, YEARS

rows = []
for name, sf in FIELDS.items():
    base = f"primary_topic.subfield.id:{sf},publication_year:{YEARS[0]}-{YEARS[-1]},type:article"
    allc = oa.group_by(base, "publication_year")
    absc = oa.group_by(base + ",has_abstract:true", "publication_year")
    for y in YEARS:
        a, b = allc.get(str(y), 0), absc.get(str(y), 0)
        rows.append({"field": name, "subfield_id": sf, "year": y, "n_articles": a,
                     "n_with_abstract": b, "abstract_share": round(b / a, 3) if a else None})

df = pd.DataFrame(rows)
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / "s1_field_counts.csv", index=False)
print(df.pivot(index="year", columns="field", values="n_with_abstract").to_string())
print("\n초록 확보율:\n", df.pivot(index="year", columns="field", values="abstract_share").to_string())
