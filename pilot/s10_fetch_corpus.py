"""S10-a. 과잉 어휘 탐지용 말뭉치: 분야×연도별 무작위 초록 (PI 표본과 별도)."""
import sys

import pandas as pd

import openalex as oa
from config import FIELDS, OUT, YEARS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rows = []
for name, sf in FIELDS.items():
    for y in YEARS:
        ws = oa.sample_works(f"primary_topic.subfield.id:{sf},publication_year:{y},type:article,"
                             "has_abstract:true", "id,abstract_inverted_index", N, seed=2026)
        for w in ws:
            t = oa.abstract_text(w.get("abstract_inverted_index"))
            if t:
                rows.append({"work_id": w["id"].split("/")[-1], "field": name, "year": y, "text": t})
        print(name, y, len(ws), flush=True)
df = pd.DataFrame(rows).drop_duplicates("work_id")
df.to_parquet(OUT.parent / ".cache_corpus.parquet") if False else df.to_csv(OUT.parent / ".corpus_abstracts.csv.gz", index=False)
print("총", len(df))
