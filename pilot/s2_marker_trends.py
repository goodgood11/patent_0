"""S2. LLM 특유 어휘(marker)의 분야×연도 출현 비율과 2019–22 추세 대비 초과분.

분야 단위 LLM 확산 곡선(처치 강도의 대리지표)을 얻고,
분야 간 확산 시점·강도 차이를 확인한다.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import openalex as oa
from config import CONTROLS, FIELDS, MARKERS, OUT, YEARS

rows = []
for name, sf in FIELDS.items():
    base = (f"primary_topic.subfield.id:{sf},publication_year:{YEARS[0]}-{YEARS[-1]},"
            "type:article,has_abstract:true")
    denom = oa.group_by(base, "publication_year")
    for w in MARKERS + CONTROLS:
        num = oa.group_by(base + f",title_and_abstract.search:{w}", "publication_year")
        for y in YEARS:
            d = denom.get(str(y), 0)
            rows.append({"field": name, "word": w, "kind": "marker" if w in MARKERS else "control",
                         "year": y, "n_hit": num.get(str(y), 0), "n_total": d,
                         "share": num.get(str(y), 0) / d if d else np.nan})
df = pd.DataFrame(rows)

# 2019–2022 선형추세 외삽 대비 초과 비율(excess)
def excess(g):
    pre = g[g.year <= 2022]
    b = np.polyfit(pre.year, pre.share, 1) if pre.share.notna().sum() >= 2 else (0, pre.share.mean())
    g = g.copy()
    g["expected"] = np.polyval(b, g.year)
    g["excess"] = g.share - g.expected
    g["ratio_to_2022"] = g.share / pre[pre.year == 2022].share.iloc[0] if len(pre[pre.year == 2022]) else np.nan
    return g

df = pd.concat([excess(g) for _, g in df.groupby(["field", "word"])], ignore_index=True)
df.to_csv(OUT / "s2_marker_word_year.csv", index=False)

# 분야별 '하나 이상의 marker' 대신 marker 비율의 평균 비(ratio)를 요약 지수로 사용
idx = (df[df.kind == "marker"].groupby(["field", "year"]).ratio_to_2022.median()
       .unstack("field"))
ctl = (df[df.kind == "control"].groupby(["field", "year"]).ratio_to_2022.median()
       .unstack("field"))
idx.to_csv(OUT / "s2_marker_index.csv")
print("Marker 지수 (2022=1, 어휘별 중앙값):\n", idx.round(2).to_string())
print("\nControl 지수 (2022=1):\n", ctl.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
for f in idx.columns:
    ls = "--" if f == "AI_ref" else "-"
    axes[0].plot(idx.index, idx[f], ls, marker="o", label=f)
    axes[1].plot(ctl.index, ctl[f], ls, marker="o", label=f)
for ax, t in zip(axes, ["LLM marker words (median ratio, 2022=1)", "Control words (2022=1)"]):
    ax.axvline(2022.9, color="grey", lw=0.8)
    ax.set_title(t); ax.set_xlabel("Publication year")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "s2_marker_index.png", dpi=150)

top = (df[(df.kind == "marker") & (df.year == 2025)].groupby("word").ratio_to_2022.median()
       .sort_values(ascending=False))
print("\n2025년 어휘별 상승배율(분야 중앙값):\n", top.round(2).to_string())
