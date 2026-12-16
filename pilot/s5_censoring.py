"""S5. 특허 인용(H2) 관측 가능 기간 점검.

가정: 특허 출원→공개 18개월, 논문-특허 매칭 DB(Reliance on Science 등) 갱신 지연을
DB_LAG개월로 둘 때, 출판 분기별로 '24개월 인용 창'을 완전히 관측할 수 있는 시점을 계산한다.
사용: python s5_censoring.py [data_cutoff=2026-12-01] [db_lag_months=12]
"""
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUT

CUTOFF = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-12-01")
DB_LAG = int(sys.argv[2]) if len(sys.argv) > 2 else 12
PUB_LAG = 18

# 실제로 관측된 특허 출원일의 상한 = cutoff - DB 지연 - 공개 지연
obs_filing_max = CUTOFF - pd.DateOffset(months=DB_LAG + PUB_LAG)
qs = pd.period_range("2019Q1", "2026Q4", freq="Q")
rows = []
for q in qs:
    start = q.end_time.normalize()
    observable = max(0, (obs_filing_max.year - start.year) * 12 + obs_filing_max.month - start.month)
    rows.append({"pub_quarter": str(q), "observable_months": observable,
                 "full_24m_window": observable >= 24,
                 "full_window_available_on": (start + pd.DateOffset(months=24 + PUB_LAG + DB_LAG)).date()})
t = pd.DataFrame(rows)
t.to_csv(OUT / "s5_patent_window.csv", index=False)
print(f"데이터 기준일 {CUTOFF.date()}, DB 지연 {DB_LAG}개월 → 관측 가능한 특허 출원일 상한 {obs_filing_max.date()}")
print(t.to_string(index=False))

# 처치 PI 논문 중 24개월 창 관측 가능 비율
try:
    w = pd.read_csv(OUT / "s3_pi_works.csv", parse_dates=["pub_date"])
    w["pub_quarter"] = w.pub_date.dt.to_period("Q").astype(str)
    w = w.merge(t[["pub_quarter", "full_24m_window"]], on="pub_quarter", how="left")
    post = w[w.pub_date > "2022-11-30"]
    print(f"\nChatGPT 이후 PI 논문 {len(post)}편 중 24개월 특허 창 관측 가능: "
          f"{post.full_24m_window.mean():.1%} (LLM 플래그 논문: {post[post.llm_flag].full_24m_window.mean():.1%})")
except FileNotFoundError:
    pass

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.bar(t.pub_quarter, t.observable_months, color=["#4C72B0" if f else "#DD8452" for f in t.full_24m_window])
ax.axhline(24, color="k", lw=0.8, ls="--")
ax.axvline(list(t.pub_quarter).index("2022Q4"), color="grey", lw=0.8)
ax.set_ylabel("Observable months of patent citations")
ax.set_title(f"Observable patent-citation window by publication quarter (cutoff {CUTOFF.date()}, DB lag {DB_LAG}m)")
plt.xticks(rotation=90, fontsize=7); plt.tight_layout()
plt.savefig(OUT / "s5_patent_window.png", dpi=150)
