"""S10. 연도별로 재보정되는 LLM 과잉 어휘 탐지기 (Kobak et al. 2024/2025 방식의 변형).

1) 말뭉치(분야×연도 무작위 초록)를 선정용 50% / 평가용 50%로 나눈다.
2) 선정용에서 연도 t(2023–2026)별 과잉 어휘 E_t를 고른다.
   q_t(w) = p_2022 + (t−2022)·max(p_2022 − p_2021, 0)  (반사실 빈도, Kobak)
   기준: (r=p/q ≥ 2 & p ≥ 0.001) 또는 (δ=p−q ≥ 0.005 & r ≥ 1.2)
   + 문체성 필터: 7개 분야 중 6개 이상에서 같은 방향으로 증가(주제어는 특정 분야에만 몰림)
   + 사전 추세 필터: 2021→2022 증가폭이 2022 빈도의 25% 이하
   + 명시적 주제어(llm, chatgpt, covid 등) 제외, 과잉 폭 상위 50개
   + 영어 초록만 사용(비영어 초록 비율이 2023년 7% → 2026년 14%로 늘어 오탐 유발)
3) 평가용에서
   - 하한 추정 Δ_t = p_t(E_t 중 하나 이상 포함) − 반사실값  (LLM 가공 초록 비율의 하한)
   - 고정 14개 marker(S2)와 '2024년 어휘 고정' 탐지기와 비교 → 2025–26 탐지력 감소의 원인 진단
4) 논문 단위 점수: Σ_{w∈E_t∩doc} log r_t(w); 임계값 = 사전기간(2019–21) 평가용 초록의 99퍼센타일
결과는 outputs/s10_detector.json(탐지기 정의)으로 저장되어 detector.py가 사용한다.
"""
import json
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer

from config import MARKERS, OUT, ROOT

TOPICAL = {"llm", "llms", "chatgpt", "gpt", "generative", "language", "languages", "covid",
           "sars", "cov", "pandemic", "mpox", "monkeypox", "omicron", "transformer", "transformers",
           "agent", "agents", "agentic", "multimodal", "prompt", "prompts", "prompting", "diffusion",
           "foundation", "openai", "gemini", "claude", "copilot", "artificial", "intelligence"}
POST = [2023, 2024, 2025, 2026]
TOPK = 50   # 과잉 폭(δ) 상위 K개만 사용: 희귀어·잡음 억제

df = pd.read_csv(ROOT / ".corpus_abstracts.csv.gz")
# 영어 초록만 사용: 2025–26년 비영어 초록 증가(구성 변화)가 과잉 어휘로 오인되는 것을 방지
from detector import is_english  # noqa: E402
eng_share = df.assign(e=df.text.map(is_english)).groupby("year").e.mean()
print("영어 초록 비율:", eng_share.round(3).to_dict())
df = df[df.text.map(is_english)].reset_index(drop=True)
rng = np.random.default_rng(0)
df["half"] = np.where(rng.random(len(df)) < 0.5, "select", "eval")
print("말뭉치:", len(df), df.groupby("year").size().to_dict())

vec = CountVectorizer(binary=True, lowercase=True, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", min_df=20)
X = vec.fit_transform(df.text).tocsc()
vocab = np.array(vec.get_feature_names_out())
keep_cols = ~np.isin(vocab, list(TOPICAL))


def docfreq(mask):
    m = np.asarray(mask)
    return np.asarray(X[m].mean(axis=0)).ravel() if m.sum() else np.zeros(len(vocab))


def counterfactual(p21, p22, t):
    return p22 + (t - 2022) * np.maximum(p22 - p21, 0)


sel = df.half.values == "select"
fields = df.field.unique()
# 분야 균등 가중 문서빈도
P = {y: np.mean([docfreq(sel & (df.year.values == y) & (df.field.values == f)) for f in fields], axis=0)
     for y in range(2019, 2027)}
PF = {(f, y): docfreq(sel & (df.year.values == y) & (df.field.values == f))
      for f in fields for y in (2021, 2022, 2023, 2024, 2025, 2026)}

det = {"years": {}, "vocab_note": "binary doc presence, lowercase, alpha>=3"}
tables = []
for t in POST:
    q = np.maximum(counterfactual(P[2021], P[2022], t), 1e-5)
    p = P[t]
    r, d = p / q, p - q
    up = sum((PF[(f, t)] > counterfactual(PF[(f, 2021)], PF[(f, 2022)], t)).astype(int) for f in fields)
    stable_pre = np.maximum(P[2022] - P[2021], 0) <= 0.25 * np.maximum(P[2022], 1e-5)  # 사전 증가 추세 없음
    cand = (((r >= 2) & (p >= 1e-3)) | ((d >= 0.005) & (r >= 1.2))) & (up >= 6) & keep_cols & stable_pre
    tb = pd.DataFrame({"word": vocab[cand], "p": p[cand], "q": q[cand], "ratio": r[cand],
                       "delta": d[cand], "n_fields_up": up[cand], "year": t})
    n_cand = len(tb)
    rare = tb[(tb.q < 0.01) & (tb.ratio >= 2)].word.tolist()   # 하한 추정용(포화 방지)
    det.setdefault("rare", {})[str(t)] = rare
    tb = tb.sort_values("delta", ascending=False).head(TOPK).sort_values("ratio", ascending=False)
    tables.append(tb)
    det["years"][str(t)] = {w: float(np.log(x)) for w, x in zip(tb.word, tb.ratio)}
    print(f"\n{t}: 후보 {n_cand}개 → 과잉 폭 상위 {len(tb)}개; 과잉비 순 상위 25:", ", ".join(tb.word.head(25)))
allw = pd.concat(tables)
allw.to_csv(OUT / "s10_excess_words.csv", index=False)

# 연도 간 어휘 집합 유사도
sets = {t: set(det["years"][str(t)]) for t in POST}
jac = pd.DataFrame([[len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1) for b in POST] for a in POST],
                   index=POST, columns=POST)
print("\n연도별 과잉 어휘 집합의 Jaccard 유사도:\n", jac.round(2).to_string())
only = {t: sorted(sets[t] - set().union(*[sets[s] for s in POST if s != t]),
                  key=lambda w: -det["years"][str(t)][w])[:15] for t in POST}
for t in POST:
    print(f"  {t}에만 있는 어휘:", ", ".join(only[t]))

# 사전기간 규칙: 합집합 어휘, 평균 가중치
union = {}
for t in POST:
    for w, v in det["years"][str(t)].items():
        union.setdefault(w, []).append(v)
det["years"]["pre"] = {w: float(np.mean(v)) for w, v in union.items()}

# 3) 평가: 하한 Δ_t (분야 균등 가중)
ev = ~sel
col = {w: i for i, w in enumerate(vocab)}
Xr = X.tocsr()


def any_of(words, mask):
    idx = [col[w] for w in words if w in col]
    if not idx:
        return np.zeros(mask.sum(), bool)
    return np.asarray(Xr[np.where(mask)[0]][:, idx].sum(axis=1)).ravel() > 0


def frac_any(words, y):
    return np.mean([any_of(words, ev & (df.year.values == y) & (df.field.values == f)).mean() for f in fields])


old_re = re.compile(r"\b(" + "|".join(m[:-1] if m.endswith("e") else m for m in MARKERS) + r")\w*", re.I)
old_words = [w for w in vocab if old_re.fullmatch(w)]
rows = []
rare_sets = {t: set(det["rare"][str(t)]) for t in POST}
for name, getset in [("rare_year_specific", lambda t: rare_sets[t]), ("rare_frozen_2024", lambda t: rare_sets[2024]),
                     ("top50_year_specific", lambda t: sets[t]),
                     ("fixed_14_markers", lambda t: set(old_words))]:
    for t in POST:
        G = getset(t)
        pf = {y: frac_any(G, y) for y in (2021, 2022, t)}
        cf = counterfactual(pf[2021], pf[2022], t)
        rows.append({"detector": name, "year": t, "n_words": len(G), "share_any": pf[t],
                     "counterfactual": cf, "lower_bound_delta": pf[t] - cf})
lb = pd.DataFrame(rows)
lb.to_csv(OUT / "s10_lower_bound.csv", index=False)
print("\nLLM 가공 초록 비율의 하한(Δ, 평가용 절반, 분야 균등 가중):\n",
      lb.pivot(index="year", columns="detector", values="lower_bound_delta").round(4).to_string())

# 분야별 하한 (연도별 어휘)
fl = []
for f in fields:
    for t in POST:
        G = rare_sets[t]
        pf = {y: any_of(G, ev & (df.year.values == y) & (df.field.values == f)).mean() for y in (2021, 2022, t)}
        fl.append({"field": f, "year": t, "lower_bound_delta": pf[t] - counterfactual(pf[2021], pf[2022], t)})
fl = pd.DataFrame(fl)
fl.to_csv(OUT / "s10_lower_bound_by_field.csv", index=False)
print("\n분야별 하한(연도별 희귀 과잉 어휘):\n", fl.pivot(index="year", columns="field", values="lower_bound_delta").round(3).to_string())

# 4) 논문 점수와 임계값
from detector import Detector  # noqa: E402
json.dump(det, open(OUT / "s10_detector.json", "w"), indent=0)
D = Detector(OUT / "s10_detector.json", calibrate=False)
evd = df[ev].copy()
pre_ev = evd[evd.year <= 2021]
thr = {}
for key in ["pre"] + [str(t) for t in POST]:
    s = pre_ev.text.map(lambda x: D.raw_score(x, key))
    thr[key] = float(np.percentile(s, 99))
det["thresholds_p99_pre"] = thr
json.dump(det, open(OUT / "s10_detector.json", "w"), indent=0)
D = Detector(OUT / "s10_detector.json")
evd["score"], evd["flag"] = zip(*[D.score(x, y) for x, y in zip(evd.text, evd.year)])
evd["old_flag"] = evd.text.map(lambda x: len({m.group(1).lower() for m in old_re.finditer(x)}) >= 1)
rates = evd.groupby("year")[["flag", "old_flag"]].mean()
rates.to_csv(OUT / "s10_flag_rates.csv")
print("\n평가용 초록의 연도별 플래그율 (새 탐지기: 연도별 어휘·사전 p99 / 기존: marker 1개 이상):\n",
      rates.round(4).to_string())
print("임계값:", {k: round(v, 3) for k, v in thr.items()})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, d in lb[lb.detector != "top50_year_specific"].groupby("detector"):
    axes[0].plot(d.year, d.lower_bound_delta * 100, "o-", label=name)
axes[0].set_title("Lower bound of LLM-processed abstracts (%, Δ vs counterfactual)")
axes[0].legend(fontsize=8); axes[0].axhline(0, color="k", lw=0.5)
axes[1].plot(rates.index, rates.flag * 100, "o-", label="new detector (year-specific, pre p99)")
axes[1].plot(rates.index, rates.old_flag * 100, "s--", label="old: ≥1 of 14 fixed markers")
axes[1].axvline(2022.9, color="grey", lw=0.8); axes[1].set_title("Paper-level flag rate (%), held-out half")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "s10_detector.png", dpi=150)
