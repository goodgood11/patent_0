"""S10 강건성: 2026년 과잉 어휘의 주제 오염(ML·통계 방법론 용어 확산) 점검.

S10의 2026년 희귀 과잉 어휘에는 ablation, permutation, shapley, rmse 같은 방법론 용어가 섞여 있다.
AI 방법이 다른 분야로 퍼지면 이런 단어가 문체 변화가 아니어도 늘 수 있어 하한이 과대추정될 수 있다.
S10과 같은 선정·평가 절차(같은 50/50 분할, 같은 기준)에서 다음을 바꿔 하한 Δ_t를 다시 계산한다.

  base        : S10 그대로
  no_methods  : 손으로 고른 ML·통계·계산 방법론 용어(METHOD_TERMS)를 후보에서 제외
  no_ai_vocab : 자료 기반 제외 — 사전기간(2019–22) AI 분야 빈도가 나머지 6개 분야 평균의 2배 이상인 단어
  no_ai_field : AI 참조 분야를 선정·평가에서 모두 빼고 6개 분야로 다시 선정
  strict      : no_methods + no_ai_vocab + no_ai_field 동시 적용

출력: outputs/s10_robustness_lower_bound.csv, outputs/s10_robustness_words.csv
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from config import OUT, ROOT
from detector import is_english

TOPICAL = {"llm", "llms", "chatgpt", "gpt", "generative", "language", "languages", "covid",
           "sars", "cov", "pandemic", "mpox", "monkeypox", "omicron", "transformer", "transformers",
           "agent", "agents", "agentic", "multimodal", "prompt", "prompts", "prompting", "diffusion",
           "foundation", "openai", "gemini", "claude", "copilot", "artificial", "intelligence"}
# ML·통계·계산 방법론 용어 (문체어가 아니라 방법의 확산으로 늘 수 있는 단어)
METHOD_TERMS = {
    "ablation", "architectures", "architecture", "artifacts", "gradients", "gradient", "regularization",
    "hierarchical", "multilayer", "pixel", "rmse", "shapley", "spearman", "permutation", "polynomial",
    "variance", "median", "statistics", "uncertainty", "predictor", "predictors", "predicts", "ranking",
    "rankings", "metrics", "benchmark", "benchmarks", "benchmarking", "dataset", "datasets", "curated",
    "workflows", "workflow", "reasoning", "modal", "modular", "configurations", "reconfiguration",
    "specification", "specifications", "fisher", "hoc", "paired", "matched", "proxy", "drift",
    "calibration", "interpretability", "explainable", "explainability", "inference", "embedding",
    "embeddings", "learning", "neural", "deep", "training", "trained", "classifier", "classifiers",
    "scalability", "triage", "standardized", "descriptive", "exploratory", "cumulative", "sparse",
    "canonical", "formulation", "physics", "correction", "discrimination", "indicators", "plausibility",
}
POST = [2023, 2024, 2025, 2026]
TOPK = 50

df = pd.read_csv(ROOT / ".corpus_abstracts.csv.gz")
df = df[df.text.map(is_english)].reset_index(drop=True)
rng = np.random.default_rng(0)                      # S10과 같은 분할
df["half"] = np.where(rng.random(len(df)) < 0.5, "select", "eval")
vec = CountVectorizer(binary=True, lowercase=True, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", min_df=20)
X = vec.fit_transform(df.text).tocsr()
vocab = np.array(vec.get_feature_names_out())
col = {w: i for i, w in enumerate(vocab)}
sel = df.half.values == "select"
ev = ~sel
YR, FL = df.year.values, df.field.values
ALL_FIELDS = sorted(df.field.unique())


def docfreq(mask):
    return np.asarray(X[mask].mean(axis=0)).ravel() if mask.sum() else np.zeros(len(vocab))


def cf(p21, p22, t):
    return p22 + (t - 2022) * np.maximum(p22 - p21, 0)


# 자료 기반 AI 특징어: 사전기간 AI 분야 빈도 ≥ 2 × 다른 분야 평균 (그리고 AI 분야 빈도 ≥ 0.001)
pre = YR <= 2022
p_ai = docfreq(pre & (FL == "AI_ref"))
p_oth = np.mean([docfreq(pre & (FL == f)) for f in ALL_FIELDS if f != "AI_ref"], axis=0)
AI_VOCAB = set(vocab[(p_ai >= 2 * np.maximum(p_oth, 1e-5)) & (p_ai >= 1e-3)])
print("자료 기반 AI 특징어 수:", len(AI_VOCAB))


def select_rare(fields, exclude):
    nf = len(fields)
    P = {y: np.mean([docfreq(sel & (YR == y) & (FL == f)) for f in fields], axis=0) for y in (2021, 2022, *POST)}
    PF = {(f, y): docfreq(sel & (YR == y) & (FL == f)) for f in fields for y in (2021, 2022, *POST)}
    keep = ~np.isin(vocab, list(TOPICAL | exclude))
    out = {}
    for t in POST:
        q = np.maximum(cf(P[2021], P[2022], t), 1e-5)
        p = P[t]
        r, d = p / q, p - q
        up = sum((PF[(f, t)] > cf(PF[(f, 2021)], PF[(f, 2022)], t)).astype(int) for f in fields)
        stable = np.maximum(P[2022] - P[2021], 0) <= 0.25 * np.maximum(P[2022], 1e-5)
        need_up = nf - 1                              # 7개 중 6개 → 6개 중 5개
        cand = (((r >= 2) & (p >= 1e-3)) | ((d >= 0.005) & (r >= 1.2))) & (up >= need_up) & keep & stable
        out[t] = set(vocab[cand & (q < 0.01) & (r >= 2)])
    return out


def any_frac(words, mask):
    idx = [col[w] for w in words if w in col]
    if not idx or not mask.sum():
        return 0.0
    return float((np.asarray(X[np.where(mask)[0]][:, idx].sum(axis=1)).ravel() > 0).mean())


def lower_bound(words, t, fields):
    pf = {y: np.mean([any_frac(words, ev & (YR == y) & (FL == f)) for f in fields]) for y in (2021, 2022, t)}
    c = cf(pf[2021], pf[2022], t)
    return pf[t], c, pf[t] - c


SPECS = {
    "base": (ALL_FIELDS, set()),
    "no_methods": (ALL_FIELDS, METHOD_TERMS),
    "no_ai_vocab": (ALL_FIELDS, AI_VOCAB),
    "no_ai_field": ([f for f in ALL_FIELDS if f != "AI_ref"], set()),
    "strict": ([f for f in ALL_FIELDS if f != "AI_ref"], METHOD_TERMS | AI_VOCAB),
}
rows, words = [], []
for name, (fields, excl) in SPECS.items():
    rare = select_rare(fields, excl)
    for t in POST:
        s, c, d = lower_bound(rare[t], t, fields)
        rows.append({"spec": name, "year": t, "n_fields": len(fields), "n_words": len(rare[t]),
                     "share_any": s, "counterfactual": c, "lower_bound_delta": d})
        words.append({"spec": name, "year": t, "words": " ".join(sorted(rare[t]))})
lb = pd.DataFrame(rows)
lb.to_csv(OUT / "s10_robustness_lower_bound.csv", index=False)
pd.DataFrame(words).to_csv(OUT / "s10_robustness_words.csv", index=False)
print(lb.pivot(index="year", columns="spec", values="lower_bound_delta").mul(100).round(1).to_string())
print(lb.pivot(index="year", columns="spec", values="n_words").to_string())
base26 = set(pd.DataFrame(words).query("spec=='base' and year==2026").words.iloc[0].split())
print("2026 base 어휘 중 방법론 용어:", sorted(base26 & METHOD_TERMS))
print("2026 base 어휘 중 AI 특징어:", sorted(base26 & AI_VOCAB))
