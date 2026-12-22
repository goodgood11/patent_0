"""S6. 의미적 동질화 지표: 문체(style) 효과와 아이디어(content) 효과의 분리.

세 가지 표현을 사전기간(2019–2021) 논문으로만 학습한 '고정 공간'에 투영한다.
  R1 full     : 초록 전체 TF-IDF (불용어·문체어 포함) → LSA 200차원
  R2 content  : 불용어 + LLM 문체 어휘 + -ly 부사 제거 후 TF-IDF → LSA
  R3 refs     : 참고문헌 ID의 TF-IDF(서지결합) → LSA
지표
  sim_pre     : 논문 벡터와 '분야별 사전기간 중심점'의 코사인 유사도 (주류 수렴)
  pairwise    : 분야×연도 내 평균 쌍별 코사인 유사도 (집단 동질화)
LLM이 문체만 바꾼다면 R1에서만 차이가 나고 R2·R3에서는 차이가 사라져야 한다.

주의: SPECTER2 등 신경망 임베딩은 Hugging Face 접근이 필요하다. 이 파일럿은 LSA로 대체했다.
"""
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

import openalex as oa
from config import MARKERS, OUT

# Liang et al.(2024), Kobak et al.(2025) 등이 보고한 LLM 선호 어휘의 확장 목록(어간)
STYLE = set(MARKERS) | {
    "commendable", "innovative", "meticulous", "intricate", "notable", "versatile",
    "noteworthy", "invaluable", "pivotal", "potent", "ingenious", "cogent", "crucial",
    "additionally", "comprehensive", "enhancing", "enhance", "enhanced", "exhibited",
    "insights", "insight", "particularly", "potential", "valuable", "highlights",
    "highlighting", "emphasizing", "emphasize", "underscores", "underscoring", "delves",
    "delving", "showcase", "showcases", "showcased", "landscape", "paving", "foster",
    "fostering", "robust", "seamless", "seamlessly", "holistic", "nuanced", "multifaceted",
    "unveil", "unveiling", "unveils", "elucidate", "elucidating", "harnessing", "harness",
    "leveraging", "leverage", "realm", "tapestry", "intriguing", "profound", "remarkable",
    "remarkably", "furthermore", "moreover", "overall", "notably", "crucially", "vital",
    "essential", "significantly", "effectively", "substantial", "substantially", "promising",
}
STYLE_RE = re.compile(r"\b(" + "|".join(sorted(STYLE, key=len, reverse=True)) + r")\w*\b", re.I)
LY_RE = re.compile(r"\b\w+ly\b", re.I)


def content_only(t):
    return LY_RE.sub(" ", STYLE_RE.sub(" ", t))


# 1) S3 PI 논문에 초록 원문과 참고문헌 목록 붙이기
works = pd.read_csv(OUT / "s3_pi_works.csv", parse_dates=["pub_date"])
pis = works.pi.unique().tolist()
text, refs = {}, {}
for b in range(0, len(pis), 50):
    flt = ("authorships.author.id:" + "|".join(pis[b:b + 50]) +
           ",publication_year:2019-2026,type:article")
    for w in oa.iter_works(flt, "id,abstract_inverted_index,referenced_works"):
        k = w["id"].split("/")[-1]
        text[k] = oa.abstract_text(w.get("abstract_inverted_index"))
        refs[k] = " ".join(r.split("/")[-1] for r in (w.get("referenced_works") or []))
works["text"] = works.work_id.map(text).fillna("")
works["refs"] = works.work_id.map(refs).fillna("")
works["content"] = works.text.map(content_only)
works["field"] = works.pi_field
print(f"초록 확보 {(works.text.str.len() > 0).mean():.1%}, 참고문헌 확보 {(works.refs.str.len() > 0).mean():.1%}")

pre_mask = works.year <= 2021
# 표본 내/외 비대칭과 동일 PI 누수를 막기 위해 PI를 무작위로 반분:
# 학습 PI의 2019–21 논문으로만 공간·중심점을 학습하고, 측정은 평가 PI의 전 기간 논문으로만 한다.
rng0 = np.random.default_rng(42)
train_pi = set(rng0.choice(works.pi.unique(), works.pi.nunique() // 2, replace=False))
works["train"] = pre_mask & works.pi.isin(train_pi)   # 공간·중심점 학습용
works["is_eval"] = ~works.pi.isin(train_pi)              # 측정용: 학습에 쓰지 않은 PI의 전 기간 논문
train_mask = works.train


def embed(col, **vec_kw):
    ok = works[col].str.len() > 0
    vec = TfidfVectorizer(min_df=3, max_df=0.5, sublinear_tf=True, **vec_kw)
    Xpre = vec.fit_transform(works.loc[ok & train_mask, col])
    svd = TruncatedSVD(200, random_state=0).fit(Xpre)
    Z = np.full((len(works), 200), np.nan)
    Z[ok.values] = normalize(svd.transform(vec.transform(works.loc[ok, col])))
    return Z, ok.values


reps = {
    "R1_full": embed("text", token_pattern=r"(?u)\b[a-zA-Z]{2,}\b"),
    "R2_content": embed("content", stop_words=list(ENGLISH_STOP_WORDS),
                        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b"),
    "R3_refs": embed("refs", token_pattern=r"\bW\d+\b", lowercase=False),
}

# 2) 논문별: 분야 사전기간 중심점과의 유사도
for name, (Z, ok) in reps.items():
    sim = np.full(len(works), np.nan)
    for f, idx in works.groupby("field").groups.items():
        idx = np.asarray([works.index.get_loc(i) for i in idx])
        pre_idx = idx[train_mask.values[idx] & ok[idx]]
        c = Z[pre_idx].mean(0)
        c /= np.linalg.norm(c)
        use = idx[ok[idx] & works.is_eval.values[idx]]
        sim[use] = Z[use] @ c
    works[f"sim_pre_{name}"] = sim

# 3) 분야×연도: 평균 쌍별 유사도 = (|Σv|² − n) / (n(n−1))
rows = []
for (f, y), g in works[works.is_eval].groupby(["field", "year"]):
    r = {"field": f, "year": y, "n": len(g)}
    for name, (Z, ok) in reps.items():
        pos = np.array([works.index.get_loc(i) for i in g.index])
        V = Z[pos[ok[pos]]]
        n = len(V)
        s = V.sum(0)
        r[f"pairwise_{name}"] = (s @ s - n) / (n * (n - 1)) if n > 1 else np.nan
        r[f"sim_pre_{name}"] = np.nanmean(works.loc[g.index, f"sim_pre_{name}"])
    rows.append(r)
fy = pd.DataFrame(rows)
fy.to_csv(OUT / "s6_field_year_homogeneity.csv", index=False)

# 4) 사후기간: LLM 플래그 vs 비플래그 (분야×연도 평균 제거 후 차이, PI 군집 표준오차)
post = works[works.post & (works.text.str.len() > 0) & works.is_eval].copy()
cmp = []
for flag_col, lab in [("llm_flag", "strict"), ("lenient_flag", "lenient")]:
    if flag_col == "lenient_flag":
        thr = np.nanpercentile(works.loc[~works.post & works.has_abstract, "marker_per100"], 99)
        post[flag_col] = (post.marker_per100 > thr) & (post.n_distinct_markers >= 1)
    for name in reps:
        y = post[f"sim_pre_{name}"]
        d = y - post.groupby(["field", "year"])[f"sim_pre_{name}"].transform("mean")
        sub = post.assign(d=d).dropna(subset=["d"])
        diff = sub[sub[flag_col]].d.mean() - sub[~sub[flag_col]].d.mean()
        # PI 단위 부트스트랩
        rng = np.random.default_rng(0)
        pis_u = sub.pi.unique()
        grp = {p: g for p, g in sub.groupby("pi")}
        bs = []
        for _ in range(300):
            s = pd.concat([grp[p] for p in rng.choice(pis_u, len(pis_u))])
            bs.append(s[s[flag_col]].d.mean() - s[~s[flag_col]].d.mean())
        sd = np.nanstd(bs)
        cmp.append({"flag": lab, "rep": name, "n_flag": int(sub[flag_col].sum()),
                    "diff_flag_minus_noflag": diff, "se_pi_boot": sd,
                    "z": diff / sd if sd else np.nan,
                    "sd_outcome": sub.d.std(), "diff_in_sd": diff / sub.d.std()})
cmp = pd.DataFrame(cmp)
cmp.to_csv(OUT / "s6_flag_vs_noflag.csv", index=False)
print("\n사후기간 LLM 플래그 논문 − 비플래그 논문 (분야×연도 평균 제거, sim_pre):\n",
      cmp.round(4).to_string(index=False))

keep = ["work_id", "pi", "field", "year", "llm_flag"] + [f"sim_pre_{n}" for n in reps]
works[keep].to_csv(OUT / "s6_work_homogeneity.csv", index=False)

# 5) 그림
agg = fy.groupby("year")[[c for c in fy.columns if c.startswith(("pairwise", "sim_pre"))]].mean()
base = agg.loc[[2019, 2020, 2021]].mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name in reps:
    axes[0].plot(agg.index, agg[f"sim_pre_{name}"] - base[f"sim_pre_{name}"], marker="o", label=name)
    axes[1].plot(agg.index, agg[f"pairwise_{name}"] - base[f"pairwise_{name}"], marker="o", label=name)
axes[0].set_title("Similarity to field's 2019–21 centroid (Δ vs 2019–21)")
axes[1].set_title("Within field-year mean pairwise similarity (Δ vs 2019–21)")
for ax in axes:
    ax.axvline(2022.9, color="grey", lw=0.8); ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Publication year"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "s6_homogeneity.png", dpi=150)
print("\n분야 평균(Δ, 2019–21 대비):\n", (agg - base).round(4).to_string())
