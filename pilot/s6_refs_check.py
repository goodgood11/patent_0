"""S6 보조: 참고문헌 유사도(R3) 하락이 측정 인공물인지 점검한다.

가설: R3 공간은 2019–21 학습 논문의 참고문헌 ID로만 만든다. 나중 논문은 2022년 이후 출판물을 많이 인용하는데,
이 ID는 어휘에 없어 버려진다. 어휘 안에 남는 참고문헌 수가 줄면 벡터에 잡음이 커져 중심점과의 코사인이 기계적으로 떨어진다.

점검
1. 연도별 참고문헌 수, OpenAlex 참고문헌 확보율, 어휘 안 참고문헌 비율과 개수.
2. 고정-k 유사도: 어휘 안 참고문헌이 k개 이상인 논문에서 k개를 무작위로 뽑아 다시 임베딩한다
   (k = 5, 10; 5회 반복 평균). 연도마다 같은 개수의 정보로 비교하므로 '개수 효과'가 사라진다.
3. 회귀: 유사도 ~ 연도 더미 + 분야 고정효과 + log(어휘 안 참고문헌 수) 구간 더미.
S6과 같은 표본·학습/평가 PI 분할(seed 42)·벡터화 설정을 쓴다. OpenAlex 응답은 캐시를 재사용한다.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import openalex as oa
from config import OUT

works = pd.read_csv(OUT / "s3_pi_works.csv", parse_dates=["pub_date"])
pis = works.pi.unique().tolist()
refs = {}
for b in range(0, len(pis), 50):
    flt = ("authorships.author.id:" + "|".join(pis[b:b + 50]) + ",publication_year:2019-2026,type:article")
    for w in oa.iter_works(flt, "id,abstract_inverted_index,referenced_works"):
        refs[w["id"].split("/")[-1]] = [r.split("/")[-1] for r in (w.get("referenced_works") or [])]
works["reflist"] = works.work_id.map(refs)
works["fetched"] = works.reflist.notna()
works["reflist"] = works.reflist.map(lambda x: x if isinstance(x, list) else [])
works["refs"] = works.reflist.map(" ".join)
works["field"] = works.pi_field

rng0 = np.random.default_rng(42)
train_pi = set(rng0.choice(works.pi.unique(), works.pi.nunique() // 2, replace=False))
works["train"] = (works.year <= 2021) & works.pi.isin(train_pi)
works["is_eval"] = ~works.pi.isin(train_pi)
ok = works.refs.str.len() > 0

vec = TfidfVectorizer(min_df=3, max_df=0.5, sublinear_tf=True, token_pattern=r"\bW\d+\b", lowercase=False)
vec.fit(works.loc[ok & works.train, "refs"])
svd = TruncatedSVD(200, random_state=0).fit(vec.transform(works.loc[ok & works.train, "refs"]))
V = set(vec.vocabulary_)
emb = lambda texts: normalize(svd.transform(vec.transform(texts)))

cent = {}
for f, g in works[ok & works.train].groupby("field"):
    c = emb(g.refs).mean(0)
    cent[f] = c / np.linalg.norm(c)

ev = works[works.is_eval & ok].copy()
ev["n_refs"] = ev.reflist.map(len)
ev["invocab"] = ev.reflist.map(lambda r: [x for x in r if x in V])
ev["n_in"] = ev.invocab.map(len)
ev["share_in"] = ev.n_in / ev.n_refs
Z = emb(ev.refs)
C = np.vstack([cent[f] for f in ev.field])
ev["sim"] = np.where(ev.n_in > 0, (Z * C).sum(1), np.nan)

# 1) 기술통계
all_ev = works[works.is_eval]
desc = pd.DataFrame({
    "papers": all_ev.groupby("year").size(),
    "ref_coverage": all_ev.groupby("year").apply(lambda g: (g.refs.str.len() > 0).mean()),
    "mean_refs": ev.groupby("year").n_refs.mean(),
    "share_refs_in_vocab": ev.groupby("year").share_in.mean(),
    "mean_refs_in_vocab": ev.groupby("year").n_in.mean(),
    "share_zero_in_vocab": ev.groupby("year").apply(lambda g: (g.n_in == 0).mean()),
    "sim_R3_as_in_S6": ev.groupby(["field", "year"]).sim.mean().groupby("year").mean(),
})

# 2) 고정-k 유사도
rng = np.random.default_rng(7)
for k in (5, 10):
    sims = []
    sub = ev[ev.n_in >= k]
    for rep in range(5):
        txt = [" ".join(rng.choice(r, k, replace=False)) for r in sub.invocab]
        Zk = emb(txt)
        Ck = np.vstack([cent[f] for f in sub.field])
        sims.append((Zk * Ck).sum(1))
    s = sub.assign(simk=np.mean(sims, 0))
    desc[f"sim_fixed_k{k}"] = s.groupby(["field", "year"]).simk.mean().groupby("year").mean()
    desc[f"n_papers_k{k}"] = sub.groupby("year").size()

# 3) 회귀: 연도 계수 (2019 기준), 분야 FE, 어휘 안 개수 구간 FE
d = ev.dropna(subset=["sim"]).copy()
d["nbin"] = pd.cut(d.n_in, [0, 2, 4, 8, 16, 32, 64, 10_000], labels=False)
rows = []
for spec, cols in [("year+field", ["year", "field"]), ("year+field+n_in_bins", ["year", "field", "nbin"])]:
    X = pd.get_dummies(d[cols].astype(str), drop_first=True).astype(float)
    X.insert(0, "const", 1.0)
    b, *_ = np.linalg.lstsq(X.values, d.sim.values, rcond=None)
    e = d.sim.values - X.values @ b
    # PI 군집 표준오차
    XtX_inv = np.linalg.pinv(X.values.T @ X.values)
    u = pd.DataFrame(X.values * e[:, None]).groupby(d.pi.values).sum().values
    se = np.sqrt(np.diag(XtX_inv @ (u.T @ u) @ XtX_inv))
    for j, c in enumerate(X.columns):
        if c.startswith("year_"):
            rows.append({"spec": spec, "year": int(c[5:]), "coef_vs_2019": b[j], "se_pi": se[j]})
reg = pd.DataFrame(rows)

desc.round(4).to_csv(OUT / "s6_refs_check_by_year.csv")
reg.to_csv(OUT / "s6_refs_check_regression.csv", index=False)
print(desc.round(3).to_string())
print("\n연도 계수 (2019 대비):\n", reg.round(4).pivot(index="year", columns="spec", values="coef_vs_2019").to_string())
print(reg.round(4).to_string(index=False))

# 4) 고정 중심점에 의존하지 않는 지표: 전 연도 학습 PI 논문으로 공간을 맞추고(연도별 같은 수로 균형 추출),
#    평가 PI의 분야×연도 안 평균 쌍별 유사도를 잰다. 인용 문헌이 해마다 새로워져도 어휘에서 빠지지 않는다.
tr_all = works[ok & works.pi.isin(train_pi)]
m = tr_all.groupby("year").size().min()
bal = tr_all.groupby("year", group_keys=False).apply(lambda g: g.sample(m, random_state=0))
vec2 = TfidfVectorizer(min_df=3, max_df=0.5, sublinear_tf=True, token_pattern=r"\bW\d+\b", lowercase=False).fit(bal.refs)
svd2 = TruncatedSVD(200, random_state=0).fit(vec2.transform(bal.refs))
V2 = set(vec2.vocabulary_)
Z2 = normalize(svd2.transform(vec2.transform(ev.refs)))
ev["n_in2"] = ev.reflist.map(lambda r: sum(x in V2 for x in r))
pw = []
for (f, y), idx in ev.groupby(["field", "year"]).indices.items():
    v = Z2[idx][ev.n_in2.values[idx] > 0]
    n = len(v); s = v.sum(0)
    pw.append({"field": f, "year": y, "pairwise": (s @ s - n) / (n * (n - 1))})
pw = pd.DataFrame(pw).groupby("year").pairwise.mean()
desc["pairwise_allyear_space"] = pw
desc["mean_refs_in_vocab_allyear"] = ev.groupby("year").n_in2.mean()
desc.round(4).to_csv(OUT / "s6_refs_check_by_year.csv")
print("\n전 연도 공간의 분야×연도 내 쌍별 유사도:\n", desc[["pairwise_allyear_space", "mean_refs_in_vocab_allyear"]].round(4).to_string())
