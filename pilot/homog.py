"""동질화 지표 공통 모듈 (S6과 같은 방식: 학습 PI / 평가 PI 분할, 고정 공간 LSA)."""
import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from s6_style import STYLE_RE, LY_RE


def content_only(t):
    return LY_RE.sub(" ", STYLE_RE.sub(" ", t))


def _embed(series, train, **kw):
    ok = (series.str.len() > 0).values
    vec = TfidfVectorizer(min_df=3, max_df=0.5, sublinear_tf=True, **kw)
    X = vec.fit_transform(series[ok & train])
    k = min(200, X.shape[1] - 1)
    svd = TruncatedSVD(k, random_state=0).fit(X)
    Z = np.full((len(series), k), np.nan)
    Z[ok] = normalize(svd.transform(vec.transform(series[ok])))
    return Z, ok


def sim_to_pre_centroid(df, group_col, train, evalm):
    """df: text, refs 열 필요. train/evalm: bool 배열. 반환: {rep: 유사도 배열}"""
    reps = {
        "R1_full": _embed(df.text, train, token_pattern=r"(?u)\b[a-zA-Z]{2,}\b"),
        "R2_content": _embed(df.text.map(content_only), train, stop_words=list(ENGLISH_STOP_WORDS),
                             token_pattern=r"(?u)\b[a-zA-Z]{3,}\b"),
        "R3_refs": _embed(df.refs, train, token_pattern=r"\bW\d+\b", lowercase=False),
    }
    out = {}
    g = df[group_col].values
    for name, (Z, ok) in reps.items():
        sim = np.full(len(df), np.nan)
        for f in np.unique(g):
            m = g == f
            tr = m & train & ok
            if tr.sum() < 20:
                continue
            c = Z[tr].mean(0)
            c /= np.linalg.norm(c)
            use = m & evalm & ok
            sim[use] = Z[use] @ c
        out[name] = sim
    return out
