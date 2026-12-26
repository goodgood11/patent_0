"""S12: 실제 AI 사용 공시로 탐지기와 분포 기반 α를 검증한다.

정답 표본
- Frontiers 학술지는 2025년부터 모든 논문에 '생성형 AI 사용 여부'를 밝히게 한다.
  같은 학술지·같은 연도 안에서 '사용했다(USE)'와 '사용하지 않았다(NON)'를 비교할 수 있다.
    USE: "declare that generative AI was used in the creation of this manuscript"
         | "declare that Gen AI was used in the creation of this manuscript"
         | "take full responsibility for the use of generative AI" (2026년 양식)
    NON: "declare that no generative AI was used ..." | "declare that no Gen AI was used ..."
         | "generative AI was not used in the creation of this manuscript" (2026년 양식)
  OpenAlex 전문(n-gram) 검색은 구 단위로 일치시킨다(어순을 섞으면 0건).
  두 집합에 모두 걸린 논문은 버린다. NON은 USE와 같은 학술지·연도에서 최대 3배수로 무작위 추출한다.
- Elsevier 양식 "during the preparation of this work the authors used"(USE, 2023–2026)와
  같은 학술지·연도의 무작위 논문(UNDISCLOSED: 공시 없음 + 일부 비공시 사용자)을 보조 비교로 쓴다.

측정
1. S10 연도별 희귀 과잉 어휘(any) 포함 비율, 2. S10 논문 단위 플래그(사전 p99 임계값),
3. S11 세 모델 혼합 분포 α (polish·rewrite 기준, 합계와 95% 프로파일 구간).
초록이 AI로 가공됐는지는 공시만으로 알 수 없으므로 USE의 α는 '초록 가공 비율'의 추정이지 1이 아니다.
핵심 검정은 같은 학술지·연도 안에서 USE > NON 인지, NON이 사전기간 수준(0 근처)에 가까운지다.

실행: python3 s12_disclosure_validation.py
"""
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

import openalex as oa
from config import FIELDS, OUT
from detector import TOK, Detector, is_english
from s11_validate_detector import load_cache, load_eval_half, mle_mixture, occ

FRONTIERS = "P4310320527"
ELSEVIER = "P4310320990"
SEL = "id,publication_year,primary_location,primary_topic,abstract_inverted_index,authorships"
BASE = "type:article,has_abstract:true"
Q_USE = ['"declare that generative AI was used in the creation of this manuscript"',
         '"declare that Gen AI was used in the creation of this manuscript"',
         '"take full responsibility for the use of generative AI"']
Q_NON = ['"declare that no generative AI was used in the creation of this manuscript"',
         '"declare that no Gen AI was used in the creation of this manuscript"',
         '"generative AI was not used in the creation of this manuscript"']
Q_ELS = '"during the preparation of this work the authors used"'
# 기본은 세 모델 혼합. S12_LABELS="gpt-4o-2024-08-06,gemini-3-flash-preview" S12_TAG=2fam 처럼 바꿔 돌린다.
LABELS = os.environ.get("S12_LABELS", "gpt-4o-2024-08-06,session-subagent,gemini-3-flash-preview").split(",")
TAG = os.environ.get("S12_TAG", "")
SFX = f"_{TAG}" if TAG else ""
SUBFIELDS = set(FIELDS.values())
ANGLO = {"US", "GB", "CA", "AU", "NZ", "IE"}


def row(w, group):
    pl = w.get("primary_location") or {}
    src = (pl.get("source") or {})
    au = w.get("authorships") or []
    cc = lambda a: ((a or {}).get("countries") or [None])[0]
    pt = (w.get("primary_topic") or {}).get("subfield") or {}
    return {"work_id": w["id"].split("/")[-1], "group": group, "year": w["publication_year"],
            "source_id": (src.get("id") or "").split("/")[-1], "source": src.get("display_name"),
            "subfield": int(str(pt.get("id", "0")).split("/")[-1] or 0),
            "first_country": cc(au[0]) if au else None, "last_country": cc(au[-1]) if au else None,
            "text": oa.abstract_text(w.get("abstract_inverted_index"))}


def fetch(filt, group, cap=10000):
    return [row(w, group) for w in oa.iter_works(filt, SEL, max_items=cap)]


def collect():
    rows = []
    for y in (2024, 2025, 2026):
        f = f"{BASE},publication_year:{y},primary_location.source.publisher_lineage:{FRONTIERS}"
        rows += fetch(f"fulltext.search:{'|'.join(Q_USE)},{f}", "USE")
        print("USE", y, len(rows), flush=True)
    use = pd.DataFrame(rows).drop_duplicates("work_id")
    # NON: 같은 학술지·연도에서 최대 3배수
    non = []
    for (sid, y), n in use.groupby(["source_id", "year"]).size().items():
        if not sid:
            continue
        f = (f"fulltext.search:{'|'.join(Q_NON)},{BASE},publication_year:{y},"
             f"primary_location.source.id:{sid}")
        non += [row(w, "NON") for w in oa.sample_works(f, SEL, min(3 * n, 600), seed=12)]
    non = pd.DataFrame(non).drop_duplicates("work_id")
    both = set(use.work_id) & set(non.work_id)
    print(f"Frontiers USE {len(use)}, NON {len(non)}, 양쪽 모두 {len(both)}편 제외")
    fr = pd.concat([use, non]).loc[lambda d: ~d.work_id.isin(both)]
    fr["design"] = "frontiers"

    # Elsevier: 사용 공시 vs 같은 학술지·연도 무작위
    els = []
    for y in (2023, 2024, 2025, 2026):
        f = f"fulltext.search:{Q_ELS},{BASE},publication_year:{y},primary_location.source.publisher_lineage:{ELSEVIER}"
        els += [row(w, "USE") for w in oa.sample_works(f, SEL, 1500, seed=12)]
    els = pd.DataFrame(els).drop_duplicates("work_id")
    ctl = []
    for (sid, y), n in els.groupby(["source_id", "year"]).size().items():
        if not sid:
            continue
        f = f"{BASE},publication_year:{y},primary_location.source.id:{sid}"
        ctl += [row(w, "UNDISCLOSED") for w in oa.sample_works(f, SEL, min(2 * n, 400), seed=12)]
    ctl = pd.DataFrame(ctl).drop_duplicates("work_id")
    ctl = ctl[~ctl.work_id.isin(els.work_id)]
    print(f"Elsevier USE {len(els)}, 같은 학술지·연도 무작위 {len(ctl)}")
    el = pd.concat([els, ctl]); el["design"] = "elsevier"
    df = pd.concat([fr, el], ignore_index=True)
    df = df[df.text.map(is_english)].reset_index(drop=True)
    return df


def collect_pre(df):
    """ChatGPT 이전(2021) 같은 학술지 논문: LLM 사용이 없는 '같은 학술지' 기준선."""
    out = []
    for des, d in df.groupby("design"):
        n_src = d.groupby("source_id").size()
        for sid, n in n_src.items():
            f = f"{BASE},publication_year:2021,primary_location.source.id:{sid}"
            out += [dict(row(w, "PRE2021"), design=des) for w in oa.sample_works(f, SEL, int(min(max(n // 2, 10), 200)), seed=12)]
        print(des, "PRE2021", len(out), flush=True)
    pre = pd.DataFrame(out).drop_duplicates(["design", "work_id"])
    return pre[pre.text.map(is_english)].reset_index(drop=True)


def mixture_refs():
    """S11 세 모델 혼합과 같은 P, Q, 어휘(재작성본 적합용 절반에서 선정)."""
    ev = load_eval_half()
    pre = ev[ev.year <= 2022]
    k = 300 // pre.field.nunique()
    src = pd.concat([g.sample(min(len(g), k), random_state=2026) for _, g in pre.groupby("field")],
                    ignore_index=True)
    src = src.assign(id=src.index.map(lambda i: f"s11_{i}"))
    cache = load_cache()
    rng = np.random.default_rng(1)
    ids = src.id.values
    fit = set(rng.choice(ids, len(ids) // 2, replace=False))
    hu_ref = pre[~pre.text.isin(src.text)].text.tolist()
    fit_hu = src[src.id.isin(fit)].text.tolist()
    refs = {}
    for mode in ("polish", "rewrite"):
        vocab = set()
        for L in LABELS:
            fr = [cache[(i, mode, L)] for i in ids if i in fit and (i, mode, L) in cache]
            c = Counter(w for t in fr + fit_hu for w in set(x.lower() for x in TOK.findall(t)))
            vv = [w for w, n in c.items() if n >= 10]
            Qf = occ(fr, vv).mean(0); Pf = occ(fit_hu, vv).mean(0)
            vocab |= {w for w, r in zip(vv, np.abs(np.log((Qf + 1e-3) / (Pf + 1e-3)))) if r >= np.log(2)}
        vocab = sorted(vocab)
        P = occ(hu_ref, vocab).mean(0)
        Qs = [occ([cache[(i, mode, L)] for i in ids if i not in fit and (i, mode, L) in cache], vocab).mean(0)
              for L in LABELS]
        refs[mode] = (vocab, P, Qs)
    return refs


def main():
    path = OUT.parent / ".cache_s12_disclosure.csv.gz"
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = collect()
        df.to_csv(path, index=False)
    pre_path = OUT.parent / ".cache_s12_pre.csv.gz"
    if pre_path.exists():
        pre = pd.read_csv(pre_path)
    else:
        pre = collect_pre(df)
        pre.to_csv(pre_path, index=False)
    df = pd.concat([df, pre], ignore_index=True)
    df["in_fields"] = df.subfield.isin(SUBFIELDS)
    df["anglo"] = df.first_country.isin(ANGLO)
    print(df.groupby(["design", "group", "year"]).size().unstack(fill_value=0))

    det = Detector(OUT / "s10_detector.json")
    rare = {int(k): set(v) for k, v in json.load(open(OUT / "s10_detector.json"))["rare"].items()}
    key = lambda y: str(min(max(int(y), 2023), 2026))
    # PRE2021은 비교 대상(USE·NON)과 같은 연도의 어휘로 채점해야 하므로 연도별로 복제한다
    pre = df[df.group == "PRE2021"]
    df = pd.concat([df[df.group != "PRE2021"]] + [pre.assign(year=y, score_year=2021) for y in (2025, 2026)],
                   ignore_index=True)
    toks = df.text.map(lambda t: set(x.lower() for x in TOK.findall(t)))
    df["rare_any"] = [bool(s & rare[int(key(y))]) for s, y in zip(toks, df.year)]
    df["flag"] = [det.raw_score(t, key(y)) > det.thr[key(y)] for t, y in zip(df.text, df.year)]
    df["n_markers"] = [len(s & set(det.w[key(y)])) for s, y in zip(toks, df.year)]

    refs = mixture_refs()
    rows = []
    subsets = {"all": lambda d: d, "in_7_fields": lambda d: d[d.in_fields],
               "anglo_first": lambda d: d[d.anglo], "non_anglo_first": lambda d: d[~d.anglo & d.first_country.notna()]}
    for (des, grp), g0 in df.groupby(["design", "group"]):
        for sname, fsub in subsets.items():
            for yr, g in list(fsub(g0).groupby("year")) + [("pooled", fsub(g0))]:
                if len(g) < 40:
                    continue
                r = {"design": des, "group": grp, "subset": sname, "year": yr, "n": len(g),
                     "rare_any": g.rare_any.mean(), "flag": g.flag.mean(), "markers_mean": g.n_markers.mean()}
                for mode, (vocab, P, Qs) in refs.items():
                    o = occ(g.text.tolist(), vocab).mean(0)
                    comp, tot, lo, hi = mle_mixture(o, len(g), P, Qs)
                    r[f"alpha_{mode}"] = tot; r[f"lo_{mode}"] = lo; r[f"hi_{mode}"] = hi
                    for L, v in zip(LABELS, comp):
                        r[f"a_{mode}_{L.split('-')[0]}"] = v
                rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"s12_disclosure_alpha{SFX}.csv", index=False)
    show = ["design", "group", "subset", "year", "n", "rare_any", "flag", "alpha_polish", "lo_polish", "hi_polish",
            "alpha_rewrite", "lo_rewrite", "hi_rewrite"]
    print(res[show].round(3).to_string(index=False))

    # 같은 학술지·연도 안 차이 (고정효과 회귀와 같음: 학술지×연도 평균 제거 후 집단 차)
    out = []
    for des, d in df.groupby("design"):
        d = d.copy()
        d["cell"] = d.source_id.astype(str) + "_" + d.year.astype(str)
        d = d[d.group != "PRE2021"]
        both = d.groupby("cell").group.nunique()
        d = d[d.cell.isin(both[both == 2].index)]
        d["treat"] = (d.group == "USE").astype(float)
        for v in ("rare_any", "flag", "n_markers"):
            x = d[v].astype(float)
            xd = x - d.groupby("cell")[v].transform("mean")
            td = d.treat - d.groupby("cell").treat.transform("mean")
            b = (td * xd).sum() / (td ** 2).sum()
            e = xd - b * td
            # 학술지 군집 강건 표준오차
            g = pd.DataFrame({"s": d.source_id, "u": td * e}).groupby("s").u.sum()
            se = np.sqrt((g ** 2).sum()) / (td ** 2).sum()
            out.append({"design": des, "outcome": v, "diff_use_minus_ctrl": b, "se_cluster_journal": se,
                        "z": b / se, "n": len(d), "cells": d.cell.nunique(), "journals": d.source_id.nunique()})
    fe = pd.DataFrame(out)
    fe.to_csv(OUT / f"s12_disclosure_within_journal{SFX}.csv", index=False)
    print("\n학술지×연도 고정효과 차이 (USE − 대조):\n", fe.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
