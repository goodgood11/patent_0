"""S11: S10 탐지기 검증 — LLM으로 다시 쓴 초록으로 참양성률을 재고, LLM 비율 α를 추정한다.

절차
1. S10과 같은 방식(영어 필터 → seed 0 무작위 절반)으로 '평가용 절반'을 복원한다.
2. 평가용 절반의 2019–2022 초록(사람이 쓴 것으로 간주)에서 N편을 뽑아
   Claude로 두 방식으로 다시 쓴다: polish(가벼운 교정), rewrite(전면 재작성).
   결과는 .cache_rewrites.jsonl에 저장되어 다시 실행해도 재과금되지 않는다.
3. 탐지기 검증: 연도별 어휘(2023–2026)로 원본과 재작성본을 채점해
   위양성률(FPR: 원본)과 참양성률(TPR: 재작성본)을 구한다.
   보정 비율 α_flag = (관측 플래그율 − FPR) / (TPR − FPR).
4. 분포 기반 α (Liang et al. 2024 방식, 단어 출현 기준):
   사람 분포 P(사전 원본)와 LLM 분포 Q(재작성본)의 출현 확률 차이가 큰 단어를
   재작성본의 '적합용 절반'에서 고르고, 연도별 말뭉치의 출현 빈도에 대해
   m_w = (1−α)P_w + αQ_w 의 이항 우도를 최대화한다.

실행
  python3 s11_validate_detector.py --dry-run        # 표본·비용 추정만 (API 호출 없음)
  python3 s11_validate_detector.py --n 600          # 실제 실행 (ANTHROPIC_API_KEY 또는 `ant auth login` 필요)
  옵션: --model claude-opus-5-6 --workers 8
  외부(예: Claude Code 세션)에서 만든 재작성본: .cache_rewrites.jsonl에 {"id","mode","model":<라벨>,"text"}로 넣고
  python3 s11_validate_detector.py --n 300 --cache-label <라벨>
  다른 회사 모델: --provider openai --model <모델> (OPENAI_API_KEY) / --provider gemini --model <모델> (GEMINI_API_KEY, OpenAI 호환 엔드포인트)
  여러 모델 합산: --pool 라벨1,라벨2,... --tag pooled

주의: 현재 모델로 만든 재작성본은 2024년 사용자가 쓴 모델과 문체가 다를 수 있다.
--model 을 바꿔 여러 모델로 돌리면 이 민감도를 볼 수 있다.
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import OUT, ROOT
from detector import TOK, Detector, is_english

CACHE = ROOT / ".cache_rewrites.jsonl"
PROMPTS = {
    "polish": ("You are helping a researcher prepare a journal submission. Improve the language, "
               "clarity and flow of this abstract. Keep all content, claims and numbers; keep a similar length. "
               "Return only the revised abstract."),
    "rewrite": ("You are helping a researcher prepare a journal submission. Rewrite this abstract so it reads "
                "as a polished, compelling abstract for a high-impact journal. Keep all facts and numbers. "
                "Return only the abstract."),
}
YEARS = [2023, 2024, 2025, 2026]


def load_eval_half():
    df = pd.read_csv(ROOT / ".corpus_abstracts.csv.gz")
    df = df[df.text.map(is_english)].reset_index(drop=True)   # S10과 동일
    rng = np.random.default_rng(0)
    df["half"] = np.where(rng.random(len(df)) < 0.5, "select", "eval")
    return df[df.half == "eval"].reset_index(drop=True)


def load_cache():
    out = {}
    if CACHE.exists():
        for line in open(CACHE):
            r = json.loads(line)
            out[(r["id"], r["mode"], r["model"])] = r["text"]
    return out


def http_rewrite(provider, model, mode, text, tries=6):
    """일시 과부하(429/5xx)는 지수 대기 후 재시도한다."""
    import time, requests
    for k in range(tries):
        try:
            return _http_rewrite(provider, model, mode, text)
        except requests.HTTPError as e:
            if e.response.status_code in (429, 500, 502, 503, 504) and k < tries - 1:
                time.sleep(min(60, 4 * 2 ** k)); continue
            raise


def _http_rewrite(provider, model, mode, text):
    """OpenAI / Gemini REST 호출. 키는 환경변수(OPENAI_API_KEY, GEMINI_API_KEY)나
    네트워크 프록시가 넣어 주는 인증 헤더로 전달된다."""
    import os, requests
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "proxy-injected")
        body = {"model": model, "messages": [{"role": "system", "content": PROMPTS[mode]},
                                             {"role": "user", "content": text}]}
        r = requests.post("https://api.openai.com/v1/chat/completions", json=body, timeout=180,
                          headers={"Authorization": f"Bearer {key}"})
        r.raise_for_status()
        ch = r.json()["choices"][0]
        if ch.get("finish_reason") != "stop":
            return None, ch.get("finish_reason")
        return ch["message"]["content"].strip(), r.json().get("model", model)
    if provider == "gemini":   # OpenAI 호환 엔드포인트 (Authorization: Bearer)
        key = os.environ.get("GEMINI_API_KEY", "proxy-injected")
        body = {"model": model, "messages": [{"role": "system", "content": PROMPTS[mode]},
                                             {"role": "user", "content": text}]}
        r = requests.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                          json=body, timeout=180, headers={"Authorization": f"Bearer {key}"})
        r.raise_for_status()
        ch = r.json()["choices"][0]
        if ch.get("finish_reason") != "stop":
            return None, ch.get("finish_reason")
        return ch["message"]["content"].strip(), r.json().get("model", model)
    raise ValueError(provider)


def rewrite_all(src, modes, model, workers, provider="anthropic", label=None):
    label = label or model
    cache = load_cache()
    todo = [(r.id, m, r.text) for r in src.itertuples() for m in modes if (r.id, m, label) not in cache]
    print(f"재작성 필요 {len(todo)}건 (캐시 {len(cache)}건)")
    if not todo:
        return cache
    if provider != "anthropic":
        import requests
        with open(CACHE, "a") as f, ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(http_rewrite, provider, model, m, t): (i, m) for i, m, t in todo}
            for n, fu in enumerate(as_completed(futs), 1):
                wid, mode = futs[fu]
                try:
                    out, info = fu.result()
                except requests.HTTPError as e:
                    print(f"  {wid} {mode}: HTTP {e.response.status_code} {e.response.text[:150]}"); continue
                except requests.RequestException as e:
                    print(f"  {wid} {mode}: 연결 오류 {str(e)[:120]}"); continue
                if out is None:
                    print(f"  {wid} {mode}: 종료 사유 {info}"); continue
                f.write(json.dumps({"id": wid, "mode": mode, "model": label, "served_by": info, "text": out}) + "\n")
                f.flush()
                cache[(wid, mode, label)] = out
                if n % 50 == 0:
                    print(f"  {n}/{len(todo)}")
        return cache
    import anthropic
    client = anthropic.Anthropic()

    def call(item):
        wid, mode, text = item
        resp = client.beta.messages.create(
            model=model, max_tokens=4000,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=PROMPTS[mode],
            messages=[{"role": "user", "content": text}],
        )
        if resp.stop_reason != "end_turn":
            return wid, mode, None, resp.stop_reason
        out = "".join(b.text for b in resp.content if b.type == "text").strip()
        return wid, mode, out, resp.model

    with open(CACHE, "a") as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(call, it) for it in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                wid, mode, out, info = fu.result()
            except anthropic.RateLimitError:
                print("  rate limit — 나중에 다시 실행하면 캐시 이후부터 이어집니다"); continue
            except anthropic.APIStatusError as e:
                print(f"  API 오류 {e.status_code}: {str(e)[:120]}"); continue
            except anthropic.APIConnectionError as e:
                print(f"  연결 오류: {str(e)[:120]}"); continue
            if out is None:
                print(f"  {wid} {mode}: stop_reason={info}"); continue
            f.write(json.dumps({"id": wid, "mode": mode, "model": label, "served_by": info, "text": out}) + "\n")
            f.flush()
            cache[(wid, mode, label)] = out
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}")
    return cache


def occ(texts, vocab):
    idx = {w: i for i, w in enumerate(vocab)}
    M = np.zeros((len(texts), len(vocab)), dtype=bool)
    for r, t in enumerate(texts):
        for w in set(x.lower() for x in TOK.findall(t)):
            j = idx.get(w)
            if j is not None:
                M[r, j] = True
    return M


def mle_alpha(o, n, P, Q):
    grid = np.linspace(0, 1, 1001)
    m = np.clip((1 - grid[:, None]) * P + grid[:, None] * Q, 1e-6, 1 - 1e-6)
    ll = (n * (o * np.log(m) + (1 - o) * np.log(1 - m))).sum(1)
    a = grid[ll.argmax()]
    ok = ll >= ll.max() - 1.92                      # 우도비 95% 구간
    return a, grid[ok].min(), grid[ok].max()


def mle_mixture(o, n, P, Qs):
    """모델별 성분을 따로 두는 혼합: m = (1 − Σa_k)P + Σ a_k Q_k (성분 K개, 제약 최적화).
    반환: 성분별 α, 합계 α와 그 우도비 95% 구간(합계에 대한 프로파일 우도)."""
    from scipy.optimize import minimize
    K = len(Qs)
    if K == 1:
        a, lo, hi = mle_alpha(o, n, P, Qs[0])
        return [a], a, lo, hi
    Q = np.vstack(Qs)

    def nll(x):
        m = np.clip((1 - x.sum()) * P + x @ Q, 1e-6, 1 - 1e-6)
        return -(n * (o * np.log(m) + (1 - o) * np.log(1 - m))).sum()

    def fit(total=None):
        cons = [{"type": "ineq", "fun": lambda x: 1 - x.sum()}]
        if total is not None:
            cons = [{"type": "eq", "fun": lambda x: x.sum() - total}]
        best = None
        for x0 in [np.full(K, 0.02), np.eye(K)[0] * 0.3, np.eye(K)[-1] * 0.3, np.full(K, 0.15)]:
            if total is not None:
                x0 = np.full(K, total / K)
            r = minimize(nll, x0, method="SLSQP", bounds=[(0, 1)] * K, constraints=cons,
                         options={"ftol": 1e-10, "maxiter": 500})
            if best is None or r.fun < best.fun:
                best = r
        return best

    r = fit()
    tot = float(r.x.sum())
    grid = np.arange(max(0, tot - 0.08), min(1, tot + 0.08) + 1e-9, 0.0025)
    prof = np.array([fit(t).fun for t in grid])
    keep = grid[prof <= r.fun + 1.92]
    lo, hi = (keep.min(), keep.max()) if len(keep) else (tot, tot)
    return list(np.clip(r.x, 0, 1)), tot, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--model", default="claude-opus-5-6")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--modes", default="polish,rewrite")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--export-sample", help="표본을 JSON으로 저장(외부에서 재작성할 때)")
    ap.add_argument("--cache-label", help="캐시의 model 라벨(기본: --model). 외부 재작성본을 쓸 때 지정")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai", "gemini"])
    ap.add_argument("--pool", help="쉼표로 구분한 캐시 라벨들. 여러 모델의 재작성본을 합쳐 Q로 쓴다(재작성 호출 없음)")
    ap.add_argument("--mixture", action="store_true", help="--pool 라벨마다 성분을 따로 두는 혼합 추정")
    ap.add_argument("--tag", default="", help="출력 파일 이름 뒤에 붙일 꼬리표")
    a = ap.parse_args()
    modes = a.modes.split(",")

    ev = load_eval_half()
    pre = ev[ev.year <= 2022]
    # 분야 균등 표본
    k = a.n // pre.field.nunique()
    src = pd.concat([g.sample(min(len(g), k), random_state=2026) for _, g in pre.groupby("field")],
                    ignore_index=True)
    src = src.assign(id=src.index.map(lambda i: f"s11_{i}"))
    ntok = src.text.str.split().str.len()
    print(f"표본 {len(src)}편 × {len(modes)}가지 = 요청 {len(src) * len(modes)}건, 초록 평균 {ntok.mean():.0f}단어")
    # 비용 추정: 입력 ≈ 1.4×단어+80 토큰, 출력 ≈ 1.4×단어 + 사고 약 300 토큰 (effort low)
    tin = (1.4 * ntok.sum() + 80 * len(src)) * len(modes)
    tout = (1.4 * ntok.sum() + 300 * len(src)) * len(modes)
    price = {"claude-opus-5-6": (4, 20), "claude-sonnet-5-6": (2, 10), "claude-haiku-5-5": (0.1, 0.5)}.get(a.model)
    if price:
        print(f"예상 비용({a.model}): 약 ${(tin * price[0] + tout * price[1]) / 1e6:.0f}")
    if a.export_sample:
        src[["id", "field", "year", "text"]].to_json(a.export_sample, orient="records", force_ascii=False)
        print("표본 저장:", a.export_sample)
    if a.dry_run:
        return

    if a.pool:
        labels = a.pool.split(",")
        cache = load_cache()
    else:
        labels = [a.cache_label or a.model]
        cache = rewrite_all(src, modes, a.model, a.workers, a.provider, labels[0])
    get = lambda i, mode: [cache[(i, mode, L)] for L in labels if (i, mode, L) in cache]
    sfx = f"_{a.tag}" if a.tag else ""
    det = Detector(OUT / "s10_detector.json")
    rows = []
    for L in labels:
      for mode in modes:
        rw = [(r.id, cache.get((r.id, mode, L))) for r in src.itertuples()]
        rw = [(i, t) for i, t in rw if t]
        if not rw:
            continue
        orig = src.set_index("id").loc[[i for i, _ in rw], "text"].tolist()
        for y in YEARS:
            k = str(y)
            so = np.array([det.raw_score(t, k) for t in orig])
            sr = np.array([det.raw_score(t, k) for t in [t for _, t in rw]])
            thr = det.thr[k]
            rows.append({"model": L, "mode": mode, "year_vocab": y, "n": len(rw),
                         "fpr_original": np.nanmean(so > thr), "tpr_rewrite": np.nanmean(sr > thr)})
    val = pd.DataFrame(rows)

    # 관측 플래그율 → 보정 α
    fl = pd.read_csv(OUT / "s10_flag_rates.csv")
    fl = fl.set_index("year")["flag"]
    val["observed_flag"] = val.year_vocab.map(fl)
    val["alpha_flag"] = ((val.observed_flag - val.fpr_original) / (val.tpr_rewrite - val.fpr_original)).clip(0, 1)
    print("\n탐지기 검증 (사전 p99 임계값):\n", val.round(3).to_string(index=False))

    # 분포 기반 α: 어휘는 재작성본 적합용 절반에서 선정
    rng = np.random.default_rng(1)
    ids = src.id.values
    fit = set(rng.choice(ids, len(ids) // 2, replace=False))
    alphas = []
    for mode in modes:
        fit_rw = [t for i in ids if i in fit for t in get(i, mode)]
        fit_hu = src[src.id.isin(fit)].text.tolist()
        hu_ref = pre[~pre.text.isin(src.text)].text.tolist()          # 표본 밖 사전 초록 = P
        from collections import Counter
        c = Counter(w for t in fit_rw + fit_hu for w in set(x.lower() for x in TOK.findall(t)))
        vocab = [w for w, n in c.items() if n >= 10]
        Qf = occ(fit_rw, vocab).mean(0); Pf = occ(fit_hu, vocab).mean(0)
        lr = np.log((Qf + 1e-3) / (Pf + 1e-3))
        keep = np.abs(lr) >= np.log(2)
        vocab = [w for w, k in zip(vocab, keep) if k]
        P = occ(hu_ref, vocab).mean(0)
        Q = occ([t for i in ids if i not in fit for t in get(i, mode)], vocab).mean(0)
        print(f"\n[{mode}] 분포 추정 어휘 {len(vocab)}개 (LLM 쪽 상위: "
              + ", ".join(np.array(vocab)[np.argsort(-(Q - P))][:15]) + ")")
        # 검증: 사전 연도(2019–2022)는 α≈0, 표본 밖 재작성본은 α≈1이어야 함
        for y in range(2019, 2027):
            texts = ev[ev.year == y].text.tolist()
            o = occ(texts, vocab).mean(0)
            al, lo, hi = mle_alpha(o, len(texts), P, Q)
            alphas.append({"mode": mode, "year": y, "alpha": al, "lo95": lo, "hi95": hi, "n_docs": len(texts)})
    if a.mixture and len(labels) > 1:
        alphas = []
        for mode in modes:
            hu_ref = pre[~pre.text.isin(src.text)].text.tolist()
            fit_hu = src[src.id.isin(fit)].text.tolist()
            from collections import Counter
            vocab = set()
            for L in labels:            # 모델별로 고른 어휘의 합집합
                fr = [cache[(i, mode, L)] for i in ids if i in fit and (i, mode, L) in cache]
                c = Counter(w for t in fr + fit_hu for w in set(x.lower() for x in TOK.findall(t)))
                vv = [w for w, k in c.items() if k >= 10]
                Qf = occ(fr, vv).mean(0); Pf = occ(fit_hu, vv).mean(0)
                vocab |= {w for w, r in zip(vv, np.abs(np.log((Qf + 1e-3) / (Pf + 1e-3)))) if r >= np.log(2)}
            vocab = sorted(vocab)
            P = occ(hu_ref, vocab).mean(0)
            Qs = [occ([cache[(i, mode, L)] for i in ids if i not in fit and (i, mode, L) in cache], vocab).mean(0)
                  for L in labels]
            print(f"\n[{mode}] 혼합 추정 어휘 {len(vocab)}개")
            for y in range(2019, 2027):
                texts = ev[ev.year == y].text.tolist()
                o = occ(texts, vocab).mean(0)
                comp, tot, lo, hi = mle_mixture(o, len(texts), P, Qs)
                row = {"mode": mode, "year": y, "alpha": tot, "lo95": lo, "hi95": hi, "n_docs": len(texts)}
                row.update({f"a_{L}": v for L, v in zip(labels, comp)})
                alphas.append(row)
    al = pd.DataFrame(alphas)
    print("\n분포 기반 LLM 비율 α (사전 연도는 0 근처여야 정상):\n", al.round(3).to_string(index=False))

    val.to_csv(OUT / f"s11_detector_validation{sfx}.csv", index=False)
    al.to_csv(OUT / f"s11_alpha_distributional{sfx}.csv", index=False)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lb = pd.read_csv(OUT / "s10_lower_bound.csv")
    lb = lb[lb.detector == "rare_year_specific"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for mode, d in al.groupby("mode"):
        ax.errorbar(d.year, 100 * d.alpha, yerr=[100 * (d.alpha - d.lo95), 100 * (d.hi95 - d.alpha)],
                    marker="o", capsize=3, label=f"distributional α ({mode} reference)")
    ax.plot(lb.year, 100 * lb.lower_bound_delta, "k--", marker="s", label="S10 lower bound (rare words)")
    ax.axvline(2022.9, color="grey", lw=0.8); ax.set_ylabel("% of abstracts"); ax.legend(fontsize=8)
    ax.set_title("LLM share: distributional estimate vs excess-vocabulary lower bound")
    fig.tight_layout(); fig.savefig(OUT / f"s11_validation{sfx}.png", dpi=150)
    print("저장:", OUT / f"s11_validation{sfx}.png")


if __name__ == "__main__":
    sys.exit(main())
