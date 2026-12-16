"""최소한의 OpenAlex 클라이언트: 재시도, 디스크 캐시, cursor 페이징.

환경변수(선택):
  OPENALEX_API_KEY  — API 키(대량 수집 시 권장)
  OPENALEX_MAILTO   — polite pool 이메일
"""
import hashlib
import json
import os
import time

import requests

from config import CACHE

BASE = "https://api.openalex.org"
_session = requests.Session()
CACHE.mkdir(exist_ok=True)


def _params(p):
    p = dict(p)
    if os.environ.get("OPENALEX_API_KEY"):
        p["api_key"] = os.environ["OPENALEX_API_KEY"]
    if os.environ.get("OPENALEX_MAILTO"):
        p["mailto"] = os.environ["OPENALEX_MAILTO"]
    return p


def get(path, params, use_cache=True, retries=5):
    key = hashlib.sha1((path + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    fp = CACHE / f"{key}.json"
    if use_cache and fp.exists():
        return json.loads(fp.read_text())
    for i in range(retries):
        try:
            r = _session.get(f"{BASE}/{path}", params=_params(params), timeout=60)
            if r.status_code == 200:
                data = r.json()
                fp.write_text(json.dumps(data))
                time.sleep(0.1)  # 10 req/s 이하 유지
                return data
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** i)
                continue
            r.raise_for_status()
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
    raise RuntimeError(f"OpenAlex request failed: {path} {params}")


def count(filter_str, search=None):
    p = {"filter": filter_str, "per_page": 1}
    if search:
        p["search"] = search
    return get("works", p)["meta"]["count"]


def group_by(filter_str, key):
    d = get("works", {"filter": filter_str, "group_by": key})
    return {g["key"]: g["count"] for g in d["group_by"]}


def iter_works(filter_str, select, max_items=None, per_page=200):
    """API 키가 있으면 cursor 페이징(무제한), 없으면 page 페이징(최대 10,000건)."""
    n = 0
    if os.environ.get("OPENALEX_API_KEY"):
        cursor = "*"
        while cursor:
            d = get("works", {"filter": filter_str, "select": select,
                              "per_page": per_page, "cursor": cursor})
            for w in d["results"]:
                yield w
                n += 1
                if max_items and n >= max_items:
                    return
            cursor = d["meta"].get("next_cursor")
            if not d["results"]:
                return
        return
    page = 1
    while page * per_page <= 10000:
        d = get("works", {"filter": filter_str, "select": select,
                          "per_page": per_page, "page": page})
        for w in d["results"]:
            yield w
            n += 1
            if max_items and n >= max_items:
                return
        if len(d["results"]) < per_page:
            return
        page += 1
    print(f"  [경고] 10,000건 초과: OPENALEX_API_KEY를 설정하면 전체 수집 가능 ({filter_str[:60]}...)")


def sample_works(filter_str, select, n, seed=42):
    """OpenAlex 무작위 표본(최대 10,000)."""
    out, page = [], 1
    while len(out) < n:
        d = get("works", {"filter": filter_str, "select": select, "sample": n,
                          "seed": seed, "per_page": min(200, n), "page": page})
        if not d["results"]:
            break
        out.extend(d["results"])
        page += 1
    return out[:n]


def abstract_text(inv):
    if not inv:
        return ""
    pos = [(i, w) for w, idx in inv.items() for i in idx]
    return " ".join(w for _, w in sorted(pos))
