"""LLM marker 어휘 점수(공통 모듈)."""
import re

from config import MARKERS

STEM = {m: re.compile(r"\b" + re.escape(m[:-1] if m.endswith("e") else m) + r"\w*\b", re.I)
        for m in MARKERS}
TOKEN = re.compile(r"\b\w+\b")


def marker_stats(text):
    """(100토큰당 marker 수, 서로 다른 marker 수, 토큰 수)"""
    if not text:
        return float("nan"), 0, 0
    n_tok = len(TOKEN.findall(text)) or 1
    hits = {m: len(p.findall(text)) for m, p in STEM.items()}
    return sum(hits.values()) / n_tok * 100, sum(1 for v in hits.values() if v), n_tok


def last_author(w):
    au = w.get("authorships") or []
    if len(au) < 2:
        return None, []
    a = au[-1]
    insts = [i["id"].split("/")[-1] for i in (a.get("institutions") or []) if i.get("id")]
    aid = (a.get("author") or {}).get("id") or ""
    return aid.split("/")[-1] or None, insts
