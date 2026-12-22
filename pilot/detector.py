"""연도별 재보정 LLM 과잉 어휘 탐지기 (S10에서 생성한 s10_detector.json 사용).

score(text, year) → (점수, 플래그)
- 2023–2026: 해당 연도의 과잉 어휘 집합과 가중치(log 과잉비)
- 2022 이전: 모든 연도 집합의 합집합(평균 가중치) — DiD에서는 같은 기간 안의 비교이므로 기간별 규칙 차이는 상쇄됨
- 2027 이후: 2026 집합
- 영어가 아닌 초록은 NaN(측정 불가)
"""
import json
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOK = re.compile(r"(?u)\b[a-zA-Z]{3,}\b")
_W = re.compile(r"[a-zA-Z]+")


def is_english(text, min_stop=0.25):
    """영어 불용어 비율로 영어 초록 판별(비영어·혼합 초록 제외)."""
    w = [x.lower() for x in _W.findall(text or "")]
    return bool(w) and sum(x in ENGLISH_STOP_WORDS for x in w) / len(w) >= min_stop


class Detector:
    def __init__(self, path, calibrate=True):
        d = json.load(open(path))
        self.w = d["years"]
        self.thr = d.get("thresholds_p99_pre", {}) if calibrate else {}

    @staticmethod
    def key(year):
        y = int(year)
        return "pre" if y <= 2022 else str(min(y, 2026))

    def raw_score(self, text, key):
        if not text or not is_english(text):
            return float("nan")
        toks = set(t.lower() for t in TOK.findall(text))
        ww = self.w[key]
        return sum(ww[t] for t in toks if t in ww)

    def score(self, text, year):
        k = self.key(year)
        s = self.raw_score(text, k)
        return s, (s > self.thr[k]) if (k in self.thr and s == s) else False
