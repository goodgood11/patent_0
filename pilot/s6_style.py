"""LLM 문체 어휘 목록(S6·S8·S9 공유)."""
import re

from config import MARKERS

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


