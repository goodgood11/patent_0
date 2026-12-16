"""파일럿 분석 공통 설정."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
CACHE = ROOT / ".cache_openalex"

YEARS = list(range(2019, 2027))          # 2019 ~ 2026
PRE_YEARS = [2019, 2020, 2021]           # 매칭/사전기간
CHATGPT_DATE = "2022-11-30"

# 대상 분야: OpenAlex subfield (ASJC 기반) ID
# AI(1702)는 'LLM을 연구 대상으로 삼는' 오염이 가장 큰 참조집단으로 분리 표시
FIELDS = {
    "MolBio": 1312,      # Molecular Biology (계산생물학 대용)
    "Genetics": 1311,
    "MatChem": 2505,     # Materials Chemistry (신소재)
    "EOMMat": 2504,      # Electronic, Optical and Magnetic Materials
    "HealthInf": 2718,   # Health Informatics (디지털 헬스)
    "BiomedEng": 2204,   # Biomedical Engineering
    "AI_ref": 1702,      # Artificial Intelligence (참조집단)
}

# LLM 특유의 과잉 어휘(Kobak et al. 2024; Liang et al. 2024 등에서 보고된 'style words')
# OpenAlex 검색은 형태소 변형(delves, delving 등)도 매칭함
MARKERS = [
    "delve", "underscore", "showcasing", "intricate", "meticulous",
    "pivotal", "garnered", "realm", "commendable", "notably",
    "invaluable", "groundbreaking", "surpassing", "encompassing",
]
# 대조 어휘: 2023년 전후 빈도가 안정적이어야 하는 일반 학술 어휘
CONTROLS = ["however", "results", "significant", "method"]
