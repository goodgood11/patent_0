#!/usr/bin/env bash
# 파일럿 전체 실행. 선택: export OPENALEX_API_KEY=...  OPENALEX_MAILTO=...
set -euo pipefail
cd "$(dirname "$0")"
python3 s1_field_counts.py
python3 s2_marker_trends.py
python3 s3_pi_panel.py "${PI_PER_FIELD:-100}" 1500
python3 s4_industry_uptake.py 150
python3 s5_censoring.py "${DATA_CUTOFF:-2026-12-01}" "${DB_LAG:-12}"
python3 s6_homogeneity.py
python3 s7_event_study.py
python3 s8_institution_did.py 80
python3 s9_exposure.py
