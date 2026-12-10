#!/usr/bin/env bash
# 라즈베리파이/리눅스용 전시 모드 실행. 오류로 꺼지면 5초 뒤 재시작, Esc로 정상 종료.
# 한글 글꼴: sudo apt install fonts-nanum   /   패키지: sudo apt install python3-numpy python3-scipy python3-matplotlib python3-tk
cd "$(dirname "$0")"
PY="${BEAMSIM_PYTHON:-python3}"
until "$PY" exhibit.py "$@"; do
    echo "전시 프로그램이 오류로 종료됨 - 5초 후 재시작..."
    sleep 5
done
