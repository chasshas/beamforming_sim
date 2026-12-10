@echo off
rem 빔포밍 시뮬레이션 전시 모드 실행 (더블클릭)
rem 오류로 꺼지면 5초 뒤 자동 재시작, Esc로 정상 종료하면 그대로 끝남
chcp 65001 >nul
cd /d "%~dp0"

set "PY=%BEAMSIM_PYTHON%"
if not defined PY if exist "C:\ProgramData\miniconda3\python.exe" set "PY=C:\ProgramData\miniconda3\python.exe"
if not defined PY set "PY=python"

"%PY%" -c "import numpy, scipy, matplotlib" 2>nul
if errorlevel 1 (
    echo [오류] %PY% 에 numpy/scipy/matplotlib 이 없습니다.
    echo        pip install -r requirements.txt 후 다시 실행하거나,
    echo        BEAMSIM_PYTHON 환경변수에 파이썬 경로를 지정하세요.
    pause
    exit /b 1
)

:loop
"%PY%" exhibit.py %*
if %errorlevel%==0 goto :eof
echo 전시 프로그램이 오류로 종료됨 - 5초 후 재시작합니다... (창을 닫으면 중단)
timeout /t 5 /nobreak >nul
goto loop
