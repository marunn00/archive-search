@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] 가상환경(.venv^)을 생성합니다...
  where uv >nul 2>&1
  if %errorlevel%==0 (
    uv venv --python 3.12 .venv
  ) else (
    python -m venv .venv
  )
  if errorlevel 1 (
    echo Python 3.12 이상이 필요합니다. https://www.python.org 에서 설치한 뒤 다시 실행하세요.
    pause
    exit /b 1
  )
  echo [2/3] 필요한 패키지를 설치합니다(처음 한 번만 수 분 소요^)...
  where uv >nul 2>&1
  if %errorlevel%==0 (
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
  ) else (
    .venv\Scripts\python.exe -m pip install -r requirements.txt
  )
  if errorlevel 1 (
    echo 패키지 설치 중 오류가 발생했습니다.
    pause
    exit /b 1
  )
)

echo [3/3] 아카이브 말로 찾기를 시작합니다: http://localhost:8501
.venv\Scripts\streamlit.exe run app.py --browser.gatherUsageStats false
if errorlevel 1 pause
