#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
PORT="${PORT:-8501}"
CMD="${1:-run}"

stop_server() {
  local pids
  pids="$(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
  if [ -z "$pids" ]; then
    echo "포트 ${PORT}에서 실행 중인 서버가 없습니다."
    return 0
  fi
  echo "로컬 서버(포트 ${PORT}, PID: ${pids//$'\n'/, })를 종료합니다..."
  # shellcheck disable=SC2086
  kill $pids 2>/dev/null || true
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || break
    sleep 0.5
  done
  if lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "정상 종료가 지연되어 강제 종료합니다."
    # shellcheck disable=SC2086
    kill -9 $pids 2>/dev/null || true
  fi
  echo "서버가 종료되었습니다."
}

ensure_env() {
  if [ ! -x ".venv/bin/python" ]; then
    echo "[1/3] 가상환경(.venv)을 준비합니다..."
    if ! command -v uv >/dev/null 2>&1; then
      echo "  uv 패키지 관리자를 설치합니다..."
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
    uv venv --python 3.12 .venv
  fi

  local req_hash=""
  if command -v shasum >/dev/null 2>&1; then
    req_hash="$(shasum -a 256 requirements.txt | awk '{print $1}')"
  elif command -v sha256sum >/dev/null 2>&1; then
    req_hash="$(sha256sum requirements.txt | awk '{print $1}')"
  fi

  local stamp=".venv/.requirements.sha256"
  if [ ! -f "$stamp" ] || [ -z "$req_hash" ] || [ "$(cat "$stamp" 2>/dev/null || true)" != "$req_hash" ]; then
    echo "[2/3] 필요한 패키지를 설치/동기화합니다(처음 한 번만 수 분 소요)..."
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python .venv/bin/python -r requirements.txt
    else
      .venv/bin/python -m pip install -r requirements.txt
    fi
    [ -n "$req_hash" ] && printf '%s\n' "$req_hash" > "$stamp"
  fi
}

case "$CMD" in
  stop)
    stop_server
    ;;
  install)
    ensure_env
    echo "설치가 완료되었습니다. './start.sh' 또는 '실행.command'로 바로 실행하세요."
    ;;
  sample)
    ensure_env
    echo "샘플 영상 목록(urls.txt)을 수집·색인합니다..."
    .venv/bin/python ingest.py urls.txt
    echo "[3/3] 아카이브 말로 찾기를 시작합니다: http://localhost:${PORT}"
    exec .venv/bin/streamlit run app.py --server.port "$PORT" --browser.gatherUsageStats false
    ;;
  verify)
    ensure_env
    .venv/bin/python verify.py
    .venv/bin/python verify_multimodal.py
    ;;
  run)
    if lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      echo "이미 http://localhost:${PORT} 에서 실행 중입니다."
      command -v open >/dev/null 2>&1 && open "http://localhost:${PORT}" || true
      exit 0
    fi
    ensure_env
    echo "[3/3] 아카이브 말로 찾기를 시작합니다: http://localhost:${PORT}"
    echo "      종료하려면 이 창에서 Ctrl+C 를 누르거나 '종료.command'를 실행하세요."
    exec .venv/bin/streamlit run app.py --server.port "$PORT" --browser.gatherUsageStats false
    ;;
  *)
    echo "사용법: ./start.sh [run|stop|install|sample|verify]"
    exit 1
    ;;
esac
