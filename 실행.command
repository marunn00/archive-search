#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
bash ./start.sh run
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo ""
  echo "실행 중 문제가 발생했습니다(코드: $STATUS). 위 메시지를 확인하세요."
  read -r -p "창을 닫으려면 Enter 키를 누르세요..."
fi
exit "$STATUS"

