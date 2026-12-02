#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
bash ./start.sh stop
echo ""
read -r -p "창을 닫으려면 Enter 키를 누르세요..."
