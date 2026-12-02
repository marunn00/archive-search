"""화면 시각 감사 — Chrome 미설치 환경 우회: Playwright 내장 headless Chromium으로 전 화면을 3개 너비에서 캡처·점검.

실행: .venv/bin/python ui_audit.py [--url http://localhost:8501] [--out data/ui_audit]
- --url 을 비우면 빈 포트에 앱을 직접 띄우고 끝나면 종료
- 화면별 390×844 · 768×1024 · 1440×900 전체 페이지 PNG 저장 + 질문을 입력한 결과 화면(SCENARIOS) 390·1440 캡처
- 브라우저 콘솔 오류 · 페이지 오류 · Streamlit 예외 블록 · 390px 가로 넘침을 집계하고, 하나라도 있으면 종료 코드 1
"""
import argparse
import json
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
PAGES = ["", "text_search", "image_search", "sound_page", "agent_workspace", "work_history",
         "browse", "facets", "library", "ingest_page", "storage", "audit"]
# 결과 화면 점검: (화면 경로, 입력칸 안내 문구 일부, 입력할 질문)
SCENARIOS = [("", "박수 소리 나오는 국회 장면", "박수 소리 나오는 장면"),
             ("text_search", "고령자 안부 묻는 장면", "주식 시장이 크게 떨어졌다")]
SIZES = [(390, 844), (768, 1024), (1440, 900)]
SETTLE_SEC = 1.5
PAGE_TIMEOUT = 180


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_http(url, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=3) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"앱이 {timeout}초 안에 뜨지 않았습니다: {url}")


def _settle(page):
    """스크립트 실행 표시가 사라지고 화면 내용이 SETTLE_SEC 동안 바뀌지 않으면 완료로 본다."""
    page.wait_for_selector('[data-testid="stMain"]', timeout=PAGE_TIMEOUT * 1000)
    t0, last, stable_since = time.time(), None, time.time()
    while time.time() - t0 < PAGE_TIMEOUT:
        running = page.locator('[data-testid="stStatusWidget"], [data-testid="stSpinner"]').count() > 0
        size = page.evaluate("() => document.querySelector('[data-testid=\"stMain\"]').innerText.length")
        if running or size != last:
            last, stable_since = size, time.time()
        elif time.time() - stable_since >= SETTLE_SEC:
            return
        time.sleep(0.3)
    raise RuntimeError("화면이 제한 시간 안에 안정되지 않았습니다.")


def audit(url, out):
    out.mkdir(parents=True, exist_ok=True)
    report = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        jobs = [(path, w, h, None) for path in PAGES for w, h in SIZES]
        jobs += [(path, w, h, (hint, q)) for path, hint, q in SCENARIOS for w, h in (SIZES[0], SIZES[2])]
        for path, w, h, scenario in jobs:
            ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1)
            page = ctx.new_page()
            raw_console, page_errors, failed = [], [], []
            page.on("console", lambda m: raw_console.append((m.text, m.location.get("url", ""))) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            page.goto(f"{url}/{path}", wait_until="domcontentloaded")
            _settle(page)
            name = (path or "unified") + ("_result" if scenario else "")
            if scenario:
                box = page.get_by_placeholder(scenario[0])
                box.fill(scenario[1])
                box.press("Enter")
                time.sleep(1.0)
                _settle(page)
                # Streamlit 본문은 내부 스크롤 영역이라 전체 페이지 캡처로는 아래 결과가 안 찍힌다: 결과 상태 안내로 스크롤
                page.locator('[data-testid="stAlert"]').first.scroll_into_view_if_needed()
                time.sleep(0.5)
            shot = out / f"{name}_{w}.png"
            page.screenshot(path=str(shot), full_page=True)
            exceptions = page.locator('[data-testid="stException"]').all_inner_texts()
            overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
            # 결과 카드에 넣은 외부 재생기(YouTube iframe)가 남기는 메시지는 앱이 고칠 수 없으므로 출처와 함께 따로 남긴다.
            console = [t for t, src in raw_console if not src or src.startswith(url)]
            third_party = [f"{t} @ {src}" for t, src in raw_console if src and not src.startswith(url)]
            # 하위 주소로 바로 열면 Streamlit 프런트엔드가 '<주소>/_stcore/health·host-config'로 기준 경로를 먼저 탐색하고
            # 404를 받으면 루트로 재연결한다. 이 탐색 404와 그에 대응하는 콘솔 줄만 분리하고 나머지는 실패로 남긴다.
            probe = [f for f in failed if path and re.search(rf"/{path}/_stcore/(health|host-config)$", f)]
            failed = [f for f in failed if f not in probe]
            for _ in probe:
                hit = next((c for c in console if "status of 404" in c), None)
                if hit:
                    console.remove(hit)
            report.append({"page": name, "width": w, "console_errors": console, "page_errors": page_errors,
                           "failed_requests": failed, "streamlit_basepath_probe": probe, "third_party_console": third_party,
                           "exceptions": [e[:200] for e in exceptions], "h_overflow_px": overflow, "png": str(shot)})
            ctx.close()
        browser.close()
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="")
    ap.add_argument("--out", default=str(ROOT / "data" / "ui_audit"))
    args = ap.parse_args()
    proc = None
    url = args.url.rstrip("/")
    if not url:
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [str(ROOT / ".venv" / "bin" / "streamlit"), "run", "app.py", "--server.headless", "true", "--server.port", str(port)],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    try:
        _wait_http(url)
        report = audit(url, Path(args.out))
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=20)
    bad = [r for r in report if r["console_errors"] or r["page_errors"] or r["failed_requests"] or r["exceptions"]
           or (r["width"] == 390 and r["h_overflow_px"] > 1)]
    for r in report:
        flag = "FAIL" if r in bad else "OK  "
        print(f"[{flag}] {r['page']:12s} {r['width']:4d}px  console={len(r['console_errors'])} page={len(r['page_errors'])} "
              f"failed={len(r['failed_requests'])} exceptions={len(r['exceptions'])} overflow={r['h_overflow_px']}px")
    (Path(args.out) / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(report)}장 캡처 · 문제 {len(bad)}건 · 보고서 {Path(args.out) / 'report.json'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
