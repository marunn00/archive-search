"""AGENTS.md 최우선 검수 지침 자동 실행 스크립트.

실행: .venv/bin/python verify.py
검증 항목:
 1. 저장소 건전성·무결성(원본/파생 분리, 반개구간, 벡터·FTS·7축 커버리지)
 2. 온전한 한 문장 출력 무결성(조각 자막이 아닌 복원 문장 반환)
 3. 7개 축 개체 추출·축별 전용 벡터 검색(노인·직업·인물·물체·시기·이벤트·장소)
 4. 의역·별칭 확장 검색('주식 시장이 크게 떨어졌다', '고령자 안부')
 5. 제외 조건 선행 적용(Selection Pushdown: '코스피 말고 젠슨 황')
 6. 시간 범위 필터('앞부분 10분 코스피') 및 2글자 검색('노인')
 7. 부재 질문 거짓 적중 억제('대통령 기자회견', '축구 월드컵 경기', '역삼동 방화 화재')
 8. 유사 장면 재검색(search_similar)
 9. RAG JSONL + .ragpack.zip 내보내기 → SHA-256 검증 → 임시 DB 무손실 왕복 복원(재임베딩 0회)
10. OTIO · EDL · SRT · 묶음 ZIP 내보내기 유효성
11. Streamlit 웹 앱(AppTest) 무오류 실행 — 통합 검색 + 나머지 9개 화면
(소리·장면·보관함·라우터·이식형 v2는 verify_multimodal.py에서 검수)
"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

from common import FACET_ORDER, connect, run_ffmpeg
import audio_search
import export
import rag_store
import search
import vision_search


def check(name, cond, detail=""):
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        raise AssertionError(f"{name}: {detail}")


def main():
    con = connect()

    # 1. 저장소 건전성
    audit = rag_store.audit_storage(con)
    check("1. 저장소 건전성·무결성", audit["healthy"] and audit["integrity"]["invalid_intervals"] == 0,
          f"segments={audit['counts']['segments']}, sentences={audit['counts']['sentences']}, "
          f"entities={audit['counts']['entities']}, facet_vecs={audit['counts']['facet_vecs']}, issues={audit['issues']}")

    # 2. 7개 축 모두 개체 및 전용 벡터 보유
    empty_facets = [f for f in FACET_ORDER if audit["facet_counts"][f]["embedded"] == 0]
    check("2. 7개 축 개체·전용 벡터 존재", len(empty_facets) == 0, f"missing={empty_facets}")

    # 3. 온전한 문장 출력 + 핵심 검색
    r_med = search.search(con, "정신 응급 병상")
    b_med = r_med["results"][0]
    check("3. 온전한 한 문장 출력(정신 응급 병상)",
          r_med["status"] == "ok" and "정신" in b_med["headline_sentence"] and b_med["headline_sentence"].endswith("."),
          f"[{b_med['headline_start']:.1f}~{b_med['headline_end']:.1f}] {b_med['headline_sentence'][:55]}")

    # 4. 의역 검색(과거 실패 케이스 회귀 검증)
    r_kospi = search.search(con, "주식 시장이 크게 떨어졌다")
    b_kospi = r_kospi["results"][0]
    check("4. 의역·별칭 확장(주식 시장이 크게 떨어졌다 → 코스피 폭락)",
          r_kospi["status"] == "ok" and b_kospi["video_id"] == "yt_XdZw5TZq1Z8" and "코스피" in b_kospi["headline_sentence"],
          f"{b_kospi['video_id']} :: {b_kospi['headline_sentence'][:55]}")

    # 5. 노인·연령 축 + 별칭/ASR 오타 보정 + 2글자 검색
    r_old = search.search(con, "고령자 안부")
    b_old = r_old["results"][0]
    check("5. 7축(노인·연령) + ASR오타 보정(고령자 안부 → 노인)",
          r_old["status"] == "ok" and "age_group" in b_old["entities"] and "노인" in b_old["entities"]["age_group"],
          f"{b_old['headline_sentence'][:55]}")

    r_2char = search.search(con, "노인")
    check("6. FTS 2글자 검색(노인)", r_2char["status"] == "ok" and len(r_2char["results"]) >= 1,
          f"hits={len(r_2char['results'])}")

    # 7. 명시적 축 필터(직업=의사)
    r_doc = search.search(con, "", facet_filters={"occupation": ["의사"]})
    check("7. 명시적 축 필터(직업=의사)",
          r_doc["status"] == "ok" and all("의사" in x["entities"].get("occupation", []) for x in r_doc["results"]),
          f"hits={len(r_doc['results'])}")

    # 8. 제외 조건 선행 적용
    r_excl = search.search(con, "코스피 말고 젠슨 황")
    b_excl = r_excl["results"][0]
    check("8. 제외 조건(코스피 말고 젠슨 황)",
          r_excl["status"] == "ok" and "코스피" not in b_excl["headline_sentence"] and "젠슨 황" in b_excl["headline_sentence"],
          f"{b_excl['headline_sentence'][:55]}")

    # 9. 시간 범위 필터
    r_rng = search.search(con, "앞부분 10분 코스피")
    check("9. 시간 범위 필터(앞부분 10분 코스피)",
          r_rng["status"] == "ok" and all(x["start"] < 600.0 for x in r_rng["results"]),
          f"max_start={max(x['start'] for x in r_rng['results']):.1f}s")

    # 10. 부재 질문 거짓 적중 억제
    for neg_q in ("대통령 기자회견", "축구 월드컵 경기", "역삼동 방화 화재"):
        rn = search.search(con, neg_q)
        check(f"10. 부재 질문 거절({neg_q})", rn["status"] == "no_match", f"status={rn['status']}")

    # 11. 유사 장면 검색
    r_sim = search.search_similar(con, "yt_KERFAA2Yxyg", 1757.0, 1768.0, top_k=3)
    check("11. 유사 장면 재검색", len(r_sim["results"]) >= 1 and all(x["headline_sentence"] for x in r_sim["results"]),
          f"top1={r_sim['results'][0]['headline_sentence'][:45]}")

    # 12. RAG JSONL & .ragpack.zip 무손실 왕복 복원 검증(임시 DB)
    jsonl_txt = rag_store.export_rag_jsonl(con, ["yt_XdZw5TZq1Z8"])
    chunks = [json.loads(line) for line in jsonl_txt.splitlines() if line.strip()]
    check("12a. RAG 청크 JSONL 포맷", len(chunks) > 100 and all({"chunk_id", "sentence", "entities", "raw_segments", "start_tc"} <= set(c) for c in chunks[:5]),
          f"chunks={len(chunks)}")

    pack_bytes = rag_store.export_ragpack_zip(con, ["yt_XdZw5TZq1Z8"])
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        tmp_db = Path(tf.name)
    try:
        tcon = connect(tmp_db)
        imp = rag_store.import_ragpack_zip(tcon, pack_bytes)
        taudit = rag_store.audit_storage(tcon, tmp_db)
        tr = search.search(tcon, "주식 시장이 크게 떨어졌다")
        check("12b. .ragpack.zip SHA-256 왕복 복원·검색",
              taudit["healthy"] and imp["seg_vecs"] == imp["segments"] and tr["status"] == "ok",
              f"restored seg={imp['segments']}, sent={imp['sentences']}, ent={imp['entities']}, vec={imp['seg_vecs']}+{imp['facet_vecs']}")
        tcon.close()
    finally:
        tmp_db.unlink(missing_ok=True)
        search.invalidate_caches()

    # 13. OTIO · EDL · SRT · 묶음 ZIP 유효성
    otio = json.loads(export.otio_json(r_med["results"]))
    zbytes = export.bundle_zip(r_med)
    with zipfile.ZipFile(Path(tempfile.mktemp(suffix=".zip")) if False else __import__("io").BytesIO(zbytes)) as zf:
        znames = set(zf.namelist())
    check("13. OTIO·묶음 ZIP 내보내기",
          otio["OTIO_SCHEMA"] == "Timeline.1" and {"results.json", "timeline.edl", "timeline.otio", "subtitles.srt", "rag_evidence.jsonl"} <= znames,
          f"files={sorted(znames)}")

    # 14. 이미지 유사 장면 검색 검수(시각 색인이 있을 때)
    if audit["counts"]["keyframes"] > 0:
        from PIL import Image, ImageDraw

        sample_png = Path(__file__).resolve().parent / "data" / "clips" / "yt_KERFAA2Yxyg_1748.8_1779.1.png"
        if sample_png.exists():
            ri = vision_search.search_by_image(con, sample_png, top_k=3)
            bi = ri["results"][0] if ri["results"] else None
            check("14a. 이미지 검색(국무회의 스크린샷 → 원본 위치)",
                  ri["status"] == "ok" and bi is not None and bi["video_id"] == "yt_KERFAA2Yxyg"
                  and abs(bi["peak_pts"] - 1764.0) <= 30.0 and bool(bi["headline_sentence"]),
                  f"status={ri['status']} vid={bi and bi['video_id']} pts={bi and bi['peak_pts']} sem={bi and bi['sem_sim']}")

        # 무관 이미지 잡음 바닥 거절 검증
        unrel_img = Image.new("RGB", (320, 240), (20, 180, 90))
        ImageDraw.Draw(unrel_img).ellipse((60, 40, 260, 200), fill=(255, 220, 0))
        ru = vision_search.search_by_image(con, unrel_img, top_k=3)
        check("14b. 이미지 검색 잡음 바닥(무관 도형 → no_match)",
              ru["status"] == "no_match", f"status={ru['status']} floor={ru.get('noise_floor')}")

    # 15. 음원 일부분 위치 정밀 검색 검수(음원 색인이 있을 때)
    if audit["counts"]["audio_videos"] > 0:
        sample_mp4 = Path(__file__).resolve().parent / "data" / "clips" / "yt_KERFAA2Yxyg_1748.8_1779.1.mp4"
        if sample_mp4.exists():
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                clean_mp3 = td / "clean_7s.mp3"
                noisy_mp3 = td / "noisy_7s.mp3"
                unrel_wav = td / "unrel.wav"
                run_ffmpeg(["-ss", "10.0", "-i", str(sample_mp4), "-t", "7.0", "-vn", "-b:a", "64k", str(clean_mp3)])
                run_ffmpeg([
                    "-i", str(clean_mp3),
                    "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.015:duration=7.0",
                    "-filter_complex", "[0:a]volume=0.6[a0];[a0][1:a]amix=inputs=2:duration=first",
                    "-b:a", "48k", str(noisy_mp3),
                ])
                run_ffmpeg([
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                    "-f", "lavfi", "-i", "sine=frequency=660:duration=6",
                    "-filter_complex", "amix=inputs=2", str(unrel_wav),
                ])
                ra1 = audio_search.search_by_audio(con, clean_mp3, top_k=3)
                ba1 = ra1["results"][0] if ra1["results"] else None
                check("15a. 음원 부분 위치(7초 MP3 → 오차 ≤1.0초)",
                      ra1["status"] == "ok" and ba1 is not None and ba1["video_id"] == "yt_KERFAA2Yxyg"
                      and abs(ba1["start"] - 1758.8) <= 1.0,
                      f"status={ra1['status']} start={ba1 and ba1['start']}s err={ba1 and round(abs(ba1['start']-1758.8), 2)}s fp={ba1 and ba1['fp_aligned']} mel={ba1 and ba1['mel_sim']}")

                ra2 = audio_search.search_by_audio(con, noisy_mp3, top_k=3)
                ba2 = ra2["results"][0] if ra2["results"] else None
                check("15b. 음원 부분 위치(잡음+0.6x볼륨 MP3 → 오차 ≤1.0초)",
                      ra2["status"] == "ok" and ba2 is not None and ba2["video_id"] == "yt_KERFAA2Yxyg"
                      and abs(ba2["start"] - 1758.8) <= 1.0,
                      f"status={ra2['status']} start={ba2 and ba2['start']}s err={ba2 and round(abs(ba2['start']-1758.8), 2)}s fp={ba2 and ba2['fp_aligned']} mel={ba2 and ba2['mel_sim']}")

                ra3 = audio_search.search_by_audio(con, unrel_wav, top_k=3)
                check("15c. 음원 검색 잡음 바닥(무관 사인파 → no_match)",
                      ra3["status"] == "no_match", f"status={ra3['status']}")

    # 16. Streamlit AppTest 무오류 실행
    from streamlit.testing.v1 import AppTest
    max_hist_before = con.execute("SELECT COALESCE(MAX(hist_id), 0) FROM work_history").fetchone()[0]
    try:
        at = AppTest.from_file("app.py", default_timeout=240)
        at.run()
        check("16a. Streamlit 초기 렌더링(통합 검색)", len(at.exception) == 0, f"exceptions={[e.value for e in at.exception]}")
        at.text_input(key="uq").set_value("고령자 안부").run()
        check("16b. 통합 검색 렌더링(고령자 안부)", len(at.exception) == 0 and len(at.info) >= 1,
              f"exceptions={[e.value for e in at.exception]}, headline={at.info[0].value[:45] if at.info else '-'}")
        errs = {}
        for page in ("text_search", "image_search", "sound_page", "agent_workspace", "work_history",
                     "browse", "facets", "library", "ingest_page", "storage", "audit"):
            at.switch_page(f"views/{page}.py").run()
            if at.exception:
                errs[page] = [str(e.value)[:120] for e in at.exception]
        check("16c. 나머지 11개 화면 무오류 렌더링", not errs, f"errors={errs}")
    finally:
        con.execute("DELETE FROM work_history WHERE hist_id > ?", (max_hist_before,))
        con.commit()

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nVERIFICATION FAILED: {e}", file=sys.stderr)
        sys.exit(1)
