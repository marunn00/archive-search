"""멀티모달 확장 검수 — 소리 이벤트 · 비슷한 소리 · 반복 출현 · 장면(컷·속성·인물) · 화면 글자 · 통합 라우터 · 자료 보관함.

실행: .venv/bin/python verify_multimodal.py
기대값 출처(검사 대상 코드의 출력이 아님):
- 소리 이벤트: 유튜브 자막에 사람이 붙인 소리 표시([음악]·[웃음]·[종소리])
- 비슷한 소리: 다른 모델(AST)이 태깅한 박수 구간 / 질의를 잘라 온 원래 위치
- 반복 출현: 같은 음원 조각을 알려진 오프셋(0초·26초)에 두 번 넣어 만든 합성 테이프
- 장면: 1,861프레임 접촉 시트 육안 검수에서 확인한 도표 프레임 시각, 국회 공청회 영상
- 화면 글자: Apple Vision 원판독에서 확인한 하단 자막 문구
"""
import sys
import tempfile
from pathlib import Path

from common import HEADLINE_MIN_CHARS, connect, run_ffmpeg
import assets
import audio_search
import rag_store
import router
import scene_index
import search
import sound_search

ROOT = Path(__file__).resolve().parent
SAMPLE_MP4 = ROOT / "data" / "clips" / "yt_KERFAA2Yxyg_1748.8_1779.1.mp4"
SAMPLE_PNG = ROOT / "data" / "clips" / "yt_KERFAA2Yxyg_1748.8_1779.1.png"
NEWS = "yt_XdZw5TZq1Z8"
MEETING = "yt_KERFAA2Yxyg"
HEARING = "yt_dI40tVikLrM"
CHART_FRAMES = {40, 50, 60, 100, 110, 149, 189, 219}  # 접촉 시트에서 도표·그래프로 확인한 뉴스 프레임(초)
NEWS_PARLIAMENT_FRAMES = {2560}  # 접촉 시트에서 국회 본회의장으로 확인한 뉴스 프레임(초, 예산안 심사 보도)


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        raise AssertionError(f"{name}: {detail}")


def overlaps(con, vid, label, s, e, tol=5.0):
    return con.execute("SELECT COUNT(*) FROM sound_event WHERE video_id=? AND label=? AND start <= ? AND end >= ?",
                       (vid, label, e + tol, s - tol)).fetchone()[0] > 0


def main():
    con = connect()
    td = Path(tempfile.mkdtemp())

    # ---------- 소리 ----------
    for mark, group, need in (("[음악]", "음악", 0.9), ("[웃음]", "웃음", 0.5), ("[종소리]", "종소리·차임", 1.0)):
        rows = con.execute("SELECT video_id, start, end FROM segment WHERE track='sub' AND text LIKE ?", (f"%{mark}%",)).fetchall()
        hit = sum(overlaps(con, r["video_id"], group, r["start"], r["end"]) for r in rows)
        check(f"S1. 소리 이벤트 재현율 {mark}→{group} ≥ {need:.0%}", rows and hit / len(rows) >= need, f"{hit}/{len(rows)}")

    r = sound_search.search_by_sound_text(con, "박수 소리")
    check("S2a. 소리 이름 검색(박수 소리)", r["status"] == "ok" and r["results"][0].get("event_label") == "박수",
          f"status={r['status']} top={r['results'][0]['match_kind'] if r['results'] else '-'}")
    short = []
    for x in r["results"]:
        has_full = con.execute(
            "SELECT 1 FROM sentence WHERE video_id=? AND track!='ocr' AND end > ? AND start < ? AND length(text) >= ? LIMIT 1",
            (x["video_id"], x["start"] - 4.0, x["end"] + 4.0, HEADLINE_MIN_CHARS)).fetchone()
        if has_full and len(x["headline_sentence"]) < HEADLINE_MIN_CHARS:
            short.append((x["video_id"][-5:], round(x["start"], 1), x["headline_sentence"]))
    check("S2c. 소리 결과 대표 문장 — 근처에 온전한 문장이 있으면 짧은 조각('이어서' 등)을 내세우지 않음", not short, str(short[:3]))
    r = sound_search.search_by_sound_text(con, "로켓 발사음")
    check("S2b. 소리 사전에 없는 표현 → no_match + 안내", r["status"] == "no_match" and "찾을 수 있습니다" in r["reason"], r["status"])

    clap_ev = con.execute("SELECT * FROM sound_event WHERE video_id=? AND label='박수' ORDER BY score DESC LIMIT 1", (MEETING,)).fetchone()
    music_ev = con.execute("SELECT * FROM sound_event WHERE video_id=? AND label='음악' AND end-start >= 30 ORDER BY score DESC LIMIT 1", (MEETING,)).fetchone()
    row = con.execute("SELECT video_id, title, url, path FROM media WHERE video_id=?", (MEETING,)).fetchone()
    with audio_search.audio_source(row) as (src, _):
        clap_q, music_q, other = td / "clap.mp3", td / "music.mp3", td / "other.wav"
        mid = (clap_ev["start"] + clap_ev["end"]) / 2
        run_ffmpeg(["-ss", f"{mid - 3:.2f}", "-i", str(src), "-t", "6", "-vn", "-b:a", "96k", str(clap_q)])
        run_ffmpeg(["-ss", f"{music_ev['start'] + 10:.2f}", "-i", str(src), "-t", "8", "-vn", "-b:a", "96k", str(music_q)])
        run_ffmpeg(["-ss", "3000", "-i", str(src), "-t", "20", "-vn", "-ac", "1", "-ar", "16000", str(other)])

    r = sound_search.search_similar_sound(con, clap_q, top_k=5, exclude=(MEETING, clap_ev["start"] - 5, clap_ev["end"] + 5))
    top3 = r["results"][:3]
    check("S3. 비슷한 소리 — 다른 녹음의 박수(AST 박수 구간과 겹침) 상위 3위 안 + 판정 ok",
          r["status"] == "ok" and any(overlaps(con, x["video_id"], "박수", x["start"], x["end"]) for x in top3),
          f"status={r['status']} top3={[(x['video_id'][-5:], x['start'], x['score']) for x in top3]}")
    r = sound_search.search_similar_sound(con, music_q, top_k=3)
    b = r["results"][0]
    check("S4. 비슷한 소리 — 자기 위치(음악) 1위·오차 5초 이내·'거의 같은 소리'",
          b["video_id"] == MEETING and abs(b["start"] - (music_ev["start"] + 10)) <= 5.0 and b["match_kind"] == "거의 같은 소리",
          f"status={r['status']} top=({b['video_id'][-5:]}, {b['start']}) expect={music_ev['start'] + 10:.1f} sim={b['score']}")

    speech = td / "speech.mp3"
    run_ffmpeg(["-ss", "10", "-i", str(SAMPLE_MP4), "-t", "7", "-vn", "-b:a", "64k", str(speech)])
    r = sound_search.search_similar_sound(con, speech, top_k=5, exclude=(MEETING, 1748.8, 1779.1))
    check("S5. 아카이브에 없는 회의실 발언(자기 위치 제외) → 동점 감지로 '확인 필요'(위치 단정 금지)",
          r["status"] == "needs_review" and r["tie"], f"status={r['status']} floor={r['noise_floor']}")
    sine = td / "sine.wav"
    run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-f", "lavfi", "-i", "sine=frequency=660:duration=6",
                "-filter_complex", "amix=inputs=2", str(sine)])
    r = sound_search.search_similar_sound(con, sine, top_k=3)
    check("S6. 무관 합성음(사인파) → no_match", r["status"] == "no_match", f"status={r['status']} floor={r['noise_floor']}")

    # 반복 출현: A(6초) + 다른 소리 20초 + A → A의 정확 위치 0초·26초
    a6, tape = td / "a6.wav", td / "tape.wav"
    run_ffmpeg(["-ss", "12", "-i", str(SAMPLE_MP4), "-t", "6", "-vn", "-ac", "1", "-ar", "16000", str(a6)])
    run_ffmpeg(["-i", str(a6), "-i", str(other), "-i", str(a6), "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1", str(tape)])
    tcon = connect(td / "tape.db")
    tcon.execute("INSERT INTO media(video_id,title,path,duration,source,status) VALUES('tape','합성 테이프',?,32,'test','ready')", (str(tape),))
    tcon.commit()
    audio_search.index_video_audio(tcon, "tape", with_semantic=False)
    q = td / "a6.mp3"
    run_ffmpeg(["-i", str(a6), "-b:a", "64k", str(q)])
    r = audio_search.search_by_audio(tcon, q, top_k=5)
    occ = sorted(o["start"] for o in r["occurrences"])
    check("S7. 같은 녹음 반복 출현 전부 찾기(0초·26초)",
          len(occ) == 2 and abs(occ[0] - 0.0) <= 1.0 and abs(occ[1] - 26.0) <= 1.0, f"occurrences={occ}")
    tcon.close()

    # ---------- 장면 ----------
    for vid in (NEWS, MEETING, HEARING):
        shots = con.execute("SELECT start, end, rep_kf_id FROM shot WHERE video_id=? ORDER BY start", (vid,)).fetchall()
        gaps_ok = all(b["start"] >= a["end"] - 1e-6 for a, b in zip(shots, shots[1:]))
        reps_ok = all(con.execute("SELECT COUNT(*) FROM keyframe WHERE kf_id=? AND pts >= ? AND pts < ?",
                                  (s["rep_kf_id"], s["start"], s["end"])).fetchone()[0] for s in shots)
        check(f"V1. 컷 구간 무결성({vid[-5:]})", len(shots) >= 10 and gaps_ok and reps_ok, f"shots={len(shots)}")
    r = scene_index.search_by_scene(con, labels=["도표·그래프"], top_k=3, video_ids=[NEWS, MEETING, HEARING])
    got = [round(x["peak_pts"]) for x in r["results"]]
    check("V2. 장면 속성 '도표·그래프' 상위 3개 = 육안 확인 도표 프레임",
          r["status"] == "ok" and all(x["video_id"] == NEWS and any(abs(g - c) <= 1 for c in CHART_FRAMES) for x, g in zip(r["results"], got)),
          f"top3={[(x['video_id'][-5:], g) for x, g in zip(r['results'], got)]}")
    r = scene_index.search_by_scene(con, labels=["국회·의회장"], top_k=3, video_ids=[NEWS, MEETING, HEARING])
    check("V3. 장면 속성 '국회·의회장' 상위 3개 = 국회 공청회 영상 또는 육안 확인한 국회 프레임",
          r["results"] and all(x["video_id"] == HEARING or (x["video_id"] == NEWS and any(abs(x["peak_pts"] - f) <= 1 for f in NEWS_PARLIAMENT_FRAMES))
                               for x in r["results"]),
          f"top3={[(x['video_id'][-5:], round(x['peak_pts'])) for x in r['results']]}")
    n_null = con.execute("SELECT COUNT(*) FROM keyframe WHERE face_count IS NULL").fetchone()[0]
    n_close = con.execute("SELECT COUNT(*) FROM scene_tag WHERE label='인물 클로즈업'").fetchone()[0]
    check("V4. 얼굴 수(신원 미식별) 전 키프레임 기록 + 인물 클로즈업 태그", n_null == 0 and n_close > 0, f"null={n_null} closeup={n_close}")
    trailer = con.execute("SELECT start FROM segment WHERE video_id=? AND track='ocr' AND text LIKE '%트레일러 전도 사고%'", (NEWS,)).fetchall()
    marks = con.execute("SELECT COUNT(*) FROM segment WHERE track='ocr' AND lower(replace(text,' ','')) IN ('kbs24','ktv')").fetchone()[0]
    check("V5. 화면 글자: 하단 자막 판독 + 채널 로고 제거",
          any(abs(t["start"] - 1265) <= 15 for t in trailer) and marks == 0, f"trailer@{[round(t['start']) for t in trailer]} logos={marks}")
    r = search.search(con, "하단 자막에 뜬 젠슨 황")
    check("V6. 화면 글자 질의(하단 자막에 뜬 젠슨 황) → OCR 근거 ok",
          r["status"] == "ok" and "젠슨 황" in r["results"][0]["headline_sentence"] and "ocr" in r["results"][0]["channels"],
          f"status={r['status']} top={r['results'][0]['headline_sentence'][:40] if r['results'] else '-'}")

    # ---------- 라우터 ----------
    p = router.analyze("음악 나오는 회의 장면")
    check("R1. '음악 나오는 회의 장면' → 소리+장면 동시 요구", {"sound", "scene"} <= set(p["routes"]) and p["require_all"], str(p["routes"]))
    p = router.analyze("국회 장면에서 예산 이야기")
    check("R2. '국회 장면에서 예산 이야기' → 장면(국회만)+말", p["scene_labels"] == ["국회·의회장"] and "text" in p["routes"],
          f"{p['routes']} labels={p['scene_labels']}")
    p = router.analyze("개 나오는 장면")
    check("R3. '개 나오는 장면'은 소리 경로로 보내지 않음", "sound" not in p["routes"], str(p["routes"]))
    r = router.unified_search(con, "박수 소리 나오는 장면", top_k=3)
    check("R4. 통합 검색 '박수 소리 나오는 장면' → 소리 근거 ok", r["status"] == "ok" and "sound" in r["results"][0]["routes"],
          f"status={r['status']} routes={r['route_results']}")
    r = router.unified_search(con, "안녕 사용법 알려줘")
    check("R5. 인사·도움말 → 안내 응답", r["status"] == "help", r["status"])
    r = router.unified_search(con, "음악 없이 말만 나오는 부분", top_k=10)
    overlap = [x for x in r["results"] if con.execute(
        "SELECT 1 FROM sound_event WHERE video_id=? AND label='음악' AND end > ? AND start < ? LIMIT 1",
        (x["video_id"], x["start"], x["end"])).fetchone()]
    check("R6. '음악 없이 말만 나오는 부분' → 음악을 찾지 않고 음악 구간과 겹치는 결과 제외",
          "sound" not in r["plan"]["routes"] and r["plan"]["exclude_sound"] == ["음악"] and not overlap,
          f"routes={r['plan']['routes']} exclude={r['plan']['exclude_sound']} overlap={len(overlap)}")
    plans = {q: router.analyze(q) for q in ("기침하는 장면", "회의실에서 박수치는 장면", "박수", "도표", "음악 산업 예산")}
    check("R7. 행동·한 단어 소리 질문 → 소리 경로('기침하는 장면'·'박수'), 소리+장면 동시('회의실에서 박수치는 장면')",
          "sound" in plans["기침하는 장면"]["routes"] and "sound" in plans["박수"]["routes"]
          and plans["회의실에서 박수치는 장면"]["require_all"],
          str({q: list(p["routes"]) for q, p in plans.items()}))
    check("R8. '도표' 한 단어 → 장면 경로, '음악 산업 예산'(음악에 관한 말) → 소리 경로 아님",
          "scene" in plans["도표"]["routes"] and "sound" not in plans["음악 산업 예산"]["routes"],
          f"도표={list(plans['도표']['routes'])} 음악 산업 예산={list(plans['음악 산업 예산']['routes'])}")

    # ---------- 자료 보관함(시험 후 삭제) ----------
    made = []
    try:
        img = assets.add_asset(con, SAMPLE_PNG.read_bytes(), "verify_sample.png")
        made.append(img["asset_id"])
        aud = assets.add_asset(con, speech.read_bytes(), "verify_speech.mp3")
        made.append(aud["asset_id"])
        dup = assets.add_asset(con, SAMPLE_PNG.read_bytes(), "verify_again.png")
        check("A1. 보관 시 포맷별 임베딩 생성 + 같은 파일 중복 저장 방지",
              img["spaces"].get("siglip2_image") == 1 and aud["spaces"].get("clap_audio", 0) >= 1 and dup["duplicate"],
              f"image={img['spaces']} audio={aud['spaces']} dup={dup['duplicate']}")
        h = assets.search_assets_by_text(con, "정신 응급 병상")
        check("A2. 한 문장으로 보관함 검색(이미지 속 글자)", h and h[0]["asset_id"] == img["asset_id"], f"top={h[0]['filename'] if h else '-'}")
        fi = assets.find_in_archive(con, img["asset_id"], top_k=1)
        fa = assets.find_in_archive(con, aud["asset_id"], top_k=1)
        check("A3. 보관 자료 → 방송 위치 찾기(이미지 00:29:15 · 음원 00:29:18)",
              fi["image"]["status"] == "ok" and abs(fi["image"]["results"][0]["peak_pts"] - 1755.4) <= 2
              and fa["exact_audio"]["status"] == "ok" and abs(fa["exact_audio"]["results"][0]["start"] - 1758.8) <= 1,
              f"image={fi['image']['results'][0]['peak_pts']} audio={fa['exact_audio']['results'][0]['start']}")
    finally:
        for aid in made:
            assets.delete_asset(con, aid)
    check("A4. 시험 자료 삭제 후 원본 파일 정리", not any(Path(p).exists() for p in [img["path"], aud["path"]]), "")

    # ---------- 이식형 저장(v2) ----------
    pack = rag_store.export_ragpack_zip(con, [NEWS])
    rcon = connect(td / "restore.db")
    info = rag_store.import_ragpack_zip(rcon, pack)
    src_kf = con.execute("SELECT COUNT(*) FROM keyframe WHERE video_id=?", (NEWS,)).fetchone()[0]
    src_tag = con.execute("SELECT COUNT(*) FROM scene_tag WHERE video_id=?", (NEWS,)).fetchone()[0]
    src_ev = con.execute("SELECT COUNT(*) FROM sound_event WHERE video_id=?", (NEWS,)).fetchone()[0]
    r = scene_index.search_by_scene(rcon, labels=["도표·그래프"], top_k=1)
    check("P1. .ragpack v2 왕복: 키프레임·장면 태그·소리 이벤트 건수 일치 + 복원 DB에서 장면 검색",
          info["keyframes"] == src_kf and info["scene_tags"] == src_tag and info["sound_events"] == src_ev and r["status"] == "ok",
          f"kf={info['keyframes']}/{src_kf} tag={info['scene_tags']}/{src_tag} ev={info['sound_events']}/{src_ev}")
    chunks = rag_store.build_rag_chunks(con, [NEWS])
    check("P2. RAG 청크에 소리·장면 라벨 부착", any(c["sound_events"] for c in chunks) and any(c["scene_labels"] for c in chunks),
          f"with_sound={sum(1 for c in chunks if c['sound_events'])} with_scene={sum(1 for c in chunks if c['scene_labels'])} / {len(chunks)}")
    rcon.close()

    # ---------- KTV 국민방송(ktv.go.kr) URL 지원 ----------
    import ktv_source

    kinfo = ktv_source.resolve_ktv("https://www.ktv.go.kr/content/view?content_id=752523")
    rejected_home = False
    try:
        ktv_source.resolve_ktv("https://www.ktv.go.kr/")
    except ValueError:
        rejected_home = True
    check("K1. KTV(ktv.go.kr) URL 해석·HLS 스트림 조회·비영상 페이지 거절·원본 링크 생성",
          kinfo["video_id"] == "ktv_752523" and kinfo["duration"] > 0
          and kinfo["stream_hd"].endswith(".m3u8") and kinfo["stream_low"].endswith(".m3u8")
          and rejected_home
          and ktv_source.source_link(kinfo["url"], 30) == kinfo["url"],
          f"vid={kinfo['video_id']} dur={kinfo['duration']} streams={len(kinfo['streams'])}")

    # ---------- 프로즌 베이스 · 작업 기록/기억 · 위임 에이전트 · 근거(W1~W5, 임시 DB 격리) ----------
    import workspace_agent

    # 원본 테이블 건수 스냅샷(위임 실행·자율 조정 후 절대 불변 확인)
    raw_before = (
        con.execute("SELECT COUNT(*) FROM media").fetchone()[0],
        con.execute("SELECT COUNT(*) FROM segment").fetchone()[0],
    )
    prev_active = workspace_agent.get_active_frozen_base(con)
    created_base_id = None
    created_hist_ids = []
    created_run_ids = []
    try:
        fb = workspace_agent.create_frozen_base(
            con,
            name="verify_frozen_base_tmp",
            description="회귀 검수용 고정 베이스",
            config={"merge_gap": 2.0, "max_tune_rounds": 3, "allow_autonomous_tuning": True},
            activate=False,
        )
        created_base_id = fb["base_id"]
        drift = workspace_agent.check_base_drift(con, fb)
        check("W1. 프로즌 베이스 생성·SHA-256 지문 일치·원본 읽기 전용 잠금",
              bool(fb["fingerprint"]["sha256"]) and drift["matched"] and fb["config"]["read_only_raw"],
              f"hash={fb['fingerprint']['short_hash']} matched={drift['matched']}")

        # W2: 작업 기록 저장 · 중복 방지 · 별도 기억함 고정(Pin)
        u_res = router.unified_search(con, "박수 소리 나오는 장면", top_k=3)
        h1 = workspace_agent.record_work(con, "unified", "박수 소리 테스트", "박수 소리 나오는 장면", u_res, base_id=fb["base_id"], dedupe_sec=60)
        h2 = workspace_agent.record_work(con, "unified", "박수 소리 테스트", "박수 소리 나오는 장면", u_res, base_id=fb["base_id"], dedupe_sec=60)
        created_hist_ids.append(h1["hist_id"])
        pinned = workspace_agent.toggle_pin_work(con, h1["hist_id"], pinned=True, note="검수용 기억 메모")
        mem_list = workspace_agent.list_work_history(con, pinned_only=True, search_text="검수용 기억 메모")
        check("W2. 작업 기록 자동 저장·짧은 재실행 중복 방지·별도 기억함 고정(Pin) 및 메모 조회",
              h1["hist_id"] == h2["hist_id"] and pinned["pinned"] and any(x["hist_id"] == h1["hist_id"] for x in mem_list),
              f"hist_id={h1['hist_id']} dedup={h1['hist_id']==h2['hist_id']} pinned={pinned['pinned']}")

        # W3: 고정 베이스 위 위임 에이전트 자율 조정 + 엄격 모드 비교
        ag_strict = workspace_agent.delegate_unified_task(
            con, "박수 소리 나오는 장면 + 국회 예산안 이야기",
            base_id=fb["base_id"], mode="strict_frozen", top_k=5,
        )
        created_run_ids.append(ag_strict["agent_run_id"])
        created_hist_ids.append(ag_strict["hist_id"])

        ag_auto = workspace_agent.delegate_unified_task(
            con, "음악 나오는 회의 장면",
            base_id=fb["base_id"], mode="delegate_auto", top_k=5,
        )
        created_run_ids.append(ag_auto["agent_run_id"])
        created_hist_ids.append(ag_auto["hist_id"])
        check("W3. 위임 에이전트 — 복합 절 분해·엄격 프로즌 실행(1라운드) vs 자율 조정 및 추적 기록",
              len(ag_strict["plan"]["clauses"]) == 2 and len(ag_strict["rounds"]) == 1
              and ag_strict["status"] in ("ok", "needs_review")
              and len(ag_auto["rounds"]) >= 1 and bool(ag_auto["rounds"][0]["workers"]),
              f"strict_clauses={len(ag_strict['plan']['clauses'])} strict_rounds={len(ag_strict['rounds'])} auto_rounds={len(ag_auto['rounds'])}")

        # W4: 이전 작업 기억을 통합 위임 작업에 적용(기억 연계 provenance 확인)
        ag_mem = workspace_agent.delegate_unified_task(
            con, "국회 예산안 이야기",
            base_id=fb["base_id"], memory_ids=[h1["hist_id"]], mode="memory_merge", top_k=6,
        )
        created_run_ids.append(ag_mem["agent_run_id"])
        created_hist_ids.append(ag_mem["hist_id"])
        has_mem_ref = any(h1["hist_id"] in (x.get("memory_refs") or []) for x in ag_mem["results"])
        applied_run = workspace_agent.mark_agent_run_applied(con, ag_mem["agent_run_id"], note="검수 적용")
        check("W4. 이전 작업 기억을 통합 위임 작업에 적용(기억 출처 연결 + 적용 완료 마킹)",
              has_mem_ref and applied_run["applied_to_workspace"],
              f"mem_linked={has_mem_ref} applied={applied_run['applied_to_workspace']}")

        # W5: 근거·세부 정보 구조 무결성 + 원본 테이블 불변 확인
        ev_rows = ag_mem["evidence_rows"]
        ev_valid = bool(ev_rows) and all(
            e.get("tc_range") and e.get("video_id") and e.get("provenance") and isinstance(e.get("score_detail"), dict)
            for e in ev_rows
        )
        raw_after = (
            con.execute("SELECT COUNT(*) FROM media").fetchone()[0],
            con.execute("SELECT COUNT(*) FROM segment").fetchone()[0],
        )
        check("W5. 근거·세부 정보 메타 무결성 및 원본 테이블(media·segment) 불변 보장",
              ev_valid and raw_before == raw_after,
              f"evidence_n={len(ev_rows)} raw_unchanged={raw_before == raw_after}")
    finally:
        for rid in created_run_ids:
            con.execute("DELETE FROM agent_run WHERE agent_run_id=?", (rid,))
        for hid in set(created_hist_ids):
            con.execute("DELETE FROM work_history WHERE hist_id=?", (hid,))
        if created_base_id is not None:
            con.execute("DELETE FROM frozen_base WHERE base_id=?", (created_base_id,))
        if prev_active:
            workspace_agent.activate_frozen_base(con, prev_active["base_id"])
        con.commit()

    # ---------- 이미지 → 오브젝트 설명 변환 · 검색 방향 설정(I1~I3) ----------
    from PIL import Image, ImageDraw
    import image_understand

    desc_sample = image_understand.describe_image(SAMPLE_PNG, with_ocr=True)
    r_auto = image_understand.search_by_image_guided(con, SAMPLE_PNG, direction="auto", top_k=3, analysis=desc_sample)
    check("I1. 방송 캡처 auto 방향 → 동일 화면 정밀 우선 + 오브젝트 설명·OCR 자동 변환",
          r_auto["status"] == "ok" and r_auto["effective_direction"] == "exact_frame"
          and r_auto["results"][0]["video_id"] == MEETING
          and bool(desc_sample["description_ko"]) and bool(desc_sample["ocr_text"]),
          f"eff={r_auto['effective_direction']} desc={desc_sample['description_ko'][:35]}")

    r_sc = image_understand.search_by_image_guided(
        con, SAMPLE_PNG, direction="object_scene", custom_desc="도표 그래프 화면", top_k=3, analysis=desc_sample,
    )
    r_tx = image_understand.search_by_image_guided(
        con, SAMPLE_PNG, direction="image_to_text", custom_desc="정신 응급 병상", top_k=3, analysis=desc_sample,
    )
    check("I2. 검색 방향 전환 — 오브젝트·장면 묘사(scene_index) 및 이미지→말·자막 텍스트(search) 연동",
          r_sc["status"] in ("ok", "needs_review") and bool(r_sc["results"])
          and r_tx["status"] == "ok" and any("병상" in x["headline_sentence"] for x in r_tx["results"]),
          f"scene={r_sc['status']}({len(r_sc['results'])}) text={r_tx['status']}({len(r_tx['results'])})")

    unrel = Image.new("RGB", (320, 180), (20, 140, 220))
    ImageDraw.Draw(unrel).ellipse((110, 40, 210, 140), fill=(240, 210, 40))
    desc_un = image_understand.describe_image(unrel, with_ocr=False)
    r_un = image_understand.search_by_image_guided(con, unrel, direction="auto", top_k=3, analysis=desc_un)
    check("I3. 무관 합성 도형 → 합성 그래픽 감지 + auto 방향 거짓 적중 거절(no_match)",
          desc_un["is_synthetic"] and r_un["status"] == "no_match" and not r_un["results"],
          f"is_synth={desc_un['is_synthetic']} status={r_un['status']}")

    print("\nALL MULTIMODAL CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nVERIFICATION FAILED: {e}", file=sys.stderr)
        sys.exit(1)
