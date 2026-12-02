"""영상 수집·색인: URL/파일 추가 + 영상별 감각 색인(시각·장면/화면 글자·음원 지문·소리) 현황과 구축."""
import tempfile
from pathlib import Path

import streamlit as st

import audio_search
import index
import ingest
import scene_index
import sound_search
import vision_search
from ui.state import get_con, media_rows

con = get_con()
st.title("영상 수집·색인")

with st.container(border=True):
    st.markdown("**영상 추가**")
    urls = st.text_area(
        "영상 URL — 유튜브 · KTV 국민방송(ktv.go.kr) (여러 개는 줄바꿈)",
        height=88,
        key="ing_urls",
        placeholder="https://www.youtube.com/watch?v=...\nhttps://www.ktv.go.kr/content/view?content_id=752523",
    )
    c1, c2, c3, c4 = st.columns(4)
    with_visual = c1.checkbox("이미지·장면 색인", value=True, key="ing_vis", help="유튜브 스토리보드·KTV 360P 키프레임 + 컷·장면 속성·얼굴 수·화면 글자")
    with_audio = c2.checkbox("음원·소리 색인", value=True, key="ing_aud", help="음향 지문 + 소리 이벤트 + 소리 임베딩")
    with_video = c3.checkbox("영상 파일도 받기", key="ing_video", help="클립·PNG 즉시 생성, 초 단위 키프레임")
    with_ocr = c4.checkbox("영상 전체 OCR(2초 간격)", key="ing_ocr", help="영상 파일을 받아 2초 간격으로 화면 글자 판독")

    def after_ingest(log):
        index.embed_missing(con, log=log)
        for m in media_rows(con):
            if with_visual and m["n_kf"] and not m["n_shot"]:
                scene_index.index_video_scenes(con, m["video_id"], with_ocr=not with_ocr, log=log)

    if st.button("URL 추가", type="primary", disabled=not urls.strip()):
        for u in [x.strip() for x in urls.splitlines() if x.strip()]:
            with st.status(f"처리 중: {u}", expanded=True) as s:
                try:
                    ingest.ingest_url(u, want_video=with_video, want_ocr=with_ocr, want_visual=with_visual, want_audio=with_audio, log=s.write)
                    after_ingest(s.write)
                    s.update(label=f"완료: {u}", state="complete")
                except Exception as e:
                    s.update(label=f"실패: {u}", state="error")
                    st.error(str(e)[:500])
    with st.expander("로컬 영상 파일 올리기"):
        up = st.file_uploader("영상 파일", type=["mp4", "mov", "mkv", "m4v", "webm"], key="ing_file")
        sub = st.file_uploader("자막 파일(선택)", type=["srt", "vtt"], key="ing_sub")
        if up and st.button("파일 추가"):
            tmp = Path(tempfile.mkdtemp()) / up.name
            tmp.write_bytes(up.getbuffer())
            sub_path = None
            if sub:
                sub_path = tmp.with_suffix(Path(sub.name).suffix)
                sub_path.write_bytes(sub.getbuffer())
            with st.status(f"처리 중: {up.name}", expanded=True) as s:
                try:
                    ingest.ingest_file(tmp, subtitle_path=sub_path, want_ocr=with_ocr, want_visual=with_visual, want_audio=with_audio, log=s.write)
                    after_ingest(s.write)
                    s.update(label=f"완료: {up.name}", state="complete")
                except Exception as e:
                    s.update(label=f"실패: {up.name}", state="error")
                    st.error(str(e)[:500])

rows = media_rows(con)
st.subheader("영상별 색인 현황")
st.dataframe([{
    "영상": m["title"][:40], "길이(분)": round((m["duration"] or 0) / 60), "문장": m["n_sent"], "화면 글자": m["n_ocr"],
    "키프레임": m["n_kf"], "컷": m["n_shot"], "음원 지문": "있음" if m["has_aud"] else "없음",
    "소리 임베딩 창": m["n_aemb"], "소리 이벤트": m["n_sev"], "라이선스": m["license"],
} for m in rows], width="stretch", hide_index=True)

missing = {
    "시각(키프레임)": [m for m in rows if not m["n_kf"]],
    "장면·화면 글자": [m for m in rows if m["n_kf"] and not m["n_shot"]],
    "음원 지문": [m for m in rows if not m["has_aud"]],
    "소리 이벤트·임베딩": [m for m in rows if m["has_aud"] and not m["n_aemb"]],
}
jobs = {
    "시각(키프레임)": lambda vid, log: vision_search.index_video_visual(con, vid, log=log),
    "장면·화면 글자": lambda vid, log: scene_index.index_video_scenes(con, vid, log=log),
    "음원 지문": lambda vid, log: audio_search.index_video_audio(con, vid, log=log),
    "소리 이벤트·임베딩": lambda vid, log: sound_search.index_video_sound(con, vid, log=log),
}
cols = st.columns(len(missing))
for col, (name, todo) in zip(cols, missing.items()):
    if not todo:
        col.success(f"{name}: 모두 완료")
    elif col.button(f"{name} 만들기 ({len(todo)}편)", width="stretch", key=f"build_{name}"):
        with st.status(f"{name} 색인 구축 중…", expanded=True) as s:
            for m in todo:
                try:
                    jobs[name](m["video_id"], s.write)
                except Exception as e:
                    s.write(f"실패({m['video_id']}): {str(e)[:300]}")
            s.update(label=f"{name} 색인 완료", state="complete")
        st.rerun()
st.caption("처리 시간 실측(5시간 41분 기준): 시각 1.9분 · 장면·화면 글자 4.6분 · 음원 지문 2.1분 · 소리 이벤트·임베딩 12.8분.")
