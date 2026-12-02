"""영상 둘러보기: 컷별 대표 화면 접촉 시트 · 소리 이벤트 타임라인 · 화면 글자 목록."""
from pathlib import Path

import streamlit as st

import ktv_source
import scene_index
import sound_search
from common import tc
from ui.state import get_con, media_rows

PER_ROW = 4

con = get_con()
rows = media_rows(con)
st.title("영상 둘러보기")
if not rows:
    st.info("아카이브에 영상이 없습니다. '영상 수집·색인' 화면에서 추가하세요.")
    st.stop()

vid = st.selectbox("영상", [m["video_id"] for m in rows], key="browse_vid",
                   format_func=lambda v: next(f"{m['title'][:50]} ({(m['duration'] or 0) / 60:.0f}분)" for m in rows if m["video_id"] == v))
m = next(x for x in rows if x["video_id"] == vid)
url = m["url"]

tab_shot, tab_sound, tab_ocr = st.tabs([f"장면 목록 ({m['n_shot']})", f"소리 타임라인 ({m['n_sev']})", f"화면 글자 ({m['n_ocr']})"])

with tab_shot:
    shots = scene_index.list_shots(con, vid)
    if not shots:
        st.info("이 영상은 장면(컷) 색인이 없습니다. '영상 수집·색인' 화면에서 장면 색인을 만드세요.")
    else:
        method = shots[0]["method"].split(":")[0]
        method_label = "ffmpeg 내용 변화 컷" if method == "ffmpeg_scene" else ("연속 키프레임 변화(2초 간격)" if ktv_source.is_ktv_url(url) else "연속 키프레임 변화(스토리보드 약 10초 간격)")
        st.caption(f"{len(shots)}개 장면 구간 · 판정: {method_label} · "
                   "라벨은 장면 속성·인물(얼굴 수) 태그, 아래 글자는 그 구간의 화면 글자입니다.")
        label_filter = st.pills("장면 속성으로 거르기", sorted({lb for s in shots for lb in s["labels"]}), selection_mode="multi", key="browse_lb")
        view = [s for s in shots if not label_filter or set(label_filter) <= set(s["labels"])]
        for i in range(0, len(view), PER_ROW):
            cols = st.columns(PER_ROW)
            for col, s in zip(cols, view[i:i + PER_ROW]):
                with col.container(border=True):
                    if s["rep_path"] and Path(s["rep_path"]).exists():
                        st.image(s["rep_path"], width="stretch")
                    link = f" · [열기]({ktv_source.source_link(url, s['start'])})" if url else ""
                    st.markdown(f"**{tc(s['start'])}–{tc(s['end'])}**{link}")
                    if s["labels"]:
                        st.caption(" · ".join(s["labels"]))
                    if s["ocr"]:
                        st.caption("“" + " / ".join(t[:28] for t in s["ocr"][:2]) + "”")

with tab_sound:
    events = [e for e in sound_search.list_events(con, video_id=vid) if e["label"] != "말소리"]
    if not events:
        st.info("이 영상은 소리 이벤트 색인이 없거나 특이 소리가 검출되지 않았습니다.")
    else:
        summary = {}
        for e in events:
            s = summary.setdefault(e["label"], {"소리": e["label"], "구간 수": 0, "총 길이(초)": 0.0, "최고 확률": 0.0})
            s["구간 수"] += 1
            s["총 길이(초)"] = round(s["총 길이(초)"] + e["end"] - e["start"], 1)
            s["최고 확률"] = max(s["최고 확률"], round(e["score"], 2))
        st.dataframe(list(summary.values()), width="stretch", hide_index=True)
        pick = st.pills("소리 묶음", list(summary), selection_mode="multi", key="browse_snd")
        for e in events:
            if pick and e["label"] not in pick:
                continue
            link = f"[{tc(e['start'])}]({ktv_source.source_link(url, e['start'])})" if url else tc(e["start"])
            st.markdown(f"- {link} ~ {tc(e['end'])} · **{e['label']}** · {e['source_label']} {e['score']:.2f}")

with tab_ocr:
    q = st.text_input("화면 글자 안에서 찾기", key="browse_ocr_q", placeholder="예: 젠슨 / 예산 / 사고")
    ocr = con.execute("SELECT start, end, text FROM segment WHERE video_id=? AND track='ocr' ORDER BY start", (vid,)).fetchall()
    shown = [o for o in ocr if not q or q in o["text"]]
    st.caption(f"{len(shown)}/{len(ocr)}구간 · Apple Vision OCR(키프레임 2배 확대), 채널 로고 등 상시 표기는 제외")
    st.dataframe([{"시작": tc(o["start"]), "끝": tc(o["end"]), "화면 글자": o["text"]} for o in shown[:500]],
                 width="stretch", hide_index=True, height=420)
