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

tab_shot, tab_sound, tab_ocr, tab_chap, tab_cross = st.tabs(
    [f"장면 목록 ({m['n_shot']})", f"소리 타임라인 ({m['n_sev']})", f"화면 글자 ({m['n_ocr']})",
     "자동 챕터·화자 전환", "교차모달·자막 분석"])


def _items(data, *keys):
    if isinstance(data, dict):
        for k in keys:
            if isinstance(data.get(k), list):
                return data[k]
        return []
    return data or []


def _link(start):
    return f"[{tc(start)}]({ktv_source.source_link(url, start)})" if url else tc(start)


def _line(it, title_keys):
    s = it.get("start", it.get("start_sec", 0)) or 0
    e = it.get("end", it.get("end_sec"))
    title = next((str(it[k]) for k in title_keys if it.get(k)), "")
    span = f"{_link(s)} ~ {tc(e)}" if e is not None else _link(s)
    return f"- {span} · **{title}**" if title else f"- {span}"


def _extra_table(items, skip):
    rows = [{k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in it.items() if k not in skip}
            for it in items]
    if rows and rows[0]:
        st.dataframe(rows, width="stretch", hide_index=True)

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

with tab_chap:
    import archive_intel
    chapters = _items(archive_intel.detect_chapters(con, vid), "chapters", "items")
    turns = _items(archive_intel.detect_speaker_turns(con, vid), "turns", "speaker_turns", "items")
    st.caption("출처: 저장된 자막·음성·장면 색인에서 결정론 규칙으로 계산한 값입니다(LLM 생성 아님). "
               "화자 전환은 음향 특징 변화로 구분한 것이라 실제 인물 이름을 뜻하지 않습니다.")
    st.subheader(f"방송 챕터 ({len(chapters)})")
    if not chapters:
        st.info("자동으로 나눌 챕터가 없습니다.")
    for c in chapters:
        st.markdown(_line(c, ("title_hint", "title", "label", "summary", "text")))
    if chapters:
        with st.expander("챕터 세부 값"):
            _extra_table(chapters, {"start", "end"})
    st.subheader(f"음향 화자 전환 ({len(turns)})")
    if not turns:
        st.info("검출된 화자 전환이 없습니다.")
    for t in turns[:300]:
        st.markdown(_line(t, ("speaker", "label", "speaker_id")))
    if turns:
        with st.expander("화자 전환 세부 값"):
            _extra_table(turns[:300], {"start", "end"})

with tab_cross:
    import archive_intel
    cross = archive_intel.analyze_cross_modal(con, vid) or {}
    st.caption("출처: 화면 글자(OCR)와 음성·자막 구간을 시간대별로 대조해 계산했습니다. 원본 세그먼트는 수정하지 않습니다.")
    cats = cross.get("ocr_categories") or cross.get("categories") or cross.get("category_breakdown") or {}
    st.subheader("화면 글자 분류")
    if isinstance(cats, dict) and cats:
        st.dataframe([{"분류": k, "건수": v if isinstance(v, (int, float, str)) else len(v)} for k, v in cats.items()],
                     width="stretch", hide_index=True)
    elif isinstance(cats, list) and cats:
        st.dataframe(cats, width="stretch", hide_index=True)
    else:
        st.info("분류할 화면 글자가 없습니다.")
    facts = _items(cross, "ocr_only_facts")
    st.subheader(f"화면에만 뜬 정보 (발화 미언급) ({len(facts)})")
    if not facts:
        st.info("화면에만 나온 정보가 없습니다.")
    for f in facts[:200]:
        st.markdown(_line(f, ("ocr_text", "text", "fact", "value", "label")))
    peaks = _items(cross, "highlight_peaks")
    st.subheader(f"멀티모달 하이라이트 구간 ({len(peaks)})")
    if not peaks:
        st.info("검출된 하이라이트 구간이 없습니다.")
    for p in peaks[:100]:
        sc_v = p.get("score")
        st.markdown(_line(p, ("headline", "label", "reason", "text", "title")) + (f" · 점수 {sc_v:.2f}" if isinstance(sc_v, (int, float)) else ""))
