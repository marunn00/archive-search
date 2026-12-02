"""자료 보관함: 이미지·음원·영상·텍스트를 저장하면 포맷별 임베딩·자동 태그 생성 → 보관함 검색·방송 위치 찾기."""
from pathlib import Path

import streamlit as st

import assets
from common import tc
from ui.components import render_results, status_banner
from ui.state import get_con, scope

con = get_con()
st.title("자료 보관함")
st.caption("참고 사진·효과음·BGM·인터뷰 녹음·메모를 올려 두면 이미지는 장면 벡터·속성·화면 글자, 소리는 소리 벡터·소리 이벤트, "
           "텍스트는 문장 벡터로 저장합니다. 방송 색인과 같은 모델 공간이라 서로 비교할 수 있습니다.")

with st.expander("자료 올리기", expanded=not con.execute("SELECT COUNT(*) FROM asset").fetchone()[0]):
    files = st.file_uploader("파일(여러 개 가능)", type=assets.ALL_EXTS, accept_multiple_files=True, key="lib_upload")
    note = st.text_input("메모(선택)", key="lib_note", placeholder="예: 국회 본회의장 외경 참고 / 뉴스 오프닝 시그널")
    if files and st.button(f"{len(files)}개 저장", type="primary"):
        for f in files:
            with st.status(f"{f.name} 저장 중…", expanded=False) as s:
                try:
                    a = assets.add_asset(con, f.getvalue(), f.name, note=note or None, log=s.write)
                    s.update(label=f"{f.name} — {'이미 있는 자료' if a['duplicate'] else '저장 완료'}", state="complete")
                except Exception as e:
                    s.update(label=f"{f.name} — 실패", state="error")
                    st.error(str(e)[:300])

q = st.text_input("보관함에서 찾기(한 문장)", key="lib_q", placeholder="예: 정신 응급 병상 / 박수 소리 / 그래프 화면")
kind = st.segmented_control("종류", ["전체"] + list(assets.KIND_LABEL.values()), default="전체", key="lib_kind")
kind_key = next((k for k, v in assets.KIND_LABEL.items() if v == kind), None)

items = assets.search_assets_by_text(con, q.strip(), top_k=30) if q.strip() else assets.list_assets(con, kind_key)
if kind_key:
    items = [a for a in items if a["kind"] == kind_key]
if not items:
    st.info("조건에 맞는 자료가 없습니다." if q.strip() else "아직 저장한 자료가 없습니다. 위에서 올려 보세요.")
    st.stop()


def show_asset(col, a):
    with col.container(border=True):
        if a["kind"] == "image":
            st.image(a["path"], width="stretch")
        elif a["kind"] == "video":
            if a["meta"].get("thumb"):
                st.image(a["meta"]["thumb"], width="stretch")
            st.video(a["path"])
        elif a["kind"] == "audio":
            st.audio(a["path"])
        else:
            st.caption(a["meta"].get("preview", "")[:160])
        st.markdown(f"**{a['title']}** · {assets.KIND_LABEL[a['kind']]}")
        info = []
        if a.get("duration"):
            info.append(f"{a['duration']:.1f}초")
        if a.get("width"):
            info.append(f"{a['width']}×{a['height']}")
        info.append(" · ".join(f"{k} {v}" for k, v in a["spaces"].items()))
        st.caption(" · ".join(x for x in info if x))
        if a["tags"]:
            st.caption("태그: " + ", ".join(f"{t['label']} {t['score']:.2f}" if t["score"] is not None else t["label"] for t in a["tags"][:5]))
        if a.get("why"):
            st.caption(f"찾은 이유: {a['why']}")
        if a.get("note"):
            st.caption(f"메모: {a['note']}")
        b1, b2, b3 = st.columns(3)
        if b1.button("비슷한 자료", key=f"lib_sim_{a['asset_id']}", width="stretch"):
            st.session_state["lib_focus"] = ("similar", a["asset_id"])
        if b2.button("방송에서 찾기", key=f"lib_find_{a['asset_id']}", width="stretch"):
            st.session_state["lib_focus"] = ("find", a["asset_id"])
        if b3.button("삭제", key=f"lib_del_{a['asset_id']}", width="stretch"):
            assets.delete_asset(con, a["asset_id"])
            st.session_state.pop("lib_focus", None)
            st.rerun()


for i in range(0, len(items), 3):
    cols = st.columns(3)
    for col, a in zip(cols, items[i:i + 3]):
        show_asset(col, a)

focus = st.session_state.get("lib_focus")
if focus and con.execute("SELECT COUNT(*) FROM asset WHERE asset_id=?", (focus[1],)).fetchone()[0]:
    action, aid = focus
    a = assets.get_asset(con, aid)
    st.divider()
    if action == "similar":
        st.subheader(f"'{a['title']}'와 비슷한 보관 자료")
        sims = assets.similar_assets(con, aid)
        if not sims:
            st.info("비교할 다른 자료가 없습니다.")
        for h in sims:
            st.markdown(f"- **{h['title']}** ({assets.KIND_LABEL[h['kind']]}) · {h['why']}" + (" · 강한 일치" if h["strong"] else ""))
    else:
        st.subheader(f"'{a['title']}'가 방송 아카이브에 나오는 곳")
        with st.spinner("방송 색인에서 찾는 중…"):
            found = assets.find_in_archive(con, aid, top_k=5, video_ids=scope())
        titles = {"image": "같은·비슷한 장면", "exact_audio": "같은 녹음 위치", "similar_sound": "비슷한 소리", "text": "말·자막·화면 글자"}
        for key, res in found.items():
            st.markdown(f"**{titles[key]}**")
            status_banner(res)
            if key == "exact_audio" and len(res.get("occurrences") or []) > 1:
                st.caption("반복 출현: " + " · ".join(tc(o["start"]) for o in res["occurrences"]))
            render_results(con, res, f"lib_{key}_{aid}", show_frame=key == "image")
