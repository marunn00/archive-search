"""사이드바: 검색 영상 범위 · 프로즌 베이스 상태 · 근거 표시 설정 · 아카이브 현황."""
import streamlit as st

import workspace_agent
from ui.state import media_rows, title_of


def render_sidebar(con):
    rows = media_rows(con)
    active_base = workspace_agent.get_active_frozen_base(con)
    n_pinned = con.execute("SELECT COUNT(*) FROM work_history WHERE pinned=1").fetchone()[0]
    n_hist = con.execute("SELECT COUNT(*) FROM work_history").fetchone()[0]
    with st.sidebar:
        st.divider()
        total_h = sum((m["duration"] or 0) for m in rows) / 3600
        st.caption(
            f"아카이브 {len(rows)}편 · 총 {total_h:.1f}시간 · 바구니 {len(st.session_state['basket'])}건 · "
            f"기억함 {n_pinned}건 (기록 {n_hist}건)"
        )
        if active_base:
            fp_hash = active_base["fingerprint"].get("short_hash", "-")
            st.caption(f"🔒 고정 베이스: **{active_base['name']}** (`{fp_hash}`)")
        st.toggle(
            "근거·세부 정보 따로 보기",
            key="show_evidence_detail",
            help="켜면 각 검색 결과 카드와 상단 영역에 점수 분해·원본 출처·근거 상세를 분리해 표시합니다.",
        )
        st.multiselect(
            "검색 영상 범위 (비우면 전체)",
            [m["video_id"] for m in rows],
            format_func=lambda v: title_of(rows, v),
            key="scope",
            placeholder="전체 영상",
        )
        with st.expander("영상별 색인 현황"):
            for m in rows:
                st.caption(
                    f"**{m['title'][:30]}** — {(m['duration'] or 0) / 60:.0f}분 · 문장 {m['n_sent']} · 화면 글자 {m['n_ocr']} · "
                    f"키프레임 {m['n_kf']} · 컷 {m['n_shot']} · 소리 이벤트 {m['n_sev']}"
                    + ("" if m["has_aud"] else " · 음원 색인 없음")
                )
    return rows
