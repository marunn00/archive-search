"""DB 연결·모델 예열·세션 상태·아카이브 현황 조회(모든 화면 공용)."""
import streamlit as st

import entities
import index
import workspace_agent
from common import connect


@st.cache_resource(show_spinner="아카이브 DB 연결 중…")
def get_con():
    con = connect()
    entities.seed_aliases(con)
    n_seg = con.execute("SELECT COUNT(*) FROM segment").fetchone()[0]
    n_sent = con.execute("SELECT COUNT(*) FROM sentence").fetchone()[0]
    if n_seg > 0 and n_sent == 0:
        entities.rebuild_derived(con)
    workspace_agent.ensure_default_frozen_base(con)
    return con


@st.cache_resource(show_spinner="검색 모델 준비 중(처음 한 번만)…")
def warm_models():
    index.kiwi()
    index.embedder()
    return True


def init_session():
    defaults = (
        ("basket", {}),
        ("query_input", ""),
        ("similar_res", None),
        ("scope", []),
        ("show_evidence_detail", True),
        ("agent_goal_input", ""),
        ("agent_memory_ids", []),
        ("agent_last_result", None),
        ("logged_keys", {}),
    )
    for key, default in defaults:
        st.session_state.setdefault(key, default)


def scope():
    """사이드바에서 고른 검색 영상 범위(비우면 전체 → None)."""
    return st.session_state.get("scope") or None


def media_rows(con):
    return con.execute(
        "SELECT m.video_id, m.title, m.url, m.path, m.duration, m.text_source, m.license, m.status, "
        "(SELECT COUNT(*) FROM sentence s WHERE s.video_id=m.video_id AND s.track IN ('sub','asr')) n_sent, "
        "(SELECT COUNT(*) FROM segment g WHERE g.video_id=m.video_id AND g.track='ocr') n_ocr, "
        "(SELECT COUNT(*) FROM keyframe k WHERE k.video_id=m.video_id) n_kf, "
        "(SELECT COUNT(*) FROM shot h WHERE h.video_id=m.video_id) n_shot, "
        "(SELECT COUNT(*) FROM audio_track a WHERE a.video_id=m.video_id) has_aud, "
        "(SELECT COUNT(*) FROM audio_emb e WHERE e.video_id=m.video_id) n_aemb, "
        "(SELECT COUNT(*) FROM sound_event v WHERE v.video_id=m.video_id AND v.label != '말소리') n_sev "
        "FROM media m ORDER BY m.created_at"
    ).fetchall()


def title_of(rows, video_id, n=38):
    return next((r["title"][:n] for r in rows if r["video_id"] == video_id), video_id)
