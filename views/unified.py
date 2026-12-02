"""통합 검색: 한 문장 → 질의 유형 분석 → 색인별 검색 → 융합(Router·Planner 구조)."""
import streamlit as st

import router
import workspace_agent
from common import tc
from ui.components import (
    ROUTE_LABEL,
    example_buttons,
    record_search_once,
    render_evidence_summary_panel,
    render_results,
    render_work_action_bar,
    status_banner,
)
from ui.state import get_con, scope, warm_models

KIND_LABEL = {"text": "말·자막 질의", "sound": "소리 요청", "scene": "장면 요청", "scene_text": "장면 묘사",
              "multi": "복합 질의", "screen_text": "화면 글자 질의", "help": "도움말"}
EXAMPLES = ["주식 시장이 크게 떨어졌다", "박수 소리 나오는 장면", "음악 나오는 회의 장면", "국회 장면에서 예산 이야기",
            "하단 자막에 뜬 젠슨 황", "도표 화면"]

con = get_con()
st.title("통합 검색")
st.caption("한 문장으로 말·자막·화면 글자·소리·장면을 함께 찾습니다. 질문을 먼저 분석해 맞는 색인으로 나눠 보내고, "
           "같은 구간을 여러 감각이 함께 뒷받침하면 더 위로 올립니다.")

if con.execute("SELECT COUNT(*) FROM media").fetchone()[0] == 0:
    st.warning(
        "아직 색인된 영상이 없습니다. 왼쪽 **영상 수집·색인**에서 유튜브·KTV 링크를 넣거나, "
        "**RAG·색인 저장소**에서 `.ragpack.zip` 묶음을 불러오면 바로 검색할 수 있습니다."
    )

recent_hist = workspace_agent.list_work_history(con, limit=6)
if recent_hist:
    with st.expander(f"이전 작업 기록 · 기억에서 바로 이어하기 ({len(recent_hist)}건)", expanded=False):
        for h in recent_hist[:5]:
            hc1, hc2, hc3 = st.columns([3.4, 1.1, 1.3])
            mark = "⭐ " if h["pinned"] else ""
            hc1.caption(f"{mark}**#{h['hist_id']} {h['title'][:36]}** · {workspace_agent.KIND_LABEL.get(h['kind'], h['kind'])} · {h['result_count']}건")
            if h.get("query") and hc2.button("다시 검색", key=f"uni_re_{h['hist_id']}", width="stretch"):
                st.session_state["uq"] = h["query"]
                st.rerun()
            if hc3.button("위임 적용", key=f"uni_ag_{h['hist_id']}", width="stretch"):
                mems = list(st.session_state.get("agent_memory_ids") or [])
                if h["hist_id"] not in mems:
                    mems.append(h["hist_id"])
                st.session_state["agent_memory_ids"] = mems
                if h.get("query"):
                    st.session_state["agent_goal_input"] = h["query"]
                st.switch_page("views/agent_workspace.py")

example_buttons(EXAMPLES, "uq", "uni")
c1, c2 = st.columns([5, 1.2])
query = c1.text_input("질문", key="uq", placeholder="예: 박수 소리 나오는 국회 장면 / 하단 자막에 뜬 젠슨 황",
                      label_visibility="collapsed")
top_k = c2.selectbox("결과 수", [5, 10, 20], label_visibility="collapsed", key="uq_k")

if not query.strip():
    st.info("질문을 입력하거나 위 예시를 눌러 보세요. 복합 지시·자율 조정은 왼쪽 '위임 에이전트·프로즌 환경' 화면을 쓰세요.")
    st.stop()

warm_models()
with st.spinner("질문 분석 → 색인별 검색 → 결과 융합 중…"):
    res = router.unified_search(con, query.strip(), top_k=top_k, video_ids=scope())
plan = res["plan"]

if res["status"] == "help":
    st.info(res["message"])
    st.stop()

hist_rec = record_search_once(con, "unified", "unified", query.strip(), query.strip(), res, scope())

with st.expander(f"검색 계획 — {KIND_LABEL.get(plan['kind'], plan['kind'])} · "
                 + " + ".join(f"{ROUTE_LABEL[r]}" for r in plan["routes"]), expanded=False):
    cols = st.columns(max(1, len(plan["routes"])))
    for col, (route, w) in zip(cols, plan["routes"].items()):
        rr = res["route_results"].get(route, {})
        col.metric(ROUTE_LABEL[route], f"{rr.get('n', 0)}건", f"가중치 {w} · {rr.get('status', '-')}", delta_color="off", delta_arrow="off")
    for reason in plan["reasons"]:
        st.markdown(f"- {reason}")
    tp = plan.get("text_plan") or {}
    bits = []
    if tp.get("within_sec"):
        lo, hi = tp["within_sec"]
        bits.append(f"시간 범위 {tc(lo)}~{tc(hi) if hi < 1e8 else '끝'}")
    if tp.get("exclude"):
        bits.append(f"제외어 {', '.join(tp['exclude'])}")
    if tp.get("matched_facets"):
        bits.append("7축 " + ", ".join(f"{f}:{m[0]['canonical']}" for f, m in tp["matched_facets"].items() if m))
    if bits:
        st.caption("사전 조건: " + " · ".join(bits))
    if plan.get("exclude_sound"):
        st.caption(f"제외한 소리({', '.join(plan['exclude_sound'])})와 겹쳐 뺀 후보: {plan.get('excluded_by_sound', 0)}건")
    if plan.get("require_all"):
        st.caption("소리와 장면 조건을 둘 다 요구한 질문이라 두 조건이 함께 맞는 구간을 우선합니다.")

status_banner(res, {
    "ok": "질문 조건에 맞는 구간을 찾았습니다.",
    "needs_review": "일부 조건만 맞는 후보입니다. 원본을 확인하세요.",
    "no_match": "조건에 맞는 구간을 찾지 못했습니다.",
})
render_work_action_bar(con, hist_rec, query=query.strip(), key_prefix="uni")
if st.session_state.get("show_evidence_detail", True):
    render_evidence_summary_panel(res, key_prefix="uni", expanded=False)
render_results(con, res, "uni")
