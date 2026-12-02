"""작업 기록·기억: 이전 작업 전체 기록 조회 · 별도 기억함(Pin) 관리 · 통합 위임 작업으로 적용 · 근거·세부 정보 열람."""
import json

import streamlit as st

import workspace_agent
from common import tc
from ui.components import ROUTE_LABEL, TRACK_LABEL
from ui.state import get_con

con = get_con()
st.title("작업 기록 · 기억")
st.caption(
    "이전에 수행한 검색과 위임 작업을 자동 기록하고, 중요한 작업은 별도 기억함에 고정해 두었다가 "
    "통합 위임 작업에 바로 적용할 수 있습니다."
)


def _send_to_agent(hist_ids, goal_text=""):
    mems = list(st.session_state.get("agent_memory_ids") or [])
    for hid in hist_ids:
        if hid not in mems:
            mems.append(hid)
    st.session_state["agent_memory_ids"] = mems
    if goal_text:
        st.session_state["agent_goal_input"] = goal_text
    st.switch_page("views/agent_workspace.py")


def _open_original_page(rec):
    kind = rec["kind"]
    q = rec.get("query") or ""
    if kind == "unified":
        st.session_state["uq"] = q
        st.switch_page("views/unified.py")
    elif kind == "text":
        st.session_state["query_input"] = q
        st.switch_page("views/text_search.py")
    elif kind == "agent":
        st.session_state["agent_goal_input"] = q
        st.switch_page("views/agent_workspace.py")
    elif kind in ("image", "scene"):
        st.switch_page("views/image_search.py")
    else:
        st.switch_page("views/sound_page.py")


def _render_history_card(rec, prefix):
    kind_lbl = workspace_agent.KIND_LABEL.get(rec["kind"], rec["kind"])
    status_badge = {"ok": "근거 충족", "needs_review": "확인 필요", "no_match": "결과 없음"}.get(rec["status"], rec["status"] or "-")
    with st.container(border=True):
        h1, h2 = st.columns([3.5, 1.5])
        pin_mark = "⭐ " if rec["pinned"] else ""
        h1.markdown(f"**{pin_mark}#{rec['hist_id']} {rec['title']}**  `{kind_lbl}`  `{status_badge}`")
        h2.caption(f"{rec['updated_at']} · {rec['result_count']}건 · {rec['elapsed_ms']:.0f}ms")

        if rec.get("query"):
            st.caption(f"질의·지시: `{rec['query']}`")
        if rec.get("note"):
            st.caption(f"메모: {rec['note']}")

        top_items = (rec.get("summary") or {}).get("top_items") or []
        if top_items:
            for item in top_items[:3]:
                st.markdown(
                    f"- `{tc(item['start'])}~{tc(item['end'])}` **{item.get('title', item['video_id'])[:26]}** "
                    f"(점수 {item.get('score', 0):.2f}) — {item.get('headline_sentence', '')[:90]}"
                )

        # 근거 및 세부 정보 따로 보기
        ev_rows = rec.get("evidence") or []
        with st.expander(f"근거 및 세부 정보 따로 보기 (근거 {len(ev_rows)}건)", expanded=False):
            t1, t2 = st.tabs(["결과별 근거·점수", "실행 계획·원본 JSON"])
            with t1:
                if ev_rows:
                    st.dataframe(
                        [
                            {
                                "순위": e.get("rank"),
                                "판정": e.get("verdict", "-"),
                                "영상": str(e.get("title", ""))[:24],
                                "구간": e.get("tc_range", "-"),
                                "점수": e.get("score", 0),
                                "경로": ", ".join(f"{ROUTE_LABEL.get(k, k)}#{v}" for k, v in (e.get("routes") or {}).items())
                                       or ", ".join(TRACK_LABEL.get(c, c) for c in (e.get("channels") or [])),
                                "출처": e.get("provenance", "-"),
                                "대표 문장": str(e.get("headline_sentence", ""))[:48],
                            }
                            for e in ev_rows
                        ],
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("저장된 근거 항목이 없습니다.")
            with t2:
                st.json({"plan": rec.get("plan") or {}, "scope": rec.get("scope") or [], "base_id": rec.get("base_id")})

        # 메모 수정 + 액션 버튼
        a1, a2, a3, a4 = st.columns([1.4, 1.5, 1.2, 0.9])
        if a1.button("기억 해제" if rec["pinned"] else "기억함에 고정", key=f"{prefix}_pin_{rec['hist_id']}", width="stretch"):
            workspace_agent.toggle_pin_work(con, rec["hist_id"])
            st.rerun()
        if a2.button("위임 에이전트에 적용", key=f"{prefix}_ag_{rec['hist_id']}", width="stretch"):
            if not rec["pinned"]:
                workspace_agent.toggle_pin_work(con, rec["hist_id"], pinned=True)
            _send_to_agent([rec["hist_id"]], goal_text=rec.get("query") or "")
        if a3.button("원래 화면 열기", key=f"{prefix}_re_{rec['hist_id']}", width="stretch"):
            _open_original_page(rec)
        if a4.button("삭제", key=f"{prefix}_del_{rec['hist_id']}", width="stretch"):
            workspace_agent.delete_work_history(con, rec["hist_id"])
            st.rerun()

        with st.expander("메모 편집"):
            m_in = st.text_input("기억 메모", value=rec.get("note") or "", key=f"{prefix}_note_{rec['hist_id']}")
            if st.button("메모 저장", key=f"{prefix}_snote_{rec['hist_id']}"):
                workspace_agent.toggle_pin_work(con, rec["hist_id"], pinned=rec["pinned"], note=m_in)
                st.toast("메모를 저장했습니다.")
                st.rerun()


tab_mem, tab_all, tab_runs = st.tabs([
    "기억함 (별도 기억)",
    "전체 작업 기록",
    "위임 실행 이력",
])

# ==================== Tab 1: 기억함 ====================
with tab_mem:
    pinned = workspace_agent.list_work_history(con, pinned_only=True, limit=60)
    if not pinned:
        st.info(
            "고정된 작업 기억이 아직 없습니다. 검색 화면에서 **이 작업 기억함에 고정**을 누르거나 "
            "'전체 작업 기록' 탭에서 중요한 작업을 고정해 두세요."
        )
    else:
        st.caption(f"별도 기억함에 저장된 작업 {len(pinned)}건 — 여러 기억을 묶어 한 번에 통합 위임 작업으로 넘길 수 있습니다.")
        b1, b2 = st.columns([3.2, 1.6])
        multi_pick = b1.multiselect(
            "묶어서 통합 작업에 적용할 기억 선택",
            [p["hist_id"] for p in pinned],
            format_func=lambda hid: next((f"#{p['hist_id']} {p['title'][:34]} ({p['result_count']}건)" for p in pinned if p["hist_id"] == hid), str(hid)),
            key="wh_multi_mem",
        )
        if b2.button("선택 기억으로 위임 작업 시작", type="primary", width="stretch", disabled=not multi_pick, key="wh_start_multi"):
            combined_goal = " + ".join(
                p["query"] for p in pinned if p["hist_id"] in multi_pick and p.get("query")
            )
            _send_to_agent(multi_pick, goal_text=combined_goal)

        for rec in pinned:
            _render_history_card(rec, "mem")

# ==================== Tab 2: 전체 작업 기록 ====================
with tab_all:
    f1, f2 = st.columns([1.4, 2.6])
    kind_filter = f1.selectbox(
        "작업 유형",
        ["all", *workspace_agent.KIND_LABEL.keys()],
        format_func=lambda k: "전체 유형" if k == "all" else workspace_agent.KIND_LABEL[k],
        key="wh_kind_filter",
    )
    kw = f2.text_input("기록 검색 (제목·질문·메모)", placeholder="예: 박수, 예산, KTV", key="wh_kw")

    records = workspace_agent.list_work_history(con, kind=kind_filter, search_text=kw, limit=60)
    if not records:
        st.info("조건에 맞는 작업 기록이 없습니다. 검색 화면이나 위임 에이전트를 실행하면 자동으로 쌓입니다.")
    else:
        st.dataframe(
            [
                {
                    "번호": r["hist_id"],
                    "기억": "⭐" if r["pinned"] else "",
                    "유형": workspace_agent.KIND_LABEL.get(r["kind"], r["kind"]),
                    "제목": r["title"][:34],
                    "판정": r["status"],
                    "건수": r["result_count"],
                    "소요(ms)": r["elapsed_ms"],
                    "시각": r["updated_at"],
                }
                for r in records
            ],
            width="stretch",
            hide_index=True,
        )
        for rec in records[:20]:
            _render_history_card(rec, "all")

# ==================== Tab 3: 위임 실행 이력 ====================
with tab_runs:
    runs = workspace_agent.list_agent_runs(con, limit=30)
    if not runs:
        st.info("위임 에이전트 실행 이력이 아직 없습니다. '위임 에이전트·프로즌 환경' 화면에서 실행해 보세요.")
    else:
        st.dataframe(
            [
                {
                    "실행#": r["agent_run_id"],
                    "지시": r["goal"][:36],
                    "방식": workspace_agent.MODE_LABEL.get(r["mode"], r["mode"]),
                    "프로즌 베이스": (r.get("base_name") or f"#{r['base_id']}")[:18],
                    "판정": r["status"],
                    "라운드": len(r["rounds"]),
                    "조정 항목": sum(1 for d in r["config_diff"] if d["changed"]),
                    "기억 연계": len(r["applied_memory_ids"]),
                    "적용": "완료" if r["applied_to_workspace"] else "-",
                    "시각": r["created_at"],
                }
                for r in runs
            ],
            width="stretch",
            hide_index=True,
        )
        for r in runs[:8]:
            with st.expander(f"실행 #{r['agent_run_id']} · {r['goal'][:48]} ({r['status']})"):
                st.caption(
                    f"프로즌 베이스: **{r.get('base_name') or r['base_id']}** · "
                    f"환경 상태: {r['drift'].get('status_text', '-')} · 소요 {r['elapsed_ms']}ms"
                )
                changed = [d for d in r["config_diff"] if d["changed"]]
                if changed:
                    st.markdown("**자율 조정된 설정:**")
                    for d in changed:
                        st.markdown(f"- {d['label']}: `{d['base']}` → `{d['final']}`")
                else:
                    st.caption("고정 베이스 설정 그대로 유지되었습니다.")
                if r.get("results_evidence"):
                    st.caption(f"검출 근거 {len(r['results_evidence'])}건 — 1위: {r['results_evidence'][0].get('headline_sentence', '')[:90]}")
                st.download_button(
                    "이 실행 근거 JSON 받기",
                    json.dumps(r, ensure_ascii=False, indent=2),
                    file_name=f"agent_run_{r['agent_run_id']}.json",
                    mime="application/json",
                    key=f"wh_dl_run_{r['agent_run_id']}",
                )
