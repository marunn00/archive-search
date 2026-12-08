"""통합 검색: 한 문장 → 질의 유형 분석 → 색인별 검색 → 융합(Router·Planner 구조)."""
import streamlit as st

import decision_layers
import model_hub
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
dr = res.get("decision_report")
if dr:
    with st.expander(f"최종 통합·상충 검수 리포트 — {dr['summary_ko']}", expanded=False):
        op = dr.get("opinion") or {}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("지지 / 반증 / 불확실", f"{op.get('belief', 0):.2f} / {op.get('disbelief', 0):.2f} / {op.get('uncertainty', 0):.2f}")
        m2.metric("교차모달 상충(K)", f"{dr.get('conflict_mass', 0.0):.2f}")
        m3.metric("순위 엔트로피(H) / 격차", f"{dr.get('ranking_entropy', 0.0):.2f} / {dr.get('margin_12', 0.0):.2f}")
        m4.metric("구간 정밀화(HDI)", f"{dr.get('boundary_refined_count', 0)}건")
        st.dataframe(
            [{"계층": x["layer"], "판정·처리 요약": x["summary"]} for x in dr.get("layers", [])],
            width="stretch",
            hide_index=True,
        )
        if dr.get("resolutions_applied"):
            st.caption("적용된 중재 규칙: " + " · ".join(dr["resolutions_applied"]))
        top_cf = res["results"][0].get("conflicts", []) if res.get("results") else []
        if top_cf:
            st.dataframe(
                [
                    {"코드": c["code"], "항목": c["title"], "수준": c["severity"], "세부": c["detail"], "조치": c["resolution"]}
                    for c in top_cf
                ],
                width="stretch",
                hide_index=True,
            )
if st.session_state.get("show_evidence_detail", True):
    render_evidence_summary_panel(res, key_prefix="uni", expanded=False)

if res["results"]:
    q_key = query.strip()
    with st.expander("로컬 대치 모델 심층 기능 — 근거 검증 · 정밀 재정렬 · RAG 브리핑", expanded=False):
        st.caption(
            "평소 검색은 저지연 로컬 검색(약 0.06초)으로 바로 보여 주고, 필요할 때만 DGX Spark 대치 로컬 모델"
            "(mDeBERTa-XNLI · bge-reranker-v2-m3 · 타임코드 근거 브리핑)을 실행합니다."
        )
        profiles = list(model_hub.MODEL_PROFILES)
        p1, p2 = st.columns([3, 2])
        profile = p1.selectbox(
            "실행 프로필", profiles, key="uni_profile",
            index=profiles.index("local_balanced") if "local_balanced" in profiles else 0,
            format_func=lambda k: (model_hub.MODEL_PROFILES[k].get("label", k)
                                   if isinstance(model_hub.MODEL_PROFILES[k], dict) else k),
        )
        allow_remote = p2.toggle("원격 호출 허용", key="uni_remote",
                                 help="끄면 어떤 프로필이든 로컬 대치 모델로만 실행합니다. 켜면 설정된 Spark·상용 API를 사용합니다.")
        pslots = model_hub.get_model_matrix(profile)["slots"]
        st.dataframe(
            [{"기능": s["title"], "목표 특화 모델": s["spark_model"], "현재 로컬 대치": s["local_substitute"],
              "모드": s["runtime_mode"]} for s in pslots],
            width="stretch", hide_index=True, height=180,
        )
        st.caption(f"선택 프로필 `{profile}` · 원격 호출 {'허용' if allow_remote else '차단(로컬 대치)'}")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("NLI 근거 검증", key="uni_nli_btn", width="stretch"):
            with st.spinner("NLI로 상위 5건 근거 일치도를 검증 중…"):
                st.session_state["uni_nli"] = (q_key, model_hub.verify_results_nli(
                    q_key, res["results"], top_n=5, allow_remote=allow_remote, profile=profile))
        if b2.button("정밀 재정렬", key="uni_rerank_btn", width="stretch"):
            with st.spinner("교차 인코더로 상위 10건을 재정렬 중…"):
                st.session_state["uni_rerank"] = (q_key, model_hub.rerank_results_local(
                    q_key, res["results"], top_n=10, allow_remote=allow_remote, profile=profile))
        if b3.button("RAG 근거 브리핑", key="uni_brief_btn", width="stretch"):
            st.session_state["uni_brief"] = (q_key, model_hub.synthesize_rag_briefing(
                q_key, res["results"], top_n=5, allow_remote=allow_remote, profile=profile))
        if b4.button("L5 심층 최종 판정", key="uni_adj_btn", width="stretch"):
            with st.spinner("Layer 5 폐쇄형 최종 판정 실행 중…"):
                st.session_state["uni_adj"] = (q_key, decision_layers.adjudicate_deep(
                    q_key, res["results"], decision_report=res.get("decision_report"),
                    top_n=5, allow_remote=allow_remote, profile=profile))

        nli_pack = st.session_state.get("uni_nli")
        if nli_pack and nli_pack[0] == q_key:
            nli = nli_pack[1]
            sm = nli["summary"]
            st.caption(
                f"NLI 검증 완료 ({nli['elapsed_ms']}ms · 로컬 대치 `{nli['model']}` → Spark 대상 `{nli['target_spark_model']}`) · "
                f"일치 {sm['supported']} / 부분 {sm['partial']} / 약함·상충 {sm['weak_or_conflict']}"
            )
            st.dataframe(
                [
                    {
                        "순위": x["rank"],
                        "구간": x["timecode"],
                        "판정": x["verdict"],
                        "일치": x["entailment"],
                        "상충": x["contradiction"],
                        "대표 문장": x["headline_sentence"][:55],
                    }
                    for x in nli["items"]
                ],
                width="stretch",
                hide_index=True,
            )

        rr_pack = st.session_state.get("uni_rerank")
        if rr_pack and rr_pack[0] == q_key:
            rr = rr_pack[1]
            st.caption(
                f"정밀 재정렬 완료 ({rr['elapsed_ms']}ms · 로컬 대치 `{rr['model']}` → Spark 대상 `{rr['target_spark_model']}`)"
            )
            st.dataframe(
                [
                    {
                        "새 순위": idx,
                        "기존": x.get("orig_rank", idx),
                        "재정렬 점수": x.get("rerank_score", "-"),
                        "구간": f"{tc(x['start'])}~{tc(x['end'])}",
                        "대표 문장": (x.get("headline_sentence") or "")[:55],
                    }
                    for idx, x in enumerate(rr["results"][:10], 1)
                ],
                width="stretch",
                hide_index=True,
            )

        br_pack = st.session_state.get("uni_brief")
        if br_pack and br_pack[0] == q_key:
            br = br_pack[1]
            st.caption(
                f"브리핑 모드: `{br['provider_mode']}` (Spark 대상 `{br['target_spark_model']}` · {br['elapsed_ms']}ms)"
            )
            st.markdown(br["briefing_md"])

        adj_pack = st.session_state.get("uni_adj")
        if adj_pack and adj_pack[0] == q_key:
            adj = adj_pack[1]
            st.caption(
                f"Layer 5 판정: **{adj['verdict_ko']}** ({adj['elapsed_ms']}ms · "
                f"supported {adj['counts']['supported']} / conflicted {adj['counts']['conflicted']} / "
                f"insufficient {adj['counts']['insufficient']} · 인젝션 중화 {adj['sanitized_count']}건)"
            )
            st.dataframe(
                [
                    {"순위": x["rank"], "구간": x["timecode"], "폐쇄형 판정": x["schema_label"],
                     "일치": x["entailment"], "상충": x["contradiction"],
                     "결합 지지": x.get("fused_belief", "-"), "결합 상충K": x.get("nli_conflict_k", "-"),
                     "감지 코드": ",".join(x["conflicts"]) or "-",
                     "대표 문장": x["headline_sentence"]}
                    for x in adj["items"]
                ],
                width="stretch",
                hide_index=True,
            )

render_results(con, res, "uni")
