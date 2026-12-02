"""위임 에이전트·프로즌 환경: 고정 베이스 잠금 + 자율 조정 실행 + 이전 작업 기억 통합 + 근거·세부 정보 분리 리포트 + 사용 도움말."""
import json

import streamlit as st

import router
import workspace_agent
from common import tc
from ui.components import ROUTE_LABEL, example_buttons, render_results, status_banner
from ui.state import get_con, media_rows, scope, title_of, warm_models

AGENT_EXAMPLES = [
    "박수 소리 나오는 장면 + 국회 예산안 이야기",
    "음악 나오는 회의 장면",
    "도표 화면 그리고 주식 시장 폭락",
    "음악 없이 말만 나오는 부분",
    "하단 자막에 뜬 젠슨 황",
]

con = get_con()
rows = media_rows(con)
bases = workspace_agent.list_frozen_bases(con)
active_base = workspace_agent.get_active_frozen_base(con)
drift = workspace_agent.check_base_drift(con, active_base)

st.title("위임 에이전트 · 프로즌 환경")
st.caption(
    "검증된 고정 베이스(프로즌 환경) 위에서 말·소리·장면·이전 작업 기억을 하위 탐색기에 위임하고, "
    "결과가 부족할 때만 안전 범위 안에서 자율 조정을 수행합니다."
)

# 상단 고정 베이스 요약 바
b1, b2, b3, b4 = st.columns(4)
b1.metric("활성 프로즌 베이스", active_base["name"][:18], f"지문 {active_base['fingerprint'].get('short_hash', '-')}", delta_color="off", delta_arrow="off")
b2.metric("환경 무결성", "고정 일치" if drift["matched"] else "변동 감지", "원본 읽기 전용 잠금", delta_color="off", delta_arrow="off")
b3.metric("자율 조정 허용", "켜짐" if active_base["config"]["allow_autonomous_tuning"] else "잠금",
          f"최대 {active_base['config']['max_tune_rounds']}회", delta_color="off", delta_arrow="off")
n_pinned = con.execute("SELECT COUNT(*) FROM work_history WHERE pinned=1").fetchone()[0]
b4.metric("연계 가능 기억", f"{n_pinned}건", f"전체 기록 {con.execute('SELECT COUNT(*) FROM work_history').fetchone()[0]}건", delta_color="off", delta_arrow="off")

tab_run, tab_evidence, tab_frozen, tab_help = st.tabs([
    "통합 작업 위임",
    "근거·세부 정보",
    "프로즌 베이스 설정",
    "사용 도움말",
])

# ==================== Tab 1: 통합 작업 위임 ====================
with tab_run:
    example_buttons(AGENT_EXAMPLES, "agent_goal_input", "ag")

    g_col, m_col = st.columns([3.4, 1.8])
    goal = g_col.text_input(
        "통합 작업 지시",
        key="agent_goal_input",
        placeholder="예: 박수 소리 나오는 장면 + 국회 예산안 이야기 (복합 조건은 +, /, 그리고 로 연결)",
    )
    mode = m_col.selectbox(
        "구동 방식",
        list(workspace_agent.MODE_LABEL.keys()),
        format_func=lambda k: workspace_agent.MODE_LABEL[k],
        key="agent_mode_sel",
    )

    # 이전 작업 기록·기억 선택(통합 작업에 적용)
    all_hist = workspace_agent.list_work_history(con, limit=40)
    hist_map = {h["hist_id"]: h for h in all_hist}
    valid_pre = [hid for hid in (st.session_state.get("agent_memory_ids") or []) if hid in hist_map]
    st.session_state["agent_memory_ids"] = valid_pre

    o1, o2, o3 = st.columns([3.2, 1.0, 1.0])
    picked_memories = o1.multiselect(
        "통합 작업에 적용할 이전 작업 기록·기억 (선택)",
        options=list(hist_map.keys()),
        format_func=lambda hid: (
            ("⭐ " if hist_map[hid]["pinned"] else "")
            + f"#{hid} [{workspace_agent.KIND_LABEL.get(hist_map[hid]['kind'], hist_map[hid]['kind'])}] "
            + f"{hist_map[hid]['title'][:28]} ({hist_map[hid]['result_count']}건)"
        ),
        key="agent_memory_ids",
        placeholder="선택하면 이전 결과 구간에 연계 가점·병합 적용",
    )
    top_k = o2.selectbox("결과 수", [5, 10, 15, 20], index=1, key="ag_top_k")
    max_rounds = o3.selectbox(
        "최대 조정 회차",
        [0, 1, 2, 3],
        index=min(3, int(active_base["config"]["max_tune_rounds"])),
        key="ag_max_rounds",
        disabled=(mode == "strict_frozen"),
    )

    run_c1, run_c2 = st.columns([2, 3])
    run_clicked = run_c1.button("위임 에이전트 실행", type="primary", width="stretch", key="run_agent_btn")
    if run_c2.button("작업 기록·기억 탭에서 기억 고르기", width="stretch", key="goto_hist_from_ag"):
        st.switch_page("views/work_history.py")

    if run_clicked:
        if not goal.strip():
            st.warning("위임할 작업 지시를 입력하세요.")
        else:
            warm_models()
            with st.spinner("프로즌 베이스 검증 → 하위 탐색기 위임 → 자율 조정 판단 중…"):
                res = workspace_agent.delegate_unified_task(
                    con,
                    goal=goal.strip(),
                    base_id=active_base["base_id"],
                    memory_ids=picked_memories,
                    mode=mode,
                    top_k=top_k,
                    video_ids=scope(),
                    allow_tuning=(mode != "strict_frozen"),
                    max_rounds=max_rounds,
                )
            st.session_state["agent_last_result"] = res

    res = st.session_state.get("agent_last_result")
    if res:
        plan = res.get("plan") or {}
        tuned_tag = f"자율 조정 적용 (총 {plan.get('rounds_count', 1)}라운드)" if plan.get("tuned_applied") else "프로즌 베이스 기준 유지"
        status_banner(
            res,
            {
                "ok": "위임 에이전트가 근거를 갖춘 통합 결과를 찾았습니다.",
                "needs_review": "일부 조건만 맞는 후보입니다. 근거·세부 정보 탭과 원본을 함께 확인하세요.",
                "no_match": "조건에 맞는 구간을 찾지 못했습니다. 자율 조정 내역을 근거 탭에서 확인하세요.",
            },
            extra=f"{tuned_tag} · 베이스 `{res['base']['name']}`",
        )

        # 통합 작업 적용 액션 바
        ap1, ap2, ap3 = st.columns([1.8, 1.5, 1.5])
        if res.get("results") and ap1.button("통합 바구니에 일괄 적용", type="primary", width="stretch", key="apply_basket_ag"):
            for item in res["results"]:
                b_id = f"{item['video_id']}_{item['start']:.1f}"
                st.session_state["basket"][b_id] = dict(item)
            if res.get("agent_run_id"):
                workspace_agent.mark_agent_run_applied(
                    con,
                    res["agent_run_id"],
                    note=f"통합 바구니 {len(res['results'])}건 일괄 적용 완료",
                )
            st.toast(f"{len(res['results'])}건을 통합 바구니에 적용하고 기억함에 고정했습니다.")
            st.rerun()

        if res.get("hist_id") and ap2.button("이 실행 결과 기억함에 고정", width="stretch", key="pin_ag_run"):
            workspace_agent.toggle_pin_work(con, res["hist_id"], pinned=True)
            st.toast("작업 기억함에 고정 저장했습니다.")
            st.rerun()

        ap3.download_button(
            "근거·실행 추적 JSON 받기",
            json.dumps(
                {
                    "goal": res["query"],
                    "base": res["base"],
                    "rounds": res["rounds"],
                    "config_diff": plan.get("config_diff", []),
                    "evidence": res.get("evidence_rows", []),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file_name=f"agent_run_{res.get('agent_run_id', 'latest')}.json",
            mime="application/json",
            width="stretch",
            key="dl_ag_json",
        )

        # 라운드 요약 한눈에 보기
        with st.expander(f"위임·자율 조정 요약 ({len(res['rounds'])}라운드 · 분해 절 {len(plan.get('clauses', []))}개)", expanded=True):
            for rd in res["rounds"]:
                oc = rd["outcome"]
                badge = "채택" if oc.get("kept") else "롤백(기존 유지)"
                st.markdown(
                    f"- **{rd['round_no']}라운드 · {rd['phase']}** (`{badge}` · 판정 `{oc['status']}` · "
                    f"결과 {oc['n_results']}건 · 복합 {oc['multi_hits']}건 · 1위 {oc['top_score']:.2f} · {oc['elapsed_ms']}ms)  \n"
                    f"  판단 근거: {rd['diagnosis']}"
                )
                for adj in rd.get("adjustments") or []:
                    st.caption(f"  ↳ 자율 조정: **{adj['label']}** `{adj['before']}` → `{adj['after']}` ({adj['reason']})")
                if oc.get("guardrail"):
                    st.caption(f"  ↳ 안전 가드: {oc['guardrail']}")

        if plan.get("asset_hits"):
            with st.expander(f"자료 보관함 참고 대조 ({len(plan['asset_hits'])}건)", expanded=False):
                for ah in plan["asset_hits"]:
                    st.markdown(f"- **{ah['title']}** ({ah['kind']}) — {ah['why']}")

        if res.get("results"):
            render_results(con, res, "ag")
    else:
        st.info(
            "위 예시를 누르거나 작업 지시를 입력하고 **위임 에이전트 실행**을 누르세요. "
            "이전 작업 기록·기억을 선택하면 그 구간을 이어받아 통합 작업에 함께 적용합니다."
        )

# ==================== Tab 2: 근거·세부 정보 ====================
with tab_evidence:
    st.subheader("근거 및 세부 정보 분리 보기")
    st.caption("고정 베이스 대비 무엇이 자율 조정됐는지, 각 하위 탐색기가 무엇을 찾았는지, 결과별 점수와 출처 근거를 항목별로 확인합니다.")

    recent_runs = workspace_agent.list_agent_runs(con, limit=25)
    cur_res = st.session_state.get("agent_last_result")

    if not recent_runs and not cur_res:
        st.info("아직 실행한 위임 에이전트 기록이 없습니다. 왼쪽 '통합 작업 위임' 탭에서 먼저 한 번 실행해 보세요.")
    else:
        run_opts = [r["agent_run_id"] for r in recent_runs]
        sel_run_id = st.selectbox(
            "분석할 위임 실행 선택",
            run_opts,
            format_func=lambda rid: next(
                (f"#{r['agent_run_id']} · {r['goal'][:36]} ({r['status']} · {r['created_at']})" for r in recent_runs if r["agent_run_id"] == rid),
                str(rid),
            ),
            key="ev_tab_run_sel",
        )
        run = workspace_agent.get_agent_run(con, sel_run_id)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("실행 번호", f"#{run['agent_run_id']}", workspace_agent.MODE_LABEL.get(run["mode"], run["mode"]), delta_color="off", delta_arrow="off")
        m2.metric("기준 프로즌 베이스", (run.get("base_name") or f"#{run['base_id']}")[:18],
                  run["drift"].get("status_text", "-"), delta_color="off", delta_arrow="off")
        changed_n = sum(1 for d in run["config_diff"] if d["changed"])
        m3.metric("자율 조정 항목", f"{changed_n}개", f"총 {len(run['rounds'])}라운드", delta_color="off", delta_arrow="off")
        m4.metric("통합 적용 여부", "적용 완료" if run["applied_to_workspace"] else "미적용",
                  f"기억 {len(run['applied_memory_ids'])}건 연계", delta_color="off", delta_arrow="off")

        st.markdown("#### 1. 고정 베이스 vs 자율 조정 파라미터 비교")
        diff_table = [
            {
                "설정 항목": d["label"],
                "고정 베이스 기준값": json.dumps(d["base"], ensure_ascii=False),
                "자율 조정 최종값": json.dumps(d["final"], ensure_ascii=False),
                "변경 여부": "조정됨" if d["changed"] else "고정 유지",
            }
            for d in run["config_diff"]
        ]
        st.dataframe(diff_table, width="stretch", hide_index=True)

        st.markdown("#### 2. 하위 탐색기(위임 에이전트) 실행 추적")
        trace_rows = []
        for rd in run["rounds"]:
            for w in rd.get("workers") or []:
                trace_rows.append({
                    "라운드": f"{rd['round_no']} ({rd['phase']})",
                    "하위 탐색기": w["worker"],
                    "절": w["clause_no"],
                    "입력 조건": w["input"],
                    "가중치": w["weight"],
                    "판정": w["status"],
                    "후보 수": w["hits"],
                    "소요(ms)": w["elapsed_ms"],
                })
        if trace_rows:
            st.dataframe(trace_rows, width="stretch", hide_index=True)

        st.markdown("#### 3. 결과별 근거 · 점수 분해 · 원본 출처")
        ev_rows = run.get("results_evidence") or []
        if ev_rows:
            ev_table = [
                {
                    "순위": e["rank"],
                    "판정": e["verdict"],
                    "영상": e["title"][:26],
                    "구간": e["tc_range"],
                    "최종 점수": e["score"],
                    "점수 세부": json.dumps(e.get("score_detail", {}), ensure_ascii=False),
                    "산출 출처": e.get("provenance", "-"),
                    "대표 문장": e.get("headline_sentence", "")[:50],
                }
                for e in ev_rows
            ]
            st.dataframe(ev_table, width="stretch", hide_index=True)

            with st.expander("항목별 원본 근거 문장·이벤트 전체 펼치기", expanded=False):
                for e in ev_rows:
                    st.markdown(f"**{e['rank']}위 · {e['title']} `{e['tc_range']}`** (`{e['verdict']}` · {e.get('provenance', '-')})")
                    for rv in e.get("raw_evidences") or []:
                        st.markdown(f"- `{tc(rv['start'])}~{tc(rv['end'])}` [{rv.get('route') or rv.get('track')}] {rv['text']}")
        else:
            st.caption("이 실행에서는 조건에 맞는 결과가 0건이었습니다.")

# ==================== Tab 3: 프로즌 베이스 설정 ====================
with tab_frozen:
    st.subheader("프로즌 환경 (고정 베이스) 관리")
    st.caption(
        "프로즌 베이스는 검색 기준값과 현재 아카이브 지문(SHA-256)을 불변 스냅샷으로 고정합니다. "
        "원본 테이블(media·segment·asset)은 항상 읽기 전용으로 보호됩니다."
    )

    left_f, right_f = st.columns([1.2, 1.3])
    with left_f:
        st.markdown("#### 저장된 프로즌 베이스 목록")
        for b in bases:
            b_drift = workspace_agent.check_base_drift(con, b)
            with st.container(border=True):
                h_l, h_r = st.columns([3, 1.4])
                active_mark = "🟢 활성" if b["is_active"] else "⚪ 대기"
                h_l.markdown(f"**{b['name']}**  `{active_mark}`  `지문 {b['fingerprint'].get('short_hash', '-')}`")
                if not b["is_active"] and h_r.button("이 베이스 적용", key=f"act_base_{b['base_id']}", width="stretch"):
                    workspace_agent.activate_frozen_base(con, b["base_id"])
                    st.toast(f"'{b['name']}'을 활성 프로즌 베이스로 전환했습니다.")
                    st.rerun()
                if b["description"]:
                    st.caption(b["description"])
                cnt = b["fingerprint"].get("counts") or {}
                cfg = b["config"]
                st.caption(
                    f"고정 시점: 영상 {cnt.get('n_media', 0)}편 · 문장 {cnt.get('n_sent', 0):,} · 키프레임 {cnt.get('n_kf', 0):,} · "
                    f"소리 이벤트 {cnt.get('n_sound_event', 0)} · {b_drift['status_text']}"
                )
                st.caption(
                    f"기준 설정: 병합 {cfg['merge_gap']}초 · RRF K={cfg['rrf_k']} · 복합 가점 {cfg['multi_bonus']} · "
                    f"자율 조정 {'허용(' + str(cfg['max_tune_rounds']) + '회)' if cfg['allow_autonomous_tuning'] else '차단'}"
                )
                if not b_drift["matched"] and b_drift["diffs"]:
                    with st.expander("아카이브 변동 상세 보기"):
                        st.dataframe(b_drift["diffs"], width="stretch", hide_index=True)

    with right_f:
        st.markdown("#### 새 프로즌 베이스 고정(스냅샷 생성)")
        with st.form("create_frozen_form"):
            new_name = st.text_input("베이스 이름", placeholder="예: KTV 포함 시연 고정 베이스 v2")
            new_desc = st.text_input("설명", placeholder="예: 시연용 3편 기준 · 자율 조정 최대 2회 허용")
            lock_scope = st.multiselect(
                "고정할 영상 범위 (비우면 전체)",
                [m["video_id"] for m in rows],
                format_func=lambda v: title_of(rows, v),
            )
            wc1, wc2 = st.columns(2)
            w_text = wc1.slider("말·자막 가중치", 0.2, 2.0, 1.0, 0.1)
            w_sound = wc2.slider("소리 가중치", 0.2, 2.0, 1.0, 0.1)
            wc3, wc4 = st.columns(2)
            w_scene = wc3.slider("장면 속성 가중치", 0.2, 2.0, 1.0, 0.1)
            w_stext = wc4.slider("장면 묘사 가중치", 0.2, 2.0, 0.6, 0.1)

            pc1, pc2, pc3 = st.columns(3)
            mg = pc1.number_input("병합 간격(초)", min_value=1.0, max_value=30.0, value=5.0, step=1.0)
            rk = pc2.number_input("RRF K", min_value=1, max_value=60, value=10, step=1)
            mb = pc3.number_input("복합 가점", min_value=1.0, max_value=3.0, value=1.5, step=0.1)

            allow_auto = st.checkbox("고정 베이스 위 자율 조정 허용", value=True)
            strict_all = st.checkbox("소리+장면 동시 충족 우선(엄격 기준)", value=True)
            m_rounds = st.slider("최대 자율 조정 회차", 0, 5, 3)
            allowed_adj = st.multiselect(
                "허용할 자율 조정 항목",
                list(workspace_agent.ADJUSTMENT_LABEL.keys()),
                default=list(workspace_agent.ADJUSTMENT_LABEL.keys()),
                format_func=lambda k: workspace_agent.ADJUSTMENT_LABEL[k],
            )
            submitted = st.form_submit_button("현재 아카이브 기준으로 프로즌 베이스 고정", type="primary", width="stretch")
            if submitted:
                try:
                    created = workspace_agent.create_frozen_base(
                        con,
                        name=new_name,
                        description=new_desc,
                        config={
                            "scope_video_ids": lock_scope,
                            "route_weights": {"text": w_text, "sound": w_sound, "scene": w_scene, "scene_text": w_stext},
                            "rrf_k": int(rk),
                            "merge_gap": float(mg),
                            "multi_bonus": float(mb),
                            "require_all_strict": strict_all,
                            "allow_autonomous_tuning": allow_auto,
                            "max_tune_rounds": int(m_rounds),
                            "allowed_adjustments": allowed_adj,
                            "read_only_raw": True,
                        },
                        activate=True,
                    )
                    st.success(f"프로즌 베이스 '{created['name']}'을 고정하고 활성화했습니다 (지문 {created['fingerprint']['short_hash']}).")
                    st.rerun()
                except Exception as e:
                    st.error(f"생성 오류: {e}")

# ==================== Tab 4: 사용 도움말 ====================
with tab_help:
    st.subheader("위임 에이전트 · 프로즌 환경 사용 도움말")
    st.markdown(
        """
**1. 프로즌 환경(고정 베이스)이란?**
- 현재 영상 목록, 색인 건수, 검색 기준값을 하나의 잠긴 스냅샷으로 고정해 두는 안전 기준선입니다.
- 원본 자막·음성·영상 데이터는 항상 읽기 전용으로 보호되므로, 에이전트가 어떤 조정을 시도해도 원본이 망가지지 않습니다.
- 영상이 새로 추가되면 상단에 **변동 감지** 표시가 떠서, 새 기준으로 스냅샷을 다시 고정할지 바로 판단할 수 있습니다.

**2. 고정 베이스 위 자율 조정은 어떻게 동작하나요?**
1. **1라운드**는 반드시 잠긴 프로즌 베이스 기준값 그대로 실행합니다.
2. 결과가 충분하면(`근거 충족` 3건 이상) 불필요한 조정을 하지 않고 즉시 끝냅니다.
3. 교차 조건이 0건이거나 후보가 부족할 때만 허용된 항목(병합 간격 완화, 유효 경로 가중치 조정, 장면 묘사 보완, 이전 기억 병합)을 순차 시도합니다.
4. **안전 가드**: 자율 조정 결과가 기존보다 나아지지 않으면 자동으로 버리고 이전 최적(또는 고정 베이스) 결과를 유지합니다.

**3. 이전 작업을 기억하고 통합 작업에 적용하는 3단계**
1. 통합 검색·말·이미지·소리 화면에서 결과가 나오면 **이 작업 기억함에 고정**을 누릅니다.
2. **작업 기록·기억** 탭에서 기억해 둔 작업을 확인하고, 메모를 남기거나 여러 기억을 한 번에 고릅니다.
3. **통합 작업 위임** 탭에서 해당 기억을 붙이고 지시를 실행한 뒤 **통합 바구니에 일괄 적용**을 누르면 편집기 내보내기(EDL·OTIO·SRT·ZIP)까지 한 번에 이어집니다.

**4. 근거 및 세부 정보 따로 보기**
- 왼쪽 사이드바의 **근거·세부 정보 따로 보기** 스위치를 켜면 모든 검색 결과 카드에 **핵심 근거 / 점수·계산 세부 / 원본 출처·메타** 탭이 분리되어 표시됩니다.
- 위임 실행의 전체 파라미터 변경 내역과 하위 탐색기 호출 기록은 **근거·세부 정보** 탭에서 표와 JSON으로 따로 내려받을 수 있습니다.
"""
    )
    st.markdown("#### 자주 쓰는 위임 지시 예시")
    st.dataframe(
        [
            {"목적": "복합 조건 통합 탐색", "입력 예시": "박수 소리 나오는 장면 + 국회 예산안 이야기", "에이전트 동작": "소리 탐색기와 말·장면 탐색기에 나눠 위임 후 구간 융합"},
            {"목적": "교차 조건 자율 완화", "입력 예시": "음악 나오는 회의 장면", "에이전트 동작": "5초 병합에서 동시 충족이 부족하면 12초·20초로 자율 확장"},
            {"목적": "제외 조건 적용", "입력 예시": "음악 없이 말만 나오는 부분", "에이전트 동작": "음악 이벤트 겹침 구간을 병합 전에 선행 제거"},
            {"목적": "이전 기억 합류", "입력 예시": "(기억함 1~2건 선택) + 도표 화면", "에이전트 동작": "기억된 구간에 연계 가점을 주거나 통합 묶음으로 병합"},
        ],
        width="stretch",
        hide_index=True,
    )
