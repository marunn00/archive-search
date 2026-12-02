"""말·자막·화면 글자 검색: 하이브리드(형태소·trigram·의미·7축) + 상세 질문 구성."""
import streamlit as st

from common import FACET_META, FACET_ORDER, tc
from search import search
from ui.components import (
    example_buttons,
    record_search_once,
    render_evidence_summary_panel,
    render_results,
    render_work_action_bar,
    status_banner,
)
from ui.state import get_con, scope, warm_models

INTENT_LABEL = {
    "entity": "개체·사실 검색", "paraphrase": "의역·별칭 확장", "co_occur": "동시 조건", "sequence": "순서 조건(A→B)",
    "exclude": "제외 조건", "range": "시간 범위", "list_all": "전체 목록", "facet_filter": "개체 축 필터",
    "example": "유사 장면", "general": "일반 하이브리드",
}
EXAMPLES = ["정신 응급 병상", "주식 시장이 크게 떨어졌다", "고령자 안부", "코스피 말고 젠슨 황", "앞부분 10분 코스피", "예산안 공청회 진술인"]

con = get_con()
st.title("말·자막·화면 글자 검색")
st.caption("자막·음성 받아쓰기·화면 글자(OCR)에서 뜻이 맞는 온전한 문장과 구간을 찾습니다. 의역·오타·제외·시간 범위 조건을 이해합니다.")

example_buttons(EXAMPLES, "query_input", "txt")
c1, c2, c3 = st.columns([5, 1.2, 1.4])
query = c1.text_input("질문", key="query_input", label_visibility="collapsed",
                      placeholder="예: 고령자 안부 묻는 장면 / 주식 시장이 크게 떨어졌다 / 코스피 말고 젠슨 황")
top_choice = c2.selectbox("결과 수", ["5개", "10개", "20개", "전부"], label_visibility="collapsed")
sense = c3.selectbox("채널", ["전체 채널", "말·자막만", "화면 글자만"], label_visibility="collapsed")

with st.expander("상세 질문 구성 — 7개 축 필터 · 제외어 · 시간 범위"):
    facet_filters = {}
    f_cols = st.columns(4)
    for i, f in enumerate(FACET_ORDER):
        opts = [r["canonical"] for r in con.execute(
            "SELECT canonical, COUNT(*) c FROM entity_tag WHERE facet=? GROUP BY canonical ORDER BY c DESC LIMIT 40", (f,))]
        sel = f_cols[i % 4].multiselect(FACET_META[f]["label"], opts, key=f"ff_{f}", help=FACET_META[f]["desc"])
        if sel:
            facet_filters[f] = sel
    r1, r2, r3 = st.columns([2, 1, 1])
    extra_excl = r1.text_input("제외할 단어(쉼표 구분)", placeholder="예: 코스피, 성평등부")
    min_start = r2.number_input("시작(분, 0=처음)", min_value=0, max_value=600, value=0, step=5)
    min_end = r3.number_input("끝(분, 0=끝까지)", min_value=0, max_value=600, value=0, step=5)

q = query.strip() + "".join(f" -{w.strip()}" for w in extra_excl.split(",") if w.strip())
tracks = ["sub", "asr"] if sense == "말·자막만" else (["ocr"] if sense == "화면 글자만" else None)
within = (min_start, min_end if min_end > min_start else None) if (min_start or min_end) else None
list_all = top_choice == "전부"
top_k = 50 if list_all else int(top_choice.replace("개", ""))

res = None
if st.session_state.get("similar_res") is not None:
    res = st.session_state["similar_res"]
    st.caption("선택한 구간과 뜻이 비슷한 발언 구간입니다.")
    if st.button("← 원래 검색으로 돌아가기"):
        st.session_state["similar_res"] = None
        st.rerun()
elif q or facet_filters:
    warm_models()
    with st.spinner("검색 중…"):
        res = search(con, q, top_k=top_k, video_ids=scope(), facet_filters=facet_filters or None,
                     tracks=tracks, within_min=within, list_all=list_all)
else:
    st.info("질문을 입력하거나 위 예시를 눌러 보세요.")

if res is not None:
    plan = res.get("plan") or {}
    status_banner(res, {
        "ok": "질문 조건에 맞는 온전한 문장과 구간을 찾았습니다.",
        "needs_review": "일부 단어만 맞거나 뜻·개체 축으로 넓혀 찾았습니다. 원본을 확인하세요.",
        "no_match": "조건에 맞는 구간을 찾지 못했습니다." + (" 아래는 부분 일치 참고 후보입니다." if res["results"] else ""),
    })
    bits = [f"의도: **{INTENT_LABEL.get(plan.get('intent', 'general'), plan.get('intent'))}**"]
    if res.get("tokens"):
        bits.append(f"핵심어: `{', '.join(res['tokens'])}`")
    if plan.get("expanded"):
        bits.append("별칭 확장: `" + ", ".join(f"{v['via']}→{k}" for k, v in plan["expanded"].items()) + "`")
    if plan.get("matched_facets"):
        bits.append("7축: " + " · ".join(f"{FACET_META[f]['label']}[{','.join(m['canonical'] for m in ml[:2])}]"
                                         for f, ml in plan["matched_facets"].items()))
    if res.get("exclude"):
        bits.append(f"제외: `{', '.join(res['exclude'])}`")
    if plan.get("within_sec"):
        lo, hi = plan["within_sec"]
        bits.append(f"범위: `{tc(lo)}~{tc(hi) if hi < 1e8 else '끝'}`")
    st.caption("  |  ".join(bits))
    hist_rec = record_search_once(con, "text_search", "text", q or "7축 개체 필터 검색", q, res, scope())
    render_work_action_bar(con, hist_rec, query=q, key_prefix="txt")
    if st.session_state.get("show_evidence_detail", True):
        render_evidence_summary_panel(res, key_prefix="txt", expanded=False)
    render_results(con, res, "txt")
