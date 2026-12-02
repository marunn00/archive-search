"""7개 축 개체 탐색(물체·인물·직업·시기·노인/연령·이벤트·장소)과 별칭·의역 사전."""
import streamlit as st

import entities
import rag_store
from common import FACET_META, FACET_ORDER, tc
from ui.state import get_con

con = get_con()
st.title("7개 축 개체 탐색")
audit = rag_store.audit_storage(con)
cols = st.columns(len(FACET_ORDER))
for col, f in zip(cols, FACET_ORDER):
    fc = audit["facet_counts"][f]
    col.metric(fc["label"], f"{fc['mentions']}건", f"고유 {fc['unique']} · 벡터 {fc['embedded']}", delta_color="off", delta_arrow="off")

f_sel = st.selectbox("축", FACET_ORDER, format_func=lambda f: f"{FACET_META[f]['label']} — {FACET_META[f]['desc']}")
ents = con.execute(
    "SELECT canonical, COUNT(*) c FROM entity_tag WHERE facet=? GROUP BY canonical ORDER BY c DESC", (f_sel,)
).fetchall()
if ents:
    left, right = st.columns([1.3, 2.7])
    chosen = left.radio("개체(많이 나온 순)", [r["canonical"] for r in ents[:35]],
                        format_func=lambda c: f"{c} ({next(r['c'] for r in ents if r['canonical'] == c)})")
    with right:
        st.markdown(f"**{FACET_META[f_sel]['label']} · {chosen}** 이 나온 문장")
        for row in con.execute(
            "SELECT DISTINCT s.video_id, m.title, s.track, s.start, s.end, s.text, e.surface "
            "FROM entity_tag e JOIN sentence s ON s.sent_id=e.sent_id JOIN media m ON m.video_id=s.video_id "
            "WHERE e.facet=? AND e.canonical=? ORDER BY s.video_id, s.start LIMIT 40", (f_sel, chosen)
        ):
            src = "화면 글자" if row["track"] == "ocr" else "말·자막"
            st.markdown(f"- **{row['title'][:24]}** `{tc(row['start'])}` {src} (표기 `{row['surface']}`): {row['text']}")

st.divider()
st.subheader("별칭·의역·오타 사전")
st.caption("구어·오타를 표준 표현에 연결하면 바로 검색에 반영됩니다. 예: 할머니 → 노인, 증시 → 코스피")
c1, c2, c3, c4 = st.columns([2, 2, 1.5, 1])
term = c1.text_input("구어·오타·유사 표현", placeholder="예: 할머니 / 증시 / 젠술항")
canon = c2.text_input("표준 표현", placeholder="예: 노인 / 코스피 / 젠슨 황")
facet = c3.selectbox("연결 축", ["(지정 안 함)"] + list(FACET_ORDER), format_func=lambda x: FACET_META[x]["label"] if x in FACET_META else x)
if c4.button("추가", width="stretch") and term.strip() and canon.strip():
    con.execute("INSERT OR REPLACE INTO alias(term, canonical, facet, source) VALUES(?,?,?,?)",
                (term.strip(), canon.strip(), None if facet.startswith("(") else facet, "user"))
    con.execute("DELETE FROM facet_vec WHERE canonical=?", (canon.strip(),))
    con.commit()
    entities.embed_facets(con)
    st.success(f"별칭 등록: `{term}` → `{canon}`")
    st.rerun()
st.dataframe([dict(a) for a in con.execute("SELECT term, canonical, COALESCE(facet, '-') facet, source FROM alias ORDER BY source DESC, term")],
             width="stretch", height=240, hide_index=True)
