"""검수·처리 영수증: 정답지 자동 채점 · 처리 시간/비용 영수증 · 피드백·오답 노트."""
import csv
import io
from pathlib import Path

import streamlit as st

import score as sc_mod
from search import search
from ui.state import get_con, warm_models

con = get_con()
st.title("검수·처리 영수증")

st.subheader("정답지 자동 채점")
gold = st.file_uploader("정답지 CSV (비우면 gold_sample.csv)", type=["csv"], key="gold_up")
if st.button("채점 실행"):
    warm_models()
    if gold:
        rows = list(csv.DictReader(io.StringIO(gold.getvalue().decode("utf-8-sig"))))
    else:
        sample = Path(__file__).resolve().parent.parent / "gold_sample.csv"
        rows = list(csv.DictReader(open(sample, encoding="utf-8-sig"))) if sample.exists() else []
    if not rows:
        st.warning("채점할 정답지 행이 없습니다.")
    else:
        report, hit_pt, hit_iou, false_hit, pos_n, neg_n = [], 0, 0, 0, 0, 0
        for r in rows:
            res = search(con, r["query"], top_k=5)
            if not r["video_id"].strip():
                neg_n += 1
                ok = res["status"] == "no_match"
                false_hit += not ok
                report.append({"ID": r["id"], "질문": r["query"], "유형": "부재", "판정": res["status"], "tIoU": "-", "통과": "O" if ok else "X"})
                continue
            pos_n += 1
            g = (sc_mod.hms(r["start"]), sc_mod.hms(r["end"]))
            cands = [x for x in res["results"] if x["video_id"] == r["video_id"].strip()]
            pt = any(x["start"] - 2 <= (g[0] + g[1]) / 2 <= x["end"] + 2 or x["start"] <= g[0] <= x["end"] for x in cands)
            best = max(cands, key=lambda x: sc_mod.tiou((x["start"], x["end"]), g), default=None)
            iou = sc_mod.tiou((best["start"], best["end"]), g) if best else 0.0
            hit_pt += int(pt)
            hit_iou += int(iou >= 0.5)
            report.append({"ID": r["id"], "질문": r["query"], "유형": "존재", "판정": res["status"], "tIoU": f"{iou:.2f}",
                           "1위 문장": best["headline_sentence"][:45] if best else "-", "통과": "O" if pt else "X"})
        st.success(f"상위5 적중(시점): {hit_pt}/{pos_n} · tIoU≥0.5: {hit_iou}/{pos_n} · 없는 장면 거짓 적중: {false_hit}/{neg_n}")
        st.dataframe(report, width="stretch", hide_index=True)

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("처리 영수증")
    st.dataframe([dict(x) for x in con.execute(
        "SELECT created_at, video_id, stage, seconds, items, model FROM run_log ORDER BY run_id DESC LIMIT 40")],
        width="stretch", height=300, hide_index=True)
    stage = {r["stage"]: (r["s"], r["n"]) for r in con.execute(
        "SELECT stage, SUM(seconds) s, COUNT(*) n FROM run_log WHERE stage LIKE 'index_%' GROUP BY stage")}
    if stage:
        st.caption("단계별 누적 처리 시간: " + " · ".join(f"{k.replace('index_', '')} {v[0] / 60:.1f}분" for k, v in stage.items()))
with right:
    st.subheader("피드백·오답 노트")
    st.dataframe([dict(x) for x in con.execute(
        "SELECT created_at, action, query, video_id, start, new_text FROM feedback ORDER BY fb_id DESC LIMIT 40")],
        width="stretch", height=300, hide_index=True)
