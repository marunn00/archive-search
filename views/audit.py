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

st.divider()
st.subheader("프로바이더 상태 & 통합 v2 평가 (gold_set_v2.csv)")
tab_prov, tab_cache, tab_v2 = st.tabs(["프로바이더 상태", "벤치·평가 요약", "통합 v2 채점"])

with tab_prov:
    import providers
    st.dataframe(
        [{"프로바이더": p["name"], "상태": "연결됨" if p["configured"] else "키 없음", "환경변수": p["env_key"],
          "역할": p["role"], "모델": ", ".join(p["models"]) if isinstance(p["models"], (list, tuple)) else str(p["models"])}
         for p in providers.provider_status()],
        width="stretch", hide_index=True,
    )

with tab_cache:
    import json
    data_dir = Path(__file__).resolve().parent.parent / "data"
    for sub, label in (("bench", "모델 벤치"), ("eval", "통합 평가")):
        files = sorted((data_dir / sub).glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:20]
        st.markdown(f"**{label}** ({len(files)}건)")
        if not files:
            st.caption("저장된 결과가 없습니다.")
            continue
        pick = st.selectbox("파일", files, key=f"cache_{sub}", format_func=lambda p: p.name)
        try:
            blob = json.loads(pick.read_text(encoding="utf-8"))
        except Exception as e:
            st.error(f"읽기 실패: {str(e)[:160]}")
            continue
        summary = blob.get("summary") if isinstance(blob, dict) else None
        if isinstance(summary, dict):
            st.dataframe([{"항목": k, "값": v if isinstance(v, (int, float, str)) else json.dumps(v, ensure_ascii=False)[:120]}
                          for k, v in summary.items()], width="stretch", hide_index=True)
        elif isinstance(blob, dict):
            st.dataframe([{"항목": k, "값": v if isinstance(v, (int, float, str)) else f"{type(v).__name__} {len(v) if hasattr(v, '__len__') else ''}"}
                          for k, v in blob.items()], width="stretch", hide_index=True)
        else:
            st.caption(f"{type(blob).__name__} {len(blob)}건")

with tab_v2:
    st.caption("gold_set_v2.csv를 통합 검색(router.unified_search)으로 채점합니다. 검색 결과 DB는 읽기만 합니다.")
    if st.button("통합 v2 채점 실행", key="v2_run_btn"):
        import eval_v2
        import router
        warm_models()
        gpath = Path(__file__).resolve().parent.parent / "gold_set_v2.csv"
        v2rows = list(csv.DictReader(open(gpath, encoding="utf-8-sig"))) if gpath.exists() else []
        if not v2rows:
            st.warning("gold_set_v2.csv 행이 없습니다.")
        else:
            out, pos, h1, h5, mrr, neg, neg_ok = [], 0, 0, 0, 0.0, 0, 0
            with st.spinner(f"{len(v2rows)}문항 채점 중…"):
                for r in v2rows:
                    j = eval_v2.judge(r, router.unified_search(con, r["query"], top_k=10))
                    if j["kind"] == "positive":
                        pos += 1
                        h1 += int(j["hit1"])
                        h5 += int(j["hit5"])
                        mrr += j["rr"]
                        ok = j["hit5"]
                    else:
                        neg += 1
                        neg_ok += int(j["pass"])
                        ok = j["pass"]
                    out.append({"ID": r["id"], "유형": r["type"], "질문": r["query"][:40], "판정": j["status"],
                                "순위": j.get("rank") or "-", "tIoU": j.get("tiou", "-"), "통과": "O" if ok else "X"})
            st.success(f"Hit@1 {h1}/{pos} · Hit@5 {h5}/{pos} · MRR {mrr / max(pos, 1):.3f} · 부재·금지 통과 {neg_ok}/{neg}")
            st.dataframe(out, width="stretch", hide_index=True)
