"""검색 결과 카드·상태 안내·업무 반입 내보내기 — 텍스트·이미지·음원·소리·장면·통합 검색이 같은 카드를 쓴다."""
import json
import re
from pathlib import Path

import streamlit as st

import export
import ktv_source
import workspace_agent
from common import FACET_META, FACET_ORDER, tc
from search import search_similar

TRACK_LABEL = {"sub": "자막", "asr": "음성", "ocr": "화면 글자", "visual": "화면", "audio": "음원 지문",
               "sound": "소리", "memory": "이전 작업 기억"}
ROUTE_LABEL = {"text": "말·자막·화면 글자", "sound": "소리", "scene": "장면 속성", "scene_text": "장면 묘사",
               "memory": "이전 작업 기억"}
SCORE_FIELD_HELP = {
    "score": ("종합 점수", "각 감각 경로의 순위·유사도를 결정론 수식으로 합산한 최종 점수"),
    "coverage": ("어휘 일치율", "질문 핵심어가 해당 구간에 얼마나 포함됐는지 비율(0~1)"),
    "dense": ("의미 유사도", "문장 뜻(e5 임베딩)의 코사인 유사도"),
    "facet_score": ("7축 개체 점수", "인물·직업·물체·장소 등 7개 축 전용 매칭 가점"),
    "sem_sim": ("시각 의미 유사도", "SigLIP2 이미지·장면 의미 벡터 유사도"),
    "dhash_sim": ("화면 구조 유사도", "화면 구도 지각 해시(dHash) 일치도"),
    "color_sim": ("색감 유사도", "RGB 색 분포 히스토그램 유사도"),
    "fp_aligned": ("음향 지문 일치 쌍", "같은 오디오 피크 지문이 같은 시간차로 맞은 쌍 수"),
    "mel_sim": ("스펙트럼 유사도", "Log-Mel 주파수 패턴 교차상관 점수"),
    "z_score": ("돌출도(Z)", "평균 잡음 대비 얼마나 뚜렷하게 튀는 일치인지 지표"),
    "memory_boost": ("이전 기억 연계 가점", "선택한 이전 작업 기억 구간과 겹쳐 추가된 가점"),
}
STATUS_DEFAULT = {
    "ok": "조건에 맞는 구간을 찾았습니다.",
    "needs_review": "비슷한 후보를 찾았습니다. 원본을 확인하세요.",
    "no_match": "조건에 맞는 구간을 찾지 못했습니다.",
}


def highlight(text, terms):
    uniq = sorted({t for t in (terms or []) if t}, key=len, reverse=True)
    if not uniq:
        return text
    pat = re.compile(f"(?:{'|'.join(re.escape(t) for t in uniq)})+", re.I)
    return pat.sub(lambda m: f"**{m.group(0)}**", text)


def status_banner(res, messages=None, extra=""):
    """검색 상태를 한 줄로 안내(ok=성공, needs_review=주의, no_match=오류색). 사유가 있으면 함께 표시."""
    msgs = {**STATUS_DEFAULT, **(messages or {})}
    kind = {"ok": "success", "needs_review": "warning", "no_match": "error"}[res["status"]]
    text = msgs[res["status"]]
    if res.get("reason") and res["status"] != "ok":
        text = res["reason"]
    tail = f"  ·  {res.get('elapsed_ms', 0):.0f}ms" + (f"  ·  {extra}" if extra else "")
    getattr(st, kind)(text + tail)


def render_export_bar(res, key_prefix="main"):
    if not (res and res.get("results")) and not st.session_state["basket"]:
        return
    st.divider()
    items = list(st.session_state["basket"].values()) if st.session_state["basket"] else res["results"]
    label = f"바구니 {len(items)}건" if st.session_state["basket"] else f"검색 결과 {len(items)}건"
    h1, h2 = st.columns([4, 1])
    h1.markdown(f"**편집기로 보내기** · {label}")
    if st.session_state["basket"] and h2.button("바구니 비우기", key=f"clr_bk_{key_prefix}"):
        st.session_state["basket"] = {}
        st.rerun()
    base = res or {"query": "", "status": "ok", "results": items}
    row1 = st.columns(4)
    row2 = st.columns(3)
    row1[0].download_button("EDL", export.edl(items), file_name="archive_search.edl", width="stretch", key=f"edl_{key_prefix}")
    row1[1].download_button("OTIO", export.otio_json(items), file_name="archive_search.otio", width="stretch", key=f"otio_{key_prefix}")
    row1[2].download_button("FCPXML", export.fcpxml(items), file_name="archive_search.fcpxml", mime="application/xml",
                            width="stretch", key=f"fcpxml_{key_prefix}")
    row1[3].download_button("자막 SRT", export.srt(items), file_name="archive_search.srt", width="stretch", key=f"srt_{key_prefix}")
    row2[0].download_button("큐시트 MD", export.cue_sheet_md(items, query=base.get("query", "")), file_name="cue_sheet.md",
                            mime="text/markdown", width="stretch", key=f"cue_{key_prefix}")
    row2[1].download_button("결과 JSON", export.results_json(base, items), file_name="archive_search.json", width="stretch", key=f"json_{key_prefix}")
    row2[2].download_button("묶음 ZIP", export.bundle_zip(base, items), file_name="archive_bundle.zip", mime="application/zip",
                            width="stretch", key=f"zip_{key_prefix}")


def _nearest_keyframe(con, video_id, start_sec):
    row = con.execute(
        "SELECT path, pts FROM keyframe WHERE video_id=? ORDER BY ABS(pts - ?) LIMIT 1",
        (video_id, float(start_sec)),
    ).fetchone()
    if row and row["path"] and Path(row["path"]).exists():
        return row["path"], float(row["pts"])
    return None, None


def _player(con, r, card_key="", show_preview=True):
    if r.get("path") and Path(r["path"]).exists():
        try:
            st.video(str(export.make_clip(r)))
        except Exception as e:
            st.error(f"클립 재생 오류: {str(e)[:180]}")
    elif ktv_source.is_ktv_url(r.get("url")):
        cp = export.clip_path(r)
        if cp.exists():
            st.video(str(cp))
            return
        if show_preview:
            fp, pts = _nearest_keyframe(con, r["video_id"], r["start"])
            if fp:
                st.image(fp, caption=f"화면 미리보기 {tc(pts)}", width="stretch")
        if st.button("이 구간 영상 재생", key=f"ktv_play_{card_key}", width="stretch"):
            with st.spinner("KTV 구간 클립 불러오는 중…"):
                try:
                    export.make_clip(r)
                except Exception as e:
                    st.error(f"KTV 재생 오류: {str(e)[:180]}")
                    return
            st.rerun()
    elif r.get("url"):
        st.video(r["url"], start_time=int(r["env_start"]))


def render_result_card(con, res, r, key_prefix="txt", extra_caption="", show_frame=False):
    """온전한 문장·7축 개체·근거·영상 재생·In/Out 조정·바구니·피드백을 한 카드로 표시."""
    card_key = f"{key_prefix}_{r['video_id']}_{r['start']:.1f}_{r['rank']}"
    plan = res.get("plan") or {}
    with st.container(border=True):
        left, right = st.columns([2, 3.2])
        with left:
            if show_frame and r.get("frame_path") and Path(r["frame_path"]).exists():
                st.image(r["frame_path"], caption=f"대표 화면 {tc(r.get('peak_pts', r['start']))}", width="stretch")
                with st.expander("해당 시점 영상 재생"):
                    _player(con, r, card_key=f"exp_{card_key}", show_preview=False)
            else:
                _player(con, r, card_key=card_key, show_preview=True)
            if r.get("url"):
                href = ktv_source.source_link(r["url"], r["start"])
                lbl = "원본 KTV 페이지 열기" if ktv_source.is_ktv_url(r["url"]) else f"원본 {tc(r['start'])} 시점 열기"
                st.caption(f"[{lbl}]({href})")

        with right:
            badges = " ".join(f"`{TRACK_LABEL.get(t, t)}`" for t in r.get("channels", []))
            kind = f"  `{r['match_kind']}`" if r.get("match_kind") else ""
            warn = "  ⚠️ 확인 필요" if r.get("needs_review") else ""
            use = f"  🚫 사용 주의({', '.join(r['usage_warnings'])})" if r.get("usage_warnings") else ""
            st.markdown(f"**{r['rank']}. {r.get('title') or r['video_id']}**  {badges}{kind}{warn}{use}")

            terms = r.get("matched", []) + res.get("tokens", [])
            headline = r.get("headline_sentence") or (r["evidence"][0]["text"] if r.get("evidence") else "")
            st.info(f"**[{tc(r.get('headline_start', r['start']))} ~ {tc(r.get('headline_end', r['end']))}]**  {highlight(headline, terms)}")

            if extra_caption:
                st.caption(extra_caption)
            else:
                st.caption(
                    f"원본 구간 **{tc(r['start'])} ~ {tc(r['end'])}** (편집 여유 {tc(r['env_start'])} ~ {tc(r['env_end'])}) · "
                    f"점수 {r['score']:.2f}"
                    + (f" (어휘 {r.get('coverage', 0):.2f} · 의미 {r.get('dense', 0):.2f} · 7축 {r.get('facet_score', 0):.2f})" if "dense" in r else "")
                )
            if r.get("routes"):
                st.caption("뒷받침한 검색: " + " · ".join(f"{ROUTE_LABEL.get(k, k)} {v}위" for k, v in r["routes"].items()))

            chips = [f"`{FACET_META[f]['label']}: {', '.join(r['entities'][f][:4])}`" for f in FACET_ORDER if f in r.get("entities", {})]
            if chips:
                st.markdown(" ".join(chips))
            if r.get("missing"):
                st.caption(f"못 찾은 단어: {', '.join(r['missing'])}")

            non_text = [e for e in r.get("evidence", []) if e.get("track") in ("sound", "visual", "audio", "memory") or e.get("route")]
            if non_text and not st.session_state.get("show_evidence_detail", True):
                with st.expander(f"근거 ({len(non_text)}건)"):
                    for e in non_text:
                        src = ROUTE_LABEL.get(e.get("route"), TRACK_LABEL.get(e["track"], e["track"]))
                        st.markdown(f"- `{tc(e['start'])}` {src}: {e['text'][:160]}")

            if st.session_state.get("show_evidence_detail", True):
                _render_card_evidence_detail(con, res, r)

            others = [s for s in r.get("sentences", []) if s["text"] != headline]
            if others:
                with st.expander(f"구간 안의 다른 문장 ({len(others)})"):
                    for s in others:
                        st.markdown(f"- `{tc(s['start'])}~{tc(s['end'])}` {TRACK_LABEL.get(s['track'], s['track'])}: {highlight(s['text'], terms)}")
            if r.get("context_sentences"):
                with st.expander("앞뒤 ±30초 문맥"):
                    for cs in r["context_sentences"]:
                        mark = "👉 " if cs["sent_id"] == r.get("headline_sent_id") else ""
                        st.markdown(f"{mark}`{tc(cs['start'])}` {cs['text']}")

            with st.expander("In/Out 조정 · 클립·PNG · 바구니 · 검수"):
                c1, c2 = st.columns(2)
                adj_in = c1.number_input("시작(초)", value=float(round(r["env_start"], 1)), min_value=0.0, step=0.5, key=f"in_{card_key}")
                adj_out = c2.number_input("끝(초)", value=float(round(r["env_end"], 1)), min_value=0.5, step=0.5, key=f"out_{card_key}")
                a1, a2, a3, a4 = st.columns(4)
                if a1.button("클립·PNG 생성", key=f"mk_{card_key}", width="stretch"):
                    with st.spinner("구간 추출 중…"):
                        try:
                            st.session_state[f"clip_{card_key}"] = str(export.make_clip(r, adj_in, adj_out))
                            st.session_state[f"png_{card_key}"] = str(export.make_png(r, adj_in, adj_out))
                        except Exception as e:
                            st.error(str(e)[:300])
                if a2.button("비슷한 장면(말)", key=f"sim_{card_key}", width="stretch", help="이 구간과 뜻이 비슷한 발언 구간을 텍스트 검색 화면에서 보여 줍니다."):
                    st.session_state["similar_res"] = search_similar(con, r["video_id"], r["start"], r["end"], top_k=5)
                    st.switch_page("views/text_search.py")
                b_id = f"{r['video_id']}_{r['start']:.1f}"
                in_basket = b_id in st.session_state["basket"]
                if a3.button("바구니 빼기" if in_basket else "바구니 담기", key=f"bk_{card_key}", width="stretch"):
                    if in_basket:
                        st.session_state["basket"].pop(b_id, None)
                    else:
                        item = dict(r)
                        item["env_start"], item["env_end"] = adj_in, max(adj_out, adj_in + 0.5)
                        st.session_state["basket"][b_id] = item
                    st.rerun()
                f1, f2 = a4.columns(2)
                if f1.button("👍", key=f"ok_{card_key}", help="정확한 결과로 채택"):
                    con.execute("INSERT INTO feedback(query,video_id,start,end,action,sent_id) VALUES(?,?,?,?,?,?)",
                                (res.get("query", ""), r["video_id"], r["start"], r["end"], "adopt", r.get("headline_sent_id")))
                    con.commit()
                    st.toast("채택 기록을 저장했습니다.")
                if f2.button("👎", key=f"no_{card_key}", help="오답으로 기록(오답 노트 저장)"):
                    con.execute("INSERT INTO feedback(query,video_id,start,end,action,sent_id) VALUES(?,?,?,?,?,?)",
                                (res.get("query", ""), r["video_id"], r["start"], r["end"], "reject", r.get("headline_sent_id")))
                    con.execute("INSERT INTO failure_bank(query,plan_json,expected,got,kind) VALUES(?,?,?,?,?)",
                                (res.get("query", ""), json.dumps(plan, ensure_ascii=False, default=str), "",
                                 f"{r['video_id']}@{tc(r['start'])}", f"user_reject_{key_prefix}"))
                    con.commit()
                    st.toast("오답 노트에 기록했습니다.")
                d1, d2 = st.columns(2)
                cp = st.session_state.get(f"clip_{card_key}")
                if cp and Path(cp).exists():
                    d1.download_button("클립 MP4 받기", Path(cp).read_bytes(), file_name=Path(cp).name, key=f"dc_{card_key}")
                pp = st.session_state.get(f"png_{card_key}")
                if pp and Path(pp).exists():
                    d2.download_button("참고 PNG 받기", Path(pp).read_bytes(), file_name=Path(pp).name, key=f"dp_{card_key}")
                if r.get("headline_sent_id"):
                    fix = st.text_input("문장 교정(원본은 그대로, 표시만 수정)", value=headline, key=f"fix_{card_key}")
                    if st.button("교정 저장", key=f"sfix_{card_key}") and fix.strip() != headline:
                        con.execute("INSERT INTO feedback(query,video_id,start,end,action,new_text,sent_id) VALUES(?,?,?,?,?,?,?)",
                                    (res.get("query", ""), r["video_id"], r["start"], r["end"], "fix_text", fix.strip(), r["headline_sent_id"]))
                        con.commit()
                        st.success("문장 교정을 반영했습니다.")


def render_results(con, res, key_prefix, caption_fn=None, show_frame=False):
    for r in res["results"]:
        render_result_card(con, res, r, key_prefix=key_prefix, extra_caption=caption_fn(r) if caption_fn else "",
                           show_frame=show_frame or bool(r.get("frame_path")))
    render_export_bar(res, key_prefix=key_prefix)


def _render_card_evidence_detail(con, res, r):
    """각 결과 카드 안에서 핵심 근거 · 점수 계산 세부 · 원본 출처 메타를 따로 분리해 보여 준다."""
    ev_list = r.get("evidence") or []
    with st.expander(f"근거 및 세부 정보 따로 보기 ({len(ev_list)}건)", expanded=False):
        t_ev, t_sc, t_meta = st.tabs(["핵심 근거", "점수·계산 세부", "원본 출처·메타"])
        with t_ev:
            if r.get("provenance"):
                st.caption(f"산출 경로: **{r['provenance']}**")
            if r.get("memory_refs"):
                st.caption("연계된 이전 작업 기억: " + ", ".join(f"`#{mid}`" for mid in r["memory_refs"]))
            if ev_list:
                for e in ev_list:
                    src = ROUTE_LABEL.get(e.get("route"), TRACK_LABEL.get(e.get("track", ""), e.get("track", "")))
                    st.markdown(f"- `{tc(e.get('start', r['start']))} ~ {tc(e.get('end', r['end']))}` **{src}**: {str(e.get('text', ''))[:200]}")
            else:
                st.caption("대표 문장이 직접 근거입니다.")
            if r.get("matched"):
                st.caption("일치한 핵심어: " + ", ".join(f"`{w}`" for w in r["matched"]))
            if r.get("missing"):
                st.caption("찾지 못한 단어: " + ", ".join(f"`{w}`" for w in r["missing"]))

        with t_sc:
            rows = []
            for k, (lbl, desc) in SCORE_FIELD_HELP.items():
                if k in r and r[k] is not None:
                    val = f"{float(r[k]):.4f}" if isinstance(r[k], float) else str(r[k])
                    rows.append({"항목": lbl, "값": val, "뜻": desc})
            if r.get("routes"):
                rows.append({
                    "항목": "경로별 순위",
                    "값": ", ".join(f"{ROUTE_LABEL.get(k, k)} {v}위" for k, v in r["routes"].items()),
                    "뜻": "각 감각 색인에서 기록한 개별 순위",
                })
            if r.get("route_contribs"):
                rows.append({
                    "항목": "경로별 RRF 기여도",
                    "값": ", ".join(f"{ROUTE_LABEL.get(k, k)} {v:.3f}" for k, v in r["route_contribs"].items()),
                    "뜻": "가중치 / (RRF_K + 순위) 결정론 결합 기여 점수",
                })
            st.dataframe(rows, width="stretch", hide_index=True)

        with t_meta:
            m = con.execute(
                "SELECT video_id, source, text_source, license, duration FROM media WHERE video_id=?",
                (r["video_id"],),
            ).fetchone()
            meta_rows = [
                {"구분": "영상 ID", "내용": r["video_id"]},
                {"구분": "원본 시간(초)", "내용": f"{r['start']:.2f}s ~ {r['end']:.2f}s (편집 여유 {r['env_start']:.2f}s ~ {r['env_end']:.2f}s)"},
                {"구분": "판정", "내용": "확인 필요" if r.get("needs_review") else "근거 충족"},
                {"구분": "사용 감각 채널", "내용": ", ".join(TRACK_LABEL.get(c, c) for c in (r.get("channels") or [])) or "-"},
            ]
            if m:
                meta_rows.extend([
                    {"구분": "영상 출처", "내용": str(m["source"] or "-")},
                    {"구분": "텍스트 원천", "내용": str(m["text_source"] or "-")},
                    {"구분": "라이선스", "내용": str(m["license"] or "미확인")},
                    {"구분": "전체 길이", "내용": tc(m["duration"] or 0)},
                ])
            base_info = res.get("base") or {}
            if base_info:
                meta_rows.append({"구분": "적용 프로즌 베이스", "내용": f"{base_info.get('name', '-')} ({base_info.get('short_hash', '-')})"})
            st.dataframe(meta_rows, width="stretch", hide_index=True)


def render_evidence_summary_panel(res, key_prefix="ev", expanded=False):
    """전체 검색·에이전트 실행의 근거와 계산 세부 정보를 표와 JSON으로 따로 보여 준다."""
    ev_rows = res.get("evidence_rows") or workspace_agent.extract_evidence_rows(res)
    if not ev_rows:
        return
    with st.expander(f"전체 결과 근거 및 세부 정보 요약 ({len(ev_rows)}건)", expanded=expanded):
        st.caption("모든 수치와 타임코드는 저장된 원본 구간에서 결정론 코드로 계산된 값입니다.")
        table = []
        for e in ev_rows:
            table.append({
                "순위": e["rank"],
                "판정": e["verdict"],
                "영상": e["title"][:28],
                "구간": e["tc_range"],
                "점수": e["score"],
                "뒷받침 경로": ", ".join(f"{ROUTE_LABEL.get(k, k)}#{v}" for k, v in e["routes"].items()) or ", ".join(TRACK_LABEL.get(c, c) for c in e["channels"]),
                "근거 건수": len(e["raw_evidences"]),
                "산출 출처": e["provenance"],
                "대표 문장": e["headline_sentence"][:56],
            })
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button(
            "근거·세부 정보 JSON 내려받기",
            json.dumps(ev_rows, ensure_ascii=False, indent=2),
            file_name=f"evidence_{key_prefix}.json",
            mime="application/json",
            key=f"dl_ev_{key_prefix}",
        )


def record_search_once(con, page_key, kind, title, query, res, scope_ids=None):
    """같은 화면 재렌더링에서는 중복 기록하지 않고, 새 검색 결과만 work_history에 저장한다."""
    if not res or res.get("status") == "help":
        return None
    sig = (kind, (query or "").strip(), tuple(scope_ids or []), res.get("status"), len(res.get("results") or []))
    logged = st.session_state.setdefault("logged_keys", {})
    prev = logged.get(page_key)
    if prev and prev[0] == sig:
        return workspace_agent.get_work_history(con, prev[1])
    rec = workspace_agent.record_work(
        con,
        kind=kind,
        title=title,
        query=query,
        res=res,
        scope_ids=scope_ids or [],
    )
    logged[page_key] = (sig, rec["hist_id"])
    return rec


def render_work_action_bar(con, hist_rec, query="", key_prefix="wk"):
    """현재 작업을 기억함에 고정 저장하거나, 위임 에이전트의 통합 작업으로 바로 넘기는 공용 바."""
    if not hist_rec:
        return
    c1, c2, c3 = st.columns([1.4, 1.6, 1.4])
    pin_lbl = "기억함에서 빼기" if hist_rec["pinned"] else "이 작업 기억함에 고정"
    if c1.button(pin_lbl, key=f"pin_{key_prefix}_{hist_rec['hist_id']}", width="stretch"):
        workspace_agent.toggle_pin_work(con, hist_rec["hist_id"])
        st.toast("작업 기억함에 저장했습니다." if not hist_rec["pinned"] else "기억함 고정을 해제했습니다.")
        st.rerun()
    if c2.button("위임 에이전트에 적용", key=f"send_ag_{key_prefix}_{hist_rec['hist_id']}", width="stretch",
                 help="이 작업 결과를 기억으로 붙인 채 위임 에이전트 화면에서 자율 조정·통합 작업을 이어갑니다."):
        if not hist_rec["pinned"]:
            workspace_agent.toggle_pin_work(con, hist_rec["hist_id"], pinned=True)
        mems = list(st.session_state.get("agent_memory_ids") or [])
        if hist_rec["hist_id"] not in mems:
            mems.append(hist_rec["hist_id"])
        st.session_state["agent_memory_ids"] = mems
        if query:
            st.session_state["agent_goal_input"] = query
        st.switch_page("views/agent_workspace.py")
    if c3.button("작업 기록·기억 탭 열기", key=f"open_wh_{key_prefix}_{hist_rec['hist_id']}", width="stretch"):
        st.switch_page("views/work_history.py")


def example_buttons(examples, state_key, key_prefix):
    """예시 질문 칩: 화면 너비에 맞춰 줄바꿈되고, 누르면 입력칸에 넣은 뒤 선택을 비워 같은 예시를 다시 누를 수 있다."""
    pills_key = f"{key_prefix}_examples"

    def _pick():
        picked = st.session_state.get(pills_key)
        if picked:
            st.session_state[state_key] = picked
            st.session_state[pills_key] = None

    st.pills("예시 질문", examples, key=pills_key, on_change=_pick, label_visibility="collapsed")
