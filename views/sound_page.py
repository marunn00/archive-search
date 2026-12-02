"""음원·소리 검색: ① 같은 녹음의 정확한 위치(지문) ② 비슷한 소리(CLAP) ③ 소리 이름·묘사(AST 이벤트 + CLAP 텍스트)."""
import streamlit as st

import assets
import audio_search
import sound_search
from common import tc
from ui.components import (
    record_search_once,
    render_evidence_summary_panel,
    render_results,
    render_work_action_bar,
    status_banner,
)
from ui.state import get_con, media_rows, scope

AUDIO_TYPES = ["mp3", "wav", "m4a", "aac", "flac", "ogg", "mp4", "mov", "webm"]
MODES = ["같은 녹음 위치 찾기", "비슷한 소리 찾기", "소리 이름·묘사로 찾기"]

con = get_con()
rows = media_rows(con)
st.title("음원·소리 검색")
fp_total = con.execute("SELECT COALESCE(SUM(fp_count), 0) FROM audio_track").fetchone()[0]
st.caption(f"음향 지문 {sum(1 for m in rows if m['has_aud'])}/{len(rows)}편({fp_total:,}개) · "
           f"소리 임베딩 {sum(1 for m in rows if m['n_aemb'])}/{len(rows)}편 · 소리 이벤트 {sum(m['n_sev'] for m in rows)}건")

mode = st.segmented_control("검색 방식", MODES, default=MODES[0], key="snd_mode")
st.caption({
    MODES[0]: "방송에서 잘라 낸 음원·재녹음처럼 **같은 녹음**이 어디에 몇 번 나오는지 1초 이내로 찾습니다(음향 지문 + 스펙트럼 교차상관).",
    MODES[1]: "녹음이 달라도 **같은 종류의 소리**(박수·음악·사이렌 등)가 나는 구간을 찾습니다(CLAP 소리 임베딩).",
    MODES[2]: "'박수 소리', '음악 나오는 부분'처럼 **소리 이름**으로 찾습니다(AST 527종 태깅 → 방송용 23개 묶음).",
}[mode])

if mode == MODES[2]:
    summary = sound_search.event_summary(con, scope())
    counts = {r["label"]: r["n"] for r in summary}
    picks = st.pills("소리 묶음", [g for g in sound_search.SOUND_GROUPS if g != "말소리"], selection_mode="multi",
                     format_func=lambda g: f"{g} {counts.get(g, 0)}", key="snd_pills")
    text = st.text_input("또는 소리 묘사", key="snd_text", placeholder="예: 박수 소리 / 사이렌 울리는 부분 / dog barking")
    if not picks and not text.strip():
        st.info("소리 묶음을 고르거나 묘사를 입력하세요. 숫자는 아카이브에서 검출된 구간 수입니다.")
        st.stop()
    with st.spinner("소리 찾는 중…"):
        res = (sound_search.search_events(con, picks, top_k=15, video_ids=scope()) if picks and not text.strip()
               else sound_search.search_by_sound_text(con, text.strip() or " ".join(picks), top_k=15, video_ids=scope()))
    if res.get("prompts"):
        st.caption(f"해석: 소리 묶음 {res.get('groups') or '-'} · CLAP 묘사 {res['prompts']}")
    status_banner(res, {"ok": "해당 소리가 나는 구간을 찾았습니다.",
                        "needs_review": "이벤트 태깅에는 없지만 묘사와 비슷한 소리 후보입니다. 직접 들어 확인하세요."},
                  extra=f"전체 {res.get('total_hits', len(res['results']))}건")
    sq = text.strip() or " ".join(picks)
    hist_rec = record_search_once(con, "sound_event", "sound", f"[소리] {sq}", sq, res, scope())
    render_work_action_bar(con, hist_rec, query=sq, key_prefix="sev")
    if st.session_state.get("show_evidence_detail", True):
        render_evidence_summary_panel(res, key_prefix="sev", expanded=False)
    render_results(con, res, "sev", caption_fn=lambda r: f"소리 구간 **{tc(r['start'])} ~ {tc(r['end'])}** · {r['evidence'][0]['text']}")
    st.stop()

up, opt = st.columns([2.4, 1.6])
aud = up.file_uploader("음원 파일 (MP3 · WAV · M4A · AAC · FLAC · OGG · MP4)", type=AUDIO_TYPES, key="snd_upload")
top_k = opt.selectbox("표시할 후보 수", [5, 10], key="snd_top_k")
use_asr = mode == MODES[0] and opt.checkbox("받아쓰기 내용 검색도 병행(직접 녹음한 음성 질문용)", key="snd_asr")
in_library = mode == MODES[1] and opt.checkbox("내 자료 보관함에서도 찾기", value=True, key="snd_in_lib")
if aud is None:
    st.info("찾고 싶은 소리 조각(1~60초)을 올리세요.")
    st.stop()
raw = aud.getvalue()
st.audio(raw)

if mode == MODES[0]:
    with st.spinner("음향 지문 투표 + 스펙트럼 위치 매칭 중…"):
        res = audio_search.search_by_audio(con, raw, filename=aud.name, top_k=top_k, video_ids=scope(), use_asr=use_asr)
    status_banner(res, {"ok": "같은 녹음의 정확한 위치를 찾았습니다.",
                        "needs_review": "비슷한 음향 구간 후보입니다. 해당 시점을 들어 확인하세요.",
                        "no_match": "색인된 방송에서 같은 녹음을 찾지 못했습니다."},
                  extra=f"길이 {res.get('q_duration', 0):.1f}초 · 지문 {res.get('q_hashes', 0):,}개")
    occ = res.get("occurrences") or []
    if len(occ) > 1:
        st.success(f"같은 녹음이 **{len(occ)}번** 나옵니다: " + " · ".join(f"{title}@{tc(o['start'])}" for o in occ
                   for title in [next((m['title'][:14] for m in rows if m['video_id'] == o['video_id']), o['video_id'])]))
    hist_rec = record_search_once(con, "audio_exact", "audio", f"[녹음 위치] {aud.name}", aud.name, res, scope())
    render_work_action_bar(con, hist_rec, query="", key_prefix="aud")
    if st.session_state.get("show_evidence_detail", True):
        render_evidence_summary_panel(res, key_prefix="aud", expanded=False)
    render_results(con, res, "aud", caption_fn=lambda r: (
        f"위치 **{tc(r['start'])} ~ {tc(r['end'])}** ({r['start']:.2f}초~) · 지문 **{r['fp_aligned']}쌍** · "
        f"스펙트럼 {r['mel_sim']:.2f} · 돌출 Z={r['z_score']:.1f}"))
    if res.get("asr_transcript"):
        st.subheader("받아쓴 내용으로 찾은 구간")
        st.info(res["asr_transcript"])
        render_results(con, res["asr_results"] or {"results": []}, "aud_asr")
    st.stop()

with st.spinner("소리 임베딩 비교 중…"):
    res = sound_search.search_similar_sound(con, raw, filename=aud.name, top_k=top_k, video_ids=scope())
    exact = audio_search.search_by_audio(con, raw, filename=aud.name, top_k=1, video_ids=scope())
if res.get("q_tags"):
    st.caption("올린 소리 분석: " + ", ".join(f"{g} {s:.2f}" for g, s, _ in res["q_tags"]))
if exact["status"] == "ok":
    st.info(f"같은 녹음도 아카이브에 있습니다: {exact['results'][0].get('title', '')[:20]} {tc(exact['results'][0]['start'])} "
            "— 정확한 위치는 '같은 녹음 위치 찾기'에서 확인하세요.")
nf = res.get("noise_floor") or {}
status_banner(res, {"ok": "비슷한 소리가 나는 구간을 찾았습니다.", "needs_review": "비슷한 소리 후보입니다. 직접 들어 확인하세요."},
              extra=(f"CLAP 1위 {nf['top1_clap']:.2f} · 중앙값 {nf['median_clap']:.2f}" if nf else ""))
if in_library:
    hits = assets.search_assets_by_audio(con, raw, filename=aud.name, top_k=4)
    if hits:
        with st.expander(f"내 자료 보관함의 비슷한 소리 {len(hits)}건"):
            for h in hits:
                st.markdown(f"- **{h['title']}** ({h['kind']}) · {h['why']}" + (" · 강한 일치" if h["strong"] else ""))
hist_rec = record_search_once(con, "sound_sim", "sound", f"[비슷한 소리] {aud.name}", aud.name, res, scope())
render_work_action_bar(con, hist_rec, query="", key_prefix="simsnd")
if st.session_state.get("show_evidence_detail", True):
    render_evidence_summary_panel(res, key_prefix="simsnd", expanded=False)
render_results(con, res, "simsnd", caption_fn=lambda r: f"구간 **{tc(r['start'])} ~ {tc(r['end'])}** · {r['evidence'][0]['text']}")
