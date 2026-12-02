"""이미지 검색:
1) 이미지 업로드 → 오브젝트·장면 설명 텍스트 자동 변환 + 검색 방향 설정(자동 통합 / 오브젝트·장면 묘사 / 말·자막 텍스트 / 동일 화면 정밀)
2) 장면 속성(zero-shot·얼굴 수)·자유 묘사로 직접 장면 찾기
"""
import hashlib
from pathlib import Path

import streamlit as st

import assets
import image_understand
import scene_index
from common import tc
from ui.components import (
    record_search_once,
    render_evidence_summary_panel,
    render_results,
    render_work_action_bar,
    status_banner,
)
from ui.state import get_con, media_rows, scope, warm_models

con = get_con()
rows = media_rows(con)
st.title("이미지 검색")
n_kf = sum(m["n_kf"] for m in rows)
st.caption(
    f"시각 색인 {sum(1 for m in rows if m['n_kf'])}/{len(rows)}편 · 키프레임 {n_kf:,}장 · "
    "이미지를 올리면 오브젝트·장면 설명 텍스트로 자동 변환해 장면 묘사 엔진과 말·자막 검색까지 함께 연결합니다."
)

mode = st.segmented_control(
    "검색 방식",
    ["이미지로 찾기 (설명 변환 · 방향 설정)", "장면 속성·묘사로 찾기"],
    default="이미지로 찾기 (설명 변환 · 방향 설정)",
    key="img_mode",
)

if mode == "장면 속성·묘사로 찾기":
    summary = {r["label"]: r["n"] for r in scene_index.scene_summary(con, scope())}
    options = [g for g, spec in scene_index.SCENE_VOCAB.items() if spec.get("tag", True)] + list(scene_index.FACE_TAGS)
    labels = st.pills("장면 속성 (여러 개면 모두 만족)", options, selection_mode="multi", key="scene_pills",
                      format_func=lambda g: f"{g} {summary.get(g, 0)}")
    desc = st.text_input("자유 묘사(선택)", key="scene_desc",
                         placeholder="예: 잠수함이 바다에 떠 있는 장면 / 다양한 나라 국기 장면 / people in suits at a long table")
    st.caption("장면 속성은 SigLIP2 zero-shot 분류(라벨별 기준은 1,861프레임 육안 검수로 정함)와 얼굴 수(신원 식별 없음)로 판정합니다. "
               "'스튜디오 앵커'는 정확도가 낮아 속성 목록에서 뺐고 자유 묘사로만 찾을 수 있습니다.")
    if not labels and not desc.strip():
        st.info("장면 속성을 고르거나 묘사를 입력하세요.")
        st.stop()
    with st.spinner("장면 찾는 중…"):
        res = scene_index.search_by_scene(con, labels=labels or None, text=desc.strip() or None, top_k=10, video_ids=scope())
    nf = res.get("noise_floor") or {}
    status_banner(res, {"ok": "조건에 맞는 장면을 찾았습니다.", "needs_review": "비슷한 장면 후보입니다. 화면을 확인하세요."},
                  extra=(f"묘사 유사도 1위 {nf['top1_sem']:.3f} · 중앙값 {nf['median_sem']:.3f}" if nf else ""))
    scene_q = " ".join(list(labels or []) + ([desc.strip()] if desc.strip() else []))
    hist_rec = record_search_once(con, "scene_search", "scene", f"[장면] {scene_q}", scene_q, res, scope())
    render_work_action_bar(con, hist_rec, query=scene_q, key_prefix="scene")
    if st.session_state.get("show_evidence_detail", True):
        render_evidence_summary_panel(res, key_prefix="scene", expanded=False)
    render_results(con, res, "scene", caption_fn=lambda r: f"장면 구간 **{tc(r['start'])} ~ {tc(r['end'])}** · 대표 화면 {tc(r['peak_pts'])} · {r['evidence'][0]['text']}",
                   show_frame=True)
    st.stop()

# ==================== 이미지로 찾기 (설명 변환 · 검색 방향 설정) ====================
up_col, opt_col = st.columns([2.2, 1.8])
img_file = up_col.file_uploader("참고 이미지 (PNG · JPG · WEBP · BMP)", type=["png", "jpg", "jpeg", "webp", "bmp"], key="img_upload")
direction = opt_col.selectbox(
    "검색 방향 설정",
    list(image_understand.DIRECTIONS.keys()),
    format_func=lambda k: image_understand.DIRECTIONS[k],
    key="img_direction",
)
o1, o2 = opt_col.columns(2)
top_k = o1.selectbox("표시할 장면 수", [5, 10, 15], key="img_top_k")
use_ocr = o2.checkbox("이미지 글자(OCR) 읽기", value=True, key="img_use_ocr")
o3, o4 = opt_col.columns(2)
in_library = o3.checkbox("자료 보관함 함께 찾기", value=True, key="img_in_lib")
samples = sorted((Path(__file__).resolve().parent.parent / "data" / "clips").glob("*.png"))
use_sample = bool(samples) and o4.checkbox("샘플 스크린샷 시험", key="img_sample")

st.caption(f"선택한 방향: **{image_understand.DIRECTIONS[direction]}** — {image_understand.DIRECTION_HELP[direction]}")

img_input = img_file.getvalue() if img_file else (samples[0] if use_sample else None)
if img_input is None:
    st.info(
        "방송 스크린샷이나 외부 참고 사진(예: 청와대·국회·국기·도표 등)을 올리세요. "
        "이미지를 오브젝트·장면 설명 텍스트로 자동 변환하고, 선택한 검색 방향에 맞춰 장면 묘사 엔진과 말·자막 검색까지 연결합니다."
    )
    st.stop()

# 업로드 이미지가 바뀔 때마다 이미지→오브젝트 설명 변환 자동 갱신(캐시)
raw_bytes = img_input if isinstance(img_input, bytes) else Path(img_input).read_bytes()
img_sig = hashlib.sha1(raw_bytes).hexdigest()[:16] + f"|ocr={int(use_ocr)}"
if st.session_state.get("_img_analysis_sig") != img_sig:
    with st.spinner("이미지 분석 · 오브젝트·장면 설명 텍스트 변환 중…"):
        analysis = image_understand.describe_image(img_input, with_ocr=use_ocr)
    st.session_state["_img_analysis_sig"] = img_sig
    st.session_state["_img_analysis"] = analysis
    st.session_state["img_custom_desc"] = ""
    st.session_state["img_extra_kw"] = ""
else:
    analysis = st.session_state["_img_analysis"]

# 이미지 미리보기 + 자동 변환된 오브젝트·장면 설명 패널
p_left, p_right = st.columns([1.3, 2.7])
with p_left:
    st.image(img_input if isinstance(img_input, bytes) else str(img_input), caption="질의 이미지", width="stretch")

with p_right:
    with st.container(border=True):
        st.markdown("**이미지 → 오브젝트 · 장면 설명 변환 결과**")
        st.caption(f"자동 분석({analysis['elapsed_ms']:.0f}ms) · 구도: **{analysis['composition_ko']}**")
        if analysis["concepts"]:
            chips = " ".join(f"`{c['label']} {c['prob']:.2f}`" for c in analysis["concepts"])
            st.markdown("감지된 핵심 대상: " + chips)
        elif analysis["is_synthetic"]:
            st.warning("단순 도형·합성 그래픽으로 판정되었습니다. 아래에 직접 설명이나 키워드를 입력해 검색 방향을 지정할 수 있습니다.")
        if analysis["apple_tags"]:
            st.caption("세부 사물(Apple Vision): " + ", ".join(f"{t['ko']}({t['conf']:.2f})" for t in analysis["apple_tags"][:6]))
        if analysis["ocr_text"]:
            st.caption(f"이미지 속 글자(OCR): `{analysis['ocr_text'][:140]}`")
        st.info(f"자동 변환 설명: **{analysis['description_ko']}**" + (f"  |  추출 키워드: `{analysis['text_query']}`" if analysis["text_query"] else ""))

        e1, e2 = st.columns([2.2, 1.4])
        custom_desc = e1.text_input(
            "장면 묘사·오브젝트 설명 수정 (비우면 자동 변환 설명 사용)",
            key="img_custom_desc",
            placeholder=f"예: 청와대 외경 / 다양한 나라 국기 장면 (기본: {analysis['description_ko'][:34]})",
        )
        extra_kw = e2.text_input(
            "추가 말·자막 키워드(선택)",
            key="img_extra_kw",
            placeholder="예: 청와대, 국기, 예산",
        )

warm_models()
with st.spinner(f"{image_understand.DIRECTIONS[direction]} 실행 중…"):
    res = image_understand.search_by_image_guided(
        con,
        img_input,
        direction=direction,
        custom_desc=custom_desc,
        extra_text=extra_kw,
        top_k=top_k,
        video_ids=scope(),
        use_ocr=use_ocr,
        analysis=analysis,
    )

nf = res.get("noise_floor") or {}
extra_bits = []
if nf.get("top1_sem") is not None:
    extra_bits.append(f"1위 {nf['top1_sem']:.3f} · 중앙값 {nf.get('median_sem', 0):.3f}")
if res.get("text_query") and direction in ("auto", "image_to_text"):
    extra_bits.append(f"텍스트 키워드 `{res['text_query'][:28]}`")

status_banner(
    res,
    {
        "ok": "설정한 검색 방향에서 근거가 맞는 방송 구간을 찾았습니다.",
        "needs_review": "비슷한 참고 장면 후보입니다. 검색 방향을 바꾸거나 위 설명칸을 다듬어 보세요.",
        "no_match": "현재 검색 방향에서 일치하는 장면을 찾지 못했습니다. 검색 방향을 바꾸거나 설명 키워드를 입력해 보세요.",
    },
    extra=" · ".join(extra_bits),
)

if res.get("auto_reason"):
    st.caption(f"방향 판단 근거: {res['auto_reason']}")

rs = res.get("route_summary") or {}
if rs:
    with st.expander("사용된 검색 엔진별 결과 요약", expanded=False):
        r_cols = st.columns(len(rs))
        for col, (rname, rinfo) in zip(r_cols, rs.items()):
            col.metric(rname, f"{rinfo.get('n', 0)}건", f"{rinfo.get('status', '-')} · {rinfo.get('elapsed_ms', 0):.0f}ms",
                       delta_color="off", delta_arrow="off")
        if res.get("scene_query"):
            st.caption(f"장면 묘사 엔진 입력: `{res['scene_query'][:160]}`")
        if res.get("text_query"):
            st.caption(f"말·자막 엔진 입력: `{res['text_query'][:120]}`")

if in_library:
    hits = assets.search_assets_by_image(con, img_input if isinstance(img_input, bytes) else Path(img_input), top_k=4)
    if hits:
        with st.expander(f"내 자료 보관함의 비슷한 자료 {len(hits)}건", expanded=False):
            cols = st.columns(4)
            for col, h in zip(cols, hits):
                thumb = h["path"] if h["kind"] == "image" else h["meta"].get("thumb")
                if thumb:
                    col.image(thumb, width="stretch")
                col.caption(f"{h['title']} · {h['why']}" + (" · 강한 일치" if h["strong"] else ""))

img_label = img_file.name if img_file else "샘플 스크린샷"
handoff_q = (custom_desc.strip() or extra_kw.strip() or analysis["text_query"] or analysis["description_ko"])
hist_rec = record_search_once(
    con,
    "image_search",
    "image",
    f"[이미지·{image_understand.DIRECTIONS[direction].split(' ')[0]}] {img_label}",
    handoff_q,
    res,
    scope(),
)
render_work_action_bar(con, hist_rec, query=handoff_q, key_prefix="img")
if st.session_state.get("show_evidence_detail", True):
    render_evidence_summary_panel(res, key_prefix="img", expanded=False)

def _img_caption(r):
    if "dhash_sim" in r and r.get("dhash_sim"):
        return (
            f"원본 구간 **{tc(r['start'])} ~ {tc(r['end'])}** (대표 {tc(r.get('peak_pts', r['start']))}) · 종합 **{r['score']:.2f}** "
            f"(SigLIP2 {r.get('sem_sim', 0):.2f} · dHash {r.get('dhash_sim', 0):.2f} · 색감 {r.get('color_sim', 0):.2f})"
        )
    prov = r.get("provenance") or r.get("match_kind") or "시각·설명 변환"
    return f"원본 구간 **{tc(r['start'])} ~ {tc(r['end'])}** · 종합 **{r['score']:.2f}** · 경로: {prov}"

render_results(con, res, "img", show_frame=True, caption_fn=_img_caption)
