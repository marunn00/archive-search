"""RAG·색인 저장소: 저장 건전성 검수 · 자동 보완 · RAG 청크/이식형 패키지(v2) 내보내기 · 팀원 패키지 병합."""
import streamlit as st

import model_hub
import providers
import rag_store
from ui.state import get_con, scope

con = get_con()
st.title("RAG·색인 저장소")
audit = rag_store.audit_storage(con)
if audit["healthy"]:
    st.success(f"저장 상태 정상 · DB {audit['db_size_mb']} MB · 무결성 오류 0건")
else:
    st.warning("보완이 필요합니다: " + " / ".join(audit["issues"]))

c = audit["counts"]
r1 = st.columns(5)
r1[0].metric("원본 세그먼트", f"{c['segments']:,}", f"화면 글자 {c['ocr_segments']:,}", delta_color="off", delta_arrow="off")
r1[1].metric("온전한 문장", f"{c['sentences']:,}", f"매핑 {audit['coverage']['sent_map_pct']}%", delta_color="off", delta_arrow="off")
r1[2].metric("문장 의미 벡터", f"{c['seg_vecs']:,}", f"{audit['coverage']['seg_vec_pct']}%", delta_color="off", delta_arrow="off")
r1[3].metric("7축 개체", f"{c['entities']:,}", f"축별 벡터 {c['facet_vecs']}", delta_color="off", delta_arrow="off")
r1[4].metric("자료 보관함", f"{c['assets']}건")
r2 = st.columns(5)
r2[0].metric("키프레임", f"{c['keyframes']:,}", f"{c['visual_videos']}편", delta_color="off", delta_arrow="off")
r2[1].metric("컷·장면 태그", f"{c['shots']:,}", f"태그 {c['scene_tags']:,}", delta_color="off", delta_arrow="off")
r2[2].metric("음향 지문", f"{c['audio_fps']:,}", f"{c['audio_videos']}편", delta_color="off", delta_arrow="off")
r2[3].metric("소리 임베딩 창", f"{c['audio_emb']:,}", f"{c['sound_videos']}편", delta_color="off", delta_arrow="off")
r2[4].metric("소리 이벤트", f"{c['sound_events']:,}", "말소리 제외", delta_color="off", delta_arrow="off")

if st.button("누락 색인·문장·7축 개체·벡터 자동 보완", type="primary"):
    with st.status("저장소 동기화·보완 중…", expanded=True) as s:
        rep = rag_store.repair_and_sync(con, log=s.write)
        s.update(label=f"완료 ({rep['seconds']}초)", state="complete")
    st.rerun()

st.divider()
st.subheader("내보내기")
st.caption(
    "• **RAG 청크 JSONL**: 온전한 문장 + 앞뒤 문맥 + 7축 개체 + 그 시간대의 소리 이벤트·장면 라벨 + 원본 타임코드\n"
    "• **이식용 .ragpack.zip (v2)**: 텍스트 계층 + 키프레임(벡터·썸네일)·컷·장면 태그·소리 이벤트·소리 임베딩, 모든 파일 SHA-256 검증. "
    "받는 쪽은 재임베딩 없이 바로 병합(음향 지문만 재색인 필요)\n"
    "• **SQLite 백업**: 음향 지문·보관함 포함 전체 스냅샷"
)
e1, e2, e3 = st.columns(3)
if e1.button("RAG 청크 JSONL 준비", width="stretch"):
    st.session_state["rag_jsonl_bytes"] = rag_store.export_rag_jsonl(con, scope()).encode("utf-8")
if st.session_state.get("rag_jsonl_bytes"):
    e1.download_button("rag_chunks.jsonl 받기", st.session_state["rag_jsonl_bytes"], file_name="rag_chunks.jsonl",
                       mime="application/x-ndjson", width="stretch")
if e2.button("이식용 .ragpack.zip 준비", width="stretch"):
    with st.spinner("SHA-256 해시·임베딩·썸네일 패키징 중…"):
        st.session_state["ragpack_bytes"] = rag_store.export_ragpack_zip(con, scope())
if st.session_state.get("ragpack_bytes"):
    e2.download_button(f"archive.ragpack.zip 받기 ({len(st.session_state['ragpack_bytes']) / 1e6:.1f} MB)",
                       st.session_state["ragpack_bytes"], file_name="archive.ragpack.zip", mime="application/zip", width="stretch")
if e3.button("SQLite DB 백업 준비", width="stretch"):
    st.session_state["db_backup_bytes"] = rag_store.backup_sqlite_bytes(con)
if st.session_state.get("db_backup_bytes"):
    e3.download_button("archive_backup.db 받기", st.session_state["db_backup_bytes"], file_name="archive_backup.db", width="stretch")

st.divider()
st.subheader("팀원 패키지 병합 (재임베딩 0회)")
up = st.file_uploader(".ragpack.zip (v1·v2)", type=["zip"], key="pack_upload")
if up and st.button("무결성 검증 후 병합", width="stretch"):
    with st.status("SHA-256 검증 및 병합 중…", expanded=True) as s:
        try:
            info = rag_store.import_ragpack_zip(con, up.getvalue(), log=s.write)
            s.update(label=f"병합 완료: 영상 {info['media']}편, 문장 {info['sentences']}개 ({info['seconds']}초)", state="complete")
            st.rerun()
        except Exception as e:
            s.update(label="병합 실패", state="error")
            st.error(str(e))

st.divider()
st.subheader("모델 역할 배치 · DGX Spark ↔ 로컬 대치")
_profiles = list(model_hub.MODEL_PROFILES)
_sel = st.selectbox(
    "미리 볼 프로필", _profiles, key="stor_profile",
    index=_profiles.index("spark_specialist") if "spark_specialist" in _profiles else 0,
    format_func=lambda k: (model_hub.MODEL_PROFILES[k].get("label", k)
                           if isinstance(model_hub.MODEL_PROFILES[k], dict) else k),
)
matrix = model_hub.get_model_matrix(_sel)
spark_state = "API 키 연결됨" if matrix["spark"]["has_api_key"] else "오프라인 로컬 대치 (SPARK_API_KEY 미설정)"
st.caption(f"미리보기 프로필: **{matrix['profile_meta']['label']}** · Spark 상태: {spark_state}")
st.dataframe(
    [
        {
            "영역": s["area"],
            "기능": s["title"],
            "상용 SOTA": s["commercial_sota"],
            "DGX Spark 특화": s["spark_specialist"],
            "현재 로컬 대치": s["local_substitute"],
            "차별점": s["differentiator"],
            "캐시": "준비됨" if s["local_cached"] else "미설치",
            "모드": s["runtime_mode"],
        }
        for s in matrix["slots"]
    ],
    width="stretch",
    hide_index=True,
)

st.subheader("연결된 프로바이더")
_prov = providers.provider_status()
st.dataframe(
    [
        {
            "프로바이더": p["name"],
            "상태": "연결됨" if p["configured"] else "키 없음",
            "환경변수": p["env_key"],
            "역할": p["role"],
            "모델": ", ".join(p["models"]) if isinstance(p["models"], (list, tuple)) else str(p["models"]),
        }
        for p in _prov
    ],
    width="stretch",
    hide_index=True,
)

with st.expander("DGX Spark 특화 모델 다운로드·교체 레시피", expanded=False):
    st.caption("명령은 Spark 본체 터미널에서 실행합니다. 각 코드 블록 오른쪽 위 복사 버튼으로 복사하세요.")
    for rc in providers.spark_deploy_recipes():
        st.markdown(f"**{rc['name']}** · `{rc['stage']}` · `{rc['hf_repo']}`")
        st.caption(f"차별점: {rc['differentiator']} · GPU 점유 {rc['gpu_util']} · 저장 위치 `{rc['local_dir']}`"
                   + (f" · {rc['notes']}" if rc.get("notes") else ""))
        st.code(rc["download_cmd"], language="bash")
        if rc.get("swap_profile"):
            st.code(rc["swap_profile"], language="bash")

st.subheader("음성(ASR) 환각·오인식 사후 진단 (원본 불변)")
st.caption("원본 자막·음성 테이블(segment)을 건드리지 않고 반복 환각과 별칭·오인식 검수 후보만 추출합니다.")
if st.button("ASR 사후 진단 실행 (읽기 전용)", key="asr_diag_btn"):
    st.session_state["asr_diag"] = model_hub.diagnose_asr_segments(con, scope())
diag = st.session_state.get("asr_diag")
if diag:
    dc = diag["counts"]
    st.info(
        f"총 {diag['scanned_segments']:,}개 구간 점검 ({diag['elapsed_ms']}ms) · "
        f"반복 환각 {dc['hallucinations']}건 · 초단문 잡음 {dc['noisy_fragments']}건 · 오인식 후보 {dc['typo_candidates']}건"
    )
    if diag["hallucinations"]:
        st.dataframe(diag["hallucinations"], width="stretch", hide_index=True)
    if diag["typo_candidates"]:
        st.dataframe(diag["typo_candidates"][:20], width="stretch", hide_index=True)
