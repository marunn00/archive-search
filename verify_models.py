"""DGX Spark ↔ 로컬 대치 모델 허브 및 신규 기능(NLI·리랭커·RAG 강화·브리핑·ASR 진단) 실증 검수.

실행: .venv/bin/python verify_models.py
"""
import io
import json
import os
import sys
import zipfile

from common import connect, tc
import model_hub
import providers
import rag_store
import router


def check(name, cond, detail=""):
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        raise AssertionError(f"{name}: {detail}")


def main():
    con = connect()

    # 1. 10슬롯 모델 배치표 + Spark 프로필 전환 / 오프라인 폴백
    m_local = model_hub.get_model_matrix("local_balanced")
    m_hybrid = model_hub.get_model_matrix("spark_hybrid")
    slots = {s["slot"]: s for s in m_local["slots"]}
    check("M1. 10개 기능 슬롯 등록 및 로컬 캐시 확인",
          len(slots) == 10 and all(slots[k]["local_cached"] for k in ("text_embed", "evidence_verify", "rerank", "asr_transcribe", "sound_audio", "vision_ocr")),
          f"slots={len(slots)}, profile={m_local['profile']}")
    check("M2. Spark 하이브리드 슬롯 라우팅(27B 장문 / Flash-Next 고속) 및 미연결 폴백",
          model_hub.resolve_spark_model_for_slot("rag_briefing", "spark_hybrid") == "qwen3.8-27b"
          and model_hub.resolve_spark_model_for_slot("query_expand", "spark_hybrid") == "qwen3.8-flash-next"
          and all(s["runtime_mode"] != "spark_remote" for s in m_hybrid["slots"] if not m_hybrid["spark"]["has_api_key"]),
          f"has_key={m_hybrid['spark']['has_api_key']}")

    # 1b. 전문 모델 슬롯·프로바이더·Spark 레시피·오프라인 폴백
    for prof in ("local_balanced", "spark_specialist", "spark_hybrid", "commercial_sota", "spark_27b", "spark_flash"):
        check(f"M1b. 프로필 {prof} 등록 및 10슬롯 전문 모델 필드",
              prof in model_hub.MODEL_PROFILES
              and all(s.get("commercial_sota") and s.get("spark_specialist") and s.get("differentiator")
                      for s in model_hub.get_model_matrix(prof)["slots"])
              and len(model_hub.get_model_matrix(prof)["slots"]) == 10)

    status = providers.provider_status()
    ids = {p["id"] for p in status}
    check("M1c. 프로바이더 7종 상태(비밀값 비노출)",
          ids == {"spark", "gemini", "openai", "cohere", "twelvelabs", "elevenlabs", "upstage"}
          and all(set(p) == {"id", "name", "env_key", "configured", "role", "models"} and isinstance(p["configured"], bool) for p in status),
          f"configured={[p['id'] for p in status if p['configured']]}")

    saved = {p["env_key"]: os.environ.pop(p["env_key"], None) for p in status}
    try:
        offline = [
            providers.call_spark_chat("qwen3.8-27b", "s", "u"),
            providers.call_gemini_generate("s", "u"),
            providers.call_openai_chat("s", "u"),
            providers.call_cohere_rerank("q", ["a", "b"]),
            providers.build_twelvelabs_request("https://x/v.mp4"),
            providers.build_elevenlabs_request("https://x/a.mp3"),
            providers.build_upstage_ocr_request("https://x/i.png"),
        ]
        rr_off = model_hub.rerank_results_local("정신 응급 병상", router.unified_search(con, "정신 응급 병상", top_k=3)["results"],
                                                top_n=3, allow_remote=True, profile="commercial_sota")
        brief_off = model_hub.synthesize_rag_briefing("고령자 안부", router.unified_search(con, "고령자 안부", top_k=2)["results"],
                                                      top_n=2, allow_remote=True, profile="commercial_sota")
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    check("M1d. 키 미설정 시 어댑터 ok=False 및 로컬 폴백",
          all(o["ok"] is False and o["reason"] and "payload" in o for o in offline)
          and rr_off["model"] == model_hub.RERANK_LOCAL_MODEL
          and brief_off["provider_mode"] == "local_substitute",
          f"rerank={rr_off['provider_mode']} briefing={brief_off['provider_mode']}")

    recipes = providers.spark_deploy_recipes()
    need = {"id", "name", "stage", "hf_repo", "local_dir", "download_cmd", "swap_profile", "gpu_util", "differentiator", "notes"}
    check("M1e. Spark 배포 레시피(gpu_util <= 0.65)",
          len(recipes) >= 9 and all(need <= set(r) and r["gpu_util"] <= 0.65 and "hf download" in r["download_cmd"]
                                    and r["swap_profile"].startswith("sudo llm-swap") for r in recipes),
          f"recipes={len(recipes)} max_util={max(r['gpu_util'] for r in recipes)}")

    # 2. 로컬 NLI 근거·상충 검증 (mDeBERTa-XNLI)
    res_kospi = router.unified_search(con, "주식 시장이 크게 떨어졌다", top_k=5)
    nli_pos = model_hub.verify_results_nli("주식 시장이 크게 떨어졌다", res_kospi["results"], top_n=3)
    top_sent = res_kospi["results"][0]["headline_sentence"]
    pair_scores = model_hub.score_nli_pairs([
        (top_sent, "주식 시장이 크게 떨어졌다"),
        (top_sent, "한국 축구 대표팀이 월드컵에서 우승했다"),
    ])
    check("M3. 로컬 NLI 근거 검증(mDeBERTa-XNLI) — 관련 질의 일치도 > 무관 질의 일치도",
          len(nli_pos["items"]) == 3
          and pair_scores[0]["entailment"] > pair_scores[1]["entailment"]
          and nli_pos["items"][0]["verdict"] != "상충·무관 의심",
          f"rel_ent={pair_scores[0]['entailment']:.3f} vs unrel_ent={pair_scores[1]['entailment']:.3f}, "
          f"verdict={nli_pos['items'][0]['verdict']} ({nli_pos['elapsed_ms']}ms)")

    # 3. 로컬 교차 인코더 정밀 재정렬 (bge-reranker-v2-m3)
    res_med = router.unified_search(con, "정신 응급 병상", top_k=5)
    rr = model_hub.rerank_results_local("정신 응급 병상", res_med["results"], top_n=5)
    top_rr = rr["results"][0]
    check("M4. 로컬 정밀 재정렬(bge-reranker-v2-m3) — 원본 점수 보존 및 1위 정합",
          0.0 <= top_rr["rerank_score"] <= 1.0
          and top_rr["orig_score"] is not None
          and "정신" in top_rr["headline_sentence"],
          f"score={top_rr['rerank_score']} orig_rank={top_rr['orig_rank']} ({rr['elapsed_ms']}ms)")

    # 4. 질의 확장 플래너 (Spark Flash-Next 페이로드 + 로컬 발음유사 대치)
    exp = model_hub.expand_query(con, "소방관 오인 출동", allow_remote=False, profile="spark_hybrid")
    check("M5. 질의 확장 플래너(로컬 대치 + Spark 페이로드 규격)",
          exp["provider_mode"] == "local_substitute"
          and "수방관" in exp["phonetic_candidates"].get("소방관", [])
          and exp["spark_payload_preview"]["model"] == "qwen3.8-flash-next",
          f"phonetic={exp['phonetic_candidates']} target={exp['target_spark_model']}")

    # 5. RAG 청크 강화 + .ragpack.zip 매니페스트 모델 프로필
    chunks = rag_store.build_rag_chunks(con, ["yt_XdZw5TZq1Z8"])
    check("M6a. RAG 청크 강화 메타데이터(retrieval_text·topic_tags·enrichment_source)",
          len(chunks) > 100
          and all(c.get("retrieval_text") and c.get("enrichment_source") == "local_deterministic_v1" for c in chunks[:10]),
          f"chunks={len(chunks)} sample={chunks[0]['retrieval_text'][:55]}")

    pack = rag_store.export_ragpack_zip(con, ["yt_XdZw5TZq1Z8"])
    with zipfile.ZipFile(io.BytesIO(pack), "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    check("M6b. .ragpack.zip 매니페스트 model_profile 보존",
          len(manifest.get("model_profile", {}).get("slots", [])) == 10,
          f"profile={manifest.get('model_profile', {}).get('profile')}")

    # 6. 타임코드 강제 인용 RAG 브리핑 (qwen3.8-27b 262K 로컬 대치)
    res_old = router.unified_search(con, "고령자 안부", top_k=3)
    brief = model_hub.synthesize_rag_briefing("고령자 안부", res_old["results"], top_n=3, verify_nli=True)
    expected_tc0 = f"{tc(res_old['results'][0]['start'])}~{tc(res_old['results'][0]['end'])}"
    check("M7. 근거 기반 RAG 브리핑 — 코드 계산 타임코드 일치 + Spark 27B 페이로드",
          brief["citations"]
          and brief["citations"][0]["timecode"] == expected_tc0
          and expected_tc0 in brief["briefing_md"]
          and brief["spark_payload_preview"]["model"] == "qwen3.8-27b",
          f"cites={len(brief['citations'])} tc0={expected_tc0} ({brief['elapsed_ms']}ms)")

    # 7. ASR 사후 진단 (읽기 전용, 원본 segment 불변)
    seg_before = con.execute("SELECT COUNT(*) FROM segment").fetchone()[0]
    diag = model_hub.diagnose_asr_segments(con)
    seg_after = con.execute("SELECT COUNT(*) FROM segment").fetchone()[0]
    check("M8. ASR 환각·오인식 사후 진단(원본 불변)",
          seg_before == seg_after
          and diag["read_only_raw"] is True
          and diag["counts"]["hallucinations"] >= 1,
          f"scanned={diag['scanned_segments']} counts={diag['counts']} ({diag['elapsed_ms']}ms)")

    print("\nALL MODEL HUB CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nMODEL VERIFICATION FAILED: {e}", file=sys.stderr)
        sys.exit(1)
