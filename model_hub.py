"""모델 역할 레지스트리 및 DGX Spark ↔ 로컬 대치 실행 허브.

원칙:
1) 실제 구현·검수는 외부 API 키나 원격 서버 없이 로컬 캐시 모델과 결정론 엔진으로 즉시 동작한다.
2) DGX Spark(OpenAI 호환 /v1, qwen3.8-27b 262K / qwen3.8-flash-next 125B MoE FP4)는
   환경 변수(SPARK_API_KEY, ARCHIVE_MODEL_PROFILE)만 설정하면 동일 인터페이스로 즉시 전환되며,
   미연결·오류 시 로컬 대치 모델로 안전하게 폴백한다.
3) 원본 테이블(media·segment·asset)은 절대 수정하지 않으며, 타임코드는 반드시 저장된 구간에서 코드로 계산한다.
"""
from __future__ import annotations

import copy
import math
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests

from common import FACET_META, tc
import index
import providers
import router
import search as text_search

HF_HUB_DIR = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"

DEFAULT_SPARK_BASE_URL = "https://spark-b451.tail93f700.ts.net/v1"
SPARK_MODELS = {
    "qwen3.8-27b": {
        "api_model": "qwen3.8-27b",
        "context_window": 262144,
        "strength": "262K 장문 컨텍스트 · 다중 클립 근거 대조 · 상충/부재 심층 추론 (공용일 포함 상시 가용)",
    },
    "qwen3.8-flash-next": {
        "api_model": "qwen3.8-flash-next",
        "hf_name": "Qwen3.8-Flash-Next-FP4-Local",
        "context_window": 131072,
        "gpu_memory_utilization_max": 0.65,
        "strength": "125B MoE NVIDIA FP4 고속 추론 · 구조화 JSON 질의 분해 · 대량 RAG 청크/ASR 보정 제안",
    },
}

MODEL_PROFILES = {
    "spark_specialist": {
        "label": "DGX Spark 전문 모델 (슬롯별 카테고리 특화)",
        "desc": "슬롯마다 Qwen3-VL·Qwen3-ASR·BGE-M3·Audio-Flamingo 등 전문 오픈 가중치를 배치하고 미연결 시 로컬로 대치합니다.",
        "remote_enabled": True,
    },
    "commercial_sota": {
        "label": "상용 SOTA API (Gemini·Cohere·OpenAI·TwelveLabs·ElevenLabs·Upstage)",
        "desc": "키가 설정된 상용 API를 슬롯별로 사용하고 미설정·오류 시 로컬로 대치합니다.",
        "remote_enabled": True,
    },
    "local_balanced": {
        "label": "로컬 대치 기본 (오프라인·저지연)",
        "desc": "현재 PC의 로컬 모델과 결정론 엔진으로 모든 기능을 즉시 실행합니다(원격 호출 0회).",
        "remote_enabled": False,
    },
    "spark_hybrid": {
        "label": "DGX Spark 하이브리드 (27B 장문 + Flash-Next 고속)",
        "desc": "고속 작업은 qwen3.8-flash-next, 장문 추론·검증은 qwen3.8-27b로 보내고 미연결 시 로컬로 대치합니다.",
        "remote_enabled": True,
    },
    "spark_27b": {
        "label": "DGX Spark 공용 27B (262K 장문 중심)",
        "desc": "공용 모델 qwen3.8-27b를 LLM 슬롯에 연결하고 감각/임베딩은 로컬을 유지합니다.",
        "remote_enabled": True,
    },
    "spark_flash": {
        "label": "DGX Spark Flash-Next 125B MoE (팀 전용일 고속)",
        "desc": "팀5 전용일에 qwen3.8-flash-next(FP4 MoE)를 중심으로 고속 배치·질의 확장을 수행합니다.",
        "remote_enabled": True,
    },
}

NLI_LOCAL_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
RERANK_LOCAL_MODEL = "BAAI/bge-reranker-v2-m3"
LOCAL_LLM_OPTIONAL = "mlx-community/gemma-4-12B-it-OptiQ-4bit"

# 기능 지점별(검색·RAG 저장·음성·텍스트·시각) 모델 역할 배치표
TASK_SLOTS: tuple[dict[str, Any], ...] = (
    {
        "slot": "text_embed",
        "area": "텍스트 검색",
        "title": "의미 임베딩 색인·질의",
        "spark_model": "로컬 유지 (지연·보안 최적)",
        "spark_strength": "원격 전송 없이 12ms 로컬 검색 유지; 100문항+ 평가셋 확보 후 bge-m3 등 재검토",
        "local_substitute": index.EMB_MODEL,
        "local_alternatives": ["BAAI/bge-m3", "nlpai-lab/KURE-v1", "Qwen/Qwen3-Embedding-0.6B"],
        "cache_repo": index.EMB_MODEL,
        "mode": "active_local",
    },
    {
        "slot": "evidence_verify",
        "area": "검색 검증",
        "title": "근거 일치·상충 판정 (NLI)",
        "spark_model": "qwen3.8-27b",
        "spark_strength": "262K 장문 추론으로 다중 클립 근거 대조·부재/모순 정밀 판정",
        "local_substitute": NLI_LOCAL_MODEL,
        "local_alternatives": [LOCAL_LLM_OPTIONAL],
        "cache_repo": NLI_LOCAL_MODEL,
        "mode": "local_substitute",
    },
    {
        "slot": "rerank",
        "area": "검색 정밀도",
        "title": "상위 후보 교차 인코더 재정렬",
        "spark_model": "qwen3.8-flash-next",
        "spark_strength": "125B MoE 고속 리스트와이즈 재정렬 (복합 질의 상위 순위 정밀화)",
        "local_substitute": RERANK_LOCAL_MODEL,
        "local_alternatives": ["Qwen/Qwen3-Reranker-0.6B"],
        "cache_repo": RERANK_LOCAL_MODEL,
        "mode": "local_substitute",
    },
    {
        "slot": "query_expand",
        "area": "텍스트·질의",
        "title": "자연어 의도 분해·7축/별칭 확장",
        "spark_model": "qwen3.8-flash-next",
        "spark_strength": "고속 구조화 JSON 추출로 복합 자연어를 7축·제외어·동의어로 분해",
        "local_substitute": "Kiwi + 7축·별칭·발음유사 결정론 플래너",
        "local_alternatives": [LOCAL_LLM_OPTIONAL],
        "cache_repo": LOCAL_LLM_OPTIONAL,
        "mode": "local_substitute",
    },
    {
        "slot": "rag_enrich",
        "area": "RAG 저장",
        "title": "RAG 청크 강화·메타데이터 생성",
        "spark_model": "qwen3.8-flash-next",
        "spark_strength": "대량 문장 청크의 주제 태그·검색용 요약문 고속 일괄 생성",
        "local_substitute": "결정론 7축·소리·장면 합성 강화기 (retrieval_text·topic_tags)",
        "local_alternatives": [LOCAL_LLM_OPTIONAL],
        "cache_repo": None,
        "mode": "local_substitute",
    },
    {
        "slot": "rag_briefing",
        "area": "RAG 활용",
        "title": "장문 아카이브 근거 브리핑",
        "spark_model": "qwen3.8-27b",
        "spark_strength": "262,144 토큰 컨텍스트로 수 시간 분량 클립을 교차 종합·요약",
        "local_substitute": "결정론 타임코드 강제 인용 브리핑 + mDeBERTa-XNLI 검증",
        "local_alternatives": [LOCAL_LLM_OPTIONAL],
        "cache_repo": NLI_LOCAL_MODEL,
        "mode": "local_substitute",
    },
    {
        "slot": "asr_transcribe",
        "area": "음성(ASR)",
        "title": "방송 음성 받아쓰기",
        "spark_model": "로컬 전용 (Apple Silicon MLX)",
        "spark_strength": "원본 영상 오디오의 외부 반출 없는 로컬 고속 전사",
        "local_substitute": "mlx-community/whisper-large-v3-turbo",
        "local_alternatives": [],
        "cache_repo": "mlx-community/whisper-large-v3-turbo",
        "mode": "active_local",
    },
    {
        "slot": "asr_postcheck",
        "area": "음성(ASR)",
        "title": "환각·오인식 사후 진단 (원본 불변)",
        "spark_model": "qwen3.8-flash-next",
        "spark_strength": "방송 고유명사·전문용어 오인식 문맥 교정안 대량 제안(파생 전용)",
        "local_substitute": "압축률·고유어 환각 필터 + 발음유사(sound_alike) 오인식 진단기",
        "local_alternatives": [LOCAL_LLM_OPTIONAL],
        "cache_repo": None,
        "mode": "local_substitute",
    },
    {
        "slot": "sound_audio",
        "area": "소리·음원",
        "title": "소리 이벤트·유사음·음향 지문",
        "spark_model": "로컬 전용 (특화 오디오 인코더)",
        "spark_strength": "파형 기반 1초 오차 위치 특정과 박수·음악·정적 분류는 전용 모델이 최적",
        "local_substitute": "MIT/ast-finetuned-audioset + laion/clap-htsat-unfused + Constellation FP",
        "local_alternatives": [],
        "cache_repo": "laion/clap-htsat-unfused",
        "mode": "active_local",
    },
    {
        "slot": "vision_ocr",
        "area": "시각·화면 글자",
        "title": "키프레임·장면 묘사·하단 자막 OCR",
        "spark_model": "로컬 전용 (시각 인코더 + Apple Vision)",
        "spark_strength": "프레임 단위 시각 임베딩·얼굴 수·한국어 OCR은 로컬 처리 후 텍스트만 LLM 연계",
        "local_substitute": "google/siglip2-base-patch16-224 + Apple Vision (ocrmac)",
        "local_alternatives": [],
        "cache_repo": "google/siglip2-base-patch16-224",
        "mode": "active_local",
    },
)


_SPECIALISTS: dict[str, dict[str, str]] = {
    "text_embed": {
        "commercial_sota": "Gemini Embedding 2",
        "spark_specialist": "BGE-M3 (밀집·희소·다중벡터)",
        "differentiator": "다국어 통합 임베딩으로 한국어 의미 검색 재현율 향상",
    },
    "evidence_verify": {
        "commercial_sota": "Gemini 2.5 Pro",
        "spark_specialist": "Qwen3.8-27B 262K",
        "differentiator": "장문 컨텍스트에서 다중 클립 상충·부재 판정",
    },
    "rerank": {
        "commercial_sota": "Cohere Rerank 3.5",
        "spark_specialist": "BGE-M3 + bge-reranker-v2-m3",
        "differentiator": "다국어 교차 인코더 재정렬로 상위 순위 정밀화",
    },
    "query_expand": {
        "commercial_sota": "OpenAI GPT-4.1",
        "spark_specialist": "Qwen3.8-Flash-Next 125B MoE FP4",
        "differentiator": "구조화 JSON 질의 분해 고속 처리",
    },
    "rag_enrich": {
        "commercial_sota": "Gemini 2.5 Pro",
        "spark_specialist": "Qwen3.8-Flash-Next 125B MoE FP4",
        "differentiator": "대량 청크 태그·요약 일괄 생성",
    },
    "rag_briefing": {
        "commercial_sota": "Gemini 2.5 Pro",
        "spark_specialist": "Qwen3.8-27B 262K",
        "differentiator": "수 시간 분량 클립 교차 종합 후 타임코드 코드 검증",
    },
    "asr_transcribe": {
        "commercial_sota": "ElevenLabs Scribe v2/v3",
        "spark_specialist": "Qwen3-ASR-1.7B + pyannote Community-1",
        "differentiator": "화자 분리·단어 단위 타임스탬프 전사",
    },
    "asr_postcheck": {
        "commercial_sota": "OpenAI GPT-4.1",
        "spark_specialist": "Qwen3.8-Flash-Next 125B MoE FP4",
        "differentiator": "고유명사·전문용어 오인식 교정안 대량 제안",
    },
    "sound_audio": {
        "commercial_sota": "TwelveLabs Marengo 3.5",
        "spark_specialist": "Audio-Flamingo-Next",
        "differentiator": "소리 이벤트·음악 이해와 영상 연계 검색",
    },
    "vision_ocr": {
        "commercial_sota": "Upstage Document Parse",
        "spark_specialist": "Qwen3-VL-8B + PP-OCRv5 + PaddleOCR-VL",
        "differentiator": "장면 이해와 한국어 화면 글자·표 파싱",
    },
}

TASK_SLOTS = tuple({**s, **_SPECIALISTS[s["slot"]]} for s in TASK_SLOTS)


def active_profile(profile: str | None = None) -> str:
    p = (profile or os.environ.get("ARCHIVE_MODEL_PROFILE") or "local_balanced").strip()
    return p if p in MODEL_PROFILES else "local_balanced"


def spark_config() -> dict[str, Any]:
    """환경 변수에서 DGX Spark 연결 설정을 읽는다(API 키는 절대 코드·로그에 기록하지 않음)."""
    base_url = (os.environ.get("SPARK_BASE_URL") or DEFAULT_SPARK_BASE_URL).strip().rstrip("/")
    api_key = (os.environ.get("SPARK_API_KEY") or "").strip()
    return {
        "base_url": base_url,
        "has_api_key": bool(api_key),
        "models": list(SPARK_MODELS.keys()),
    }


def is_repo_cached(repo_id: str | None) -> bool:
    if not repo_id:
        return True
    folder = HF_HUB_DIR / ("models--" + repo_id.replace("/", "--"))
    if not folder.exists():
        return False
    snaps = folder / "snapshots"
    return snaps.exists() and any(snaps.iterdir())


def resolve_spark_model_for_slot(slot: str, profile: str | None = None) -> str | None:
    prof = active_profile(profile)
    if prof in ("local_balanced", "commercial_sota"):
        return None
    slot_info = next((s for s in TASK_SLOTS if s["slot"] == slot), None)
    if not slot_info or slot_info["mode"] == "active_local":
        return None
    if prof == "spark_27b":
        return "qwen3.8-27b"
    if prof == "spark_flash":
        return "qwen3.8-flash-next"
    # spark_hybrid, spark_specialist
    return slot_info["spark_model"] if slot_info["spark_model"] in SPARK_MODELS else "qwen3.8-27b"


def get_model_matrix(profile: str | None = None) -> dict[str, Any]:
    """전체 10개 기능 슬롯의 DGX Spark 대상 ↔ 로컬 대치 현황을 반환한다."""
    prof = active_profile(profile)
    scfg = spark_config()
    rows = []
    for s in TASK_SLOTS:
        cached = is_repo_cached(s["cache_repo"])
        spark_target = resolve_spark_model_for_slot(s["slot"], prof)
        using_remote = bool(spark_target and scfg["has_api_key"] and MODEL_PROFILES[prof]["remote_enabled"])
        rows.append({
            "slot": s["slot"],
            "area": s["area"],
            "title": s["title"],
            "spark_model": s["spark_model"],
            "spark_strength": s["spark_strength"],
            "commercial_sota": s["commercial_sota"],
            "spark_specialist": s["spark_specialist"],
            "differentiator": s["differentiator"],
            "local_substitute": s["local_substitute"],
            "local_cached": cached,
            "runtime_mode": "spark_remote" if using_remote else ("active_local" if s["mode"] == "active_local" else "local_substitute"),
            "active_model": spark_target if using_remote else s["local_substitute"],
        })
    return {
        "profile": prof,
        "profile_meta": MODEL_PROFILES[prof],
        "spark": scfg,
        "slots": rows,
    }


def build_spark_payload(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """DGX Spark OpenAI 호환(/v1/chat/completions) 요청 페이로드를 생성한다."""
    api_model = SPARK_MODELS.get(model_name, {}).get("api_model", model_name)
    return {
        "model": api_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def call_spark_chat(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.1,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """SPARK_API_KEY가 있을 때만 DGX Spark /v1/chat/completions를 호출한다. 미설정·오류 시 ok=False 반환."""
    api_key = (os.environ.get("SPARK_API_KEY") or "").strip()
    base_url = (os.environ.get("SPARK_BASE_URL") or DEFAULT_SPARK_BASE_URL).strip().rstrip("/")
    payload = build_spark_payload(model_name, system_prompt, user_prompt, max_tokens=max_tokens, temperature=temperature)
    if not api_key:
        return {"ok": False, "reason": "SPARK_API_KEY 미설정(로컬 대치 실행)", "payload": payload}
    t0 = time.time()
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return {
            "ok": True,
            "model": payload["model"],
            "text": text,
            "usage": data.get("usage", {}),
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }
    except Exception as exc:
        return {"ok": False, "reason": f"Spark 호출 실패({type(exc).__name__})", "payload": payload}


# ==================== 1. 로컬 NLI 근거·상충 검증 (qwen3.8-27b 대치) ====================


@lru_cache(maxsize=1)
def _nli_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    local_only = is_repo_cached(NLI_LOCAL_MODEL)
    tok = AutoTokenizer.from_pretrained(NLI_LOCAL_MODEL, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_LOCAL_MODEL, local_files_only=local_only)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tok, model, device


def score_nli_pairs(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    """(premise, hypothesis) 쌍 목록에 대해 entailment/neutral/contradiction 확률을 계산한다."""
    if not pairs:
        return []
    import torch

    tok, model, device = _nli_model()
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    premises = [p for p, _ in pairs]
    hyps = [h for _, h in pairs]
    enc = tok(premises, hyps, padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
    out = []
    for row in probs:
        d = {id2label.get(i, str(i)): round(float(val), 4) for i, val in enumerate(row)}
        out.append({
            "entailment": d.get("entailment", 0.0),
            "neutral": d.get("neutral", 0.0),
            "contradiction": d.get("contradiction", 0.0),
        })
    return out


def _nli_verdict(scores: dict[str, float]) -> str:
    ent = scores["entailment"]
    con = scores["contradiction"]
    if con >= 0.55 and con > ent:
        return "상충·무관 의심"
    if ent >= 0.45:
        return "근거 일치"
    if ent >= 0.18:
        return "부분 근거"
    return "근거 약함"


def verify_results_nli(
    query: str,
    results: list[dict[str, Any]],
    top_n: int = 5,
    allow_remote: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    """상위 검색 결과의 대표 문장이 질문의 근거가 되는지 로컬 NLI(mDeBERTa-XNLI)로 검증한다."""
    t0 = time.time()
    subset = results[: max(0, int(top_n))]
    target_spark = resolve_spark_model_for_slot("evidence_verify", profile) or "qwen3.8-27b"
    if not subset:
        return {
            "model": NLI_LOCAL_MODEL,
            "provider_mode": "local_substitute",
            "target_spark_model": target_spark,
            "items": [],
            "summary": {"supported": 0, "partial": 0, "weak_or_conflict": 0},
            "elapsed_ms": 0.0,
        }

    pairs = []
    for r in subset:
        premise = " ".join(x for x in (r.get("headline_sentence", ""), r.get("text", "")) if x).strip()
        if not premise:
            premise = r.get("title", "")
        pairs.append((premise[:600], query.strip()))

    scores_list = score_nli_pairs(pairs)
    items = []
    counts = {"supported": 0, "partial": 0, "weak_or_conflict": 0}
    for rank, (r, sc) in enumerate(zip(subset, scores_list), 1):
        verdict = _nli_verdict(sc)
        if verdict == "근거 일치":
            counts["supported"] += 1
        elif verdict == "부분 근거":
            counts["partial"] += 1
        else:
            counts["weak_or_conflict"] += 1
        items.append({
            "rank": rank,
            "video_id": r.get("video_id", ""),
            "title": r.get("title", ""),
            "start": float(r.get("start", 0.0)),
            "end": float(r.get("end", 0.0)),
            "timecode": f"{tc(r.get('start', 0.0))}~{tc(r.get('end', 0.0))}",
            "headline_sentence": r.get("headline_sentence", ""),
            "verdict": verdict,
            **sc,
        })

    return {
        "model": NLI_LOCAL_MODEL,
        "provider_mode": "local_substitute",
        "target_spark_model": target_spark,
        "remote_requested": bool(allow_remote),
        "items": items,
        "summary": counts,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }


# ==================== 2. 로컬 교차 인코더 정밀 재정렬 (qwen3.8-flash-next 대치) ====================


@lru_cache(maxsize=1)
def _reranker_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    local_only = is_repo_cached(RERANK_LOCAL_MODEL)
    tok = AutoTokenizer.from_pretrained(RERANK_LOCAL_MODEL, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(RERANK_LOCAL_MODEL, local_files_only=local_only)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tok, model, device


def rerank_results_local(
    query: str,
    results: list[dict[str, Any]],
    top_n: int = 10,
    allow_remote: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    """검색 상위 후보를 재정렬한다. commercial_sota+Cohere 키가 있으면 Cohere Rerank 3.5, 아니면 로컬 bge-reranker-v2-m3."""
    t0 = time.time()
    if len(results) <= 1:
        return {
            "model": RERANK_LOCAL_MODEL,
            "provider_mode": "local_substitute",
            "target_spark_model": "qwen3.8-flash-next",
            "results": copy.deepcopy(results),
            "elapsed_ms": 0.0,
        }
    import torch

    head = copy.deepcopy(results[: max(1, int(top_n))])
    tail = copy.deepcopy(results[len(head):])
    docs = [
        (r.get("headline_sentence") or r.get("text") or r.get("title") or "")[:600]
        for r in head
    ]
    if allow_remote and active_profile(profile) == "commercial_sota":
        remote = providers.call_cohere_rerank(query, docs, top_n=len(docs))
        if remote.get("ok") and len(remote["results"]) == len(docs):
            for item in remote["results"]:
                r = head[item["index"]]
                r["orig_rank"] = item["index"] + 1
                r["orig_score"] = r.get("score")
                r["rerank_score"] = round(item["score"], 4)
                r["rerank_model"] = remote["model"]
            head.sort(key=lambda x: x["rerank_score"], reverse=True)
            return {
                "model": remote["model"],
                "provider_mode": "commercial_remote",
                "target_spark_model": "qwen3.8-flash-next",
                "results": head + tail,
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }
    tok, model, device = _reranker_model()
    enc = tok([query] * len(docs), docs, padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits.view(-1).detach().cpu().tolist()
    for orig_rank, (r, logit) in enumerate(zip(head, logits), 1):
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(logit)))))
        r["orig_rank"] = orig_rank
        r["orig_score"] = r.get("score")
        r["rerank_score"] = round(prob, 4)
        r["rerank_model"] = RERANK_LOCAL_MODEL
    head.sort(key=lambda x: x["rerank_score"], reverse=True)
    return {
        "model": RERANK_LOCAL_MODEL,
        "provider_mode": "local_substitute",
        "target_spark_model": "qwen3.8-flash-next",
        "results": head + tail,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }


# ==================== 3. 질의 확장 플래너 (qwen3.8-flash-next ↔ 로컬 대치) ====================


def expand_query(
    con,
    query: str,
    allow_remote: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    """질의를 7축·별칭·발음유사·감각 경로로 구조화한다. Spark 미사용 시 로컬 결정론 플래너로 대치."""
    t0 = time.time()
    q = (query or "").strip()
    rplan = router.analyze(q)
    tplan = text_search.analyze_query(con, rplan.get("text_query") or q) if q else {}
    phonetic = {}
    for tok in tplan.get("tokens", []):
        cands = text_search.sound_alike(con, tok, limit=3)
        if cands:
            phonetic[tok] = cands

    sys_prompt = (
        "너는 한국 방송 아카이브 검색 질의 분해기다. 질의를 JSON으로만 분해하라: "
        "{routes, facets, synonyms, exclude_terms}. 시간·수치를 임의로 만들지 마라."
    )
    user_prompt = f"질의: {q}\n허용 축: {list(FACET_META.keys())}"
    target_spark = resolve_spark_model_for_slot("query_expand", profile) or "qwen3.8-flash-next"
    payload_preview = build_spark_payload(target_spark, sys_prompt, user_prompt, max_tokens=256)

    remote_out = None
    provider_mode = "local_substitute"
    if allow_remote and active_profile(profile) != "local_balanced":
        remote_out = call_spark_chat(target_spark, sys_prompt, user_prompt, max_tokens=256)
        if remote_out.get("ok"):
            provider_mode = "spark_remote"

    return {
        "query": q,
        "provider_mode": provider_mode,
        "active_model": target_spark if provider_mode == "spark_remote" else "local_deterministic_planner",
        "target_spark_model": target_spark,
        "routes": rplan.get("routes", {}),
        "kind": rplan.get("kind", "text"),
        "tokens": tplan.get("tokens", []),
        "exclude": tplan.get("exclude", []),
        "exclude_sound": rplan.get("exclude_sound", []),
        "facets": {f: [m["canonical"] for m in ms] for f, ms in (tplan.get("matched_facets") or {}).items() if ms},
        "expanded_terms": sorted((tplan.get("expanded") or {}).keys()),
        "phonetic_candidates": phonetic,
        "spark_payload_preview": payload_preview,
        "remote_response": remote_out.get("text") if remote_out and remote_out.get("ok") else None,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }


# ==================== 4. RAG 청크 강화 메타데이터 & 장문 근거 브리핑 ====================


def enrich_rag_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    """RAG 청크 1건에 검색·장문 LLM 투입용 합성 텍스트와 주제 태그를 결정론적으로 추가한다."""
    title = chunk.get("title", "")
    stc = chunk.get("start_tc", tc(chunk.get("start", 0.0)))
    etc = chunk.get("end_tc", tc(chunk.get("end", 0.0)))
    sentence = (chunk.get("sentence") or "").strip()
    entities = chunk.get("entities") or {}
    sounds = chunk.get("sound_events") or []
    scenes = chunk.get("scene_labels") or []

    tags: list[str] = []
    facet_bits: list[str] = []
    for f, vals in entities.items():
        if not vals:
            continue
        label = FACET_META.get(f, {}).get("label", f)
        facet_bits.append(f"{label}: {', '.join(vals[:4])}")
        for v in vals:
            if v not in tags:
                tags.append(v)
    for lb in list(scenes) + list(sounds):
        if lb not in tags:
            tags.append(lb)

    parts = [f"[{title} | {stc}~{etc}] {sentence}"]
    if facet_bits:
        parts.append("개체(" + " / ".join(facet_bits) + ")")
    if scenes:
        parts.append("장면(" + ", ".join(scenes[:4]) + ")")
    if sounds:
        parts.append("소리(" + ", ".join(sounds[:4]) + ")")

    return {
        "retrieval_text": " | ".join(parts),
        "topic_tags": tags[:12],
        "enrichment_source": "local_deterministic_v1",
        "spark_enrichment_target": "qwen3.8-flash-next",
    }


_TC_RE = re.compile(r"(?<!\d)\d+:\d+(?::\d+)*(?:\.\d+)?(?!\d)")


def _timecodes_grounded(text: str, allowed: set[str]) -> bool:
    """원격 브리핑이 인용한 타임코드가 모두 입력 클립의 구간 경계이고 최소 1개 인용했는지 검사한다."""
    found = _TC_RE.findall(text)
    return bool(found) and all(t in allowed for t in found)


def synthesize_rag_briefing(
    query: str,
    results: list[dict[str, Any]],
    top_n: int = 5,
    verify_nli: bool = False,
    allow_remote: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    """검색된 클립 근거만으로 타임코드가 검증된 한국어 브리핑을 생성한다(qwen3.8-27b 262K 로컬 대치)."""
    t0 = time.time()
    clips = results[: max(0, int(top_n))]
    target_spark = resolve_spark_model_for_slot("rag_briefing", profile) or "qwen3.8-27b"

    if not clips:
        return {
            "query": query,
            "provider_mode": "local_substitute",
            "active_model": "local_grounded_briefing",
            "target_spark_model": target_spark,
            "briefing_md": "검색된 근거 구간이 없어 브리핑을 생성하지 않았습니다.",
            "citations": [],
            "nli": None,
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }

    nli_res = verify_results_nli(query, clips, top_n=len(clips)) if verify_nli else None
    nli_by_rank = {item["rank"]: item for item in (nli_res["items"] if nli_res else [])}

    citations = []
    videos = []
    facet_summary: dict[str, list[str]] = {}
    evidence_lines = []

    for idx, r in enumerate(clips, 1):
        vid = r.get("video_id", "")
        title = r.get("title", vid)
        if title not in videos:
            videos.append(title)
        s = float(r.get("start", 0.0))
        e = float(r.get("end", s))
        stc, etc = tc(s), tc(e)
        sent = (r.get("headline_sentence") or r.get("text") or "").strip()
        channels = r.get("channels") or ([r["match_kind"]] if r.get("match_kind") else [])
        for f, vals in (r.get("entities") or {}).items():
            bucket = facet_summary.setdefault(f, [])
            for v in vals:
                if v not in bucket:
                    bucket.append(v)

        cite = {
            "ref_id": f"#{idx}",
            "video_id": vid,
            "title": title,
            "start": s,
            "end": e,
            "timecode": f"{stc}~{etc}",
            "headline_sentence": sent,
            "channels": channels,
            "nli_verdict": nli_by_rank.get(idx, {}).get("verdict"),
            "nli_entailment": nli_by_rank.get(idx, {}).get("entailment"),
        }
        citations.append(cite)
        nli_tag = f" · NLI:{cite['nli_verdict']}({cite['nli_entailment']:.2f})" if cite["nli_verdict"] else ""
        evidence_lines.append(f"[{cite['ref_id']}] {title} ({cite['timecode']}){nli_tag}: {sent}")

    sys_prompt = (
        "너는 방송 아카이브 편성·편집 지원 브리핑 작성기다. "
        "제공된 [#1]~[#N] 근거 목록만 사용해 3~5문장으로 핵심을 요약하고, 모든 주장에 [#번호]와 원본 타임코드를 인용하라. "
        "목록에 없는 사실이나 시간은 절대 생성하지 마라."
    )
    user_prompt = f"질문: {query}\n\n검증된 아카이브 근거:\n" + "\n".join(evidence_lines)
    payload_preview = build_spark_payload(target_spark, sys_prompt, user_prompt, max_tokens=600)

    provider_mode = "local_substitute"
    active_model = "local_grounded_briefing"
    briefing_md = None

    prof = active_profile(profile)
    if allow_remote and prof != "local_balanced":
        if prof == "commercial_sota":
            attempts = [
                ("commercial_remote", "gemini-2.5-pro", lambda: providers.call_gemini_generate(sys_prompt, user_prompt)),
                ("commercial_remote", "gpt-4.1-mini", lambda: providers.call_openai_chat(sys_prompt, user_prompt)),
            ]
        else:
            attempts = [("spark_remote", target_spark, lambda: call_spark_chat(target_spark, sys_prompt, user_prompt, max_tokens=600))]
        allowed = {tc(c["start"]) for c in citations} | {tc(c["end"]) for c in citations}
        for mode, model_name, call in attempts:
            remote = call()
            text = (remote.get("text") or "").strip() if remote.get("ok") else ""
            if text and _timecodes_grounded(text, allowed):
                provider_mode, active_model, briefing_md = mode, model_name, text
                break

    if briefing_md is None:
        lines = [
            f"질문 **'{query}'**에 대해 영상 {len(videos)}편에서 핵심 근거 {len(citations)}개 구간을 정리했습니다.",
        ]
        if facet_summary:
            fbits = [
                f"{FACET_META.get(f, {}).get('label', f)}({', '.join(vals[:4])})"
                for f, vals in facet_summary.items()
                if vals
            ]
            if fbits:
                lines.append("주요 확인 개체: " + " · ".join(fbits[:4]))
        if nli_res:
            sm = nli_res["summary"]
            lines.append(
                f"로컬 NLI 근거 검증({NLI_LOCAL_MODEL.split('/')[-1]}): "
                f"일치 {sm['supported']}건 · 부분 {sm['partial']}건 · 약함/상충 {sm['weak_or_conflict']}건"
            )
        lines.append("")
        for c in citations:
            badge = f" [{c['nli_verdict']}]" if c["nli_verdict"] else ""
            lines.append(f"- **{c['ref_id']}** `{c['timecode']}` ({c['title'][:28]}){badge} — {c['headline_sentence']}")
        briefing_md = "\n".join(lines)

    return {
        "query": query,
        "provider_mode": provider_mode,
        "active_model": active_model,
        "target_spark_model": target_spark,
        "briefing_md": briefing_md,
        "citations": citations,
        "nli": nli_res,
        "spark_payload_preview": payload_preview,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }


# ==================== 5. 음성(ASR) 환각·오인식 사후 진단 (원본 불변, 파생 제안 전용) ====================

_NOISY_RE = re.compile(r"^[\W\d_]+$")


def diagnose_asr_segments(con, video_ids: list[str] | None = None, limit: int = 50) -> dict[str, Any]:
    """원본 segment(asr/sub)를 읽기 전용으로 점검해 반복 환각·초단문 잡음·발음유사 오인식 후보를 보고한다."""
    t0 = time.time()
    where = "WHERE track IN ('asr', 'sub')"
    params: list[Any] = []
    if video_ids:
        marks = ",".join("?" * len(video_ids))
        where += f" AND video_id IN ({marks})"
        params.extend(video_ids)

    rows = con.execute(
        f"SELECT seg_id, video_id, track, start, end, text, model FROM segment {where} ORDER BY video_id, start",
        params,
    ).fetchall()

    # 별칭 사전에 등록된 오인식·비표준어 패턴(원본은 건드리지 않고 검수 후보로만 탐지)
    alias_pairs = [
        (r["term"], r["canonical"])
        for r in con.execute("SELECT term, canonical FROM alias WHERE source IN ('asr_typo', 'seed') AND length(term) >= 2")
        if r["term"] != r["canonical"]
    ]
    # 실제 문서에 등장하는 알려진 ASR 오인식 어절만 빠르게 검사
    hallucinations = []
    noisy_fragments = []
    typo_candidates = []

    for r in rows:
        txt = (r["text"] or "").strip()
        if not txt:
            continue
        if text_search.is_repetition_hallucination(txt):
            hallucinations.append({
                "seg_id": r["seg_id"],
                "video_id": r["video_id"],
                "track": r["track"],
                "timecode": f"{tc(r['start'])}~{tc(r['end'])}",
                "text": txt[:120],
                "issue": "Whisper 반복 환각 의심",
                "suggested_action": "검색 제외 유지 (원본 불변)",
            })
            continue
        if len(txt) <= 2 or _NOISY_RE.match(txt):
            if len(noisy_fragments) < limit:
                noisy_fragments.append({
                    "seg_id": r["seg_id"],
                    "video_id": r["video_id"],
                    "track": r["track"],
                    "timecode": f"{tc(r['start'])}~{tc(r['end'])}",
                    "text": txt,
                    "issue": "초단문·기호 잡음",
                    "suggested_action": "온전한 문장 병합 시 문맥 확인",
                })
        if len(typo_candidates) < limit and r["track"] == "asr":
            for term, canon in alias_pairs:
                if term in txt and canon not in txt and len(term) >= 2:
                    typo_candidates.append({
                        "seg_id": r["seg_id"],
                        "video_id": r["video_id"],
                        "track": r["track"],
                        "timecode": f"{tc(r['start'])}~{tc(r['end'])}",
                        "surface": term,
                        "canonical_hint": canon,
                        "text": txt[:100],
                        "issue": f"별칭·ASR 표기 불일치({term} → {canon})",
                        "suggested_action": "파생 교정(feedback.fix_text) 검토 · Spark qwen3.8-flash-next 배치 검수 대상",
                    })
                    break

    return {
        "provider_mode": "local_substitute",
        "active_model": "local_asr_diagnostic_v1",
        "target_spark_model": "qwen3.8-flash-next",
        "read_only_raw": True,
        "scanned_segments": len(rows),
        "counts": {
            "hallucinations": len(hallucinations),
            "noisy_fragments": len(noisy_fragments),
            "typo_candidates": len(typo_candidates),
        },
        "hallucinations": hallucinations[:limit],
        "noisy_fragments": noisy_fragments[:limit],
        "typo_candidates": typo_candidates[:limit],
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }
