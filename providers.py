"""멀티 프로바이더 전문 모델 어댑터 (상용 SOTA API · DGX Spark 오픈 가중치).

- API 키는 환경 변수에서만 읽고 결과·로그·페이로드에 값을 담지 않는다.
- 키 미설정·연결 불가 시 모든 호출은 {ok: False, reason, payload}로 안전하게 반환한다.
- 이 모듈은 model_hub를 import하지 않는다(순환 방지).
"""
from __future__ import annotations

import os
import time
from typing import Any

import requests

DEFAULT_SPARK_BASE_URL = "https://spark-b451.tail93f700.ts.net/v1"
SPARK_GPU_UTIL_MAX = 0.65

PROVIDERS: dict[str, dict[str, Any]] = {
    "spark": {
        "name": "DGX Spark (오픈 가중치)",
        "env_key": "SPARK_API_KEY",
        "role": "자체 호스팅 VLM·ASR·OCR·임베딩·장문 LLM (데이터 반출 없음)",
        "models": ["qwen3.8-27b", "qwen3.8-flash-next", "Qwen3-VL-8B", "Qwen3-ASR-1.7B", "BGE-M3"],
    },
    "gemini": {
        "name": "Google Gemini",
        "env_key": "GEMINI_API_KEY",
        "role": "장문·멀티모달 추론, 근거 검증, 브리핑, 임베딩",
        "models": ["gemini-2.5-pro", "gemini-embedding-2"],
    },
    "openai": {
        "name": "OpenAI",
        "env_key": "OPENAI_API_KEY",
        "role": "질의 분해, 구조화 JSON, ASR 교정 제안",
        "models": ["gpt-4.1", "gpt-4.1-mini"],
    },
    "cohere": {
        "name": "Cohere",
        "env_key": "COHERE_API_KEY",
        "role": "다국어 교차 인코더 재정렬",
        "models": ["rerank-v3.5"],
    },
    "twelvelabs": {
        "name": "TwelveLabs",
        "env_key": "TWELVELABS_API_KEY",
        "role": "영상·소리 통합 멀티모달 임베딩 및 장면 검색",
        "models": ["marengo-3.5"],
    },
    "elevenlabs": {
        "name": "ElevenLabs",
        "env_key": "ELEVENLABS_API_KEY",
        "role": "화자 분리 포함 고정밀 음성 전사",
        "models": ["scribe_v2", "scribe_v3"],
    },
    "upstage": {
        "name": "Upstage",
        "env_key": "UPSTAGE_API_KEY",
        "role": "문서·화면 글자 파싱 및 한국어 OCR",
        "models": ["document-parse", "ocr"],
    },
}

_ENDPOINTS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    "openai": "https://api.openai.com/v1/chat/completions",
    "cohere": "https://api.cohere.com/v2/rerank",
    "twelvelabs": "https://api.twelvelabs.io/v1.3/embed-v2",
    "elevenlabs": "https://api.elevenlabs.io/v1/speech-to-text",
    "upstage": "https://api.upstage.ai/v1/document-digitization",
}


def _key(provider_id: str) -> str:
    return (os.environ.get(PROVIDERS[provider_id]["env_key"]) or "").strip()


def is_configured(provider_id: str) -> bool:
    return bool(_key(provider_id))


def provider_status() -> list[dict[str, Any]]:
    return [
        {
            "id": pid,
            "name": p["name"],
            "env_key": p["env_key"],
            "configured": is_configured(pid),
            "role": p["role"],
            "models": list(p["models"]),
        }
        for pid, p in PROVIDERS.items()
    ]


def _unset(provider_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {"ok": False, "reason": f"{PROVIDERS[provider_id]['env_key']} 미설정(로컬 대치 실행)", "payload": payload}


def _post(provider_id: str, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> tuple[dict | None, dict | None, float]:
    t0 = time.time()
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None, round((time.time() - t0) * 1000, 1)
    except Exception as exc:
        return None, {"ok": False, "reason": f"{PROVIDERS[provider_id]['name']} 호출 실패({type(exc).__name__})", "payload": payload}, 0.0


# ---------- DGX Spark (OpenAI 호환) ----------

def call_spark_chat(model: str, system_prompt: str, user_prompt: str, max_tokens: int = 512,
                    temperature: float = 0.1, timeout: float = 25.0) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if not is_configured("spark"):
        return _unset("spark", payload)
    base = (os.environ.get("SPARK_BASE_URL") or DEFAULT_SPARK_BASE_URL).strip().rstrip("/")
    data, err, ms = _post("spark", f"{base}/chat/completions", {"Authorization": f"Bearer {_key('spark')}"}, payload, timeout)
    if err:
        return err
    try:
        return {"ok": True, "model": model, "text": data["choices"][0]["message"]["content"], "elapsed_ms": ms}
    except (KeyError, IndexError, TypeError):
        return {"ok": False, "reason": "Spark 응답 형식 오류", "payload": payload}


# ---------- Gemini ----------

def call_gemini_generate(system_prompt: str, user_prompt: str, model: str = "gemini-2.5-pro",
                         max_tokens: int = 600, temperature: float = 0.1, timeout: float = 40.0) -> dict[str, Any]:
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if not is_configured("gemini"):
        return _unset("gemini", payload)
    data, err, ms = _post("gemini", _ENDPOINTS["gemini"].format(model=model), {"x-goog-api-key": _key("gemini")}, payload, timeout)
    if err:
        return err
    try:
        return {"ok": True, "model": model, "text": data["candidates"][0]["content"]["parts"][0]["text"], "elapsed_ms": ms}
    except (KeyError, IndexError, TypeError):
        return {"ok": False, "reason": "Gemini 응답 형식 오류", "payload": payload}


# ---------- OpenAI ----------

def call_openai_chat(system_prompt: str, user_prompt: str, model: str = "gpt-4.1-mini",
                     max_tokens: int = 600, temperature: float = 0.1, timeout: float = 30.0) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if not is_configured("openai"):
        return _unset("openai", payload)
    data, err, ms = _post("openai", _ENDPOINTS["openai"], {"Authorization": f"Bearer {_key('openai')}"}, payload, timeout)
    if err:
        return err
    try:
        return {"ok": True, "model": model, "text": data["choices"][0]["message"]["content"], "elapsed_ms": ms}
    except (KeyError, IndexError, TypeError):
        return {"ok": False, "reason": "OpenAI 응답 형식 오류", "payload": payload}


# ---------- Cohere Rerank ----------

def call_cohere_rerank(query: str, documents: list[str], top_n: int | None = None,
                       model: str = "rerank-v3.5", timeout: float = 20.0) -> dict[str, Any]:
    payload = {"model": model, "query": query, "documents": documents, "top_n": top_n or len(documents)}
    if not is_configured("cohere"):
        return _unset("cohere", payload)
    data, err, ms = _post("cohere", _ENDPOINTS["cohere"], {"Authorization": f"Bearer {_key('cohere')}"}, payload, timeout)
    if err:
        return err
    try:
        ranked = [{"index": int(r["index"]), "score": float(r["relevance_score"])} for r in data["results"]]
        return {"ok": True, "model": model, "results": ranked, "elapsed_ms": ms}
    except (KeyError, TypeError, ValueError):
        return {"ok": False, "reason": "Cohere 응답 형식 오류", "payload": payload}


# ---------- 요청 빌더 (파일 업로드가 필요한 서비스: 전송 없이 규격만 생성) ----------

def _build(provider_id: str, url: str, data: dict[str, Any], auth_header: str) -> dict[str, Any]:
    payload = {"method": "POST", "url": url, "headers": {auth_header: f"<{PROVIDERS[provider_id]['env_key']}>"}, "data": data}
    if not is_configured(provider_id):
        return _unset(provider_id, payload)
    return {"ok": True, "reason": "", "payload": payload}


def build_twelvelabs_request(video_url: str, model: str = "marengo-3.5") -> dict[str, Any]:
    return _build("twelvelabs", _ENDPOINTS["twelvelabs"],
                  {"model_name": model, "input_type": "video", "video": {"media_source": {"url": video_url}}}, "x-api-key")


def build_elevenlabs_request(audio_url: str, model: str = "scribe_v2", diarize: bool = True, language: str = "kor") -> dict[str, Any]:
    return _build("elevenlabs", _ENDPOINTS["elevenlabs"],
                  {"model_id": model, "cloud_storage_url": audio_url, "diarize": diarize, "language_code": language,
                   "timestamps_granularity": "word"}, "xi-api-key")


def build_upstage_ocr_request(image_url: str, model: str = "ocr") -> dict[str, Any]:
    return _build("upstage", _ENDPOINTS["upstage"], {"model": model, "image_url": image_url, "language": "ko"}, "Authorization")


# ---------- DGX Spark 배포 레시피 ----------

def _recipe(rid: str, name: str, stage: str, hf_repo: str, swap_profile: str, gpu_util: float,
            differentiator: str, notes: str) -> dict[str, Any]:
    local_dir = f"/data/models/{hf_repo.split('/')[-1]}"
    return {
        "id": rid,
        "name": name,
        "stage": stage,
        "hf_repo": hf_repo,
        "local_dir": local_dir,
        "download_cmd": f"ls /data/models | grep -i {hf_repo.split('/')[-1]} || hf download {hf_repo} --local-dir {local_dir}",
        "swap_profile": f"sudo llm-swap apply {swap_profile}",
        "gpu_util": gpu_util,
        "differentiator": differentiator,
        "notes": notes + f" 서버 옵션: --gpu-memory-utilization {gpu_util}",
    }


def spark_deploy_recipes() -> list[dict[str, Any]]:
    return [
        _recipe("qwen3-vl-8b", "Qwen3-VL-8B", "vision_ocr", "Qwen/Qwen3-VL-8B-Instruct", "qwen3-vl-8b", 0.30,
                "장면·키프레임 묘사와 화면 글자 이해를 한 모델로 처리", "키프레임 캡션·VQA 전용."),
        _recipe("qwen3-asr", "Qwen3-ASR-1.7B", "asr_transcribe", "Qwen/Qwen3-ASR-1.7B", "qwen3-asr", 0.20,
                "경량 다국어 전사, 한국어 방송 음성에 강함", "pyannote Community-1과 함께 사용."),
        _recipe("pyannote-community-1", "pyannote Community-1", "asr_transcribe", "pyannote/speaker-diarization-community-1",
                "pyannote", 0.10, "화자 분리 타임라인", "HF 약관 동의와 토큰(HF_TOKEN) 필요."),
        _recipe("pp-ocrv5", "PP-OCRv5", "vision_ocr", "PaddlePaddle/PP-OCRv5_server_rec", "paddleocr", 0.10,
                "하단 자막·자막바 고속 한국어 OCR", "PaddleOCR-VL과 짝으로 배포."),
        _recipe("paddleocr-vl", "PaddleOCR-VL", "vision_ocr", "PaddlePaddle/PaddleOCR-VL", "paddleocr-vl", 0.25,
                "표·도표·복합 레이아웃 문서 파싱", "복잡한 화면 자료용."),
        _recipe("audio-flamingo-next", "Audio-Flamingo-Next", "sound_audio", "nvidia/audio-flamingo-next", "audio-flamingo", 0.30,
                "소리 이벤트·음악·환경음 이해와 질의응답", "저장소 이름은 hf download 전에 확인."),
        _recipe("bge-m3", "BGE-M3", "text_embed", "BAAI/bge-m3", "bge-m3", 0.10,
                "다국어 밀집·희소·다중벡터 통합 임베딩", "재정렬은 bge-reranker-v2-m3 병행."),
        _recipe("qwen3.8-27b", "Qwen3.8-27B 262K", "rag_briefing", "Qwen/Qwen3.8-27B", "qwen3.8-27b", 0.65,
                "262K 컨텍스트 다중 클립 근거 대조", "공용 서버에 상시 가용 여부를 먼저 ls로 확인."),
        _recipe("qwen3.8-flash-next", "Qwen3.8-Flash-Next 125B MoE FP4", "query_expand", "Qwen/Qwen3.8-Flash-Next-FP4",
                "qwen3.8-flash-next", 0.65, "125B MoE FP4 고속 구조화 JSON 처리", "팀 전용일에만 swap."),
    ]
