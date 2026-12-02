"""이미지 → 오브젝트·장면 설명 텍스트 변환 및 검색 방향 설정 엔진.

기존 image-to-image(픽셀·색감·전역 벡터)만 쓰면 외부 참고 사진(예: 청와대 본관 외경)을 올렸을 때
색감만 비슷한 다른 건물이나 실내 회의실이 상위에 올라오는 한계가 있다.
이 모듈은 다음 3가지를 결정론 코드로 결합한다:
1) 이미지 설명 변환(describe_image): SigLIP2 확장 오브젝트·랜드마크 어휘(32종) + Apple Vision 사물 분류(VNClassifyImageRequest)
   + Apple Vision 얼굴 수(인물 구도) + Apple Vision OCR(이미지 속 글자)로 오브젝트·장면 설명 텍스트를 자동 생성.
2) 검색 방향 설정(direction):
   - auto: 동일 방송 화면 강한 일치 우선 → 아니면 오브젝트 설명 텍스트로 장면 묘사 엔진(scene_index) + 말·자막 검색(search) + 시각 보정 통합
   - object_scene: 변환된(또는 사용자가 수정한) 오브젝트·장면 설명 텍스트로 scene_index 장면 묘사 엔진 중심 검색 + 인물 구도 정합 보정
   - image_to_text: 감지된 랜드마크·오브젝트 핵심어 + 이미지 OCR로 말·자막·화면 글자 텍스트 엔진 검색
   - exact_frame: 방송 캡처 기준 동일 화면 정밀 시각 매칭(vision_search)
3) 근거·세부 정보: 어떤 오브젝트/설명/엔진이 각 후보를 뒷받침했는지 출처와 점수 분해를 그대로 남긴다.
"""
import io
import re
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

import scene_index
import search as text_search
import vision_search

DIRECTIONS = {
    "auto": "자동 통합 (장면 묘사 + 말·자막 + 시각)",
    "object_scene": "오브젝트·장면 묘사 중심",
    "image_to_text": "이미지 → 말·자막·화면 글자 검색",
    "exact_frame": "동일 방송 화면 정밀 찾기",
}

DIRECTION_HELP = {
    "auto": "방송 캡처와 강하게 일치하면 동일 화면을 먼저 찾고, 외부 참고 사진이면 오브젝트 설명으로 변환해 장면 묘사 엔진과 말·자막 검색을 함께 돌립니다.",
    "object_scene": "이미지를 오브젝트·장면 설명 텍스트로 바꾼 뒤 장면 묘사 검색 엔진(SigLIP2 텍스트→장면 + 장면 속성 + 인물 구도 일치)으로 찾습니다.",
    "image_to_text": "이미지에서 알아낸 장소·사물 이름과 화면 글자(OCR)로 말·자막·화면 글자 텍스트 검색 엔진을 직접 돌립니다.",
    "exact_frame": "방송에서 잘라 낸 스크린샷의 정확한 시점을 찾을 때 씁니다(SigLIP2 시각 + 구조 dHash + 색감, 잡음 바닥 엄격 적용).",
}

# 방송·한국 공공 아카이브 특화 오브젝트·랜드마크·장면 어휘
# 각 항목: en(SigLIP2 영어 프롬프트), scene_labels(scene_index 연동 라벨), text_kw(말·자막 검색용 한국어 핵심어), desc_ko(설명 문구)
CONCEPT_VOCAB = {
    "청와대·전통 기와 관저": {
        "en": [
            "Cheong Wa Dae Blue House Korean presidential residence with blue tiled roof and mountain",
            "traditional Korean palace building with curved blue roof tiles and green lawn",
        ],
        "scene_labels": ["건물 외경"],
        "text_kw": ["청와대"],
        "desc_ko": "청와대·전통 기와 관저 외경",
    },
    "국회의사당·의회장": {
        "en": [
            "South Korea National Assembly building with dome",
            "parliament chamber with rows of lawmakers in a hearing room",
        ],
        "scene_labels": ["국회·의회장"],
        "text_kw": ["국회", "본회의장", "공청회"],
        "desc_ko": "국회의사당 또는 의회 본회의장",
    },
    "국무회의·회의 테이블": {
        "en": [
            "government cabinet meeting around a large conference table",
            "people in suits sitting around a long meeting table with laptops",
        ],
        "scene_labels": ["회의 테이블"],
        "text_kw": ["국무회의", "회의"],
        "desc_ko": "정부 국무회의·대형 회의 테이블 장면",
    },
    "태극기·국기": {
        "en": [
            "South Korean national flag Taegeukgi waving",
            "national flags waving on flagpoles outdoors",
            "a country flag displayed in a room or building",
        ],
        "scene_labels": [],
        "text_kw": ["국기", "태극기"],
        "desc_ko": "태극기·국기가 보이는 장면",
    },
    "도표·주가 그래프": {
        "en": [
            "stock market chart or bar graph with numbers on television screen",
            "financial line chart and statistics graphic",
        ],
        "scene_labels": ["도표·그래프"],
        "text_kw": ["코스피", "주가", "도표", "그래프"],
        "desc_ko": "주가·통계 도표 및 그래프 화면",
    },
    "법원·정부 청사 외경": {
        "en": [
            "exterior of a modern government office building or courthouse",
            "large concrete ministry building facade outdoors",
        ],
        "scene_labels": ["건물 외경"],
        "text_kw": ["법원", "청사", "정부"],
        "desc_ko": "정부 청사·법원 건물 외경",
    },
    "연설·기자회견 발언대": {
        "en": [
            "a speaker speaking at a podium with microphones during a press briefing",
            "official giving a speech at a lectern",
        ],
        "scene_labels": ["연설·발언대"],
        "text_kw": ["브리핑", "연설", "기자회견"],
        "desc_ko": "마이크가 놓인 연단·기자회견 발언 장면",
    },
    "카메라·취재 기자": {
        "en": [
            "photojournalists and reporters holding DSLR cameras taking photos",
            "press photographers filming an event",
        ],
        "scene_labels": [],
        "text_kw": ["기자", "취재"],
        "desc_ko": "카메라를 든 취재 기자·언론 촬영 장면",
    },
    "뉴스 스튜디오·앵커": {
        "en": [
            "a television news anchor sitting at a desk in a broadcast studio",
            "TV news studio set with presenter and screen",
        ],
        "scene_labels": [],
        "text_kw": ["뉴스", "앵커"],
        "desc_ko": "방송 뉴스 스튜디오 진행 화면",
    },
    "인물 인터뷰": {
        "en": [
            "a person being interviewed looking near the camera",
            "close up portrait of a person speaking in an interview",
        ],
        "scene_labels": ["인터뷰"],
        "text_kw": ["인터뷰"],
        "desc_ko": "인물 인터뷰·클로즈업 발언 장면",
    },
    "문서·보고서·글자 화면": {
        "en": [
            "a document page or screen full of Korean text and tables",
            "official report paper or text graphic on TV",
        ],
        "scene_labels": ["문서·글자 화면"],
        "text_kw": ["보고서", "문서", "법안"],
        "desc_ko": "문서·보고서 또는 글자 중심 화면",
    },
    "지도·위치도": {
        "en": [
            "a geographical map graphic of Korea or world regions",
            "satellite map with markers on television",
        ],
        "scene_labels": ["지도"],
        "text_kw": ["지도", "지역"],
        "desc_ko": "지도·위치도 그래픽 화면",
    },
    "병원·의료·병상": {
        "en": [
            "a hospital room with medical beds, doctors, or nurses",
            "emergency room and medical equipment inside a hospital",
        ],
        "scene_labels": ["병원·의료"],
        "text_kw": ["병원", "병상", "의료", "응급"],
        "desc_ko": "병원·응급실·의료 현장",
    },
    "아파트·주택 단지": {
        "en": [
            "high-rise Korean apartment complex buildings",
            "residential neighborhood houses seen from above",
        ],
        "scene_labels": ["주택·아파트"],
        "text_kw": ["아파트", "주택", "부동산"],
        "desc_ko": "아파트 단지·주거 지역 건물",
    },
    "거리·도심 빌딩": {
        "en": [
            "a busy city street with office buildings and pedestrians",
            "urban downtown skyline and street view",
        ],
        "scene_labels": ["거리·도심"],
        "text_kw": ["도심", "거리"],
        "desc_ko": "도심 빌딩·거리 풍경",
    },
    "군중·집회 시위": {
        "en": [
            "a large crowd of people gathered at a rally or protest in the street",
            "demonstrators holding signs outdoors",
        ],
        "scene_labels": ["군중·집회"],
        "text_kw": ["집회", "시위", "군중"],
        "desc_ko": "군중·집회·시위 현장",
    },
    "차량·도로·교통": {
        "en": [
            "cars and trucks driving on a highway or city road",
            "traffic accident or overturned trailer truck on a road",
        ],
        "scene_labels": ["차량·도로"],
        "text_kw": ["차량", "도로", "교통", "사고"],
        "desc_ko": "도로 위 차량·교통 장면",
    },
    "화재·연기": {
        "en": [
            "flames and thick smoke rising from a burning building",
            "firefighters extinguishing a fire",
        ],
        "scene_labels": ["화재·연기"],
        "text_kw": ["화재", "연기", "소방"],
        "desc_ko": "화재·연기 발생 현장",
    },
    "반도체·공장·산업 현장": {
        "en": [
            "semiconductor factory cleanroom or industrial production line",
            "computer microchip wafer and manufacturing equipment",
        ],
        "scene_labels": ["공장·산업"],
        "text_kw": ["반도체", "공장", "산업", "엔비디아"],
        "desc_ko": "반도체·공장·산업 생산 현장",
    },
    "선박·군함·잠수함": {
        "en": [
            "a naval warship or submarine sailing on the ocean",
            "cargo ship or vessel at sea",
        ],
        "scene_labels": ["선박·항공"],
        "text_kw": ["선박", "잠수함", "해군", "함정"],
        "desc_ko": "바다 위 선박·군함·잠수함",
    },
    "항공기·전투기": {
        "en": [
            "a military fighter jet or commercial airplane flying in the sky",
            "aircraft on an airport runway",
        ],
        "scene_labels": ["선박·항공"],
        "text_kw": ["항공기", "비행기", "전투기", "영공"],
        "desc_ko": "하늘을 나는 항공기·전투기",
    },
    "군인·경찰": {
        "en": [
            "soldiers in military uniform or police officers on duty",
            "police patrol car and uniformed officers",
        ],
        "scene_labels": ["군·경찰"],
        "text_kw": ["경찰", "군인", "순찰"],
        "desc_ko": "군인·경찰 제복 및 순찰 현장",
    },
    "자연·산과 바다 풍경": {
        "en": [
            "a scenic natural landscape with mountains, green forest, or ocean",
            "outdoor nature view with blue sky and trees",
        ],
        "scene_labels": ["자연 풍경"],
        "text_kw": ["자연", "산", "바다"],
        "desc_ko": "산·나무·바다 자연 풍경",
    },
    "사무실·컴퓨터 업무": {
        "en": [
            "an office workspace with desks, monitors, and computers",
            "employees working on laptops at office desks",
        ],
        "scene_labels": ["사무실"],
        "text_kw": ["사무실", "업무"],
        "desc_ko": "사무실 책상·컴퓨터 업무 공간",
    },
    "야간·야경 장면": {
        "en": [
            "a night scene outdoors with dark sky, streetlights, and illuminated buildings",
            "city lights at night",
        ],
        "scene_labels": ["야간"],
        "text_kw": ["야간", "밤"],
        "desc_ko": "어두운 밤·야간 조명 장면",
    },
    "단순 도형·아이콘 그래픽": {
        "en": [
            "a flat minimal synthetic geometric shape on a solid colored background",
            "simple abstract colored rectangle or circle illustration with no real objects",
        ],
        "scene_labels": [],
        "text_kw": [],
        "desc_ko": "단순 도형·합성 그래픽",
        "is_synthetic": True,
    },
}

# Apple Vision VNClassifyImageRequest 주요 식별자 → 쉬운 한국어 사물명
APPLE_VISION_KO = {
    "architecture": "건축물",
    "building": "건물",
    "palace": "궁전·관저",
    "temple": "전통 건축",
    "roof": "지붕·기와",
    "facade": "건물 정면",
    "house": "주택",
    "skyscraper": "고층 빌딩",
    "flag": "국기·깃발",
    "mountain": "산",
    "hill": "언덕",
    "tree": "나무",
    "forest": "숲",
    "grass": "잔디",
    "lawn": "잔디밭",
    "sky": "하늘",
    "cloud": "구름",
    "water": "물·바다",
    "ocean": "바다",
    "river": "강",
    "bridge": "교량·다리",
    "road": "도로",
    "street": "거리",
    "vehicle": "차량",
    "car": "자동차",
    "truck": "트럭",
    "ship": "선박",
    "boat": "배",
    "airplane": "비행기",
    "aircraft": "항공기",
    "crowd": "군중",
    "people": "사람들",
    "adult": "인물",
    "suit": "정장",
    "microphone": "마이크",
    "camera": "카메라",
    "computer": "컴퓨터",
    "laptop": "노트북",
    "document": "문서",
    "screenshot": "화면 캡처",
    "text": "글자",
    "chart": "도표",
    "map": "지도",
    "fire": "화재·불꽃",
    "smoke": "연기",
    "hospital": "병원",
    "indoor": "실내",
    "interior_room": "실내 공간",
    "conference_room": "회의실",
    "office": "사무실",
    "desk": "책상",
    "chair": "의자",
    "table": "테이블",
    "stage": "무대·연단",
    "night": "야간",
    "sign": "표지판·간판",
}
APPLE_SKIP = {"outdoor", "structure", "machine", "consumer_electronics", "material", "plant", "wood", "conifer"}


def _to_pil(image_input):
    if isinstance(image_input, (str, Path)):
        return Image.open(image_input).convert("RGB"), Path(image_input).name
    if isinstance(image_input, (bytes, bytearray)):
        return Image.open(io.BytesIO(image_input)).convert("RGB"), "uploaded_image"
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB"), "image"
    raise ValueError("지원하지 않는 이미지 입력 형식입니다.")


@lru_cache(maxsize=1)
def _concept_bank():
    labels = list(CONCEPT_VOCAB.keys())
    mats = [np.vstack([vision_search.encode_visual_text(p) for p in CONCEPT_VOCAB[g]["en"]]) for g in labels]
    _, model, _ = vision_search._vision_bundle()
    scale = float(model.logit_scale.exp().item())
    return labels, mats, scale


def _apple_vision_tags(pil_img):
    """macOS Apple Vision(VNClassifyImageRequest + 얼굴 검출)으로 오브젝트·구도를 추출한다."""
    try:
        import Vision
        from Foundation import NSURL

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp = Path(tf.name)
        try:
            pil_img.save(tmp, "PNG")
            url = NSURL.fileURLWithPath_(str(tmp))
            cls_req = Vision.VNClassifyImageRequest.alloc().init()
            face_req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
            handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)
            ok, _ = handler.performRequests_error_([cls_req, face_req], None)
            if not ok:
                return [], 0, False
            raw_obs = [
                (str(o.identifier()), round(float(o.confidence()), 3))
                for o in (cls_req.results() or [])
                if o.confidence() >= 0.25 and str(o.identifier()) not in APPLE_SKIP
            ]
            raw_obs.sort(key=lambda x: -x[1])
            tags = []
            for ident, conf in raw_obs[:10]:
                ko = APPLE_VISION_KO.get(ident) or APPLE_VISION_KO.get(ident.split("_")[0])
                tags.append({"id": ident, "ko": ko or ident.replace("_", " "), "conf": conf, "has_ko": bool(ko)})
            faces = [
                (o.boundingBox().size.width, o.boundingBox().size.height, float(o.confidence()))
                for o in (face_req.results() or [])
                if o.confidence() >= 0.5
            ]
            closeup = bool(faces and max(h for _, h, _ in faces) >= 0.22)
            return tags, len(faces), closeup
        finally:
            tmp.unlink(missing_ok=True)
    except Exception:
        return [], 0, False


def _is_flat_synthetic(pil_img):
    """단색 배경 위 기하 도형 같은 합성 그래픽 여부를 결정론 통계(양자화 색상 수 + 픽셀 변화 비율)로 판별."""
    small = np.asarray(pil_img.convert("RGB").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
    quant = (small // 16).reshape(-1, 3)
    n_colors = len(np.unique(quant, axis=0))
    dx = np.abs(np.diff(small, axis=1)).mean(axis=2)
    dy = np.abs(np.diff(small, axis=0)).mean(axis=2)
    edge_frac = float((dx > 4).mean() + (dy > 4).mean()) / 2.0
    return n_colors <= 16 and edge_frac < 0.08


def describe_image(image_input, with_ocr=True):
    """업로드 이미지를 오브젝트·랜드마크·장면 설명 텍스트와 검색 키워드로 결정론 변환한다."""
    t0 = time.time()
    q_img, label = _to_pil(image_input)
    q_vec = vision_search.encode_images([q_img])[0:1]

    labels, mats, scale = _concept_bank()
    raw_sims = np.array([(q_vec @ m.T).max() for m in mats], dtype=np.float32)
    e = np.exp(scale * (raw_sims - raw_sims.max()))
    probs = e / e.sum()

    ranked = sorted(
        [
            {
                "label": labels[i],
                "prob": round(float(probs[i]), 3),
                "sim": round(float(raw_sims[i]), 3),
                "is_synthetic": bool(CONCEPT_VOCAB[labels[i]].get("is_synthetic")),
                "scene_labels": list(CONCEPT_VOCAB[labels[i]]["scene_labels"]),
                "text_kw": list(CONCEPT_VOCAB[labels[i]]["text_kw"]),
                "desc_ko": CONCEPT_VOCAB[labels[i]]["desc_ko"],
                "en_prompt": CONCEPT_VOCAB[labels[i]]["en"][0],
            }
            for i in range(len(labels))
        ],
        key=lambda x: (-x["prob"], -x["sim"]),
    )

    apple_tags, face_count, closeup = _apple_vision_tags(q_img)
    ocr_text = vision_search._ocr_pil_image(q_img) if with_ocr else ""
    synth_sim = next((c["sim"] for c in ranked if c["is_synthetic"]), 0.0)
    is_synthetic = (
        (ranked[0]["is_synthetic"] and ranked[0]["prob"] >= 0.55)
        or (_is_flat_synthetic(q_img) and not apple_tags and not ocr_text)
        or (not apple_tags and not ocr_text and synth_sim >= 0.08 and any(c["is_synthetic"] for c in ranked[:2]))
    )
    concepts = (
        [] if is_synthetic
        else [c for c in ranked if not c["is_synthetic"] and (c["prob"] >= 0.08 or c["sim"] >= 0.115)][:4]
    )
    if not concepts and not is_synthetic and ranked[0]["sim"] >= 0.08:
        concepts = [c for c in ranked if not c["is_synthetic"]][:2]

    if face_count == 0:
        comp_ko = "인물 없음(배경·건축·사물 중심)"
    elif closeup:
        comp_ko = f"인물 클로즈업(얼굴 {face_count}명)"
    elif face_count >= 3:
        comp_ko = f"여러 인물(얼굴 {face_count}명)"
    else:
        comp_ko = f"인물 포함(얼굴 {face_count}명)"

    # 한국어 설명 텍스트 조합
    ko_parts = [c["desc_ko"] for c in concepts[:2]]
    extra_ko = [t["ko"] for t in apple_tags if t["has_ko"] and not any(t["ko"] in p for p in ko_parts)][:3]
    if extra_ko:
        ko_parts.append("세부 요소: " + ", ".join(extra_ko))
    if ocr_text:
        ko_parts.append(f"이미지 글자: {ocr_text[:60]}")
    description_ko = " · ".join(ko_parts) if ko_parts else "특정 사물·장면이 뚜렷하지 않은 이미지"

    # SigLIP2 장면 묘사 엔진용 영어 설명 문장 조합
    en_parts = [c["en_prompt"] for c in concepts[:2]]
    apple_en = [t["id"].replace("_", " ") for t in apple_tags[:5] if t["id"] not in ("adult", "people") or face_count > 0]
    if apple_en:
        en_parts.append(", ".join(apple_en))
    description_en = ", ".join(en_parts) if en_parts else ""

    scene_labels = []
    text_keywords = []
    for c in concepts[:2]:
        for sl in c["scene_labels"]:
            if sl not in scene_labels:
                scene_labels.append(sl)
        for kw in c["text_kw"]:
            if kw not in text_keywords:
                text_keywords.append(kw)
    if closeup and "인물 클로즈업" not in scene_labels:
        scene_labels.append("인물 클로즈업")
    elif face_count >= 3 and "여러 인물" not in scene_labels:
        scene_labels.append("여러 인물")

    text_query_bits = list(text_keywords[:3])
    if ocr_text:
        # OCR에서 의미 있는 2글자 이상 한글/영문 토큰 추가
        ocr_clean = re.sub(r"[^0-9A-Za-z가-힣\s]", " ", ocr_text).strip()
        if ocr_clean and ocr_clean not in text_query_bits:
            text_query_bits.append(ocr_clean[:40])
    text_query = " ".join(text_query_bits).strip()

    return {
        "label": label,
        "concepts": concepts,
        "apple_tags": apple_tags,
        "face_count": face_count,
        "closeup": closeup,
        "composition_ko": comp_ko,
        "ocr_text": ocr_text,
        "is_synthetic": is_synthetic,
        "description_ko": description_ko,
        "description_en": description_en,
        "scene_labels": scene_labels,
        "text_keywords": text_keywords,
        "text_query": text_query,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }


def _scene_search_from_description(con, desc_text, scene_labels, face_count, top_k=10, video_ids=None):
    """변환된(또는 사용자 수정) 오브젝트·장면 설명으로 scene_index 엔진 검색 + 인물 구도 일치 보정."""
    # 사용자 입력이 한글·영문 모두 가능하므로 scene_index.search_by_scene을 직접 끌어온다
    res = scene_index.search_by_scene(
        con,
        labels=scene_labels if (scene_labels and not desc_text) else None,
        text=desc_text or None,
        top_k=top_k * 2,
        video_ids=video_ids,
    )
    if not res.get("results"):
        return res

    # 인물 구도 일치 보정: 외경/사물 사진(얼굴 0명)이 인물 다수(얼굴 ≥2) 실내 장면을 이기지 못하도록 점수 조정
    adjusted = []
    for r in res["results"]:
        row = con.execute(
            "SELECT face_count FROM keyframe WHERE video_id=? ORDER BY ABS(pts - ?) LIMIT 1",
            (r["video_id"], float(r.get("peak_pts", r["start"]))),
        ).fetchone()
        cand_faces = int(row["face_count"]) if (row and row["face_count"] is not None) else 0
        pen = 0.0
        note = ""
        if face_count == 0 and cand_faces >= 2:
            pen = -0.025
            note = f"인물 구도 차이(질의 0명 vs 후보 {cand_faces}명)"
        elif face_count >= 2 and cand_faces == 0:
            pen = -0.015
            note = f"인물 구도 차이(질의 {face_count}명 vs 후보 0명)"
        item = dict(r)
        item["score"] = round(float(item["score"]) + pen, 4)
        item["face_compat_note"] = note
        item["match_kind"] = "장면 묘사 변환 일치"
        item["provenance"] = "이미지→장면 묘사 변환"
        item["evidence"] = list(item.get("evidence") or []) + [{
            "track": "visual",
            "route": "scene_text",
            "start": item["start"],
            "end": item["end"],
            "text": f"오브젝트 설명 변환 검색('{desc_text[:60]}') · 원점수 {r['score']:.3f}" + (f" · {note}" if note else ""),
        }]
        adjusted.append(item)

    adjusted.sort(key=lambda x: -x["score"])
    res = dict(res)
    res["results"] = adjusted[:top_k]
    for i, item in enumerate(res["results"], 1):
        item["rank"] = i
    return res


def _fuse_guided(con, packs, top_k=10, merge_gap=10.0, rrf_k=10):
    """여러 방향(동일 화면 시각 · 장면 묘사 변환 · 오브젝트 텍스트/자막)의 결과를 결정론 RRF로 통합."""
    clusters = []
    route_names = {
        "exact_visual": "동일 화면 시각",
        "scene_desc": "장면 묘사 변환",
        "object_text": "오브젝트 텍스트·자막",
    }
    for rkey, weight, res in packs:
        if not res or res.get("status") == "no_match":
            continue
        for rank, r in enumerate(res.get("results") or [], 1):
            contrib = float(weight) / (rrf_k + rank)
            hit = next(
                (c for c in clusters if c["video_id"] == r["video_id"]
                 and r["start"] < c["end"] + merge_gap and r["end"] > c["start"] - merge_gap),
                None,
            )
            if hit is None:
                hit = {
                    "video_id": r["video_id"],
                    "start": float(r["start"]),
                    "end": float(r["end"]),
                    "routes": {},
                    "base": r,
                    "base_w": float(weight),
                    "evidence": [],
                }
                clusters.append(hit)
            if rkey not in hit["routes"]:
                hit["routes"][rkey] = {"rank": rank, "contrib": contrib, "status": res["status"]}
                hit["evidence"] += [{**ev, "route": rkey} for ev in (r.get("evidence") or [])[:2]]
                if float(weight) > hit["base_w"] or (not hit["base"].get("frame_path") and r.get("frame_path")):
                    # 대표 카드에 frame_path와 온전한 문장을 유지
                    merged_base = dict(r if float(weight) > hit["base_w"] else hit["base"])
                    if not merged_base.get("frame_path") and r.get("frame_path"):
                        merged_base["frame_path"] = r["frame_path"]
                        merged_base["peak_pts"] = r.get("peak_pts", r["start"])
                    hit["base"] = merged_base
                    hit["base_w"] = max(hit["base_w"], float(weight))
            hit["start"] = min(hit["start"], float(r["start"]))
            hit["end"] = max(hit["end"], float(r["end"]))

    for c in clusters:
        multi = len(c["routes"]) > 1
        c["score"] = sum(v["contrib"] for v in c["routes"].values()) * (1.4 if multi else 1.0)
        c["multi"] = multi
    clusters.sort(key=lambda c: -c["score"])

    results = []
    for i, c in enumerate(clusters[:top_k], 1):
        card = dict(c["base"])
        r_labels = [route_names.get(k, k) for k in c["routes"]]
        card.update({
            "rank": i,
            "start": c["start"],
            "end": c["end"],
            "env_start": max(0.0, c["start"] - 2.0),
            "env_end": c["end"] + 2.0,
            "score": round(c["score"] * rrf_k, 4),
            "match_kind": ("복합 근거: " + " + ".join(r_labels)) if c["multi"] else r_labels[0],
            "provenance": " + ".join(r_labels),
            "evidence": c["evidence"],
            "routes": {route_names.get(k, k): v["rank"] for k, v in c["routes"].items()},
            "route_contribs": {route_names.get(k, k): round(v["contrib"] * rrf_k, 4) for k, v in c["routes"].items()},
            "needs_review": not (c["multi"] or any(v["status"] == "ok" for v in c["routes"].values())),
        })
        results.append(card)
    return results


def search_by_image_guided(con, image_input, direction="auto", custom_desc="", extra_text="",
                           top_k=10, video_ids=None, use_ocr=True, analysis=None):
    """이미지 분석(오브젝트·장면 설명 변환) + 사용자가 선택한 검색 방향에 따라 시각·장면묘사·텍스트 엔진을 조율한다."""
    t0 = time.time()
    if direction not in DIRECTIONS:
        direction = "auto"

    desc = analysis if analysis is not None else describe_image(image_input, with_ocr=use_ocr)

    # 사용자가 설명을 직접 수정했으면 그 설명을 최우선으로 장면 묘사와 텍스트 검색에 반영
    user_desc = (custom_desc or "").strip()
    user_extra = (extra_text or "").strip()

    # 장면 묘사 검색용 질의(사용자가 직접 썼으면 그대로 + 영어 개념 보강, 아니면 영어/한국어 자동 설명)
    scene_query = (
        f"{user_desc} {user_extra}".strip()
        if (user_desc or user_extra)
        else (desc["description_en"] or desc["description_ko"])
    )
    # 말·자막·OCR 텍스트 검색용 질의
    text_query = " ".join(x for x in (user_extra, user_desc if user_desc else desc["text_query"]) if x).strip()

    # ---------- 방향 1: 동일 방송 화면 정밀 찾기 ----------
    if direction == "exact_frame":
        res = vision_search.search_by_image(con, image_input, top_k=top_k, video_ids=video_ids, use_ocr=use_ocr)
        res["direction"] = direction
        res["effective_direction"] = "exact_frame"
        res["image_analysis"] = desc
        res["route_summary"] = {"동일 화면 시각": {"status": res["status"], "n": len(res["results"]), "elapsed_ms": res["elapsed_ms"]}}
        return res

    # ---------- 방향 2: 오브젝트·장면 묘사 중심 ----------
    if direction == "object_scene":
        if desc["is_synthetic"] and not user_desc and not user_extra:
            return {
                "query": f"이미지 오브젝트·장면 검색: {desc['label']}",
                "mode": "image_guided",
                "direction": direction,
                "effective_direction": "object_scene",
                "status": "no_match",
                "reason": "단순 도형·합성 그래픽으로 판정되어 장면 묘사 검색을 건너뛰었습니다. 직접 설명을 입력해 검색할 수 있습니다.",
                "image_analysis": desc,
                "scene_query": scene_query,
                "text_query": text_query,
                "route_summary": {},
                "results": [],
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }
        sc_res = _scene_search_from_description(
            con, scene_query, desc["scene_labels"], desc["face_count"], top_k=top_k, video_ids=video_ids,
        )
        return {
            "query": f"이미지→장면 묘사: {user_desc or desc['description_ko'][:60]}",
            "mode": "image_guided",
            "direction": direction,
            "effective_direction": "object_scene",
            "status": sc_res["status"],
            "reason": sc_res.get("reason", ""),
            "noise_floor": sc_res.get("noise_floor") or {},
            "image_analysis": desc,
            "scene_query": scene_query,
            "text_query": text_query,
            "route_summary": {"장면 묘사 변환": {"status": sc_res["status"], "n": len(sc_res["results"]), "elapsed_ms": sc_res.get("elapsed_ms", 0)}},
            "results": sc_res["results"],
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }

    # ---------- 방향 3: 이미지 → 말·자막·화면 글자 텍스트 검색 ----------
    if direction == "image_to_text":
        if not text_query:
            return {
                "query": f"이미지→텍스트 검색: {desc['label']}",
                "mode": "image_guided",
                "direction": direction,
                "effective_direction": "image_to_text",
                "status": "no_match",
                "reason": "이미지에서 텍스트 검색에 쓸 장소·사물 키워드나 글자(OCR)를 추출하지 못했습니다. 위 설명칸에 키워드를 직접 입력해 주세요.",
                "image_analysis": desc,
                "scene_query": scene_query,
                "text_query": "",
                "route_summary": {},
                "results": [],
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }
        tx_res = text_search.search(con, text_query, top_k=top_k, video_ids=video_ids)
        for r in tx_res.get("results") or []:
            r["provenance"] = f"이미지→오브젝트 텍스트 검색('{text_query[:30]}')"
            r["match_kind"] = f"이미지→말·자막 ({text_query[:24]})"
            r["evidence"] = list(r.get("evidence") or []) + [{
                "track": "visual",
                "route": "object_text",
                "start": r["start"],
                "end": r["end"],
                "text": f"업로드 이미지 분석 키워드 '{text_query}'로 말·자막·화면 글자에서 검출",
            }]
        return {
            "query": f"이미지→텍스트: {text_query}",
            "mode": "image_guided",
            "direction": direction,
            "effective_direction": "image_to_text",
            "status": tx_res["status"],
            "reason": tx_res.get("reason", ""),
            "plan": tx_res.get("plan") or {},
            "tokens": tx_res.get("tokens") or [],
            "image_analysis": desc,
            "scene_query": scene_query,
            "text_query": text_query,
            "route_summary": {"오브젝트 텍스트·자막": {"status": tx_res["status"], "n": len(tx_res["results"]), "elapsed_ms": tx_res.get("elapsed_ms", 0)}},
            "results": tx_res["results"],
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }

    # ---------- 방향 4: 자동 통합 (auto) ----------
    # 1) 먼저 동일 방송 화면 정밀 일치 여부 확인
    vis_res = vision_search.search_by_image(con, image_input, top_k=top_k, video_ids=video_ids, use_ocr=use_ocr)
    nf = vis_res.get("noise_floor") or {}
    strong_exact = (
        vis_res["status"] == "ok"
        and (nf.get("top1_sem", 0) >= 0.80 or nf.get("top1_dhash", 0) >= vision_search.IMG_DHASH_EXACT)
        and not user_desc
        and not user_extra
    )
    if strong_exact:
        vis_res["direction"] = direction
        vis_res["effective_direction"] = "exact_frame"
        vis_res["auto_reason"] = f"방송 화면과 강하게 일치해(의미 {nf.get('top1_sem', 0):.2f} · 구조 {nf.get('top1_dhash', 0):.2f}) 동일 화면 정밀 결과를 우선 표시했습니다."
        vis_res["image_analysis"] = desc
        vis_res["scene_query"] = scene_query
        vis_res["text_query"] = text_query
        vis_res["route_summary"] = {"동일 화면 시각": {"status": vis_res["status"], "n": len(vis_res["results"]), "elapsed_ms": vis_res["elapsed_ms"]}}
        return vis_res

    # 2) 단순 합성 그래픽이면 거짓 적중 방지
    if desc["is_synthetic"] and not user_desc and not user_extra:
        return {
            "query": f"이미지 자동 통합 검색: {desc['label']}",
            "mode": "image_guided",
            "direction": direction,
            "effective_direction": "auto",
            "auto_reason": "동일 방송 화면과 일치하지 않고 단순 도형·합성 그래픽으로 판정되어 거절했습니다.",
            "status": "no_match",
            "reason": "아카이브에서 일치하는 화면이나 사물을 찾지 못했습니다.",
            "noise_floor": nf,
            "image_analysis": desc,
            "scene_query": scene_query,
            "text_query": text_query,
            "route_summary": {"동일 화면 시각": {"status": vis_res["status"], "n": 0, "elapsed_ms": vis_res["elapsed_ms"]}},
            "results": [],
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        }

    # 3) 외부 참고 사진으로 판단 → 이미지 설명 변환 → 장면 묘사 엔진 + 말·자막 텍스트 엔진 + 시각 후보 통합!
    sc_res = _scene_search_from_description(
        con, scene_query, desc["scene_labels"], desc["face_count"], top_k=top_k, video_ids=video_ids,
    )
    tx_res = (
        text_search.search(con, text_query, top_k=top_k, video_ids=video_ids)
        if text_query else {"status": "no_match", "results": [], "elapsed_ms": 0.0, "tokens": []}
    )
    for r in tx_res.get("results") or []:
        r["evidence"] = list(r.get("evidence") or []) + [{
            "track": "visual",
            "route": "object_text",
            "start": r["start"],
            "end": r["end"],
            "text": f"이미지 오브젝트·랜드마크 키워드 '{text_query}'로 말·자막·화면 글자에서 검출",
        }]

    packs = [
        ("object_text", 1.15, tx_res),
        ("scene_desc", 1.0, sc_res),
        ("exact_visual", 0.55 if vis_res["status"] != "no_match" else 0.0, vis_res),
    ]
    fused = _fuse_guided(con, packs, top_k=top_k)

    if not fused:
        status = "no_match"
    elif tx_res.get("status") == "ok" or sc_res.get("status") == "ok" or any(not r["needs_review"] for r in fused[:2]):
        status = "ok"
    else:
        status = "needs_review"

    route_summary = {
        "오브젝트 텍스트·자막": {"status": tx_res["status"], "n": len(tx_res.get("results") or []), "elapsed_ms": tx_res.get("elapsed_ms", 0)},
        "장면 묘사 변환": {"status": sc_res["status"], "n": len(sc_res.get("results") or []), "elapsed_ms": sc_res.get("elapsed_ms", 0)},
        "동일 화면 시각": {"status": vis_res["status"], "n": len(vis_res.get("results") or []), "elapsed_ms": vis_res.get("elapsed_ms", 0)},
    }
    return {
        "query": f"이미지 자동 통합: {user_desc or desc['description_ko'][:60]}",
        "mode": "image_guided",
        "direction": direction,
        "effective_direction": "auto_converted",
        "auto_reason": (
            f"방송 캡처 동일 화면 일치({nf.get('top1_sem', 0):.2f})가 낮아 외부 참고 사진으로 판단했습니다. "
            f"이미지를 '{desc['description_ko'][:48]}'(으)로 변환해 장면 묘사 엔진과 말·자막 검색('{text_query or '-'}')을 함께 돌렸습니다."
        ),
        "status": status,
        "noise_floor": sc_res.get("noise_floor") or nf,
        "tokens": tx_res.get("tokens") or [],
        "image_analysis": desc,
        "scene_query": scene_query,
        "text_query": text_query,
        "route_summary": route_summary,
        "results": fused,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }
