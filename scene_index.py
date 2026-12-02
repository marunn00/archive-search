"""시각 보강 색인 — 컷(샷) 경계 · 장면 속성 태그 · 얼굴 수 · 화면 글자(OCR).

무거운 전용 도구 대신 이미 갖춘 자원으로 우회한다.
- 컷 감지(PySceneDetect/TransNetV2 대체): 로컬 영상은 ffmpeg scene 필터(프레임 내용 변화 점수),
  유튜브 스토리보드 키프레임은 연속 프레임의 SigLIP2 의미·dHash 구조 변화로 경계를 판정
- 장면 설명(VLM 대체): SigLIP2 zero-shot 분류(장면 어휘끼리 softmax 경쟁)로 방송 장면 어휘(SCENE_VOCAB) 태깅.
  시그모이드 절대 확률은 저해상도 방송 프레임에서 전 라벨이 0.1 미만으로 눌려 판정에 쓰지 않는다.
  라벨별 기준은 1,861프레임 접촉 시트 육안 검수로 정함(tag=False 라벨은 오분류 흡수용 경쟁 후보로만 사용)
- 인물(InsightFace 대체): Apple Vision 얼굴 사각형의 개수·크기만 사용(신원 식별 없음)
- 화면 글자(PaddleOCR 대체): Apple Vision OCR(ocrmac) 2배 확대 판독 → 채널 로고 등 상시 표기 제거 →
  연속 프레임의 같은 문구를 한 구간으로 병합해 원본 계층 segment(track='ocr')에 저장
"""
import re
import subprocess
import time
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

import vision_search
from common import FFMPEG, log_run

SCENE_MODEL = f"{vision_search.VISION_MODEL}|zeroshot-v1"
FACE_MODEL = "apple-vision-face"
OCR_MODEL = "apple-vision-ocr@keyframe-x2"
PAD = 2.0

# 방송 장면 어휘: 한국어 표시명 → 영어 프롬프트 묶음, 질의 별칭
SCENE_VOCAB = {
    # 뉴스 그래픽 화면 전반에 반응(0.85 이상에서도 8장 중 2장만 정답) → 태그 미발행, 경쟁 후보로만 사용
    "스튜디오 앵커": {"en": ["a news anchor at a desk in a television studio", "a TV news studio with a presenter"],
                 "aliases": ["앵커", "스튜디오", "뉴스 진행"], "tag": False},
    "회의 테이블": {"en": ["people in suits sitting around a large conference table", "a government cabinet meeting"],
                "aliases": ["회의", "국무회의", "회의실", "간담회"]},
    "국회·의회장": {"en": ["a parliament chamber with rows of lawmakers", "a national assembly hearing room"],
               "aliases": ["국회", "본회의장", "의회", "공청회장", "상임위"]},
    "연설·발언대": {"en": ["a person speaking at a podium with microphones", "a speaker giving a speech at a lectern"],
               "aliases": ["연설", "발언대", "연단", "기자회견", "브리핑"]},
    "인터뷰": {"en": ["a person being interviewed looking near the camera", "a street interview with a microphone"],
            "aliases": ["인터뷰", "취재원", "시민 인터뷰"], "thr": 0.8},
    "도표·그래프": {"en": ["a chart or graph with numbers on screen", "a stock market chart"],
               "aliases": ["도표", "그래프", "차트", "주가 그래프", "통계"]},
    "지도": {"en": ["a map graphic"], "aliases": ["지도", "위치도"]},
    "문서·글자 화면": {"en": ["a screen full of text", "a document page"],
                 "aliases": ["문서", "글자 화면", "보고서", "공문"]},
    "거리·도심": {"en": ["a city street with buildings and people", "an urban downtown street"],
              "aliases": ["거리", "도심", "시내", "길거리"]},
    "건물 외경": {"en": ["the exterior of a large building"], "aliases": ["건물", "청사", "외경"]},
    "주택·아파트": {"en": ["apartment buildings", "residential houses"], "aliases": ["아파트", "주택", "주거"]},
    "군중·집회": {"en": ["a large crowd of people at a rally", "protesters in the street"],
              "aliases": ["군중", "집회", "시위", "인파"]},
    "차량·도로": {"en": ["cars on a road", "a traffic accident on a highway"],
              "aliases": ["차량", "도로", "교통사고", "고속도로", "트레일러"]},
    "병원·의료": {"en": ["a hospital with doctors and nurses", "a hospital bed in a ward"],
              "aliases": ["병원", "의료", "병상", "응급실", "의사"]},
    "화재·연기": {"en": ["fire and smoke from a burning building"], "aliases": ["화재", "연기", "불"]},
    "공장·산업": {"en": ["a factory production line", "an industrial site"], "aliases": ["공장", "산업", "반도체", "생산"]},
    "자연 풍경": {"en": ["a natural landscape with mountains or sea"], "aliases": ["자연", "풍경", "바다", "산"]},
    "군·경찰": {"en": ["soldiers in uniform", "police officers"], "aliases": ["군인", "경찰", "군대", "해군"]},
    "선박·항공": {"en": ["a ship at sea", "an airplane"], "aliases": ["선박", "배", "함정", "비행기", "항공"]},
    "사무실": {"en": ["an office with desks and computers"], "aliases": ["사무실", "업무"]},
    "야간": {"en": ["a scene at night with a dark sky and lights"], "aliases": ["야간", "밤"]},
}
FACE_TAGS = {"인물 클로즈업": "얼굴이 화면 높이의 22% 이상", "여러 인물": "얼굴 3개 이상"}
SCENE_THR = 0.6
SCENE_REVIEW = 0.35

# 스토리보드(약 10초 간격) 연속 프레임 장면 구간 판정(의미 유사도 또는 구조+의미 동시 하락)
SHOT_SEM_CUT = 0.75
SHOT_DH_CUT = 0.60
SHOT_SEM_SOFT = 0.85
FFMPEG_SCENE_THR = 0.35

OCR_MIN_CONF = 0.5
OCR_WATERMARK_FRAC = 0.2
OCR_MERGE_RATIO = 0.82


# ---------------- 공통 ----------------
def _keyframes(con, video_id):
    return con.execute(
        "SELECT kf_id, pts, end_pts, path, dhash, color_hist, vec FROM keyframe WHERE video_id=? AND vec IS NOT NULL ORDER BY pts",
        (video_id,),
    ).fetchall()


def _vecs(rows):
    return np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])


# ---------------- 장면 속성(zero-shot) ----------------
@lru_cache(maxsize=1)
def _vocab_text():
    labels = list(SCENE_VOCAB)
    mats = [np.vstack([vision_search.encode_visual_text(p) for p in SCENE_VOCAB[g]["en"]]) for g in labels]
    _, model, _ = vision_search._vision_bundle()
    scale = float(model.logit_scale.exp().item())
    bias = float(model.logit_bias.item())
    return labels, mats, scale, bias


def scene_probs(img_vecs):
    """L2 정규화 SigLIP2 이미지 벡터 (n×d) → 장면 어휘 softmax 확률 (n×L). 라벨 점수는 프롬프트 묶음 중 최댓값."""
    labels, mats, scale, _ = _vocab_text()
    sims = np.stack([(img_vecs @ m.T).max(axis=1) for m in mats], axis=1)
    e = np.exp(scale * (sims - sims.max(axis=1, keepdims=True)))
    return labels, e / e.sum(axis=1, keepdims=True)


def label_thr(label):
    return SCENE_VOCAB[label].get("thr", SCENE_THR)


def tag_scenes(con, video_id):
    """프레임마다 1위 장면 라벨이 그 라벨 기준 이상이고 태그 발행 대상이면 scene_tag에 저장."""
    rows = _keyframes(con, video_id)
    if not rows:
        return 0
    labels, probs = scene_probs(_vecs(rows))
    out = []
    for r, p in zip(rows, probs):
        j = int(np.argmax(p))
        g = labels[j]
        if SCENE_VOCAB[g].get("tag", True) and p[j] >= label_thr(g):
            out.append((r["kf_id"], video_id, r["pts"], r["end_pts"], g, round(float(p[j]), 4), SCENE_MODEL))
    con.execute("DELETE FROM scene_tag WHERE video_id=? AND model=?", (video_id, SCENE_MODEL))
    con.executemany("INSERT INTO scene_tag(kf_id,video_id,pts,end_pts,label,score,model) VALUES(?,?,?,?,?,?,?)", out)
    con.commit()
    return len(out)


# ---------------- 얼굴 수(신원 미식별) ----------------
def detect_faces(path):
    """Apple Vision 얼굴 사각형 → [(너비, 높이, 신뢰도)] (화면 대비 0~1 정규화)."""
    import Vision
    from Foundation import NSURL

    req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(path)), None)
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"얼굴 검출 실패: {err}")
    return [(o.boundingBox().size.width, o.boundingBox().size.height, float(o.confidence())) for o in (req.results() or [])]


def tag_faces(con, video_id):
    rows = _keyframes(con, video_id)
    updates, tags = [], []
    for r in rows:
        faces = [f for f in detect_faces(r["path"]) if f[2] >= 0.5]
        updates.append((len(faces), r["kf_id"]))
        if faces and max(h for _, h, _ in faces) >= 0.22:
            tags.append((r["kf_id"], video_id, r["pts"], r["end_pts"], "인물 클로즈업", round(max(c for _, _, c in faces), 4), FACE_MODEL))
        if len(faces) >= 3:
            tags.append((r["kf_id"], video_id, r["pts"], r["end_pts"], "여러 인물", round(min(1.0, len(faces) / 6), 4), FACE_MODEL))
    con.executemany("UPDATE keyframe SET face_count=? WHERE kf_id=?", updates)
    con.execute("DELETE FROM scene_tag WHERE video_id=? AND model=?", (video_id, FACE_MODEL))
    con.executemany("INSERT INTO scene_tag(kf_id,video_id,pts,end_pts,label,score,model) VALUES(?,?,?,?,?,?,?)", tags)
    con.commit()
    return len(tags)


# ---------------- 컷(샷) 경계 ----------------
def ffmpeg_scene_cuts(path, thr=FFMPEG_SCENE_THR):
    """ffmpeg scene 필터(연속 프레임 내용 변화 점수)가 thr를 넘는 컷 시각(초) 목록."""
    proc = subprocess.run(
        [str(FFMPEG), "-hide_banner", "-i", str(path), "-vf", f"select='gt(scene,{thr})',showinfo", "-an", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-800:])
    return [float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]


def keyframe_boundaries(rows):
    """연속 키프레임 쌍마다 (컷 여부, 경계 점수). 경계 점수 = 1 - 의미 유사도."""
    vecs = _vecs(rows)
    sims = np.sum(vecs[1:] * vecs[:-1], axis=1)
    dhs = np.array([vision_search._dhash_similarities(rows[i]["dhash"], np.array([rows[i - 1]["dhash"]], dtype=object))[0]
                    for i in range(1, len(rows))])
    cut = (sims < SHOT_SEM_CUT) | ((dhs < SHOT_DH_CUT) & (sims < SHOT_SEM_SOFT))
    return cut, 1.0 - sims


def detect_shots(con, video_id):
    rows = _keyframes(con, video_id)
    if not rows:
        return 0
    media = con.execute("SELECT path, duration FROM media WHERE video_id=?", (video_id,)).fetchone()
    vecs = _vecs(rows)
    pts = np.array([r["pts"] for r in rows])
    if media["path"] and Path(media["path"]).exists():
        cuts = ffmpeg_scene_cuts(media["path"])
        method = f"ffmpeg_scene:{FFMPEG_SCENE_THR}"
        bounds = [0.0] + [c for c in cuts if c > 0.5] + [float(media["duration"] or rows[-1]["end_pts"])]
        spans = [(a, b, None) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    else:
        cut, score = keyframe_boundaries(rows)
        method = f"keyframe_diff:sem<{SHOT_SEM_CUT}|dh<{SHOT_DH_CUT}&sem<{SHOT_SEM_SOFT}"
        starts = [0] + [int(i) + 1 for i in np.where(cut)[0]]
        ends = starts[1:] + [len(rows)]
        spans = [(rows[a]["pts"], rows[b - 1]["end_pts"], (a, b, float(score[a - 1]) if a > 0 else None)) for a, b in zip(starts, ends)]

    out = []
    for s, e, extra in spans:
        if extra:
            a, b, bscore = extra
        else:
            idx = np.where((pts >= s) & (pts < e))[0]
            if len(idx) == 0:
                idx = np.array([int(np.argmin(np.abs(pts - (s + e) / 2)))])
            a, b, bscore = int(idx[0]), int(idx[-1]) + 1, None
        centroid = vecs[a:b].mean(axis=0)
        rep = a + int(np.argmax(vecs[a:b] @ centroid))
        out.append((video_id, float(s), float(e), rows[rep]["kf_id"], int(b - a), method, bscore))
    con.execute("DELETE FROM shot WHERE video_id=?", (video_id,))
    con.executemany("INSERT INTO shot(video_id,start,end,rep_kf_id,n_frames,method,boundary_score) VALUES(?,?,?,?,?,?,?)", out)
    con.commit()
    return len(out)


# ---------------- 화면 글자(OCR) ----------------
def _ocr_key(text):
    return re.sub(r"[\s·•\"'“”‘’.,!?()\[\]<>:;~\-_|/]", "", text).lower()


def _ocr_quality(text, conf):
    key = _ocr_key(text)
    hangul = len(re.findall(r"[가-힣]", key))
    letters = len(re.findall(r"[a-z]", key))
    return conf >= OCR_MIN_CONF and (hangul >= 2 or (letters >= 4 and conf >= 1.0))


def ocr_frame(path):
    from ocrmac import ocrmac

    im = Image.open(path).convert("RGB")
    im = im.resize((im.width * 2, im.height * 2), Image.Resampling.LANCZOS)
    return [(t.strip(), float(c)) for t, c, _ in ocrmac.OCR(im, language_preference=["ko-KR", "en-US"], recognition_level="accurate").recognize()]


def build_ocr_segments(frames):
    """[(pts, end_pts, [(문구, 신뢰도)])] → 상시 표기 제거·연속 프레임 병합된 [(start, end, 문구)]."""
    n = len(frames)
    freq = {}
    for _, _, lines in frames:
        for k in {_ocr_key(t) for t, _ in lines}:
            freq[k] = freq.get(k, 0) + 1
    marks = {k for k, c in freq.items() if k and c >= max(3, OCR_WATERMARK_FRAC * n)}

    def is_mark(k):
        return k in marks or any(len(k) <= len(m) + 2 and SequenceMatcher(None, k, m).ratio() >= 0.75 for m in marks)

    active, done = [], []
    for pts, end_pts, lines in frames:
        seen = []
        for text, conf in lines:
            k = _ocr_key(text)
            if not _ocr_quality(text, conf) or is_mark(k):
                continue
            match = next((a for a in active if a["key"] == k or SequenceMatcher(None, a["key"], k).ratio() >= OCR_MERGE_RATIO), None)
            if match and match not in seen:
                match["end"] = end_pts
                match["variants"][text] = match["variants"].get(text, 0) + conf
                seen.append(match)
            elif not match:
                item = {"key": k, "start": pts, "end": end_pts, "variants": {text: conf}}
                active.append(item)
                seen.append(item)
        done += [a for a in active if a not in seen]
        active = seen
    done += active
    out = [(a["start"], a["end"], max(a["variants"], key=a["variants"].get)) for a in done if a["end"] > a["start"]]
    return sorted(out), sorted(marks)


def ocr_keyframes(con, video_id, log=None):
    """키프레임 화면 글자 → 원본 계층 segment(track='ocr') 교체 저장 후 문장·7축·의미 벡터 파생 계층 갱신."""
    import entities
    import index

    rows = _keyframes(con, video_id)
    frames = [(r["pts"], r["end_pts"], ocr_frame(r["path"])) for r in rows]
    segs, marks = build_ocr_segments(frames)

    old = [r[0] for r in con.execute("SELECT seg_id FROM segment WHERE video_id=? AND track='ocr' AND model=?", (video_id, OCR_MODEL))]
    if old:
        q = ",".join("?" * len(old))
        con.execute(f"DELETE FROM entity_tag WHERE seg_id IN ({q})", old)
        con.execute(f"DELETE FROM seg_sent_map WHERE seg_id IN ({q})", old)
        con.execute(f"DELETE FROM seg_vec WHERE seg_id IN ({q})", old)
        con.execute(f"DELETE FROM fts WHERE rowid IN ({q})", old)
        con.execute(f"DELETE FROM fts_tri WHERE rowid IN ({q})", old)
        con.execute(f"DELETE FROM segment WHERE seg_id IN ({q})", old)
        con.commit()
    index.add_segments(con, video_id, "ocr", segs, OCR_MODEL)
    entities.rebuild_derived(con, video_id=video_id)
    index.embed_missing(con, log=log or (lambda *_: None))
    if log:
        log(f"[{video_id}] 화면 글자 {len(segs)}구간 저장 (상시 표기 제거: {', '.join(marks) or '없음'})")
    return {"segments": len(segs), "watermarks": marks}


# ---------------- 전체 실행 ----------------
def index_video_scenes(con, video_id, with_ocr=True, log=None):
    """키프레임이 있는 영상 1편의 컷·장면 속성·얼굴 수·(선택) 화면 글자를 구축하고 단계별 영수증을 남긴다."""
    out = {"video_id": video_id}
    for stage, fn in (("shots", detect_shots), ("scene_tags", tag_scenes), ("faces", tag_faces)):
        t0 = time.time()
        out[stage] = fn(con, video_id)
        log_run(con, video_id, f"index_{stage}", time.time() - t0, items=out[stage],
                model={"shots": "keyframe_diff|ffmpeg_scene", "scene_tags": SCENE_MODEL, "faces": FACE_MODEL}[stage])
    if with_ocr:
        t0 = time.time()
        r = ocr_keyframes(con, video_id, log=log)
        out["ocr_segments"] = r["segments"]
        log_run(con, video_id, "index_ocr_keyframes", time.time() - t0, items=r["segments"], model=OCR_MODEL)
    vision_search.invalidate_cache()
    if log:
        log(f"장면 색인 완료: [{video_id}] 컷 {out['shots']}개 · 장면 태그 {out['scene_tags']}건 · 인물 태그 {out['faces']}건"
            + (f" · 화면 글자 {out['ocr_segments']}구간" if with_ocr else ""))
    return out


# ---------------- 조회 ----------------
def match_scene_labels(text):
    """질의에서 장면 라벨을 찾는다. 1글자 별칭(산·배·불·밤)은 '예산'·'배경' 오매칭을 막기 위해 형태소 토큰 일치만 인정."""
    import index

    q = re.sub(r"\s+", " ", text.strip().lower())
    toks = {t.form for t in index.kiwi().tokenize(q)}
    found = [g for g, spec in SCENE_VOCAB.items()
             if any((a in toks) if len(a) == 1 else (a in q) for a in spec["aliases"])]
    found += [g for g, desc in FACE_TAGS.items() if g in q or (g == "인물 클로즈업" and "클로즈업" in q)]
    return found


def scene_summary(con, video_ids=None):
    vf = f" AND video_id IN ({','.join('?' * len(video_ids))})" if video_ids else ""
    rows = con.execute(
        f"SELECT label, COUNT(*) n, MAX(score) max_score FROM scene_tag WHERE 1=1{vf} GROUP BY label ORDER BY n DESC",
        list(video_ids or []),
    ).fetchall()
    return [dict(r) for r in rows]


def list_shots(con, video_id):
    shots = [dict(r) for r in con.execute(
        "SELECT s.*, k.path rep_path, k.pts rep_pts, k.face_count FROM shot s LEFT JOIN keyframe k ON k.kf_id=s.rep_kf_id "
        "WHERE s.video_id=? ORDER BY s.start", (video_id,))]
    tags = con.execute("SELECT pts, label, score FROM scene_tag WHERE video_id=? ORDER BY score DESC", (video_id,)).fetchall()
    for s in shots:
        seen = []
        for t in tags:
            if s["start"] <= t["pts"] < s["end"] and t["label"] not in seen:
                seen.append(t["label"])
        s["labels"] = seen[:4]
        s["ocr"] = [r["text"] for r in con.execute(
            "SELECT DISTINCT text FROM segment WHERE video_id=? AND track='ocr' AND end > ? AND start < ? ORDER BY start LIMIT 3",
            (video_id, s["start"], s["end"]))]
    return shots


def search_by_scene(con, labels=None, text=None, top_k=10, video_ids=None):
    """장면 속성 라벨(복수면 모두 만족)과/또는 자유 묘사(SigLIP2 텍스트→장면)로 방송 구간 검색.
    라벨은 zero-shot·얼굴 태그 근거, 자유 묘사는 시각 잡음 바닥으로 판정. 연속 키프레임은 한 구간으로 묶는다."""
    t0 = time.time()
    labels = list(labels or [])
    cache = vision_search._load_keyframe_cache(con)
    if cache["mat"] is None:
        return {"query": text or ", ".join(labels), "mode": "scene", "status": "no_match", "results": [],
                "reason": "아직 시각 색인이 없습니다.", "elapsed_ms": 0.0}
    rows = cache["rows"]
    idx = np.array([i for i, r in enumerate(rows) if not video_ids or r["video_id"] in video_ids])
    if len(idx) == 0:
        return {"query": text or ", ".join(labels), "mode": "scene", "status": "no_match", "results": [],
                "reason": "선택한 영상에 시각 색인이 없습니다.", "elapsed_ms": 0.0}

    score = np.ones(len(idx), dtype=np.float32)
    keep = np.ones(len(idx), dtype=bool)
    why = [[] for _ in idx]
    zs = [g for g in labels if g in SCENE_VOCAB]
    faces = [g for g in labels if g in FACE_TAGS]
    status = "ok"
    if zs:
        vlabels, probs = scene_probs(cache["mat"][idx])
        sub = probs[:, [vlabels.index(g) for g in zs]]
        score *= sub.min(axis=1)
        keep &= sub.min(axis=1) >= SCENE_REVIEW
        for n in range(len(idx)):
            why[n] += [f"{g} {sub[n, k]:.2f}" for k, g in enumerate(zs)]
        if keep.any():
            best = int(np.argmax(np.where(keep, score, -1)))
            reliable = all(SCENE_VOCAB[g].get("tag", True) for g in zs)
            status = "ok" if reliable and all(sub[best, k] >= label_thr(g) for k, g in enumerate(zs)) else "needs_review"
    if faces:
        has = {}
        for r in con.execute(f"SELECT kf_id, label, score FROM scene_tag WHERE label IN ({','.join('?' * len(faces))})", faces):
            has.setdefault(r["kf_id"], {})[r["label"]] = r["score"]
        for n, i in enumerate(idx):
            got = has.get(rows[i]["kf_id"], {})
            keep[n] &= all(g in got for g in faces)
            if keep[n]:
                why[n] += faces
    if labels and not keep.any():
        status = "no_match"
    floor = {}
    if text:
        sims = cache["mat"][idx] @ vision_search.encode_visual_text(text)
        top1, med = float(sims[keep].max()) if keep.any() else 0.0, float(np.median(sims))
        floor = {"top1_sem": round(top1, 3), "median_sem": round(med, 3), "sem_gap": round(top1 - med, 3)}
        text_ok = top1 >= 0.11 and (top1 - med) >= 0.04
        score = (0.5 * score + 0.5 * sims * 4) if labels else sims
        for n in range(len(idx)):
            why[n].append(f"묘사 유사도 {sims[n]:.3f}")
        if not labels:
            status = "ok" if text_ok else ("needs_review" if (top1 - med) >= 0.025 else "no_match")
    score = np.where(keep, score, -1.0)

    results = []
    for n in np.argsort(-score):
        if score[n] <= -1 or len(results) >= top_k:
            break
        r = rows[idx[n]]
        if any(x["video_id"] == r["video_id"] and abs(x["peak_pts"] - r["pts"]) < vision_search.CLUSTER_GAP * 2 for x in results):
            continue
        shot = con.execute("SELECT start, end FROM shot WHERE video_id=? AND start <= ? AND end > ?",
                           (r["video_id"], r["pts"], r["pts"])).fetchone()
        s, e = (shot["start"], shot["end"]) if shot else (r["pts"], r["end_pts"])
        results.append({
            "video_id": r["video_id"], "start": s, "end": e, "env_start": max(0.0, s - PAD), "env_end": e + PAD,
            "peak_pts": r["pts"], "frame_path": r["path"], "score": round(float(score[n]), 4),
            "coverage": round(float(score[n]), 3), "match_kind": "장면 속성 일치" if labels else "장면 묘사 일치",
            "needs_review": status != "ok", "channels": ["visual"], "matched": labels, "missing": [],
            "evidence": [{"track": "visual", "start": r["pts"], "end": r["end_pts"], "text": " · ".join(why[n])}],
        })
    vision_search._enrich_media_results(con, results)
    return {"query": text or ", ".join(labels), "mode": "scene", "status": status if results else "no_match",
            "labels": labels, "noise_floor": floor, "elapsed_ms": round((time.time() - t0) * 1000, 1), "results": results,
            "reason": "" if results else "조건에 맞는 장면을 찾지 못했습니다."}
