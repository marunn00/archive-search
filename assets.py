"""자료 보관함 — 이미지·음원·영상·텍스트 파일을 저장하면 포맷별 임베딩·자동 태그를 만들어 유사 검색에 쓴다.

- 원본: data/assets/<sha256>.<확장자>로 불변 보관(같은 파일은 한 번만 저장)
- 파생(asset_vec · asset_tag · meta_json), 모두 방송 색인과 같은 모델 공간을 써서 서로 비교 가능
  · 이미지: SigLIP2 벡터(siglip2_image) + dHash·색감 + 장면 라벨 + 얼굴 수 + 화면 글자(OCR, text_e5)
  · 음원: CLAP 5초 창 벡터(clap_audio) + AST 소리 이벤트 태그
  · 영상: 2초 간격 키프레임 SigLIP2 벡터 + 음원과 같은 소리 분석
  · 텍스트(.txt/.md/.srt/.vtt): 문단 단위 e5 의미 벡터(text_e5)
"""
import hashlib
import io
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

import index
import scene_index
import sound_search
import vision_search
from common import ASSET_DIR, log_run, probe_duration

KIND_BY_EXT = {
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"},
    "audio": {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"},
    "video": {".mp4", ".mov", ".mkv", ".m4v", ".webm"},
    "text": {".txt", ".md", ".srt", ".vtt"},
}
KIND_LABEL = {"image": "이미지", "audio": "음원", "video": "영상", "text": "텍스트"}
ALL_EXTS = sorted(e.lstrip(".") for exts in KIND_BY_EXT.values() for e in exts)
TEXT_CHUNK = 400
IMG_SIM_OK = 0.80
AUD_SIM_OK = 0.80
TXT_SIM_OK = 0.82


def detect_kind(filename):
    ext = Path(filename).suffix.lower()
    for kind, exts in KIND_BY_EXT.items():
        if ext in exts:
            return kind
    raise ValueError(f"지원하지 않는 파일 형식입니다: {ext or filename} (지원: {', '.join(ALL_EXTS)})")


def _put_vec(con, asset_id, space, model, vec, seg_start=0.0, seg_end=0.0):
    con.execute(
        "INSERT OR REPLACE INTO asset_vec(asset_id,space,model,seg_start,seg_end,vec) VALUES(?,?,?,?,?,?)",
        (asset_id, space, model, float(seg_start), float(seg_end), np.asarray(vec, dtype=np.float32).tobytes()),
    )


def _put_tag(con, asset_id, label, score, source):
    con.execute("INSERT OR REPLACE INTO asset_tag(asset_id,label,score,source) VALUES(?,?,?,?)",
                (asset_id, label, None if score is None else round(float(score), 4), source))


def _text_chunks(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n|(?<=[.!?。])\s+", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > TEXT_CHUNK:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def _embed_texts(con, asset_id, texts, prefix="passage: "):
    if not texts:
        return 0
    vecs = index.embedder().encode([prefix + t for t in texts], normalize_embeddings=True, convert_to_numpy=True)
    for i, v in enumerate(vecs):
        _put_vec(con, asset_id, "text_e5", index.EMB_MODEL, v, seg_start=i, seg_end=i + 1)
    return len(texts)


def _derive_image(con, asset_id, img):
    meta = {}
    vec = vision_search.encode_images([img])[0]
    _put_vec(con, asset_id, "siglip2_image", vision_search.VISION_MODEL, vec)
    meta["dhash"] = vision_search.dhash64(img)
    labels, probs = scene_index.scene_probs(vec[None, :])
    for j in np.argsort(-probs[0])[:2]:
        g = labels[j]
        if scene_index.SCENE_VOCAB[g].get("tag", True) and probs[0, j] >= scene_index.label_thr(g):
            _put_tag(con, asset_id, g, probs[0, j], "siglip2_zeroshot")
    meta["ocr_text"] = vision_search._ocr_pil_image(img)
    if meta["ocr_text"]:
        _embed_texts(con, asset_id, [meta["ocr_text"]])
    return meta


def _derive_sound(con, asset_id, path):
    res = sound_search.analyze_file(path)
    for (s, e, _db), v in zip(res["emb_meta"], res["vecs"]):
        _put_vec(con, asset_id, "clap_audio", sound_search.CLAP_MODEL, v, seg_start=s, seg_end=e)
    best = {}
    for ev in res["events"]:
        if ev["label"] != "말소리" and ev["score"] > best.get(ev["label"], 0.0):
            best[ev["label"]] = ev["score"]
    for g, sc in best.items():
        _put_tag(con, asset_id, g, sc, "ast_audioset")
    return {"sound_windows": len(res["emb_meta"]), "sound_events": [{"label": ev["label"], "start": round(ev["start"], 1),
            "end": round(ev["end"], 1), "score": round(ev["score"], 3)} for ev in res["events"] if ev["label"] != "말소리"]}


def add_asset(con, data, filename, title=None, note=None, log=None):
    """파일 바이트를 보관함에 저장하고 포맷별 파생(임베딩·태그)을 만든다. 같은 파일(SHA-256)은 기존 항목을 돌려준다."""
    t0 = time.time()
    data = bytes(data)
    kind = detect_kind(filename)
    sha = hashlib.sha256(data).hexdigest()
    old = con.execute("SELECT * FROM asset WHERE sha256=?", (sha,)).fetchone()
    if old:
        return {**dict(old), "duplicate": True}

    ext = Path(filename).suffix.lower()
    path = ASSET_DIR / f"{sha}{ext}"
    path.write_bytes(data)
    width = height = duration = None
    if kind == "image":
        img = Image.open(io.BytesIO(data)).convert("RGB")
        width, height = img.size
    elif kind in ("audio", "video"):
        duration = probe_duration(path)
    cur = con.execute(
        "INSERT INTO asset(sha256,kind,filename,path,mime,bytes,duration,width,height,title,note) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (sha, kind, filename, str(path), ext.lstrip("."), len(data), duration, width, height, title or Path(filename).stem, note),
    )
    asset_id = cur.lastrowid
    if log:
        log(f"[{filename}] {KIND_LABEL[kind]} 파생 데이터 만드는 중…")

    meta = {}
    if kind == "image":
        meta = _derive_image(con, asset_id, img)
        faces = [f for f in scene_index.detect_faces(path) if f[2] >= 0.5]
        meta["faces"] = len(faces)
        if faces and max(h for _, h, _ in faces) >= 0.22:
            _put_tag(con, asset_id, "인물 클로즈업", max(c for _, _, c in faces), scene_index.FACE_MODEL)
        if len(faces) >= 3:
            _put_tag(con, asset_id, "여러 인물", min(1.0, len(faces) / 6), scene_index.FACE_MODEL)
    elif kind == "audio":
        meta = _derive_sound(con, asset_id, path)
    elif kind == "video":
        frame_dir = ASSET_DIR / f"{sha}_frames"
        frame_dir.mkdir(exist_ok=True)
        frames = vision_search._extract_from_local_video(path, frame_dir, duration, step=2.0, log=log)
        pil = [Image.open(fp).convert("RGB") for _, _, fp in frames]
        for (pts, end_pts, _), v in zip(frames, vision_search.encode_images(pil)):
            _put_vec(con, asset_id, "siglip2_image", vision_search.VISION_MODEL, v, seg_start=pts, seg_end=end_pts)
        meta = {"frames": len(frames), "frame_dir": str(frame_dir), "thumb": frames[len(frames) // 2][2] if frames else None}
        meta.update(_derive_sound(con, asset_id, path))
    else:
        text = data.decode("utf-8-sig", errors="replace")
        chunks = _text_chunks(text)
        meta = {"chars": len(text), "chunks": len(chunks), "preview": text[:300]}
        _embed_texts(con, asset_id, chunks)
        con.execute("UPDATE asset SET meta_json=? WHERE asset_id=?", (json.dumps({**meta, "chunk_texts": chunks}, ensure_ascii=False), asset_id))
    if kind != "text":
        con.execute("UPDATE asset SET meta_json=? WHERE asset_id=?", (json.dumps(meta, ensure_ascii=False), asset_id))
    con.commit()
    dt = time.time() - t0
    log_run(con, None, f"asset_{kind}", dt, items=1, model=f"asset:{asset_id}")
    if log:
        log(f"[{filename}] 보관 완료 ({dt:.1f}초)")
    return {**get_asset(con, asset_id), "duplicate": False}


def get_asset(con, asset_id):
    r = con.execute("SELECT * FROM asset WHERE asset_id=?", (asset_id,)).fetchone()
    if not r:
        raise ValueError(f"보관함에 없는 자료입니다: {asset_id}")
    d = dict(r)
    d["meta"] = json.loads(d.pop("meta_json") or "{}")
    d["tags"] = [dict(t) for t in con.execute("SELECT label, score, source FROM asset_tag WHERE asset_id=? ORDER BY score DESC", (asset_id,))]
    d["spaces"] = {t["space"]: t["n"] for t in con.execute("SELECT space, COUNT(*) n FROM asset_vec WHERE asset_id=? GROUP BY space", (asset_id,))}
    return d


def list_assets(con, kind=None):
    sql = "SELECT asset_id FROM asset" + (" WHERE kind=?" if kind else "") + " ORDER BY asset_id DESC"
    return [get_asset(con, r["asset_id"]) for r in con.execute(sql, (kind,) if kind else ())]


def delete_asset(con, asset_id):
    """보관함 항목과 그 파생 데이터·원본 파일(보관함이 만든 것만)을 지운다."""
    a = get_asset(con, asset_id)
    con.execute("DELETE FROM asset_vec WHERE asset_id=?", (asset_id,))
    con.execute("DELETE FROM asset_tag WHERE asset_id=?", (asset_id,))
    con.execute("DELETE FROM asset WHERE asset_id=?", (asset_id,))
    con.commit()
    Path(a["path"]).unlink(missing_ok=True)
    if a["meta"].get("frame_dir"):
        shutil.rmtree(a["meta"]["frame_dir"], ignore_errors=True)
    return a


def _space_matrix(con, space):
    rows = con.execute(
        "SELECT v.asset_id, v.seg_start, v.seg_end, v.vec FROM asset_vec v WHERE v.space=? ORDER BY v.asset_id, v.seg_start", (space,)
    ).fetchall()
    if not rows:
        return [], None
    return [dict(r) for r in rows], np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])


def _best_per_asset(rows, sims, top_k, exclude=None):
    best = {}
    for r, s in zip(rows, sims):
        if r["asset_id"] == exclude:
            continue
        if s > best.get(r["asset_id"], (-9, None))[0]:
            best[r["asset_id"]] = (float(s), r)
    return sorted(best.items(), key=lambda x: -x[1][0])[:top_k]


def _hit(con, asset_id, score, why, r, ok_thr):
    a = get_asset(con, asset_id)
    return {**a, "score": round(score, 4), "why": why, "seg_start": r["seg_start"], "seg_end": r["seg_end"],
            "strong": score >= ok_thr}


def search_assets_by_image(con, image_input, top_k=8, exclude=None):
    img = Image.open(io.BytesIO(image_input)).convert("RGB") if isinstance(image_input, (bytes, bytearray)) else Image.open(image_input).convert("RGB")
    rows, mat = _space_matrix(con, "siglip2_image")
    if mat is None:
        return []
    sims = mat @ vision_search.encode_images([img])[0]
    return [_hit(con, aid, s, f"SigLIP2 시각 유사도 {s:.2f}", r, IMG_SIM_OK) for aid, (s, r) in _best_per_asset(rows, sims, top_k, exclude)]


def search_assets_by_audio(con, audio_input, filename="query.wav", top_k=8, exclude=None):
    src, _, tmp = sound_search._materialize(audio_input, filename)
    try:
        wins = [w for _, _, _, w in sound_search.iter_windows(src, specs=(("emb", sound_search.EMB_WIN, sound_search.EMB_HOP),),
                                                              max_sec=sound_search.QUERY_MAX_SEC)]
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    rows, mat = _space_matrix(con, "clap_audio")
    if mat is None or not wins:
        return []
    sims = (mat @ sound_search.encode_clap_audio(wins).T).max(axis=1)
    return [_hit(con, aid, s, f"CLAP 소리 유사도 {s:.2f}", r, AUD_SIM_OK) for aid, (s, r) in _best_per_asset(rows, sims, top_k, exclude)]


def search_assets_by_text(con, text, top_k=8):
    """한 문장으로 보관함 전체(텍스트·화면 글자·이미지 장면·소리)를 찾는다. 공간별 점수는 각자의 기준으로 정규화해 합친다."""
    found = {}

    def add(aid, score, why, r):
        if score > found.get(aid, (-9,))[0]:
            found[aid] = (score, why, r)

    rows, mat = _space_matrix(con, "text_e5")
    if mat is not None:
        q = index.embedder().encode(["query: " + text], normalize_embeddings=True, convert_to_numpy=True)[0]
        for aid, (s, r) in _best_per_asset(rows, mat @ q, top_k):
            add(aid, s / TXT_SIM_OK, f"글자·문서 의미 유사도 {s:.2f}", r)
    rows, mat = _space_matrix(con, "siglip2_image")
    if mat is not None:
        sims = mat @ vision_search.encode_visual_text(text)
        med = float(np.median(sims))
        for aid, (s, r) in _best_per_asset(rows, sims, top_k):
            if s - med >= 0.04 and s >= 0.11:
                add(aid, s / 0.13, f"장면 묘사 유사도 {s:.3f}", r)
    groups = sound_search.match_sound_groups(text)
    rows, mat = _space_matrix(con, "clap_audio")
    if mat is not None and groups:
        tv = sound_search.encode_clap_text([p for g in groups for p in sound_search.SOUND_GROUPS[g]["en"]])
        for aid, (s, r) in _best_per_asset(rows, (mat @ tv.T).max(axis=1), top_k):
            if s >= sound_search.CLAP_TXT_OK:
                add(aid, s / sound_search.CLAP_TXT_OK, f"소리 묘사 유사도 {s:.2f}", r)
    labels = set(groups) | set(scene_index.match_scene_labels(text))
    if labels:
        for t in con.execute(f"SELECT asset_id, label, score FROM asset_tag WHERE label IN ({','.join('?' * len(labels))})", list(labels)):
            add(t["asset_id"], 1.0 + (t["score"] or 0), f"자동 태그 '{t['label']}' 일치", {"seg_start": 0.0, "seg_end": 0.0})
    ranked = sorted(found.items(), key=lambda x: -x[1][0])[:top_k]
    return [{**get_asset(con, aid), "score": round(sc, 4), "why": why, "seg_start": r["seg_start"], "seg_end": r["seg_end"],
             "strong": sc >= 1.0} for aid, (sc, why, r) in ranked]


def similar_assets(con, asset_id, top_k=8):
    """보관함 자료와 비슷한 다른 보관함 자료(같은 모델 공간끼리 비교)."""
    a = get_asset(con, asset_id)
    if a["kind"] == "image":
        return search_assets_by_image(con, a["path"], top_k, exclude=asset_id)
    if a["kind"] in ("audio", "video") and a["spaces"].get("clap_audio"):
        return search_assets_by_audio(con, a["path"], top_k=top_k, exclude=asset_id)
    if a["kind"] == "text":
        return [h for h in search_assets_by_text(con, " ".join(a["meta"].get("chunk_texts", [])[:2])[:500], top_k + 1)
                if h["asset_id"] != asset_id][:top_k]
    return []


def find_in_archive(con, asset_id, top_k=5, video_ids=None):
    """보관함 자료가 방송 아카이브 어디에 나오는지: 이미지→장면 위치, 음원→정확 위치+비슷한 소리, 영상→대표 프레임+음원."""
    import audio_search

    a = get_asset(con, asset_id)
    out = {}
    if a["kind"] == "image":
        out["image"] = vision_search.search_by_image(con, a["path"], top_k=top_k, video_ids=video_ids)
    if a["kind"] == "video" and a["meta"].get("thumb"):
        out["image"] = vision_search.search_by_image(con, a["meta"]["thumb"], top_k=top_k, video_ids=video_ids)
    if a["kind"] in ("audio", "video"):
        out["exact_audio"] = audio_search.search_by_audio(con, a["path"], top_k=top_k, video_ids=video_ids)
        out["similar_sound"] = sound_search.search_similar_sound(con, a["path"], top_k=top_k, video_ids=video_ids)
    if a["kind"] == "text":
        import search as text_search

        out["text"] = text_search.search(con, " ".join(a["meta"].get("chunk_texts", [])[:1])[:200], top_k=top_k, video_ids=video_ids)
    return out
