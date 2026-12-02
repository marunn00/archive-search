"""이미지 기반 유사 장면 검색 엔진:
- 키프레임 수집: 로컬 영상은 ffmpeg showinfo PTS(정확한 표시 시각) + 변화 감지 게이팅,
  유튜브 영상은 초고속 스토리보드(sb0, 320x180) 타일 또는 저해상도 영상 추출 지원
- 특징 표현: SigLIP2(google/siglip2-base-patch16-224, MPS 가속) 의미 벡터 + 64비트 dHash + 48차원 색감 히스토그램
- 검색 판정: Tern식 3중 시각 잡음 바닥(절대 유사도 + 중앙값 대비 돌출 격차 + 1위 비율) + 시간축 NMS 병합
- 결과 보강: 매칭된 시각 구간의 온전한 문장(sentence) + 7개 축 개체 태그 + 선택적 쿼리 이미지 OCR
"""
import concurrent.futures
import io
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageStat
import yt_dlp

from common import FFMPEG, HEADLINE_MIN_CHARS, KEYFRAME_DIR, MEDIA_DIR, connect, log_run, tc
from ingest import YDL_BASE
import ktv_source

VISION_MODEL = "google/siglip2-base-patch16-224"
USAGE_CAUTION_TERMS = ("자료화면", "화면 제공", "화면제공", "사진 제공", "영상 제공", "제공:", "출처:")
PAD = 2.0
CLUSTER_GAP = 12.0

# 3중 시각 잡음 바닥 기준(5시간 41분 1,861프레임 실측 교정: 실제 일치 0.82~0.96 vs 무관 이미지 ≤0.66)
IMG_SEM_OK = 0.78
IMG_GAP_OK = 0.14
IMG_SEM_REVIEW = 0.70
IMG_GAP_REVIEW = 0.10
IMG_DHASH_EXACT = 0.88

_kf_cache = {"n": -1, "db_id": None}


def invalidate_cache():
    _kf_cache.update(n=-1, db_id=None)


@lru_cache(maxsize=1)
def _vision_bundle():
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(VISION_MODEL)
    model = AutoModel.from_pretrained(VISION_MODEL).to(device)
    model.eval()
    return processor, model, device


def _extract_tensor(out):
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def encode_images(pil_images, batch_size=32):
    """PIL Image 리스트 → L2 정규화 float32 SigLIP2 임베딩 행렬."""
    import torch

    if not pil_images:
        return np.zeros((0, 0), dtype=np.float32)
    processor, model, device = _vision_bundle()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(pil_images), batch_size):
            batch = [im.convert("RGB") for im in pil_images[i:i + batch_size]]
            inputs = processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            feats = _extract_tensor(model.get_image_features(**inputs)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            chunks.append(feats.cpu().numpy().astype(np.float32))
    return np.vstack(chunks)


def encode_visual_text(text):
    """텍스트 설명 → SigLIP2 텍스트 임베딩(L2 정규화 float32)."""
    import torch

    processor, model, device = _vision_bundle()
    with torch.no_grad():
        inputs = processor(text=[text], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = _extract_tensor(model.get_text_features(**inputs)).float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return feats[0].cpu().numpy().astype(np.float32)


def dhash64(img: Image.Image) -> int:
    """64비트 지각 해시(dHash)를 SQLite signed 64-bit 정수로 반환."""
    arr = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    uval = 0
    for b in bits:
        uval = (uval << 1) | int(b)
    return uval - (1 << 64) if uval >= (1 << 63) else uval


def _dhash_similarities(q_hash: int, db_hashes: np.ndarray) -> np.ndarray:
    mask = (1 << 64) - 1
    qu = int(q_hash) & mask
    out = np.empty(len(db_hashes), dtype=np.float32)
    for i, h in enumerate(db_hashes):
        diff = qu ^ (int(h) & mask)
        out[i] = 1.0 - (diff.bit_count() / 64.0)
    return out


def color_hist(img: Image.Image) -> np.ndarray:
    """RGB 각 16빈(총 48차원) L2 정규화 색감 히스토그램."""
    arr = np.asarray(img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR))
    hists = [np.histogram(arr[:, :, c], bins=16, range=(0, 256))[0] for c in range(3)]
    v = np.concatenate(hists).astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _extract_from_local_video(video_path: Path, out_dir: Path, duration: float, step=2.0, log=None):
    """ffmpeg showinfo 필터로 정확한 PTS를 읽어 변화 감지 게이팅 후 키프레임 저장."""
    raw_dir = out_dir / "_raw"
    shutil.rmtree(raw_dir, ignore_errors=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if log:
        log(f"로컬 영상 키프레임 추출 중({step}초 간격, showinfo PTS)…")
    cmd = [
        str(FFMPEG), "-hide_banner", "-y", "-i", str(video_path),
        "-vf", f"fps=1/{step},scale=384:-2,showinfo", "-q:v", "4",
        str(raw_dir / "r_%06d.jpg"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        shutil.rmtree(raw_dir, ignore_errors=True)
        raise RuntimeError(proc.stderr[-1200:])

    pts_list = [float(x) for x in re.findall(r"pts_time:(\d+(?:\.\d+)?)", proc.stderr)]
    raw_files = sorted(raw_dir.glob("r_*.jpg"))
    if not raw_files:
        shutil.rmtree(raw_dir, ignore_errors=True)
        return []

    kept = []
    prev_small = None
    for idx, fp in enumerate(raw_files):
        pts = pts_list[idx] if idx < len(pts_list) else idx * step
        with Image.open(fp) as im:
            small = im.convert("L").resize((64, 36))
            changed = (
                prev_small is None
                or ImageStat.Stat(ImageChops.difference(small, prev_small)).mean[0] > 3.5
                or (idx - kept[-1][3] >= 6 if kept else True)
            )
            if changed:
                dst = out_dir / f"kf_{len(kept):05d}.jpg"
                im.convert("RGB").save(dst, "JPEG", quality=85)
                kept.append([pts, pts + step, dst, idx])
                prev_small = small

    shutil.rmtree(raw_dir, ignore_errors=True)
    # 각 키프레임의 end_pts를 다음 키프레임 시작 시각으로 연결해 빈틈 없는 반개구간 생성
    for i in range(len(kept)):
        nxt = kept[i + 1][0] if i + 1 < len(kept) else max(duration or 0.0, kept[i][0] + step)
        kept[i][1] = max(kept[i][0] + 0.5, min(nxt, kept[i][0] + step * 8))
    return [(k[0], k[1], k[2]) for k in kept]


def _download_bytes(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read()


def _extract_from_youtube_storyboard(url: str, out_dir: Path, duration: float, log=None):
    """유튜브 sb0(320x180) 스토리보드 스프라이트를 병렬 다운로드해 초고속 키프레임 추출."""
    if log:
        log("유튜브 스토리보드(sb0 320×180) 메타 조회 중…")
    with yt_dlp.YoutubeDL(YDL_BASE) as ydl:
        info = ydl.extract_info(url, download=False)
    fmts = info.get("formats") or []
    sb = next((f for f in fmts if f.get("format_id") == "sb0"), None)
    if sb is None:
        sb = next((f for f in fmts if f.get("format_id") == "sb1"), None)
    if sb is None or not sb.get("fragments"):
        return []

    rows_n = int(sb.get("rows") or 3)
    cols_n = int(sb.get("columns") or 3)
    tile_w = int(sb.get("width") or 320)
    tile_h = int(sb.get("height") or 180)
    frags = sb["fragments"]
    dur = float(duration or info.get("duration") or 0.0)
    if log:
        log(f"스토리보드 시트 {len(frags)}장({tile_w}×{tile_h}, {rows_n}×{cols_n}) 병렬 내려받는 중…")

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        sheets = list(ex.map(lambda f: _download_bytes(f["url"]), frags))

    kept = []
    prev_small = None
    t_cursor = 0.0
    for f_idx, (frag, raw) in enumerate(zip(frags, sheets)):
        f_dur = float(frag.get("duration") or (dur / max(1, len(frags))))
        per_tile = f_dur / max(1, rows_n * cols_n)
        sheet_im = Image.open(io.BytesIO(raw)).convert("RGB")
        sw, sh = sheet_im.size
        act_cols = max(1, sw // tile_w)
        act_rows = max(1, sh // tile_h)

        for r in range(act_rows):
            for c in range(act_cols):
                t_idx = r * act_cols + c
                pts = t_cursor + t_idx * per_tile
                if dur > 0 and pts >= dur:
                    break
                tile = sheet_im.crop((c * tile_w, r * tile_h, (c + 1) * tile_w, (r + 1) * tile_h))
                small = tile.convert("L").resize((64, 36))
                # 마지막 시트의 빈 검은 타일 제외
                if f_idx == len(frags) - 1 and ImageStat.Stat(small).mean[0] < 2.0 and ImageStat.Stat(small).stddev[0] < 1.5:
                    continue
                changed = (
                    prev_small is None
                    or ImageStat.Stat(ImageChops.difference(small, prev_small)).mean[0] > 3.0
                    or len(kept) == 0
                )
                if changed:
                    dst = out_dir / f"kf_{len(kept):05d}.jpg"
                    tile.save(dst, "JPEG", quality=88)
                    end_pts = min(dur, pts + per_tile) if dur > 0 else pts + per_tile
                    kept.append((round(pts, 3), round(max(end_pts, pts + 0.5), 3), dst))
                    prev_small = small
        t_cursor += f_dur
    return kept


def index_video_visual(con, video_id: str, step=2.0, prefer_storyboard=True, log=None, media_path=None):
    """지정한 영상의 시각 키프레임·dHash·색감·SigLIP2 임베딩을 구축."""
    t0 = time.time()
    row = con.execute("SELECT video_id, title, url, path, duration FROM media WHERE video_id=?", (video_id,)).fetchone()
    if not row:
        raise ValueError(f"영상을 찾을 수 없습니다: {video_id}")

    out_dir = KEYFRAME_DIR / video_id
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    override_path = Path(media_path) if media_path else None
    local_path = Path(row["path"]) if row["path"] else None
    duration = float(row["duration"] or 0.0)
    frames = []
    source = ""

    if override_path and override_path.exists():
        frames = _extract_from_local_video(override_path, out_dir, duration, step=step, log=log)
        source = f"ktv_360p_showinfo_{step}s" if ktv_source.is_ktv_url(row["url"]) else f"ffmpeg_showinfo_{step}s"
    elif local_path and local_path.exists():
        frames = _extract_from_local_video(local_path, out_dir, duration, step=step, log=log)
        source = f"ffmpeg_showinfo_{step}s"
    elif row["url"] and ktv_source.is_ktv_url(row["url"]):
        info = ktv_source.resolve_ktv(row["url"])
        if log:
            log(f"KTV 360P 스트림에서 키프레임 추출 중({step}초 간격)…")
        frames = _extract_from_local_video(info["stream_low"], out_dir, duration or info["duration"], step=step, log=log)
        source = f"ktv_360p_showinfo_{step}s"
    elif row["url"] and prefer_storyboard:
        frames = _extract_from_youtube_storyboard(row["url"], out_dir, duration, log=log)
        source = "youtube_storyboard_sb0"

    if not frames and row["url"] and not ktv_source.is_ktv_url(row["url"]):
        # 스토리보드가 없거나 정밀 추출을 원할 때 360p 저용량 영상으로 추출
        if log:
            log("저해상도 영상(360p 이하) 임시 내려받기 중…")
        tmp_dir = Path(tempfile.mkdtemp(dir=MEDIA_DIR))
        try:
            opts = dict(
                YDL_BASE,
                format="bv*[height<=360][ext=mp4]/b[height<=360]/worst[ext=mp4]/worst",
                outtmpl=str(tmp_dir / f"{video_id}.%(ext)s"),
            )
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([row["url"]])
            dl_file = next(tmp_dir.glob(f"{video_id}.*"))
            frames = _extract_from_local_video(dl_file, out_dir, duration, step=step, log=log)
            source = f"yt_360p_showinfo_{step}s"
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if not frames:
        raise RuntimeError(f"키프레임을 추출하지 못했습니다: {video_id}")

    if log:
        log(f"SigLIP2 시각 임베딩 계산 중({len(frames)}장, 첫 실행은 모델 약 1.5GB 내려받음)…")
    pil_list = []
    dhashes = []
    chists = []
    for _, _, fp in frames:
        im = Image.open(fp).convert("RGB")
        pil_list.append(im)
        dhashes.append(dhash64(im))
        chists.append(color_hist(im))

    vecs = encode_images(pil_list, batch_size=32)
    for im in pil_list:
        im.close()

    con.execute("DELETE FROM keyframe WHERE video_id=?", (video_id,))
    con.executemany(
        "INSERT INTO keyframe(video_id,pts,end_pts,path,dhash,color_hist,source,vec_model,vec) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        [
            (video_id, pts, end_pts, str(fp), dh, ch.tobytes(), source, VISION_MODEL, v.tobytes())
            for (pts, end_pts, fp), dh, ch, v in zip(frames, dhashes, chists, vecs)
        ],
    )
    con.commit()
    invalidate_cache()
    dt = time.time() - t0
    log_run(con, video_id, "index_visual", dt, items=len(frames), model=f"{VISION_MODEL}|{source}")
    if log:
        log(f"시각 색인 완료: [{video_id}] 키프레임 {len(frames)}장 ({source}, {dt:.1f}초)")
    return {"video_id": video_id, "keyframes": len(frames), "source": source, "seconds": round(dt, 2)}


def _load_keyframe_cache(con):
    n = con.execute("SELECT COUNT(*) FROM keyframe WHERE vec IS NOT NULL").fetchone()[0]
    if _kf_cache["n"] != n or _kf_cache["db_id"] != id(con):
        rows = con.execute(
            "SELECT kf_id, video_id, pts, end_pts, path, dhash, color_hist, source, vec "
            "FROM keyframe WHERE vec IS NOT NULL ORDER BY kf_id"
        ).fetchall()
        if not rows:
            _kf_cache.update(n=0, db_id=id(con), rows=[], mat=None, cmat=None, dhashes=None)
        else:
            _kf_cache.update(
                n=n,
                db_id=id(con),
                rows=[dict(r) for r in rows],
                mat=np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows]),
                cmat=np.vstack([
                    np.frombuffer(r["color_hist"], dtype=np.float32) if r["color_hist"] else np.zeros(48, dtype=np.float32)
                    for r in rows
                ]),
                dhashes=np.array([r["dhash"] or 0 for r in rows], dtype=object),
            )
    return _kf_cache


def _enrich_media_results(con, results):
    """시각·음원 매칭 구간에 온전한 한 문장(sentence)·7개 축 개체·±30초 문맥·사용 주의 표시를 결합."""
    meta = {r["video_id"]: dict(r) for r in con.execute("SELECT video_id, title, url, path, duration, license FROM media")}
    fixed_sent = {
        r["sent_id"]: r["new_text"]
        for r in con.execute(
            "SELECT sent_id, new_text FROM feedback WHERE action='fix_text' AND sent_id IS NOT NULL AND new_text IS NOT NULL ORDER BY fb_id"
        )
    }
    for i, r in enumerate(results, 1):
        r["rank"] = i
        m = meta.get(r["video_id"], {})
        r.update({k: m.get(k) for k in ("title", "url", "path", "license")})

        mid = (r["start"] + r["end"]) / 2.0
        sents = []
        for s in con.execute(
            "SELECT sent_id, track, start, end, text FROM sentence "
            "WHERE video_id=? AND end > ? AND start < ? ORDER BY start",
            (r["video_id"], r["start"] - 4.0, r["end"] + 4.0),
        ):
            d = dict(s)
            if d["sent_id"] in fixed_sent:
                d["text"] = fixed_sent[d["sent_id"]]
            sents.append(d)

        if sents:
            # 대표 문장은 말·자막 문장 우선, 화면 글자(OCR) 조각은 말·자막이 없을 때만. 같은 조건이면 온전한 길이의 가까운 문장
            best = min(sents, key=lambda x: (x["track"] == "ocr", len(x["text"]) < HEADLINE_MIN_CHARS,
                                             abs(((x["start"] + x["end"]) / 2.0) - mid)))
            r["headline_sentence"] = best["text"]
            r["headline_sent_id"] = best["sent_id"]
            r["headline_start"] = best["start"]
            r["headline_end"] = best["end"]
        else:
            r["headline_sentence"] = "(해당 구간에 연결된 자막/발화 문장이 없습니다)"
            r["headline_sent_id"] = None
            r["headline_start"] = r["start"]
            r["headline_end"] = r["end"]
        r["sentences"] = sents[:6]

        ent_by_facet = {}
        for er in con.execute(
            "SELECT DISTINCT facet, canonical FROM entity_tag "
            "WHERE video_id=? AND end > ? AND start < ? ORDER BY facet, canonical",
            (r["video_id"], r["start"] - 4.0, r["end"] + 4.0),
        ):
            ent_by_facet.setdefault(er["facet"], [])
            if er["canonical"] not in ent_by_facet[er["facet"]]:
                ent_by_facet[er["facet"]].append(er["canonical"])
        r["entities"] = ent_by_facet

        ctx_sents = []
        for cx in con.execute(
            "SELECT sent_id, track, start, end, text FROM sentence "
            "WHERE video_id=? AND track IN ('sub','asr') AND end > ? AND start < ? ORDER BY start",
            (r["video_id"], r["start"] - 30.0, r["end"] + 30.0),
        ):
            d = dict(cx)
            if d["sent_id"] in fixed_sent:
                d["text"] = fixed_sent[d["sent_id"]]
            ctx_sents.append(d)
        r["context_sentences"] = ctx_sents
        r["context"] = [
            dict(x)
            for x in con.execute(
                "SELECT track, start, end, text FROM segment WHERE video_id=? AND track IN ('sub','asr') "
                "AND end > ? AND start < ? ORDER BY start",
                (r["video_id"], r["start"] - 15.0, r["end"] + 15.0),
            )
        ]
        blob = " ".join(x["text"] for x in ctx_sents)
        r["usage_warnings"] = [w for w in USAGE_CAUTION_TERMS if w in blob]


def _ocr_pil_image(img: Image.Image) -> str:
    """macOS Apple Vision(ocrmac)으로 업로드된 질의 이미지 속 텍스트를 추출(선택)."""
    try:
        from ocrmac import ocrmac
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp = Path(tf.name)
        try:
            img.convert("RGB").save(tmp, "PNG")
            res = ocrmac.OCR(str(tmp), language_preference=["ko-KR", "en-US"], recognition_level="accurate").recognize()
            texts = [r[0].strip() for r in res if r[1] >= 0.45 and len(r[0].strip()) >= 2]
            return " ".join(texts)
        finally:
            tmp.unlink(missing_ok=True)
    except Exception:
        return ""


def search_by_image(con, image_input, top_k=5, video_ids=None, use_ocr=False):
    """업로드한 이미지(경로/바이트/PIL)와 가장 유사한 방송 장면 구간을 검색."""
    t0 = time.time()
    if isinstance(image_input, (str, Path)):
        q_img = Image.open(image_input).convert("RGB")
        label = Path(image_input).name
    elif isinstance(image_input, (bytes, bytearray)):
        q_img = Image.open(io.BytesIO(image_input)).convert("RGB")
        label = "uploaded_image"
    elif isinstance(image_input, Image.Image):
        q_img = image_input.convert("RGB")
        label = "image"
    else:
        raise ValueError("지원하지 않는 이미지 입력 형식입니다.")

    cache = _load_keyframe_cache(con)
    if cache["mat"] is None or len(cache["rows"]) == 0:
        return {
            "query": f"이미지 검색: {label}",
            "mode": "image",
            "status": "no_match",
            "reason": "아직 시각 색인(키프레임)이 구축된 영상이 없습니다.",
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "results": [],
        }

    # 영상 범위 필터 인덱스
    if video_ids:
        vset = set(video_ids)
        idxs = [i for i, r in enumerate(cache["rows"]) if r["video_id"] in vset]
    else:
        idxs = list(range(len(cache["rows"])))

    if not idxs:
        return {
            "query": f"이미지 검색: {label}",
            "mode": "image",
            "status": "no_match",
            "reason": "선택한 영상에 시각 색인이 없습니다.",
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "results": [],
        }

    q_vec = encode_images([q_img])[0]
    q_dh = dhash64(q_img)
    q_ch = color_hist(q_img)

    sub_mat = cache["mat"][idxs]
    sub_cmat = cache["cmat"][idxs]
    sub_dh = cache["dhashes"][idxs]

    sem_sims = sub_mat @ q_vec
    dh_sims = _dhash_similarities(q_dh, sub_dh)
    col_sims = sub_cmat @ q_ch
    # 색감 히스토그램 비중을 낮추고(0.08→0.04) SigLIP2 의미 벡터 비중을 높여(0.78→0.84) 배경 색감만으로 다른 건물/실내가 뜨는 오매칭을 줄인다
    combined = 0.84 * sem_sims + 0.12 * dh_sims + 0.04 * col_sims

    top1_sem = float(sem_sims.max())
    med_sem = float(np.median(sem_sims))
    sem_gap = top1_sem - med_sem
    top1_dh = float(dh_sims.max())
    top1_comb = float(combined.max())

    # Tern 3중 시각 잡음 바닥 판정(단색/단순 도형의 dHash 우연 일치 방지를 위해 의미 유사도 하한 동시 적용)
    if (top1_sem >= IMG_SEM_OK and sem_gap >= IMG_GAP_OK) or (top1_dh >= IMG_DHASH_EXACT and top1_sem >= 0.74):
        status = "ok"
    elif (top1_sem >= IMG_SEM_REVIEW and sem_gap >= IMG_GAP_REVIEW) or (top1_dh >= 0.84 and top1_sem >= 0.70):
        status = "needs_review"
    else:
        status = "no_match"

    # 후보별 의미 유사도 하한 적용: needs_review/no_match에서 색감만 비슷한 무관 프레임이 2~5위로 섞이는 현상 방지
    cand_sem_floor = max(med_sem + 0.08, 0.66) if status == "needs_review" else (med_sem + 0.10)
    order = np.argsort(-combined)[: min(60, len(idxs))]
    picked = []
    if status != "no_match":
        for pos in order:
            if float(sem_sims[pos]) < cand_sem_floor and float(dh_sims[pos]) < IMG_DHASH_EXACT:
                continue
            if float(combined[pos]) < top1_comb * 0.84 and len(picked) >= top_k:
                break
            row = cache["rows"][idxs[pos]]
            picked.append({
                "video_id": row["video_id"],
                "pts": float(row["pts"]),
                "end_pts": float(row["end_pts"]),
                "frame_path": row["path"],
                "source": row["source"],
                "score": float(combined[pos]),
                "sem_sim": float(sem_sims[pos]),
                "dhash_sim": float(dh_sims[pos]),
                "color_sim": float(col_sims[pos]),
            })

    # 영상별 근접 프레임 묶기
    by_vid = {}
    for p in picked:
        by_vid.setdefault(p["video_id"], []).append(p)

    clusters = []
    for vid, items in by_vid.items():
        items.sort(key=lambda x: x["pts"])
        cur = [items[0]]
        for x in items[1:]:
            if x["pts"] - max(y["end_pts"] for y in cur) <= CLUSTER_GAP and x["end_pts"] - cur[0]["pts"] <= 45.0:
                cur.append(x)
            else:
                clusters.append(cur)
                cur = [x]
        clusters.append(cur)

    results = []
    for cl in clusters:
        best = max(cl, key=lambda x: x["score"])
        core_s = min(x["pts"] for x in cl)
        core_e = max(x["end_pts"] for x in cl)
        exact = best["dhash_sim"] >= IMG_DHASH_EXACT or (best["sem_sim"] >= 0.88 and sem_gap >= 0.18)
        results.append({
            "video_id": best["video_id"],
            "start": core_s,
            "end": core_e,
            "env_start": max(0.0, core_s - PAD),
            "env_end": core_e + PAD,
            "peak_pts": best["pts"],
            "frame_path": best["frame_path"],
            "score": round(best["score"], 4),
            "sem_sim": round(best["sem_sim"], 3),
            "dhash_sim": round(best["dhash_sim"], 3),
            "color_sim": round(best["color_sim"], 3),
            "coverage": round(best["sem_sim"], 3),
            "match_kind": "정확 프레임 일치" if exact else "시각 유사 장면",
            "needs_review": status != "ok",
            "channels": ["visual"],
            "matched": [],
            "missing": [],
            "evidence": [{"track": "visual", "start": best["pts"], "end": best["end_pts"], "text": f"시각 유사도 {best['sem_sim']:.2f} / dHash {best['dhash_sim']:.2f}"}],
        })

    results.sort(key=lambda x: -x["score"])
    results = results[:top_k]
    _enrich_media_results(con, results)

    query_ocr = _ocr_pil_image(q_img) if use_ocr else ""
    return {
        "query": f"이미지 검색: {label}",
        "mode": "image",
        "status": status,
        "noise_floor": {
            "top1_sem": round(top1_sem, 3),
            "median_sem": round(med_sem, 3),
            "sem_gap": round(sem_gap, 3),
            "top1_dhash": round(top1_dh, 3),
        },
        "query_ocr_text": query_ocr,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "results": results,
    }


def search_by_visual_text(con, query_text: str, top_k=5, video_ids=None):
    """텍스트 설명으로 SigLIP2 시각 키프레임 직접 검색(보너스 멀티모달 기능)."""
    t0 = time.time()
    cache = _load_keyframe_cache(con)
    if cache["mat"] is None or len(cache["rows"]) == 0:
        return {"query": query_text, "mode": "visual_text", "status": "no_match", "results": [], "elapsed_ms": 0.0}

    idxs = [i for i, r in enumerate(cache["rows"]) if not video_ids or r["video_id"] in video_ids]
    if not idxs:
        return {"query": query_text, "mode": "visual_text", "status": "no_match", "results": [], "elapsed_ms": 0.0}

    q_vec = encode_visual_text(query_text)
    sims = cache["mat"][idxs] @ q_vec
    top1 = float(sims.max())
    med = float(np.median(sims))
    gap = top1 - med
    status = "ok" if (top1 >= 0.11 and gap >= 0.04) else ("needs_review" if gap >= 0.025 else "no_match")

    order = np.argsort(-sims)[: min(40, len(idxs))]
    results = []
    seen = []
    for pos in order:
        row = cache["rows"][idxs[pos]]
        pts = float(row["pts"])
        if any(v == row["video_id"] and abs(t - pts) < CLUSTER_GAP for v, t in seen):
            continue
        seen.append((row["video_id"], pts))
        results.append({
            "video_id": row["video_id"],
            "start": pts,
            "end": float(row["end_pts"]),
            "env_start": max(0.0, pts - PAD),
            "env_end": float(row["end_pts"]) + PAD,
            "peak_pts": pts,
            "frame_path": row["path"],
            "score": round(float(sims[pos]), 4),
            "sem_sim": round(float(sims[pos]), 3),
            "dhash_sim": 0.0,
            "color_sim": 0.0,
            "coverage": round(float(sims[pos]), 3),
            "match_kind": "텍스트→시각 일치",
            "needs_review": status != "ok",
            "channels": ["visual"],
            "matched": [],
            "missing": [],
            "evidence": [{"track": "visual", "start": pts, "end": float(row["end_pts"]), "text": f"SigLIP2 텍스트-장면 유사도 {float(sims[pos]):.3f}"}],
        })
        if len(results) >= top_k:
            break

    _enrich_media_results(con, results)
    return {
        "query": query_text,
        "mode": "visual_text",
        "status": status,
        "noise_floor": {"top1_sem": round(top1, 3), "median_sem": round(med, 3), "sem_gap": round(gap, 3)},
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "results": results,
    }
