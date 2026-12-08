"""RAG·색인 이식형 저장소(rag_store):
- 저장 건전성 자동 검수(audit_storage) 및 누락 자동 보완(repair_and_sync)
- RAG 청크 JSONL 내보내기(온전한 문장 + 원본 구간 + 앞뒤 문맥 + 7개 축 개체)
- 완전 이식형 .ragpack.zip 내보내기 / SHA-256 무결성 검증 / 재계산 없는 불러오기·병합
  (v2: 키프레임·썸네일·장면 태그·컷·소리 이벤트·소리 임베딩 포함, v1 패키지도 불러오기 가능)
- 실행 중에도 안전한 SQLite 온라인 백업(.db)
"""
import bisect
import hashlib
import io
import json
import sqlite3
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import DB_PATH, FACET_META, FACET_ORDER, KEYFRAME_DIR, log_run, tc
import entities
import index
import model_hub
import search

SCHEMA_VERSION = "archive-ragpack-v2"
SUPPORTED_VERSIONS = ("archive-ragpack-v1", "archive-ragpack-v2")

README_FORMAT = """# archive-search 이식형 RAG·색인 패키지 (.ragpack.zip)

이 압축 파일은 영상 원본을 다시 받아쓰기·임베딩하지 않고도 다른 PC, 팀원, 외부 RAG 파이프라인(LangChain/LlamaIndex/Qdrant)에서 바로 사용할 수 있는 자기완결형 저장 포맷입니다.

## 포함 파일
- `manifest.json`: 스키마 버전, 임베딩 모델, 건수, 모든 파일의 SHA-256 해시
- `media.json`: 영상 메타데이터(ID, 제목, URL, 길이, 라이선스)
- `raw_segments.jsonl`: 원본 시간축 자막·음성·OCR 세그먼트(원본 불변 보존)
- `sentences.jsonl`: 복원된 온전한 한국어 문장 + 원본 세그먼트 연결 ID
- `rag_chunks.jsonl`: 외부 LLM·벡터 DB에 바로 넣는 RAG 문서(온전한 문장 + 앞뒤 문맥 + 7개 축 개체 + 타임코드)
- `entities.jsonl`: 7개 축(인물·직업·노인/연령·물체·시기·이벤트·장소) 개체 태그
- `aliases.json`: 구어·오타·의역 별칭 사전
- `embeddings.npz`: 문장창 벡터(`seg_vecs`) + 7개 축 전용 벡터(`facet_vecs`) (float32, L2 정규화)
  + v2: 키프레임 SigLIP2 벡터(`kf_vecs`)·색감(`kf_color`), 소리 임베딩 CLAP 창 벡터(`audio_emb_vecs`)
- (v2) `keyframes.jsonl` + `keyframes/<video_id>/*.jpg`: 시각 키프레임 메타·썸네일(이미지 검색·장면 검색용)
- (v2) `shots.jsonl`: 컷(장면 구간)과 대표 프레임 시각(`rep_pts`)
- (v2) `scene_tags.jsonl`: 장면 속성·인물(얼굴 수 기반, 신원 미식별) 태그 — 키프레임은 (video_id, pts)로 연결
- (v2) `sound_events.jsonl`: 소리 이벤트 구간(박수·웃음·음악 등, AST AudioSet 근거 라벨 포함)
- (v2) `audio_emb.jsonl`: 소리 임베딩 창의 시간·음량 메타(벡터는 `audio_emb_vecs`와 같은 순서)
- 음향 지문(정확 음원 위치 검색용)은 용량이 커서 제외합니다. 받은 쪽에서 '음원 색인'을 다시 만들면 됩니다(1시간당 약 20초).

## Python에서 바로 읽기
```python
import json, zipfile, numpy as np
with zipfile.ZipFile("archive.ragpack.zip") as zf:
    chunks = [json.loads(line) for line in zf.read("rag_chunks.jsonl").decode().splitlines()]
    emb = np.load(zf.open("embeddings.npz"))
    print(len(chunks), emb["seg_vecs"].shape, emb["facet_vecs"].shape)
```
"""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonl(rows) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")).encode("utf-8")


def _read_jsonl(zf, name):
    return [json.loads(line) for line in zf.read(name).decode("utf-8").splitlines() if line.strip()]


def audit_storage(con, db_path=None):
    """DB 내 원본·파생·임베딩·개체 무결성을 점검하고 요약 리포트를 반환."""
    n_media = con.execute("SELECT COUNT(*) FROM media").fetchone()[0]
    n_seg = con.execute("SELECT COUNT(*) FROM segment").fetchone()[0]
    n_sent = con.execute("SELECT COUNT(*) FROM sentence").fetchone()[0]
    n_mapped = con.execute("SELECT COUNT(DISTINCT seg_id) FROM seg_sent_map").fetchone()[0]
    n_seg_vec = con.execute("SELECT COUNT(*) FROM seg_vec").fetchone()[0]
    n_ent = con.execute("SELECT COUNT(*) FROM entity_tag").fetchone()[0]
    n_ent_unique = con.execute("SELECT COUNT(*) FROM (SELECT DISTINCT facet, canonical FROM entity_tag)").fetchone()[0]
    n_facet_vec = con.execute("SELECT COUNT(*) FROM facet_vec").fetchone()[0]
    n_alias = con.execute("SELECT COUNT(*) FROM alias").fetchone()[0]
    n_fb = con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    n_fts = con.execute("SELECT COUNT(*) FROM fts").fetchone()[0]
    n_kf = con.execute("SELECT COUNT(*) FROM keyframe").fetchone()[0]
    n_kf_vid = con.execute("SELECT COUNT(DISTINCT video_id) FROM keyframe").fetchone()[0]
    n_aud_vid = con.execute("SELECT COUNT(*) FROM audio_track").fetchone()[0]
    n_aud_fp = con.execute("SELECT COUNT(*) FROM audio_fp").fetchone()[0]
    n_shot = con.execute("SELECT COUNT(*) FROM shot").fetchone()[0]
    n_scene = con.execute("SELECT COUNT(*) FROM scene_tag").fetchone()[0]
    n_sev = con.execute("SELECT COUNT(*) FROM sound_event WHERE label != '말소리'").fetchone()[0]
    n_aemb = con.execute("SELECT COUNT(*) FROM audio_emb").fetchone()[0]
    n_aemb_vid = con.execute("SELECT COUNT(DISTINCT video_id) FROM audio_emb").fetchone()[0]
    n_ocr = con.execute("SELECT COUNT(*) FROM segment WHERE track='ocr'").fetchone()[0]
    n_asset = con.execute("SELECT COUNT(*) FROM asset").fetchone()[0]

    bad_seg = con.execute("SELECT COUNT(*) FROM segment WHERE end <= start OR start < 0").fetchone()[0]
    bad_sent = con.execute("SELECT COUNT(*) FROM sentence WHERE end <= start OR start < 0").fetchone()[0]
    bad_ent = con.execute("SELECT COUNT(*) FROM entity_tag WHERE end <= start OR start < 0").fetchone()[0]
    bad_kf = con.execute("SELECT COUNT(*) FROM keyframe WHERE end_pts <= pts OR pts < 0").fetchone()[0]
    bad_mm = sum(con.execute(f"SELECT COUNT(*) FROM {t} WHERE end <= start OR start < 0").fetchone()[0]
                 for t in ("shot", "sound_event", "audio_emb"))
    orphan_tag = con.execute("SELECT COUNT(*) FROM scene_tag t LEFT JOIN keyframe k ON k.kf_id=t.kf_id WHERE k.kf_id IS NULL").fetchone()[0]
    orphan_vec = con.execute("SELECT COUNT(*) FROM seg_vec v LEFT JOIN segment s ON s.seg_id=v.seg_id WHERE s.seg_id IS NULL").fetchone()[0]

    facet_counts = {}
    for f in FACET_ORDER:
        mentions = con.execute("SELECT COUNT(*) FROM entity_tag WHERE facet=?", (f,)).fetchone()[0]
        uniq = con.execute("SELECT COUNT(DISTINCT canonical) FROM entity_tag WHERE facet=?", (f,)).fetchone()[0]
        emb = con.execute("SELECT COUNT(*) FROM facet_vec WHERE facet=?", (f,)).fetchone()[0]
        facet_counts[f] = {"label": FACET_META[f]["label"], "mentions": mentions, "unique": uniq, "embedded": emb}

    p = Path(db_path or DB_PATH)
    db_size_mb = round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0

    issues = []
    if n_seg > 0 and n_seg_vec < n_seg:
        issues.append(f"의미 벡터 누락: {n_seg - n_seg_vec}개 문장")
    if n_seg > 0 and n_sent == 0:
        issues.append("온전한 문장(sentence) 테이블이 비어 있습니다.")
    if n_seg > 0 and n_fts != n_seg:
        issues.append(f"FTS 색인 불일치: segment={n_seg}, fts={n_fts}")
    if n_ent_unique > 0 and n_facet_vec < n_ent_unique:
        issues.append(f"축별 전용 벡터 누락: {n_ent_unique - n_facet_vec}개 개체")
    if bad_seg or bad_sent or bad_ent or bad_kf or bad_mm:
        issues.append(f"비정상 시간 구간 발견: seg={bad_seg}, sent={bad_sent}, ent={bad_ent}, kf={bad_kf}, 장면·소리={bad_mm}")
    if orphan_vec:
        issues.append(f"고아 벡터 발견: {orphan_vec}건")
    if orphan_tag:
        issues.append(f"키프레임 없는 장면 태그: {orphan_tag}건")

    return {
        "healthy": len(issues) == 0,
        "issues": issues,
        "counts": {
            "media": n_media,
            "segments": n_seg,
            "sentences": n_sent,
            "mapped_segments": n_mapped,
            "seg_vecs": n_seg_vec,
            "entities": n_ent,
            "unique_entities": n_ent_unique,
            "facet_vecs": n_facet_vec,
            "aliases": n_alias,
            "feedback": n_fb,
            "fts": n_fts,
            "keyframes": n_kf,
            "visual_videos": n_kf_vid,
            "audio_videos": n_aud_vid,
            "audio_fps": n_aud_fp,
            "shots": n_shot,
            "scene_tags": n_scene,
            "sound_events": n_sev,
            "audio_emb": n_aemb,
            "sound_videos": n_aemb_vid,
            "ocr_segments": n_ocr,
            "assets": n_asset,
        },
        "coverage": {
            "seg_vec_pct": round(100.0 * n_seg_vec / n_seg, 1) if n_seg else 100.0,
            "sent_map_pct": round(100.0 * n_mapped / n_seg, 1) if n_seg else 100.0,
            "facet_vec_pct": round(100.0 * n_facet_vec / n_ent_unique, 1) if n_ent_unique else 100.0,
        },
        "integrity": {
            "invalid_intervals": bad_seg + bad_sent + bad_ent + bad_kf + bad_mm,
            "orphan_vecs": orphan_vec,
            "orphan_scene_tags": orphan_tag,
        },
        "facet_counts": facet_counts,
        "db_size_mb": db_size_mb,
    }


def repair_and_sync(con, log=None):
    """누락된 FTS·온전한 문장·7개 축 개체·문장 벡터·축별 벡터를 일괄 보완."""
    t0 = time.time()
    # 고아 벡터 정리
    con.execute("DELETE FROM seg_vec WHERE seg_id NOT IN (SELECT seg_id FROM segment)")
    # FTS 동기화
    n_seg = con.execute("SELECT COUNT(*) FROM segment").fetchone()[0]
    n_fts = con.execute("SELECT COUNT(*) FROM fts").fetchone()[0]
    if n_fts != n_seg:
        con.execute("DELETE FROM fts")
        con.execute("DELETE FROM fts_tri")
        for r in con.execute("SELECT seg_id, text, morph FROM segment"):
            con.execute("INSERT INTO fts(rowid, morph) VALUES(?,?)", (r["seg_id"], r["morph"] or ""))
            con.execute("INSERT INTO fts_tri(rowid, text) VALUES(?,?)", (r["seg_id"], r["text"]))
        con.commit()
        if log:
            log(f"FTS 색인 재동기화 완료 ({n_seg}건)")

    n_emb = index.embed_missing(con, log=log or (lambda *_: None))
    derived = entities.rebuild_derived(con, log=log)
    con.execute("PRAGMA optimize")
    con.commit()
    search.invalidate_caches()
    dt = time.time() - t0
    log_run(con, "*", "repair_and_sync", dt, items=n_emb + derived["sentences"], model=index.EMB_MODEL)
    return {"seg_vecs_added": n_emb, **derived, "seconds": round(dt, 2)}


def build_rag_chunks(con, video_ids=None):
    """저장된 DB에서 RAG 바로 투입 가능한 온전한 문장 청크 리스트를 생성."""
    where = ""
    params = []
    if video_ids:
        marks = ",".join("?" * len(video_ids))
        where = f"WHERE video_id IN ({marks})"
        params = list(video_ids)

    media_map = {r["video_id"]: dict(r) for r in con.execute("SELECT * FROM media")}
    fixed_sent = {
        r["sent_id"]: r["new_text"]
        for r in con.execute("SELECT sent_id, new_text FROM feedback WHERE action='fix_text' AND sent_id IS NOT NULL AND new_text IS NOT NULL ORDER BY fb_id")
    }

    # 문장별 개체 맵
    ent_by_sent = {}
    for e in con.execute(f"SELECT sent_id, facet, canonical FROM entity_tag {where}", params):
        if e["sent_id"] is None:
            continue
        fmap = ent_by_sent.setdefault(e["sent_id"], {})
        flist = fmap.setdefault(e["facet"], [])
        if e["canonical"] not in flist:
            flist.append(e["canonical"])

    # 원본 세그먼트 맵
    seg_map = {
        r["seg_id"]: {"seg_id": r["seg_id"], "start": r["start"], "end": r["end"], "text": r["text"]}
        for r in con.execute(f"SELECT seg_id, start, end, text FROM segment {where}", params)
    }

    sents = con.execute(
        f"SELECT sent_id, video_id, track, start, end, text, seg_ids_json, source_rule "
        f"FROM sentence {where} ORDER BY video_id, track, start, sent_id",
        params,
    ).fetchall()

    # 문장 시간대에 겹치는 소리 이벤트(말소리 제외)·장면 라벨
    sev_by_vid, scene_by_vid = {}, {}
    for r in con.execute(f"SELECT video_id, start, end, label FROM sound_event {where} ORDER BY video_id, start", params):
        if r["label"] != "말소리":
            sev_by_vid.setdefault(r["video_id"], []).append((r["start"], r["end"], r["label"]))
    for r in con.execute(f"SELECT video_id, pts, end_pts, label FROM scene_tag {where} ORDER BY video_id, pts", params):
        scene_by_vid.setdefault(r["video_id"], []).append((r["pts"], r["end_pts"], r["label"]))
    scene_pts = {v: [x[0] for x in rows] for v, rows in scene_by_vid.items()}

    def _overlap_labels(rows, s, e, lo=0):
        out = []
        for a, b, label in rows[lo:]:
            if a >= e:
                break
            if b > s and label not in out:
                out.append(label)
        return out

    chunks = []
    for i, s in enumerate(sents):
        sid = s["sent_id"]
        vid = s["video_id"]
        m = media_map.get(vid, {})
        text = fixed_sent.get(sid, s["text"])
        prev_txt = (
            fixed_sent.get(sents[i - 1]["sent_id"], sents[i - 1]["text"])
            if i > 0 and sents[i - 1]["video_id"] == vid and sents[i - 1]["track"] == s["track"]
            else ""
        )
        next_txt = (
            fixed_sent.get(sents[i + 1]["sent_id"], sents[i + 1]["text"])
            if i + 1 < len(sents) and sents[i + 1]["video_id"] == vid and sents[i + 1]["track"] == s["track"]
            else ""
        )
        raw_ids = json.loads(s["seg_ids_json"])
        chunk = {
            "chunk_id": f"{vid}:S{sid}",
            "schema_version": SCHEMA_VERSION,
            "video_id": vid,
            "title": m.get("title", ""),
            "url": m.get("url"),
            "license": m.get("license", "미확인"),
            "track": s["track"],
            "start": float(s["start"]),
            "end": float(s["end"]),
            "start_tc": tc(s["start"]),
            "end_tc": tc(s["end"]),
            "sentence": text,
            "context_before": prev_txt,
            "context_after": next_txt,
            "entities": ent_by_sent.get(sid, {}),
            "sound_events": _overlap_labels(sev_by_vid.get(vid, []), s["start"], s["end"]),
            "scene_labels": _overlap_labels(
                scene_by_vid.get(vid, []), s["start"], s["end"],
                lo=bisect.bisect_left(scene_pts.get(vid, []), s["start"] - 15.0),
            ),
            "raw_segments": [seg_map[x] for x in raw_ids if x in seg_map],
            "source_rule": s["source_rule"],
            "embedding_model": index.EMB_MODEL,
        }
        chunk.update(model_hub.enrich_rag_chunk(chunk))
        chunks.append(chunk)
    return chunks


def export_rag_jsonl(con, video_ids=None) -> str:
    chunks = build_rag_chunks(con, video_ids=video_ids)
    return "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + ("\n" if chunks else "")


def export_ragpack_zip(con, video_ids=None) -> bytes:
    """원본 + 문장 + RAG청크 + 7개축 개체 + 별칭 + 임베딩(.npz) + SHA-256 매니페스트를 ZIP으로 생성."""
    where = ""
    params = []
    if video_ids:
        marks = ",".join("?" * len(video_ids))
        where = f"WHERE video_id IN ({marks})"
        params = list(video_ids)

    media_rows = [dict(r) for r in con.execute(f"SELECT * FROM media {where} ORDER BY video_id", params)]
    seg_rows = [dict(r) for r in con.execute(f"SELECT * FROM segment {where} ORDER BY seg_id", params)]
    sent_rows = [dict(r) for r in con.execute(f"SELECT * FROM sentence {where} ORDER BY sent_id", params)]
    ent_rows = [dict(r) for r in con.execute(f"SELECT * FROM entity_tag {where} ORDER BY tag_id", params)]
    alias_rows = [dict(r) for r in con.execute("SELECT term, canonical, facet, source FROM alias ORDER BY term, canonical")]
    rag_chunks = build_rag_chunks(con, video_ids=video_ids)

    seg_id_set = {r["seg_id"] for r in seg_rows}
    sv_rows = [r for r in con.execute("SELECT seg_id, model, vec FROM seg_vec ORDER BY seg_id") if r["seg_id"] in seg_id_set]
    fv_rows = con.execute("SELECT facet, canonical, model, prompt_text, vec FROM facet_vec ORDER BY facet, canonical").fetchall()

    # v2 멀티모달 파생: 키프레임은 (video_id, pts)로 식별해 받는 쪽 DB의 kf_id와 무관하게 연결
    kf_rows = [dict(r) for r in con.execute(
        f"SELECT kf_id, video_id, pts, end_pts, path, dhash, color_hist, source, vec_model, vec, face_count "
        f"FROM keyframe {where} {'AND' if where else 'WHERE'} vec IS NOT NULL ORDER BY video_id, pts", params)]
    kf_pts = {r["kf_id"]: r["pts"] for r in kf_rows}
    kf_meta, frame_files = [], {}
    for r in kf_rows:
        name = f"keyframes/{r['video_id']}/{Path(r['path']).name}"
        if Path(r["path"]).exists():
            frame_files[name] = Path(r["path"]).read_bytes()
        kf_meta.append({k: r[k] for k in ("video_id", "pts", "end_pts", "dhash", "source", "vec_model", "face_count")}
                       | {"frame_file": name})
    shot_rows = [{k: r[k] for k in ("video_id", "start", "end", "n_frames", "method", "boundary_score")}
                 | {"rep_pts": kf_pts.get(r["rep_kf_id"])}
                 for r in con.execute(f"SELECT * FROM shot {where} ORDER BY video_id, start", params)]
    scene_rows = [dict(r) for r in con.execute(
        f"SELECT video_id, pts, end_pts, label, score, model FROM scene_tag {where} ORDER BY video_id, pts", params)]
    sev_rows = [dict(r) for r in con.execute(
        f"SELECT video_id, start, end, label, source_label, score, model FROM sound_event {where} ORDER BY video_id, start", params)]
    aemb_rows = con.execute(f"SELECT video_id, start, end, model, rms_db, vec FROM audio_emb {where} ORDER BY video_id, start", params).fetchall()

    def _stack(rows, col, dim_dtype=np.float32):
        return np.vstack([np.frombuffer(r[col], dtype=dim_dtype) for r in rows]) if rows else np.zeros((0, 0), dtype=dim_dtype)

    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        model=np.array([index.EMB_MODEL]),
        seg_ids=np.array([r["seg_id"] for r in sv_rows], dtype=np.int64),
        seg_vecs=_stack(sv_rows, "vec"),
        facet_keys=np.array([f"{r['facet']}::{r['canonical']}" for r in fv_rows], dtype=object),
        facet_prompts=np.array([r["prompt_text"] for r in fv_rows], dtype=object),
        facet_vecs=_stack(fv_rows, "vec"),
        kf_vecs=_stack(kf_rows, "vec"),
        kf_color=np.vstack([np.frombuffer(r["color_hist"], dtype=np.float32) if r["color_hist"] else np.zeros(48, dtype=np.float32)
                            for r in kf_rows]) if kf_rows else np.zeros((0, 0), dtype=np.float32),
        audio_emb_vecs=_stack(aemb_rows, "vec"),
    )

    payloads = {
        "media.json": json.dumps(media_rows, ensure_ascii=False, indent=2).encode("utf-8"),
        "raw_segments.jsonl": ("\n".join(json.dumps(r, ensure_ascii=False) for r in seg_rows) + ("\n" if seg_rows else "")).encode("utf-8"),
        "sentences.jsonl": ("\n".join(json.dumps(r, ensure_ascii=False) for r in sent_rows) + ("\n" if sent_rows else "")).encode("utf-8"),
        "rag_chunks.jsonl": ("\n".join(json.dumps(c, ensure_ascii=False) for c in rag_chunks) + ("\n" if rag_chunks else "")).encode("utf-8"),
        "entities.jsonl": ("\n".join(json.dumps(r, ensure_ascii=False) for r in ent_rows) + ("\n" if ent_rows else "")).encode("utf-8"),
        "aliases.json": json.dumps(alias_rows, ensure_ascii=False, indent=2).encode("utf-8"),
        "embeddings.npz": npz_buf.getvalue(),
        "README_FORMAT.md": README_FORMAT.encode("utf-8"),
        "keyframes.jsonl": _jsonl(kf_meta),
        "shots.jsonl": _jsonl(shot_rows),
        "scene_tags.jsonl": _jsonl(scene_rows),
        "sound_events.jsonl": _jsonl(sev_rows),
        "audio_emb.jsonl": _jsonl([{k: r[k] for k in ("video_id", "start", "end", "model", "rms_db")} for r in aemb_rows]),
        **frame_files,
    }

    matrix = model_hub.get_model_matrix()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": index.EMB_MODEL,
        "model_profile": {
            "profile": matrix["profile"],
            "slots": [
                {
                    "slot": s["slot"],
                    "active_model": s["active_model"],
                    "target_spark_model": s["spark_model"],
                    "runtime_mode": s["runtime_mode"],
                }
                for s in matrix["slots"]
            ],
        },
        "counts": {
            "media": len(media_rows),
            "raw_segments": len(seg_rows),
            "sentences": len(sent_rows),
            "rag_chunks": len(rag_chunks),
            "entities": len(ent_rows),
            "aliases": len(alias_rows),
            "seg_vecs": len(sv_rows),
            "facet_vecs": len(fv_rows),
            "keyframes": len(kf_meta),
            "keyframe_images": len(frame_files),
            "shots": len(shot_rows),
            "scene_tags": len(scene_rows),
            "sound_events": len(sev_rows),
            "audio_emb": len(aemb_rows),
        },
        "sha256": {name: _sha256(blob) for name, blob in payloads.items()},
    }

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for name, blob in payloads.items():
            zf.writestr(name, blob)
    return zbuf.getvalue()


def import_ragpack_zip(con, zip_bytes: bytes, log=None):
    """SHA-256 무결성 검증 후 .ragpack.zip을 현재 DB에 병합(재임베딩 0회)."""
    t0 = time.time()
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("schema_version") not in SUPPORTED_VERSIONS:
            raise ValueError(f"지원하지 않는 패키지 버전입니다: {manifest.get('schema_version')}")

        # 모든 파일 SHA-256 무결성 검증
        for name, expected_hash in manifest["sha256"].items():
            actual = _sha256(zf.read(name))
            if actual != expected_hash:
                raise ValueError(f"파일 무결성 불일치({name}): 패키지 손상")

        media_rows = json.loads(zf.read("media.json").decode("utf-8"))
        seg_rows = [json.loads(line) for line in zf.read("raw_segments.jsonl").decode("utf-8").splitlines() if line.strip()]
        sent_rows = [json.loads(line) for line in zf.read("sentences.jsonl").decode("utf-8").splitlines() if line.strip()]
        ent_rows = [json.loads(line) for line in zf.read("entities.jsonl").decode("utf-8").splitlines() if line.strip()]
        alias_rows = json.loads(zf.read("aliases.json").decode("utf-8"))
        emb = np.load(io.BytesIO(zf.read("embeddings.npz")), allow_pickle=True)
        emb_model = str(emb["model"][0]) if len(emb["model"]) else index.EMB_MODEL
        old_sv = {int(sid): vec for sid, vec in zip(emb["seg_ids"], emb["seg_vecs"])} if len(emb["seg_ids"]) else {}
        fv_keys = list(emb["facet_keys"]) if len(emb["facet_keys"]) else []
        fv_prompts = list(emb["facet_prompts"]) if len(emb["facet_prompts"]) else []
        fv_vecs = emb["facet_vecs"]
        mm = None
        if manifest["schema_version"] == "archive-ragpack-v2":
            kf_meta = _read_jsonl(zf, "keyframes.jsonl")
            mm = {
                "kf_meta": kf_meta,
                "frames": {k["frame_file"]: zf.read(k["frame_file"]) for k in kf_meta if k["frame_file"] in manifest["sha256"]},
                "kf_vecs": emb["kf_vecs"], "kf_color": emb["kf_color"], "audio_emb_vecs": emb["audio_emb_vecs"],
                "shots": _read_jsonl(zf, "shots.jsonl"),
                "scene_tags": _read_jsonl(zf, "scene_tags.jsonl"),
                "sound_events": _read_jsonl(zf, "sound_events.jsonl"),
                "audio_emb": _read_jsonl(zf, "audio_emb.jsonl"),
            }

    # 기존 동일 video_id 데이터 교체(충돌 방지)
    vids = [m["video_id"] for m in media_rows]
    for vid in vids:
        con.execute("DELETE FROM fts WHERE rowid IN (SELECT seg_id FROM segment WHERE video_id=?)", (vid,))
        con.execute("DELETE FROM fts_tri WHERE rowid IN (SELECT seg_id FROM segment WHERE video_id=?)", (vid,))
        con.execute("DELETE FROM seg_vec WHERE seg_id IN (SELECT seg_id FROM segment WHERE video_id=?)", (vid,))
        con.execute("DELETE FROM seg_sent_map WHERE sent_id IN (SELECT sent_id FROM sentence WHERE video_id=?)", (vid,))
        con.execute("DELETE FROM entity_tag WHERE video_id=?", (vid,))
        con.execute("DELETE FROM sentence WHERE video_id=?", (vid,))
        con.execute("DELETE FROM segment WHERE video_id=?", (vid,))

    for m in media_rows:
        con.execute(
            "INSERT OR REPLACE INTO media(video_id,title,url,path,duration,source,text_source,license,status,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (m["video_id"], m.get("title"), m.get("url"), m.get("path"), m.get("duration"),
             m.get("source"), m.get("text_source"), m.get("license", "미확인"), m.get("status", "ready"),
             m.get("created_at")),
        )

    # 새 seg_id 매핑 생성(서로 다른 팀원 DB 병합 시 PK 충돌 방지)
    seg_id_map = {}
    sv_added = 0
    for r in seg_rows:
        cur = con.execute(
            "INSERT INTO segment(video_id,track,start,end,text,morph,model) VALUES(?,?,?,?,?,?,?)",
            (r["video_id"], r["track"], r["start"], r["end"], r["text"], r.get("morph", ""), r.get("model")),
        )
        new_sid = cur.lastrowid
        seg_id_map[r["seg_id"]] = new_sid
        con.execute("INSERT INTO fts(rowid, morph) VALUES(?,?)", (new_sid, r.get("morph", "")))
        con.execute("INSERT INTO fts_tri(rowid, text) VALUES(?,?)", (new_sid, r["text"]))
        if r["seg_id"] in old_sv:
            con.execute(
                "INSERT OR REPLACE INTO seg_vec(seg_id, model, vec) VALUES(?,?,?)",
                (new_sid, emb_model, np.asarray(old_sv[r["seg_id"]], dtype=np.float32).tobytes()),
            )
            sv_added += 1

    sent_id_map = {}
    for s in sent_rows:
        mapped_sids = [seg_id_map[x] for x in json.loads(s["seg_ids_json"]) if x in seg_id_map]
        if not mapped_sids:
            continue
        cur = con.execute(
            "INSERT INTO sentence(video_id,track,start,end,text,seg_ids_json,source_rule) VALUES(?,?,?,?,?,?,?)",
            (s["video_id"], s["track"], s["start"], s["end"], s["text"], json.dumps(mapped_sids), s.get("source_rule", "imported")),
        )
        new_sent_id = cur.lastrowid
        sent_id_map[s["sent_id"]] = new_sent_id
        con.executemany(
            "INSERT OR IGNORE INTO seg_sent_map(seg_id, sent_id) VALUES(?,?)",
            [(sid, new_sent_id) for sid in mapped_sids],
        )

    ent_added = 0
    for e in ent_rows:
        new_sid = seg_id_map.get(e["seg_id"])
        new_sent = sent_id_map.get(e.get("sent_id"))
        if not new_sid:
            continue
        con.execute(
            "INSERT INTO entity_tag(seg_id,sent_id,video_id,start,end,facet,surface,canonical,conf,source) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (new_sid, new_sent, e["video_id"], e["start"], e["end"], e["facet"], e["surface"],
             e["canonical"], e.get("conf", 1.0), e.get("source", "imported")),
        )
        ent_added += 1

    for a in alias_rows:
        con.execute(
            "INSERT OR IGNORE INTO alias(term, canonical, facet, source) VALUES(?,?,?,?)",
            (a["term"], a["canonical"], a.get("facet"), a.get("source", "imported")),
        )

    fv_added = 0
    for k, prompt, vec in zip(fv_keys, fv_prompts, fv_vecs):
        facet, canon = str(k).split("::", 1)
        con.execute(
            "INSERT OR REPLACE INTO facet_vec(facet, canonical, model, prompt_text, vec) VALUES(?,?,?,?,?)",
            (facet, canon, emb_model, str(prompt), np.asarray(vec, dtype=np.float32).tobytes()),
        )
        fv_added += 1

    mm_counts = _import_multimodal(con, vids, mm) if mm else {}
    con.commit()
    search.invalidate_caches()
    dt = time.time() - t0
    log_run(con, "*", "import_ragpack", dt, items=len(seg_rows), model=emb_model)
    if log:
        log(f"패키지 병합 완료: 영상 {len(media_rows)}편, 문장 {len(sent_id_map)}개, 개체 {ent_added}건, 벡터 {sv_added}+{fv_added}개"
            + (f", 키프레임 {mm_counts['keyframes']}장·장면 태그 {mm_counts['scene_tags']}건·소리 이벤트 {mm_counts['sound_events']}건" if mm_counts else "")
            + f" ({dt:.2f}초)")
    return {
        "media": len(media_rows),
        "segments": len(seg_id_map),
        "sentences": len(sent_id_map),
        "entities": ent_added,
        "seg_vecs": sv_added,
        "facet_vecs": fv_added,
        **mm_counts,
        "seconds": round(dt, 2),
    }


def _import_multimodal(con, vids, mm):
    """v2 멀티모달 파생(키프레임·썸네일·장면 태그·컷·소리 이벤트·소리 임베딩)을 같은 영상 기존 행과 교체해 병합."""
    import sound_search
    import vision_search

    for vid in vids:
        for t in ("scene_tag", "shot", "sound_event", "audio_emb"):
            con.execute(f"DELETE FROM {t} WHERE video_id=?", (vid,))
        con.execute("DELETE FROM keyframe WHERE video_id=?", (vid,))

    kf_map = {}
    for i, k in enumerate(mm["kf_meta"]):
        dst = KEYFRAME_DIR / k["frame_file"].split("/", 1)[1]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if k["frame_file"] in mm["frames"]:
            dst.write_bytes(mm["frames"][k["frame_file"]])
        cur = con.execute(
            "INSERT INTO keyframe(video_id,pts,end_pts,path,dhash,color_hist,source,vec_model,vec,face_count) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (k["video_id"], k["pts"], k["end_pts"], str(dst), k["dhash"],
             np.asarray(mm["kf_color"][i], dtype=np.float32).tobytes(), k["source"], k["vec_model"],
             np.asarray(mm["kf_vecs"][i], dtype=np.float32).tobytes(), k.get("face_count")),
        )
        kf_map[(k["video_id"], round(k["pts"], 3))] = cur.lastrowid

    n_tag = 0
    for t in mm["scene_tags"]:
        kf_id = kf_map.get((t["video_id"], round(t["pts"], 3)))
        if kf_id:
            con.execute("INSERT OR REPLACE INTO scene_tag(kf_id,video_id,pts,end_pts,label,score,model) VALUES(?,?,?,?,?,?,?)",
                        (kf_id, t["video_id"], t["pts"], t["end_pts"], t["label"], t["score"], t["model"]))
            n_tag += 1
    for s in mm["shots"]:
        rep = kf_map.get((s["video_id"], round(s["rep_pts"], 3))) if s["rep_pts"] is not None else None
        con.execute("INSERT INTO shot(video_id,start,end,rep_kf_id,n_frames,method,boundary_score) VALUES(?,?,?,?,?,?,?)",
                    (s["video_id"], s["start"], s["end"], rep, s["n_frames"], s["method"], s["boundary_score"]))
    con.executemany("INSERT INTO sound_event(video_id,start,end,label,source_label,score,model) VALUES(?,?,?,?,?,?,?)",
                    [(e["video_id"], e["start"], e["end"], e["label"], e["source_label"], e["score"], e["model"]) for e in mm["sound_events"]])
    con.executemany("INSERT INTO audio_emb(video_id,start,end,model,vec,rms_db) VALUES(?,?,?,?,?,?)",
                    [(a["video_id"], a["start"], a["end"], a["model"], np.asarray(v, dtype=np.float32).tobytes(), a["rms_db"])
                     for a, v in zip(mm["audio_emb"], mm["audio_emb_vecs"])])
    vision_search.invalidate_cache()
    sound_search.invalidate_cache()
    return {"keyframes": len(kf_map), "scene_tags": n_tag, "shots": len(mm["shots"]),
            "sound_events": len(mm["sound_events"]), "audio_emb": len(mm["audio_emb"])}


def backup_sqlite_bytes(con) -> bytes:
    """실행 중인 DB도 안전하게 스냅샷 백업."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        dst = sqlite3.connect(str(tmp_path))
        con.backup(dst)
        dst.close()
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)
