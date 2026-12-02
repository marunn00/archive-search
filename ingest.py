"""영상 수집 → 시간이 붙은 텍스트(자막·받아쓰기·화면 글자) → 색인.

CLI:  .venv/bin/python ingest.py <유튜브·KTV URL|영상파일> [--ocr] [--video] [--asr]
"""
import argparse
import glob
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import yt_dlp

from common import FFMPEG, FRAME_DIR, MEDIA_DIR, BIN_DIR, connect, probe_duration, run_ffmpeg, slug
import index
import ktv_source

ASR_MODEL = "mlx-community/whisper-large-v3-turbo"
HALLUCINATIONS = ("시청해 주셔서 감사합니다", "시청해주셔서 감사합니다", "구독과 좋아요", "MBC 뉴스", "다음 영상에서 만나요")
YDL_BASE = {
    "quiet": True,
    "no_warnings": True,
    "noprogress": True,
    "js_runtimes": {"node": {}},
    "remote_components": ["ejs:github"],
    "ffmpeg_location": str(BIN_DIR),
}


def _log(log, msg):
    (log or print)(msg)


def is_url(s):
    return bool(re.match(r"https?://", s)) or ktv_source.is_ktv_url(s)


# ---------- 텍스트 소스 ----------

def parse_json3(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs or "tStartMs" not in ev:
            continue
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        if not text or text.startswith("["):
            continue
        start = ev["tStartMs"] / 1000
        end = start + max(ev.get("dDurationMs", 1000), 300) / 1000
        rows.append((start, end, text))
    rows.sort()
    for i in range(len(rows) - 1):
        s, e, t = rows[i]
        nxt = rows[i + 1][0]
        if e > nxt > s:
            rows[i] = (s, nxt, t)
    return [r for r in rows if r[1] > r[0]]


def parse_srt_vtt(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    rows = []
    pat = re.compile(r"(\d+:)?(\d+):(\d+)[.,](\d+)\s*-->\s*(\d+:)?(\d+):(\d+)[.,](\d+)")
    blocks = re.split(r"\n\s*\n", text.replace("\r", ""))
    last = ""
    for b in blocks:
        lines = b.strip().split("\n")
        for i, line in enumerate(lines):
            m = pat.search(line)
            if not m:
                continue
            g = m.groups()
            start = int((g[0] or "0:")[:-1]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3]) / 10 ** len(g[3])
            end = int((g[4] or "0:")[:-1]) * 3600 + int(g[5]) * 60 + int(g[6]) + int(g[7]) / 10 ** len(g[7])
            body = " ".join(re.sub(r"<[^>]+>", "", x).strip() for x in lines[i + 1:]).strip()
            if body and body != last and end > start:
                rows.append((start, end, body))
                last = body
            break
    return rows


def transcribe(audio_path, log=None):
    import mlx_whisper

    _log(log, "받아쓰기 중(mlx-whisper large-v3-turbo, 첫 실행은 모델 약 1.6GB 내려받음)…")
    out = mlx_whisper.transcribe(
        str(audio_path), path_or_hf_repo=ASR_MODEL, language="ko",
        condition_on_previous_text=False, temperature=0.0, hallucination_silence_threshold=2.0,
    )
    rows = []
    for s in out["segments"]:
        text = s["text"].strip()
        if not text or s.get("no_speech_prob", 0) > 0.6 or any(h in text for h in HALLUCINATIONS):
            continue
        rows.append((float(s["start"]), float(s["end"]), text))
    return rows


def ocr_video(video_path, duration, step=2.0, log=None):
    """step초마다 프레임 → 화면 변화가 있을 때만 Apple Vision OCR → 같은 글자는 구간으로 묶음(RLE)."""
    from ocrmac import ocrmac
    from PIL import Image, ImageChops, ImageStat

    out_dir = FRAME_DIR / slug(Path(video_path).stem)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    _log(log, f"프레임 추출 중({step}초 간격)…")
    run_ffmpeg(["-i", str(video_path), "-vf", f"fps=1/{step},scale=960:-2", "-q:v", "4", str(out_dir / "f_%06d.jpg")])
    frames = sorted(out_dir.glob("f_*.jpg"))
    active, done, prev_small, prev_texts, calls = {}, [], None, set(), 0
    for i, fp in enumerate(frames):
        t = i * step
        small = Image.open(fp).convert("L").resize((96, 54))
        changed = prev_small is None or ImageStat.Stat(ImageChops.difference(small, prev_small)).mean[0] > 4 or i % 15 == 0
        if changed:
            calls += 1
            res = ocrmac.OCR(str(fp), language_preference=["ko-KR", "en-US"], recognition_level="accurate").recognize()
            texts = {r[0].strip() for r in res if r[1] >= 0.4 and len(r[0].strip()) >= 2}
            prev_small, prev_texts = small, texts
        else:
            texts = prev_texts
        for k in list(active):
            if k not in texts:
                done.append((active.pop(k), t, k))
        for k in texts:
            active.setdefault(k, t)
        if i % 100 == 0:
            _log(log, f"OCR {i}/{len(frames)} 프레임 (실제 OCR 호출 {calls}회)")
    end_t = len(frames) * step
    done += [(s, end_t, k) for k, s in active.items()]
    total = {}
    for s, e, k in done:
        total[k] = total.get(k, 0) + (e - s)
    rows = [(s, e, k) for s, e, k in done if total[k] < 0.5 * max(duration, 1)]  # 로고·시계처럼 내내 떠 있는 글자 제외
    _log(log, f"OCR 완료: 프레임 {len(frames)}장 중 {calls}장만 OCR 실행, 글자 구간 {len(rows)}개")
    shutil.rmtree(out_dir, ignore_errors=True)
    return sorted(rows)


# ---------- 수집 ----------

def _ingest_ktv(url, want_video=False, want_ocr=False, force_asr=False, want_visual=False, want_audio=False, log=None):
    info = ktv_source.resolve_ktv(url)
    vid, title, duration = info["video_id"], info["title"], float(info["duration"] or 0.0)
    canon_url = info["url"]
    _log(log, f"[{vid}] {title} ({duration/60:.1f}분 · KTV)")
    con = connect()
    con.execute("INSERT OR REPLACE INTO media(video_id,title,url,duration,source,status) VALUES(?,?,?,?,?,?)",
                (vid, title, canon_url, duration, "ktv", "processing"))
    con.commit()

    rows, text_source = [], None
    if info["caption_urls"] and not force_asr:
        # 한국어 자막 우선, 없으면 첫 트랙 사용
        pick = next(((lb, u) for lb, u in info["caption_urls"] if "한" in lb or "ko" in lb.lower()), info["caption_urls"][0])
        _log(log, f"KTV 자막({pick[0] or '기본'}) 내려받는 중…")
        sub_file = MEDIA_DIR / f"{vid}.ktv.srt"
        try:
            ktv_source.fetch_caption(pick[1], sub_file, referer=info["player_url"])
            rows = parse_srt_vtt(sub_file)
            if rows:
                text_source = "ktv_sub"
        except Exception as e:
            _log(log, f"KTV 자막 내려받기 건너뜀({e}) → 음성 받아쓰기로 진행")

    video_path = None
    tmp_dir = None
    temp_media = None
    try:
        if want_video or want_ocr:
            video_path = ktv_source.download_mp4(info["stream_hd"], MEDIA_DIR / f"{vid}.mp4", log=log)
        elif (not rows and (want_visual or want_audio)) or want_visual:
            # 360P 스트림을 한 번만 임시로 받아 ASR·시각·음원 색인에 공용 사용
            tmp_dir = Path(tempfile.mkdtemp(dir=MEDIA_DIR))
            temp_media = ktv_source.download_mp4(info["stream_low"], tmp_dir / f"{vid}_360p.mp4", log=log)
        elif not rows:
            tmp_dir = Path(tempfile.mkdtemp(dir=MEDIA_DIR))
            temp_media = ktv_source.download_audio(info["stream_low"], tmp_dir / f"{vid}.audio.m4a", log=log)

        media_for_work = video_path or temp_media
        if duration <= 0 and media_for_work and media_for_work.exists():
            duration = probe_duration(media_for_work)
            con.execute("UPDATE media SET duration=? WHERE video_id=?", (duration, vid))
            con.commit()

        if not rows:
            rows, text_source = transcribe(media_for_work, log), "asr"

        track = "asr" if text_source == "asr" else "sub"
        _store(con, vid, track, rows, text_source, log)
        if want_ocr and video_path:
            _store(con, vid, "ocr", ocr_video(video_path, duration, log=log), "apple_vision", log)
        con.execute("UPDATE media SET path=?, text_source=?, status='ready' WHERE video_id=?",
                    (str(video_path) if video_path else None, text_source, vid))
        con.commit()
        import entities
        entities.rebuild_derived(con, video_id=vid, log=log)
        if want_visual:
            import vision_search
            vision_search.index_video_visual(con, vid, log=log, media_path=media_for_work)
        if want_audio:
            import audio_search
            audio_search.index_video_audio(con, vid, log=log, media_path=media_for_work)
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    _log(log, f"완료: {vid}")
    return vid


def ingest_url(url, want_video=False, want_ocr=False, force_asr=False, want_visual=False, want_audio=False, log=None):
    url = ktv_source.normalize_url(url)
    if ktv_source.is_ktv_url(url):
        return _ingest_ktv(url, want_video=want_video, want_ocr=want_ocr, force_asr=force_asr,
                           want_visual=want_visual, want_audio=want_audio, log=log)
    with yt_dlp.YoutubeDL(YDL_BASE) as ydl:
        info = ydl.extract_info(url, download=False)
    vid = f"yt_{info['id']}"
    title, duration = info.get("title", vid), float(info.get("duration") or 0)
    _log(log, f"[{vid}] {title} ({duration/60:.0f}분)")
    con = connect()
    con.execute("INSERT OR REPLACE INTO media(video_id,title,url,duration,source,status) VALUES(?,?,?,?,?,?)",
                (vid, title, url, duration, "youtube", "processing"))
    con.commit()

    rows, text_source = [], None
    subs, autos = info.get("subtitles") or {}, info.get("automatic_captions") or {}
    lang = next((l for l in ("ko", "ko-KR") if l in subs), None)
    kind = "subtitles"
    if not lang:
        lang = next((l for l in ("ko-orig", "ko") if l in autos), None)
        kind = "auto"
    if lang and not force_asr:
        _log(log, f"한국어 {'자막' if kind == 'subtitles' else '자동 자막'}({lang}) 내려받는 중…")
        tmpl = str(MEDIA_DIR / f"{vid}.%(ext)s")
        opts = dict(YDL_BASE, skip_download=True, outtmpl=tmpl, subtitleslangs=[lang], subtitlesformat="json3",
                    writesubtitles=kind == "subtitles", writeautomaticsub=kind == "auto")
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        files = glob.glob(str(MEDIA_DIR / f"{vid}.{lang}.json3"))
        if files:
            rows, text_source = parse_json3(files[0]), f"youtube_{kind}"

    video_path = None
    if want_video or want_ocr:
        _log(log, "영상 내려받는 중(720p 이하)…")
        opts = dict(YDL_BASE, format="bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b",
                    merge_output_format="mp4", outtmpl=str(MEDIA_DIR / f"{vid}.%(ext)s"))
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
        video_path = MEDIA_DIR / f"{vid}.mp4"

    if not rows:
        audio = video_path
        if audio is None:
            _log(log, "자막이 없어 소리만 내려받는 중…")
            opts = dict(YDL_BASE, format="ba[ext=m4a]/ba", outtmpl=str(MEDIA_DIR / f"{vid}.audio.%(ext)s"))
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            audio = next(iter(glob.glob(str(MEDIA_DIR / f"{vid}.audio.*"))))
        rows, text_source = transcribe(audio, log), "asr"

    track = "asr" if text_source == "asr" else "sub"
    _store(con, vid, track, rows, text_source, log)
    if want_ocr and video_path:
        _store(con, vid, "ocr", ocr_video(video_path, duration, log=log), "apple_vision", log)
    con.execute("UPDATE media SET path=?, text_source=?, status='ready' WHERE video_id=?",
                (str(video_path) if video_path else None, text_source, vid))
    con.commit()
    import entities
    entities.rebuild_derived(con, video_id=vid, log=log)
    if want_visual:
        import vision_search
        vision_search.index_video_visual(con, vid, log=log)
    if want_audio:
        import audio_search
        audio_search.index_video_audio(con, vid, log=log)
    _log(log, f"완료: {vid}")
    return vid


def ingest_file(path, subtitle_path=None, want_ocr=False, want_visual=False, want_audio=False, log=None):
    path = Path(path).resolve()
    h = hashlib.sha1(f"{path.name}{path.stat().st_size}".encode()).hexdigest()[:8]
    vid = f"f_{slug(path.stem)}_{h}"
    dst = MEDIA_DIR / f"{vid}{path.suffix.lower()}"
    if not dst.exists():
        shutil.copy2(path, dst)
    duration = probe_duration(dst)
    con = connect()
    con.execute("INSERT OR REPLACE INTO media(video_id,title,path,duration,source,status) VALUES(?,?,?,?,?,?)",
                (vid, path.stem, str(dst), duration, "file", "processing"))
    con.commit()
    _log(log, f"[{vid}] {path.name} ({duration/60:.0f}분)")
    if subtitle_path:
        rows, src, track = parse_srt_vtt(subtitle_path), "subtitle_file", "sub"
    else:
        audio = MEDIA_DIR / f"{vid}.wav"
        run_ffmpeg(["-i", str(dst), "-vn", "-ac", "1", "-ar", "16000", str(audio)])
        rows, src, track = transcribe(audio, log), "asr", "asr"
        audio.unlink(missing_ok=True)
    _store(con, vid, track, rows, src, log)
    if want_ocr:
        _store(con, vid, "ocr", ocr_video(dst, duration, log=log), "apple_vision", log)
    con.execute("UPDATE media SET text_source=?, status='ready' WHERE video_id=?", (src, vid))
    con.commit()
    import entities
    entities.rebuild_derived(con, video_id=vid, log=log)
    if want_visual:
        import vision_search
        vision_search.index_video_visual(con, vid, log=log)
    if want_audio:
        import audio_search
        audio_search.index_video_audio(con, vid, log=log)
    _log(log, f"완료: {vid}")
    return vid


def _store(con, vid, track, rows, model, log):
    con.execute("DELETE FROM fts WHERE rowid IN (SELECT seg_id FROM segment WHERE video_id=? AND track=?)", (vid, track))
    con.execute("DELETE FROM fts_tri WHERE rowid IN (SELECT seg_id FROM segment WHERE video_id=? AND track=?)", (vid, track))
    con.execute("DELETE FROM seg_vec WHERE seg_id IN (SELECT seg_id FROM segment WHERE video_id=? AND track=?)", (vid, track))
    con.execute("DELETE FROM segment WHERE video_id=? AND track=?", (vid, track))
    n = index.add_segments(con, vid, track, rows, model)
    _log(log, f"{track} 문장 {n}개 색인")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--ocr", action="store_true", help="영상을 받아 화면 글자도 분석")
    ap.add_argument("--video", action="store_true", help="유튜브 영상 파일도 내려받기(클립·PNG 즉시 생성)")
    ap.add_argument("--asr", action="store_true", help="자막이 있어도 받아쓰기 사용")
    ap.add_argument("--visual", action="store_true", help="이미지 검색용 키프레임(SigLIP2) 색인 구축")
    ap.add_argument("--audio", action="store_true", help="음원 위치 검색용 지문·스펙트럼 색인 구축")
    ap.add_argument("--sub", help="로컬 영상용 SRT/VTT 파일")
    a = ap.parse_args()
    sources = []
    for s in a.sources:
        if s.endswith(".txt"):
            sources += [x.strip() for x in Path(s).read_text(encoding="utf-8").splitlines()
                        if x.strip() and not x.startswith("#")]
        else:
            sources.append(s)
    for s in sources:
        try:
            if is_url(s):
                ingest_url(s, want_video=a.video, want_ocr=a.ocr, force_asr=a.asr, want_visual=a.visual, want_audio=a.audio)
            else:
                ingest_file(s, subtitle_path=a.sub, want_ocr=a.ocr, want_visual=a.visual, want_audio=a.audio)
        except Exception as e:
            print(f"실패: {s}: {e}", file=sys.stderr)
    index.embed_missing(connect())
