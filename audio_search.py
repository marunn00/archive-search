"""음원 일부분(위치) 정밀 검색 엔진:
- 디코딩: ffmpeg로 MP3/WAV/M4A/AAC/FLAC/OGG/MP4 등 모든 포맷을 8kHz mono PCM으로 무임시파일 디코딩
- 1차(정밀 위치): Shazam식 음향 지문(Constellation Peak-Pair Hash) 역색인 → 시간 오프셋 투표(서브초 정밀도)
- 2차(잡음·유사 음향 검증): 10Hz 24밴드 정규화 Log-Mel 스펙트럼 FFT 교차상관(Normalized Cross-Correlation) + Z-Score 돌출도
- 3차(선택): 업로드 음원의 음성 받아쓰기(mlx-whisper) → 텍스트·7축 하이브리드 검색 병행
- 결과 보강: 찾은 음원 위치 [start~end)의 온전한 문장(sentence) + 7개 축 개체 태그 + 클립/EDL/OTIO 내보내기 호환
"""
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import correlate, stft
import yt_dlp

from common import FFMPEG, MEDIA_DIR, log_run, tc
from ingest import YDL_BASE
import ktv_source
import vision_search

# 오디오 분석 상수(결정론적 고정)
SR = 8000
FP_NFFT = 1024
FP_HOP = 256              # 32ms/프레임 (31.25 Hz)
FP_FRAME_SEC = FP_HOP / SR
FP_FMIN = 6               # ~47 Hz
FP_FMAX = 360             # ~2812 Hz (방송 음성·핵심 멜로디 대역)
FP_DT_MIN = 2
FP_DT_MAX = 45            # 0.064s ~ 1.44s
FP_FANOUT = 4
FP_MAX_PEAKS_PER_FRAME = 3

MEL_NFFT = 1024
MEL_HOP = 800             # 100ms/프레임 (10 Hz)
MEL_HOP_SEC = MEL_HOP / SR
MEL_BANDS = 24

PAD = 2.0

_mel_cache = {"n": -1, "db_id": None}
_mel_fb_cache = None


def invalidate_cache():
    _mel_cache.update(n=-1, db_id=None)


def decode_audio_pcm(audio_path: Path, max_sec=None) -> np.ndarray:
    """임의 오디오/비디오 파일 → 8kHz mono float32 [-1, 1] 파형."""
    cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-i", str(audio_path)]
    if max_sec is not None:
        cmd += ["-t", f"{float(max_sec):.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore")[-1000:])
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return samples


def _mel_filterbank():
    global _mel_fb_cache
    if _mel_fb_cache is not None:
        return _mel_fb_cache
    n_freqs = MEL_NFFT // 2 + 1
    fmin, fmax = 80.0, 3800.0
    mmin = 2595.0 * np.log10(1.0 + fmin / 700.0)
    mmax = 2595.0 * np.log10(1.0 + fmax / 700.0)
    m_pts = np.linspace(mmin, mmax, MEL_BANDS + 2)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    bins = np.floor((MEL_NFFT + 1) * hz_pts / SR).astype(int)
    fb = np.zeros((MEL_BANDS, n_freqs), dtype=np.float32)
    for b in range(MEL_BANDS):
        l, c, r = bins[b], bins[b + 1], bins[b + 2]
        if c > l:
            fb[b, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[b, c:r] = (r - np.arange(c, r)) / (r - c)
    _mel_fb_cache = fb
    return fb


def compute_logmel(samples: np.ndarray) -> np.ndarray:
    """8kHz 파형 → (T, 24) 10Hz 정규화 Log-Mel 스펙트럼 (음량 변화 불변, 무음 프레임은 0벡터)."""
    if len(samples) < MEL_NFFT:
        return np.zeros((0, MEL_BANDS), dtype=np.float32)
    _, _, Z = stft(samples, fs=SR, nperseg=MEL_NFFT, noverlap=MEL_NFFT - MEL_HOP, boundary=None, padded=False)
    power = (np.abs(Z) ** 2).astype(np.float32)           # (n_freqs, T)
    frame_energy = power.mean(axis=0)                     # (T,)
    fb = _mel_filterbank()                                # (24, n_freqs)
    mel = np.log(fb @ power + 1e-6).T                     # (T, 24)
    # 프레임별 평균 제거 + L2 정규화(음량·EQ 편차에 강인)
    mel = mel - mel.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(mel, axis=1, keepdims=True)
    mel = np.divide(mel, norms, out=np.zeros_like(mel), where=norms > 1e-5)
    # 완전 무음 프레임은 0으로 마스킹해 오탐 방지
    silent = frame_energy < 1e-7
    mel[silent] = 0.0
    return mel.astype(np.float32)


def compute_fingerprints(samples: np.ndarray):
    """Shazam식 성좌(Constellation) 피크 쌍 해시 목록 [(hash_int, t_frame), ...]."""
    if len(samples) < FP_NFFT:
        return []
    _, _, Z = stft(samples, fs=SR, nperseg=FP_NFFT, noverlap=FP_NFFT - FP_HOP, boundary=None, padded=False)
    mag = np.log1p(100.0 * np.abs(Z[FP_FMIN:FP_FMAX, :])).astype(np.float32)  # (F, T)
    if mag.size == 0:
        return []

    local_max = (mag == maximum_filter(mag, size=(17, 11)))
    global_floor = max(float(np.percentile(mag, 80)), 0.08)
    band_thresh = mag.mean(axis=1, keepdims=True) + 0.9 * mag.std(axis=1, keepdims=True)
    mask = local_max & (mag > np.maximum(band_thresh, global_floor))

    # 시간 프레임별 상위 피크만 유지해 균일한 밀도 보장
    peaks_by_t = {}
    n_t = mag.shape[1]
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return []
    # 그룹화
    buckets = defaultdict(list)
    for f_idx, t_idx in zip(ys, xs):
        buckets[int(t_idx)].append((float(mag[f_idx, t_idx]), int(f_idx)))

    ordered_peaks = []
    for t_idx in range(n_t):
        pts = buckets.get(t_idx)
        if not pts:
            continue
        pts.sort(reverse=True)
        chosen = [f for _, f in pts[:FP_MAX_PEAKS_PER_FRAME]]
        peaks_by_t[t_idx] = chosen
        for f in chosen:
            ordered_peaks.append((t_idx, f))

    hashes = []
    for t1, f1 in ordered_peaks:
        paired = 0
        for dt in range(FP_DT_MIN, FP_DT_MAX + 1):
            t2 = t1 + dt
            if t2 not in peaks_by_t:
                continue
            for f2 in peaks_by_t[t2]:
                if abs(f2 - f1) > 160:
                    continue
                h = ((f1 & 0x3FF) << 18) | ((f2 & 0x3FF) << 8) | (dt & 0xFF)
                hashes.append((int(h), int(t1)))
                paired += 1
                if paired >= FP_FANOUT:
                    break
            if paired >= FP_FANOUT:
                break
    return hashes


@contextmanager
def audio_source(row, log=None, media_path=None):
    """로컬 파일이 있으면 그대로, 없으면 저용량 오디오 스트림만 임시로 받아 (경로, 출처명)을 넘기고 끝나면 지운다."""
    video_id = row["video_id"]
    override_path = Path(media_path) if media_path else None
    if override_path and override_path.exists():
        yield override_path, ("ktv_audio_360p" if ktv_source.is_ktv_url(row["url"]) else "local_media")
        return
    local_path = Path(row["path"]) if row["path"] else None
    if local_path and local_path.exists():
        yield local_path, "local_media"
        return
    if not row["url"]:
        raise RuntimeError(f"오디오 원본(로컬 파일 또는 URL)이 없습니다: {video_id}")
    if log:
        log(f"[{video_id}] 저용량 오디오 스트림 내려받는 중(영상 제외)…")
    tmp_dir = Path(tempfile.mkdtemp(dir=MEDIA_DIR))
    try:
        if ktv_source.is_ktv_url(row["url"]):
            info = ktv_source.resolve_ktv(row["url"])
            src = ktv_source.download_audio(info["stream_low"], tmp_dir / f"{video_id}.m4a", log=log)
            yield src, "ktv_audio_m4a"
            return
        opts = dict(
            YDL_BASE,
            format="ba[ext=m4a][abr<=64]/ba[abr<=64]/ba[ext=m4a]/ba/worstaudio",
            outtmpl=str(tmp_dir / f"{video_id}.%(ext)s"),
        )
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([row["url"]])
        src = next(tmp_dir.glob(f"{video_id}.*"))
        yield src, f"yt_audio_{src.suffix.lstrip('.')}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def index_video_audio(con, video_id: str, log=None, with_semantic=True, media_path=None):
    """지정한 영상의 음향 지문(audio_fp)·10Hz Log-Mel 트랙(audio_track)을 구축하고,
    with_semantic이면 같은 음원으로 소리 이벤트·소리 임베딩(sound_search)까지 이어서 구축."""
    t0 = time.time()
    row = con.execute("SELECT video_id, title, url, path, duration FROM media WHERE video_id=?", (video_id,)).fetchone()
    if not row:
        raise ValueError(f"영상을 찾을 수 없습니다: {video_id}")

    with audio_source(row, log=log, media_path=media_path) as (audio_src, source):
        if log:
            log(f"[{video_id}] 8kHz 디코딩 · 음향 지문 · 10Hz Log-Mel 계산 중…")
        samples = decode_audio_pcm(audio_src)
        duration = len(samples) / SR
        mel = compute_logmel(samples)
        fps = compute_fingerprints(samples)

        con.execute("DELETE FROM audio_fp WHERE video_id=?", (video_id,))
        con.execute("DELETE FROM audio_track WHERE video_id=?", (video_id,))
        con.execute(
            "INSERT INTO audio_track(video_id,sample_rate,hop_sec,n_bands,n_frames,duration,fp_count,source,mel_blob) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (video_id, SR, MEL_HOP_SEC, MEL_BANDS, int(mel.shape[0]), float(duration), len(fps), source, mel.astype(np.float16).tobytes()),
        )
        # 대량 지문 일괄 저장
        con.executemany(
            "INSERT INTO audio_fp(hash, video_id, t_frame) VALUES(?,?,?)",
            [(h, video_id, tf) for h, tf in fps],
        )
        con.commit()
        invalidate_cache()
        dt = time.time() - t0
        log_run(con, video_id, "index_audio", dt, items=len(fps), model=f"constellation+logmel10hz|{source}")
        if log:
            log(f"음원 색인 완료: [{video_id}] 지문 {len(fps):,}개, 스펙트럼 {mel.shape[0]:,}프레임 ({dt:.1f}초)")
        out = {"video_id": video_id, "fingerprints": len(fps), "mel_frames": int(mel.shape[0]), "duration": round(duration, 1), "seconds": round(dt, 2)}
        if with_semantic:
            import sound_search

            out["sound"] = sound_search.index_video_sound(con, video_id, audio_src=audio_src, log=log)
    return out


def _load_mel_cache(con):
    n = con.execute("SELECT COUNT(*) FROM audio_track").fetchone()[0]
    if _mel_cache["n"] != n or _mel_cache["db_id"] != id(con):
        rows = con.execute(
            "SELECT video_id, hop_sec, n_bands, n_frames, duration, fp_count, mel_blob FROM audio_track"
        ).fetchall()
        tracks = {}
        for r in rows:
            mat = np.frombuffer(r["mel_blob"], dtype=np.float16).reshape(r["n_frames"], r["n_bands"]).astype(np.float32)
            tracks[r["video_id"]] = {
                "hop_sec": float(r["hop_sec"]),
                "duration": float(r["duration"]),
                "fp_count": int(r["fp_count"]),
                "mel": mat,
            }
        _mel_cache.update(n=n, db_id=id(con), tracks=tracks)
    return _mel_cache["tracks"]


def _fp_vote_offsets(con, q_hashes, allowed_vids=None):
    """쿼리 음향 지문으로 DB 역색인을 조회해 (video_id, offset_sec)별 정밀 투표."""
    if not q_hashes:
        return {}, {}
    q_by_hash = defaultdict(list)
    for h, tq in q_hashes:
        q_by_hash[h].append(tq)

    unique_hashes = list(q_by_hash.keys())
    # 오프셋 빈(bin=2프레임 ≈ 64ms)별 투표
    bin_votes = defaultdict(lambda: defaultdict(list))
    vid_filter_sql = ""
    vid_params = []
    if allowed_vids:
        vmarks = ",".join("?" * len(allowed_vids))
        vid_filter_sql = f" AND video_id IN ({vmarks})"
        vid_params = list(allowed_vids)

    chunk_sz = 450
    for i in range(0, len(unique_hashes), chunk_sz):
        chunk = unique_hashes[i:i + chunk_sz]
        marks = ",".join("?" * len(chunk))
        rows = con.execute(
            f"SELECT hash, video_id, t_frame FROM audio_fp WHERE hash IN ({marks}){vid_filter_sql}",
            chunk + vid_params,
        ).fetchall()
        for r in rows:
            h, vid, t_db = r["hash"], r["video_id"], r["t_frame"]
            for t_q in q_by_hash[h]:
                diff = t_db - t_q
                if diff < -5:
                    continue
                b = diff // 2
                bin_votes[vid][b].append(diff)

    # 인접 빈(b-1, b, b+1)을 합산해 경계 분할 손실 방지
    top_candidates = {}      # video_id -> [(offset_sec, aligned_count), ...]
    raw_offset_counts = {}   # video_id -> {bin: count}
    for vid, bmap in bin_votes.items():
        merged = {}
        for b, diffs in bmap.items():
            cnt = len(diffs) + len(bmap.get(b - 1, ())) + len(bmap.get(b + 1, ()))
            merged[b] = (cnt, float(np.median(diffs)) * FP_FRAME_SEC)
        raw_offset_counts[vid] = {b: v[0] for b, v in merged.items()}
        ranked = sorted(merged.items(), key=lambda x: -x[1][0])
        chosen = []
        for b, (cnt, off_sec) in ranked:
            if cnt < 3:
                break
            if any(abs(off_sec - prev_off) < 3.0 for prev_off, _ in chosen):
                continue
            chosen.append((max(0.0, off_sec), cnt))
            if len(chosen) >= 8:
                break
        if chosen:
            top_candidates[vid] = chosen
    return top_candidates, raw_offset_counts


def search_by_audio(con, audio_input, filename="uploaded_audio.wav", top_k=5, video_ids=None, use_asr=False):
    """업로드한 음원 파일(경로 또는 바이트)이 방송 아카이브 어디에 위치하는지 정밀 검색."""
    t0 = time.time()
    tracks = _load_mel_cache(con)
    target_vids = [v for v in tracks if not video_ids or v in video_ids]
    if not target_vids:
        return {
            "query": f"음원 검색: {filename}",
            "mode": "audio",
            "status": "no_match",
            "reason": "아직 음원 색인(지문·스펙트럼)이 구축된 영상이 없습니다.",
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "results": [],
        }

    # 입력 파일 준비
    tmp_path = None
    if isinstance(audio_input, (str, Path)):
        src_path = Path(audio_input)
        filename = src_path.name
    elif isinstance(audio_input, (bytes, bytearray)):
        suf = Path(filename).suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suf, delete=False) as tf:
            tf.write(audio_input)
            tmp_path = Path(tf.name)
        src_path = tmp_path
    else:
        raise ValueError("지원하지 않는 음원 입력 형식입니다.")

    try:
        samples = decode_audio_pcm(src_path, max_sec=45.0)
        q_dur = len(samples) / SR
        if q_dur < 0.8:
            return {
                "query": f"음원 검색: {filename}",
                "mode": "audio",
                "status": "no_match",
                "reason": "음원이 너무 짧습니다(최소 1초 이상 필요).",
                "q_duration": round(q_dur, 2),
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
                "results": [],
            }

        # 1단계: 음향 지문 오프셋 투표
        q_hashes = compute_fingerprints(samples)
        fp_cands, fp_bin_counts = _fp_vote_offsets(con, q_hashes, allowed_vids=target_vids)

        # 2단계: 10Hz 24밴드 Log-Mel FFT 전수 교차상관(각 영상 ~15ms)
        q_mel = compute_logmel(samples)
        q_len = q_mel.shape[0]
        active_mask = np.linalg.norm(q_mel, axis=1) > 0.1
        q_active = max(1, int(active_mask.sum()))
        # 시간에 따른 스펙트럼 변화량(단조로운 사인파·정적 노이즈의 배경소음 우연 일치 차단)
        q_temp_std = float(q_mel[active_mask].std(axis=0).mean()) if q_active >= 2 else 0.0

        all_candidates = []
        for vid in target_vids:
            tr = tracks[vid]
            v_mel = tr["mel"]
            if v_mel.shape[0] < q_len or q_len == 0:
                continue

            # 24밴드 FFT 교차상관 합산 → 정규화 유사도 곡선 [-1, 1]
            acc = np.zeros(v_mel.shape[0] - q_len + 1, dtype=np.float64)
            for b in range(MEL_BANDS):
                acc += correlate(v_mel[:, b], q_mel[:, b], mode="valid", method="fft")
            sim_curve = (acc / q_active).astype(np.float32)

            med = float(np.median(sim_curve))
            mad = float(np.median(np.abs(sim_curve - med)))
            robust_std = max(1.4826 * mad, float(np.std(sim_curve)) * 0.5, 1e-4)

            # 후보 오프셋 수집: 지문 후보 + FFT 스펙트럼 상위 피크
            cand_offsets = {}  # frame_idx -> fp_aligned
            for off_sec, cnt in fp_cands.get(vid, []):
                f_idx = int(np.clip(round(off_sec / MEL_HOP_SEC), 0, len(sim_curve) - 1))
                # ±0.5초 정밀 보정
                lo = max(0, f_idx - 5)
                hi = min(len(sim_curve), f_idx + 6)
                best_f = lo + int(np.argmax(sim_curve[lo:hi]))
                cand_offsets[best_f] = max(cand_offsets.get(best_f, 0), cnt)

            # FFT 상위 피크 추가(지문이 희소한 잡음/유사 BGM 구간 포착)
            nms_min_frames = max(int(round(max(q_dur * 0.6, 5.0) / MEL_HOP_SEC)), 10)
            top_f_order = np.argsort(-sim_curve)[:40]
            fft_picked = []
            for f_idx in top_f_order:
                fi = int(f_idx)
                if any(abs(fi - pf) < nms_min_frames for pf in fft_picked):
                    continue
                fft_picked.append(fi)
                if fi not in cand_offsets:
                    # 해당 위치 주변 지문 일치 수 확인
                    b_center = int(round((fi * MEL_HOP_SEC) / FP_FRAME_SEC)) // 2
                    bmap = fp_bin_counts.get(vid, {})
                    near_fp = max((bmap.get(b_center + d, 0) for d in range(-4, 5)), default=0)
                    cand_offsets[fi] = near_fp
                if len(fft_picked) >= 5:
                    break

            for fi, fp_cnt in cand_offsets.items():
                mel_sim = float(sim_curve[fi])
                z_score = (mel_sim - med) / robust_std
                start_sec = round(fi * MEL_HOP_SEC, 2)
                end_sec = round(min(tr["duration"], start_sec + q_dur), 2)
                if end_sec <= start_sec:
                    end_sec = start_sec + q_dur
                fp_norm = min(1.0, fp_cnt / 25.0)
                score = min(1.0, 0.55 * max(0.0, mel_sim) + 0.30 * fp_norm + 0.15 * min(1.0, max(0.0, z_score) / 8.0))
                all_candidates.append({
                    "video_id": vid,
                    "start": start_sec,
                    "end": end_sec,
                    "env_start": max(0.0, start_sec - PAD),
                    "env_end": end_sec + PAD,
                    "score": round(score, 4),
                    "mel_sim": round(mel_sim, 3),
                    "z_score": round(z_score, 2),
                    "fp_aligned": int(fp_cnt),
                    "fp_query_total": len(q_hashes),
                    "coverage": round(max(0.0, mel_sim), 3),
                    "channels": ["audio"],
                    "matched": [],
                    "missing": [],
                })

        # 전체 후보 정렬 + 영상 내 중복 구간 NMS
        all_candidates.sort(key=lambda x: (-x["score"], -x["fp_aligned"]))
        kept = []
        for c in all_candidates:
            if any(r["video_id"] == c["video_id"] and abs(r["start"] - c["start"]) < max(q_dur * 0.6, 5.0) for r in kept):
                continue
            c["exact"] = (c["fp_aligned"] >= 10 and c["mel_sim"] >= 0.45) or (c["mel_sim"] >= 0.72 and c["z_score"] >= 4.8)
            c["match_kind"] = "원본 음원 위치 일치" if c["exact"] else "유사 음향 구간"
            c["evidence"] = [{
                "track": "audio",
                "start": c["start"],
                "end": c["end"],
                "text": f"음향 지문 {c['fp_aligned']}쌍 일치 · 스펙트럼 유사도 {c['mel_sim']:.2f} · 피크 돌출 Z={c['z_score']:.1f}",
            }]
            kept.append(c)
        results = kept[:top_k]
        # 같은 녹음이 여러 번 방송된 경우(징글·시그널·반복 인용) 정확 일치 위치를 시간순으로 모두 제공
        occurrences = sorted(
            ({"video_id": c["video_id"], "start": c["start"], "end": c["end"], "fp_aligned": c["fp_aligned"], "mel_sim": c["mel_sim"]}
             for c in kept if c["exact"]),
            key=lambda o: (o["video_id"], o["start"]),
        )

        best = results[0] if results else None
        if best and (
            (best["fp_aligned"] >= 10 and best["mel_sim"] >= 0.45)
            or (best["mel_sim"] >= 0.75 and best["z_score"] >= 5.0 and q_temp_std >= 0.12)
        ):
            status = "ok"
        elif best and (
            (best["fp_aligned"] >= 5 and best["mel_sim"] >= 0.30)
            or (best["mel_sim"] >= 0.65 and best["z_score"] >= 4.2 and q_temp_std >= 0.14)
        ):
            status = "needs_review"
        else:
            status = "no_match"

        for r in results:
            r["needs_review"] = status != "ok"

        vision_search._enrich_media_results(con, results)

        # 3단계(선택): 업로드 음원 받아쓰기 → 텍스트·7축 검색 병행
        asr_transcript = ""
        asr_results = None
        if use_asr:
            import ingest
            import search as text_search

            rows = ingest.transcribe(src_path)
            asr_transcript = " ".join(t for _, _, t in rows).strip()
            if asr_transcript:
                asr_results = text_search.search(con, asr_transcript, top_k=top_k, video_ids=video_ids)

        return {
            "query": f"음원 위치 검색: {filename}",
            "mode": "audio",
            "status": status,
            "q_duration": round(q_dur, 2),
            "q_hashes": len(q_hashes),
            "occurrences": occurrences,
            "asr_transcript": asr_transcript,
            "asr_results": asr_results,
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "results": results,
        }
    finally:
        if tmp_path:
            tmp_path.unlink(missing_ok=True)
