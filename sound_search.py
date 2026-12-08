"""소리 의미 검색 엔진 — 소리 이벤트 · 비슷한 소리 · 소리 묘사(텍스트) 검색.

- 디코딩: ffmpeg 48kHz mono 스트리밍(긴 방송도 메모리 일정). AST 입력 16kHz는 1/3 다운샘플.
- 소리 이벤트: AST(MIT/ast-finetuned-audioset-10-10-0.4593, AudioSet 527종, BSD-3) 10초 창·5초 간격
  → 방송 실무용 한국어 묶음(SOUND_GROUPS)으로 사상, 같은 묶음의 겹치는 창은 한 구간으로 병합.
- 소리 임베딩: CLAP(laion/clap-htsat-unfused, Apache-2.0) 5초 창·2.5초 간격 512차원
  → 업로드 음원과 '비슷한 소리', 텍스트 묘사→소리 검색, 자료 보관함 임베딩에 공용.
- 판정: 절대 유사도 + 전체 분포 중앙값 대비 격차(잡음 바닥). 결과는 audio_search와 같은 카드 형식.
"""
import re
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from common import FFMPEG, log_run
import vision_search

AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
CLAP_MODEL = "laion/clap-htsat-unfused"
SR = 48000
AST_SR = 16000
EMB_WIN = 5.0
EMB_HOP = 2.5
AST_WIN = 10.0
AST_HOP = 5.0
SILENT_DB = -50.0
BATCH = 32
PAD = 2.0
QUERY_MAX_SEC = 60.0

# 방송 실무 소리 묶음: AudioSet 원 라벨 → 한국어 표시명, CLAP 영어 묘사, 판정 임곗값(AST 확률), 질의 별칭
SOUND_GROUPS = {
    "박수": {"audioset": ["Applause", "Clapping"], "en": ["applause", "people clapping hands"], "thr": 0.20,
             "aliases": ["박수", "박수갈채", "갈채", "손뼉"]},
    "웃음": {"audioset": ["Laughter", "Giggle", "Chuckle, chortle", "Belly laugh", "Baby laughter"],
             "en": ["people laughing"], "thr": 0.15, "aliases": ["웃음", "웃는", "폭소", "웃음소리"]},
    "환호·함성": {"audioset": ["Cheering", "Chant", "Shout", "Yell", "Children shouting"],
                "en": ["crowd cheering", "people shouting"], "thr": 0.20, "aliases": ["환호", "함성", "구호", "외침", "고함"]},
    "웅성거림·군중": {"audioset": ["Crowd", "Hubbub, speech noise, speech babble"],
                  "en": ["crowd murmuring", "speech babble of many people"], "thr": 0.25,
                  "aliases": ["웅성", "군중", "인파", "소란", "왁자지껄"]},
    "음악": {"audioset": ["Music", "Background music", "Theme music", "Jingle (music)", "Musical instrument"],
             "en": ["background music", "instrumental music"], "thr": 0.30,
             "aliases": ["음악", "배경음악", "배경 음악", "bgm", "브금", "시그널", "로고송", "징글", "연주"]},
    "노래": {"audioset": ["Singing", "Song", "Choir", "Male singing", "Female singing"],
             "en": ["a person singing a song"], "thr": 0.20, "aliases": ["노래", "가창", "합창", "애국가"]},
    "사이렌·경보": {"audioset": ["Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
                             "Fire engine, fire truck (siren)", "Emergency vehicle", "Alarm", "Fire alarm",
                             "Smoke detector, smoke alarm", "Car alarm"],
                "en": ["a siren wailing", "an alarm ringing"], "thr": 0.15,
                "aliases": ["사이렌", "경보", "구급차", "소방차", "경찰차", "알람", "비상벨"]},
    "전화벨": {"audioset": ["Telephone bell ringing", "Ringtone", "Telephone"],
              "en": ["a telephone ringing"], "thr": 0.20, "aliases": ["전화벨", "벨소리", "전화 벨", "전화"]},
    "차량·교통": {"audioset": ["Vehicle", "Car", "Motor vehicle (road)", "Traffic noise, roadway noise", "Car passing by",
                           "Bus", "Truck", "Motorcycle", "Vehicle horn, car horn, honking"],
               "en": ["cars and traffic noise", "a car horn honking"], "thr": 0.25,
               "aliases": ["차량", "자동차", "교통", "도로", "경적", "오토바이", "버스", "트럭", "차 소리"]},
    "기차·항공": {"audioset": ["Train", "Railroad car, train wagon", "Train horn", "Aircraft",
                           "Fixed-wing aircraft, airplane", "Helicopter", "Jet engine", "Aircraft engine"],
               "en": ["a train passing", "an airplane flying", "a helicopter"], "thr": 0.20,
               "aliases": ["기차", "열차", "지하철", "비행기", "헬기", "헬리콥터", "항공기", "전투기"]},
    "폭발·총성": {"audioset": ["Explosion", "Gunshot, gunfire", "Fireworks", "Boom"],
               "en": ["an explosion", "gunshots", "fireworks"], "thr": 0.15,
               "aliases": ["폭발", "총성", "총소리", "폭죽", "불꽃놀이", "굉음"]},
    "비·바람·물": {"audioset": ["Rain", "Rain on surface", "Raindrop", "Wind", "Wind noise (microphone)", "Thunderstorm",
                            "Thunder", "Water", "Ocean", "Waves, surf", "Stream"],
                "en": ["rain falling", "strong wind", "ocean waves", "thunder"], "thr": 0.20,
                "aliases": ["비", "빗소리", "바람", "바람 소리", "천둥", "파도", "물소리", "폭우", "태풍"]},
    "동물": {"audioset": ["Animal", "Dog", "Bark", "Cat", "Meow", "Bird", "Bird vocalization, bird call, bird song",
                        "Livestock, farm animals, working animals"],
             "en": ["a dog barking", "birds chirping", "animal sounds"], "thr": 0.20,
             "aliases": ["개", "강아지", "짖는", "고양이", "새", "새소리", "동물", "닭", "소 울음"]},
    "울음": {"audioset": ["Crying, sobbing", "Baby cry, infant cry", "Whimper"],
             "en": ["a person crying", "a baby crying"], "thr": 0.15,
             "aliases": ["울음", "우는", "흐느낌", "흐느끼는", "아기 울음", "통곡"]},
    "종소리·차임": {"audioset": ["Bell", "Church bell", "Chime", "Ding", "Ding-dong", "Doorbell", "Tubular bells"],
                "en": ["a bell ringing", "a chime"], "thr": 0.15,
                "aliases": ["종소리", "종", "차임", "초인종", "땡"]},
    "카메라 셔터": {"audioset": ["Camera", "Single-lens reflex camera"],
                "en": ["camera shutter clicks"], "thr": 0.15, "aliases": ["셔터", "카메라", "찰칵", "플래시"]},
    "키보드·필기": {"audioset": ["Typing", "Computer keyboard", "Writing"],
                "en": ["typing on a keyboard", "writing with a pen"], "thr": 0.20,
                "aliases": ["타자", "키보드", "타이핑", "필기"]},
    "공사·기계": {"audioset": ["Hammer", "Jackhammer", "Drill", "Power tool", "Sawing", "Engine", "Mechanisms"],
               "en": ["construction machinery", "a power drill"], "thr": 0.20,
               "aliases": ["공사", "망치", "드릴", "기계", "굴착기", "엔진"]},
    "두드림·노크": {"audioset": ["Knock", "Tap", "Wood"],
                "en": ["knocking on wood", "tapping"], "thr": 0.20, "aliases": ["노크", "두드림", "두드리는", "의사봉", "탕탕"]},
    "발소리": {"audioset": ["Walk, footsteps", "Run"], "en": ["footsteps"], "thr": 0.20,
              "aliases": ["발소리", "발걸음", "걷는"]},
    "기침·헛기침": {"audioset": ["Cough", "Throat clearing", "Sneeze", "Sniff"],
                "en": ["a person coughing", "throat clearing"], "thr": 0.15,
                "aliases": ["기침", "헛기침", "목을 가다듬", "재채기", "콧방귀"]},
    "말소리": {"audioset": ["Speech", "Male speech, man speaking", "Female speech, woman speaking",
                         "Narration, monologue", "Conversation"],
              "en": ["a person speaking"], "thr": 0.50, "aliases": ["말소리", "발언", "목소리", "말하는", "대화 소리"]},
    "정적(무음)": {"audioset": [], "en": ["silence"], "thr": 1.0, "aliases": ["무음", "정적", "침묵", "조용한"]},
}
SILENCE_LABEL = "정적(무음)"

# 짧은 소리 2단계 재확인: 10초 창에서는 짧은 웃음·박수가 묻혀(자막 [웃음] 표시 12곳 중 4곳만 검출)
# CLAP 묘사 유사도 상위 SHORT_CAND_FRAC 창만 골라 4초 창 AST로 다시 판정한다.
# 기준값 = max(0.07, 무작위 4초 창 600개(3편×200, seed 0) AST 확률 99분위수×3) → 무작위 창 오탐률 0.5% 이하
SHORT_WIN = 4.0
SHORT_CAND_FRAC = 0.015
SHORT_THR = {"웃음": 0.07, "박수": 0.07, "환호·함성": 0.07, "기침·헛기침": 0.17, "카메라 셔터": 0.15,
             "종소리·차임": 0.07, "두드림·노크": 0.07, "전화벨": 0.07, "울음": 0.07, "폭발·총성": 0.07}

# CLAP 판정 기준(verify_multimodal.py S3~S6에서 재현)
CLAP_TXT_OK = 0.30
CLAP_TXT_GAP = 0.12
# 비슷한 소리 실측: 다른 녹음의 같은 종류(박수 1위 0.587·격차 0.62, 음악 0.743·0.403) vs
# 무관 합성음 5종(사인파·핑크/화이트 노이즈·비프·스윕) 1위 ≤ 0.364·격차 ≤ 0.283.
# 자기 위치는 MP3 재인코딩 후 0.96~0.99, 다른 발언 구간도 0.95까지 올라가므로 절대값 하나로 가르지 않고
# '거의 같은 소리'는 1위가 SIM_SAME 이상이면서 2위 위치보다 SIM_SAME_MARGIN 이상 돋보일 때만 붙인다.
SIM_SAME = 0.93
SIM_SAME_MARGIN = 0.02
SIM_OK = 0.50
SIM_GAP_OK = 0.35
SIM_REVIEW = 0.42
SIM_GAP_REVIEW = 0.30
SIM_TIE = 0.03
SIM_TIE_RANK = 10

_emb_cache = {"n": -1, "db_id": None}


def invalidate_cache():
    _emb_cache.update(n=-1, db_id=None)


# ---------------- 모델 ----------------
@lru_cache(maxsize=1)
def _clap():
    import torch
    from transformers import ClapModel, ClapProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = ClapProcessor.from_pretrained(CLAP_MODEL)
    model = ClapModel.from_pretrained(CLAP_MODEL).to(device).eval()
    return processor, model, device


@lru_cache(maxsize=1)
def _ast():
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    fe = ASTFeatureExtractor.from_pretrained(AST_MODEL)
    model = ASTForAudioClassification.from_pretrained(AST_MODEL, dtype=dtype).to(device).eval()
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    pos = {name: i for i, name in enumerate(labels)}
    group_idx = {g: [pos[n] for n in spec["audioset"]] for g, spec in SOUND_GROUPS.items() if spec["audioset"]}
    return fe, model, device, dtype, labels, group_idx


def _l2(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.clip(n, 1e-8, None)).astype(np.float32)


def encode_clap_audio(windows):
    """48kHz 파형 창 리스트 → L2 정규화 CLAP 오디오 임베딩 (n×512)."""
    import torch

    if not windows:
        return np.zeros((0, 512), dtype=np.float32)
    processor, model, device = _clap()
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), BATCH):
            inp = processor(audio=[w.astype(np.float32) for w in windows[i:i + BATCH]], sampling_rate=SR, return_tensors="pt")
            feats = model.get_audio_features(**{k: v.to(device) for k, v in inp.items()}).pooler_output
            out.append(feats.float().cpu().numpy())
    return _l2(np.vstack(out))


def encode_clap_text(texts):
    """영어 소리 묘사 리스트 → L2 정규화 CLAP 텍스트 임베딩 (n×512)."""
    import torch

    processor, model, device = _clap()
    with torch.no_grad():
        inp = processor(text=list(texts), return_tensors="pt", padding=True)
        feats = model.get_text_features(**{k: v.to(device) for k, v in inp.items()}).pooler_output
    return _l2(feats.float().cpu().numpy())


def ast_probs(windows, sr=SR):
    """파형 창 리스트(48kHz 또는 16kHz) → AudioSet 527종 시그모이드 확률 (n×527)."""
    import torch

    fe, model, device, dtype, _, _ = _ast()
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), BATCH):
            batch16 = [(w if sr == AST_SR else resample_poly(w, 1, 3)).astype(np.float32) for w in windows[i:i + BATCH]]
            inp = fe(batch16, sampling_rate=AST_SR, return_tensors="pt")
            logits = model(input_values=inp["input_values"].to(device, dtype)).logits
            out.append(logits.float().sigmoid().cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, 527), dtype=np.float32)


def group_scores(probs_row):
    """한 창의 AudioSet 확률 → {묶음: (점수, 대표 원 라벨)}."""
    _, _, _, _, labels, group_idx = _ast()
    out = {}
    for g, idxs in group_idx.items():
        j = max(idxs, key=lambda k: probs_row[k])
        out[g] = (float(probs_row[j]), labels[j])
    return out


# ---------------- 디코딩 ----------------
def _rms_db(x):
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9)) if len(x) else -120.0


def _iter_pcm(path, block_sec=60.0):
    cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n_bytes = int(SR * block_sec) * 2
    while True:
        buf = proc.stdout.read(n_bytes)
        if not buf:
            break
        yield np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    if proc.wait() != 0:
        raise RuntimeError(err[-1000:])


def iter_windows(path, specs=(("emb", EMB_WIN, EMB_HOP), ("ast", AST_WIN, AST_HOP)), max_sec=None):
    """스트리밍 디코딩으로 (종류, 시작초, 끝초, 48kHz 파형) 창을 시간순 생성. 마지막 1초 이상 잔여 창도 포함."""
    plan = {k: (int(round(w * SR)), int(round(h * SR))) for k, w, h in specs}
    nxt = {k: 0 for k in plan}
    buf = np.zeros(0, dtype=np.float32)
    buf0 = 0
    limit = int(max_sec * SR) if max_sec else None
    for block in _iter_pcm(path):
        buf = np.concatenate([buf, block])
        if limit is not None and buf0 + len(buf) >= limit:
            buf = buf[: max(0, limit - buf0)]
        end = buf0 + len(buf)
        for k, (w, h) in plan.items():
            while nxt[k] + w <= end:
                i = nxt[k] - buf0
                yield k, nxt[k] / SR, (nxt[k] + w) / SR, buf[i:i + w]
                nxt[k] += h
        drop = min(nxt.values()) - buf0
        if drop > 0:
            buf = buf[drop:]
            buf0 += drop
        if limit is not None and buf0 + len(buf) >= limit:
            break
    end = buf0 + len(buf)
    for k, (w, h) in plan.items():
        while nxt[k] + SR <= end:
            i = nxt[k] - buf0
            yield k, nxt[k] / SR, end / SR, buf[i:]
            nxt[k] += h


# ---------------- 색인 ----------------
def _merge_hits(hits):
    """같은 묶음의 겹치거나 맞닿은 창을 하나의 [start, end) 이벤트로 병합."""
    merged = []
    for label, s, e, score, src in sorted(hits, key=lambda x: (x[0], x[1])):
        last = merged[-1] if merged else None
        if last and last["label"] == label and s <= last["end"] + 1e-6:
            last["end"] = max(last["end"], e)
            if score > last["score"]:
                last["score"], last["source_label"] = score, src
        else:
            merged.append({"label": label, "start": s, "end": e, "score": score, "source_label": src})
    return merged


def analyze_file(path, max_sec=None, with_events=True):
    """임의 길이 음원 파일 → CLAP 창 임베딩 + (선택) AST 이벤트 구간. 방송 색인과 자료 보관함이 공용."""
    emb_meta, emb_wins, ast_meta, ast_wins, hits = [], [], [], [], []
    vecs, last_end = [], 0.0
    specs = (("emb", EMB_WIN, EMB_HOP), ("ast", AST_WIN, AST_HOP)) if with_events else (("emb", EMB_WIN, EMB_HOP),)

    def flush_emb():
        if emb_wins:
            vecs.append(encode_clap_audio(emb_wins))
            emb_wins.clear()

    def flush_ast():
        if ast_wins:
            probs = ast_probs(ast_wins)
            for (s, e), row in zip(ast_meta, probs):
                for g, (sc, src) in group_scores(row).items():
                    if sc >= SOUND_GROUPS[g]["thr"]:
                        hits.append((g, s, e, sc, src))
            ast_wins.clear()
            ast_meta.clear()

    for kind, s, e, w in iter_windows(path, specs=specs, max_sec=max_sec):
        last_end = max(last_end, e)
        db = _rms_db(w)
        if kind == "emb":
            emb_meta.append((s, e, db))
            emb_wins.append(w)
            if len(emb_wins) >= BATCH:
                flush_emb()
        elif db < SILENT_DB:
            hits.append((SILENCE_LABEL, s, e, 1.0, f"RMS {db:.0f} dBFS"))
        else:
            ast_meta.append((s, e))
            ast_wins.append(w)
            if len(ast_wins) >= BATCH:
                flush_ast()
    flush_emb()
    flush_ast()
    mat = np.vstack(vecs) if vecs else np.zeros((0, 512), dtype=np.float32)
    if with_events and len(emb_meta):
        hits += _refine_short(path, emb_meta, mat, max_sec)
    return {"emb_meta": emb_meta, "vecs": mat, "events": _merge_hits(hits), "duration": last_end}


def _refine_short(path, emb_meta, mat, max_sec=None):
    """짧은 소리 묶음마다 CLAP 묘사 유사도 상위 창을 후보로 뽑아 4초 창 2개([s,s+4), [s+1,s+5))를 AST로 재판정."""
    cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-i", str(path)]
    if max_sec:
        cmd += ["-t", f"{float(max_sec):.3f}"]
    proc = subprocess.run(cmd + ["-vn", "-ac", "1", "-ar", str(AST_SR), "-f", "s16le", "-"], capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore")[-800:])
    pcm = np.frombuffer(proc.stdout, dtype=np.int16)
    loud = np.array([db >= SILENT_DB for _, _, db in emb_meta])
    n_cand = max(5, int(np.ceil(SHORT_CAND_FRAC * len(emb_meta))))
    cand = {}
    for g in SHORT_THR:
        sims = (mat @ encode_clap_text(SOUND_GROUPS[g]["en"]).T).max(axis=1)
        sims[~loud] = -1.0
        for i in np.argsort(-sims)[:n_cand]:
            if sims[i] > -1:
                for off in (0.0, 1.0):
                    cand.setdefault(round(emb_meta[i][0] + off, 2), set()).add(g)
    starts = sorted(s for s in cand if int(s * AST_SR) + AST_SR <= len(pcm))
    wins = [pcm[int(s * AST_SR): int((s + SHORT_WIN) * AST_SR)].astype(np.float32) / 32768.0 for s in starts]
    hits = []
    for s, row in zip(starts, ast_probs(wins, sr=AST_SR) if wins else []):
        scores = group_scores(row)
        for g in cand[s]:
            sc, src = scores[g]
            if sc >= SHORT_THR[g]:
                hits.append((g, s, s + SHORT_WIN, sc, f"{src} (4초 재확인)"))
    return hits


def index_video_sound(con, video_id, audio_src=None, log=None):
    """방송 1편의 CLAP 소리 임베딩(audio_emb)과 AST 소리 이벤트(sound_event)를 구축."""
    row = con.execute("SELECT video_id, title, url, path FROM media WHERE video_id=?", (video_id,)).fetchone()
    if not row:
        raise ValueError(f"영상을 찾을 수 없습니다: {video_id}")
    if audio_src is None:
        import audio_search

        with audio_search.audio_source(row, log=log) as (src, _):
            return index_video_sound(con, video_id, audio_src=src, log=log)

    t0 = time.time()
    if log:
        log(f"[{video_id}] 소리 이벤트(AST)·소리 임베딩(CLAP) 분석 중…")
    res = analyze_file(audio_src)
    con.execute("DELETE FROM audio_emb WHERE video_id=?", (video_id,))
    con.execute("DELETE FROM sound_event WHERE video_id=?", (video_id,))
    con.executemany(
        "INSERT INTO audio_emb(video_id,start,end,model,vec,rms_db) VALUES(?,?,?,?,?,?)",
        [(video_id, s, e, CLAP_MODEL, v.tobytes(), db) for (s, e, db), v in zip(res["emb_meta"], res["vecs"])],
    )
    con.executemany(
        "INSERT INTO sound_event(video_id,start,end,label,source_label,score,model) VALUES(?,?,?,?,?,?,?)",
        [
            (video_id, ev["start"], ev["end"], ev["label"], ev["source_label"], round(ev["score"], 4),
             "rms" if ev["label"] == SILENCE_LABEL else AST_MODEL)
            for ev in res["events"]
        ],
    )
    con.commit()
    invalidate_cache()
    dt = time.time() - t0
    log_run(con, video_id, "index_sound", dt, items=len(res["emb_meta"]), model=f"{CLAP_MODEL}+{AST_MODEL}")
    n_ev = sum(1 for ev in res["events"] if ev["label"] != "말소리")
    if log:
        log(f"소리 색인 완료: [{video_id}] 임베딩 창 {len(res['emb_meta']):,}개 · 소리 이벤트 {n_ev}건 ({dt:.1f}초)")
    return {"video_id": video_id, "emb_windows": len(res["emb_meta"]), "events": n_ev, "seconds": round(dt, 2)}


# ---------------- 조회 공통 ----------------
def _load_emb_cache(con):
    n = con.execute("SELECT COUNT(*) FROM audio_emb").fetchone()[0]
    if _emb_cache["n"] != n or _emb_cache["db_id"] != id(con):
        rows = con.execute("SELECT video_id, start, end, rms_db, vec FROM audio_emb ORDER BY video_id, start").fetchall()
        if rows:
            vids = np.array([r["video_id"] for r in rows], dtype=object)
            blocks, a = {}, 0
            for i in range(1, len(rows) + 1):
                if i == len(rows) or vids[i] != vids[a]:
                    blocks[vids[a]] = (a, i)
                    a = i
            _emb_cache.update(
                n=n, db_id=id(con), vids=vids, blocks=blocks,
                starts=np.array([r["start"] for r in rows], dtype=np.float64),
                ends=np.array([r["end"] for r in rows], dtype=np.float64),
                silent=np.array([(r["rms_db"] if r["rms_db"] is not None else 0.0) < SILENT_DB for r in rows]),
                mat=np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows]),
            )
        else:
            _emb_cache.update(n=0, db_id=id(con), mat=None, blocks={})
    return _emb_cache


def _events_in(con, video_id, start, end, exclude=("말소리",)):
    marks = ",".join("?" * len(exclude))
    return [
        dict(r)
        for r in con.execute(
            f"SELECT label, source_label, MAX(score) score FROM sound_event WHERE video_id=? AND end > ? AND start < ? "
            f"AND label NOT IN ({marks}) GROUP BY label ORDER BY score DESC",
            (video_id, start, end, *exclude),
        )
    ]


def _card(video_id, start, end, score, kind, evidence, matched=(), needs_review=False, **extra):
    d = {
        "video_id": video_id,
        "start": round(float(start), 2),
        "end": round(float(end), 2),
        "env_start": max(0.0, float(start) - PAD),
        "env_end": float(end) + PAD,
        "score": round(float(score), 4),
        "coverage": round(float(score), 3),
        "match_kind": kind,
        "needs_review": needs_review,
        "channels": ["sound"],
        "matched": list(matched),
        "missing": [],
        "evidence": [{"track": "sound", "start": float(start), "end": float(end), "text": evidence}],
    }
    d.update(extra)
    return d


def _no_match(query, mode, reason, t0, **extra):
    d = {"query": query, "mode": mode, "status": "no_match", "reason": reason,
         "elapsed_ms": round((time.time() - t0) * 1000, 1), "results": []}
    d.update(extra)
    return d


# ---------------- 소리 묘사(텍스트) 검색 ----------------
def match_sound_groups(text):
    """질의 문장에서 소리 묶음을 결정론적으로 찾는다(2글자 이상 별칭은 부분 일치, 1글자는 형태소 토큰 일치)."""
    import index

    q = re.sub(r"\s+", " ", text.strip().lower())
    q_nospace = q.replace(" ", "")
    toks = {t.form for t in index.kiwi().tokenize(q)}
    found = []
    for g, spec in SOUND_GROUPS.items():
        for a in spec["aliases"]:
            hit = (a in toks) if len(a) == 1 else (a in q or a.replace(" ", "") in q_nospace)
            if hit:
                found.append(g)
                break
    return found


def event_summary(con, video_ids=None):
    vf = f" AND video_id IN ({','.join('?' * len(video_ids))})" if video_ids else ""
    rows = con.execute(
        "SELECT label, COUNT(*) n, SUM(end-start) total_sec, MAX(score) max_score FROM sound_event "
        f"WHERE 1=1{vf} GROUP BY label ORDER BY n DESC",
        list(video_ids or []),
    ).fetchall()
    order = list(SOUND_GROUPS)
    return sorted([dict(r) for r in rows], key=lambda r: order.index(r["label"]) if r["label"] in order else 99)


def list_events(con, video_id=None, labels=None, min_score=0.0):
    sql = "SELECT e.*, m.title FROM sound_event e JOIN media m ON m.video_id=e.video_id WHERE e.score >= ?"
    params = [min_score]
    if video_id:
        sql += " AND e.video_id=?"
        params.append(video_id)
    if labels:
        sql += f" AND e.label IN ({','.join('?' * len(labels))})"
        params += list(labels)
    return [dict(r) for r in con.execute(sql + " ORDER BY e.video_id, e.start", params)]


def search_events(con, labels, top_k=10, video_ids=None, min_score=None):
    """소리 이벤트 묶음(예: ['박수'])이 나오는 방송 구간을 점수순으로 반환."""
    t0 = time.time()
    query = "소리 이벤트: " + ", ".join(labels)
    rows = []
    for g in labels:
        thr = SOUND_GROUPS[g]["thr"] if min_score is None else min_score
        sql = "SELECT * FROM sound_event WHERE label=? AND score >= ?"
        params = [g, thr]
        if video_ids:
            sql += f" AND video_id IN ({','.join('?' * len(video_ids))})"
            params += list(video_ids)
        rows += [dict(r) for r in con.execute(sql, params)]
    rows.sort(key=lambda r: -r["score"])
    results = [
        _card(r["video_id"], r["start"], r["end"], r["score"], f"소리 이벤트 · {r['label']}",
              f"AST {r['source_label']} 확률 {r['score']:.2f} (구간 {r['end'] - r['start']:.0f}초)",
              matched=[r["label"]], event_label=r["label"], event_score=r["score"])
        for r in rows[:top_k]
    ]
    vision_search._enrich_media_results(con, results)
    return {"query": query, "mode": "sound_event", "status": "ok" if results else "no_match",
            "reason": "" if results else "선택한 소리가 기준 확률 이상으로 나온 구간이 없습니다.",
            "total_hits": len(rows), "elapsed_ms": round((time.time() - t0) * 1000, 1), "results": results}


def search_by_sound_text(con, query, top_k=10, video_ids=None, groups=None):
    """한국어 소리 묘사(예: '박수 소리', '사이렌 울리는 장면') 또는 영어 묘사로 방송 구간 검색.
    1순위 근거는 AST 이벤트(정밀), CLAP 텍스트→소리 유사도는 순위 보강과 이벤트 미검출 시 참고 후보.
    groups를 주면 질의에서 소리 묶음을 다시 찾지 않고 그 묶음만 쓴다(라우터가 말소리·부정된 소리를 이미 걸러 낸 경우)."""
    t0 = time.time()
    groups = match_sound_groups(query) if groups is None else list(groups)
    latin = re.sub(r"[^A-Za-z ]", "", query).strip()
    prompts = [p for g in groups for p in SOUND_GROUPS[g]["en"]]
    if not prompts and len(latin) >= 3 and not re.search(r"[가-힣]", query):
        prompts = [latin]
    if not prompts:
        examples = ", ".join(g for g in SOUND_GROUPS if g != "말소리")
        return _no_match(query, "sound_text", f"소리 사전에 없는 표현입니다. 이런 소리를 찾을 수 있습니다: {examples} (영어 묘사도 가능)", t0,
                         groups=[])

    # 무음 구간은 CLAP 창(무음 창은 -1로 제외)으로 확인할 수 없고, 겹친 비무음 창의 묘사 유사도는 무음의 반대 근거다
    clap_prompts = [p for g in groups if g != SILENCE_LABEL for p in SOUND_GROUPS[g]["en"]] if groups else prompts
    cache = _load_emb_cache(con)
    clap_sim = None
    if clap_prompts and cache.get("mat") is not None:
        tv = encode_clap_text(clap_prompts)
        clap_sim = (cache["mat"] @ tv.T).max(axis=1)
        clap_sim[cache["silent"]] = -1.0
        if video_ids:
            clap_sim[~np.isin(cache["vids"], list(video_ids))] = -1.0

    def clap_in(vid, s, e):
        if clap_sim is None or vid not in cache["blocks"]:
            return 0.0
        a, b = cache["blocks"][vid]
        m = (cache["starts"][a:b] < e) & (cache["ends"][a:b] > s)
        return float(clap_sim[a:b][m].max()) if m.any() else 0.0

    cands = []
    for g in groups:
        sql = "SELECT * FROM sound_event WHERE label=? AND score >= ?"
        params = [g, SOUND_GROUPS[g]["thr"]]
        if video_ids:
            sql += f" AND video_id IN ({','.join('?' * len(video_ids))})"
            params += list(video_ids)
        for r in con.execute(sql, params):
            c = 0.0 if g == SILENCE_LABEL else clap_in(r["video_id"], r["start"], r["end"])
            cands.append(_card(
                r["video_id"], r["start"], r["end"], 0.7 * r["score"] + 0.3 * max(0.0, c),
                f"소리 이벤트 · {r['label']}",
                f"AST {r['source_label']} 확률 {r['score']:.2f} · CLAP 묘사 유사도 {c:.2f}",
                matched=[r["label"]], event_label=r["label"], event_score=r["score"], clap_sim=round(c, 3),
            ))

    status = "ok" if cands else "no_match"
    floor = {}
    if clap_sim is not None:
        valid = clap_sim[clap_sim > -1]
        if len(valid):
            top1, med = float(valid.max()), float(np.median(valid))
            floor = {"top1_clap": round(top1, 3), "median_clap": round(med, 3), "gap": round(top1 - med, 3)}
            clap_ok = top1 >= CLAP_TXT_OK and (top1 - med) >= CLAP_TXT_GAP
            if not cands and clap_ok:
                status = "needs_review"
            if clap_ok:
                for i in np.argsort(-clap_sim)[:60]:
                    if clap_sim[i] < max(CLAP_TXT_OK, top1 - 0.08):
                        break
                    vid, s, e = cache["vids"][i], cache["starts"][i], cache["ends"][i]
                    if any(c["video_id"] == vid and c["start"] - 2.5 < s < c["end"] + 2.5 for c in cands):
                        continue
                    cands.append(_card(vid, s, e, 0.3 * float(clap_sim[i]), "소리 묘사 유사(CLAP)",
                                       f"CLAP 텍스트→소리 유사도 {float(clap_sim[i]):.2f} (이벤트 태깅 미검출 · 직접 들어 확인)",
                                       needs_review=True, clap_sim=round(float(clap_sim[i]), 3)))

    # 정적 이벤트는 점수가 전부 같아(무음은 확률이 아닌 1.0) 구분 근거가 길이뿐이므로 같은 점수면 긴 구간을 앞세운다
    cands.sort(key=lambda r: (-r["score"], -(r["end"] - r["start"])))
    results = cands[:top_k]
    vision_search._enrich_media_results(con, results)
    return {"query": query, "mode": "sound_text", "status": status, "groups": groups, "prompts": prompts,
            "noise_floor": floor, "total_hits": len(cands),
            "reason": "" if results else "해당 소리가 기준 이상으로 나온 구간을 찾지 못했습니다.",
            "elapsed_ms": round((time.time() - t0) * 1000, 1), "results": results}


# ---------------- 비슷한 소리(음원→음원) 검색 ----------------
def _materialize(audio_input, filename):
    if isinstance(audio_input, (str, Path)):
        return Path(audio_input), Path(audio_input).name, None
    suf = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suf, delete=False) as tf:
        tf.write(bytes(audio_input))
    return Path(tf.name), filename, Path(tf.name)


def tag_audio_file(path, max_sec=QUERY_MAX_SEC, top_n=5):
    """음원 파일의 주요 소리 묶음 [(묶음, 점수, 원 라벨)] — 업로드 질의 설명·자료 보관함 자동 태그용."""
    wins = [w for k, s, e, w in iter_windows(path, specs=(("ast", AST_WIN, AST_HOP),), max_sec=max_sec)]
    loud = [w for w in wins if _rms_db(w) >= SILENT_DB]
    if not loud:
        return [(SILENCE_LABEL, 1.0, "RMS")] if wins else []
    best = {}
    for row in ast_probs(loud):
        for g, (sc, src) in group_scores(row).items():
            if sc > best.get(g, (0.0, ""))[0]:
                best[g] = (sc, src)
    ranked = sorted(((g, sc, src) for g, (sc, src) in best.items() if sc >= SOUND_GROUPS[g]["thr"]), key=lambda x: -x[1])
    return [(g, round(sc, 3), src) for g, sc, src in ranked[:top_n]]


def search_similar_sound(con, audio_input, filename="uploaded_audio.wav", top_k=5, video_ids=None, exclude=None):
    """업로드 음원과 '비슷한 소리'가 나는 방송 구간(완전히 같은 녹음이 아니어도 됨)을 CLAP 임베딩으로 찾는다.
    여러 창으로 나뉜 질의는 시간 정렬된 대각 평균으로 비교. exclude=(video_id, start, end)는 결과에서 제외."""
    t0 = time.time()
    cache = _load_emb_cache(con)
    src, label, tmp = _materialize(audio_input, filename)
    query = f"비슷한 소리 검색: {label}"
    try:
        if cache.get("mat") is None:
            return _no_match(query, "sound_similar", "아직 소리 임베딩이 구축된 영상이 없습니다.", t0)
        wins = list(iter_windows(src, specs=(("emb", EMB_WIN, EMB_HOP),), max_sec=QUERY_MAX_SEC))
        q_dur = max((e for _, _, e, _ in wins), default=0.0)
        # 꼬리 자투리 창(반복 채움으로 임베딩이 왜곡됨)은 빼고, 5초보다 짧은 조각일 때만 첫 창 하나를 쓴다
        full = [w for w in wins if w[2] - w[1] >= EMB_WIN - 1e-6]
        wins = full or wins[:1]
        loud = [w for _, _, _, w in wins if _rms_db(w) >= SILENT_DB]
        if q_dur < 1.0:
            return _no_match(query, "sound_similar", "음원이 너무 짧습니다(최소 1초 이상 필요).", t0, q_duration=round(q_dur, 2))
        if not loud:
            return _no_match(query, "sound_similar", "업로드 음원이 거의 무음입니다.", t0, q_duration=round(q_dur, 2))
        q_tags = tag_audio_file(src)
        Q = encode_clap_audio([w for _, _, _, w in wins])
        q_silent = np.array([_rms_db(w) < SILENT_DB for _, _, _, w in wins])
        S = cache["mat"] @ Q.T
        S[:, q_silent] = np.nan
        nq = Q.shape[0]

        cand_vid, cand_idx, cand_score = [], [], []
        for vid, (a, b) in cache["blocks"].items():
            if video_ids and vid not in video_ids:
                continue
            blk = S[a:b]
            L = b - a
            if nq == 1 or L < nq:
                sc = np.nanmax(blk, axis=1)
            else:
                stack = np.stack([blk[i:L - nq + 1 + i, i] for i in range(nq)], axis=1)
                sc = np.nanmean(stack, axis=1)
            sc = np.where(cache["silent"][a:a + len(sc)], -1.0, sc)
            cand_vid += [vid] * len(sc)
            cand_idx += list(range(a, a + len(sc)))
            cand_score.append(sc)
        if not cand_score:
            return _no_match(query, "sound_similar", "선택한 영상에 소리 임베딩이 없습니다.", t0)
        scores = np.concatenate(cand_score)
        if exclude:
            ev, es, ee = exclude
            st = cache["starts"][cand_idx]
            scores = np.where((np.array(cand_vid, dtype=object) == ev) & (st < ee) & (st + q_dur > es), -1.0, scores)
        valid = scores[scores > -1]
        top1, med = float(valid.max()), float(np.median(valid))
        gap = top1 - med
        if top1 >= SIM_OK and gap >= SIM_GAP_OK:
            status = "ok"
        elif top1 >= SIM_REVIEW and gap >= SIM_GAP_REVIEW:
            status = "needs_review"
        else:
            status = "no_match"

        # 시간 NMS로 서로 다른 위치 후보를 모은 뒤, 상위권이 거의 동점이면(같은 종류의 소리가 아카이브 전반에 고르게 있음)
        # 위치를 특정할 수 없으므로 '확인 필요'로 낮춘다
        picks = []
        for p in np.argsort(-scores):
            if scores[p] <= -1 or len(picks) >= max(top_k, SIM_TIE_RANK):
                break
            vid, s = cand_vid[p], float(cache["starts"][cand_idx[p]])
            if not any(v == vid and abs(t - s) < max(q_dur * 0.6, EMB_WIN) for v, t, _ in picks):
                picks.append((vid, s, p))
        spread = float(scores[picks[0][2]] - scores[picks[-1][2]]) if len(picks) >= SIM_TIE_RANK else 1.0
        tie = spread < SIM_TIE
        if tie and status == "ok":
            status = "needs_review"

        second = float(scores[picks[1][2]]) if len(picks) > 1 else -1.0
        results = []
        span = max(q_dur, EMB_WIN)
        for vid, s, p in picks:
            sc = float(scores[p])
            if len(results) >= top_k or sc < top1 - 0.25:
                break
            same = not results and sc >= SIM_SAME and sc - second >= SIM_SAME_MARGIN
            e = s + span
            evs = _events_in(con, vid, s, e)
            ev_txt = ", ".join(f"{x['label']} {x['score']:.2f}" for x in evs[:3]) or "태깅된 특이 소리 없음(말소리 위주)"
            results.append(_card(
                vid, s, e, sc, "거의 같은 소리" if same else "비슷한 소리",
                f"CLAP 소리 유사도 {sc:.2f} · 이 구간 소리: {ev_txt}",
                matched=[x["label"] for x in evs[:3]], needs_review=status != "ok", clap_sim=round(sc, 3),
            ))
        vision_search._enrich_media_results(con, results)
        return {"query": query, "mode": "sound_similar", "status": status, "q_duration": round(q_dur, 2),
                "q_windows": nq, "q_tags": q_tags,
                "noise_floor": {"top1_clap": round(top1, 3), "median_clap": round(med, 3), "gap": round(gap, 3),
                                f"spread_top{SIM_TIE_RANK}": round(spread, 3)},
                "tie": tie,
                "reason": ("방송 아카이브에 비슷한 소리가 기준 이상으로 나오지 않습니다(소리 잡음 바닥 미만)." if status == "no_match" else
                           "같은 종류의 소리(예: 회의실 발언)가 아카이브 전반에 고르게 있어 위치를 하나로 특정할 수 없습니다. "
                           "같은 녹음을 찾으려면 '정확 위치' 모드를 쓰세요." if tie else ""),
                "elapsed_ms": round((time.time() - t0) * 1000, 1), "results": results}
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
