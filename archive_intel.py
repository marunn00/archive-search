"""방송 아카이브 지능 분석 — 챕터 분할 · 음향 화자 전환 · 교차 모달 근거 (DB 읽기 전용, 결정론 계산).

모든 파생 항목은 source(근거 테이블)·method(계산 방식)를 함께 남긴다. LLM·오디오 재디코딩은 쓰지 않는다.
"""
import re
import time
from bisect import bisect_left, bisect_right
from collections import Counter

import numpy as np

from common import tc

SPEECH_TRACKS = ("sub", "asr")
CHAPTER_WEIGHTS = {"topic": 0.6, "shot": 0.25, "sound": 0.15}
TRANSITION_LABELS = ("음악", "정적(무음)", "박수")
SNAP_SEC = 3.0
TOPIC_WINDOW = 8
STD_K = 1.0


def _ms(t0):
    return round((time.time() - t0) * 1000, 1)


def _duration(con, video_id):
    row = con.execute("SELECT duration FROM media WHERE video_id=?", (video_id,)).fetchone()
    if row and row[0]:
        return float(row[0])
    ends = [con.execute(f"SELECT MAX({c}) FROM {t} WHERE video_id=?", (video_id,)).fetchone()[0]
            for t, c in (("segment", "end"), ("shot", "end"), ("sound_event", "end"), ("audio_emb", "end"))]
    return max([float(e) for e in ends if e] or [0.0])


def _unit(mat):
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(n == 0, 1.0, n)


def _speech_vectors(con, video_id):
    """문장창 벡터(seg_vec)를 가진 말 구간(sub/asr 우선, 없으면 전 트랙) → (starts, unit vectors)."""
    for tracks in (SPEECH_TRACKS, ("sub", "asr", "ocr")):
        marks = ",".join("?" * len(tracks))
        rows = con.execute(
            f"SELECT s.start, v.vec FROM segment s JOIN seg_vec v USING(seg_id) "
            f"WHERE s.video_id=? AND s.track IN ({marks}) ORDER BY s.start", (video_id, *tracks)).fetchall()
        if len(rows) >= 2:
            starts = np.array([r[0] for r in rows], dtype=float)
            vecs = _unit(np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]).astype(np.float64))
            return starts, vecs
    return np.zeros(0), np.zeros((0, 0))


def _topic_shift(starts, vecs, w=TOPIC_WINDOW):
    """인접 문장창 평균 벡터의 코사인 거리 → (시각, 이동량)."""
    n = len(starts)
    out = []
    for i in range(1, n):
        a, b = vecs[max(0, i - w):i].mean(axis=0), vecs[i:i + w].mean(axis=0)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        out.append((float(starts[i]), float(1.0 - a @ b / (na * nb)) if na and nb else 0.0))
    return out


def _near_max(sorted_times, values, t, radius=SNAP_SEC):
    lo, hi = bisect_left(sorted_times, t - radius), bisect_right(sorted_times, t + radius)
    return max(values[lo:hi], default=0.0)


def _top(counter, n):
    return [k for k, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def detect_chapters(con, video_id, min_gap_sec=120.0):
    t0 = time.time()
    dur = _duration(con, video_id)
    starts, vecs = _speech_vectors(con, video_id)
    topic = _topic_shift(starts, vecs) if len(starts) > 1 else []
    tmax = max([s for _, s in topic], default=0.0)
    shots = con.execute("SELECT start, boundary_score FROM shot WHERE video_id=? ORDER BY start", (video_id,)).fetchall()
    shot_t = [r[0] for r in shots]
    shot_v = [float(r[1]) if r[1] is not None else 1.0 for r in shots]
    smax = max(shot_v, default=0.0)
    marks = ",".join("?" * len(TRANSITION_LABELS))
    snd = sorted({float(t) for r in con.execute(
        f"SELECT start, end FROM sound_event WHERE video_id=? AND label IN ({marks})",
        (video_id, *TRANSITION_LABELS)) for t in r})

    cands = []
    for t, sh in topic:
        if t < min_gap_sec or t > dur - min_gap_sec:
            continue
        ts = sh / tmax if tmax else 0.0
        ss = _near_max(shot_t, shot_v, t) / smax if smax else 0.0
        k = bisect_left(snd, t - SNAP_SEC)
        so = 1.0 if k < len(snd) and snd[k] <= t + SNAP_SEC else 0.0
        score = CHAPTER_WEIGHTS["topic"] * ts + CHAPTER_WEIGHTS["shot"] * ss + CHAPTER_WEIGHTS["sound"] * so
        cands.append((t, score))
    chosen = []
    if cands:
        vals = np.array([s for _, s in cands])
        thr = float(vals.mean() + STD_K * vals.std())
        for t, s in sorted(cands, key=lambda c: (-c[1], c[0])):
            if s < thr:
                break
            if all(abs(t - c[0]) >= min_gap_sec for c in chosen):
                chosen.append((t, s))
        chosen.sort()
    bounds = [(0.0, 0.0)] + chosen + [(dur, 0.0)]

    ent = con.execute("SELECT start, canonical FROM entity_tag WHERE video_id=?", (video_id,)).fetchall()
    scn = con.execute("SELECT pts, label FROM scene_tag WHERE video_id=?", (video_id,)).fetchall()
    sev = con.execute("SELECT start, label FROM sound_event WHERE video_id=? AND label NOT IN ('말소리','정적(무음)')",
                      (video_id,)).fetchall()
    sents = con.execute("SELECT start, text FROM sentence WHERE video_id=? AND track IN ('sub','asr') ORDER BY start",
                        (video_id,)).fetchall()
    chapters = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i][0], bounds[i + 1][0]
        if e <= s:
            continue
        ents = Counter(c for t, c in ent if s <= t < e)
        scenes = Counter(l for t, l in scn if s <= t < e)
        sounds = Counter(l for t, l in sev if s <= t < e)
        first = next((x for t, x in sents if s <= t < e), "")
        hint = " · ".join(_top(ents, 2)) or (first[:30] if first else f"챕터 {len(chapters) + 1}")
        chapters.append({
            "idx": len(chapters) + 1, "start": round(s, 3), "end": round(e, 3), "start_tc": tc(s), "end_tc": tc(e),
            "duration": round(e - s, 3), "title_hint": hint, "top_entities": _top(ents, 5),
            "top_scenes": _top(scenes, 3), "top_sounds": _top(sounds, 3),
            "boundary_score": round(bounds[i][1], 4),
            "source": "seg_vec+shot+sound_event+entity_tag+scene_tag",
        })
    return {"video_id": video_id,
            "method": f"topic-shift(seg_vec cos, w={TOPIC_WINDOW}) x{CHAPTER_WEIGHTS['topic']} + shot x{CHAPTER_WEIGHTS['shot']} "
                      f"+ sound(music/silence/applause) x{CHAPTER_WEIGHTS['sound']}; mean+{STD_K}std, min_gap={min_gap_sec}s",
            "chapters": chapters, "elapsed_ms": _ms(t0)}


def detect_speaker_turns(con, video_id, min_turn_sec=8.0):
    t0 = time.time()
    method = "audio_emb(CLAP) adjacent-window cosine-shift peaks + sentence snap + centroid clustering"
    base = {"video_id": video_id, "method": method, "upgrade_target": "pyannote Community-1 / ElevenLabs Scribe"}
    rows = con.execute("SELECT start, end, vec FROM audio_emb WHERE video_id=? ORDER BY start", (video_id,)).fetchall()
    if len(rows) < 4:
        return {**base, "turn_count": 0, "turns": [], "elapsed_ms": _ms(t0)}
    st = np.array([r[0] for r in rows])
    en = np.array([r[1] for r in rows])
    emb = _unit(np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows]).astype(np.float64))
    k = 3
    pos, shift = [], []
    for i in range(1, len(rows)):
        a, b = emb[max(0, i - k):i].mean(axis=0), emb[i:i + k].mean(axis=0)
        pos.append(i)
        shift.append(float(1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
    shift = np.array(shift)
    thr = float(shift.mean() + STD_K * shift.std())
    sents = con.execute("SELECT start, end, text FROM sentence WHERE video_id=? AND track IN ('sub','asr') ORDER BY start",
                        (video_id,)).fetchall()
    sent_starts = [s[0] for s in sents]
    peaks = []
    for j, i in enumerate(pos):
        lo, hi = max(0, j - 1), min(len(shift), j + 2)
        if shift[j] >= thr and shift[j] == shift[lo:hi].max():
            t = float(st[i])
            m = bisect_left(sent_starts, t - SNAP_SEC)
            near = [s for s in sent_starts[m:m + 8] if abs(s - t) <= SNAP_SEC]
            if sents and not near:
                continue
            peaks.append([min(near, key=lambda s: abs(s - t)) if near else t, float(shift[j])])
    t_begin, t_end = float(st[0]), float(en[-1])
    peaks = [p for p in sorted(peaks) if t_begin < p[0] < t_end]
    while True:
        cuts = [t_begin] + [p[0] for p in peaks] + [t_end]
        short = [i for i in range(len(peaks)) if min(cuts[i + 1] - cuts[i], cuts[i + 2] - cuts[i + 1]) < min_turn_sec]
        if not short:
            break
        del peaks[min(short, key=lambda i: (peaks[i][1], i))]
    cuts = [t_begin] + [p[0] for p in peaks] + [t_end]
    scores = [0.0] + [p[1] for p in peaks]

    cents, labels = [], []
    for i in range(len(cuts) - 1):
        m = (st >= cuts[i]) & (st < cuts[i + 1])
        c = emb[m].mean(axis=0) if m.any() else emb[0]
        c = c / np.linalg.norm(c)
        sims = [float(c @ x[0] / np.linalg.norm(x[0])) for x in cents]
        best = int(np.argmax(sims)) if sims else -1
        sim_thr = float(np.mean(1.0 - shift)) - STD_K * float(shift.std())
        if best >= 0 and sims[best] >= sim_thr:
            cents[best][0] = cents[best][0] + c
            labels.append(best)
        else:
            cents.append([c])
            labels.append(len(cents) - 1)
    turns = []
    for i in range(len(cuts) - 1):
        s, e = cuts[i], cuts[i + 1]
        text = next((x[2] for x in sents if s <= x[0] < e), "")
        turns.append({"idx": i + 1, "speaker": f"SPK_{labels[i] + 1}", "start": round(s, 3), "end": round(e, 3),
                      "start_tc": tc(s), "end_tc": tc(e), "duration": round(e - s, 3),
                      "shift_score": round(scores[i], 4), "sample_text": text[:80],
                      "source": "audio_emb+sentence"})
    return {**base, "turn_count": len(turns), "turns": turns, "elapsed_ms": _ms(t0)}


OCR_CATEGORIES = ("수치·도표", "인물·직함", "속보·헤드라인", "일반 자막")
_BREAKING = re.compile(r"속보|단독|긴급|\[|^[\"'“‘]|헤드라인|특보")
_PERSON = re.compile(r"(?:[가-힣]{2,4}\s*)?(?:대통령|총리|장관|차관|의원|위원장|대표|대변인|청장|시장|지사|교수|기자|앵커|박사|의장|회장|사장|원장|국장|과장|후보|위원)")
_NUMBER = re.compile(r"\d[\d,.]*\s*(?:%|퍼센트|원|조|억|만|명|건|배|개|km|㎞|℃|도|위|년|월|일)|\d{3,}|\d+\s*%")
_NUM_TOKEN = re.compile(r"\d[\d,]*\d|\d")
_KO_TOKEN = re.compile(r"[가-힣]{3,}")
_SIGNIFICANT = re.compile(r"[가-힣A-Za-z0-9]")
FACT_WINDOW = 6.0
PEAK_BIN = 10.0
CHART_SCENES = ("도표·그래프", "문서·글자 화면")


def classify_ocr(text):
    if _BREAKING.search(text):
        return "속보·헤드라인"
    if _PERSON.search(text):
        return "인물·직함"
    if _NUMBER.search(text):
        return "수치·도표"
    return "일반 자막"


def _compact(s):
    return re.sub(r"[\s,]", "", s)


def analyze_cross_modal(con, video_id, max_facts=200, max_peaks=20):
    t0 = time.time()
    ocr = con.execute("SELECT start, end, text FROM segment WHERE video_id=? AND track='ocr' ORDER BY start",
                      (video_id,)).fetchall()
    speech = con.execute("SELECT start, end, text FROM segment WHERE video_id=? AND track IN ('sub','asr') ORDER BY start",
                         (video_id,)).fetchall()
    sp_starts = [r[0] for r in speech]
    max_len = max([r[1] - r[0] for r in speech], default=0.0)

    def speech_near(s, e):
        lo = bisect_left(sp_starts, s - FACT_WINDOW - max_len)
        hi = bisect_right(sp_starts, e + FACT_WINDOW)
        return [r for r in speech[lo:hi] if r[1] > s - FACT_WINDOW and r[0] < e + FACT_WINDOW]

    cats, categorized, facts, seen = Counter({c: 0 for c in OCR_CATEGORIES}), [], [], set()
    for s, e, text in ocr:
        t = text.strip()
        if len(_SIGNIFICANT.findall(t)) < 3:
            continue
        cat = classify_ocr(t)
        cats[cat] += 1
        categorized.append({"start": round(s, 3), "end": round(e, 3), "start_tc": tc(s), "end_tc": tc(e),
                            "category": cat, "text": t, "source": "segment(track=ocr)", "method": "regex-category"})
        if cat == "일반 자막":
            continue
        tokens = [n.replace(",", "") for n in _NUM_TOKEN.findall(t) if len(n.replace(",", "")) >= 2] + _KO_TOKEN.findall(t)
        if not tokens or (t, round(s)) in seen:
            continue
        near = speech_near(s, e)
        blob = _compact(" ".join(r[2] for r in near))
        if any(tok in blob for tok in tokens):
            continue
        seen.add((t, round(s)))
        facts.append({"start": round(s, 3), "end": round(e, 3), "start_tc": tc(s), "end_tc": tc(e), "category": cat,
                      "ocr_text": t, "speech_excerpt": " ".join(r[2] for r in near)[:120],
                      "source": "segment(ocr) vs segment(sub/asr) ±6s", "method": "token-absence"})
    facts = facts[:max_facts]

    dur = _duration(con, video_id)
    ents = [r[0] for r in con.execute("SELECT start FROM entity_tag WHERE video_id=?", (video_id,))]
    scn = con.execute("SELECT pts, label FROM scene_tag WHERE video_id=?", (video_id,)).fetchall()
    sev = con.execute("SELECT start, end, label FROM sound_event WHERE video_id=? AND label NOT IN ('말소리','정적(무음)')",
                      (video_id,)).fetchall()
    ocr_sig = [r for r in categorized if r["category"] != "일반 자막"]
    bins = []
    for b in range(int(dur // PEAK_BIN) + 1):
        lo, hi = b * PEAK_BIN, (b + 1) * PEAK_BIN
        sp = [r for r in speech if lo <= r[0] < hi]
        n_ent = sum(1 for t in ents if lo <= t < hi)
        oc = [r for r in ocr_sig if lo <= r["start"] < hi]
        sc = [l for t, l in scn if lo <= t < hi and l in CHART_SCENES]
        so = [l for s, e, l in sev if s < hi and e > lo]
        signals = []
        if sp:
            signals.append("speech")
        if n_ent >= 2:
            signals.append("entities")
        if oc or sc:
            signals.append("ocr/chart")
        if any(t for t, l in scn if lo <= t < hi):
            signals.append("scene_tag")
        if so:
            signals.append("sound_event")
        if len(signals) >= 3 and sp and (oc or sc or n_ent >= 2):
            head = max(sp, key=lambda r: len(r[2]))[2] if sp else oc[0]["text"]
            bins.append({"start": lo, "end": hi, "signals": signals, "score": len(signals) + min(n_ent, 6) * 0.1 + len(oc) * 0.1,
                         "headline": head[:80]})
    merged = []
    for b in bins:
        if merged and b["start"] <= merged[-1]["end"] + 1e-9:
            m = merged[-1]
            m["end"] = b["end"]
            m["signals"] = sorted(set(m["signals"]) | set(b["signals"]))
            if b["score"] > m["score"]:
                m["score"], m["headline"] = b["score"], b["headline"]
        else:
            merged.append(dict(b))
    top = sorted(merged, key=lambda m: (-m["score"], m["start"]))[:max_peaks]
    peaks = [{"start": round(m["start"], 3), "end": round(m["end"], 3), "start_tc": tc(m["start"]), "end_tc": tc(m["end"]),
              "score": round(m["score"], 3), "signals": m["signals"], "headline": m["headline"],
              "source": "sentence/segment+entity_tag+ocr+scene_tag+sound_event", "method": f"{PEAK_BIN:.0f}s-bin modality convergence (>=3)"}
             for m in sorted(top, key=lambda m: m["start"])]
    return {"video_id": video_id, "ocr_categories": dict(cats), "ocr_categorized": categorized,
            "ocr_only_facts": facts, "highlight_peaks": peaks, "elapsed_ms": _ms(t0)}
