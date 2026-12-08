"""고도화 하이브리드 검색 엔진:
1) 질의 정리·정규화·별칭 확장·의도/시간/감각/제외 파싱
2) 7개 개체 축(인물·직업·노인/연령·물체·시기·이벤트·장소) 전용 벡터 + 역색인 검색
3) 형태소·trigram FTS + 문장창 의미 벡터 결합
4) 제외·필터 선행 적용(Selection Pushdown) → 구간 병합 → 온전한 한 문장 출력 + 근거·개체·사용주의 표시
"""
import math
import re
import time
import zlib

import numpy as np

from common import FACET_META, FACET_ORDER, HEADLINE_MIN_CHARS
import entities
import index

STOP = {
    "장면", "부분", "나오", "나온", "나오는", "데", "곳", "것", "거", "영상", "찾", "찾아", "찾아줘",
    "보여주", "보여줘", "보이", "말하", "말한", "하", "때", "관련", "내용", "얘기", "이야기", "언급",
    "있", "되", "좀", "그", "이", "저", "수", "다", "전부", "모두", "목록", "대해", "대한", "위해",
    "크", "크게", "많이", "매우", "아주", "정말", "가장",
    # 검색 대상이 아니라 찾는 단위·위치를 가리키는 지시어(원문에 거의 없어 적용 범위만 깎음)
    "발언", "화면", "슬라이드", "자막", "하단", "구간", "함께", "이나", "대목", "컷", "뜬", "순간", "글자", "설명",
    "없이", "길게", "이어지",
}
# 화면 글자(OCR) 요청 표현: '화면에 ~ 글자 뜬/나온'처럼 사이에 내용어가 끼어도 인정
SCREEN_TEXT = re.compile(
    r"화면\s*글자|화면\s*자막|하단\s*자막|자막에\s*뜬|화면에\s*뜬|OCR|화면에\s*[^,.?!]*?(?:글자|자막)\s*(?:이|가)?\s*(?:뜬|떠|나온|나오는)", re.I)
DIGIT_KO = str.maketrans("0123456789", "영일이삼사오육칠팔구")
USAGE_CAUTION_TERMS = ("자료화면", "화면 제공", "화면제공", "사진 제공", "영상 제공", "제공:", "출처:")

GAP = 4.0
MAX_LEN = 60.0
PAD = 2.0
DENSE_TOP = 40
DENSE_GAP_LO, DENSE_GAP_SPAN = 0.045, 0.04
FACET_SIM_MIN = 0.88
FACET_GAP_MIN = 0.028

_vec_cache = {"n": -1, "db_id": None}
_facet_cache = {"n": -1, "db_id": None}
_vocab_cache = {"n": -1, "db_id": None, "jamo": {}}


def _jamo(word):
    out = []
    for ch in word.translate(DIGIT_KO):
        c = ord(ch) - 0xAC00
        if 0 <= c < 11172:
            out += [c // 588, 19 + (c % 588) // 28] + ([40 + c % 28] if c % 28 else [])
        else:
            out.append(ch)
    return out


def _vowel_or_final(x):
    return isinstance(x, int) and x >= 19


def _within_edit(a, b, k):
    """자모열이 같거나(k=0), 모음·받침 자모 1개만 다른(k=1) 경우. 초성이 다르면 다른 낱말이지 ASR 오인식이 아니다."""
    if a == b:
        return True
    if k == 0 or abs(len(a) - len(b)) > 1:
        return False
    i = next((n for n in range(min(len(a), len(b))) if a[n] != b[n]), min(len(a), len(b)))
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:] and _vowel_or_final(a[i]) and _vowel_or_final(b[i])
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return short[i:] == long_[i + 1:] and _vowel_or_final(long_[i])


def _vocab(con):
    n = con.execute("SELECT COUNT(*) FROM segment").fetchone()[0]
    if _vocab_cache["n"] != n or _vocab_cache["db_id"] != _db_id(con):
        words = set()
        for (m,) in con.execute("SELECT morph FROM segment"):
            words.update(w for w in (m or "").split() if len(w) >= 2)
        _vocab_cache.update(n=n, db_id=_db_id(con), jamo={w: _jamo(w) for w in words})
    return _vocab_cache["jamo"]


def sound_alike(con, tok, limit=5):
    """색인에 없는 질의어의 ASR 오인식 후보: 숫자를 한글 읽기로 바꿔 같은 소리(2음절)이거나 모음·받침 자모 1개 차이(3음절 이상)인 색인 어휘.
    제외: 숫자가 든 쪽은 읽기가 정확히 같을 때만(오천만→5천만 허용, →2천만 제외), 조사·어미가 붙은 어절(한국인→한국은)."""
    q = _jamo(tok)
    if len(q) < 4:
        return []
    has_digit = any(c.isdigit() for c in tok)
    out = []
    for w, j in _vocab(con).items():
        k = 1 if len(tok) >= 3 and not has_digit and not any(c.isdigit() for c in w) else 0
        if w != tok and _within_edit(q, j, k):
            out.append(w)
    out = sorted(w for w in out if not _ends_with_particle(w))
    return out[:limit]


def _ends_with_particle(word):
    last = index.kiwi().tokenize(word)[-1]
    return last.tag.startswith(("J", "E"))


def is_repetition_hallucination(text):
    """Whisper가 무음·음악 구간에 같은 말을 되풀이해 적는 환각: 압축비 2.4 초과(Whisper 기본 기준) 또는 6단어 이상 중 고유 단어 30% 이하."""
    words = text.split()
    raw = text.encode()
    return (len(words) >= 6 and len(set(words)) / len(words) <= 0.3) or (
        len(raw) >= 60 and len(raw) / len(zlib.compress(raw)) > 2.4)


def invalidate_caches():
    _vec_cache.update(n=-1, db_id=None)
    _facet_cache.update(n=-1, db_id=None)


def _db_id(con):
    return id(con)


def _fts_quote(t):
    return '"' + t.replace('"', "") + '"'


def _vectors(con):
    n = con.execute("SELECT COUNT(*) FROM seg_vec").fetchone()[0]
    if _vec_cache["n"] != n or _vec_cache["db_id"] != _db_id(con):
        rows = con.execute("SELECT seg_id, vec FROM seg_vec").fetchall()
        _vec_cache.update(
            n=n,
            db_id=_db_id(con),
            ids=np.array([r[0] for r in rows], dtype=np.int64) if rows else np.array([], dtype=np.int64),
            mat=np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows else None,
        )
    return _vec_cache["ids"], _vec_cache["mat"]


def _facet_vectors(con):
    n = con.execute("SELECT COUNT(*) FROM facet_vec").fetchone()[0]
    if _facet_cache["n"] != n or _facet_cache["db_id"] != _db_id(con):
        rows = con.execute("SELECT facet, canonical, vec FROM facet_vec").fetchall()
        by_facet = {}
        for r in rows:
            by_facet.setdefault(r["facet"], []).append((r["canonical"], np.frombuffer(r["vec"], dtype=np.float32)))
        packed = {}
        for f, items in by_facet.items():
            packed[f] = ([c for c, _ in items], np.vstack([v for _, v in items]))
        _facet_cache.update(n=n, db_id=_db_id(con), data=packed)
    return _facet_cache["data"]


def _parse_time_range(q):
    """'앞부분 30분', '10분~20분', '00:10~00:30' 같은 시간 범위 표현 파싱."""
    within = None
    cleaned = q

    m = re.search(r"앞부분\s*(\d+)\s*분", cleaned)
    if m:
        within = [0.0, int(m.group(1)) * 60.0]
        cleaned = cleaned[:m.start()] + " " + cleaned[m.end():]

    m = re.search(r"(\d+)\s*분\s*[~\-]\s*(\d+)\s*분", cleaned)
    if m and not within:
        a, b = int(m.group(1)) * 60.0, int(m.group(2)) * 60.0
        if b > a:
            within = [a, b]
            cleaned = cleaned[:m.start()] + " " + cleaned[m.end():]

    m = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?\s*[~\-]\s*(\d{1,2}):(\d{2})(?::(\d{2}))?", cleaned)
    if m and not within:
        def _to_sec(h1, m1, s1):
            return (int(h1) * 3600 + int(m1) * 60 + int(s1)) if s1 is not None else (int(h1) * 60 + int(m1))
        a = _to_sec(m.group(1), m.group(2), m.group(3))
        b = _to_sec(m.group(4), m.group(5), m.group(6))
        if b > a:
            within = [float(a), float(b)]
            cleaned = cleaned[:m.start()] + " " + cleaned[m.end():]

    return cleaned, within


def parse_query(q):
    excl = re.findall(r"(\S+?)(?:은|는|이|가)?\s*(?:말고|빼고|제외)", q) + re.findall(r"(?:^|\s)-(\S+)", q)
    q2 = re.sub(r"\S+\s*(?:말고|빼고|제외)\w*|(?:^|\s)-\S+", " ", q)
    q2, within = _parse_time_range(q2)
    q2 = re.sub(r'["*():^]', " ", q2).strip()
    return q2, [e for e in excl if e], within


def query_tokens(q):
    toks, words = index.morph_tokens(q)
    out = []
    # 불용어 형태소에 조사가 붙은 어절('슬라이드와'·'발언이')도 같은 지시어이므로 함께 버린다
    stopped = [t for t in toks if t in STOP and len(t) >= 2]
    for t in toks + [w for w in words if len(w) >= 2]:
        if t in STOP or (len(t) < 2 and not re.match(r"[a-z0-9]", t)):
            continue
        if any(t != s and t.startswith(s) for s in stopped):
            continue
        if any(t != o and t.startswith(o) for o in out):
            continue
        out = [o for o in out if not o.startswith(t) or o == t]
        if t not in out:
            out.append(t)
    return out


def _expand_aliases(con, q, toks):
    """alias 테이블로 구어·오타·의역 표현을 표준어·축으로 확장."""
    rows = con.execute("SELECT term, canonical, facet FROM alias").fetchall()
    expanded = {}   # canonical -> {"weight": float, "via": term, "facet": facet}
    facet_hints = {}
    q_low = q.lower()
    q_compact = q_low.replace(" ", "")

    for r in rows:
        term, canon, facet = r["term"], r["canonical"], r["facet"]
        t_low = term.lower()
        t_compact = t_low.replace(" ", "")
        hit = (
            t_low in q_low
            or (len(t_compact) >= 2 and t_compact in q_compact)
            or any(t == t_low for t in toks)
        )
        if hit:
            if canon.lower() not in [x.lower() for x in toks]:
                expanded[canon] = {"weight": 0.82, "via": term, "facet": facet}
            if facet in FACET_META:
                facet_hints.setdefault(facet, [])
                if canon not in facet_hints[facet]:
                    facet_hints[facet].append(canon)
    return expanded, facet_hints


def analyze_query(con, query, facet_filters=None, tracks=None, within_min=None, list_all=False, use_dense=True):
    """질문 분류·정규화·별칭 확장·7개 개체 축 분해 및 축별 전용 벡터 매칭."""
    clean_q, excl, parsed_within = parse_query(query)
    within_sec = parsed_within
    if within_min and (within_min[0] is not None or within_min[1] is not None):
        lo = float(within_min[0] or 0) * 60.0
        hi = float(within_min[1]) * 60.0 if within_min[1] is not None else 1e9
        if hi > lo:
            within_sec = [lo, hi]

    # 감각 채널 추정(Axis A)
    sense = "any"
    inferred_tracks = list(tracks) if tracks else None
    if not inferred_tracks:
        if SCREEN_TEXT.search(query):
            sense = "screen_text"
            inferred_tracks = ["ocr"]
            # '하단 자막에 뜬' 같은 채널 지시어는 찾을 단어가 아니므로 토큰화 전에 제거
            clean_q = re.sub(
                r"(?:하단\s*|화면\s*)?(?:글자|자막)(?:에서|에|으로|로)?\s*(?:뜬|나온|나오는|표시된|쓰인)?|화면에\s*(?:뜬|나온|나오는)|OCR",
                " ", clean_q, flags=re.I,
            ).strip() or clean_q
        elif re.search(r"말한|발언|언급한|얘기한", query):
            sense = "speech"

    # 전부 보기(B9)
    want_all = list_all or bool(re.search(r"다\s*보여줘|전부|모두\s*찾|전체\s*목록", query))

    # 순서(B4) / 동시(B3)
    temporal = None
    seq_m = re.search(r"(.+?)(?:다음에?|끝나고|후에?)\s+(.+)", clean_q)
    co_m = re.search(r"(.+?)(?:할\s*때|하면서|나올\s*때)\s+(.+)", clean_q)
    if seq_m:
        temporal = {"relation": "a_then_b", "part_a": seq_m.group(1).strip(), "part_b": seq_m.group(2).strip()}
    elif co_m:
        temporal = {"relation": "overlap", "part_a": co_m.group(1).strip(), "part_b": co_m.group(2).strip()}

    toks = query_tokens(clean_q)
    expanded, alias_facets = _expand_aliases(con, clean_q, toks)

    # 7개 축 개체 자동 추출 + 별칭 축 힌트 + UI 명시 필터 병합
    query_facets = {}
    for facet, _surf, canon, _conf in entities.extract_facets_from_text(clean_q):
        query_facets.setdefault(facet, [])
        if canon not in query_facets[facet]:
            query_facets[facet].append(canon)
    for facet, vals in alias_facets.items():
        query_facets.setdefault(facet, [])
        for v in vals:
            if v not in query_facets[facet]:
                query_facets[facet].append(v)

    explicit_facets = {}
    if facet_filters:
        for f, vals in facet_filters.items():
            if f not in FACET_META or not vals:
                continue
            vlist = [vals] if isinstance(vals, str) else [v for v in vals if v]
            if vlist:
                explicit_facets[f] = vlist
                query_facets.setdefault(f, [])
                for v in vlist:
                    if v not in query_facets[f]:
                        query_facets[f].append(v)

    # 각 개체 축별로 전용 벡터(facet_vec)에서 최적 후보 매칭(축 간 오염 제로)
    matched_facets = {}  # facet -> [{"canonical": c, "sim": float, "mode": "exact"|"facet_vec", "query_val": v}]
    fvecs = _facet_vectors(con)
    emb = index.embedder() if (use_dense and query_facets and fvecs) else None

    for facet, vals in query_facets.items():
        canon_list, mat = fvecs.get(facet, ([], None))
        canon_set = set(canon_list)
        hits = {}
        for v in vals:
            if v in canon_set:
                hits[v] = {"canonical": v, "sim": 1.0, "mode": "exact", "query_val": v}
            elif emb is not None and mat is not None and len(canon_list) > 0:
                label = FACET_META[facet]["label"]
                qv = emb.encode([f"query: [{label}] {v}"], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
                sims = mat @ qv
                med = float(np.median(sims))
                for idx in np.argsort(-sims)[:2]:
                    sim = float(sims[idx])
                    if sim >= FACET_SIM_MIN and (sim - med) >= FACET_GAP_MIN:
                        c = canon_list[idx]
                        if c not in hits or sim > hits[c]["sim"]:
                            hits[c] = {"canonical": c, "sim": round(sim, 3), "mode": "facet_vec", "query_val": v}
        if hits:
            matched_facets[facet] = sorted(hits.values(), key=lambda x: -x["sim"])

    # 의도(Axis B) 분류
    if excl:
        intent = "exclude"
    elif temporal and temporal["relation"] == "a_then_b":
        intent = "sequence"
    elif temporal and temporal["relation"] == "overlap":
        intent = "co_occur"
    elif within_sec:
        intent = "range"
    elif want_all:
        intent = "list_all"
    elif explicit_facets:
        intent = "facet_filter"
    elif expanded:
        intent = "paraphrase"
    elif query_facets:
        intent = "entity"
    else:
        intent = "general"

    return {
        "raw_query": query,
        "clean_query": clean_q,
        "intent": intent,
        "sense": sense,
        "tracks": inferred_tracks,
        "tokens": toks,
        "expanded": expanded,
        "exclude": excl,
        "temporal": temporal,
        "within_sec": within_sec,
        "list_all": want_all,
        "query_facets": query_facets,
        "explicit_facets": explicit_facets,
        "matched_facets": matched_facets,
    }


def _matches(tok, seg):
    t = tok.lower()
    return any(m.startswith(t) for m in (seg["morph"] or "").split()) or t in seg["text"].replace(" ", "").lower()


def _load_fixed_texts(con):
    """feedback 테이블의 fix_text 수정 내역을 최신 순으로 조회(원본 불변 유지)."""
    fixed_sent = {}
    for r in con.execute("SELECT sent_id, new_text FROM feedback WHERE action='fix_text' AND sent_id IS NOT NULL AND new_text IS NOT NULL ORDER BY fb_id"):
        fixed_sent[r["sent_id"]] = r["new_text"]
    return fixed_sent


def _attach_sentences_and_entities(con, results, toks, expanded_terms, fixed_sent, screen_text=False):
    """각 결과 구간에 온전한 문장(headline_sentence, sentences), 7개 축 개체, ±30초 문맥 문장, 사용 주의를 부착.
    대표 문장은 검색어가 하나라도 맞는 말·자막 문장을 화면 글자(OCR) 조각보다 우선한다(화면 글자 질의는 반대)."""
    meta = {r["video_id"]: dict(r) for r in con.execute("SELECT video_id, title, url, path, duration, license FROM media")}
    all_match_terms = list(dict.fromkeys(toks + expanded_terms))

    for i, r in enumerate(results, 1):
        r["rank"] = i
        m = meta.get(r["video_id"], {})
        r.update({k: m.get(k) for k in ("title", "url", "path", "license")})

        # 1. 클러스터 내 세그먼트 → 복원된 온전한 문장(sentence) 매핑
        seg_ids = r.pop("_seg_ids", [])
        sents = []
        if seg_ids:
            marks = ",".join("?" * len(seg_ids))
            rows = con.execute(
                f"SELECT DISTINCT s.sent_id, s.track, s.start, s.end, s.text "
                f"FROM seg_sent_map m JOIN sentence s ON s.sent_id=m.sent_id "
                f"WHERE m.seg_id IN ({marks}) ORDER BY s.start",
                seg_ids,
            ).fetchall()
            for x in rows:
                d = dict(x)
                if d["sent_id"] in fixed_sent:
                    d["text"] = fixed_sent[d["sent_id"]]
                    d["fixed"] = True
                sents.append(d)

        # 폴백: 혹시 sentence 테이블이 비어 있는 경우 원문 근거로 구성
        if not sents and r.get("evidence"):
            sents = [
                {"sent_id": None, "track": e["track"], "start": e["start"], "end": e["end"], "text": e["text"]}
                for e in r["evidence"]
            ]

        # 검색어·확장어가 가장 많이 포함된 온전한 한 문장을 대표 문장(headline_sentence)으로 선택
        def _sent_rel(s):
            t_comp = s["text"].replace(" ", "").lower()
            hits = sum(1 for tok in all_match_terms if tok.lower().replace(" ", "") in t_comp)
            preferred = (s["track"] == "ocr") == screen_text
            return (hits > 0, preferred, hits, len(s["text"]) >= HEADLINE_MIN_CHARS,
                    -abs(((s["start"] + s["end"]) / 2) - ((r["start"] + r["end"]) / 2)))

        best_sent = max(sents, key=_sent_rel) if sents else None
        if best_sent:
            r["headline_sentence"] = best_sent["text"]
            r["headline_sent_id"] = best_sent["sent_id"]
            r["headline_start"] = best_sent["start"]
            r["headline_end"] = best_sent["end"]
            # 구간의 시작/끝이 온전한 문장 경계보다 잘려 있다면 문장 경계로 살짝 확장(≤1.5초 스냅)
            if 0 < r["start"] - best_sent["start"] <= 3.0:
                r["start"] = best_sent["start"]
            if 0 < best_sent["end"] - r["end"] <= 3.0:
                r["end"] = best_sent["end"]
            r["env_start"] = max(0.0, r["start"] - PAD)
            r["env_end"] = r["end"] + PAD
        else:
            r["headline_sentence"] = ""
            r["headline_sent_id"] = None
            r["headline_start"] = r["start"]
            r["headline_end"] = r["end"]

        r["sentences"] = sorted(sents, key=_sent_rel, reverse=True)[:6]

        # 2. 7개 축 개체 태그 집계
        ent_rows = con.execute(
            "SELECT DISTINCT facet, canonical, surface FROM entity_tag "
            "WHERE video_id=? AND end > ? AND start < ? ORDER BY facet, canonical",
            (r["video_id"], r["start"], r["end"]),
        ).fetchall()
        ent_by_facet = {}
        for er in ent_rows:
            ent_by_facet.setdefault(er["facet"], [])
            if er["canonical"] not in ent_by_facet[er["facet"]]:
                ent_by_facet[er["facet"]].append(er["canonical"])
        r["entities"] = ent_by_facet

        # 3. 앞뒤 ±30초 온전한 문장 문맥
        ctx_sents = []
        for cx in con.execute(
            "SELECT sent_id, track, start, end, text FROM sentence "
            "WHERE video_id=? AND track IN ('sub','asr') AND end > ? AND start < ? ORDER BY start",
            (r["video_id"], r["start"] - 30, r["end"] + 30),
        ):
            d = dict(cx)
            if d["sent_id"] in fixed_sent:
                d["text"] = fixed_sent[d["sent_id"]]
            ctx_sents.append(d)
        r["context_sentences"] = ctx_sents
        # 기존 export.srt 호환용 context 필드 유지
        r["context"] = [
            dict(x)
            for x in con.execute(
                "SELECT track, start, end, text FROM segment WHERE video_id=? AND track IN ('sub','asr') "
                "AND end > ? AND start < ? ORDER BY start",
                (r["video_id"], r["start"] - 15, r["end"] + 15),
            )
        ]

        # 4. 사용 가능성 주의(자료화면/타사 출처 문구)
        blob = " ".join(s["text"] for s in sents) + " " + " ".join(s["text"] for s in ctx_sents)
        r["usage_warnings"] = [w for w in USAGE_CAUTION_TERMS if w in blob]

        r["needs_review"] = (r["coverage"] < 0.999 and r.get("facet_score", 0.0) < 0.999)


def search(
    con,
    query,
    top_k=5,
    video_ids=None,
    use_dense=True,
    facet_filters=None,
    tracks=None,
    within_min=None,
    list_all=False,
):
    t0 = time.time()
    plan = analyze_query(
        con,
        query,
        facet_filters=facet_filters,
        tracks=tracks,
        within_min=within_min,
        list_all=list_all,
        use_dense=use_dense,
    )
    q = plan["clean_query"]
    toks = plan["tokens"]
    expanded = plan["expanded"]
    excl = plan["exclude"]
    matched_facets = plan["matched_facets"]
    explicit_facets = plan["explicit_facets"]

    n_all = con.execute("SELECT COUNT(*) FROM segment").fetchone()[0] or 1
    idf, cand = {}, {}
    token_df = {}

    # 1. 원문 토큰 FTS 검색(2글자 포함)
    for t in toks:
        ids = [r[0] for r in con.execute("SELECT rowid FROM fts WHERE fts MATCH ?", (_fts_quote(t) + "*",))]
        if len(t) >= 3:
            ids += [r[0] for r in con.execute("SELECT rowid FROM fts_tri WHERE fts_tri MATCH ?", (_fts_quote(t),))]
        ids = set(ids)
        token_df[t] = len(ids)
        idf[t] = math.log((n_all + 1) / (len(ids) + 0.5)) + 1.0
        for sid in ids:
            cand.setdefault(sid, 0.0)
        if not ids:
            for w in sound_alike(con, t):
                expanded.setdefault(w, {"weight": 0.8, "via": t, "facet": "sound_alike"})

    # 2. 별칭·의역 확장어 FTS 검색
    exp_ids_by_canon = {}
    sibling_terms = {}
    for r in con.execute("SELECT term, canonical FROM alias"):
        if len(r["term"]) >= 2 and " " not in r["term"]:
            sibling_terms.setdefault(r["canonical"], []).append(r["term"])
    for canon, info in expanded.items():
        # 표준어의 다른 별칭('고령자'→노인→'어르신')으로 적힌 원문도 같은 개념이므로 함께 찾는다
        c_toks = list(dict.fromkeys(t for w in [canon, *sibling_terms.get(canon, [])] for t in (query_tokens(w) or [w])))
        c_ids = set()
        for ct in c_toks:
            c_ids.update(r[0] for r in con.execute("SELECT rowid FROM fts WHERE fts MATCH ?", (_fts_quote(ct) + "*",)))
            if len(ct) >= 3:
                c_ids.update(r[0] for r in con.execute("SELECT rowid FROM fts_tri WHERE fts_tri MATCH ?", (_fts_quote(ct),)))
        exp_ids_by_canon[canon] = c_ids
        for sid in c_ids:
            cand.setdefault(sid, 0.0)

    # 3. 7개 축 전용 개체·축벡터 역색인 검색
    seg_facet_hits = {}  # seg_id -> {facet: best_sim}
    explicit_allowed_sids = None

    for facet, mlist in matched_facets.items():
        canon_sim = {m["canonical"]: m["sim"] for m in mlist}
        canon_mode = {m["canonical"]: m["mode"] for m in mlist}
        marks = ",".join("?" * len(canon_sim))
        rows = con.execute(
            f"SELECT m.seg_id, e.canonical FROM entity_tag e "
            f"JOIN seg_sent_map m ON m.sent_id = e.sent_id "
            f"WHERE e.facet=? AND e.canonical IN ({marks})",
            [facet, *canon_sim.keys()],
        ).fetchall()
        f_sids = set()
        for r in rows:
            sid = r["seg_id"]
            canon = r["canonical"]
            sim = canon_sim[canon]
            f_sids.add(sid)
            # 명시 필터·의역(축벡터)·원문 토큰에 없는 표준어일 때만 후보를 확장해 구간 번짐을 방지
            already_lexical = any(t in canon.lower() or canon.lower() in t for t in toks)
            if facet in explicit_facets or canon_mode[canon] == "facet_vec" or not already_lexical or not toks:
                cand.setdefault(sid, 0.0)
            prev = seg_facet_hits.setdefault(sid, {}).get(facet, 0.0)
            if sim > prev:
                seg_facet_hits[sid][facet] = sim
        if facet in explicit_facets:
            explicit_allowed_sids = f_sids if explicit_allowed_sids is None else (explicit_allowed_sids & f_sids)

    # 사용자가 명시적으로 축 필터를 걸었는데 매칭된 세그먼트가 0개면 즉시 부재 반환
    if explicit_facets and not explicit_allowed_sids:
        return {
            "query": query,
            "plan": plan,
            "tokens": toks,
            "exclude": excl,
            "status": "no_match",
            "dense_conf": 0.0,
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "results": [],
        }

    # 4. 문장창 의미 벡터 검색
    dense_rank, dense_conf = {}, 0.0
    if use_dense and q:
        ids, mat = _vectors(con)
        if mat is not None and len(ids) > 0:
            # 별칭 확장어를 뒤에 보강해 의역 질의도 의미 벡터가 정확히 잡도록 한다
            dense_q = q + (" " + " ".join(expanded.keys()) if expanded else "")
            qv = index.embedder().encode(["query: " + dense_q], normalize_embeddings=True, convert_to_numpy=True)[0]
            sims = mat @ qv.astype(np.float32)
            dense_conf = float(np.clip((sims.max() - np.median(sims) - DENSE_GAP_LO) / DENSE_GAP_SPAN, 0, 1))
            for r, i in enumerate(np.argsort(-sims)[:DENSE_TOP]):
                sid = int(ids[i])
                dense_rank[sid] = (r, float(sims[i]))
                cand.setdefault(sid, 0.0)

    if not cand:
        return {
            "query": query,
            "plan": plan,
            "tokens": toks,
            "exclude": excl,
            "status": "no_match",
            "dense_conf": round(dense_conf, 2),
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "results": [],
        }

    marks = ",".join("?" * len(cand))
    segs = [
        dict(r)
        for r in con.execute(
            f"SELECT seg_id, video_id, track, start, end, text, morph FROM segment WHERE seg_id IN ({marks})",
            list(cand),
        )
    ]

    # 5. 선행 필터(Selection Pushdown — 병합 전 적용!)
    segs = [s for s in segs if not (s["track"] == "asr" and is_repetition_hallucination(s["text"]))]
    if video_ids:
        segs = [s for s in segs if s["video_id"] in video_ids]
    if plan["tracks"]:
        segs = [s for s in segs if s["track"] in plan["tracks"]]
    if plan["within_sec"]:
        lo, hi = plan["within_sec"]
        segs = [s for s in segs if s["end"] > lo and s["start"] < hi]
    if explicit_allowed_sids is not None:
        segs = [s for s in segs if s["seg_id"] in explicit_allowed_sids]

    if excl:
        bad = {}
        for e in excl:
            for r in con.execute("SELECT video_id, start, end FROM segment WHERE text LIKE ?", (f"%{e}%",)):
                bad.setdefault(r[0], []).append((r[1] - 5.0, r[2] + 5.0))
        segs = [s for s in segs if not any(a < s["end"] and s["start"] < b for a, b in bad.get(s["video_id"], []))]

    if not segs:
        return {
            "query": query,
            "plan": plan,
            "tokens": toks,
            "exclude": excl,
            "status": "no_match",
            "dense_conf": round(dense_conf, 2),
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "results": [],
        }

    # 6. 가까운 세그먼트 구간 병합(트랙 무관 교차 적중)
    by_vid = {}
    for s in segs:
        by_vid.setdefault(s["video_id"], []).append(s)

    clusters = []
    for vid, ss in by_vid.items():
        ss.sort(key=lambda s: s["start"])
        cur = [ss[0]]
        for s in ss[1:]:
            c_end = max(x["end"] for x in cur)
            if s["start"] - c_end <= GAP and max(c_end, s["end"]) - cur[0]["start"] <= MAX_LEN:
                cur.append(s)
            else:
                clusters.append(cur)
                cur = [s]
        clusters.append(cur)

    # 순서(a_then_b) 질의 토큰 준비
    seq_a_toks = query_tokens(plan["temporal"]["part_a"]) if plan["temporal"] and plan["temporal"]["relation"] == "a_then_b" else []
    seq_b_toks = query_tokens(plan["temporal"]["part_b"]) if plan["temporal"] and plan["temporal"]["relation"] == "a_then_b" else []

    total_idf = sum(idf.values()) or 1.0
    n_req_facets = len(plan["query_facets"])
    results = []

    for c in clusters:
        c_sids = {s["seg_id"] for s in c}
        hit = {t for t in toks if any(_matches(t, s) for s in c)}
        exp_hit = [canon for canon, cids in exp_ids_by_canon.items() if c_sids & cids]

        # 원문 토큰이 직접 안 맞았더라도, 그 토큰에서 파생된 별칭/표준어가 맞았으면 부분 가중(0.85) 부여
        cov_num = sum(idf[t] for t in hit)
        for canon in exp_hit:
            via = expanded[canon]["via"].lower()
            via_toks = [t for t in toks if t not in hit and (t in via or via in t)]
            if via_toks:
                cov_num += 0.85 * sum(idf[t] for t in via_toks)
            elif not toks:
                cov_num += 1.0
        coverage = min(1.0, cov_num / total_idf) if toks else (1.0 if (exp_hit or c_sids & set(seg_facet_hits)) else 0.0)

        dr = [dense_rank[s["seg_id"]] for s in c if s["seg_id"] in dense_rank]
        dense = (1.0 - min(r for r, _ in dr) / DENSE_TOP) * dense_conf if dr else 0.0

        # 7개 축 개체 일치 점수
        cluster_facets = {}
        for sid in c_sids:
            for f, sim in seg_facet_hits.get(sid, {}).items():
                if sim > cluster_facets.get(f, 0.0):
                    cluster_facets[f] = sim
        facet_score = (sum(cluster_facets.values()) / n_req_facets) if n_req_facets > 0 else 0.0

        if coverage == 0 and dense < 0.48 and facet_score < 0.5:
            continue

        tracks_set = {s["track"] for s in c}
        multi = 1.0 if len(tracks_set & {"sub", "asr"}) and "ocr" in tracks_set else 0.0
        density = min(sum(1 for s in c if any(_matches(t, s) for t in toks) or s["seg_id"] in seg_facet_hits), 5) / 5.0

        seq_bonus = 0.0
        if seq_a_toks and seq_b_toks:
            a_times = [s["start"] for s in c if any(_matches(t, s) for t in seq_a_toks)]
            b_times = [s["start"] for s in c if any(_matches(t, s) for t in seq_b_toks)]
            if a_times and b_times and min(a_times) <= max(b_times):
                seq_bonus = 0.08

        if n_req_facets > 0:
            score = 0.45 * coverage + 0.23 * dense + 0.24 * facet_score + 0.05 * multi + 0.03 * density + seq_bonus
        else:
            score = 0.62 * coverage + 0.30 * dense + 0.05 * multi + 0.03 * density + seq_bonus
        score = min(1.0, score)

        core_s, core_e = min(s["start"] for s in c), max(s["end"] for s in c)
        results.append({
            "video_id": c[0]["video_id"],
            "start": core_s,
            "end": core_e,
            "env_start": max(0.0, core_s - PAD),
            "env_end": core_e + PAD,
            "score": round(score, 4),
            "coverage": round(coverage, 3),
            "dense": round(dense, 3),
            "facet_score": round(facet_score, 3),
            "matched_facets": sorted(cluster_facets.keys()),
            "matched": sorted(hit | set(exp_hit)),
            "missing": [t for t in toks if t not in hit and not any(t in expanded[c_]["via"].lower() for c_ in exp_hit)],
            "channels": sorted(tracks_set),
            "evidence": [
                {"track": s["track"], "start": s["start"], "end": s["end"], "text": s["text"]}
                for s in sorted(c, key=lambda s: -sum(_matches(t, s) for t in toks))
            ][:8],
            "_seg_ids": [s["seg_id"] for s in c],
        })

    if plan["list_all"]:
        results.sort(key=lambda r: (r["video_id"], r["start"]))
        results = results[: max(top_k, 50)]
    else:
        results.sort(key=lambda r: -r["score"])
        results = results[:top_k]

    fixed_sent = _load_fixed_texts(con)
    _attach_sentences_and_entities(con, results, toks, list(expanded.keys()), fixed_sent,
                                   screen_text=plan.get("tracks") == ["ocr"])

    # 최종 상태 판정(부재 질문 거짓 적중 억제 강화)
    best = results[0] if results else None
    zero_df_tokens = [t for t in toks if token_df.get(t, 0) == 0 and not any(t in expanded[c_]["via"].lower() for c_ in expanded)]
    # ASR 오인식(예: 소방관→수방관)으로 개체 태그가 빠진 축은, 1위 결과가 그 단어의 발음 유사어로 맞았으면 충족으로 본다
    alike_via = {expanded[w]["via"] for w in (best["matched"] if best else [])
                 if expanded.get(w, {}).get("facet") == "sound_alike"}
    unmatched_req_facets = [f for f in plan["query_facets"]
                            if f not in matched_facets and not set(plan["query_facets"][f]) <= alike_via]
    has_missing_rare = len(toks) >= 2 and len(zero_df_tokens) > 0 and best is not None and best["coverage"] < 0.55 and best["facet_score"] < 0.7

    if not best:
        status = "no_match"
    elif unmatched_req_facets and best["coverage"] < 0.95:
        status = "no_match"
    elif (best["coverage"] < 0.5 and dense_conf < 0.3 and best["facet_score"] < 0.5) or (has_missing_rare and best["dense"] < 0.75):
        status = "no_match"
    elif best["coverage"] >= 0.999 or (explicit_facets and best["facet_score"] >= 0.999 and not toks):
        status = "ok"
    elif best["coverage"] >= 0.8 and best["facet_score"] >= 0.8:
        status = "ok"
    else:
        status = "needs_review"

    return {
        "query": query,
        "plan": plan,
        "tokens": toks,
        "exclude": excl,
        "status": status,
        "dense_conf": round(dense_conf, 2),
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "results": results,
    }


def search_similar(con, video_id, start, end, top_k=5):
    """'이것과 비슷한 장면' 재검색: 해당 구간의 평균 의미 벡터 + 7개 축 개체 겹침 기반."""
    t0 = time.time()
    sids = [
        r[0]
        for r in con.execute(
            "SELECT seg_id FROM segment WHERE video_id=? AND end > ? AND start < ?",
            (video_id, start, end),
        )
    ]
    ids, mat = _vectors(con)
    if not sids or mat is None or len(ids) == 0:
        return {"query": f"유사 장면({video_id})", "status": "no_match", "results": [], "elapsed_ms": 0.0}

    id_to_idx = {int(sid): i for i, sid in enumerate(ids)}
    src_vecs = [mat[id_to_idx[s]] for s in sids if s in id_to_idx]
    if not src_vecs:
        return {"query": f"유사 장면({video_id})", "status": "no_match", "results": [], "elapsed_ms": 0.0}

    qv = np.mean(src_vecs, axis=0)
    norm = np.linalg.norm(qv)
    if norm > 0:
        qv = qv / norm
    sims = mat @ qv.astype(np.float32)

    # 원본 구간의 개체 집합
    src_ents = {
        (r["facet"], r["canonical"])
        for r in con.execute(
            "SELECT DISTINCT facet, canonical FROM entity_tag WHERE video_id=? AND end > ? AND start < ?",
            (video_id, start, end),
        )
    }

    top_idx = np.argsort(-sims)[:80]
    cand_ids = [int(ids[i]) for i in top_idx]
    sim_map = {int(ids[i]): float(sims[i]) for i in top_idx}
    marks = ",".join("?" * len(cand_ids))
    segs = [
        dict(r)
        for r in con.execute(
            f"SELECT seg_id, video_id, track, start, end, text, morph FROM segment WHERE seg_id IN ({marks})",
            cand_ids,
        )
    ]
    # 자기 자신(±15초) 제외
    segs = [s for s in segs if not (s["video_id"] == video_id and s["end"] > start - 15 and s["start"] < end + 15)]

    by_vid = {}
    for s in segs:
        by_vid.setdefault(s["video_id"], []).append(s)

    clusters = []
    for vid, ss in by_vid.items():
        ss.sort(key=lambda s: s["start"])
        cur = [ss[0]]
        for s in ss[1:]:
            c_end = max(x["end"] for x in cur)
            if s["start"] - c_end <= GAP and max(c_end, s["end"]) - cur[0]["start"] <= MAX_LEN:
                cur.append(s)
            else:
                clusters.append(cur)
                cur = [s]
        clusters.append(cur)

    results = []
    for c in clusters:
        core_s, core_e = min(s["start"] for s in c), max(s["end"] for s in c)
        vec_sim = max(sim_map.get(s["seg_id"], 0.0) for s in c)
        c_ents = {
            (r["facet"], r["canonical"])
            for r in con.execute(
                "SELECT DISTINCT facet, canonical FROM entity_tag WHERE video_id=? AND end > ? AND start < ?",
                (c[0]["video_id"], core_s, core_e),
            )
        }
        ent_overlap = len(src_ents & c_ents) / max(1, len(src_ents)) if src_ents else 0.0
        score = min(1.0, 0.78 * vec_sim + 0.22 * ent_overlap)
        results.append({
            "video_id": c[0]["video_id"],
            "start": core_s,
            "end": core_e,
            "env_start": max(0.0, core_s - PAD),
            "env_end": core_e + PAD,
            "score": round(score, 4),
            "coverage": round(vec_sim, 3),
            "dense": round(vec_sim, 3),
            "facet_score": round(ent_overlap, 3),
            "matched_facets": sorted({f for f, _ in (src_ents & c_ents)}),
            "matched": sorted({c_ for _, c_ in (src_ents & c_ents)}),
            "missing": [],
            "channels": sorted({s["track"] for s in c}),
            "evidence": [{"track": s["track"], "start": s["start"], "end": s["end"], "text": s["text"]} for s in c[:6]],
            "_seg_ids": [s["seg_id"] for s in c],
        })

    results.sort(key=lambda r: -r["score"])
    results = results[:top_k]
    _attach_sentences_and_entities(con, results, [], [], _load_fixed_texts(con))
    return {
        "query": f"유사 장면 검색 ({video_id})",
        "plan": {"intent": "example", "tokens": [], "exclude": [], "query_facets": {}, "matched_facets": {}, "expanded": {}},
        "tokens": [],
        "exclude": [],
        "status": "ok" if results else "no_match",
        "dense_conf": 1.0 if results else 0.0,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "results": results,
    }


if __name__ == "__main__":
    import json
    import sys
    from common import connect, tc
    out = search(connect(), " ".join(sys.argv[1:]))
    print(json.dumps({k: v for k, v in out.items() if k not in ("results", "plan")}, ensure_ascii=False))
    for r in out["results"]:
        print(
            f"#{r['rank']} {r['title'][:28]} [{tc(r['start'])}~{tc(r['end'])}] "
            f"score={r['score']} cov={r['coverage']} facet={r['facet_score']} "
            f"문장: {r['headline_sentence']}"
        )

