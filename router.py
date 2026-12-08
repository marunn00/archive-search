"""통합 검색 라우터 — Router Agent(질의 유형 분석 → 사전 컨텍스트 구성)와 Planner(색인별 결과 융합)를 결정론 규칙으로 모방.

1) 질의 유형 분석: 소리 단서(소리·들리는·울리는…)와 소리 묶음, 화면 단서(화면·장면·모습…)와 장면 어휘,
   화면 글자 단서, 인사·도움말을 판별해 사용할 색인과 가중치를 정한다.
2) 사전 컨텍스트: 영상 범위, 텍스트 검색기가 뽑는 시간 범위·제외어·7축 개체를 계획에 함께 남긴다.
3) 융합: 같은 영상에서 겹치거나 5초 이내로 붙은 구간을 하나로 묶고 가중 RRF로 순위를 매긴다.
   서로 다른 감각이 같은 구간을 함께 뒷받침하면 가점, 소리·장면 조건을 둘 다 요구한 질의는 동시 충족 구간을 우선한다.
"""
import re
import time

import scene_index
import search as text_search
import sound_search

SOUND_CUES = re.compile(r"소리|들리|울리|울려|효과음|배경음|음향|bgm|브금", re.I)
# '음악 나오는', '박수 터지는'처럼 귀로만 확인되는 소리 묶음 + 들림 동사도 소리 요청으로 본다
# (동물·차량처럼 화면에도 보이는 묶음은 '소리' 단서가 있을 때만)
AUDIBLE_VERBS = re.compile(r"나오|흐르|깔리|터지|울리|들리|이어지")
# 화면 색인에 해당 동작 인식이 없어 소리로만 확인되는 묶음: '기침하는 장면'·'박수' 한 단어도 소리 요청으로 본다
AUDIBLE_ONLY = {"음악", "노래", "박수", "웃음", "환호·함성", "사이렌·경보", "전화벨", "종소리·차임", "울음", "기침·헛기침",
                "폭발·총성", "정적(무음)"}
VISUAL_CUES = re.compile(r"화면|장면|모습|보이|사진|그림|클로즈업|비춰|비치")
SCREEN_TEXT = text_search.SCREEN_TEXT
HELP = re.compile(r"^\s*(안녕|하이|hello|hi)\b|도움말|사용법|뭘\s*할\s*수|무엇을\s*할\s*수|어떻게\s*(써|쓰)", re.I)
FILLER = re.compile(r"(나오는|나온|들리는|울리는|보이는|찾아\s*줘|찾아\s*주세요|보여\s*줘|구간|부분|곳)")
# 소리 이름 바로 뒤의 부정('음악 없이', '박수 말고', '음악 소리가 안 나오는')
NEGATION = re.compile(r"\s*(?:소리)?\s*(?:이|가|은|는|을|를|도)?\s*(?:없\w*|말고|빼고|제외\w*|안\s*(?:나오|들리|깔리|흐르|나)\w*)")
# 소리 이름 바로 뒤의 행동('기침하는', '박수 치는', '노래를 부르는', '웃음이 터지는')
ACTION = re.compile(r"\s*(?:이|가|을|를)?\s*(?:하|치|부르|터지|터뜨)\w*")
PARTICLES = {"을", "를", "이", "가", "은", "는", "의", "에", "에서", "만", "도", "과", "와", "로", "으로"}
RRF_K = 10
MERGE_GAP = 5.0
MULTI_BONUS = 1.5
# 소리·장면 경로가 스스로 확신하지 못한 채(needs_review) 낸 순위는 변별력이 낮아(비슷한 점수가 줄지어 나옴) 표를 절반만 준다
SENSORY_REVIEW_WEIGHT = 0.5
ROUTE_LABEL = {"text": "말·자막·화면 글자", "sound": "소리 이벤트·묘사", "scene": "장면 속성", "scene_text": "장면 묘사"}
HELP_TEXT = (
    "한 문장으로 말·자막·화면 글자·소리·장면을 함께 찾습니다. 예: '주식 시장이 크게 떨어졌다', "
    "'박수 소리 나오는 장면', '국회 장면에서 예산 이야기', '하단 자막에 뜬 젠슨 황'. "
    "이미지·음원 파일로 찾으려면 '이미지 검색'·'음원·소리 검색' 화면을 쓰세요."
)


def _alias_re(a):
    """별칭 정규식. 1글자 별칭(비·개·종)은 다른 낱말 속 글자('비용')를 잡지 않도록 조사만 붙은 독립 낱말로 한정."""
    if len(a) == 1:
        return rf"(?<![가-힣]){re.escape(a)}(?:이|가|은|는|을|를|도|의)?(?![가-힣])"
    return re.escape(a)


def _alias_spans(q, groups):
    """질의 속 소리 묶음 별칭 위치마다 (묶음, 별칭 끝 위치)를 돌려준다."""
    return [(g, m) for g in groups for a in sound_search.SOUND_GROUPS[g]["aliases"]
            for m in re.finditer(_alias_re(a), q, re.I)]


def _split_negated(q, groups):
    """부정된 소리 묶음과, 그 부정 구절을 잘라 낸 질의를 돌려준다('음악 없이 말만' → {음악}, '말만')."""
    negated, spans = set(), []
    for g, m in _alias_spans(q, groups):
        neg = NEGATION.match(q, m.end())
        if neg:
            negated.add(g)
            spans.append([m.start(), neg.end()])
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    for s, e in reversed(merged):
        q = q[:s] + " " + q[e:]
    return negated, re.sub(r"\s+", " ", q).strip()


def _strip(text, sound_groups=(), scene_labels=()):
    """질의에서 소리·장면 별칭(뒤따르는 행동 동사 포함)·단서·군더더기·홀로 남은 조사를 걷어 낸 나머지 내용어."""
    t = text
    for g in sound_groups:
        for a in sorted(sound_search.SOUND_GROUPS[g]["aliases"], key=len, reverse=True):
            t = re.sub(_alias_re(a) + f"(?:{ACTION.pattern})?", " ", t, flags=re.I)
    for g in scene_labels:
        for a in sorted(scene_index.SCENE_VOCAB[g]["aliases"] if g in scene_index.SCENE_VOCAB else [g], key=len, reverse=True):
            t = re.sub(_alias_re(a), " ", t, flags=re.I)
    for pat in (SOUND_CUES, VISUAL_CUES, FILLER):
        t = pat.sub(" ", t)
    return " ".join(w for w in re.split(r"[\s,.?!]+", t) if w and w not in PARTICLES)


def analyze(query):
    """질의 → 라우팅 계획(유형, 색인별 가중치, 텍스트 검색용 정제 질의, 제외할 소리, 근거)."""
    original = query.strip()
    # 말소리는 말·자막 검색의 영역이므로 소리 경로 판단에서 제외
    all_groups = [g for g in sound_search.match_sound_groups(original) if g != "말소리"]
    negated, q = _split_negated(original, all_groups)
    sound_groups = [g for g in all_groups if g not in negated]
    scene_labels = scene_index.match_scene_labels(q) if q else []
    rest = _strip(q, sound_groups, scene_labels)
    bare = not rest
    audible = set(sound_groups) & AUDIBLE_ONLY
    acting = {g for g, m in _alias_spans(q, audible) if m.group(0).endswith("는") or ACTION.match(q, m.end())}
    sound_cue = bool(SOUND_CUES.search(q)) or bool(
        audible and (AUDIBLE_VERBS.search(q) or VISUAL_CUES.search(q) or acting or bare))
    visual_cue = (bool(VISUAL_CUES.search(q)) or (bare and bool(scene_labels))) and not SCREEN_TEXT.search(original)
    reasons, routes = [], {}

    if HELP.search(original) and not (all_groups or scene_labels):
        return {"kind": "help", "routes": {}, "reasons": ["인사·도움말 질의"], "text_query": ""}

    if negated:
        reasons.append(f"제외 조건: {sorted(negated)} 소리 이벤트와 겹치는 구간은 결과에서 뺌")
    if sound_groups and sound_cue:
        routes["sound"] = 1.0
        reasons.append(f"소리 단서 + 소리 묶음 {sound_groups}")
    elif sound_cue:
        reasons.append("소리 단서는 있으나 소리 사전에 없는 표현 → 말·자막 검색만 사용")
    if scene_labels and visual_cue:
        routes["scene"] = 1.0
        reasons.append(f"화면 단서 + 장면 어휘 {scene_labels}")
    elif visual_cue and not sound_cue:
        routes["scene_text"] = 0.6
        reasons.append("화면 단서 → 장면 자유 묘사(SigLIP2) 병행")

    text_query = _strip(q, sound_groups if "sound" in routes else ()) if routes or negated else q
    if text_query:
        routes["text"] = 1.0 if not routes else 0.8
        reasons.append("말·자막·화면 글자 하이브리드 검색" + (f" (정제 질의: '{text_query}')" if text_query != q else ""))

    kinds = [k for k in ("text", "sound", "scene", "scene_text") if k in routes]
    kind = "screen_text" if SCREEN_TEXT.search(original) else ("multi" if len(kinds) > 1 else (kinds[0] if kinds else "text"))
    return {"kind": kind, "routes": routes, "reasons": reasons, "text_query": text_query, "route_query": q,
            "sound_groups": sound_groups if "sound" in routes else [], "scene_labels": scene_labels if "scene" in routes else [],
            "exclude_sound": sorted(negated), "require_all": "sound" in routes and "scene" in routes,
            "scope_words": text_search.query_tokens(rest) if rest else []}


def _scope_first(con, results, scope_words):
    """소리·장면 근거에는 글자가 없어 '뉴스 중간에'·'공청회에서'처럼 영상 종류를 가리키는 말을 쓸 곳이 제목뿐이다.
    질의 내용어가 일부 영상의 제목에만 들어 있으면 그 영상의 결과를 같은 경로 안에서 앞세운다(다른 영상 결과는 남김)."""
    titles = {r[0]: r[1] or "" for r in con.execute("SELECT video_id, title FROM media")}
    scope = set()
    for w in scope_words:
        hit = {v for v, t in titles.items() if w in t}
        if 0 < len(hit) < len(titles):
            scope |= hit
    if not scope:
        return results
    return sorted(results, key=lambda r: r["video_id"] not in scope)


def _run_routes(con, query, plan, top_k, video_ids):
    out = {}
    for route in plan["routes"]:
        if route == "text":
            out[route] = text_search.search(con, plan["text_query"], top_k=top_k * 2, video_ids=video_ids)
            continue
        if route == "sound":
            res = sound_search.search_by_sound_text(con, plan["route_query"], top_k=top_k * 2, video_ids=video_ids,
                                                    groups=plan["sound_groups"])
        elif route == "scene":
            res = scene_index.search_by_scene(con, labels=plan["scene_labels"], top_k=top_k * 2, video_ids=video_ids)
        else:
            res = scene_index.search_by_scene(con, text=plan["route_query"], top_k=top_k * 2, video_ids=video_ids)
        out[route] = {**res, "results": _scope_first(con, res["results"], plan["scope_words"])}
    return out


def unified_search(con, query, top_k=10, video_ids=None):
    t0 = time.time()
    plan = analyze(query)
    if plan["kind"] == "help":
        return {"query": query, "mode": "unified", "status": "help", "message": HELP_TEXT, "plan": plan, "results": [],
                "route_results": {}, "elapsed_ms": round((time.time() - t0) * 1000, 1)}

    per_route = _run_routes(con, query, plan, top_k, video_ids)
    # 자유 묘사(SigLIP2) 경로는 부재 질의에도 실존 질의와 같은 점수 격차를 내 점수만으로 가를 수 없다
    # (실존·부재 각 12개 외부 질의의 top1·격차·z점수 분포가 겹침). 그래서 말·자막이 뒷받침하지 못한 묘사 단독 근거는
    # 결과를 남기되 '확인 필요'로 상한을 두고 근거 종류를 밝힌다.
    st = per_route.get("scene_text")
    if st and st["status"] != "no_match" and per_route.get("text", {}).get("status") == "no_match":
        per_route["scene_text"] = {**st, "status": "needs_review", "results": [
            {**r, "needs_review": True, "match_kind": "시각 묘사 단독 근거(말·자막 확인 없음)"} for r in st["results"]]}
    clusters = []
    for route, res in per_route.items():
        if res["status"] == "no_match":
            continue
        w = plan["routes"][route] * (SENSORY_REVIEW_WEIGHT if route != "text" and res["status"] != "ok" else 1.0)
        for rank, r in enumerate(res["results"], 1):
            contrib = w / (RRF_K + rank)
            hit = next((c for c in clusters if c["video_id"] == r["video_id"]
                        and r["start"] < c["end"] + MERGE_GAP and r["end"] > c["start"] - MERGE_GAP), None)
            if hit is None:
                hit = {"video_id": r["video_id"], "start": r["start"], "end": r["end"], "routes": {}, "base": r,
                       "base_w": w, "evidence": []}
                clusters.append(hit)
            if route not in hit["routes"]:
                hit["routes"][route] = {"rank": rank, "contrib": contrib, "status": res["status"]}
                hit["evidence"] += [{**ev, "route": route} for ev in r.get("evidence", [])[:2]]
                # 구간은 가장 무거운 경로의 결과 구간을 그대로 쓴다(합집합으로 키우면 이웃 결과가 연쇄 병합돼 수백 초로 번짐)
                if w > hit["base_w"]:
                    hit["base"], hit["base_w"] = r, w
                    hit["start"], hit["end"] = r["start"], r["end"]

    excluded = 0
    if plan["exclude_sound"]:
        marks = ",".join("?" * len(plan["exclude_sound"]))
        kept = [c for c in clusters if not con.execute(
            f"SELECT 1 FROM sound_event WHERE video_id=? AND label IN ({marks}) AND end > ? AND start < ? LIMIT 1",
            (c["video_id"], *plan["exclude_sound"], c["start"], c["end"])).fetchone()]
        excluded, clusters = len(clusters) - len(kept), kept

    for c in clusters:
        c["score"] = sum(v["contrib"] for v in c["routes"].values()) * (MULTI_BONUS if len(c["routes"]) > 1 else 1.0)
        c["multi"] = len(c["routes"]) > 1
    both = [c for c in clusters if {"sound", "scene"} <= set(c["routes"])]
    if plan["require_all"] and both:
        clusters = both
    clusters.sort(key=lambda c: -c["score"])

    results = []
    for i, c in enumerate(clusters[:top_k], 1):
        card = dict(c["base"])
        card.update({
            "rank": i, "start": c["start"], "end": c["end"],
            "env_start": max(0.0, c["start"] - 2.0), "env_end": c["end"] + 2.0,
            "score": round(c["score"] * RRF_K, 4),
            "channels": sorted({ch for ch in card.get("channels", [])} | {"sound" for r in c["routes"] if r == "sound"}
                               | {"visual" for r in c["routes"] if r.startswith("scene")}),
            "match_kind": "복합 근거: " + " + ".join(ROUTE_LABEL[r] for r in c["routes"]) if c["multi"] else card.get("match_kind"),
            "evidence": c["evidence"],
            "routes": {r: v["rank"] for r, v in c["routes"].items()},
            "needs_review": not (c["multi"] or any(v["status"] == "ok" for v in c["routes"].values())),
        })
        results.append(card)

    if not results:
        status = "no_match"
    elif plan["require_all"] and not both:
        status = "needs_review"
    else:
        status = "needs_review" if results[0]["needs_review"] else "ok"
    text_plan = per_route.get("text", {}).get("plan") or {}
    return {
        "query": query, "mode": "unified", "status": status, "plan": {**plan, "text_plan": text_plan, "excluded_by_sound": excluded},
        "route_results": {r: {"status": res["status"], "n": len(res["results"]), "elapsed_ms": res.get("elapsed_ms", 0)}
                          for r, res in per_route.items()},
        "tokens": per_route.get("text", {}).get("tokens", []),
        "results": results, "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }
