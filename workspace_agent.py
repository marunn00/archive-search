"""프로즌 베이스(고정 환경) · 작업 기록/기억 · 통합 작업 위임 에이전트 엔진.

원칙:
1) 원본 테이블(media·segment·asset)은 절대 수정하지 않는다(읽기 전용 보장).
2) 프로즌 베이스는 아카이브 지문(SHA-256)과 기준 설정을 불변 스냅샷으로 고정한다.
3) 위임 에이전트는 고정 베이스 위에서 하위 탐색기(말·소리·장면·보관함·이전 기억)를 호출하고,
   결과가 미달일 때만 허용된 범위 안에서 결정론적으로 자율 조정을 수행하며,
   효과가 없으면 이전 최적(고정 베이스) 결과로 즉시 되돌린다.
4) 모든 결과는 근거(원본 출처·구간·라벨)와 세부 정보(점수 분해·기준 대비 조정 내역)를 함께 남긴다.
"""
import copy
import hashlib
import json
import re
import time

import assets
import router
import scene_index
import search as text_search
import sound_search
from common import FACET_META, tc

KIND_LABEL = {
    "unified": "통합 검색",
    "text": "말·자막·화면 글자",
    "image": "이미지 검색",
    "scene": "장면 속성·묘사",
    "sound": "소리·음원 검색",
    "audio": "같은 녹음 위치",
    "agent": "위임 에이전트",
    "applied": "통합 작업 적용",
}

MODE_LABEL = {
    "delegate_auto": "고정 베이스 + 자율 조정 (권장)",
    "strict_frozen": "고정 베이스 엄격 실행 (조정 없음)",
    "memory_merge": "이전 기억 병합 중심 통합",
}

ADJUSTMENT_LABEL = {
    "memory_context": "이전 작업 기억 합류·연계 가점",
    "route_weight": "유효 감각 경로 가중치 재조정",
    "merge_gap": "교차 구간 병합 폭 완화",
    "fallback_widen": "복합 조건 분해·보완 탐색",
    "negation_filter": "제외 조건 선행 필터 유지",
}

PARAM_LABEL = {
    "scope_video_ids": "고정 영상 범위",
    "route_weights": "감각별 경로 가중치",
    "rrf_k": "순위 결합 상수(RRF K)",
    "merge_gap": "구간 병합 간격(초)",
    "multi_bonus": "복합 감각 동시 충족 가점",
    "default_top_k": "기본 결과 개수",
    "require_all_strict": "소리+장면 동시 충족 필수",
    "allow_autonomous_tuning": "자율 조정 허용",
    "max_tune_rounds": "최대 자율 조정 회차",
    "allowed_adjustments": "허용된 자율 조정 항목",
    "read_only_raw": "원본 데이터 읽기 전용 잠금",
}

DEFAULT_BASE_CONFIG = {
    "scope_video_ids": [],
    "route_weights": {"text": 1.0, "sound": 1.0, "scene": 1.0, "scene_text": 0.6},
    "rrf_k": 10,
    "merge_gap": 5.0,
    "multi_bonus": 1.5,
    "default_top_k": 10,
    "require_all_strict": True,
    "allow_autonomous_tuning": True,
    "max_tune_rounds": 3,
    "allowed_adjustments": [
        "memory_context",
        "route_weight",
        "merge_gap",
        "fallback_widen",
        "negation_filter",
    ],
    "read_only_raw": True,
}

CLAUSE_SPLIT = re.compile(r"\s*(?:\n|;|/|\+|그리고|및|아울러)\s*")
ASSET_CUES = re.compile(r"보관함|올린\s*자료|저장한\s*자료|내\s*자료|참고\s*자료")
STATUS_RANK = {"no_match": 0, "needs_review": 1, "ok": 2}


def _json_dumps(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def _json_loads(raw, default):
    if not raw:
        return copy.deepcopy(default)
    try:
        return json.loads(raw)
    except Exception:
        return copy.deepcopy(default)


def normalize_config(config=None):
    cfg = copy.deepcopy(DEFAULT_BASE_CONFIG)
    if config:
        for k, v in config.items():
            if k == "route_weights" and isinstance(v, dict):
                cfg["route_weights"].update({rk: float(rv) for rk, rv in v.items()})
            elif k in cfg:
                cfg[k] = copy.deepcopy(v)
    cfg["rrf_k"] = max(1, int(cfg["rrf_k"]))
    cfg["merge_gap"] = max(1.0, float(cfg["merge_gap"]))
    cfg["multi_bonus"] = max(1.0, float(cfg["multi_bonus"]))
    cfg["default_top_k"] = max(1, min(50, int(cfg["default_top_k"])))
    cfg["max_tune_rounds"] = max(0, min(5, int(cfg["max_tune_rounds"])))
    cfg["read_only_raw"] = True
    return cfg


# ==================== 프로즌 베이스 (고정 환경) ====================


def compute_archive_fingerprint(con, config=None):
    """현재 아카이브 원본/파생 규모와 설정을 결정론 SHA-256 지문으로 계산한다."""
    cfg = normalize_config(config)
    media_rows = con.execute(
        "SELECT video_id, ROUND(COALESCE(duration, 0), 2) AS dur, COALESCE(text_source, '') AS ts "
        "FROM media ORDER BY video_id"
    ).fetchall()
    counts = {
        "n_media": len(media_rows),
        "n_seg": con.execute("SELECT COUNT(*) FROM segment").fetchone()[0],
        "n_sent": con.execute("SELECT COUNT(*) FROM sentence").fetchone()[0],
        "n_entity": con.execute("SELECT COUNT(*) FROM entity_tag").fetchone()[0],
        "n_kf": con.execute("SELECT COUNT(*) FROM keyframe").fetchone()[0],
        "n_shot": con.execute("SELECT COUNT(*) FROM shot").fetchone()[0],
        "n_scene_tag": con.execute("SELECT COUNT(*) FROM scene_tag").fetchone()[0],
        "n_sound_event": con.execute("SELECT COUNT(*) FROM sound_event").fetchone()[0],
        "n_asset": con.execute("SELECT COUNT(*) FROM asset").fetchone()[0],
    }
    media_sig = [(r["video_id"], r["dur"], r["ts"]) for r in media_rows]
    payload = {"media": media_sig, "counts": counts, "config": cfg}
    digest = hashlib.sha256(_json_dumps(payload).encode("utf-8")).hexdigest()
    return {
        "sha256": digest,
        "short_hash": digest[:12],
        "media_ids": [r["video_id"] for r in media_rows],
        "counts": counts,
    }


def _hydrate_base(row):
    if not row:
        return None
    d = dict(row)
    d["config"] = normalize_config(_json_loads(d.get("config_json"), DEFAULT_BASE_CONFIG))
    d["fingerprint"] = _json_loads(d.get("fingerprint_json"), {})
    return d


def list_frozen_bases(con):
    rows = con.execute("SELECT * FROM frozen_base ORDER BY is_active DESC, base_id DESC").fetchall()
    return [_hydrate_base(r) for r in rows]


def get_frozen_base(con, base_id):
    row = con.execute("SELECT * FROM frozen_base WHERE base_id=?", (int(base_id),)).fetchone()
    return _hydrate_base(row)


def get_active_frozen_base(con):
    row = con.execute("SELECT * FROM frozen_base WHERE is_active=1 ORDER BY base_id DESC LIMIT 1").fetchone()
    if row:
        return _hydrate_base(row)
    return ensure_default_frozen_base(con)


def create_frozen_base(con, name, description="", config=None, activate=True):
    """새 불변 프로즌 베이스 스냅샷을 생성한다."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("프로즌 베이스 이름을 입력하세요.")
    cfg = normalize_config(config)
    fp = compute_archive_fingerprint(con, cfg)
    if activate:
        con.execute("UPDATE frozen_base SET is_active=0")
    cur = con.execute(
        "INSERT INTO frozen_base(name, description, is_active, is_locked, config_json, fingerprint_json) "
        "VALUES(?,?,?,1,?,?)",
        (clean_name, (description or "").strip(), 1 if activate else 0, _json_dumps(cfg), _json_dumps(fp)),
    )
    con.commit()
    return get_frozen_base(con, cur.lastrowid)


def ensure_default_frozen_base(con):
    """활성 프로즌 베이스가 없으면 기본 스냅샷을 1회 생성해 고정한다."""
    row = con.execute("SELECT * FROM frozen_base ORDER BY is_active DESC, base_id ASC LIMIT 1").fetchone()
    if row:
        if not row["is_active"]:
            con.execute("UPDATE frozen_base SET is_active=1 WHERE base_id=?", (row["base_id"],))
            con.commit()
            row = con.execute("SELECT * FROM frozen_base WHERE base_id=?", (row["base_id"],)).fetchone()
        return _hydrate_base(row)
    return create_frozen_base(
        con,
        name="표준 프로즌 베이스 v1",
        description="원본 아카이브 읽기 전용 잠금 + 검증된 기본 라우터 가중치(RRF K=10, 병합 5초) 기준 환경",
        config=DEFAULT_BASE_CONFIG,
        activate=True,
    )


def activate_frozen_base(con, base_id):
    target = get_frozen_base(con, base_id)
    if not target:
        raise ValueError(f"존재하지 않는 프로즌 베이스입니다: {base_id}")
    con.execute("UPDATE frozen_base SET is_active=0")
    con.execute("UPDATE frozen_base SET is_active=1 WHERE base_id=?", (int(base_id),))
    con.commit()
    return get_frozen_base(con, base_id)


def check_base_drift(con, base):
    """프로즌 베이스 고정 시점 지문과 현재 라이브 아카이브를 대조해 변동 여부를 판정한다."""
    live = compute_archive_fingerprint(con, base["config"])
    snap = base.get("fingerprint") or {}
    snap_counts = snap.get("counts") or {}
    live_counts = live.get("counts") or {}
    diffs = []
    label_map = {
        "n_media": "영상 편수",
        "n_seg": "원본 세그먼트",
        "n_sent": "복원 문장",
        "n_kf": "키프레임",
        "n_sound_event": "소리 이벤트",
        "n_scene_tag": "장면 태그",
        "n_asset": "보관함 자료",
    }
    for k, lbl in label_map.items():
        a, b = int(snap_counts.get(k, 0)), int(live_counts.get(k, 0))
        if a != b:
            diffs.append({"field": lbl, "frozen": a, "live": b, "delta": b - a})
    added_videos = sorted(set(live.get("media_ids", [])) - set(snap.get("media_ids", [])))
    removed_videos = sorted(set(snap.get("media_ids", [])) - set(live.get("media_ids", [])))
    matched = live["sha256"] == snap.get("sha256")
    return {
        "matched": matched,
        "status_text": "고정 일치 (변동 없음)" if matched else f"아카이브 변동 감지 ({len(diffs)}개 지표)",
        "frozen_hash": snap.get("short_hash", "-"),
        "live_hash": live["short_hash"],
        "diffs": diffs,
        "added_videos": added_videos,
        "removed_videos": removed_videos,
    }


def diff_configs(base_cfg, final_cfg):
    """고정 베이스 설정과 자율 조정 후 최종 설정의 차이를 표로 돌려준다."""
    b = normalize_config(base_cfg)
    f = normalize_config(final_cfg)
    rows = []
    for k, lbl in PARAM_LABEL.items():
        bv, fv = b.get(k), f.get(k)
        changed = _json_dumps(bv) != _json_dumps(fv)
        rows.append({
            "key": k,
            "label": lbl,
            "base": bv,
            "final": fv,
            "changed": changed,
        })
    return rows


# ==================== 근거·세부 정보 추출 ====================


def extract_evidence_rows(res, source_label="실시간 검색"):
    """검색·에이전트 결과에서 근거와 계산 세부 정보를 구조화해 추출한다."""
    if not res or not res.get("results"):
        return []
    out = []
    for r in res["results"]:
        score_detail = {}
        for k in ("score", "coverage", "dense", "facet_score", "sem_sim", "dhash_sim", "color_sim",
                  "fp_aligned", "mel_sim", "z_score"):
            if k in r and r[k] is not None:
                score_detail[k] = round(float(r[k]), 4) if isinstance(r[k], (int, float)) else r[k]
        if r.get("routes"):
            score_detail["routes_rank"] = dict(r["routes"])
        if r.get("route_contribs"):
            score_detail["route_contribs"] = dict(r["route_contribs"])
        if r.get("memory_boost"):
            score_detail["memory_boost"] = round(float(r["memory_boost"]), 4)

        raw_ev = []
        for ev in (r.get("evidence") or [])[:6]:
            raw_ev.append({
                "track": ev.get("track", ""),
                "route": ev.get("route", ""),
                "start": round(float(ev.get("start", r["start"])), 2),
                "end": round(float(ev.get("end", r["end"])), 2),
                "text": str(ev.get("text", ""))[:220],
            })

        out.append({
            "rank": int(r.get("rank", len(out) + 1)),
            "video_id": r["video_id"],
            "title": r.get("title") or r["video_id"],
            "start": round(float(r["start"]), 2),
            "end": round(float(r["end"]), 2),
            "tc_range": f"{tc(r['start'])} ~ {tc(r['end'])}",
            "headline_sentence": (r.get("headline_sentence") or "")[:240],
            "score": round(float(r.get("score", 0.0)), 4),
            "needs_review": bool(r.get("needs_review")),
            "verdict": "확인 필요" if r.get("needs_review") else "근거 충족",
            "channels": list(r.get("channels") or []),
            "routes": dict(r.get("routes") or {}),
            "match_kind": r.get("match_kind") or "",
            "matched_terms": list(r.get("matched") or []),
            "missing_terms": list(r.get("missing") or []),
            "entities": {f: vals[:4] for f, vals in (r.get("entities") or {}).items()},
            "usage_warnings": list(r.get("usage_warnings") or []),
            "score_detail": score_detail,
            "raw_evidences": raw_ev,
            "provenance": r.get("provenance") or source_label,
            "memory_refs": list(r.get("memory_refs") or []),
        })
    return out


def _compact_summary(res):
    if not res:
        return {"top_items": []}
    top = []
    for r in (res.get("results") or [])[:8]:
        top.append({
            "rank": int(r.get("rank", len(top) + 1)),
            "video_id": r["video_id"],
            "title": r.get("title") or r["video_id"],
            "start": round(float(r["start"]), 2),
            "end": round(float(r["end"]), 2),
            "env_start": round(float(r.get("env_start", max(0.0, r["start"] - 2.0))), 2),
            "env_end": round(float(r.get("env_end", r["end"] + 2.0)), 2),
            "score": round(float(r.get("score", 0.0)), 4),
            "headline_sentence": (r.get("headline_sentence") or "")[:240],
            "channels": list(r.get("channels") or []),
            "routes": dict(r.get("routes") or {}),
            "match_kind": r.get("match_kind") or "",
            "needs_review": bool(r.get("needs_review")),
        })
    return {"top_items": top, "reason": res.get("reason", "")}


# ==================== 작업 기록 & 별도 기억함 ====================


def record_work(con, kind, title, query="", res=None, scope_ids=None, base_id=None,
                pinned=False, note="", plan=None, evidence=None, dedupe_sec=20):
    """검색·에이전트 작업 결과를 work_history에 기록한다(짧은 시간 내 동일 재실행은 중복 누적 방지)."""
    if kind not in KIND_LABEL:
        kind = "unified"
    clean_title = (title or query or KIND_LABEL[kind]).strip()[:120]
    clean_query = (query or "").strip()
    scope_list = list(scope_ids or [])
    status = (res or {}).get("status", "ok")
    result_count = len((res or {}).get("results") or [])
    elapsed_ms = round(float((res or {}).get("elapsed_ms", 0.0)), 1)
    summary = _compact_summary(res)
    plan_data = plan if plan is not None else ((res or {}).get("plan") or {})
    ev_data = evidence if evidence is not None else extract_evidence_rows(res, source_label=KIND_LABEL[kind])

    if base_id is None:
        active = get_active_frozen_base(con)
        base_id = active["base_id"] if active else None

    if dedupe_sec and dedupe_sec > 0 and not pinned:
        last = con.execute(
            "SELECT hist_id, kind, query, scope_json, status, result_count, "
            "(strftime('%s','now') - strftime('%s', updated_at)) AS age_sec "
            "FROM work_history ORDER BY hist_id DESC LIMIT 1"
        ).fetchone()
        if (last and last["kind"] == kind and last["query"] == clean_query
                and last["scope_json"] == _json_dumps(scope_list)
                and last["status"] == status and last["result_count"] == result_count
                and (last["age_sec"] is not None and last["age_sec"] <= dedupe_sec)):
            con.execute(
                "UPDATE work_history SET elapsed_ms=?, summary_json=?, plan_json=?, evidence_json=?, "
                "updated_at=CURRENT_TIMESTAMP WHERE hist_id=?",
                (elapsed_ms, _json_dumps(summary), _json_dumps(plan_data), _json_dumps(ev_data), last["hist_id"]),
            )
            con.commit()
            return get_work_history(con, last["hist_id"])

    cur = con.execute(
        "INSERT INTO work_history(kind, title, query, scope_json, status, result_count, elapsed_ms, "
        "base_id, pinned, note, summary_json, plan_json, evidence_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            kind, clean_title, clean_query, _json_dumps(scope_list), status, result_count, elapsed_ms,
            base_id, 1 if pinned else 0, (note or "").strip(),
            _json_dumps(summary), _json_dumps(plan_data), _json_dumps(ev_data),
        ),
    )
    con.commit()
    return get_work_history(con, cur.lastrowid)


def _hydrate_work(row):
    if not row:
        return None
    d = dict(row)
    d["scope"] = _json_loads(d.get("scope_json"), [])
    d["summary"] = _json_loads(d.get("summary_json"), {"top_items": []})
    d["plan"] = _json_loads(d.get("plan_json"), {})
    d["evidence"] = _json_loads(d.get("evidence_json"), [])
    d["pinned"] = bool(d.get("pinned"))
    return d


def get_work_history(con, hist_id):
    row = con.execute("SELECT * FROM work_history WHERE hist_id=?", (int(hist_id),)).fetchone()
    return _hydrate_work(row)


def list_work_history(con, kind=None, pinned_only=False, search_text="", limit=50):
    where, params = [], []
    if kind and kind != "all":
        where.append("kind = ?")
        params.append(kind)
    if pinned_only:
        where.append("pinned = 1")
    if search_text and search_text.strip():
        like = f"%{search_text.strip()}%"
        where.append("(title LIKE ? OR query LIKE ? OR note LIKE ?)")
        params.extend([like, like, like])
    sql = "SELECT * FROM work_history"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY pinned DESC, updated_at DESC, hist_id DESC LIMIT ?"
    params.append(int(limit))
    return [_hydrate_work(r) for r in con.execute(sql, params).fetchall()]


def toggle_pin_work(con, hist_id, pinned=None, note=None):
    row = get_work_history(con, hist_id)
    if not row:
        return None
    new_pin = (not row["pinned"]) if pinned is None else bool(pinned)
    new_note = row["note"] if note is None else note.strip()
    con.execute(
        "UPDATE work_history SET pinned=?, note=?, updated_at=CURRENT_TIMESTAMP WHERE hist_id=?",
        (1 if new_pin else 0, new_note, int(hist_id)),
    )
    con.commit()
    return get_work_history(con, hist_id)


def delete_work_history(con, hist_id):
    con.execute("UPDATE agent_run SET hist_id=NULL WHERE hist_id=?", (int(hist_id),))
    con.execute("DELETE FROM work_history WHERE hist_id=?", (int(hist_id),))
    con.commit()


# ==================== 통합 작업 위임 에이전트 (고정 베이스 위 자율 조정) ====================


def decompose_goal(goal):
    """복합 지시를 하위 작업 절로 분해한다(단일 질문이면 그대로 1절 유지)."""
    raw = (goal or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in CLAUSE_SPLIT.split(raw) if p and p.strip()]
    # 너무 짧은 조각만 분리됐다면 원문 유지
    if len(parts) <= 1 or any(len(p) < 2 for p in parts):
        return [raw]
    return parts[:4]


def _load_memory_context(con, memory_ids):
    """선택된 이전 작업 기억에서 적용할 구간·핵심어·출처 메타를 추출한다."""
    if not memory_ids:
        return {"records": [], "clips": [], "queries": [], "video_ids": []}
    records, clips, queries, vids = [], [], [], set()
    for hid in memory_ids:
        rec = get_work_history(con, hid)
        if not rec:
            continue
        records.append({
            "hist_id": rec["hist_id"],
            "kind": rec["kind"],
            "title": rec["title"],
            "query": rec["query"],
            "note": rec["note"],
            "result_count": rec["result_count"],
        })
        if rec["query"]:
            queries.append(rec["query"])
        for item in (rec["summary"].get("top_items") or [])[:5]:
            vids.add(item["video_id"])
            clips.append({
                **item,
                "from_hist_id": rec["hist_id"],
                "from_title": rec["title"],
            })
    return {"records": records, "clips": clips, "queries": queries, "video_ids": sorted(vids)}


def _hydrate_memory_clip(con, clip):
    """기억함 항목을 현재 DB의 media 메타와 결합해 재생·편집 가능한 결과 카드로 복원한다."""
    m = con.execute("SELECT title, url, path FROM media WHERE video_id=?", (clip["video_id"],)).fetchone()
    start = float(clip["start"])
    end = max(start + 0.5, float(clip["end"]))
    return {
        "video_id": clip["video_id"],
        "title": m["title"] if m else clip.get("title", clip["video_id"]),
        "url": m["url"] if m else "",
        "path": m["path"] if m else None,
        "start": start,
        "end": end,
        "env_start": float(clip.get("env_start", max(0.0, start - 2.0))),
        "env_end": float(clip.get("env_end", end + 2.0)),
        "score": float(clip.get("score", 0.5)),
        "headline_sentence": clip.get("headline_sentence", ""),
        "headline_start": start,
        "headline_end": end,
        "channels": list(clip.get("channels") or ["sub"]),
        "match_kind": f"기억 병합 (#{clip['from_hist_id']} {clip['from_title'][:20]})",
        "evidence": [{
            "track": "memory",
            "route": "memory",
            "start": start,
            "end": end,
            "text": f"이전 작업 기억 #{clip['from_hist_id']}('{clip['from_title'][:28]}')에서 통합 적용됨 · {clip.get('headline_sentence', '')[:120]}",
        }],
        "routes": {"memory": int(clip.get("rank", 1))},
        "entities": {},
        "sentences": [],
        "context_sentences": [],
        "needs_review": False,
        "provenance": f"이전 작업 기억 #{clip['from_hist_id']}",
        "memory_refs": [clip["from_hist_id"]],
    }


def _dispatch_workers(con, clauses, cfg, top_k, video_ids, include_scene_text_fallback=False):
    """분해된 하위 절마다 특화 탐색기(말·소리·장면·보관함)에 위임 실행한다."""
    worker_traces = []
    combined_routes = {}
    clause_plans = []
    exclude_sounds = set()
    require_all = False

    for ci, clause in enumerate(clauses, 1):
        plan = router.analyze(clause)
        clause_plans.append({"clause_no": ci, "clause": clause, "plan": plan})
        exclude_sounds.update(plan.get("exclude_sound") or [])
        if plan.get("require_all"):
            require_all = True

        routes_to_run = dict(plan.get("routes") or {})
        if include_scene_text_fallback and "scene" not in routes_to_run and "scene_text" not in routes_to_run:
            routes_to_run["scene_text"] = float(cfg["route_weights"].get("scene_text", 0.6))

        for route in routes_to_run:
            t0 = time.time()
            worker_name = {
                "text": "말·자막·OCR 탐색기",
                "sound": "소리 이벤트·음향 탐색기",
                "scene": "장면 속성 탐색기",
                "scene_text": "장면 자유 묘사 탐색기",
            }.get(route, route)
            if route == "text":
                q_in = plan.get("text_query") or clause
                res = text_search.search(con, q_in, top_k=top_k * 2, video_ids=video_ids)
            elif route == "sound":
                q_in = plan.get("route_query") or clause
                res = sound_search.search_by_sound_text(con, q_in, top_k=top_k * 2, video_ids=video_ids)
            elif route == "scene":
                q_in = ", ".join(plan.get("scene_labels") or [])
                res = scene_index.search_by_scene(con, labels=plan.get("scene_labels"), top_k=top_k * 2, video_ids=video_ids)
            elif route == "scene_text":
                q_in = plan.get("route_query") or clause
                res = scene_index.search_by_scene(con, text=q_in, top_k=top_k * 2, video_ids=video_ids)
            else:
                continue
            ms = round((time.time() - t0) * 1000, 1)
            key = f"{route}" if len(clauses) == 1 else f"{route}#c{ci}"
            base_w = float(cfg["route_weights"].get(route, routes_to_run[route]))
            combined_routes[key] = {
                "route_type": route,
                "clause_no": ci,
                "weight": base_w,
                "res": res,
            }
            worker_traces.append({
                "worker": worker_name,
                "route": route,
                "clause_no": ci,
                "input": q_in[:80],
                "weight": round(base_w, 2),
                "status": res["status"],
                "hits": len(res.get("results") or []),
                "elapsed_ms": ms,
            })

    # 보관함 참고 대조 (관련 단서가 있거나 보관함이 비어 있지 않을 때 참고 근거로만 조회)
    asset_hits = []
    n_assets = con.execute("SELECT COUNT(*) FROM asset").fetchone()[0]
    if n_assets > 0 and (ASSET_CUES.search(" ".join(clauses)) or len(clauses) >= 1):
        t0 = time.time()
        asset_hits = assets.search_assets_by_text(con, " ".join(clauses), top_k=3)
        worker_traces.append({
            "worker": "자료 보관함 대조기",
            "route": "asset",
            "clause_no": 0,
            "input": " ".join(clauses)[:80],
            "weight": 0.0,
            "status": "ok" if asset_hits else "no_match",
            "hits": len(asset_hits),
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
        })

    return {
        "combined_routes": combined_routes,
        "worker_traces": worker_traces,
        "clause_plans": clause_plans,
        "exclude_sounds": sorted(exclude_sounds),
        "require_all": require_all,
        "asset_hits": asset_hits,
    }


def _fuse_with_config(con, dispatch, cfg, top_k, memory_ctx=None, merge_memory_items=False,
                      provenance_tag="고정 베이스 실행"):
    """프로즌 베이스/자율 조정 파라미터에 따라 결정론 RRF 융합과 기억 연계를 수행한다."""
    rrf_k = int(cfg["rrf_k"])
    merge_gap = float(cfg["merge_gap"])
    multi_bonus = float(cfg["multi_bonus"])
    require_all_strict = bool(cfg["require_all_strict"])

    clusters = []
    for key, pack in dispatch["combined_routes"].items():
        res = pack["res"]
        if res["status"] == "no_match":
            continue
        rtype = pack["route_type"]
        w = float(pack["weight"])
        for rank, r in enumerate(res["results"], 1):
            contrib = w / (rrf_k + rank)
            hit = next(
                (c for c in clusters if c["video_id"] == r["video_id"]
                 and r["start"] < c["end"] + merge_gap and r["end"] > c["start"] - merge_gap),
                None,
            )
            if hit is None:
                hit = {
                    "video_id": r["video_id"],
                    "start": float(r["start"]),
                    "end": float(r["end"]),
                    "routes": {},
                    "route_types": set(),
                    "base": r,
                    "base_w": w,
                    "evidence": [],
                    "memory_refs": set(),
                    "memory_boost": 0.0,
                }
                clusters.append(hit)
            if key not in hit["routes"]:
                hit["routes"][key] = {"route_type": rtype, "rank": rank, "contrib": contrib, "status": res["status"]}
                hit["route_types"].add(rtype)
                hit["evidence"] += [{**ev, "route": rtype} for ev in (r.get("evidence") or [])[:2]]
                if w > hit["base_w"]:
                    hit["base"], hit["base_w"] = r, w
            hit["start"] = min(hit["start"], float(r["start"]))
            hit["end"] = max(hit["end"], float(r["end"]))

    # 제외 소리 선행 필터(Selection Pushdown 원칙 준수)
    excluded = 0
    if dispatch["exclude_sounds"] and "negation_filter" in cfg.get("allowed_adjustments", []):
        marks = ",".join("?" * len(dispatch["exclude_sounds"]))
        kept = [
            c for c in clusters
            if not con.execute(
                f"SELECT 1 FROM sound_event WHERE video_id=? AND label IN ({marks}) AND end > ? AND start < ? LIMIT 1",
                (c["video_id"], *dispatch["exclude_sounds"], c["start"], c["end"]),
            ).fetchone()
        ]
        excluded, clusters = len(clusters) - len(kept), kept

    # 이전 작업 기억 합류(구간 겹침 가점 + 필요 시 기억 항목 병합)
    mem_clips = (memory_ctx or {}).get("clips") or []
    mem_allowed = "memory_context" in cfg.get("allowed_adjustments", [])
    if mem_clips and mem_allowed:
        for c in clusters:
            for mc in mem_clips:
                if mc["video_id"] == c["video_id"] and mc["start"] <= c["end"] + merge_gap and mc["end"] >= c["start"] - merge_gap:
                    if mc["from_hist_id"] not in c["memory_refs"]:
                        c["memory_refs"].add(mc["from_hist_id"])
                        c["memory_boost"] += 0.25 / (rrf_k + 1)
                        c["evidence"].append({
                            "track": "memory",
                            "route": "memory",
                            "start": float(mc["start"]),
                            "end": float(mc["end"]),
                            "text": f"이전 작업 기억 #{mc['from_hist_id']}('{mc['from_title'][:24]}')과 구간 일치(+연계 가점)",
                        })

        if merge_memory_items:
            for mc in mem_clips:
                overlap = any(
                    c["video_id"] == mc["video_id"] and mc["start"] <= c["end"] + merge_gap and mc["end"] >= c["start"] - merge_gap
                    for c in clusters
                )
                if not overlap:
                    card = _hydrate_memory_clip(con, mc)
                    clusters.append({
                        "video_id": card["video_id"],
                        "start": card["start"],
                        "end": card["end"],
                        "routes": {"memory": {"route_type": "memory", "rank": int(mc.get("rank", 1)), "contrib": 0.65 / (rrf_k + 1), "status": "ok"}},
                        "route_types": {"memory"},
                        "base": card,
                        "base_w": 0.65,
                        "evidence": list(card["evidence"]),
                        "memory_refs": {mc["from_hist_id"]},
                        "memory_boost": 0.15 / (rrf_k + 1),
                    })

    for c in clusters:
        distinct_senses = len(c["route_types"])
        raw_sum = sum(v["contrib"] for v in c["routes"].values())
        c["score"] = (raw_sum * (multi_bonus if distinct_senses > 1 else 1.0)) + c["memory_boost"]
        c["multi"] = distinct_senses > 1

    both = [c for c in clusters if {"sound", "scene"} <= c["route_types"]]
    if dispatch["require_all"] and require_all_strict and both:
        clusters = both
    clusters.sort(key=lambda c: -c["score"])

    route_label_map = {**router.ROUTE_LABEL, "memory": "이전 작업 기억"}
    results = []
    for i, c in enumerate(clusters[:top_k], 1):
        card = dict(c["base"])
        route_summary = {}
        route_contribs = {}
        for rk, rv in c["routes"].items():
            rt = rv["route_type"]
            if rt not in route_summary or rv["rank"] < route_summary[rt]:
                route_summary[rt] = rv["rank"]
            route_contribs[rt] = round(route_contribs.get(rt, 0.0) + rv["contrib"] * rrf_k, 4)

        channels = sorted(
            {ch for ch in card.get("channels", [])}
            | ({"sound"} if "sound" in c["route_types"] else set())
            | ({"visual"} if ("scene" in c["route_types"] or "scene_text" in c["route_types"]) else set())
        )
        if c["multi"]:
            mk = "복합 근거: " + " + ".join(route_label_map.get(r, r) for r in sorted(c["route_types"]))
        else:
            mk = card.get("match_kind")

        mem_refs_sorted = sorted(c["memory_refs"])
        prov = provenance_tag + (f" + 기억 #{','.join(str(x) for x in mem_refs_sorted)}" if mem_refs_sorted else "")
        card.update({
            "rank": i,
            "start": c["start"],
            "end": c["end"],
            "env_start": max(0.0, c["start"] - 2.0),
            "env_end": c["end"] + 2.0,
            "score": round(c["score"] * rrf_k, 4),
            "channels": channels,
            "match_kind": mk,
            "evidence": c["evidence"],
            "routes": route_summary,
            "route_contribs": route_contribs,
            "memory_refs": mem_refs_sorted,
            "memory_boost": round(c["memory_boost"] * rrf_k, 4),
            "provenance": prov,
            "needs_review": not (c["multi"] or any(v["status"] == "ok" for v in c["routes"].values())),
        })
        results.append(card)

    if not results:
        status = "no_match"
    elif dispatch["require_all"] and not both:
        status = "needs_review"
    else:
        status = "needs_review" if results[0]["needs_review"] else "ok"

    tokens = []
    for pack in dispatch["combined_routes"].values():
        if pack["route_type"] == "text":
            tokens.extend(pack["res"].get("tokens") or [])

    return {
        "status": status,
        "results": results,
        "tokens": sorted(set(tokens)),
        "multi_hits": sum(1 for c in clusters[:top_k] if c["multi"]),
        "both_hits": len(both),
        "excluded_by_sound": excluded,
        "top_score": results[0]["score"] if results else 0.0,
    }


def _better(cand, best):
    """자율 조정 결과가 기존 최적 결과보다 객관적으로 나아졌는지 결정론적으로 비교한다."""
    if STATUS_RANK[cand["status"]] != STATUS_RANK[best["status"]]:
        return STATUS_RANK[cand["status"]] > STATUS_RANK[best["status"]]
    if cand["both_hits"] != best["both_hits"]:
        return cand["both_hits"] > best["both_hits"]
    if cand["multi_hits"] != best["multi_hits"]:
        return cand["multi_hits"] > best["multi_hits"]
    if len(cand["results"]) != len(best["results"]):
        return len(cand["results"]) > len(best["results"])
    return cand["top_score"] > best["top_score"] + 1e-4


def delegate_unified_task(con, goal, base_id=None, memory_ids=None, mode="delegate_auto",
                          top_k=None, video_ids=None, allow_tuning=None, max_rounds=None):
    """고정 베이스 위에서 통합 작업을 분해·위임 실행하고 필요 시 자율 조정을 수행한다."""
    t0 = time.time()
    clean_goal = (goal or "").strip()
    if mode not in MODE_LABEL:
        mode = "delegate_auto"

    base = get_frozen_base(con, base_id) if base_id else get_active_frozen_base(con)
    base_cfg = copy.deepcopy(base["config"])
    drift = check_base_drift(con, base)

    eff_top_k = int(top_k or base_cfg["default_top_k"])
    eff_scope = list(video_ids) if video_ids else (list(base_cfg["scope_video_ids"]) or None)
    eff_allow_tuning = (
        False if mode == "strict_frozen"
        else (bool(base_cfg["allow_autonomous_tuning"]) if allow_tuning is None else bool(allow_tuning))
    )
    eff_max_rounds = 0 if not eff_allow_tuning else (
        int(base_cfg["max_tune_rounds"]) if max_rounds is None else max(0, min(5, int(max_rounds)))
    )
    allowed = set(base_cfg.get("allowed_adjustments") or [])

    memory_ctx = _load_memory_context(con, memory_ids or [])
    clauses = decompose_goal(clean_goal)
    merge_mem = (mode == "memory_merge") and bool(memory_ctx["clips"])

    # ---------- Round 1: 고정 베이스 기준 실행 ----------
    r1_t0 = time.time()
    r1_cfg = copy.deepcopy(base_cfg)
    r1_dispatch = _dispatch_workers(con, clauses, r1_cfg, eff_top_k, eff_scope)
    r1_fused = _fuse_with_config(
        con, r1_dispatch, r1_cfg, eff_top_k,
        memory_ctx=memory_ctx, merge_memory_items=merge_mem,
        provenance_tag=f"프로즌 베이스({base['name']})",
    )
    rounds = [{
        "round_no": 1,
        "phase": "고정 베이스 기준 실행",
        "diagnosis": "잠긴 프로즌 베이스 파라미터 그대로 하위 탐색기에 위임 실행",
        "adjustments": [],
        "workers": r1_dispatch["worker_traces"],
        "outcome": {
            "status": r1_fused["status"],
            "n_results": len(r1_fused["results"]),
            "multi_hits": r1_fused["multi_hits"],
            "both_hits": r1_fused["both_hits"],
            "top_score": r1_fused["top_score"],
            "improved": True,
            "kept": True,
            "elapsed_ms": round((time.time() - r1_t0) * 1000, 1),
        },
    }]

    best_cfg = copy.deepcopy(r1_cfg)
    best_fused = r1_fused
    best_dispatch = r1_dispatch
    cur_cfg = copy.deepcopy(r1_cfg)
    cur_dispatch = r1_dispatch

    # ---------- Round 2..N: 고정 베이스 위 자율 조정 레이어 ----------
    if eff_allow_tuning and eff_max_rounds > 0:
        for tune_idx in range(1, eff_max_rounds + 1):
            # 이미 충분한 품질(ok + 동시충족 필요 시 충족 + 결과 3건 이상)이면 불필요한 조정 중단
            if (best_fused["status"] == "ok"
                    and (not cur_dispatch["require_all"] or best_fused["both_hits"] > 0)
                    and len(best_fused["results"]) >= min(3, eff_top_k)):
                break

            rt0 = time.time()
            next_cfg = copy.deepcopy(cur_cfg)
            adjustments = []
            diagnosis_bits = []
            need_redispatch = False
            use_scene_fallback = False
            force_merge_mem = merge_mem

            # 1) 교차 조건(소리+장면) 미충족 → merge_gap 자율 확장
            if (cur_dispatch["require_all"] and best_fused["both_hits"] == 0
                    and "merge_gap" in allowed and next_cfg["merge_gap"] < 20.0):
                old_gap = next_cfg["merge_gap"]
                new_gap = 12.0 if old_gap < 12.0 else 20.0
                next_cfg["merge_gap"] = new_gap
                diagnosis_bits.append(f"소리+장면 동시 충족 구간이 0건(현재 병합 폭 {old_gap:.0f}초)")
                adjustments.append({
                    "param": "merge_gap",
                    "label": PARAM_LABEL["merge_gap"],
                    "before": old_gap,
                    "after": new_gap,
                    "reason": "인접한 소리와 장면 근거가 하나의 클러스터로 결합되도록 병합 폭 확장",
                })

            # 2) 일부 경로 빈약 / 다른 경로 유효 → 유효 경로 가중치 상향
            if "route_weight" in allowed:
                hit_by_type = {}
                for pack in cur_dispatch["combined_routes"].values():
                    rt = pack["route_type"]
                    hit_by_type[rt] = hit_by_type.get(rt, 0) + len(pack["res"].get("results") or [])
                productive = [rt for rt, n in hit_by_type.items() if n > 0]
                empty = [rt for rt, n in hit_by_type.items() if n == 0]
                if productive and empty:
                    for rt in productive:
                        old_w = round(float(next_cfg["route_weights"].get(rt, 1.0)), 2)
                        new_w = round(min(1.6, old_w + 0.3), 2)
                        if new_w != old_w:
                            next_cfg["route_weights"][rt] = new_w
                            adjustments.append({
                                "param": f"route_weights.{rt}",
                                "label": f"{router.ROUTE_LABEL.get(rt, rt)} 가중치",
                                "before": old_w,
                                "after": new_w,
                                "reason": f"빈 경로({', '.join(empty)}) 대신 근거가 나온 경로 비중 강화",
                            })
                    diagnosis_bits.append(f"일부 경로({', '.join(empty)}) 무응답으로 유효 경로({', '.join(productive)}) 강화")

            # 3) 결과가 적거나 no_match → 장면 자유 묘사 보완 / 엄격 동시충족 완화 / 기억 병합
            if best_fused["status"] != "ok" and "fallback_widen" in allowed:
                if next_cfg["require_all_strict"] and cur_dispatch["require_all"] and best_fused["both_hits"] == 0 and tune_idx >= 2:
                    next_cfg["require_all_strict"] = False
                    diagnosis_bits.append("확장 병합 후에도 동시 충족 구간 부재")
                    adjustments.append({
                        "param": "require_all_strict",
                        "label": PARAM_LABEL["require_all_strict"],
                        "before": True,
                        "after": False,
                        "reason": "엄격 교차를 가중 합집합으로 완화하되 '확인 필요' 표시는 유지",
                    })
                elif len(best_fused["results"]) < 2 and "scene_text" not in {p["route_type"] for p in cur_dispatch["combined_routes"].values()}:
                    use_scene_fallback = True
                    need_redispatch = True
                    diagnosis_bits.append(f"유효 후보 부족({len(best_fused['results'])}건) → 시각 자유 묘사 보완 탐색 추가")
                    adjustments.append({
                        "param": "route_weights.scene_text",
                        "label": "장면 자유 묘사 보완 탐색",
                        "before": "미사용",
                        "after": f"활성(가중치 {next_cfg['route_weights']['scene_text']})",
                        "reason": "텍스트·태그에 잡히지 않은 시각 후보 보완",
                    })

            if memory_ctx["clips"] and not force_merge_mem and len(best_fused["results"]) < 3 and "memory_context" in allowed:
                force_merge_mem = True
                diagnosis_bits.append("실시간 후보가 적어 선택한 이전 작업 기억을 결과 묶음에 병합")
                adjustments.append({
                    "param": "memory_context",
                    "label": "이전 작업 기억 병합",
                    "before": "연계 가점만",
                    "after": f"기억 {len(memory_ctx['clips'])}구간 합류",
                    "reason": "이전 작업에서 검증한 구간을 통합 작업 후보에 포함",
                })

            if not adjustments:
                break

            cand_dispatch = (
                _dispatch_workers(con, clauses, next_cfg, eff_top_k, eff_scope, include_scene_text_fallback=use_scene_fallback)
                if need_redispatch else cur_dispatch
            )
            # 가중치 변경 반영
            for pack in cand_dispatch["combined_routes"].values():
                pack["weight"] = float(next_cfg["route_weights"].get(pack["route_type"], pack["weight"]))

            cand_fused = _fuse_with_config(
                con, cand_dispatch, next_cfg, eff_top_k,
                memory_ctx=memory_ctx, merge_memory_items=force_merge_mem,
                provenance_tag=f"자율 조정 {tune_idx}회차 (기준: {base['name']})",
            )
            improved = _better(cand_fused, best_fused)
            rounds.append({
                "round_no": tune_idx + 1,
                "phase": f"자율 조정 {tune_idx}회차",
                "diagnosis": " · ".join(diagnosis_bits),
                "adjustments": adjustments,
                "workers": cand_dispatch["worker_traces"] if need_redispatch else [],
                "outcome": {
                    "status": cand_fused["status"],
                    "n_results": len(cand_fused["results"]),
                    "multi_hits": cand_fused["multi_hits"],
                    "both_hits": cand_fused["both_hits"],
                    "top_score": cand_fused["top_score"],
                    "improved": improved,
                    "kept": improved,
                    "guardrail": "" if improved else "개선 효과 없음 → 이전 최적(고정 베이스) 결과 유지",
                    "elapsed_ms": round((time.time() - rt0) * 1000, 1),
                },
            })
            cur_cfg = next_cfg
            cur_dispatch = cand_dispatch
            if improved:
                best_cfg = copy.deepcopy(next_cfg)
                best_fused = cand_fused
                best_dispatch = cand_dispatch

    elapsed_ms = round((time.time() - t0) * 1000, 1)
    config_diff = diff_configs(base_cfg, best_cfg)
    tuned_applied = any(d["changed"] for d in config_diff)

    final_res = {
        "query": clean_goal,
        "mode": "agent",
        "agent_mode": mode,
        "status": best_fused["status"],
        "results": best_fused["results"],
        "tokens": best_fused["tokens"],
        "elapsed_ms": elapsed_ms,
        "base": {
            "base_id": base["base_id"],
            "name": base["name"],
            "short_hash": base["fingerprint"].get("short_hash", "-"),
            "drift": drift,
        },
        "plan": {
            "kind": "agent",
            "clauses": clauses,
            "clause_plans": best_dispatch["clause_plans"],
            "exclude_sound": best_dispatch["exclude_sounds"],
            "excluded_by_sound": best_fused["excluded_by_sound"],
            "require_all": best_dispatch["require_all"],
            "tuned_applied": tuned_applied,
            "rounds_count": len(rounds),
            "config_diff": config_diff,
            "memory_records": memory_ctx["records"],
            "asset_hits": [
                {"asset_id": h["asset_id"], "title": h["title"], "kind": h["kind"], "why": h["why"]}
                for h in best_dispatch["asset_hits"]
            ],
        },
        "rounds": rounds,
        "base_config": base_cfg,
        "final_config": best_cfg,
    }
    evidence_rows = extract_evidence_rows(
        final_res,
        source_label=f"위임 에이전트 ({'자율 조정 적용' if tuned_applied else '프로즌 베이스 유지'})",
    )
    final_res["evidence_rows"] = evidence_rows

    # 작업 기록 저장 + agent_run 영수증 저장
    wh = record_work(
        con,
        kind="agent",
        title=f"[위임] {clean_goal[:90]}",
        query=clean_goal,
        res=final_res,
        scope_ids=eff_scope or [],
        base_id=base["base_id"],
        pinned=False,
        note=(f"프로즌 베이스 '{base['name']}' · "
              + (f"자율 조정 {len(rounds) - 1}회" if tuned_applied else "기준 유지")
              + (f" · 기억 {len(memory_ctx['records'])}건 적용" if memory_ctx["records"] else "")),
        plan=final_res["plan"],
        evidence=evidence_rows,
        dedupe_sec=0,
    )

    cur = con.execute(
        "INSERT INTO agent_run(base_id, hist_id, goal, mode, status, applied_memory_ids_json, drift_json, "
        "base_config_json, final_config_json, rounds_json, results_json, elapsed_ms) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            base["base_id"],
            wh["hist_id"],
            clean_goal,
            mode,
            final_res["status"],
            _json_dumps([r["hist_id"] for r in memory_ctx["records"]]),
            _json_dumps(drift),
            _json_dumps(base_cfg),
            _json_dumps(best_cfg),
            _json_dumps(rounds),
            _json_dumps(evidence_rows),
            elapsed_ms,
        ),
    )
    con.commit()
    final_res["agent_run_id"] = cur.lastrowid
    final_res["hist_id"] = wh["hist_id"]
    return final_res


def _hydrate_agent_run(row):
    if not row:
        return None
    d = dict(row)
    d["applied_memory_ids"] = _json_loads(d.get("applied_memory_ids_json"), [])
    d["drift"] = _json_loads(d.get("drift_json"), {})
    d["base_config"] = _json_loads(d.get("base_config_json"), DEFAULT_BASE_CONFIG)
    d["final_config"] = _json_loads(d.get("final_config_json"), DEFAULT_BASE_CONFIG)
    d["rounds"] = _json_loads(d.get("rounds_json"), [])
    d["results_evidence"] = _json_loads(d.get("results_json"), [])
    d["config_diff"] = diff_configs(d["base_config"], d["final_config"])
    d["applied_to_workspace"] = bool(d.get("applied_to_workspace"))
    return d


def list_agent_runs(con, limit=30):
    rows = con.execute(
        "SELECT a.*, b.name AS base_name FROM agent_run a "
        "LEFT JOIN frozen_base b ON b.base_id = a.base_id "
        "ORDER BY a.agent_run_id DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [_hydrate_agent_run(r) for r in rows]


def get_agent_run(con, agent_run_id):
    row = con.execute(
        "SELECT a.*, b.name AS base_name FROM agent_run a "
        "LEFT JOIN frozen_base b ON b.base_id = a.base_id "
        "WHERE a.agent_run_id=?",
        (int(agent_run_id),),
    ).fetchone()
    return _hydrate_agent_run(row)


def mark_agent_run_applied(con, agent_run_id, note=""):
    """위임 에이전트 결과를 통합 작업(바구니/기억함)에 적용 완료로 표시하고 적용 이력을 남긴다."""
    run = get_agent_run(con, agent_run_id)
    if not run:
        return None
    con.execute("UPDATE agent_run SET applied_to_workspace=1 WHERE agent_run_id=?", (int(agent_run_id),))
    if run.get("hist_id"):
        toggle_pin_work(con, run["hist_id"], pinned=True, note=note or f"통합 작업 적용 완료 (실행 #{agent_run_id})")
    con.commit()
    return get_agent_run(con, agent_run_id)
