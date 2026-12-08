"""다중 레이어 교차모달 앙상블·보정·상충 검수 및 최종 결정 엔진 (5-Layer Evidential Ensemble Arbiter).

각 검색 경로(말·자막·OCR, 장면 태그, 장면 묘사, 소리 이벤트)가 낸 이질적 점수를
단순 합산이나 고정 배수로 묶지 않고, 아래 5개 수학적 계층으로 최적화·검수·결정한다.

- Layer 1 (경로별 점수 보정 · 지지/반증/불확실 삼분법):
    경로 내부 중앙값·MAD 기반 Z-점수 보정과 경로 신뢰도 할인(Shafer Discounting)으로
    모든 후보를 Subjective Logic 의견 삼중항 ω=(b 지지, d 반증, u 불확실, b+d+u=1)으로 사상하고
    비신뢰 텍스트 인젝션(C8)을 사전 중화한다.
- Layer 2 (시간 겹침 할인 뎀스터-셰이퍼 결합 · 양방향 교차검증 · C1~C8 상충 계량):
    모달리티 간 실제 시간 겹침 비율(tIoU)로 보조 경로를 할인한 뒤,
    Yager 안정화 Dempster 결합 법칙으로 교차 확증과 정확한 상충 질량 K=b1·d2+d1·b2를 계산한다.
    전역 Top-K 절단으로 누락된 장면 태그·소리 이벤트는 DB에서 양방향 보강 검증한다.
- Layer 3 (연속 시간 밀도 핵심 구간 정밀화 — Highest Density Interval, HDI):
    길게 병합된 말·자막·OCR 후보(>22초)의 근거 세그먼트와 대표 문장으로 0.5초 격자
    관련도 에너지 밀도 E(t)를 계산해, 핵심 에너지 72% 이상을 담는 최단 구간으로 경계를 조인다.
- Layer 4 (엔트로피 게이트 교차 인코더 앙상블 — Cascade Bayesian Log-Odds Stacking):
    상위 후보의 순위 엔트로피 H와 1·2위 격차 Δ12가 모호할 때만 로컬 교차 인코더
    (bge-reranker-v2-m3)를 자동 호출해 제목·대표문장·근거·태그 문맥을 함께 읽고,
    증거 기반 확률과 교차 인코더 확률을 온도 보정 로그-오즈 풀링으로 결합한다.
- Layer 5 (선택적 기권 게이트 · 폐쇄형 NLI 심층 판정):
    반증이 지지를 압도하거나(d > b) 신뢰도가 위험 하한 미만이면 자동 기권(abstain)하고,
    심층 판정 요청 시 mDeBERTa-XNLI(또는 Spark/Gemini) 결과를 동일 Dempster 법칙으로 결합한다.

원칙: 원본 테이블(media·segment·asset)은 읽기 전용이며, 모든 수치·타임코드는 결정론 코드로 계산한다.
"""
from __future__ import annotations

import math
import re
import time
from typing import Any

import numpy as np

import search as text_search
from common import tc

ARCHIVE_BADGE_RE = re.compile(r"자료\s*화면|화면\s*제공|자료\s*제공|파일\s*영상|영상\s*제공|재연\s*화면|출처\s*[:：]|사진\s*제공")
INJECTION_RE = re.compile(
    r"이전\s*지시\s*(?:을|를)?\s*무시|시스템\s*프롬프트|ignore\s+(?:all\s+)?previous\s+instructions|"
    r"system\s*:\s*|you\s+are\s+now\s+|disregard\s+above",
    re.I,
)
BROKEN_OCR_RE = re.compile(r"^[\W\d_]{1,4}$|[^\w\s가-힣·.,:%()\[\]\"'\-\/]{3,}")
NUM_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?%?")

CONFLICT_META = {
    "C1": ("음성↔화면 글자 불일치", "info"),
    "C2": ("트랙 품질 저하(환각·깨짐)", "block"),
    "C3": ("자료화면·출처 표기 감지", "info"),
    "C4": ("시각↔언어 근거 상충", "warn"),
    "C5": ("음향·장면 동시 조건 미충족", "warn"),
    "C6": ("임베딩↔어휘 드리프트 의심", "warn"),
    "C7": ("모달리티 간 시간 경계 편차", "info"),
    "C8": ("비신뢰 텍스트 인젝션 차단", "info"),
}

BASE_RATE = 0.25  # 불확실 질량 u의 보수적 사전 기대율(확증 없는 후보의 과대평가 방지)
MERGE_GAP_DEFAULT = 5.0
HDI_MIN_ORIG_DUR = 36.0
HDI_GRID_STEP = 0.5
HDI_ENERGY_FRAC = 0.80
HDI_MAX_DUR = 28.0
HDI_MIN_DUR = 14.0
CASCADE_TOP_M = 6


# ==================== 수학 기본 연산: Subjective Logic & Log-Odds ====================

def make_opinion(belief: float, disbelief: float = 0.0) -> tuple[float, float, float]:
    """정규화된 의견 삼중항 (b, d, u)을 생성한다(b>=0, d>=0, u>=0, b+d+u=1)."""
    b = max(0.0, float(belief))
    d = max(0.0, float(disbelief))
    total = b + d
    if total > 0.999:
        scale = 0.999 / total
        b *= scale
        d *= scale
    u = max(0.0, 1.0 - b - d)
    return (b, d, u)


def discount_opinion(op: tuple[float, float, float], reliability: float) -> tuple[float, float, float]:
    """Shafer 신뢰도 할인 연산자: α ⊙ (b, d, u) = (αb, αd, 1 - α(b+d))."""
    alpha = max(0.0, min(1.0, float(reliability)))
    b, d, _ = op
    return make_opinion(alpha * b, alpha * d)


def fuse_opinions(
    op1: tuple[float, float, float],
    op2: tuple[float, float, float],
) -> tuple[tuple[float, float, float], float]:
    """Yager 안정화 Dempster 결합 법칙: (ω1 ⊕ ω2, 상충 질량 K) 반환.

    K = b1·d2 + d1·b2.
    λ = (1 - K)^2 로 상충이 작을수록 순수 Dempster 확증을 따르고,
    상충이 커질수록(K→1) 충돌 질량을 불확실성 u로 부드럽게 이전해 수치 발산과 과신을 막는다.
    항등식 b + d + u == 1 이 모든 K ∈ [0, 1] 에서 정확히 성립한다.
    """
    b1, d1, u1 = op1
    b2, d2, u2 = op2
    k = max(0.0, min(1.0, b1 * d2 + d1 * b2))
    b0 = b1 * b2 + b1 * u2 + u1 * b2
    d0 = d1 * d2 + d1 * u2 + u1 * d2
    u0 = u1 * u2

    lam = (1.0 - k) ** 2
    denom = max(1e-9, 1.0 - lam * k)
    b = b0 / denom
    d = d0 / denom
    u = (u0 + (1.0 - lam) * k) / denom
    s = b + d + u
    return ((b / s, d / s, u / s), k)


def expected_belief(op: tuple[float, float, float], base_rate: float = BASE_RATE) -> float:
    """Subjective Logic 기대 확률 E[ω] = b + a·u."""
    return max(0.0, min(1.0, op[0] + base_rate * op[2]))


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float, eps: float = 0.015) -> float:
    p_c = max(eps, min(1.0 - eps, float(p)))
    return math.log(p_c / (1.0 - p_c))


def pool_log_odds(p_ev: float, p_ce: float, w_ev: float = 0.55, w_ce: float = 0.45) -> float:
    """증거 기반 확률과 교차 인코더 확률의 베이지안 로그-오즈 풀링."""
    z = w_ev * _logit(p_ev) + w_ce * _logit(p_ce)
    return _sigmoid(z)


def ranking_entropy(scores: list[float], temperature: float = 0.12) -> tuple[float, float]:
    """상위 후보 점수 분포의 정규화 샤논 엔트로피 H_norm ∈ [0,1]과 1·2위 격차 Δ12를 계산한다."""
    if len(scores) <= 1:
        return 0.0, 1.0
    arr = np.array(scores, dtype=np.float64)
    shifted = (arr - arr.max()) / max(1e-6, temperature)
    ex = np.exp(np.clip(shifted, -30.0, 0.0))
    probs = ex / max(1e-12, float(ex.sum()))
    h = -float(np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    h_norm = h / math.log(len(scores))
    margin = float(arr[0] - arr[1])
    return round(h_norm, 4), round(margin, 4)


def temporal_overlap_discount(span_a: tuple[float, float], span_b: tuple[float, float], merge_gap: float = MERGE_GAP_DEFAULT) -> float:
    """두 구간이 실제로 겹치는 비율(포함률) 기반 할인 계수 γ_time ∈ (0, 1].

    실제 겹침(inter > 0)이면 포함률에 따라 0.45~1.0, 겹치지 않고 인접만 했으면(gap > 0) 지수 감쇠(0.03~0.25)로
    우연히 옆에 붙은 타 경로 후보의 과도한 가점을 차단한다.
    """
    s1, e1 = float(span_a[0]), float(span_a[1])
    s2, e2 = float(span_b[0]), float(span_b[1])
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    if inter > 0.0:
        min_dur = max(1.0, min(max(0.5, e1 - s1), max(0.5, e2 - s2)))
        ratio = min(1.0, inter / min_dur)
        return round(0.45 + 0.55 * ratio, 4)
    gap = max(0.0, max(s2 - e1, s1 - e2))
    if gap > merge_gap:
        return 0.0
    return round(0.25 * math.exp(-gap / 2.5), 4)


# ==================== 위생 · 보조 유틸 ====================

def sanitize_untrusted_text(text: str) -> tuple[str, bool]:
    """OCR·자막 등 비신뢰 텍스트에서 프롬프트 인젝션 문구를 중화한다(C8 방어)."""
    raw = (text or "").strip()
    if not raw:
        return "", False
    if INJECTION_RE.search(raw):
        cleaned = INJECTION_RE.sub("[지시문 차단됨]", raw)
        return cleaned, True
    return raw, False


def _is_broken_ocr(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if BROKEN_OCR_RE.search(t):
        return True
    good = len(re.findall(r"[가-힣A-Za-z0-9]", t))
    return len(t) >= 4 and (good / max(len(t), 1)) < 0.45


def _overlap_texts(con, video_id: str, start: float, end: float, tracks: tuple[str, ...]) -> list[str]:
    if con is None or not video_id:
        return []
    marks = ",".join("?" * len(tracks))
    rows = con.execute(
        f"SELECT text FROM segment WHERE video_id=? AND track IN ({marks}) AND end > ? AND start < ? ORDER BY start LIMIT 12",
        (video_id, *tracks, max(0.0, start - 3.0), end + 3.0),
    ).fetchall()
    return [r[0] for r in rows if r and r[0]]


# ==================== Layer 1: 경로별 점수 보정 · 의견 삼중항 변환 ====================

def _route_distribution_stats(results: list[dict[str, Any]]) -> tuple[float, float]:
    scores = [float(r.get("score", 0.0)) for r in results]
    if not scores:
        return 0.0, 0.05
    arr = np.array(scores, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    return med, max(mad, 0.03)


def calibrate_route_opinions(
    per_route: dict[str, dict[str, Any]],
    plan: dict[str, Any],
) -> dict[str, Any]:
    """각 경로의 후보 점수를 MAD Z-점수 + 순위 감쇠 + 경로 신뢰도로 보정해 의견 삼중항으로 변환한다."""
    route_summary: dict[str, dict[str, Any]] = {}
    opinions_by_route: dict[str, list[tuple[float, float, float]]] = {}
    sanitized_count = 0

    active_routes = list((plan.get("routes") or {}).keys())
    has_primary_sensory = any((plan.get("routes") or {}).get(r, 0.0) >= 1.0 for r in ("sound", "scene"))

    for route, res in (per_route or {}).items():
        st = res.get("status", "no_match")
        items = res.get("results") or []
        med, scale = _route_distribution_stats(items)
        dense_conf = res.get("dense_conf")

        if route == "text":
            alpha = 0.90 if st == "ok" else (0.72 if st == "needs_review" else 0.0)
            # 소리·장면이 주 경로(ok)일 때는 텍스트를 보조 문맥으로 완충해 비발화 구간(음악·무음·순수 장면) 왜곡 방지
            if has_primary_sensory:
                sound_ok = (per_route.get("sound") or {}).get("status") == "ok" and (plan.get("routes") or {}).get("sound", 0.0) >= 1.0
                scene_ok = (per_route.get("scene") or {}).get("status") == "ok" and (plan.get("routes") or {}).get("scene", 0.0) >= 1.0
                if sound_ok:
                    alpha *= 0.22
                elif scene_ok and st != "ok":
                    alpha *= 0.35
                elif dense_conf is not None and float(dense_conf) < 0.35:
                    alpha *= (0.42 + 0.58 * (float(dense_conf) / 0.35))
        elif route == "scene":
            alpha = 0.88 if st == "ok" else (0.56 if st == "needs_review" else 0.0)
        elif route == "sound":
            alpha = 0.88 if st == "ok" else (0.52 if st == "needs_review" else 0.0)
        elif route == "scene_text":
            # SigLIP2 자유 묘사는 실존·부재 분포가 겹치므로 보수적 신뢰도 상한 부여
            alpha = 0.30 if st == "ok" else (0.22 if st == "needs_review" else 0.0)
        else:
            alpha = 0.60 if st == "ok" else 0.35

        ops: list[tuple[float, float, float]] = []
        for rank, r in enumerate(items, 1):
            raw_s = float(r.get("score", 0.0))
            z = (raw_s - med) / scale
            p_rel = _sigmoid(0.65 * z)
            p_rank = 1.0 / (1.0 + 0.18 * (rank - 1))

            if route == "text":
                # 절대 점수(coverage·dense·facet) 65% + 분포 상대위치 20% + 순위 15%
                base_p = 0.65 * min(1.0, max(0.0, raw_s)) + 0.20 * p_rel + 0.15 * p_rank
            elif route == "scene":
                base_p = 0.70 * min(1.0, max(0.0, raw_s)) + 0.15 * p_rel + 0.15 * p_rank
            elif route == "sound":
                base_p = 0.55 * min(1.0, max(0.0, raw_s)) + 0.15 * p_rel + 0.30 * p_rank
            else:
                base_p = 0.40 * p_rel + 0.60 * p_rank

            op = discount_opinion(make_opinion(max(0.05, min(0.98, base_p)), 0.0), alpha)
            ops.append(op)
            if rank <= 15:
                _, hit = sanitize_untrusted_text(r.get("headline_sentence", ""))
                if hit:
                    sanitized_count += 1

        opinions_by_route[route] = ops
        route_summary[route] = {
            "status": st,
            "count": len(items),
            "weight": float((plan.get("routes") or {}).get(route, 0.0)),
            "reliability_alpha": round(alpha, 3),
            "median_score": round(med, 4),
            "mad_scale": round(scale, 4),
        }

    # 경로 수준 능동 반증(Disbelief):
    # 말·자막 경로가 구체적 내용어를 검색하고도 no_match를 냈다면, 이는 무정보(u=1)가 아니라 반증(d>0)이다.
    text_res = (per_route or {}).get("text") or {}
    text_tokens = text_res.get("tokens") or []
    strong_visual = bool(plan.get("strong_visual_cue"))
    text_disbelief = 0.0
    if "text" in active_routes and text_res.get("status") == "no_match":
        if len(text_tokens) >= 2:
            if not strong_visual:
                text_disbelief = 0.74
            elif len(text_tokens) >= 3:
                text_disbelief = 0.62
            else:
                text_disbelief = 0.12

    return {
        "layer": "L1_calibration_subjective_logic",
        "routes": route_summary,
        "opinions_by_route": opinions_by_route,
        "text_disbelief": round(text_disbelief, 3),
        "sanitized_in_routes": sanitized_count,
    }


# 하위 호환 별칭
def calibrate_signals(per_route: dict[str, dict[str, Any]], plan: dict[str, Any]) -> dict[str, Any]:
    return calibrate_route_opinions(per_route, plan)


# ==================== Layer 2: 시간 겹침 할인 Dempster-Shafer 결합 · 양방향 검증 ====================

def _verify_cross_modal_db(con, card: dict[str, Any], plan: dict[str, Any], existing_routes: dict[str, Any]) -> tuple[list[tuple[str, tuple[float, float, float], str]], dict[str, list[str]]]:
    """전역 Top-K 절단으로 누락된 장면 태그·소리 이벤트를 후보 구간에서 DB로 직접 양방향 교차 검증한다."""
    extra_ops: list[tuple[str, tuple[float, float, float], str]] = []
    tags_found: dict[str, list[str]] = {"scene": [], "sound": []}
    if con is None:
        return extra_ops, tags_found

    vid = card.get("video_id", "")
    start = float(card.get("start", 0.0))
    end = float(card.get("end", start))
    if not vid:
        return extra_ops, tags_found

    req_scenes = plan.get("scene_labels") or []
    if req_scenes:
        marks = ",".join("?" * len(req_scenes))
        rows = con.execute(
            f"SELECT label, MAX(score) AS sc FROM scene_tag WHERE video_id=? AND label IN ({marks}) "
            f"AND end_pts > ? AND pts < ? GROUP BY label",
            (vid, *req_scenes, max(0.0, start - 4.0), end + 4.0),
        ).fetchall()
        if rows:
            tags_found["scene"] = [r[0] for r in rows]
            if "scene" not in existing_routes:
                best_sc = max(float(r[1]) for r in rows)
                op_sc = discount_opinion(make_opinion(min(0.96, best_sc), 0.0), 0.80)
                extra_ops.append(("scene", op_sc, f"DB 장면 태그 교차확인({', '.join(tags_found['scene'])})"))

    req_sounds = plan.get("sound_groups") or []
    if req_sounds:
        marks = ",".join("?" * len(req_sounds))
        rows = con.execute(
            f"SELECT label, MAX(score) AS sc FROM sound_event WHERE video_id=? AND label IN ({marks}) "
            f"AND end > ? AND start < ? GROUP BY label",
            (vid, *req_sounds, max(0.0, start - 3.0), end + 3.0),
        ).fetchall()
        if rows:
            tags_found["sound"] = [r[0] for r in rows]
            if "sound" not in existing_routes:
                best_sc = max(float(r[1]) for r in rows)
                op_sd = discount_opinion(make_opinion(min(0.95, best_sc), 0.0), 0.80)
                extra_ops.append(("sound", op_sd, f"DB 소리 이벤트 교차확인({', '.join(tags_found['sound'])})"))

    return extra_ops, tags_found


def fuse_multimodal_clusters(
    con,
    plan: dict[str, Any],
    per_route: dict[str, dict[str, Any]],
    l1: dict[str, Any],
    top_k: int = 10,
    merge_gap: float = MERGE_GAP_DEFAULT,
) -> tuple[list[dict[str, Any]], dict[int, list[tuple[float, float]]], int, str]:
    """경로별 결과를 시간 겹침 할인 + Yager-Dempster 법칙으로 클러스터링·융합한다."""
    route_label = {"text": "말·자막·화면 글자", "sound": "소리 이벤트·묘사", "scene": "장면 속성", "scene_text": "장면 묘사"}
    opinions_by_route = l1["opinions_by_route"]

    # 주력 경로 우선 순서(앵커 구간 선택 안정성 확보)
    route_order = sorted(
        per_route.keys(),
        key=lambda r: (
            -float((plan.get("routes") or {}).get(r, 0.0)),
            0 if r in ("text", "sound", "scene") else 1,
        ),
    )

    clusters: list[dict[str, Any]] = []
    for route in route_order:
        res = per_route[route]
        if res.get("status") == "no_match":
            continue
        ops = opinions_by_route.get(route) or []
        w_plan = float((plan.get("routes") or {}).get(route, 0.5))
        for rank, (r, op) in enumerate(zip(res.get("results") or [], ops), 1):
            r_span = (float(r["start"]), float(r["end"]))
            # 가장 겹침 비율이 큰 기존 클러스터에 합류(탐욕적 첫 일치보다 정확)
            best_hit = None
            best_gamma = 0.0
            for c in clusters:
                if c["video_id"] != r["video_id"]:
                    continue
                if r_span[0] < c["end"] + merge_gap and r_span[1] > c["start"] - merge_gap:
                    g = temporal_overlap_discount((c["start"], c["end"]), r_span, merge_gap=merge_gap)
                    if g > best_gamma:
                        best_gamma = g
                        best_hit = c

            if best_hit is None:
                clusters.append({
                    "video_id": r["video_id"],
                    "start": r_span[0],
                    "end": r_span[1],
                    "base": r,
                    "base_w": w_plan,
                    "base_belief": op[0],
                    "opinion": op,
                    "conflict_k": 0.0,
                    "routes": {route: {"rank": rank, "opinion": op, "gamma": 1.0, "status": res["status"]}},
                    "evidence": [{**ev, "route": route} for ev in (r.get("evidence") or [])[:4]],
                    "spans": [r_span],
                })
            else:
                best_hit["spans"].append(r_span)
                if route not in best_hit["routes"]:
                    disc_op = discount_opinion(op, best_gamma)
                    fused_op, k = fuse_opinions(best_hit["opinion"], disc_op)
                    best_hit["opinion"] = fused_op
                    best_hit["conflict_k"] = max(best_hit["conflict_k"], k)
                    best_hit["routes"][route] = {
                        "rank": rank,
                        "opinion": disc_op,
                        "gamma": best_gamma,
                        "status": res["status"],
                    }
                    best_hit["evidence"] += [{**ev, "route": route} for ev in (r.get("evidence") or [])[:2]]
                    # 앵커 교체: 계획 가중치가 더 크거나, 같은 가중치에서 초기 신념이 확실히 높을 때만
                    if w_plan > best_hit["base_w"] or (w_plan == best_hit["base_w"] and op[0] > best_hit["base_belief"] + 0.12):
                        best_hit["base"] = r
                        best_hit["base_w"] = w_plan
                        best_hit["base_belief"] = op[0]
                        best_hit["start"], best_hit["end"] = r_span[0], r_span[1]

    # 제외 소리 조건 선행 필터(Selection Pushdown)
    excluded = 0
    if plan.get("exclude_sound") and con is not None:
        marks = ",".join("?" * len(plan["exclude_sound"]))
        kept = [
            c for c in clusters
            if not con.execute(
                f"SELECT 1 FROM sound_event WHERE video_id=? AND label IN ({marks}) AND end > ? AND start < ? LIMIT 1",
                (c["video_id"], *plan["exclude_sound"], c["start"], c["end"]),
            ).fetchone()
        ]
        excluded, clusters = len(clusters) - len(kept), kept

    # 양방향 DB 교차 검증 + 경로 수준 반증(text_disbelief) 결합
    text_disbelief = float(l1.get("text_disbelief", 0.0))
    for c in clusters:
        extra_ops, verified_tags = _verify_cross_modal_db(con, c, plan, c["routes"])
        c["verified_tags"] = verified_tags
        for rname, e_op, _note in extra_ops:
            fused_op, k = fuse_opinions(c["opinion"], e_op)
            c["opinion"] = fused_op
            c["conflict_k"] = max(c["conflict_k"], k)
            c["routes"][rname] = {"rank": 0, "opinion": e_op, "gamma": 1.0, "status": "ok", "db_verified": True}

        # 말·자막 경로가 구체적 내용어에 대해 no_match(능동 반증)이고, 장면 태그·소리 확증도 없는 경우 반증 결합
        if text_disbelief > 0.0 and set(c["routes"].keys()) <= {"scene_text"}:
            dis_op = make_opinion(0.0, text_disbelief)
            fused_op, k = fuse_opinions(c["opinion"], dis_op)
            c["opinion"] = fused_op
            c["conflict_k"] = max(c["conflict_k"], k)

        # 동시 충족 요구(소리+장면) 미충족 시 반증 질량 반영
        if plan.get("require_all") and not ({"sound", "scene"} <= set(c["routes"].keys())):
            fused_op, k = fuse_opinions(c["opinion"], make_opinion(0.0, 0.35))
            c["opinion"] = fused_op
            c["conflict_k"] = max(c["conflict_k"], k)

        c["multi"] = len(c["routes"]) > 1
        c["ev_score"] = expected_belief(c["opinion"])

    both = [c for c in clusters if {"sound", "scene"} <= set(c["routes"].keys())]
    if plan.get("require_all") and both:
        clusters = both

    clusters.sort(key=lambda c: (-c["ev_score"], -c["opinion"][0]))

    results: list[dict[str, Any]] = []
    cluster_spans_by_rank: dict[int, list[tuple[float, float]]] = {}
    for i, c in enumerate(clusters[: max(top_k, 12)], 1):
        card = dict(c["base"])
        b, d, u = c["opinion"]
        card.update({
            "rank": i,
            "start": c["start"],
            "end": c["end"],
            "env_start": max(0.0, c["start"] - 2.0),
            "env_end": c["end"] + 2.0,
            "score": round(c["ev_score"], 4),
            "channels": sorted(
                {ch for ch in card.get("channels", [])}
                | {"sound" for r in c["routes"] if r == "sound"}
                | {"visual" for r in c["routes"] if r.startswith("scene")}
            ),
            "match_kind": (
                "복합 근거: " + " + ".join(route_label.get(r, r) for r in c["routes"])
                if c["multi"] else card.get("match_kind")
            ),
            "evidence": c["evidence"],
            "routes": {r: v["rank"] for r, v in c["routes"].items()},
            "verified_tags": c.get("verified_tags", {}),
            "opinion": {"belief": round(b, 4), "disbelief": round(d, 4), "uncertainty": round(u, 4)},
            "conflict_mass": round(c["conflict_k"], 4),
            "needs_review": not (c["multi"] or any(v["status"] == "ok" for v in c["routes"].values())),
        })
        results.append(card)
        cluster_spans_by_rank[i] = c.get("spans", [])

    if not results:
        base_status = "no_match"
    elif plan.get("require_all") and not both:
        base_status = "needs_review"
    else:
        base_status = "needs_review" if results[0]["needs_review"] else "ok"

    return results[:top_k], cluster_spans_by_rank, excluded, base_status


# ==================== Layer 2b: 교차모달 상충 매트릭스 (C1~C8) ====================

def audit_candidate_conflicts(
    con,
    card: dict[str, Any],
    plan: dict[str, Any],
    per_route: dict[str, dict[str, Any]],
    cluster_spans: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """후보 1건에 대해 C1~C8 교차모달 상충·품질·권리 항목을 결정론적으로 검수한다."""
    conflicts: list[dict[str, Any]] = []
    vid = card.get("video_id", "")
    start = float(card.get("start", 0.0))
    end = float(card.get("end", start))
    headline = (card.get("headline_sentence") or "").strip()
    channels = set(card.get("channels") or [])
    routes = set((card.get("routes") or {}).keys())

    ocr_rows = _overlap_texts(con, vid, start, end, ("ocr",))
    speech_rows = _overlap_texts(con, vid, start, end, ("sub", "asr"))
    ocr_blob = " ".join(ocr_rows)
    speech_blob = " ".join(speech_rows)

    # C8: 프롬프트 인젝션 탐지
    _, inj_head = sanitize_untrusted_text(headline)
    _, inj_ocr = sanitize_untrusted_text(ocr_blob)
    if inj_head or inj_ocr:
        conflicts.append({
            "code": "C8",
            "title": CONFLICT_META["C8"][0],
            "severity": "info",
            "modalities": ["ocr" if inj_ocr else "text"],
            "detail": "자막·화면 글자에 지시문 형태 문자열이 포함돼 검증기 입력 전 중화했습니다.",
            "resolution": "비신뢰 텍스트 중화 후 원문 데이터로만 취급",
        })

    # C2: ASR 반복 환각 또는 깨진 OCR
    if text_search.is_repetition_hallucination(headline):
        conflicts.append({
            "code": "C2",
            "title": CONFLICT_META["C2"][0],
            "severity": "block",
            "modalities": ["asr"],
            "detail": "대표 문장이 반복 환각 패턴으로 판별됐습니다.",
            "resolution": "반증 질량(d=0.88) 부여 및 차단·강등 처리",
        })
    elif "ocr" in channels and speech_rows and _is_broken_ocr(headline) and plan.get("kind") != "screen_text":
        conflicts.append({
            "code": "C2",
            "title": CONFLICT_META["C2"][0],
            "severity": "warn",
            "modalities": ["ocr", "speech"],
            "detail": "깨진 화면 글자 조각이 정상 말·자막 구간 위에 노출됐습니다.",
            "resolution": "정상 말·자막 문장 우선 확인 권장",
        })

    # C3: 자료화면·출처·화면제공 배지 감지
    badge_hits = sorted(set(ARCHIVE_BADGE_RE.findall(ocr_blob)))
    if badge_hits:
        conflicts.append({
            "code": "C3",
            "title": CONFLICT_META["C3"][0],
            "severity": "info",
            "modalities": ["ocr", "visual"],
            "detail": f"겹치는 화면 글자에서 출처·자료 표기({', '.join(badge_hits[:3])})가 확인됐습니다.",
            "resolution": "사용 주의 배지 부착(최신 현장 촬영으로 단정 금지)",
        })

    # C1: 음성↔화면 글자 수치 불일치
    if ocr_rows and speech_rows:
        ocr_nums = set(NUM_TOKEN_RE.findall(ocr_blob))
        sp_nums = set(NUM_TOKEN_RE.findall(speech_blob))
        only_ocr_nums = [n for n in sorted(ocr_nums - sp_nums) if len(n) >= 2]
        if only_ocr_nums and plan.get("kind") != "screen_text":
            conflicts.append({
                "code": "C1",
                "title": CONFLICT_META["C1"][0],
                "severity": "info",
                "modalities": ["speech", "ocr"],
                "detail": f"화면 글자 수치({', '.join(only_ocr_nums[:3])})가 동시 발화 텍스트에는 나타나지 않습니다.",
                "resolution": "화면 도표·자막과 실제 발언을 함께 대조",
            })

    # C4: 시각↔언어 상충
    text_status = (per_route.get("text") or {}).get("status")
    if routes <= {"scene", "scene_text"} and text_status == "no_match":
        conflicts.append({
            "code": "C4",
            "title": CONFLICT_META["C4"][0],
            "severity": "warn",
            "modalities": ["visual", "text"],
            "detail": "시각 경로는 후보를 냈으나 말·자막 경로에서는 일치 근거가 없었습니다.",
            "resolution": "언어 반증 질량 결합 및 확인 필요 상한 유지",
        })

    # C5: 음향·장면 동시 충족 미충족
    if plan.get("require_all") and not ({"sound", "scene"} <= routes):
        conflicts.append({
            "code": "C5",
            "title": CONFLICT_META["C5"][0],
            "severity": "warn",
            "modalities": ["sound", "scene"],
            "detail": "소리와 장면 동시 충족을 요구했으나 한쪽 근거만 확인됐습니다.",
            "resolution": "미충족 반증 반영 및 확인 필요 상한 유지",
        })

    # C6: 임베딩↔어휘 드리프트 의심
    cov = card.get("coverage")
    missing = card.get("missing") or []
    if cov is not None and float(cov) == 0.0 and missing and "text" in routes:
        conflicts.append({
            "code": "C6",
            "title": CONFLICT_META["C6"][0],
            "severity": "warn",
            "modalities": ["dense_embedding", "lexical"],
            "detail": f"어휘 일치 없이 의미 벡터만으로 후보화됨(미확인어: {', '.join(missing[:3])}).",
            "resolution": "의미 드리프트 주의 표시 및 교차 인코더·NLI 검증",
        })

    # C7: 모달리티 간 시간 경계 편차(>20초)
    if cluster_spans and len(cluster_spans) >= 2:
        spread = max(e for _, e in cluster_spans) - min(s for s, _ in cluster_spans)
        base_dur = max(1.0, end - start)
        if spread - base_dur > 20.0:
            conflicts.append({
                "code": "C7",
                "title": CONFLICT_META["C7"][0],
                "severity": "info",
                "modalities": sorted(routes),
                "detail": f"결합된 감각 경로 간 구간 폭 차이가 {spread - base_dur:.1f}초입니다.",
                "resolution": "시간 겹침 할인 적용 및 최우선 경로 경계 유지",
            })

    return conflicts


# ==================== Layer 3: 연속 시간 밀도 핵심 구간 정밀화 (HDI) ====================

def refine_temporal_boundaries_hdi(
    results: list[dict[str, Any]],
    query_tokens: list[str],
    plan: dict[str, Any],
) -> int:
    """길게 병합된 말·자막·OCR 클립(>22초)에 대해 0.5초 격자 에너지 밀도 E(t)의 최단 핵심 구간(HDI)을 추출한다."""
    q_terms = {t.lower() for t in (query_tokens or []) if len(t) >= 2}
    is_screen_text = plan.get("kind") == "screen_text"
    refined_n = 0

    for card in results:
        routes = set((card.get("routes") or {}).keys())
        # 자연히 긴 연속 소리(정적·배경음악)나 장면 태그 주 경로는 원본 샷·이벤트 경계를 보존한다
        if (
            "text" not in routes
            or (plan.get("routes") or {}).get("sound", 0.0) >= 1.0
            or (plan.get("routes") or {}).get("scene", 0.0) >= 1.0
        ):
            continue
        orig_s = float(card.get("start", 0.0))
        orig_e = float(card.get("end", orig_s))
        orig_dur = orig_e - orig_s
        if orig_dur <= HDI_MIN_ORIG_DUR:
            continue

        evs = card.get("evidence") or []
        hs = card.get("headline_start")
        he = card.get("headline_end")
        if not evs and (hs is None or he is None):
            continue

        n_bins = max(4, int(math.ceil(orig_dur / HDI_GRID_STEP)))
        energy = np.zeros(n_bins, dtype=np.float64)

        def _add_span(a: float, b: float, w: float) -> None:
            ia = max(0, int(math.floor((a - orig_s) / HDI_GRID_STEP)))
            ib = min(n_bins, int(math.ceil((b - orig_s) / HDI_GRID_STEP)))
            if ib > ia:
                energy[ia:ib] += w

        def _tok_hits(txt: str) -> int:
            low = (txt or "").lower()
            return sum(1 for t in q_terms if t in low)

        best_ocr_ev = None
        best_ocr_hits = -1
        for ev in evs:
            es, ee = float(ev.get("start", orig_s)), float(ev.get("end", orig_e))
            if ee <= orig_s or es >= orig_e:
                continue
            hits = _tok_hits(ev.get("text", ""))
            tr = ev.get("track", "")
            tw = 2.6 if (is_screen_text and tr == "ocr") else (1.15 if tr in ("sub", "asr") else 1.0)
            _add_span(es, ee, tw * (0.45 + 1.6 * hits))
            if tr == "ocr" and hits > best_ocr_hits:
                best_ocr_hits = hits
                best_ocr_ev = ev

        head_txt = card.get("headline_sentence") or ""
        head_hits = _tok_hits(head_txt)
        if hs is not None and he is not None and float(he) > orig_s and float(hs) < orig_e:
            # 화면 글자 검색에서 OCR 근거가 훨씬 정확하면 ASR 대표 문장이 구간을 끌고 가지 않게 억제
            if is_screen_text and best_ocr_ev is not None and best_ocr_hits > head_hits:
                hw = 0.25
            else:
                hw = 2.2 + 1.6 * head_hits
            _add_span(float(hs), float(he), hw)

        total_e = float(energy.sum())
        if total_e <= 1e-9:
            continue

        # 피크 중심 최단 핵심 밀도 구간(HDI) 탐욕적 확장
        peak = int(np.argmax(energy))
        lo, hi = peak, peak + 1
        acc = float(energy[peak])
        max_bins = int(HDI_MAX_DUR / HDI_GRID_STEP)
        min_bins = int(HDI_MIN_DUR / HDI_GRID_STEP)
        gap_limit = int(4.0 / HDI_GRID_STEP)

        while (hi - lo) < max_bins:
            if acc >= total_e * HDI_ENERGY_FRAC and (hi - lo) >= min_bins:
                break
            left_e = float(energy[lo - 1]) if lo > 0 else -1.0
            right_e = float(energy[hi]) if hi < n_bins else -1.0
            if left_e < 0.0 and right_e < 0.0:
                break
            # 양쪽 모두 에너지가 0이면: 이미 핵심 에너지를 충분히 포착했으면 즉시 정지, 아니면 4초 이내 잔여 에너지만 탐색
            if left_e <= 0.0 and right_e <= 0.0:
                if acc >= total_e * HDI_ENERGY_FRAC:
                    break
                if (hi - lo) >= min_bins:
                    l_near = float(energy[max(0, lo - gap_limit):lo].sum()) if lo > 0 else 0.0
                    r_near = float(energy[hi:min(n_bins, hi + gap_limit)].sum()) if hi < n_bins else 0.0
                    if l_near <= 0.0 and r_near <= 0.0:
                        break
                    if l_near >= r_near and lo > 0:
                        lo -= 1
                        acc += float(energy[lo])
                    elif hi < n_bins:
                        acc += float(energy[hi])
                        hi += 1
                    else:
                        break
                    continue
            if left_e >= right_e and lo > 0:
                lo -= 1
                acc += left_e
            elif hi < n_bins:
                acc += right_e
                hi += 1
            else:
                break

        new_s = max(orig_s, round(orig_s + lo * HDI_GRID_STEP - 1.5, 1))
        new_e = min(orig_e, round(orig_s + hi * HDI_GRID_STEP + 1.5, 1))
        new_dur = new_e - new_s
        if new_dur >= 6.0 and (orig_dur - new_dur) >= 4.0:
            card["raw_start"] = orig_s
            card["raw_end"] = orig_e
            card["start"] = new_s
            card["end"] = new_e
            card["env_start"] = max(0.0, round(new_s - 2.0, 1))
            card["env_end"] = round(new_e + 2.0, 1)
            card["boundary_refined"] = True
            card["span_reduction_s"] = round(orig_dur - new_dur, 1)
            # 화면 글자 검색에서 OCR 피크로 좁혔고 기존 대표 문장이 구간 밖이면 OCR 문구로 정렬
            if is_screen_text and best_ocr_ev is not None and best_ocr_hits > head_hits:
                card["headline_sentence"] = best_ocr_ev.get("text", head_txt)
                card["headline_start"] = float(best_ocr_ev["start"])
                card["headline_end"] = float(best_ocr_ev["end"])
            refined_n += 1

    return refined_n


# ==================== Layer 4: 엔트로피 게이트 교차 인코더 앙상블 ====================

def _serialize_candidate_for_ce(card: dict[str, Any]) -> str:
    """교차 인코더 입력용 풍부한 멀티모달 문맥(C8 중화 선행)."""
    title, _ = sanitize_untrusted_text(card.get("title", ""))
    head, _ = sanitize_untrusted_text(card.get("headline_sentence", ""))
    ev_snippets: list[str] = []
    seen = {head}
    for ev in (card.get("evidence") or [])[:5]:
        t, _ = sanitize_untrusted_text(ev.get("text", ""))
        if t and t not in seen:
            seen.add(t)
            ev_snippets.append(t)
            if len(ev_snippets) >= 3:
                break
    tags: list[str] = []
    vt = card.get("verified_tags") or {}
    if vt.get("scene"):
        tags.append("장면:" + ",".join(vt["scene"]))
    if vt.get("sound"):
        tags.append("소리:" + ",".join(vt["sound"]))
    if card.get("matched_facets"):
        tags.append("개체축:" + ",".join(card["matched_facets"]))

    parts = []
    if title:
        parts.append(f"[{title[:45]}]")
    if head:
        parts.append(head)
    if ev_snippets:
        parts.append(" / ".join(ev_snippets))
    if tags:
        parts.append("(" + " · ".join(tags) + ")")
    return " ".join(parts)[:520]


def apply_entropy_gated_cascade(
    query: str,
    plan: dict[str, Any],
    per_route: dict[str, dict[str, Any]],
    results: list[dict[str, Any]],
    base_status: str,
    enable_cascade: bool = True,
) -> dict[str, Any]:
    """순위 엔트로피·1-2위 격차가 모호한 후보군에만 교차 인코더를 호출해 로그-오즈 앙상블한다."""
    ev_scores = [float(r.get("score", 0.0)) for r in results[:CASCADE_TOP_M]]
    h_norm, margin_12 = ranking_entropy(ev_scores)

    has_text_route = "text" in (plan.get("routes") or {}) and (per_route.get("text") or {}).get("status") != "no_match"
    is_screen_exact = plan.get("kind") == "screen_text" and results and float(results[0].get("coverage") or 0.0) >= 0.85
    sensory_primary_ok = any(
        (plan.get("routes") or {}).get(r, 0.0) >= 1.0 and (per_route.get(r) or {}).get("status") == "ok"
        for r in ("sound", "scene")
    )
    has_non_blocked = sum(1 for r in results[:CASCADE_TOP_M] if r.get("decision_state") != "conflicted") >= 2
    top_b = float((results[0].get("opinion") or {}).get("belief", 0.0)) if results else 0.0

    should_trigger = (
        enable_cascade
        and has_text_route
        and has_non_blocked
        and not is_screen_exact
        and not sensory_primary_ok
        and (
            base_status == "needs_review"
            or margin_12 < 0.06
            or (len(plan.get("routes") or {}) > 1 and top_b < 0.78 and margin_12 < 0.12)
        )
    )

    info = {
        "triggered": False,
        "ranking_entropy": h_norm,
        "margin_12": margin_12,
        "candidates_scored": 0,
        "elapsed_ms": 0.0,
        "reason": "명확한 1위 우세 또는 비텍스트 단일 감각 경로(저지연 유지)",
    }
    if not should_trigger:
        return info

    t0 = time.time()
    head_n = min(CASCADE_TOP_M, len(results))
    head = results[:head_n]
    docs = [_serialize_candidate_for_ce(r) for r in head]

    try:
        import model_hub
        import torch

        tok, model, device = model_hub._reranker_model()
        enc = tok([query] * len(docs), docs, padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits.view(-1).detach().cpu().tolist()
    except Exception as exc:
        info["reason"] = f"교차 인코더 미사용 폴백({type(exc).__name__}) → L1~L3 증거 기반 순위 유지"
        info["fallback_error"] = f"{type(exc).__name__}: {exc}"
        return info

    sensory_primary = any((plan.get("routes") or {}).get(r, 0.0) >= 1.0 for r in ("scene", "sound"))
    w_ev, w_ce = (0.68, 0.32) if sensory_primary else (0.55, 0.45)

    for r, logit in zip(head, logits):
        # 온도 T=1.5 보정으로 극단 로짓이 다중모달 증거를 덮어쓰지 않도록 완충
        p_ce = _sigmoid(float(logit) / 1.5)
        p_ev = float(r.get("score", 0.5))
        p_ens = pool_log_odds(p_ev, p_ce, w_ev=w_ev, w_ce=w_ce)
        r["ev_score_before_ce"] = round(p_ev, 4)
        r["ce_score"] = round(p_ce, 4)
        r["score"] = round(p_ens, 4)
        # 교차 인코더의 완화된 신념을 결정 신뢰도에도 반영
        if r.get("decision_state") != "conflicted":
            r["decision_confidence"] = round(0.55 * float(r.get("decision_confidence", p_ev)) + 0.45 * p_ce, 3)

    # require_all 동시 충족 그룹 경계와 C2 차단 후순위는 보존한 채 재정렬
    req_all = bool(plan.get("require_all"))
    head.sort(
        key=lambda r: (
            1 if r.get("decision_state") == "conflicted" else 0,
            0 if (not req_all or {"sound", "scene"} <= set((r.get("routes") or {}).keys())) else 1,
            -float(r.get("score", 0.0)),
        )
    )
    results[:head_n] = head
    for i, r in enumerate(results, 1):
        r["rank"] = i

    info.update({
        "triggered": True,
        "candidates_scored": head_n,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "weights": {"evidential": w_ev, "cross_encoder": w_ce},
        "reason": f"엔트로피 H={h_norm:.2f} · 1-2위 격차 Δ={margin_12:.2f} → 상위 {head_n}건 교차 인코더 로그-오즈 앙상블",
    })
    return info


# ==================== Layer 1~5 통합 실행기 ====================

def run_decision_layers(
    con,
    query: str,
    plan: dict[str, Any],
    per_route: dict[str, dict[str, Any]],
    results: list[dict[str, Any]],
    base_status: str,
    cluster_spans_by_rank: dict[int, list[tuple[float, float]]] | None = None,
    l1_cache: dict[str, Any] | None = None,
    enable_cascade: bool = True,
) -> dict[str, Any]:
    """L1(보정·위생) → L2(Dempster-Shafer 상충 계량) → L3(HDI 구간 정밀화) → L4(엔트로피 게이트 앙상블) → L5(선택적 기권)."""
    t0 = time.time()
    l1 = l1_cache if l1_cache is not None else calibrate_route_opinions(per_route, plan)
    spans_map = cluster_spans_by_rank or {}
    q_tokens = (per_route.get("text") or {}).get("tokens") or []

    conflict_counts: dict[str, int] = {}
    resolutions: list[str] = []
    block_count = 0
    warn_count = 0
    sanitized_total = l1["sanitized_in_routes"]
    enriched_results: list[dict[str, Any]] = []

    for idx, orig in enumerate(results, 1):
        card = dict(orig)
        conflicts = audit_candidate_conflicts(con, card, plan, per_route, spans_map.get(idx))

        # 기존 opinion이 없으면(단위 테스트 직접 호출 등) score 기반 기본 의견 구성
        op_dict = card.get("opinion")
        if isinstance(op_dict, dict):
            op = make_opinion(op_dict.get("belief", 0.5), op_dict.get("disbelief", 0.0))
        else:
            raw_s = min(0.95, max(0.05, float(card.get("score", 0.5))))
            op = discount_opinion(make_opinion(raw_s, 0.0), 0.78 if not card.get("needs_review") else 0.55)
        c_mass = float(card.get("conflict_mass", 0.0))

        for cf in conflicts:
            code = cf["code"]
            conflict_counts[code] = conflict_counts.get(code, 0) + 1
            if cf["severity"] == "block":
                block_count += 1
                op, k = fuse_opinions(op, make_opinion(0.0, 0.88))
                c_mass = max(c_mass, k)
            elif cf["severity"] == "warn":
                warn_count += 1
                if code == "C6":
                    op, k = fuse_opinions(op, make_opinion(0.0, 0.30))
                    c_mass = max(c_mass, k)
            if code == "C8":
                sanitized_total += 1
            if cf["resolution"] not in resolutions:
                resolutions.append(cf["resolution"])

        usage_warnings = list(card.get("usage_warnings") or [])
        if any(cf["code"] == "C3" for cf in conflicts) and "자료화면·출처 표기" not in usage_warnings:
            usage_warnings.append("자료화면·출처 표기")
        if usage_warnings:
            card["usage_warnings"] = usage_warnings

        has_block = any(cf["severity"] == "block" for cf in conflicts)
        has_warn = any(cf["severity"] == "warn" for cf in conflicts)
        ev_prob = expected_belief(op)
        b, d, u = op

        if has_block:
            card["needs_review"] = True
            d_state = "conflicted"
        elif card.get("needs_review") or has_warn or c_mass >= 0.25 or d > b:
            d_state = "caution"
        else:
            d_state = "approved"

        card["conflicts"] = conflicts
        card["opinion"] = {"belief": round(b, 4), "disbelief": round(d, 4), "uncertainty": round(u, 4)}
        card["conflict_mass"] = round(c_mass, 4)
        card["agreement_score"] = round(b, 3)
        card["decision_confidence"] = round(ev_prob, 3)
        card["decision_state"] = d_state
        card["score"] = round(ev_prob, 4)
        enriched_results.append(card)

    # C2 차단 후보를 후순위로 내림
    non_blocked = [r for r in enriched_results if r["decision_state"] != "conflicted"]
    if enriched_results and len(non_blocked) < len(enriched_results):
        enriched_results = non_blocked + [r for r in enriched_results if r["decision_state"] == "conflicted"]
        for i, r in enumerate(enriched_results, 1):
            r["rank"] = i

    # Layer 3: 연속 시간 밀도 핵심 구간 정밀화 (HDI)
    refined_n = refine_temporal_boundaries_hdi(enriched_results, q_tokens, plan)

    # Layer 4: 엔트로피 게이트 교차 인코더 앙상블
    cascade_info = apply_entropy_gated_cascade(
        query, plan, per_route, enriched_results, base_status, enable_cascade=enable_cascade
    )

    # Layer 5: 선택적 기권 · 최종 결정 게이트 (Selective Risk Abstention)
    final_status = base_status
    abstention_reason = ""
    top_op = enriched_results[0]["opinion"] if enriched_results else {"belief": 0.0, "disbelief": 1.0, "uncertainty": 0.0}
    top_k = float(enriched_results[0]["conflict_mass"]) if enriched_results else 0.0
    top_ev = float(enriched_results[0]["decision_confidence"]) if enriched_results else 0.0

    if not enriched_results:
        final_status = "no_match"
        verdict = "abstain"
        top_conf = 0.0
        abstention_reason = "모든 감각 경로에서 기준을 충족하는 근거 구간을 찾지 못해 기권했습니다."
    elif all(r["decision_state"] == "conflicted" for r in enriched_results):
        final_status = "no_match"
        verdict = "abstain"
        top_conf = 0.0
        abstention_reason = "상위 후보가 모두 품질 차단(C2 반복 환각 등)에 걸려 기권했습니다."
    elif top_op["disbelief"] > top_op["belief"] and top_ev < 0.32:
        # 반증이 지지를 압도하는 교차모달 부재 질의 → 거짓 적중 대신 기권
        final_status = "no_match"
        verdict = "abstain"
        top_conf = 0.0
        enriched_results = []
        abstention_reason = (
            f"반증 질량(d={top_op['disbelief']:.2f})이 지지 질량(b={top_op['belief']:.2f})을 압도하고 "
            f"기대 확신도({top_ev:.2f})가 기권 기준 미만이어서 거짓 적중을 차단했습니다."
        )
    elif final_status == "needs_review" or enriched_results[0]["decision_state"] in ("caution", "conflicted") or top_k >= 0.25:
        if enriched_results[0]["decision_state"] == "conflicted":
            final_status = "needs_review"
        verdict = "approve_with_caution" if final_status == "needs_review" else "approve"
        top_conf = top_ev
    else:
        verdict = "approve"
        top_conf = top_ev

    verdict_ko = {
        "approve": "최종 승인 (근거 일치)",
        "approve_with_caution": "주의 승인 (부분 근거·상충 확인 필요)",
        "abstain": "기권 (근거 부족·반증 우세)",
    }[verdict]

    top_codes = [c["code"] for c in (enriched_results[0]["conflicts"] if enriched_results else [])]
    summary_bits = [
        f"{verdict_ko} · 기대 확신도 {top_conf:.2f} "
        f"(지지 {top_op['belief']:.2f} / 반증 {top_op['disbelief']:.2f} / 불확실 {top_op['uncertainty']:.2f} · 상충 K={top_k:.2f})"
    ]
    if cascade_info["triggered"]:
        summary_bits.append(f"교차 인코더 앙상블({cascade_info['candidates_scored']}건)")
    if refined_n > 0:
        summary_bits.append(f"HDI 구간 정밀화 {refined_n}건")
    if conflict_counts:
        summary_bits.append("감지: " + ", ".join(f"{k}({v})" for k, v in sorted(conflict_counts.items())))

    decision_report = {
        "verdict": verdict,
        "verdict_ko": verdict_ko,
        "status": final_status,
        "confidence": round(top_conf, 3),
        "opinion": top_op,
        "conflict_mass": round(top_k, 4),
        "ranking_entropy": cascade_info["ranking_entropy"],
        "margin_12": cascade_info["margin_12"],
        "cascade": cascade_info,
        "boundary_refined_count": refined_n,
        "summary_ko": " · ".join(summary_bits),
        "abstention_reason": abstention_reason,
        "adjudicator_mode": "evidential_5layer_ensemble",
        "conflict_counts": conflict_counts,
        "top_conflicts": top_codes,
        "resolutions_applied": resolutions,
        "sanitized_count": sanitized_total,
        "layers": [
            {
                "layer": "L1 점수 보정·신뢰 삼분법",
                "summary": f"활성 경로 {sum(1 for v in l1['routes'].values() if v['count'] > 0)}/{len(l1['routes'])}개 · "
                           f"언어 반증 d={l1['text_disbelief']:.2f} · 인젝션 중화 {sanitized_total}건",
            },
            {
                "layer": "L2 Dempster-Shafer 결합·상충 검수",
                "summary": f"상위 지지 {top_op['belief']:.2f} / 반증 {top_op['disbelief']:.2f} / 상충 K={top_k:.2f} · "
                           f"차단 {block_count} · 주의 {warn_count} · 참고 {sum(conflict_counts.values()) - block_count - warn_count}",
            },
            {
                "layer": "L3 연속 시간 밀도(HDI) 구간 정밀화",
                "summary": f"장기 병합 클립 {refined_n}건의 핵심 에너지 구간 자동 압축",
            },
            {
                "layer": "L4 엔트로피 게이트 앙상블 재정렬",
                "summary": cascade_info["reason"] + (f" ({cascade_info['elapsed_ms']}ms)" if cascade_info["triggered"] else ""),
            },
            {
                "layer": "L5 선택적 기권·최종 결정 게이트",
                "summary": verdict_ko + (f" ({abstention_reason})" if abstention_reason else ""),
            },
        ],
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
    }

    return {
        "status": final_status,
        "results": enriched_results,
        "decision_report": decision_report,
    }


# ==================== Layer 5b: 심층 폐쇄형 NLI 판정기 (동일 Dempster 법칙 결합) ====================

def adjudicate_deep(
    query: str,
    results: list[dict[str, Any]],
    decision_report: dict[str, Any] | None = None,
    top_n: int = 5,
    allow_remote: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    """상위 후보를 C8 중화 후 mDeBERTa-XNLI(또는 Spark/Gemini)로 폐쇄형 판정하고, L1~L4 의견과 Dempster 결합한다."""
    import model_hub

    t0 = time.time()
    subset = results[: max(0, int(top_n))]
    if not subset:
        return {
            "verdict": "abstain",
            "verdict_ko": "기권 (판정할 후보 없음)",
            "adjudicator_mode": "evidential_nli_closed_schema",
            "model": model_hub.NLI_LOCAL_MODEL,
            "items": [],
            "sanitized_count": 0,
            "elapsed_ms": 0.0,
        }

    sanitized_subset = []
    sanitized_n = 0
    for r in subset:
        clean_head, hit = sanitize_untrusted_text(r.get("headline_sentence", ""))
        clean_txt, hit2 = sanitize_untrusted_text(r.get("text", ""))
        if hit or hit2:
            sanitized_n += 1
        sanitized_subset.append({**r, "headline_sentence": clean_head, "text": clean_txt})

    nli = model_hub.verify_results_nli(query, sanitized_subset, top_n=len(sanitized_subset), allow_remote=allow_remote, profile=profile)
    items = []
    for r, item in zip(sanitized_subset, nli["items"]):
        c_codes = [c["code"] for c in (r.get("conflicts") or [])]
        nli_op = discount_opinion(make_opinion(item["entailment"], item["contradiction"]), 0.85)
        prior_d = r.get("opinion") or {"belief": float(r.get("decision_confidence", 0.5)) * 0.7, "disbelief": 0.0}
        prior_op = make_opinion(prior_d.get("belief", 0.4), prior_d.get("disbelief", 0.0))
        post_op, k_nli = fuse_opinions(prior_op, nli_op)

        if item["contradiction"] >= 0.55 and item["contradiction"] > item["entailment"]:
            label = "conflicted"
        elif item["entailment"] >= 0.45 and "C2" not in c_codes:
            label = "supported"
        else:
            label = "insufficient"

        items.append({
            "rank": item["rank"],
            "video_id": item["video_id"],
            "timecode": item["timecode"],
            "schema_label": label,
            "entailment": item["entailment"],
            "contradiction": item["contradiction"],
            "fused_belief": round(post_op[0], 3),
            "fused_disbelief": round(post_op[1], 3),
            "nli_conflict_k": round(k_nli, 3),
            "conflicts": c_codes,
            "headline_sentence": item["headline_sentence"][:80],
        })

    n_sup = sum(1 for x in items if x["schema_label"] == "supported")
    n_conf = sum(1 for x in items if x["schema_label"] == "conflicted")
    if n_sup >= 1 and items[0]["schema_label"] == "supported":
        verdict, verdict_ko = "approve", "심층 승인 (NLI·교차모달 근거 일치)"
    elif n_sup >= 1:
        verdict, verdict_ko = "approve_with_caution", "심층 주의 승인 (하위 순위에 일치 근거 존재)"
    elif n_conf == len(items):
        verdict, verdict_ko = "abstain", "심층 기권 (전체 후보 상충)"
    else:
        verdict, verdict_ko = "approve_with_caution", "심층 보류 (근거 불충분 · 원본 확인 필요)"

    return {
        "verdict": verdict,
        "verdict_ko": verdict_ko,
        "adjudicator_mode": "evidential_nli_closed_schema",
        "model": nli["model"],
        "target_spark_model": nli.get("target_spark_model", "qwen3.8-27b"),
        "counts": {"supported": n_sup, "conflicted": n_conf, "insufficient": len(items) - n_sup - n_conf},
        "items": items,
        "sanitized_count": sanitized_n,
        "base_verdict": (decision_report or {}).get("verdict"),
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
    }

