"""통합 검색 평가: gold_set_v2.csv → Hit@1·Hit@5·MRR@10·tIoU·부재 거절·환각 차단, 유형별 점수.

.venv/bin/python eval_v2.py [gold_set_v2.csv] [--tag 이름]
결과는 data/eval/<시각>_<태그>.json 에 문항별 근거와 함께 저장한다.
"""
import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from common import DATA, connect
from router import unified_search

SLACK = 2.0


def parse_spans(field):
    out = []
    for part in filter(None, (field or "").split("|")):
        vid, rng = part.rsplit(":", 1)
        s, e = rng.split("-")
        out.append((vid, float(s), float(e)))
    return out


def overlaps(r, span):
    vid, s, e = span
    return r["video_id"] == vid and r["start"] < e + SLACK and r["end"] > s - SLACK


def tiou(r, span):
    _, s, e = span
    inter = max(0.0, min(r["end"], e) - max(r["start"], s))
    union = max(r["end"], e) - min(r["start"], s)
    return inter / union if union > 0 else 0.0


def judge(row, res):
    gold, forbid = parse_spans(row["gold"]), parse_spans(row["forbid"])
    results = res["results"]
    top = [{"rank": r["rank"], "video_id": r["video_id"], "start": round(r["start"], 1), "end": round(r["end"], 1)}
           for r in results[:5]]
    if gold:
        rank = next((r["rank"] for r in results if any(overlaps(r, g) for g in gold)), None)
        best = max((tiou(r, g) for r in results[:5] for g in gold if overlaps(r, g)), default=0.0)
        return {"kind": "positive", "rank": rank, "hit1": rank == 1, "hit5": bool(rank and rank <= 5),
                "rr": 1.0 / rank if rank else 0.0, "tiou": round(best, 3), "status": res["status"], "top": top}
    leaked = [r["rank"] for r in results[:5] if any(overlaps(r, f) for f in forbid)]
    ok = not leaked and (bool(forbid) or res["status"] == "no_match")
    return {"kind": "forbid" if forbid else "absent", "pass": ok, "leaked_ranks": leaked,
            "status": res["status"], "top": top}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", nargs="?", default="gold_set_v2.csv")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()
    con = connect()
    rows = list(csv.DictReader(open(args.gold, encoding="utf-8-sig")))
    items, lat = [], []
    for row in rows:
        t0 = time.time()
        res = unified_search(con, row["query"], top_k=10)
        lat.append(time.time() - t0)
        j = judge(row, res)
        items.append({**row, **j, "elapsed_s": round(lat[-1], 2)})
        mark = ("O" if j["hit5"] else "X") if j["kind"] == "positive" else ("O" if j["pass"] else "X")
        print(f"[{mark}] {row['id']} {row['type']:<6} rank={j.get('rank')} {j['status']:<12} {row['query']}")

    pos = [i for i in items if i["kind"] == "positive"]
    neg = [i for i in items if i["kind"] != "positive"]
    n = len(pos) or 1
    summary = {
        "hit1": round(sum(i["hit1"] for i in pos) / n, 3),
        "hit5": round(sum(i["hit5"] for i in pos) / n, 3),
        "mrr10": round(sum(i["rr"] for i in pos) / n, 3),
        "tiou_ge_05": round(sum(i["tiou"] >= 0.5 for i in pos) / n, 3),
        "reject_pass": f"{sum(i['pass'] for i in neg)}/{len(neg)}",
        "latency_median_s": round(statistics.median(lat), 2),
        "latency_p90_s": round(sorted(lat)[int(len(lat) * 0.9) - 1], 2),
    }
    by_type = defaultdict(list)
    for i in pos:
        by_type[i["type"]].append(i["hit5"])
    summary["hit5_by_type"] = {t: f"{sum(v)}/{len(v)}" for t, v in by_type.items()}
    print("\n=== 성적표 ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    out_dir = DATA / "eval"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.tag}.json"
    path.write_text(json.dumps({"tag": args.tag, "gold": args.gold, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "summary": summary, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
