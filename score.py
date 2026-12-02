"""정답지 채점: gold.csv(id,query,video_id,start,end — 없는 장면은 video_id 비움)

.venv/bin/python score.py gold.csv            → 상위5 적중(시점·tIoU≥0.5), 시작/끝 오차, 없는 장면 거짓 적중
"""
import csv
import statistics
import sys
import time

from common import connect
from search import search


def hms(v):
    parts = [float(x) for x in str(v).split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


def tiou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def main(path, top_k=5):
    con = connect()
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    pos = [r for r in rows if r["video_id"].strip()]
    neg = [r for r in rows if not r["video_id"].strip()]
    hit_pt = hit_iou = false_hit = 0
    s_err, e_err, lat = [], [], []
    for r in rows:
        t0 = time.time()
        res = search(con, r["query"], top_k=top_k)
        lat.append(time.time() - t0)
        if not r["video_id"].strip():
            false_hit += res["status"] != "no_match"
            print(f"[부재] {r['id']} {r['query']} → {res['status']}")
            continue
        g = (hms(r["start"]), hms(r["end"]))
        cands = [x for x in res["results"] if x["video_id"] == r["video_id"].strip()]
        pt = [x for x in cands if x["start"] - 2 <= (g[0] + g[1]) / 2 <= x["end"] + 2 or x["start"] <= g[0] <= x["end"]]
        best = max(cands, key=lambda x: tiou((x["start"], x["end"]), g), default=None)
        iou = tiou((best["start"], best["end"]), g) if best else 0.0
        hit_pt += bool(pt)
        hit_iou += iou >= 0.5
        if best and iou > 0:
            s_err.append(abs(best["start"] - g[0]))
            e_err.append(abs(best["end"] - g[1]))
        print(f"[{'O' if pt else 'X'}] {r['id']} {r['query']} → tIoU {iou:.2f}")
    n = len(pos) or 1
    print("\n=== 성적표 ===")
    print(f"상위{top_k} 적중(시점 기준): {hit_pt}/{len(pos)} = {hit_pt / n:.0%}")
    print(f"상위{top_k} 적중(tIoU≥0.5): {hit_iou}/{len(pos)} = {hit_iou / n:.0%}")
    if s_err:
        print(f"시작 오차 평균 {statistics.mean(s_err):.1f}초 / 중앙값 {statistics.median(s_err):.1f}초, "
              f"끝 오차 평균 {statistics.mean(e_err):.1f}초 / 중앙값 {statistics.median(e_err):.1f}초")
    if neg:
        print(f"없는 장면 거짓 적중: {false_hit}/{len(neg)}")
    print(f"질문당 검색 시간 중앙값 {statistics.median(lat):.2f}초")


if __name__ == "__main__":
    main(sys.argv[1])
