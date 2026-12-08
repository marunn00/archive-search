"""archive_intel · export(FCPXML/큐시트) · router 시각 단서 실측 검증. .venv/bin/python verify_intel.py"""
import io
import sys
import xml.etree.ElementTree as ET
import zipfile

import archive_intel as ai
import export
import router
from common import connect

FAILS = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        FAILS.append(name)


def intervals_ok(items):
    return all(i["end"] > i["start"] >= 0 for i in items)


def main():
    con = connect()
    vids = [r[0] for r in con.execute("SELECT video_id FROM media")]
    check("db has videos", bool(vids), str(vids))
    for v in vids:
        ch = ai.detect_chapters(con, v)
        c = ch["chapters"]
        contiguous = all(abs(c[i]["end"] - c[i + 1]["start"]) < 1e-6 for i in range(len(c) - 1))
        check(f"chapters {v}", bool(c) and intervals_ok(c) and contiguous and c[0]["start"] == 0
              and all({"title_hint", "top_entities", "top_scenes", "top_sounds", "boundary_score", "start_tc"} <= set(x) for x in c),
              f"n={len(c)}")
        sp = ai.detect_speaker_turns(con, v)
        t = sp["turns"]
        check(f"speaker_turns {v}", sp["turn_count"] == len(t) and (not t or intervals_ok(t)) and sp["upgrade_target"]
              and all(x["duration"] >= 8.0 - 1e-6 for x in t[:-1] or t), f"turns={len(t)}")
        cm = ai.analyze_cross_modal(con, v)
        check(f"cross_modal {v}", set(cm["ocr_categories"]) == set(ai.OCR_CATEGORIES)
              and sum(cm["ocr_categories"].values()) == len(cm["ocr_categorized"])
              and intervals_ok(cm["ocr_only_facts"]) and intervals_ok(cm["highlight_peaks"])
              and all(len(p["signals"]) >= 3 for p in cm["highlight_peaks"]),
              f"facts={len(cm['ocr_only_facts'])} peaks={len(cm['highlight_peaks'])}")
    cm = ai.analyze_cross_modal(con, vids[0])
    check("ocr_only_facts non-empty (some video)", any(ai.analyze_cross_modal(con, v)["ocr_only_facts"] for v in vids))
    check("ocr category rules", ai.classify_ocr("[속보] 금리 인하") == "속보·헤드라인"
          and ai.classify_ocr("기획재정부 장관") == "인물·직함" and ai.classify_ocr("물가 3.5% 상승") == "수치·도표"
          and ai.classify_ocr("좋은 하루 되세요") == "일반 자막")

    sample = [{"video_id": "v1", "title": "제목", "url": "http://x/y?a=1&b=2", "path": None, "start": 10.0, "end": 20.0,
               "env_start": 8.0, "env_end": 22.0, "headline_sentence": "예산 <안> & \"질의\" | 답변", "headline_start": 12.0,
               "entities": {"person": ["홍길동"], "event": ["공청회"]}, "channels": ["asr", "ocr"], "sentences": []}]
    x = export.fcpxml(sample)
    root = ET.fromstring(x)
    check("fcpxml valid 1.10", root.tag == "fcpxml" and root.get("version") == "1.10"
          and len(root.findall(".//asset-clip")) == 1 and len(root.findall(".//marker")) == 1)
    check("fcpxml empty valid", ET.fromstring(export.fcpxml([])).tag == "fcpxml")
    cs = export.cue_sheet_md(sample, "예산")
    check("cue sheet", "| # |" in cs and "00:00:08" in cs and "홍길동" in cs and "asr,ocr" in cs and "예산 <안>" in cs)
    zf = zipfile.ZipFile(io.BytesIO(export.bundle_zip({"query": "예산", "results": sample})))
    names = set(zf.namelist())
    need = {"results.json", "timeline.edl", "timeline.otio", "subtitles.srt", "rag_evidence.jsonl", "timeline.fcpxml", "cue_sheet.md"}
    check("bundle_zip contents", need <= names, str(sorted(names)))
    ET.fromstring(zf.read("timeline.fcpxml"))

    q1 = "정장 입은 남성이 연단에서 말하는"
    plan1 = router.analyze(q1)
    check("router visual-attribute probe (scene vocab)", "scene" in plan1["routes"] or "scene_text" in plan1["routes"], str(plan1["routes"]))
    q2 = "파란 셔츠를 입은 사람이 손을 들고 서 있는"
    plan2 = router.analyze(q2)
    check("router visual-attribute probe (free scene_text)", "scene_text" in plan2["routes"], str(plan2["routes"]))
    res2 = router.unified_search(con, q2, top_k=5)
    if res2["route_results"].get("text", {}).get("status") == "no_match":
        check("router needs_review cap", all(r["needs_review"] for r in res2["results"]))
    check("router no false visual cue", "scene_text" not in router.analyze("예산 이야기")["routes"])

    print("RESULT", "PASS" if not FAILS else f"FAIL {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
