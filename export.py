"""검색 결과 → 클립 MP4(In/Out 미세 조정 지원) · 참고 PNG · EDL · OTIO · SRT · JSON · 묶음 ZIP."""
import io
import json
import zipfile
from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func

from common import CLIP_DIR, run_ffmpeg, tc
from ingest import YDL_BASE
import ktv_source

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def clip_path(r, custom_start=None, custom_end=None):
    s = float(r["env_start"] if custom_start is None else custom_start)
    e = float(r["env_end"] if custom_end is None else custom_end)
    return CLIP_DIR / f"{r['video_id']}_{s:.1f}_{e:.1f}.mp4"


def make_clip(r, custom_start=None, custom_end=None):
    s = float(r["env_start"] if custom_start is None else custom_start)
    e = float(r["env_end"] if custom_end is None else custom_end)
    if e <= s:
        e = s + 1.0
    out = clip_path(r, s, e)
    if out.exists():
        return out
    if r.get("path") and Path(r["path"]).exists():
        run_ffmpeg([
            "-ss", f"{s:.3f}", "-i", r["path"], "-t", f"{e - s:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac",
            "-movflags", "+faststart", str(out),
        ])
    elif ktv_source.is_ktv_url(r.get("url")):
        info = ktv_source.resolve_ktv(r["url"])
        run_ffmpeg([
            "-ss", f"{s:.3f}", "-i", info["stream_hd"], "-t", f"{e - s:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac",
            "-movflags", "+faststart", str(out),
        ])
    else:
        opts = dict(
            YDL_BASE,
            format="bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b",
            merge_output_format="mp4",
            outtmpl=str(out.with_suffix(".%(ext)s")),
            download_ranges=download_range_func(None, [(s, e)]),
            force_keyframes_at_cuts=True,
        )
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([r["url"]])
    return out


def make_png(r, custom_start=None, custom_end=None):
    s = float(r["env_start"] if custom_start is None else custom_start)
    e = float(r["env_end"] if custom_end is None else custom_end)
    clip = make_clip(r, s, e)
    out = clip.with_suffix(".png")
    if not out.exists():
        mid = (s + e) / 2.0
        label = f"{r['video_id']}  {tc(mid)}".replace(":", r"\:")
        run_ffmpeg([
            "-ss", f"{max(0.0, mid - s):.3f}", "-i", str(clip), "-frames:v", "1", "-vf",
            f"drawtext=fontfile={FONT}:text='{label}':x=12:y=h-36:fontsize=22:fontcolor=white:"
            f"box=1:boxcolor=black@0.6:boxborderw=6",
            str(out),
        ])
    return out


def _smpte(sec, fps=30):
    f = int(round(max(0.0, sec) * fps))
    return f"{f // (3600 * fps):02d}:{f // (60 * fps) % 60:02d}:{f // fps % 60:02d}:{f % fps:02d}"


def edl(results, title="ARCHIVE_SEARCH", fps=30):
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    rec = 3600.0
    for i, r in enumerate(results, 1):
        dur = max(0.1, r["env_end"] - r["env_start"])
        lines.append(
            f"{i:03d}  AX       AA/V  C        {_smpte(r['env_start'], fps)} {_smpte(r['env_end'], fps)} "
            f"{_smpte(rec, fps)} {_smpte(rec + dur, fps)}"
        )
        lines.append(f"* FROM CLIP NAME: {Path(r.get('path') or r['video_id']).name}")
        lines.append(f"* COMMENT: {r.get('headline_sentence') or r.get('title', '')[:60]} | {r.get('url') or ''}")
        lines.append("")
        rec += dur
    return "\n".join(lines)


def otio_json(results, name="ARCHIVE_SEARCH", fps=30.0):
    """OpenTimelineIO(.otio) 표준 호환 JSON 타임라인 생성."""
    clips = []
    for i, r in enumerate(results, 1):
        s, e = float(r["env_start"]), float(r["env_end"])
        dur = max(0.1, e - s)
        clips.append({
            "OTIO_SCHEMA": "Clip.2",
            "name": f"#{i}_{r['video_id']}_{tc(s).replace(':', '')}",
            "metadata": {
                "archive_search": {
                    "video_id": r["video_id"],
                    "title": r.get("title", ""),
                    "url": r.get("url"),
                    "headline_sentence": r.get("headline_sentence", ""),
                    "entities": r.get("entities", {}),
                    "score": r.get("score"),
                }
            },
            "source_range": {
                "OTIO_SCHEMA": "TimeRange.1",
                "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": round(s * fps)},
                "duration": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": round(dur * fps)},
            },
            "media_references": {
                "DEFAULT_MEDIA": {
                    "OTIO_SCHEMA": "ExternalReference.1",
                    "target_url": r.get("path") or r.get("url") or r["video_id"],
                }
            },
            "active_media_reference_key": "DEFAULT_MEDIA",
        })
    doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": name,
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": [
                {"OTIO_SCHEMA": "Track.1", "name": "V1", "kind": "Video", "children": clips}
            ],
        },
    }
    return json.dumps(doc, ensure_ascii=False, indent=2)


def fcpxml(results, title="ARCHIVE_SEARCH", fps=30):
    """Final Cut Pro X Markup Language 1.10 타임라인(클립 + 마커/노트)."""
    from xml.sax.saxutils import escape, quoteattr
    fps = int(fps)

    def t(sec):
        return f"{int(round(max(0.0, sec) * fps))}/{fps}s"

    clips, total = [], 0.0
    assets = []
    for i, r in enumerate(results, 1):
        s, e = float(r["env_start"]), float(r["env_end"])
        dur = max(0.1, e - s)
        src = r.get("path") or r.get("url") or r["video_id"]
        name = f"#{i} {r['video_id']} {tc(s)}"
        head = r.get("headline_sentence") or r.get("title", "")
        ents = ", ".join(v for vs in (r.get("entities") or {}).values() for v in (vs if isinstance(vs, list) else [vs]))
        note = f"{head} | 개체: {ents} | 채널: {','.join(r.get('channels') or [])} | 출처: {r.get('url') or ''}"
        assets.append(
            f'<asset id="r{i + 1}" name={quoteattr(r["video_id"])} start="0s" duration="{t(e)}" hasVideo="1" hasAudio="1" '
            f'format="r1"><media-rep kind="original-media" src={quoteattr(str(src))}/></asset>')
        hs = float(r.get("headline_start", s) or s)
        mk = min(max(hs - s, 0.0), dur - 1.0 / fps)
        clips.append(
            f'<asset-clip ref="r{i + 1}" name={quoteattr(name)} offset="{t(total)}" start="{t(s)}" duration="{t(dur)}" '
            f'format="r1" tcFormat="NDF"><note>{escape(note)}</note>'
            f'<marker start="{t(s + mk)}" duration="1/{fps}s" value={quoteattr(head[:80])} note={quoteattr(note[:200])}/>'
            f'</asset-clip>')
        total += dur
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<fcpxml version="1.10">\n<resources>'
        f'<format id="r1" name="FFVideoFormat1080p{fps}" frameDuration="1/{fps}s" width="1920" height="1080"/>'
        + "".join(assets)
        + f'</resources>\n<library><event name={quoteattr(title)}><project name={quoteattr(title)}>'
        f'<sequence format="r1" duration="{t(total)}" tcStart="0s" tcFormat="NDF"><spine>'
        + "".join(clips) + "</spine></sequence></project></event></library>\n</fcpxml>\n")


def cue_sheet_md(results, query=""):
    """방송 러프컷 큐시트(마크다운 표)."""
    def cell(x):
        return str(x or "").replace("|", "/").replace("\n", " ").strip()

    lines = ["# 러프컷 큐시트", "", f"- 검색어: {cell(query) or '-'}", f"- 클립 수: {len(results)}", "",
             "| # | 영상 | 시작 | 끝 | 길이(초) | 헤드라인 | 개체 | 채널 |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(results, 1):
        ents = ", ".join(v for vs in (r.get("entities") or {}).values() for v in (vs if isinstance(vs, list) else [vs]))
        lines.append(
            f"| {i} | {cell(r['video_id'])} | {tc(r['env_start'])} | {tc(r['env_end'])} | "
            f"{max(0.0, r['env_end'] - r['env_start']):.1f} | {cell(r.get('headline_sentence') or r.get('title'))[:80]} | "
            f"{cell(ents)[:60]} | {cell(','.join(r.get('channels') or []))} |")
    return "\n".join(lines) + "\n"


def _srt_time(sec):
    ms = int(round(max(sec, 0) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def srt(results):
    """결과 클립들을 순서대로 이어 붙였을 때 맞는 자막(온전한 문장 우선, 클립 기준 시간)."""
    out, n, offset = [], 1, 0.0
    for r in results:
        items = r.get("sentences") or r.get("context") or []
        for c in sorted(items, key=lambda x: x["start"]):
            s, e = max(c["start"], r["env_start"]), min(c["end"], r["env_end"])
            if e > s:
                out.append(f"{n}\n{_srt_time(s - r['env_start'] + offset)} --> {_srt_time(e - r['env_start'] + offset)}\n{c['text']}\n")
                n += 1
        offset += max(0.1, r["env_end"] - r["env_start"])
    return "\n".join(out)


def results_json(res, results_override=None):
    keep = (
        "rank", "video_id", "title", "url", "path", "license",
        "start", "end", "env_start", "env_end",
        "headline_sentence", "headline_start", "headline_end",
        "score", "coverage", "facet_score", "needs_review",
        "channels", "matched", "missing", "entities", "usage_warnings",
        "sentences", "evidence",
    )
    items = results_override if results_override is not None else res["results"]
    return json.dumps(
        {
            "query": res.get("query", ""),
            "status": res.get("status", "ok"),
            "plan": res.get("plan"),
            "results": [{k: r.get(k) for k in keep} for r in items],
        },
        ensure_ascii=False,
        indent=2,
    )


def bundle_zip(res, results_override=None) -> bytes:
    """AnyBlox식 자기완결 결과 묶음 ZIP: JSON + EDL + OTIO + SRT + RAG근거 JSONL + 생성된 클립/PNG."""
    items = results_override if results_override is not None else res.get("results", [])
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("results.json", results_json(res, items))
        zf.writestr("timeline.edl", edl(items))
        zf.writestr("timeline.otio", otio_json(items))
        zf.writestr("subtitles.srt", srt(items))
        zf.writestr("timeline.fcpxml", fcpxml(items))
        zf.writestr("cue_sheet.md", cue_sheet_md(items, res.get("query", "")))
        rag_lines = [
            json.dumps({
                "video_id": r["video_id"],
                "title": r.get("title"),
                "url": r.get("url"),
                "start": r["start"],
                "end": r["end"],
                "start_tc": tc(r["start"]),
                "end_tc": tc(r["end"]),
                "sentence": r.get("headline_sentence", ""),
                "entities": r.get("entities", {}),
                "score": r.get("score"),
            }, ensure_ascii=False)
            for r in items
        ]
        zf.writestr("rag_evidence.jsonl", "\n".join(rag_lines) + ("\n" if rag_lines else ""))
        for r in items:
            cp = clip_path(r)
            if cp.exists():
                zf.write(cp, f"media/{cp.name}")
            pp = cp.with_suffix(".png")
            if pp.exists():
                zf.write(pp, f"media/{pp.name}")
    return zbuf.getvalue()

