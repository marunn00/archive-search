"""KTV 국민방송(ktv.go.kr) URL 해석 · HLS 스트림/자막 추출 · 원본 링크 도우미."""
import html
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from common import run_ffmpeg

KTV_BASE = "https://www.ktv.go.kr"
MEDIA_PROXY_PREFIX = f"{KTV_BASE}/content/playerProxy?http://hdvod.ktv.go.kr:8080"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"

_CACHE: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 600.0


def normalize_url(url: str) -> str:
    s = (url or "").strip()
    if re.match(r"^(?:www\.|m\.)?ktv\.go\.kr(?:/|$)", s, re.I):
        return "https://" + s
    return s


def is_ktv_url(url: str | None) -> bool:
    if not url:
        return False
    host = (urllib.parse.urlparse(normalize_url(url)).hostname or "").lower()
    return host == "ktv.go.kr" or host.endswith(".ktv.go.kr")


def is_youtube_url(url: str | None) -> bool:
    if not url:
        return False
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("youtu.be", "youtube.com") or host.endswith(".youtube.com")


def canonical_url(content_id: str) -> str:
    return f"{KTV_BASE}/content/view?content_id={content_id}"


def source_link(url: str | None, start_sec: float | None = None) -> str:
    if not url:
        return ""
    if start_sec is not None and is_youtube_url(url):
        sep = "&" if "?" in url else "?"
        return f"{url}{sep}t={int(max(0, start_sec))}s"
    return url


def _http_get(url: str, referer: str | None = None, timeout: int = 20) -> bytes:
    headers = {"User-Agent": UA}
    if referer:
        headers["Referer"] = referer
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_text(url: str, referer: str | None = None, timeout: int = 20) -> str:
    return _http_get(url, referer=referer, timeout=timeout).decode("utf-8", errors="ignore")


def _clean_title(raw: str | None) -> str:
    if not raw:
        return ""
    t = html.unescape(html.unescape(raw)).strip()
    return re.sub(r"\s+", " ", t)


def extract_content_id(url: str) -> tuple[str | None, str | None]:
    """KTV URL 또는 페이지 HTML에서 content_id를 추출한다."""
    norm = normalize_url(url)
    parsed = urllib.parse.urlparse(norm)
    qs = urllib.parse.parse_qs(parsed.query)
    for key in ("content_id", "contentId"):
        vals = qs.get(key)
        if vals and re.fullmatch(r"\d+", vals[0].strip()):
            return vals[0].strip(), None

    m_path = re.search(r"/(?:content|view)/(\d+)(?:/|$)", parsed.path)
    if m_path:
        return m_path.group(1), None

    page_html = _http_text(norm)
    for pat in (
        r"/content/player\?[^\"'<>]*content_id=(\d+)",
        r"id=[\"']content_id[\"'][^>]*value=[\"'](\d+)[\"']",
        r"playerContentId\s*=\s*[\"'](\d+)[\"']",
    ):
        m = re.search(pat, page_html, re.I)
        if m:
            return m.group(1), page_html
    return None, page_html


def _parse_resolution(label: str) -> int:
    m = re.search(r"(\d+)\s*[pP]", label or "")
    return int(m.group(1)) if m else 0


def resolve_ktv(url: str, force_refresh: bool = False) -> dict:
    """KTV 페이지 URL → video_id, 제목, 길이, 720P/360P HLS 스트림, 자막 URL 메타 반환."""
    norm = normalize_url(url)
    cid, fetched_html = extract_content_id(norm)
    if not cid:
        raise ValueError(
            "KTV 개별 영상 페이지 주소(예: https://www.ktv.go.kr/content/view?content_id=752523)를 입력해 주세요. "
            "목록이나 메인 페이지에는 단일 영상이 없습니다."
        )

    now = time.time()
    cached = _CACHE.get(cid)
    if not force_refresh and cached and (now - cached[0]) < _CACHE_TTL:
        return cached[1]

    page_url = canonical_url(cid)
    player_url = f"{KTV_BASE}/content/player?content_id={cid}"
    player_html = _http_text(player_url, referer=page_url)

    m_fid = re.search(r"fileId\s*:\s*[\"']([^\"']+)[\"']", player_html)
    if not m_fid:
        raise RuntimeError(f"KTV 영상 스트림 정보(fileId)를 찾을 수 없습니다: content_id={cid}")
    file_id = m_fid.group(1).strip()

    m_uid = re.search(r"elearningUserID\s*=\s*[\"']([^\"']+)[\"']", player_html)
    user_id = (m_uid.group(1).strip() if m_uid else "") or "archive_search"

    api_url = (
        f"{MEDIA_PROXY_PREFIX}/rest/file2/stream/{file_id}"
        f";protocol=http;branchCd=;settId=;userId={urllib.parse.quote(user_id, safe='.')};contentId={cid}"
    )
    xml_text = _http_text(api_url, referer=player_url)
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise RuntimeError(f"KTV 스트림 응답 XML 해석 실패(content_id={cid}): {e}") from e

    code = (root.findtext("resultCode") or "").strip()
    if code != "0000":
        msg = (root.findtext("resultMessage") or "").strip()
        raise RuntimeError(f"KTV 스트림 조회 실패(content_id={cid}, code={code}): {msg}")

    vod = root.find("vodList/vod")
    if vod is None:
        raise RuntimeError(f"KTV 스트림 목록이 비어 있습니다: content_id={cid}")

    streams = []
    for st_el in vod.findall("streamList/stream"):
        s_url = (st_el.findtext("file") or "").strip()
        s_label = (st_el.findtext("label") or "").strip()
        if s_url.startswith("http"):
            streams.append((_parse_resolution(s_label), s_label, s_url))
    streams.sort(key=lambda x: x[0])

    smil_url = (vod.findtext("smilFile") or "").strip()
    stream_low = streams[0][2] if streams else smil_url
    hd_candidates = [u for res, _, u in streams if res <= 720]
    stream_hd = (hd_candidates[-1] if hd_candidates else (streams[-1][2] if streams else smil_url))
    if not stream_low or not stream_hd:
        raise RuntimeError(f"KTV 재생 가능한 HLS 스트림을 찾지 못했습니다: content_id={cid}")

    caption_urls = []
    for tr in vod.findall("trackList/track"):
        seq = (tr.findtext("trackSeq") or "").strip()
        t_file = (tr.findtext("trackFile") or "").strip()
        label = (tr.findtext("trackName") or "").strip()
        if seq:
            caption_urls.append((label, f"{MEDIA_PROXY_PREFIX}/rest/stream/srt/{seq}"))
        elif t_file.startswith("http"):
            caption_urls.append((label, t_file))

    title = ""
    view_html = fetched_html
    if view_html is None:
        try:
            view_html = _http_text(page_url, timeout=15)
        except Exception:
            view_html = ""
    m_og = re.search(r"<meta[^>]+property=[\"']og:title[\"'][^>]+content=[\"']([^\"']+)[\"']", view_html, re.I)
    if m_og:
        cand = _clean_title(m_og.group(1))
        if cand and cand != "KTV 국민방송":
            title = cand
    if not title:
        m_pt = re.search(r"<meta[^>]+name=[\"']title[\"'][^>]+content=[\"']([^\"']+)[\"']", player_html, re.I)
        if m_pt:
            title = _clean_title(m_pt.group(1))
    if not title:
        title = _clean_title(vod.findtext("fileTitle")) or f"ktv_{cid}"

    play_time = (vod.findtext("playTime") or "").strip()
    try:
        duration = float(play_time) if play_time else 0.0
    except ValueError:
        duration = 0.0

    info = {
        "video_id": f"ktv_{cid}",
        "content_id": cid,
        "file_id": file_id,
        "title": title,
        "duration": duration,
        "url": page_url,
        "player_url": player_url,
        "stream_hd": stream_hd,
        "stream_low": stream_low,
        "streams": [(lb, u) for _, lb, u in streams],
        "thumbnail": (vod.findtext("thumbnail") or "").strip(),
        "caption_urls": caption_urls,
    }
    _CACHE[cid] = (now, info)
    return info


def download_mp4(stream_url: str, out_path: Path, log=None) -> Path:
    """HLS 스트림을 재인코딩 없이 MP4로 내려받는다."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if log:
        log(f"KTV 영상 스트림 내려받는 중 → {out_path.name}")
    run_ffmpeg(["-i", stream_url, "-c", "copy", "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart", str(out_path)])
    return out_path


def download_audio(stream_url: str, out_path: Path, log=None) -> Path:
    """HLS 스트림에서 오디오 트랙만 M4A로 추출한다."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if log:
        log(f"KTV 오디오 스트림 내려받는 중 → {out_path.name}")
    run_ffmpeg(["-i", stream_url, "-vn", "-c:a", "copy", "-bsf:a", "aac_adtstoasc", str(out_path)])
    return out_path


def fetch_caption(caption_url: str, out_path: Path, referer: str | None = None) -> Path:
    out_path = Path(out_path)
    out_path.write_bytes(_http_get(caption_url, referer=referer))
    return out_path
