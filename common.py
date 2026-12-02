import os
import re
import sqlite3
import subprocess
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MEDIA_DIR = DATA / "media"
CLIP_DIR = DATA / "clips"
FRAME_DIR = DATA / "frames"
KEYFRAME_DIR = DATA / "keyframes"
EXPORT_DIR = DATA / "exports"
BIN_DIR = DATA / "bin"
ASSET_DIR = DATA / "assets"
DB_PATH = DATA / "archive.db"

# 대표 문장으로 내세울 최소 글자 수: 이보다 짧은 조각('이어서' 등)은 더 긴 문장이 없을 때만 쓴다.
HEADLINE_MIN_CHARS = 12

for d in (DATA, MEDIA_DIR, CLIP_DIR, FRAME_DIR, KEYFRAME_DIR, EXPORT_DIR, BIN_DIR, ASSET_DIR):
    d.mkdir(parents=True, exist_ok=True)

# whisper·yt-dlp는 PATH의 "ffmpeg"를 찾으므로 패키지 내장 실행 파일을 그 이름으로 연결
_ffmpeg_src = Path(imageio_ffmpeg.get_ffmpeg_exe())
FFMPEG = BIN_DIR / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
if FFMPEG.is_symlink() and not FFMPEG.exists():
    FFMPEG.unlink()
if not FFMPEG.exists():
    try:
        FFMPEG.symlink_to(_ffmpeg_src)
    except OSError:
        FFMPEG = _ffmpeg_src
os.environ["PATH"] = f"{BIN_DIR}{os.pathsep}{_ffmpeg_src.parent}{os.pathsep}{os.environ.get('PATH', '')}"

FACET_META = {
    "person": {"label": "인물", "desc": "발언자·언급된 사람 이름"},
    "occupation": {"label": "직업·직책", "desc": "장관·의원·의사·기자·CEO 등"},
    "age_group": {"label": "노인·연령", "desc": "노인·어르신·아동·청년·취약계층 등"},
    "object": {"label": "물체·대상", "desc": "병상·도표·반도체·주택·법안·차량 등"},
    "period": {"label": "시기·시점", "desc": "연도·월일·분기·어제·출근길·야간 등"},
    "event": {"label": "이벤트·사건", "desc": "국무회의·공청회·폭락·화재·복귀 등"},
    "location": {"label": "장소·기관", "desc": "국회·병원·부처·지역·국가 등"},
}
FACET_ORDER = tuple(FACET_META.keys())

SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
  video_id TEXT PRIMARY KEY,
  title TEXT,
  url TEXT,
  path TEXT,
  duration REAL,
  source TEXT,
  text_source TEXT,
  license TEXT DEFAULT '미확인',
  status TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

-- 원본 시간축 텍스트(절대 덮어쓰지 않음)
CREATE TABLE IF NOT EXISTS segment (
  seg_id INTEGER PRIMARY KEY,
  video_id TEXT REFERENCES media(video_id),
  track TEXT CHECK (track IN ('sub','asr','ocr')),
  start REAL,
  end REAL CHECK (end > start),
  text TEXT NOT NULL,
  morph TEXT,
  model TEXT
);
CREATE INDEX IF NOT EXISTS ix_seg ON segment(video_id, start);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(morph, tokenize='unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS fts_tri USING fts5(text, tokenize='trigram');
CREATE TABLE IF NOT EXISTS seg_vec (seg_id INTEGER PRIMARY KEY, model TEXT, vec BLOB);

-- 파생 1: 온전한 문장 복원 계층
CREATE TABLE IF NOT EXISTS sentence (
  sent_id INTEGER PRIMARY KEY,
  video_id TEXT NOT NULL REFERENCES media(video_id),
  track TEXT NOT NULL CHECK (track IN ('sub','asr','ocr')),
  start REAL NOT NULL,
  end REAL NOT NULL CHECK (end > start),
  text TEXT NOT NULL,
  seg_ids_json TEXT NOT NULL,
  source_rule TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_sent_vid ON sentence(video_id, track, start, end);

CREATE TABLE IF NOT EXISTS seg_sent_map (
  seg_id INTEGER NOT NULL REFERENCES segment(seg_id),
  sent_id INTEGER NOT NULL REFERENCES sentence(sent_id),
  PRIMARY KEY (seg_id, sent_id)
);
CREATE INDEX IF NOT EXISTS ix_ssm_sent ON seg_sent_map(sent_id);

-- 파생 2: 7개 축 개체 태그 및 축별 전용 임베딩
CREATE TABLE IF NOT EXISTS entity_tag (
  tag_id INTEGER PRIMARY KEY,
  seg_id INTEGER NOT NULL REFERENCES segment(seg_id),
  sent_id INTEGER REFERENCES sentence(sent_id),
  video_id TEXT NOT NULL REFERENCES media(video_id),
  start REAL NOT NULL,
  end REAL NOT NULL CHECK (end > start),
  facet TEXT NOT NULL CHECK (facet IN ('person','occupation','age_group','object','period','event','location')),
  surface TEXT NOT NULL,
  canonical TEXT NOT NULL,
  conf REAL DEFAULT 1.0 CHECK (conf BETWEEN 0 AND 1),
  source TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_etag_facet ON entity_tag(facet, canonical);
CREATE INDEX IF NOT EXISTS ix_etag_seg ON entity_tag(seg_id);
CREATE INDEX IF NOT EXISTS ix_etag_sent ON entity_tag(sent_id);
CREATE INDEX IF NOT EXISTS ix_etag_vid_time ON entity_tag(video_id, start, end);

CREATE TABLE IF NOT EXISTS facet_vec (
  facet TEXT NOT NULL,
  canonical TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt_text TEXT NOT NULL,
  vec BLOB NOT NULL,
  PRIMARY KEY (facet, canonical, model)
);

-- 파생 3: 별칭·오타·의역 사전
CREATE TABLE IF NOT EXISTS alias (
  term TEXT NOT NULL,
  canonical TEXT NOT NULL,
  facet TEXT,
  source TEXT NOT NULL DEFAULT 'seed',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (term, canonical)
);

-- 검수·운영 로그
CREATE TABLE IF NOT EXISTS feedback (
  fb_id INTEGER PRIMARY KEY,
  query TEXT,
  video_id TEXT,
  start REAL,
  end REAL,
  action TEXT CHECK (action IN ('adopt','trim','reject','fix_text')),
  new_start REAL,
  new_end REAL,
  new_text TEXT,
  seg_id INTEGER,
  sent_id INTEGER,
  note TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS failure_bank (
  fail_id INTEGER PRIMARY KEY,
  query TEXT,
  plan_json TEXT,
  expected TEXT,
  got TEXT,
  kind TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS run_log (
  run_id INTEGER PRIMARY KEY,
  video_id TEXT,
  stage TEXT NOT NULL,
  seconds REAL NOT NULL,
  items INTEGER DEFAULT 0,
  api_calls INTEGER DEFAULT 0,
  cost_usd REAL DEFAULT 0.0,
  model TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

-- 파생 4: 시각 키프레임 + 지각 해시(dHash) + SigLIP2 임베딩
CREATE TABLE IF NOT EXISTS keyframe (
  kf_id INTEGER PRIMARY KEY,
  video_id TEXT NOT NULL REFERENCES media(video_id),
  pts REAL NOT NULL CHECK (pts >= 0),
  end_pts REAL NOT NULL CHECK (end_pts > pts),
  path TEXT NOT NULL,
  dhash INTEGER,
  color_hist BLOB,
  source TEXT NOT NULL,
  vec_model TEXT,
  vec BLOB,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_kf_vid_pts ON keyframe(video_id, pts);

-- 파생 5: 음원 트랙(10Hz Log-Mel 스펙트럼) + 음향 지문(Constellation Hash)
CREATE TABLE IF NOT EXISTS audio_track (
  video_id TEXT PRIMARY KEY REFERENCES media(video_id),
  sample_rate INTEGER NOT NULL,
  hop_sec REAL NOT NULL,
  n_bands INTEGER NOT NULL,
  n_frames INTEGER NOT NULL,
  duration REAL NOT NULL,
  fp_count INTEGER DEFAULT 0,
  source TEXT NOT NULL,
  mel_blob BLOB NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS audio_fp (
  hash INTEGER NOT NULL,
  video_id TEXT NOT NULL REFERENCES media(video_id),
  t_frame INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_afp_hash ON audio_fp(hash);
CREATE INDEX IF NOT EXISTS ix_afp_vid ON audio_fp(video_id);

-- 파생 6: 컷(샷) 경계와 대표 장면
CREATE TABLE IF NOT EXISTS shot (
  shot_id INTEGER PRIMARY KEY,
  video_id TEXT NOT NULL REFERENCES media(video_id),
  start REAL NOT NULL CHECK (start >= 0),
  end REAL NOT NULL CHECK (end > start),
  rep_kf_id INTEGER REFERENCES keyframe(kf_id),
  n_frames INTEGER NOT NULL,
  method TEXT NOT NULL,
  boundary_score REAL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_shot_vid ON shot(video_id, start);

-- 파생 7: 키프레임 장면 속성 태그(zero-shot 시각 분류·얼굴 수 기반, 신원 미식별)
CREATE TABLE IF NOT EXISTS scene_tag (
  kf_id INTEGER NOT NULL REFERENCES keyframe(kf_id),
  video_id TEXT NOT NULL REFERENCES media(video_id),
  pts REAL NOT NULL,
  end_pts REAL NOT NULL CHECK (end_pts > pts),
  label TEXT NOT NULL,
  score REAL NOT NULL,
  model TEXT NOT NULL,
  PRIMARY KEY (kf_id, label, model)
);
CREATE INDEX IF NOT EXISTS ix_scene_label ON scene_tag(label, score);
CREATE INDEX IF NOT EXISTS ix_scene_vid ON scene_tag(video_id, pts);

-- 파생 8: 소리 의미 임베딩 창(비슷한 소리·소리 묘사 검색)
CREATE TABLE IF NOT EXISTS audio_emb (
  emb_id INTEGER PRIMARY KEY,
  video_id TEXT NOT NULL REFERENCES media(video_id),
  start REAL NOT NULL CHECK (start >= 0),
  end REAL NOT NULL CHECK (end > start),
  model TEXT NOT NULL,
  vec BLOB NOT NULL,
  rms_db REAL
);
CREATE INDEX IF NOT EXISTS ix_aemb_vid ON audio_emb(video_id, start);

-- 파생 9: 소리 이벤트(AudioSet 태깅을 방송용 한국어 묶음으로 매핑)
CREATE TABLE IF NOT EXISTS sound_event (
  ev_id INTEGER PRIMARY KEY,
  video_id TEXT NOT NULL REFERENCES media(video_id),
  start REAL NOT NULL CHECK (start >= 0),
  end REAL NOT NULL CHECK (end > start),
  label TEXT NOT NULL,
  source_label TEXT NOT NULL,
  score REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
  model TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sev_label ON sound_event(label, score);
CREATE INDEX IF NOT EXISTS ix_sev_vid ON sound_event(video_id, start);

-- 사용자 자료 보관함: 원본 파일은 data/assets/<sha256>.<ext>로 불변 보관, 파생은 아래 두 테이블
CREATE TABLE IF NOT EXISTS asset (
  asset_id INTEGER PRIMARY KEY,
  sha256 TEXT NOT NULL UNIQUE,
  kind TEXT NOT NULL CHECK (kind IN ('image','audio','video','text')),
  filename TEXT NOT NULL,
  path TEXT NOT NULL,
  mime TEXT,
  bytes INTEGER,
  duration REAL,
  width INTEGER,
  height INTEGER,
  title TEXT,
  note TEXT,
  meta_json TEXT DEFAULT '{}',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS asset_vec (
  asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
  space TEXT NOT NULL,
  model TEXT NOT NULL,
  seg_start REAL NOT NULL DEFAULT 0,
  seg_end REAL NOT NULL DEFAULT 0,
  vec BLOB NOT NULL,
  PRIMARY KEY (asset_id, space, seg_start)
);

CREATE TABLE IF NOT EXISTS asset_tag (
  asset_id INTEGER NOT NULL REFERENCES asset(asset_id),
  label TEXT NOT NULL,
  score REAL,
  source TEXT NOT NULL,
  PRIMARY KEY (asset_id, label, source)
);

-- 파생 10: 프로즌 베이스(고정 환경 스냅샷) · 작업 기록/기억 · 위임 에이전트 실행 이력
CREATE TABLE IF NOT EXISTS frozen_base (
  base_id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  description TEXT DEFAULT '',
  is_active INTEGER NOT NULL DEFAULT 0,
  is_locked INTEGER NOT NULL DEFAULT 1,
  config_json TEXT NOT NULL,
  fingerprint_json TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS work_history (
  hist_id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('unified','text','image','scene','sound','audio','agent','applied')),
  title TEXT NOT NULL,
  query TEXT DEFAULT '',
  scope_json TEXT DEFAULT '[]',
  status TEXT DEFAULT '',
  result_count INTEGER DEFAULT 0,
  elapsed_ms REAL DEFAULT 0.0,
  base_id INTEGER REFERENCES frozen_base(base_id),
  pinned INTEGER NOT NULL DEFAULT 0,
  note TEXT DEFAULT '',
  summary_json TEXT DEFAULT '{}',
  plan_json TEXT DEFAULT '{}',
  evidence_json TEXT DEFAULT '[]',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_wh_pinned ON work_history(pinned, updated_at DESC);
CREATE INDEX IF NOT EXISTS ix_wh_kind ON work_history(kind, updated_at DESC);

CREATE TABLE IF NOT EXISTS agent_run (
  agent_run_id INTEGER PRIMARY KEY,
  base_id INTEGER REFERENCES frozen_base(base_id),
  hist_id INTEGER REFERENCES work_history(hist_id),
  goal TEXT NOT NULL,
  mode TEXT NOT NULL CHECK (mode IN ('delegate_auto','strict_frozen','memory_merge')),
  status TEXT NOT NULL,
  applied_memory_ids_json TEXT DEFAULT '[]',
  drift_json TEXT DEFAULT '{}',
  base_config_json TEXT NOT NULL,
  final_config_json TEXT NOT NULL,
  rounds_json TEXT NOT NULL,
  results_json TEXT NOT NULL,
  applied_to_workspace INTEGER NOT NULL DEFAULT 0,
  elapsed_ms REAL DEFAULT 0.0,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_ar_created ON agent_run(created_at DESC);
"""


def connect(db_path=None):
    # 웹 서버 읽기와 백그라운드 색인 쓰기가 동시에 일어나므로 WAL + 잠금 대기
    con = sqlite3.connect(str(db_path or DB_PATH), check_same_thread=False, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    _migrate(con)
    return con


def _migrate(con):
    cols = {r["name"] for r in con.execute("PRAGMA table_info(media)")}
    if "license" not in cols:
        con.execute("ALTER TABLE media ADD COLUMN license TEXT DEFAULT '미확인'")
        con.commit()
    kf_cols = {r["name"] for r in con.execute("PRAGMA table_info(keyframe)")}
    if "face_count" not in kf_cols:
        con.execute("ALTER TABLE keyframe ADD COLUMN face_count INTEGER")
        con.commit()


def log_run(con, video_id, stage, seconds, items=0, api_calls=0, cost_usd=0.0, model=None):
    con.execute(
        "INSERT INTO run_log(video_id,stage,seconds,items,api_calls,cost_usd,model) VALUES(?,?,?,?,?,?,?)",
        (video_id, stage, round(float(seconds), 3), int(items), int(api_calls), float(cost_usd), model),
    )
    con.commit()


def run_ffmpeg(args):
    proc = subprocess.run([str(FFMPEG), "-hide_banner", "-y", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-1500:])
    return proc


def probe_duration(path):
    proc = subprocess.run([str(FFMPEG), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", proc.stderr)
    if not m:
        raise RuntimeError(f"길이를 읽지 못했습니다: {path}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def tc(sec):
    sec = max(0.0, float(sec))
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def slug(text):
    return re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", text).strip("_")[:60] or "video"

