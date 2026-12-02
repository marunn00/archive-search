"""색인: 원문(trigram) + 형태소/어절(앞부분 검색) + 의미 벡터(앞뒤 문장 포함 창)."""
import re
from functools import lru_cache

import numpy as np

EMB_MODEL = "intfloat/multilingual-e5-small"
KEEP_TAGS = ("NNG", "NNP", "NR", "SL", "SN", "SH", "XR", "VV", "VA")


@lru_cache(maxsize=1)
def kiwi():
    from kiwipiepy import Kiwi
    return Kiwi()


@lru_cache(maxsize=1)
def embedder():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(EMB_MODEL, device=device)


def morph_tokens(text):
    toks = [t.form.lower() for t in kiwi().tokenize(text) if t.tag in KEEP_TAGS]
    words = [w.lower() for w in re.findall(r"[0-9A-Za-z가-힣&]+", text)]
    return toks, words


def add_segments(con, vid, track, rows, model):
    n = 0
    for start, end, text in rows:
        toks, words = morph_tokens(text)
        morph = " ".join(dict.fromkeys(toks + words))
        cur = con.execute("INSERT INTO segment(video_id,track,start,end,text,morph,model) VALUES(?,?,?,?,?,?,?)",
                          (vid, track, start, end, text, morph, model))
        sid = cur.lastrowid
        con.execute("INSERT INTO fts(rowid, morph) VALUES(?,?)", (sid, morph))
        con.execute("INSERT INTO fts_tri(rowid, text) VALUES(?,?)", (sid, text))
        n += 1
    con.commit()
    return n


def embed_missing(con, log=print, batch=256):
    rows = con.execute(
        "SELECT seg_id, video_id, track, text FROM segment ORDER BY video_id, track, start").fetchall()
    missing = {r["seg_id"] for r in con.execute(
        "SELECT s.seg_id FROM segment s LEFT JOIN seg_vec v ON v.seg_id=s.seg_id WHERE v.seg_id IS NULL")}
    if not missing:
        return 0
    log(f"의미 벡터 계산: {len(missing)}문장 (첫 실행은 모델 약 0.5GB 내려받음)…")
    # 자동 자막은 줄 조각이 짧으므로 앞뒤 문장을 붙인 창으로 의미를 잡고, 시간은 가운데 문장 것을 쓴다
    ids, texts = [], []
    for i, r in enumerate(rows):
        if r["seg_id"] not in missing:
            continue
        ctx = [rows[j]["text"] for j in (i - 1, i, i + 1)
               if 0 <= j < len(rows) and rows[j]["video_id"] == r["video_id"] and rows[j]["track"] == r["track"]]
        ids.append(r["seg_id"])
        texts.append("passage: " + " ".join(ctx))
    model = embedder()
    for k in range(0, len(texts), batch):
        vecs = model.encode(texts[k:k + batch], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        con.executemany("INSERT OR REPLACE INTO seg_vec(seg_id, model, vec) VALUES(?,?,?)",
                        [(sid, EMB_MODEL, v.tobytes()) for sid, v in zip(ids[k:k + batch], vecs)])
        con.commit()
    log("의미 벡터 완료")
    return len(ids)
