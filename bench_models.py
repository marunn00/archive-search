"""텍스트 스택 모델 비교: dense(±rerank) Recall@5/10, MRR@10, 색인 시간, 질의 지연.

.venv/bin/python bench_models.py --dense e5 [--rerank bge-reranker qwen3-reranker ...]
archive.db는 읽기 전용. 임베딩 캐시: data/bench/emb_<dense>.npy, 결과: data/bench/result_<dense>[__<rerank>].json
"""
import argparse
import csv
import gc
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch

from common import DATA
from eval_v2 import overlaps, parse_spans

BENCH = DATA / "bench"
TOPN = 30
DENSE = {
    "e5": dict(name="intfloat/multilingual-e5-small", q="query: ", p="passage: "),
    "kure": dict(name="nlpai-lab/KURE-v1", q="", p=""),
    "bge-m3": dict(name="BAAI/bge-m3", q="", p=""),
    "qwen3-emb": dict(name="Qwen/Qwen3-Embedding-0.6B", p="",
                      q="Instruct: Given a Korean search query, retrieve broadcast transcript passages that answer it\nQuery: "),
}
RERANK = {"bge-reranker": "BAAI/bge-reranker-v2-m3", "qwen3-reranker": "Qwen/Qwen3-Reranker-0.6B"}
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def load_rows():
    con = sqlite3.connect(f"file:{DATA / 'archive.db'}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT seg_id, video_id, track, start, end, text FROM segment "
                       "ORDER BY video_id, track, start").fetchall()
    con.close()
    texts = []
    for i, r in enumerate(rows):
        ctx = [rows[j]["text"] for j in (i - 1, i, i + 1)
               if 0 <= j < len(rows) and rows[j]["video_id"] == r["video_id"] and rows[j]["track"] == r["track"]]
        texts.append(" ".join(ctx))
    return [dict(r) for r in rows], texts


def free():
    gc.collect()
    if DEV == "mps":
        torch.mps.empty_cache()


def dense_stage(key, texts, queries):
    from sentence_transformers import SentenceTransformer
    cfg = DENSE[key]
    cache, meta = BENCH / f"emb_{key}.npy", BENCH / f"emb_{key}.json"
    model = SentenceTransformer(cfg["name"], device=DEV)
    model.max_seq_length = min(model.max_seq_length or 512, 512)
    if cache.exists():
        emb, index_s = np.load(cache), json.loads(meta.read_text())["index_s"]
    else:
        t0 = time.time()
        emb = model.encode([cfg["p"] + t for t in texts], batch_size=32, normalize_embeddings=True,
                           convert_to_numpy=True).astype(np.float32)
        sync()
        index_s = time.time() - t0
        np.save(cache, emb)
        meta.write_text(json.dumps({"index_s": index_s, "n": len(texts)}))
    qlat, tops = [], []
    model.encode([cfg["q"] + queries[0]], normalize_embeddings=True)
    for q in queries:
        t0 = time.time()
        qv = model.encode([cfg["q"] + q], normalize_embeddings=True, convert_to_numpy=True)[0]
        sims = emb @ qv
        top = np.argsort(-sims)[:TOPN]
        sync()
        qlat.append(time.time() - t0)
        tops.append(top.tolist())
    del model
    free()
    return tops, qlat, index_s


def make_reranker(key):
    name = RERANK[key]
    if key == "bge-reranker":
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(name, device=DEV, max_length=512)
        return lambda q, docs: ce.predict([(q, d) for d in docs], batch_size=32).tolist(), ce
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to(DEV).eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    pre = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
           'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    suf = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    inst = "Given a Korean search query, judge whether the broadcast transcript passage answers it"

    def score(q, docs):
        out = []
        for k in range(0, len(docs), 10):
            ps = [f"{pre}<Instruct>: {inst}\n<Query>: {q}\n<Document>: {d[:1500]}{suf}" for d in docs[k:k + 10]]
            enc = tok(ps, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(DEV)
            with torch.no_grad():
                lg = lm(**enc).logits[:, -1, :]
            out += torch.log_softmax(torch.stack([lg[:, no], lg[:, yes]], 1).float(), 1)[:, 1].exp().tolist()
        return out
    return score, lm


def metrics(ranked_lists, golds, rows):
    n = len(golds)
    r5 = r10 = rr = 0.0
    for lst, gold in zip(ranked_lists, golds):
        rank = next((i + 1 for i, ix in enumerate(lst[:10]) if any(overlaps(rows[ix], g) for g in gold)), None)
        r5 += bool(rank and rank <= 5)
        r10 += bool(rank)
        rr += 1 / rank if rank else 0
    return {"recall@5": round(r5 / n, 3), "recall@10": round(r10 / n, 3), "mrr@10": round(rr / n, 3), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True, choices=list(DENSE))
    ap.add_argument("--rerank", nargs="*", default=[], choices=list(RERANK))
    ap.add_argument("--gold", default="gold_set_v2.csv")
    args = ap.parse_args()
    BENCH.mkdir(exist_ok=True)
    gold_rows = [r for r in csv.DictReader(open(args.gold, encoding="utf-8-sig"))
                 if r["gold_source"] == "db_text" and r["gold"]]
    queries = [r["query"] for r in gold_rows]
    golds = [parse_spans(r["gold"]) for r in gold_rows]
    rows, texts = load_rows()
    tops, qlat, index_s = dense_stage(args.dense, texts, queries)
    base = {"dense": DENSE[args.dense]["name"], "device": DEV, "n_segments": len(rows),
            "index_s_per_1k": round(index_s / len(rows) * 1000, 2)}
    res = {**base, "reranker": None, **metrics(tops, golds, rows),
           "query_latency_ms_median": round(float(np.median(qlat)) * 1000, 1)}
    (BENCH / f"result_{args.dense}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(res)
    for rk in args.rerank:
        score, obj = make_reranker(rk)
        score(queries[0], texts[:3])
        reranked, lat = [], []
        for q, top, dl in zip(queries, tops, qlat):
            t0 = time.time()
            sc = score(q, [texts[i] for i in top])
            sync()
            lat.append(time.time() - t0 + dl)
            reranked.append([top[i] for i in np.argsort(-np.array(sc))])
        out = {**base, "reranker": RERANK[rk], "rerank_topn": TOPN, **metrics(reranked, golds, rows),
               "query_latency_ms_median": round(float(np.median(lat)) * 1000, 1)}
        (BENCH / f"result_{args.dense}__{rk}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(out)
        del score, obj
        free()


if __name__ == "__main__":
    main()
