"""
Search the EU AI Act (articles and annexes).

  python search.py "Do deepfakes have to be labelled?"
  python search.py --embed bge --hybrid "Do deepfakes have to be labelled?"

Options
  --mode    paragraph (default) or article chunks
  --embed   minilm (default, all-MiniLM-L6-v2) or bge (BAAI/bge-small-en-v1.5)
  --hybrid  combine meaning-based search (embeddings) with keyword search (BM25)
"""
import argparse
import re
from functools import lru_cache

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"

# Embedding models we can compare. BGE expects a short instruction in front of search queries.
EMBED_MODELS = {
    "minilm": {"name": "all-MiniLM-L6-v2", "query_prefix": ""},
    "bge": {"name": "BAAI/bge-small-en-v1.5",
            "query_prefix": "Represent this sentence for searching relevant passages: "},
}
DEFAULT_EMBED = "bge"         # best in evaluate.py (hit@1 75%, hit@5 100%)
DEFAULT_HYBRID = False        # hybrid did not help on top of BGE


def collection_name(mode: str, embed: str) -> str:
    return f"ai_act_{mode}" if embed == "minilm" else f"ai_act_{mode}_{embed}"


@lru_cache
def _model(embed: str):
    return SentenceTransformer(EMBED_MODELS[embed]["name"])


def _collection(mode: str, embed: str):
    return chromadb.PersistentClient(path=DB_DIR).get_collection(collection_name(mode, embed))


def _index(chunk_id: str) -> int:
    return int(chunk_id.rsplit("-", 1)[1])          # "art-5-3" -> 3


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache
def _bm25(mode: str, embed: str):
    """Keyword index over all chunks (built once, kept in memory)."""
    everything = _collection(mode, embed).get(include=["documents", "metadatas"])
    index = BM25Okapi([_tokens(d) for d in everything["documents"]])
    return index, everything


def _dense(question: str, mode: str, embed: str, n: int):
    cfg = EMBED_MODELS[embed]
    vec = _model(embed).encode([cfg["query_prefix"] + question], normalize_embeddings=True).tolist()
    r = _collection(mode, embed).query(query_embeddings=vec, n_results=n)
    return list(zip(r["ids"][0], r["metadatas"][0], r["distances"][0], r["documents"][0]))


def search_chunks(question: str, mode: str = "paragraph", n: int = 8,
                  embed: str | None = None, hybrid: bool | None = None):
    """Return the n best chunks as (id, metadata, score, text)."""
    embed = embed or DEFAULT_EMBED
    hybrid = DEFAULT_HYBRID if hybrid is None else hybrid
    if not hybrid:
        return _dense(question, mode, embed, n)

    # Hybrid: reciprocal rank fusion of the embedding ranking and the keyword (BM25) ranking
    pool = max(30, n)
    dense = _dense(question, mode, embed, pool)
    index, everything = _bm25(mode, embed)
    scores = index.get_scores(_tokens(question))
    top_kw = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:pool]

    fused, info = {}, {}
    for rank, (cid, meta, _s, doc) in enumerate(dense):
        fused[cid] = fused.get(cid, 0) + 1 / (60 + rank)
        info[cid] = (meta, doc)
    for rank, i in enumerate(top_kw):
        cid = everything["ids"][i]
        fused[cid] = fused.get(cid, 0) + 1 / (60 + rank)
        info[cid] = (everything["metadatas"][i], everything["documents"][i])
    best = sorted(fused, key=fused.get, reverse=True)[:n]
    return [(cid, info[cid][0], fused[cid], info[cid][1]) for cid in best]


def search(question: str, mode: str = "paragraph", k: int = 5, embed=None, hybrid=None):
    """Return the k best articles/annexes (best chunk each) as (metadata, score, text)."""
    best = {}
    for _cid, meta, score, doc in search_chunks(question, mode, k * 6, embed, hybrid):
        best.setdefault(meta["doc"], (meta, score, doc))
    return list(best.values())[:k]


def search_with_neighbours(question: str, mode: str = "paragraph", n: int = 6, window: int = 1,
                           embed=None, hybrid=None):
    """n best chunks plus the chunks right before/after each (same source), grouped, in reading order."""
    embed = embed or DEFAULT_EMBED
    hits = search_chunks(question, mode, n, embed, hybrid)
    doc_rank, wanted = {}, []
    for rank, (cid, meta, _s, _t) in enumerate(hits):
        doc_rank.setdefault(meta["doc"], rank)
        i = _index(cid)
        wanted += [f"{meta['doc']}-{j}" for j in range(i - window, i + window + 1) if j >= 0]
    got = _collection(mode, embed).get(ids=list(dict.fromkeys(wanted)))
    chunks = list(zip(got["ids"], got["metadatas"], got["documents"]))
    chunks.sort(key=lambda c: (doc_rank[c[1]["doc"]], _index(c[0])))
    return chunks


def search_small_to_big(question: str, mode: str = "paragraph", n: int = 6, window: int = 1,
                        max_full_chunks: int = 22, max_other_docs: int = 2, embed=None, hybrid=None):
    """
    Search small chunks, but give the model the WHOLE best-matching article (if not too long),
    plus neighbouring chunks from only the next `max_other_docs` articles. Fewer unrelated
    articles = less noise for a small model.
    """
    embed = embed or DEFAULT_EMBED
    chunks = search_with_neighbours(question, mode, n, window, embed, hybrid)
    if not chunks:
        return chunks
    top = chunks[0][1]["doc"]
    full = _collection(mode, embed).get(where={"doc": top})
    if len(full["ids"]) > max_full_chunks:
        allowed = list(dict.fromkeys(c[1]["doc"] for c in chunks))[:max_other_docs + 1]
        return [c for c in chunks if c[1]["doc"] in allowed]
    full_chunks = sorted(zip(full["ids"], full["metadatas"], full["documents"]), key=lambda c: _index(c[0]))
    others, kept_docs = [], []
    for c in chunks:
        d = c[1]["doc"]
        if d == top:
            continue
        if d not in kept_docs:
            if len(kept_docs) >= max_other_docs:
                continue
            kept_docs.append(d)
        others.append(c)
    return full_chunks + others


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    parser.add_argument("--mode", choices=["article", "paragraph"], default="paragraph")
    parser.add_argument("--embed", choices=list(EMBED_MODELS), default=DEFAULT_EMBED)
    parser.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    question = " ".join(args.question)
    print(f"\nQuestion: {question}  (mode: {args.mode}, embed: {args.embed}, hybrid: {args.hybrid})\n")
    for meta, score, doc in search(question, args.mode, embed=args.embed, hybrid=args.hybrid):
        snippet = doc.split("\n", 1)[-1][:200].replace("\n", " ")
        print(f"{meta['label']}: {meta['title']}  (score {score:.3f})")
        print("   ", snippet, "...\n")
