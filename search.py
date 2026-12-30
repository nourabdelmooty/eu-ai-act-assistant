"""
Search the EU AI Act.

  python search.py "Is facial recognition in public spaces allowed?"
  python search.py --mode article "Is facial recognition in public spaces allowed?"
"""
import argparse
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache
def _model():
    return SentenceTransformer(MODEL_NAME)


def _collection(mode: str):
    return chromadb.PersistentClient(path=DB_DIR).get_collection(f"ai_act_{mode}")


def search_chunks(question: str, mode: str = "paragraph", n: int = 8):
    """Return the n best chunks as (id, metadata, distance, text)."""
    result = _collection(mode).query(
        query_embeddings=_model().encode([question]).tolist(), n_results=n
    )
    return list(zip(result["ids"][0], result["metadatas"][0],
                    result["distances"][0], result["documents"][0]))


def search_with_neighbours(question: str, mode: str = "paragraph", n: int = 6, window: int = 1):
    """
    Find the n best chunks, then also add the chunks right before and after each one
    (same article). Long articles like Art. 5 are split into several chunks, and the
    key details are often in the chunk next to the one that matched.
    Returns (id, metadata, text), grouped by article (best article first), in reading order.
    """
    hits = search_chunks(question, mode, n)
    article_rank = {}                                   # article number -> rank of its best hit
    wanted = []
    for rank, (cid, meta, _dist, _doc) in enumerate(hits):
        article_rank.setdefault(meta["article"], rank)
        _, art, idx = cid.split("-")
        wanted += [f"art-{art}-{j}" for j in range(int(idx) - window, int(idx) + window + 1) if j >= 0]
    wanted = list(dict.fromkeys(wanted))                # remove duplicates

    got = _collection(mode).get(ids=wanted)             # ids that don't exist are simply skipped
    chunks = list(zip(got["ids"], got["metadatas"], got["documents"]))
    chunks.sort(key=lambda c: (article_rank[c[1]["article"]], int(c[0].split("-")[2])))
    return chunks


def search_small_to_big(question: str, mode: str = "paragraph", n: int = 6,
                        window: int = 1, max_full_chunks: int = 22):
    """
    "Small-to-big" retrieval: search with small chunks (precise), but give the model
    the WHOLE text of the best-matching article (complete context), as long as it is not
    too long. For the other matching articles, add neighbouring chunks as before.
    """
    chunks = search_with_neighbours(question, mode, n, window)
    if not chunks:
        return chunks
    top_article = chunks[0][1]["article"]
    full = _collection(mode).get(where={"article": top_article})
    if len(full["ids"]) > max_full_chunks:              # very long article: keep neighbours only
        return chunks
    full_chunks = sorted(zip(full["ids"], full["metadatas"], full["documents"]),
                         key=lambda c: int(c[0].split("-")[2]))
    rest = [c for c in chunks if c[1]["article"] != top_article]
    return full_chunks + rest


def search(question: str, mode: str = "paragraph", k: int = 5):
    """Return the k best ARTICLES (best chunk per article) as (metadata, distance, text)."""
    best = {}
    for _cid, meta, dist, doc in search_chunks(question, mode, k * 6):
        best.setdefault(meta["article"], (meta, dist, doc))
    return list(best.values())[:k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    parser.add_argument("--mode", choices=["article", "paragraph"], default="paragraph")
    args = parser.parse_args()
    question = " ".join(args.question)
    print(f"\nQuestion: {question}  (mode: {args.mode})\n")
    for meta, dist, doc in search(question, args.mode):
        snippet = doc.split("\n", 1)[-1][:200].replace("\n", " ")
        print(f"Article {meta['article']}: {meta['title']}  (distance {dist:.3f})")
        print("   ", snippet, "...\n")
