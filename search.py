"""
Step 2: Test the search. Shows the 5 most relevant ARTICLES for a question.

  python search.py "Is facial recognition in public spaces allowed?"
  python search.py --mode article "Is facial recognition in public spaces allowed?"
"""
import argparse

import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "chroma_db"
MODEL_NAME = "all-MiniLM-L6-v2"


def search_chunks(question: str, mode: str = "paragraph", n: int = 8):
    """Return the n best chunks (several may come from the same article)."""
    model = SentenceTransformer(MODEL_NAME)
    collection = chromadb.PersistentClient(path=DB_DIR).get_collection(f"ai_act_{mode}")
    result = collection.query(query_embeddings=model.encode([question]).tolist(), n_results=n)
    return list(zip(result["metadatas"][0], result["distances"][0], result["documents"][0]))


def search(question: str, mode: str = "paragraph", k: int = 5):
    model = SentenceTransformer(MODEL_NAME)
    collection = chromadb.PersistentClient(path=DB_DIR).get_collection(f"ai_act_{mode}")
    result = collection.query(query_embeddings=model.encode([question]).tolist(), n_results=k * 6)
    # Several chunks can come from the same article: keep only the best chunk per article
    best = {}
    for meta, dist, doc in zip(result["metadatas"][0], result["distances"][0], result["documents"][0]):
        if meta["article"] not in best:
            best[meta["article"]] = (meta, dist, doc)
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
