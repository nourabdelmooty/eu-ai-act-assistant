"""
Read the EU AI Act (EUR-Lex HTML), split it into ARTICLES and ANNEXES, embed it, store it in ChromaDB.

  python ingest.py --mode paragraph    one chunk per numbered paragraph/point (default, recommended)
  python ingest.py --mode article      one chunk per article / annex (for comparison)
  python ingest.py --embed bge         use the BGE embedding model instead of MiniLM

Each mode is saved in its own collection, so both can exist side by side.
"""
import argparse
import re
from pathlib import Path

import chromadb
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

from search import EMBED_MODELS, collection_name

DATA_FILE = Path("data/ai_act.html")
DB_DIR = "chroma_db"
MAX_WORDS = 180          # the embedding model only reads ~250 words, so keep chunks shorter

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7,
         "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13}


def load_text(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    text = soup.get_text("\n").replace("\xa0", " ")           # EUR-Lex uses non-breaking spaces
    lines = [" ".join(line.split()) for line in text.splitlines()]
    # Drop headings written in capitals ("CHAPTER IV", "TRANSPARENCY OBLIGATIONS ...") but keep "ANNEX III"
    lines = [l for l in lines if l and not (l.isupper() and not re.fullmatch(r"ANNEX [IVX]+", l))]
    return "\n".join(lines)


def split_documents(text: str) -> list[dict]:
    """Split the law into articles and annexes. Each gets a unique id ('art-5', 'anx-3') and a label."""
    body, _, annex_part = text.partition("\nANNEX I\n")
    docs = []
    for part in re.split(r"\n(?=Article \d+\n)", "\n" + body):
        m = re.match(r"Article (\d+)\n(.*?)\n", part)
        if m:
            n = int(m.group(1))
            docs.append({"doc": f"art-{n}", "label": f"Art. {n}", "title": m.group(2), "text": part})
    if annex_part:
        for part in re.split(r"\n(?=ANNEX [IVX]+\n)", "\nANNEX I\n" + annex_part):
            m = re.match(r"ANNEX ([IVX]+)\n(.*?)\n", part)
            if m and m.group(1) in ROMAN:
                n = ROMAN[m.group(1)]
                docs.append({"doc": f"anx-{n}", "label": f"Annex {m.group(1)}",
                             "title": m.group(2), "text": part})
    return docs


def split_words(text: str, max_words: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def make_chunks(docs: list[dict], mode: str) -> list[dict]:
    chunks = []
    for d in docs:
        header = f"{d['label']} {d['title']}"
        if mode == "article":
            pieces = [d["text"]]
        else:
            body = d["text"].split("\n", 2)[-1]                      # text without heading + title
            paragraphs = re.split(r"\n(?=\d+\. )", "\n" + body)      # split at "1. ", "2. ", ...
            pieces = []
            for p in paragraphs:
                if p.strip():
                    pieces += split_words(p, MAX_WORDS)
            pieces = [f"{header}\n{p}" for p in pieces]              # every chunk knows its source
        for i, piece in enumerate(pieces):
            chunks.append({"id": f"{d['doc']}-{i}", "text": piece,
                           "meta": {"doc": d["doc"], "label": d["label"], "title": d["title"]}})
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["article", "paragraph"], default="paragraph")
    parser.add_argument("--embed", choices=list(EMBED_MODELS), default="minilm")
    args = parser.parse_args()
    mode, embed = args.mode, args.embed

    docs = split_documents(load_text(DATA_FILE))
    n_art = sum(d["doc"].startswith("art") for d in docs)
    n_anx = len(docs) - n_art
    print(f"Found {n_art} articles and {n_anx} annexes")      # expected: 113 and 13
    if not n_art:
        print("No articles found - check that data/ai_act.html is the full law.")
        return

    chunks = make_chunks(docs, mode)
    print(f"Mode '{mode}': {len(chunks)} chunks")

    model = SentenceTransformer(EMBED_MODELS[embed]["name"])
    embeddings = model.encode([c["text"] for c in chunks], show_progress_bar=True,
                              normalize_embeddings=True)

    client = chromadb.PersistentClient(path=DB_DIR)
    name = collection_name(mode, embed)
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    collection.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
                   embeddings=embeddings.tolist(), metadatas=[c["meta"] for c in chunks])
    print(f"Saved {collection.count()} chunks to collection '{name}'")


if __name__ == "__main__":
    main()
