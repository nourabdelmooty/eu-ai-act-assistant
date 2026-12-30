"""
Step 1: Read the EU AI Act (EUR-Lex HTML), split it, embed it, store it in ChromaDB.

Two ways of splitting, so you can compare them:
  python ingest.py --mode article      one chunk per article (113 chunks)
  python ingest.py --mode paragraph    one chunk per numbered paragraph (more, shorter chunks)

Each mode is saved in its own collection, so both can exist side by side.
"""
import argparse
import re
from pathlib import Path

import chromadb
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

DATA_FILE = Path("data/ai_act.html")
DB_DIR = "chroma_db"
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_WORDS = 180          # the embedding model only reads ~250 words, so keep chunks shorter


def load_text(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    text = soup.get_text("\n").replace("\xa0", " ")   # EUR-Lex uses non-breaking spaces
    lines = [" ".join(line.split()) for line in text.splitlines()]
    # Drop chapter/section headings so they don't stick to the end of the previous article
    # (headings are written in capitals, e.g. "CHAPTER IV" + "TRANSPARENCY OBLIGATIONS ...")
    lines = [l for l in lines if l and not (l.isupper() and not l.startswith("ANNEX"))]
    return "\n".join(lines)


def split_into_articles(text: str) -> list[dict]:
    parts = re.split(r"\n(?=Article \d+\n)", "\n" + text)
    articles = []
    for part in parts:
        match = re.match(r"Article (\d+)\n(.*?)\n", part)
        if not match:
            continue
        articles.append({"number": int(match.group(1)), "title": match.group(2), "text": part})
    if articles:
        articles[-1]["text"] = articles[-1]["text"].split("\nANNEX I\n")[0]
    return articles


def split_words(text: str, max_words: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def make_chunks(articles: list[dict], mode: str) -> list[dict]:
    chunks = []
    for a in articles:
        header = f"Article {a['number']} {a['title']}"
        if mode == "article":
            pieces = [a["text"]]
        else:
            body = a["text"].split("\n", 2)[-1]                     # text without "Article X\nTitle"
            paragraphs = re.split(r"\n(?=\d+\. )", "\n" + body)     # split at "1. ", "2. ", ...
            pieces = []
            for p in paragraphs:
                if p.strip():
                    pieces += split_words(p, MAX_WORDS)
            pieces = [f"{header}\n{p}" for p in pieces]             # every chunk knows its article
        for i, piece in enumerate(pieces):
            chunks.append({
                "id": f"art-{a['number']}-{i}",
                "text": piece,
                "meta": {"article": a["number"], "title": a["title"]},
            })
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["article", "paragraph"], default="paragraph")
    mode = parser.parse_args().mode

    articles = split_into_articles(load_text(DATA_FILE))
    print(f"Found {len(articles)} articles")
    if not articles:
        print("No articles found - check that data/ai_act.html is the full law.")
        return

    chunks = make_chunks(articles, mode)
    print(f"Mode '{mode}': {len(chunks)} chunks")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode([c["text"] for c in chunks], show_progress_bar=True)

    client = chromadb.PersistentClient(path=DB_DIR)
    name = f"ai_act_{mode}"
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(name)
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[c["meta"] for c in chunks],
    )
    print(f"Saved {collection.count()} chunks to collection '{name}'")


if __name__ == "__main__":
    main()
