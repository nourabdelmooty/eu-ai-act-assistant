# EU AI Act Assistant

A RAG (retrieval-augmented generation) chatbot that answers questions about the EU AI Act
and cites the exact article each answer comes from.

**Status:** work in progress. Retrieval works; answers come from a local LLM (Ollama, llama3.2).

## How it works
1. The AI Act is split into its 113 articles, and each article into numbered paragraphs.
2. Each chunk is turned into an embedding (`sentence-transformers`, all-MiniLM-L6-v2) and stored in ChromaDB.
3. For a question, the most relevant chunks are retrieved (best chunk per article).
4. A local LLM (Ollama) answers using only those excerpts and cites the articles.

## First results
On 4 test questions, splitting articles into paragraphs raised the share of questions where the
correct article was ranked first from 2/4 to 4/4 (e.g. "Is facial recognition in public spaces allowed?"
only finds Art. 5 with paragraph chunks, because the embedding model reads ~250 words per chunk).
A larger test set (20 questions) is next.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ingest.py --mode paragraph
python search.py "Is facial recognition in public spaces allowed?"
ollama pull llama3.2
python ask.py "Is facial recognition in public spaces allowed?"
```
