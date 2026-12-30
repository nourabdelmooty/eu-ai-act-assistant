# EU AI Act Assistant

A RAG (retrieval-augmented generation) chatbot that answers questions about the EU AI Act
and cites the exact article each answer comes from.

**Status:** work in progress. Search over all articles works; next step is connecting a local LLM (Ollama).

## How it works
1. The AI Act is split into its 113 articles.
2. Each article is turned into an embedding (`sentence-transformers`) and stored in ChromaDB.
3. For a question, the most relevant articles are retrieved.
4. *(next)* A local LLM answers using only those articles and cites them.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ingest.py
python search.py "Is facial recognition in public spaces allowed?"
```
