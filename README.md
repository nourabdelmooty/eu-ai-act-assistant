# EU AI Act Assistant

A RAG (retrieval-augmented generation) chatbot that answers questions about the EU AI Act
and cites the exact article each answer comes from.

**Status:** work in progress. Retrieval and answers work; systematic evaluation is next.

## How it works
1. The AI Act is split into its 113 articles and 13 annexes, and each of them into numbered paragraphs (max ~180 words per chunk).
2. Each chunk is embedded (`sentence-transformers`, BAAI/bge-small-en-v1.5, chosen by evaluation) and stored in ChromaDB.
3. **Small-to-big retrieval:** the question is matched against the small chunks (precise search),
   but the model receives the **full text of the best-matching article** (complete context),
   plus neighbouring chunks of other matching articles.
4. A local LLM (Ollama, `llama3.1:8b`) answers using only these excerpts and cites the articles and annexes.

## What I tried and what I learned
Test question: *"Is facial recognition in public spaces allowed?"*
(correct answer: real-time remote biometric identification in public spaces for law enforcement is
prohibited, except for three purposes in Art. 5(1)(h)(i)–(iii), with prior authorisation by a court or
independent authority, an impact assessment, registration and notification).

| Version | Change | Result |
|---|---|---|
| v1 | One chunk per article | Art. 5 not retrieved at all (the embedding model only reads ~250 words; Art. 5 is much longer) |
| v2 | Split articles into paragraphs | Art. 5 ranked first. On 4 test questions, correct article ranked first: 2/4 → 4/4 |
| v3 | LLM answers (llama3.2, 3B), one chunk per article | "Allowed with conditions": the model only saw the exceptions, not the prohibition |
| v4 | Top-8 chunks + prompt "rule before exceptions"; bigger model (llama3.1:8b) | Correct rule, but wrong authority and missing permitted purposes |
| v5 | Add neighbouring chunks; larger context window (8k tokens) | Correct authority (court / independent authority), purposes still missing: they were 2 chunks away |
| v6 | Small-to-big: full top article to the model | **Correct:** all three permitted purposes, authorisation, notification |

**Takeaways:** retrieval, context and model size are three separate sources of error.
Chunk size decides *whether* the right article is found; how much context the model gets decides
*whether the answer is complete*; a too-small model confuses conditions with exceptions.

## Retrieval evaluation (20 test questions)
`evaluate.py` runs 20 questions with known correct sources (`eval_questions.json`) and measures where the
correct article or annex is ranked (hit@1 = ranked first, hit@5 = in the top 5, MRR = mean reciprocal rank):

| Set-up | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Article chunks, MiniLM | 25% | 65% | 0.40 |
| Article chunks, MiniLM + keyword search (hybrid) | 45% | 75% | 0.56 |
| Paragraph chunks, MiniLM | 50% | 85% | 0.67 |
| Paragraph chunks, MiniLM + hybrid | 50% | 90% | 0.65 |
| **Paragraph chunks, BGE-small** | **75%** | **100%** | **0.84** |
| Paragraph chunks, BGE-small + hybrid | 75% | 95% | 0.83 |

**Findings**
- **Chunking matters most at first:** paragraph chunks doubled hit@1 (25% → 50%), because the embedding
  model only reads ~250 words per chunk and long articles were cut off.
- **The embedding model matters next:** switching from MiniLM to BGE-small raised hit@1 to 75% and found
  the correct source in the top 5 for all 20 questions. It fixed vocabulary mismatches such as
  "deepfakes" (the law writes "deep fake") and "companies that use an AI system" (the law says "deployers").
- **Keyword search (hybrid) helped the weak set-ups but not the best one:** it lifted article chunks a lot,
  but added noise on top of BGE. The final system therefore uses paragraph chunks + BGE without hybrid.
- Caveat: 20 questions is a small test set, so differences of one or two questions should not be over-read.

**Known limitations:** the test set is small (20 questions) and answer quality is reviewed manually.
This is a learning project, not legal advice.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ingest.py --mode paragraph --embed bge
python search.py "Is facial recognition in public spaces allowed?"
ollama pull llama3.1:8b
python ask.py "Is facial recognition in public spaces allowed?"
python evaluate.py              # retrieval evaluation on 20 test questions
```
