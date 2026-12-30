"""
Ask a question and get an answer from a local LLM (Ollama),
based ONLY on the retrieved parts of the AI Act, with article citations.

Before the first run:  ollama pull llama3.1:8b   (and/or: ollama pull llama3.2)
Run:  python ask.py "Is facial recognition in public spaces allowed?"
      python ask.py --model llama3.2 "..."          compare models
      python ask.py --no-full-article "..."         compare: neighbouring chunks only (v5)
      python ask.py --no-full-article --no-neighbours "..."   compare: plain top-8 chunks (v4)
      python ask.py --show-context "..."            print exactly what the model was given
"""
import argparse

import ollama

from search import search_chunks, search_small_to_big, search_with_neighbours

LLM = "llama3.1:8b"
CONTEXT_TOKENS = 12288     # Ollama's default context is small; without this, long prompts get cut off

PROMPT = """You are an assistant that explains the EU AI Act (Regulation (EU) 2024/1689).
Answer the question using ONLY the excerpts below.
- The law uses legal terms, while users use everyday words. Map them yourself:
  for example "facial recognition" is a form of "remote biometric identification",
  "chatbot" is an "AI system intended to interact directly with natural persons",
  "deepfake" is "image, audio or video content ... that is artificially generated or manipulated".
- Start with the general rule (e.g. whether something is prohibited). Then list the exceptions:
  the specific purposes or cases for which it is allowed (often listed as points (i), (ii), (iii)).
  Then the conditions and safeguards (who authorises it, assessments, registration, notification).
  Do not present a condition or procedure (e.g. urgency rules) as if it were an exception.
- Cite the article for every statement, like (Art. 5). Only give a paragraph or point number
  if it is visible in the excerpt; otherwise cite just the article.
- Only if none of the excerpts is related to the question, say: "I could not find this in the retrieved articles."
- Keep the answer clear, in plain English. This is not legal advice.

Excerpts:
{context}

Question: {question}
Answer:"""


def answer(question: str, model: str = LLM, neighbours: bool = True, mode: str = "paragraph",
           full_article: bool = True):
    if full_article:
        chunks = search_small_to_big(question, mode, n=6, window=1)
    elif neighbours:
        chunks = search_with_neighbours(question, mode, n=6, window=1)
    else:
        chunks = [(cid, meta, doc) for cid, meta, _d, doc in search_chunks(question, mode, n=8)]

    context = "\n\n".join(
        f"[Art. {meta['article']} - {meta['title']}]\n{doc.split(chr(10), 1)[-1]}"
        for _cid, meta, doc in chunks
    )
    reply = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
        options={"num_ctx": CONTEXT_TOKENS, "temperature": 0},
    )
    return reply["message"]["content"], chunks, context


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    parser.add_argument("--model", default=LLM)
    parser.add_argument("--no-neighbours", action="store_true")
    parser.add_argument("--no-full-article", action="store_true")
    parser.add_argument("--show-context", action="store_true")
    args = parser.parse_args()
    question = " ".join(args.question)

    text, chunks, context = answer(question, args.model, neighbours=not args.no_neighbours,
                                   full_article=not args.no_full_article)
    if args.show_context:
        print("\n===== CONTEXT GIVEN TO THE MODEL =====\n" + context + "\n======================================")
    setup = "full top article" if not args.no_full_article else (
        "neighbours" if not args.no_neighbours else "top-8 chunks")
    print(f"\nQuestion: {question}  (model: {args.model}, retrieval: {setup})\n")
    print(text)
    articles = list(dict.fromkeys(f"Art. {m['article']} ({m['title']})" for _c, m, _d in chunks))
    print(f"\nSources ({len(chunks)} chunks):", ", ".join(articles))
