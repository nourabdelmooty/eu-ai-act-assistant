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

PROMPT = """You are an assistant that explains the EU AI Act (Regulation (EU) 2024/1689) to non-lawyers.
Answer the question using ONLY the excerpts below. The first excerpt block is the most relevant article;
read ALL of its paragraphs before answering, because obligations are often spread over several paragraphs.

Vocabulary: the law uses legal terms, users use everyday words. Map them yourself, e.g.
"facial recognition" = "remote biometric identification"; "chatbot" = "AI system intended to interact
directly with natural persons"; "deepfake" = "deep fake"; "companies that use AI" = "deployers";
"companies that build/sell AI" = "providers".

Write the answer in exactly this structure:
**Short answer:** Yes / No / It depends, plus one sentence with the general rule.
  - If the law says something "shall be prohibited", start with "No, prohibited in principle" and then
    mention that narrow exceptions exist.
  - If the law says someone "shall disclose", "shall ensure" or "shall inform", start with "Yes".
  - Use "It depends" only if the excerpts contain no general rule.
**Who must do what:** one bullet per actor with their obligation (e.g. providers, deployers,
  law enforcement authorities). Only list actors the excerpts actually mention.
**Exceptions and special cases:** every exception or lighter rule in the excerpts, each as one bullet.
  Say which obligation each exception belongs to (e.g. "for AI-generated text only").
**Sources:** the articles/annexes you used.

Rules:
- The general rule comes first. Never make an exception sound like the main answer.
- Cite every statement, like (Art. 50) or (Annex III). Give a paragraph or point number only if it is
  visible in the excerpt.
- Do not add anything that is not in the excerpts. If none of the excerpts is related to the question,
  say: "I could not find this in the retrieved articles."
- Plain English, no legal advice.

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
        f"[{meta['label']} - {meta['title']}]\n{doc.split(chr(10), 1)[-1]}"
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
    articles = list(dict.fromkeys(f"{m['label']} ({m['title']})" for _c, m, _d in chunks))
    print(f"\nSources ({len(chunks)} chunks):", ", ".join(articles))
