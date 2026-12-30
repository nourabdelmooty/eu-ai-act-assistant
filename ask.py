"""
Step 3: Ask a question and get an answer from a local LLM (Ollama),
based ONLY on the retrieved articles, with article citations.

Before the first run:  ollama pull llama3.1:8b   (and/or: ollama pull llama3.2)
Run:  python ask.py "Is facial recognition in public spaces allowed?"
      python ask.py --model llama3.2 "Is facial recognition in public spaces allowed?"
"""
import argparse

import ollama

from search import search_chunks

LLM = "llama3.1:8b"   # default model; compare with --model llama3.2

PROMPT = """You are an assistant that explains the EU AI Act (Regulation (EU) 2024/1689).
Answer the question using ONLY the excerpts below.
- The law uses legal terms, while users use everyday words. Map them yourself:
  for example "facial recognition" is a form of "remote biometric identification",
  "chatbot" is an "AI system intended to interact directly with natural persons",
  "deepfake" is "image, audio or video content ... that is artificially generated or manipulated".
- Cite the article for every statement, like (Art. 5).
- Start with the general rule (e.g. whether something is prohibited), then name the exceptions and conditions.
- Do not present an exception as if it were the general rule.
- Only if none of the excerpts is related to the question, say: "I could not find this in the retrieved articles."
- Keep the answer short and clear, in plain English. This is not legal advice.

Excerpts:
{context}

Question: {question}
Answer:"""


def answer(question: str, mode: str = "paragraph", n: int = 8, model: str = LLM) -> tuple[str, list]:
    # Give the model the 8 best chunks, even if several come from the same article.
    # (With only one chunk per article, Art. 5 was missing its main prohibition, 5(1)(h).)
    hits = search_chunks(question, mode, n)
    context = "\n\n".join(
        f"[Art. {meta['article']} - {meta['title']}]\n{doc.split(chr(10), 1)[-1]}"
        for meta, _dist, doc in hits
    )
    reply = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
    )
    return reply["message"]["content"], hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    parser.add_argument("--mode", choices=["article", "paragraph"], default="paragraph")
    parser.add_argument("--model", default=LLM)
    args = parser.parse_args()
    question = " ".join(args.question)

    text, hits = answer(question, args.mode, model=args.model)
    print(f"\nQuestion: {question}  (model: {args.model})\n")
    print(text)
    articles = list(dict.fromkeys(f"Art. {m['article']} ({m['title']})" for m, _, _ in hits))
    print("\nSources:", ", ".join(articles))
