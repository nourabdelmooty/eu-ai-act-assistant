"""
Evaluate the retrieval on a fixed set of test questions (eval_questions.json).

For each question we check where the correct article/annex appears in the search results:
  - hit@1 : correct source ranked first
  - hit@5 : correct source among the top 5
  - MRR   : mean reciprocal rank (1 = always first, 0.5 = on average second, ...)

  python evaluate.py                     compare all set-ups that are built (chunking x embedding x hybrid)
  python evaluate.py --answers           also generate LLM answers for manual review (slow)

Results are saved to results/ so you can put them in the README.
"""
import argparse
import csv
import json
from pathlib import Path

import chromadb

from search import EMBED_MODELS, collection_name, search

QUESTIONS = Path("eval_questions.json")
RESULTS = Path("results")
K = 5


def rank_of_expected(labels: list[str], expected: list[str]) -> int | None:
    """1-based rank of the first correct source, or None if not in the list."""
    for i, label in enumerate(labels, start=1):
        if label in expected:
            return i
    return None


def evaluate(setup: dict, questions: list[dict]) -> tuple[dict, list[dict]]:
    mode = setup["name"]
    rows = []
    for q in questions:
        labels = [meta["label"] for meta, _d, _t in
                  search(q["question"], setup["chunks"], K, embed=setup["embed"], hybrid=setup["hybrid"])]
        rank = rank_of_expected(labels, q["expected"])
        rows.append({"mode": mode, "question": q["question"], "expected": " / ".join(q["expected"]),
                     "rank": rank if rank else "-", "top5": ", ".join(labels)})
    ranks = [r["rank"] for r in rows]
    n = len(rows)
    summary = {
        "mode": mode,
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{K}": sum(isinstance(r, int) for r in ranks) / n,
        "MRR": sum(1 / r for r in ranks if isinstance(r, int)) / n,
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also save LLM answers (default set-up)")
    args = parser.parse_args()

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    RESULTS.mkdir(exist_ok=True)

    # Every set-up whose collection exists (run ingest.py for the ones you want to compare)
    existing = [c.name for c in chromadb.PersistentClient(path="chroma_db").list_collections()]
    setups = []
    for chunks in ["article", "paragraph"]:
        for embed in EMBED_MODELS:
            if collection_name(chunks, embed) not in existing:
                continue
            for hybrid in [False, True]:
                setups.append({"name": f"{chunks[:4]}-{embed}{'-hyb' if hybrid else ''}",
                               "chunks": chunks, "embed": embed, "hybrid": hybrid})
    modes = [s["name"] for s in setups]

    summaries, all_rows = [], []
    for setup in setups:
        print(f"Evaluating {setup['name']} ...")
        summary, rows = evaluate(setup, questions)
        summaries.append(summary)
        all_rows += rows

    # Per-question table
    print(f"\n{'Question':<52} {'Expected':<18} " + " ".join(f"{m:>15}" for m in modes))
    for q in questions:
        ranks = [next(r["rank"] for r in all_rows if r["mode"] == m and r["question"] == q["question"])
                 for m in modes]
        print(f"{q['question'][:51]:<52} {' / '.join(q['expected']):<18} "
              + " ".join(f"{str(r):>15}" for r in ranks))

    # Summary
    print(f"\n{'Set-up':<20} {'hit@1':>7} {'hit@' + str(K):>7} {'MRR':>7}")
    for s in summaries:
        print(f"{s['mode']:<20} {s['hit@1']:>7.0%} {s['hit@' + str(K)]:>7.0%} {s['MRR']:>7.2f}")

    with open(RESULTS / "retrieval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    (RESULTS / "retrieval_summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"\nSaved results to {RESULTS}/")

    if args.answers:
        from ask import answer
        out = []
        for i, q in enumerate(questions, 1):
            print(f"Answering {i}/{len(questions)}: {q['question']}")
            text, chunks, _ = answer(q["question"])
            out.append(f"## {q['question']}\nExpected source: {', '.join(q['expected'])}\n\n{text}\n\n"
                       "Correct? [ ] yes  [ ] partly  [ ] no\n")
        (RESULTS / "answers_for_review.md").write_text("\n".join(out), encoding="utf-8")
        print(f"Saved answers to {RESULTS}/answers_for_review.md - mark each one as correct/partly/no.")


if __name__ == "__main__":
    main()
