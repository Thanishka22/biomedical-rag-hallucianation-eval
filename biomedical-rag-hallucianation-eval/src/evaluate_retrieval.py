"""
Phase 1: Baseline retrieval evaluation.

What this script does, in plain terms:
  1. Loads your 23 eval questions (each with a known correct pmid)
  2. For each question, embeds it the same way we embedded the abstracts,
     then asks ChromaDB: "which chunks are most similar to this question?"
  3. Checks: did the top result(s) come from the CORRECT pmid?
  4. Prints an accuracy score - this is your Phase 1 baseline number.

This baseline number is what Phase 2 (hybrid search, reranking) will try to beat.

Run:
  python src/evaluate_retrieval.py
"""

import json
import chromadb
from sentence_transformers import SentenceTransformer

EVAL_PATH = "eval/eval_questions.json"
CHROMA_DB_PATH = "data/chroma_db"
COLLECTION_NAME = "pubmed_alzheimers"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

TOP_K = 3  # how many chunks to retrieve per question


def load_eval_questions():
    with open(EVAL_PATH, "r") as f:
        data = json.load(f)
    return data["questions"]


def main():
    print("Loading eval questions...")
    questions = load_eval_questions()
    print(f"  Loaded {len(questions)} questions")

    print(f"Loading embedding model ({EMBEDDING_MODEL})...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    correct = 0
    results_log = []

    print(f"\nRunning retrieval for each question (top-{TOP_K})...\n")

    for q in questions:
        query_text = q["question"]
        expected_pmid = q["expected_pmid"]

        query_embedding = model.encode([query_text])[0].tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
        )

        retrieved_pmids = [meta["pmid"] for meta in results["metadatas"][0]]
        hit = expected_pmid in retrieved_pmids

        if hit:
            correct += 1

        status = "HIT " if hit else "MISS"
        print(f"[{status}] {q['id']}: expected pmid {expected_pmid}, got {retrieved_pmids}")

        results_log.append({
            "id": q["id"],
            "question": query_text,
            "expected_pmid": expected_pmid,
            "retrieved_pmids": retrieved_pmids,
            "hit": hit,
            "question_type": q.get("question_type", "unknown"),
        })

    accuracy = correct / len(questions) * 100

    print(f"\n{'='*50}")
    print(f"BASELINE RETRIEVAL ACCURACY: {correct}/{len(questions)} = {accuracy:.1f}%")
    print(f"{'='*50}")

    # Break down accuracy by question type - this is often the most interesting part
    by_type = {}
    for r in results_log:
        t = r["question_type"]
        by_type.setdefault(t, {"correct": 0, "total": 0})
        by_type[t]["total"] += 1
        if r["hit"]:
            by_type[t]["correct"] += 1

    print("\nBreakdown by question type:")
    for t, stats in by_type.items():
        pct = stats["correct"] / stats["total"] * 100
        print(f"  {t}: {stats['correct']}/{stats['total']} = {pct:.1f}%")

    # Save detailed results for later comparison against Phase 2
    with open("eval/phase1_baseline_results.json", "w") as f:
        json.dump({
            "accuracy": accuracy,
            "correct": correct,
            "total": len(questions),
            "details": results_log,
        }, f, indent=2)
    print("\nDetailed results saved to eval/phase1_baseline_results.json")


if __name__ == "__main__":
    main()
