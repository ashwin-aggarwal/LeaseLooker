"""
Estimate how many prompt tokens RAG saves compared with sending the whole lease.

This is a CHARACTER-COUNT ESTIMATE: tokens = len(text) / 4. No tokenizer is
downloaded, and no model, embedding or API call is made.

For every question in eval/qa_set.json it compares:
  (a) the RAG prompt: the prompt template filled with retrieved chunks
  (b) the same prompt template filled with the full lease text

(a) is computed two ways:
  - "BM25": the chunks BM25 actually retrieves (top NUM_CHUNKS), with no
    embedding calls. The live app also adds up to NUM_CHUNKS FAISS chunks.
  - "6-chunk bound": the hybrid retriever returns at most 2 * NUM_CHUNKS = 6
    chunks, so the prompt is filled with the 6 longest chunks in the lease.
    No real retrieval can produce a longer RAG prompt than this.

Usage: python eval/token_cost.py
Writes eval/token_cost.csv and the "token-cost" section of eval/results.md.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain_community.retrievers import BM25Retriever  # noqa: E402

from config import CHUNK_OVERLAP, CHUNK_SIZE, NUM_CHUNKS  # noqa: E402
from LeaseRAG import build_prompt_text, format_context, load_chunks, load_pages  # noqa: E402
from _report import update_section  # noqa: E402

CHARS_PER_TOKEN = 4
MAX_CHUNKS = 2 * NUM_CHUNKS  # BM25 top-k plus FAISS top-k, before de-duplication


def est_tokens(text: str) -> float:
    return len(text) / CHARS_PER_TOKEN


def reduction_pct(rag_tokens: float, full_tokens: float) -> float:
    return 100.0 * (1.0 - rag_tokens / full_tokens)


def main() -> None:
    items = json.loads((ROOT / "eval" / "qa_set.json").read_text())
    by_lease = defaultdict(list)
    for item in items:
        by_lease[item["lease"]].append(item)

    rows, summary = [], []
    for lease, lease_items in by_lease.items():
        pdf = str(ROOT / lease)
        full_context = format_context(load_pages(pdf))
        chunks = load_chunks(pdf)
        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = NUM_CHUNKS
        longest = sorted(chunks, key=lambda c: len(c.page_content), reverse=True)[:MAX_CHUNKS]
        bound_context = format_context(longest)

        lease_rows = []
        for item in lease_items:
            q = item["question"]
            full = est_tokens(build_prompt_text(q, full_context))
            rag_bm25 = est_tokens(build_prompt_text(q, format_context(bm25.invoke(q))))
            rag_bound = est_tokens(build_prompt_text(q, bound_context))
            lease_rows.append({
                "id": item["id"],
                "lease": lease,
                "full_prompt_tokens_est": round(full, 1),
                "rag_bm25_tokens_est": round(rag_bm25, 1),
                "rag_6chunk_bound_tokens_est": round(rag_bound, 1),
                "reduction_bm25_pct": round(reduction_pct(rag_bm25, full), 2),
                "reduction_6chunk_bound_pct": round(reduction_pct(rag_bound, full), 2),
            })
        rows.extend(lease_rows)
        summary.append({
            "lease": lease,
            "n": len(lease_rows),
            "chunks": len(chunks),
            "full": mean(r["full_prompt_tokens_est"] for r in lease_rows),
            "bm25": mean(r["rag_bm25_tokens_est"] for r in lease_rows),
            "bound": mean(r["rag_6chunk_bound_tokens_est"] for r in lease_rows),
            "mean_bm25": mean(r["reduction_bm25_pct"] for r in lease_rows),
            "min_bm25": min(r["reduction_bm25_pct"] for r in lease_rows),
            "mean_bound": mean(r["reduction_6chunk_bound_pct"] for r in lease_rows),
            "min_bound": min(r["reduction_6chunk_bound_pct"] for r in lease_rows),
        })

    out_csv = ROOT / "eval" / "token_cost.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "## Token cost (character-count estimate)",
        "",
        "**These are estimates from character counts (tokens = characters / 4), "
        "not tokenizer or billing measurements.** No model or API was called.",
        "",
        f"Settings: chunk size {CHUNK_SIZE} characters, overlap {CHUNK_OVERLAP}, "
        f"BM25 top {NUM_CHUNKS}, hybrid maximum {MAX_CHUNKS} chunks.",
        "",
        "Each row compares the RAG prompt with the same prompt carrying the full lease text, "
        "per question in `eval/qa_set.json`.",
        "",
        "| Lease | Questions | Chunks | Full-lease prompt (est. tokens, mean) | "
        f"RAG prompt, BM25 top {NUM_CHUNKS} (mean) | RAG prompt, {MAX_CHUNKS}-chunk bound (mean) | "
        f"Mean reduction (BM25) | Worst-case reduction ({MAX_CHUNKS}-chunk bound) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['lease']} | {s['n']} | {s['chunks']} | {s['full']:.0f} | {s['bm25']:.0f} | "
            f"{s['bound']:.0f} | {s['mean_bm25']:.1f}% | {s['min_bound']:.1f}% |"
        )
    lines += [
        "",
        f"- **Mean reduction (BM25)**: average over the lease's questions, using the "
        f"{NUM_CHUNKS} chunks BM25 actually retrieves.",
        f"- **Worst-case reduction ({MAX_CHUNKS}-chunk bound)**: the smallest reduction over "
        f"the lease's questions when the prompt holds the {MAX_CHUNKS} longest chunks in the lease, "
        "which is the most the hybrid retriever can return.",
        "- Other figures, for reference: "
        + "; ".join(
            f"{s['lease']} lowest BM25 reduction {s['min_bm25']:.1f}%, mean reduction under the bound {s['mean_bound']:.1f}%"
            for s in summary
        )
        + ".",
        "- The leases are short (5 to 6 pages). The percentage grows with document length, "
        "because the RAG prompt stays roughly constant in size.",
        "",
        "Per-question numbers: `eval/token_cost.csv`.",
    ]
    update_section("token-cost", "\n".join(lines))

    print("Token cost, character-count estimate (tokens = chars / 4)")
    for s in summary:
        print(
            f"  {s['lease']}: mean reduction (BM25 top {NUM_CHUNKS}) {s['mean_bm25']:.1f}%, "
            f"worst-case reduction ({MAX_CHUNKS}-chunk bound) {s['min_bound']:.1f}%"
        )
    print(f"Wrote {out_csv.relative_to(ROOT)} and eval/results.md")


if __name__ == "__main__":
    main()
