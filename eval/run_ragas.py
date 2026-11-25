"""
RAGAS evaluation of LeaseLooker, run entirely on local Ollama models.

For every question in eval/qa_set.json this script:
  1. answers it with LeaseRAG (provider="ollama")
  2. scores faithfulness, answer_relevancy, context_precision and
     context_recall with RAGAS, using a local Ollama model as the judge and
     local Ollama embeddings

It never calls a paid API: the provider is forced to "ollama", the judge and
embeddings are passed to RAGAS explicitly, and any OPENAI_API_KEY in the
environment is removed before anything is imported.

Rows that the judge fails to score (RAGAS could not parse its output, or the
call errored or timed out) are counted, listed and excluded from the means.
They are never dropped silently.

Usage:
    python eval/run_ragas.py                 # full run
    python eval/run_ragas.py --limit 4       # quick smoke test
    python eval/run_ragas.py --reuse-answers # re-judge saved answers

Writes eval/results.csv, eval/answers.json and the "ragas" section of
eval/results.md.
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.request
import warnings
from collections import defaultdict
from datetime import date
from pathlib import Path

# Safety: no paid API can be reached from this script.
for _var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COHERE_API_KEY", "GOOGLE_API_KEY"):
    os.environ.pop(_var, None)
os.environ["PROVIDER"] = "ollama"
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry
warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL_DIR))

from config import (  # noqa: E402
    BM25_WEIGHT, CHUNK_OVERLAP, CHUNK_SIZE, FAISS_WEIGHT, NUM_CHUNKS,
    OLLAMA_BASE_URL, OLLAMA_EMBEDDING_MODEL, OLLAMA_MODEL, OLLAMA_NUM_CTX,
)
from _report import update_section  # noqa: E402

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def check_ollama(models: list) -> None:
    """Stop with the exact fix if Ollama is down or a model is not pulled."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=10) as resp:
            tags = json.load(resp)
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Cannot reach Ollama at {OLLAMA_BASE_URL} ({exc}).\nStart it with: ollama serve")
    have = {m["name"] for m in tags.get("models", [])}
    have |= {name.split(":")[0] for name in have if name.endswith(":latest")}
    missing = [m for m in dict.fromkeys(models) if m not in have]
    if missing:
        cmds = "\n".join(f"  ollama pull {m}" for m in missing)
        sys.exit(f"Ollama model(s) not pulled: {', '.join(missing)}\nRun:\n{cmds}")


def generate_answers(items: list) -> list:
    """Answer every question with LeaseRAG on the Ollama provider."""
    from LeaseRAG import LeaseRAG

    by_lease = defaultdict(list)
    for item in items:
        by_lease[item["lease"]].append(item)

    records = []
    for lease, lease_items in by_lease.items():
        print(f"Indexing {lease} ...", flush=True)
        rag = LeaseRAG(str(ROOT / lease), provider="ollama")
        for item in lease_items:
            started = time.time()
            record = {**item, "answer": None, "contexts": [], "generation_error": None}
            try:
                out = rag.query(item["question"])
                record["answer"] = out["answer"]
                record["contexts"] = out["contexts"]
            except Exception as exc:  # noqa: BLE001
                record["generation_error"] = f"{type(exc).__name__}: {exc}"
            record["generation_seconds"] = round(time.time() - started, 1)
            records.append(record)
            print(f"  {item['id']} answered in {record['generation_seconds']}s", flush=True)
    return records


def judge(records: list, judge_model: str):
    """Score the answered records with RAGAS. Returns a pandas DataFrame."""
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness, ResponseRelevancy
    from ragas.run_config import RunConfig

    judge_llm = LangchainLLMWrapper(ChatOllama(
        model=judge_model, temperature=0, base_url=OLLAMA_BASE_URL, num_ctx=OLLAMA_NUM_CTX,
    ))
    judge_embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    )
    metrics = [
        Faithfulness(name="faithfulness", llm=judge_llm),
        ResponseRelevancy(name="answer_relevancy", llm=judge_llm, embeddings=judge_embeddings),
        ContextPrecision(name="context_precision", llm=judge_llm),
        ContextRecall(name="context_recall", llm=judge_llm),
    ]
    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["contexts"],
            "reference": r["ground_truth"],
        }
        for r in records
    ])
    result = evaluate(
        dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=RunConfig(timeout=600, max_retries=3, max_wait=30, max_workers=2),
        raise_exceptions=False,
    )
    return result.to_pandas()


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, help="only evaluate the first N questions")
    parser.add_argument("--judge-model", default=OLLAMA_MODEL,
                        help=f"Ollama model used as the RAGAS judge (default: {OLLAMA_MODEL})")
    parser.add_argument("--reuse-answers", action="store_true",
                        help="skip generation and re-judge eval/answers.json")
    args = parser.parse_args()

    import pandas as pd

    check_ollama([OLLAMA_MODEL, args.judge_model, OLLAMA_EMBEDDING_MODEL])

    items = json.loads((EVAL_DIR / "qa_set.json").read_text())
    if args.limit:
        items = items[: args.limit]

    answers_path = EVAL_DIR / "answers.json"
    if args.reuse_answers:
        records = json.loads(answers_path.read_text())
        if args.limit:
            records = records[: args.limit]
    else:
        records = generate_answers(items)
        answers_path.write_text(json.dumps(records, indent=2, ensure_ascii=False))

    answered = [r for r in records if not r["generation_error"]]
    print(f"Judging {len(answered)} answers with {args.judge_model} ...", flush=True)
    scores = judge(answered, args.judge_model) if answered else pd.DataFrame(columns=METRICS)

    # One row per question, including the ones that failed.
    rows, score_idx = [], 0
    for record in records:
        row = {
            "id": record["id"], "lease": record["lease"], "page": record["page"],
            "question": record["question"], "ground_truth": record["ground_truth"],
            "answer": record["answer"], "num_contexts": len(record["contexts"]),
        }
        if record["generation_error"]:
            row.update({m: float("nan") for m in METRICS})
            failed = ["generation"]
        else:
            row.update({m: scores.iloc[score_idx][m] for m in METRICS})
            failed = [m for m in METRICS if is_missing(row[m])]
            score_idx += 1
        row["excluded"] = bool(failed)
        row["failed_metrics"] = ";".join(failed)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(EVAL_DIR / "results.csv", index=False)

    kept = df[~df["excluded"]]
    excluded = df[df["excluded"]]
    means = {m: (kept[m].mean() if len(kept) else float("nan")) for m in METRICS}
    metric_failures = {m: int(df[m].isna().sum()) for m in METRICS}

    lines = [
        "## RAGAS scores",
        "",
        f"Run date: {date.today().isoformat()}. Everything ran locally through Ollama; "
        "no paid API was called.",
        "",
        "| Role | Model |",
        "|---|---|",
        f"| Generator (answers the question) | `{OLLAMA_MODEL}` via Ollama |",
        f"| Judge (RAGAS scoring) | `{args.judge_model}` via Ollama |",
        f"| Embeddings (retrieval and answer_relevancy) | `{OLLAMA_EMBEDDING_MODEL}` via Ollama |",
        "",
        f"Retrieval: hybrid BM25 ({BM25_WEIGHT}) + FAISS ({FAISS_WEIGHT}), top {NUM_CHUNKS} from each, "
        f"chunk size {CHUNK_SIZE} characters, overlap {CHUNK_OVERLAP}.",
        "",
        f"Questions: {len(df)} from `eval/qa_set.json`"
        + (" (partial run, `--limit` was used)" if args.limit else "")
        + f". Scored on all four metrics: {len(kept)}. **Excluded: {len(excluded)}.**",
        "",
        f"| Metric | Mean over the {len(kept)} fully scored rows | Rows where this metric failed |",
        "|---|---|---|",
    ]
    for m in METRICS:
        lines.append(f"| {m} | {means[m]:.3f} | {metric_failures[m]} |")
    lines += [
        "",
        "A row is excluded from every mean if any one of its four metrics could not be scored "
        "(RAGAS could not parse the judge's output, or the judge call errored or timed out).",
    ]
    if len(excluded):
        lines += ["", "Excluded rows:", ""]
        lines += [f"- `{r.id}`: failed {r.failed_metrics}" for r in excluded.itertuples()]
    lines += [
        "",
        "Caveats: the generator and the judge are the same small local model unless a different "
        "`--judge-model` is named above, so the judge is not independent, and an 8B model is a "
        "weaker judge than the large hosted models RAGAS is usually run with. The question set is "
        "small and covers two leases. Treat these as indicative, not as a benchmark.",
        "",
        "Per-question scores: `eval/results.csv`. Raw answers and retrieved contexts: `eval/answers.json`.",
    ]
    update_section("ragas", "\n".join(lines))

    print("\nRAGAS means "
          f"(generator {OLLAMA_MODEL}, judge {args.judge_model}, embeddings {OLLAMA_EMBEDDING_MODEL})")
    for m in METRICS:
        print(f"  {m:18s} {means[m]:.3f}   (failed on {metric_failures[m]} row(s))")
    print(f"Rows: {len(df)} total, {len(kept)} scored, {len(excluded)} excluded")
    if len(excluded):
        print("Excluded: " + ", ".join(f"{r.id} [{r.failed_metrics}]" for r in excluded.itertuples()))
    print("Wrote eval/results.csv and eval/results.md")


if __name__ == "__main__":
    main()
