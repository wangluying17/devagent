import argparse

from time import perf_counter

from eval_bm25 import CASES
from eval_embeddings import evaluate

from devagent.context.indexer import RepositoryIndexer
from devagent.context.bm25 import BM25Retriever
from devagent.context.embeddings import E5EmbeddingProvider
from devagent.context.vector import VectorRetriever
from devagent.context.retriever import HybridRetriever


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workspace",
        required=True,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
    )

    args = parser.parse_args()

    top_k = 3

    index = RepositoryIndexer(
        args.workspace
    ).build()

    print("=== Evaluation Configuration ===")

    print("Files:", index.file_count)
    print("Chunks:", index.chunk_count)
    print("Issues:", len(index.issues))
    print("Truncated:", index.truncated)
    print("Queries:", len(CASES))
    print("Top-K:", top_k)

    print(
        "Candidate-K:",
        args.candidate_k,
    )

    print("RRF-K:", args.rrf_k)

    # require the frozen development corpus
    if (
        index.file_count != 26
        or index.chunk_count != 128
        or index.issues
        or index.truncated
    ):

        raise RuntimeError(
            "Expected the frozen corpus "
            "of 26 files and 128 chunks"
        )

    symbols = {
        (chunk.path, chunk.symbol)
        for chunk in index.chunks
    }

    for _, path, symbol in CASES:

        if (path, symbol) not in symbols:

            raise RuntimeError(
                f"Missing target: {path}::{symbol}"
            )

    # build the lexical index
    start = perf_counter()

    bm25 = BM25Retriever(
        index.chunks
    )

    bm25_build_time = (
        perf_counter() - start
    )

    # load the semantic model
    start = perf_counter()

    provider = E5EmbeddingProvider()

    model_load_time = (
        perf_counter() - start
    )

    # build the vector index
    start = perf_counter()

    vector = VectorRetriever(
        index.chunks,
        provider,
    )

    vector_build_time = (
        perf_counter() - start
    )

    # reuse both existing retrieval indexes
    hybrid = HybridRetriever(
        bm25=bm25,
        vector=vector,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
    )

    retrievers = [
        ("BM25", bm25),
        ("Embedding", vector),
        ("Hybrid", hybrid),
    ]

    results = {}

    # warm up and evaluate each retrieval method
    for name, retriever in retrievers:

        retriever.search(
            "warm up",
            top_k=top_k,
        )

        results[name] = evaluate(
            name,
            retriever,
            top_k,
        )

    print("\n=== Comparison Summary ===")

    print(
        f"{'Method':<12}"
        f"{'Hit@3':>12}"
        f"{'MRR@3':>12}"
        f"{'P50 (ms)':>14}"
    )

    for name, metrics in results.items():

        print(
            f"{name:<12}"
            f"{metrics['hit_rate']:>12.2%}"
            f"{metrics['mrr']:>12.4f}"
            f"{metrics['median_latency']:>14.3f}"
        )

    print("\n=== Index Construction ===")

    print(
        "BM25 build:",
        round(bm25_build_time, 3),
        "seconds",
    )

    print(
        "Vector build:",
        round(vector_build_time, 3),
        "seconds",
    )

    print(
        "Combined index build:",
        round(
            bm25_build_time + vector_build_time,
            3,
        ),
        "seconds",
    )

    print(
        "Model load:",
        round(model_load_time, 3),
        "seconds",
    )

    print("\n=== Hybrid Source Tracking ===")

    for query, _, _ in CASES:

        print(f"\nQuery: {query}")

        hits = hybrid.search(
            query,
            top_k=top_k,
        )

        for rank, hit in enumerate(
            hits,
            start=1,
        ):

            print(
                f"{rank}. "
                f"{hit.chunk.symbol} | "
                f"{dict(hit.source_ranks)}"
            )


if __name__ == "__main__":
    main()
