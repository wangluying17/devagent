import argparse

from statistics import median
from time import perf_counter

from eval_bm25 import CASES

from devagent.context.bm25 import BM25Retriever

from devagent.context.embeddings import (
    E5EmbeddingProvider,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MODEL_REVISION,
)

from devagent.context.indexer import (
    RepositoryIndexer,
)

from devagent.context.vector import (
    VectorRetriever,
)


def evaluate(
    name,
    retriever,
    top_k,
):

    hit_count = 0
    reciprocal_rank_sum = 0.0

    latencies = []

    print(f"\n=== {name} Evaluation ===")

    for query, path, symbol in CASES:

        start = perf_counter()

        hits = retriever.search(
            query,
            top_k=top_k,
        )

        latencies.append(
            (perf_counter() - start) * 1000
        )

        rank = None

        print(f"\nQuery: {query}")

        for position, hit in enumerate(
            hits,
            start=1,
        ):

            print(
                f"{position}. "
                f"{hit.chunk.path} | "
                f"{hit.chunk.symbol} | "
                f"{hit.score:.4f}"
            )

            if (
                rank is None
                and hit.chunk.path == path
                and hit.chunk.symbol == symbol
            ):

                rank = position

        if rank is not None:

            hit_count += 1
            reciprocal_rank_sum += 1 / rank

            print(f"Result: HIT at rank {rank}")

        else:

            print("Result: MISS")

    return {
        "hit_rate": hit_count / len(CASES),
        "mrr": reciprocal_rank_sum / len(CASES),
        "median_latency": median(latencies),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workspace",
        required=True,
    )

    args = parser.parse_args()

    top_k = 3

    # use the same frozen corpus for both retrievers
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

    if index.issues or index.truncated:

        raise RuntimeError(
            "Evaluation corpus is incomplete"
        )

    # verify all labeled targets exist
    symbols = {
        (chunk.path, chunk.symbol)
        for chunk in index.chunks
    }

    for _, path, symbol in CASES:

        if (path, symbol) not in symbols:

            raise RuntimeError(
                f"Missing target: {path}::{symbol}"
            )

    # build the lexical retrieval index
    start = perf_counter()

    bm25 = BM25Retriever(
        index.chunks
    )

    bm25_build_time = (
        perf_counter() - start
    )

    bm25_results = evaluate(
        "BM25",
        bm25,
        top_k,
    )

    # load the semantic retrieval model
    start = perf_counter()

    provider = E5EmbeddingProvider()

    model_load_time = (
        perf_counter() - start
    )

    print(
        "\nEmbedding model:",
        DEFAULT_EMBEDDING_MODEL,
    )

    print(
        "Model revision:",
        DEFAULT_MODEL_REVISION,
    )

    # build the semantic retrieval index
    start = perf_counter()

    vector = VectorRetriever(
        index.chunks,
        provider,
    )

    vector_build_time = (
        perf_counter() - start
    )

    # warm up the query encoder before evaluation
    vector.search("warm up", top_k=1)

    vector_results = evaluate(
        "Embedding",
        vector,
        top_k,
    )

    print("\n=== Comparison Summary ===")

    print(
        f"{'Method':<12}"
        f"{'Hit@3':>12}"
        f"{'MRR@3':>12}"
        f"{'P50 (ms)':>14}"
        f"{'Build (s)':>14}"
    )

    for name, results, build_time in [
        (
            "BM25",
            bm25_results,
            bm25_build_time,
        ),
        (
            "Embedding",
            vector_results,
            vector_build_time,
        ),
    ]:

        print(
            f"{name:<12}"
            f"{results['hit_rate']:>12.2%}"
            f"{results['mrr']:>12.4f}"
            f"{results['median_latency']:>14.3f}"
            f"{build_time:>14.3f}"
        )

    print(
        "\nModel load time:",
        round(model_load_time, 3),
        "seconds",
    )


if __name__ == "__main__":
    main()
