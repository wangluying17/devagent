from dataclasses import dataclass
from pathlib import Path

from devagent.context.bm25 import BM25Retriever
from devagent.context.indexer import RepositoryIndexer
from devagent.context.models import RepositoryIndex
from devagent.context.retriever import Retriever, HybridRetriever

from devagent.context.budget import (
    BudgetConfig,
    ContextBudgetManager,
    ContextBudgetExceeded,
    PackedContext,
)

from devagent.context.compressor import (
    ContextCompressor,
    CompressionResult,
)


@dataclass(frozen=True)
class ContextInfo:

    mode: str
    indexed_files: int
    indexed_chunks: int
    index_issues: int
    index_truncated: bool
    retrieved_chunks: int
    selected_chunks: int
    initial_input_tokens: int


class ContextEngine:

    def __init__(
        self,
        mode: str = "none",
        budget: ContextBudgetManager | None = None,
        index: RepositoryIndex | None = None,
        retriever: Retriever | None = None,
    ):

        self.mode = mode
        self.index = index
        self.retriever = retriever

        self.budget = (
            budget
            if budget is not None
            else ContextBudgetManager()
        )

        self.compressor = ContextCompressor(
            budget=self.budget
        )

    def prepare(
        self,
        messages: list[dict],
        tools: list[dict],
    ) -> tuple[PackedContext, ContextInfo]:

        # validate mandatory input before retrieval
        self.budget.validate_input(
            messages,
            tools,
        )

        hits = []

        if self.retriever is not None:

            hits = self.retriever.search(
                messages[-1]["content"],
                top_k=10,
            )

        packed = self.budget.pack(
            messages,
            tools,
            hits,
        )

        info = ContextInfo(
            mode=self.mode,
            indexed_files=(
                self.index.file_count
                if self.index is not None
                else 0
            ),
            indexed_chunks=(
                self.index.chunk_count
                if self.index is not None
                else 0
            ),
            index_issues=(
                len(self.index.issues)
                if self.index is not None
                else 0
            ),
            index_truncated=(
                self.index.truncated
                if self.index is not None
                else False
            ),
            retrieved_chunks=len(hits),
            selected_chunks=len(packed.hits),
            initial_input_tokens=packed.input_tokens,
        )

        return packed, info
    def fit_round(
        self,
        messages: list[dict],
        tools: list[dict],
        initial_context: PackedContext,
    ) -> tuple[CompressionResult, int, int]:

        # keep the original user task separate from evidence
        base_messages = messages[:2]

        history = messages[2:]

        selected_hits = list(
            initial_context.hits
        )

        # measure the request with all initially selected evidence
        full_input = [
            messages[0],
            *initial_context.messages[1:],
            *history,
        ]

        full_tokens = self.budget.count_input(
            full_input,
            tools,
        )

        candidate_input = full_input

        # progressively remove low-ranked evidence
        for keep in range(
            len(selected_hits),
            -1,
            -1,
        ):

            if keep == len(selected_hits):

                packed = initial_context

            else:

                packed = self.budget.pack(
                    base_messages,
                    tools,
                    selected_hits[:keep],
                )

            candidate_input = [
                messages[0],
                *packed.messages[1:],
                *history,
            ]

            evicted_chunks = (
                len(selected_hits)
                - len(packed.hits)
            )

            try:

                # protect recent results whenever possible
                result = self.compressor.compress(
                    candidate_input,
                    tools,
                )

            except ContextBudgetExceeded:

                continue

            evidence_saved = (
                full_tokens
                - result.original_tokens
            )

            return (
                result,
                evicted_chunks,
                evidence_saved,
            )

        # all optional evidence has been removed
        # allow recent tool result compaction as a last resort
        result = self.compressor.compress(
            candidate_input,
            tools,
            allow_recent=True,
        )

        evidence_saved = (
            full_tokens
            - result.original_tokens
        )

        return (
            result,
            len(selected_hits),
            evidence_saved,
        )



def create_context_engine(
    workspace: str | Path,
    mode: str = "none",
    token_budget: int | None = None,
) -> ContextEngine | None:

    if mode not in {
        "none",
        "bm25",
        "embedding",
        "hybrid",
    }:

        raise ValueError(
            f"Unknown retrieval mode: {mode}"
        )

    # preserve the original execution mode by default
    if mode == "none" and token_budget is None:
        return None

    config = BudgetConfig(
        total_tokens=(
            token_budget
            if token_budget is not None
            else 12_000
        )
    )

    budget = ContextBudgetManager(config)

    # allow budget management without retrieval
    if mode == "none":

        return ContextEngine(
            mode=mode,
            budget=budget,
        )

    index = RepositoryIndexer(
        workspace
    ).build()

    retriever: Retriever

    if mode == "bm25":

        retriever = BM25Retriever(
            index.chunks
        )

    else:

        # load the semantic model only when requested
        from devagent.context.embeddings import (
            E5EmbeddingProvider,
        )

        from devagent.context.vector import (
            VectorRetriever,
        )

        vector = VectorRetriever(
            index.chunks,
            E5EmbeddingProvider(),
        )

        if mode == "embedding":

            retriever = vector

        else:

            retriever = HybridRetriever(
                bm25=BM25Retriever(index.chunks),
                vector=vector,
                candidate_k=10,
                rrf_k=60,
            )

    return ContextEngine(
        mode=mode,
        budget=budget,
        index=index,
        retriever=retriever,
    )
