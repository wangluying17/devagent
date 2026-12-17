
"""Bounded dependency evidence for individual tasks."""

from dataclasses import dataclass
from uuid import UUID

from devagent.orchestration.artifacts import (
    ArtifactRef,
    ArtifactStore,
    ArtifactStoreError,
    MAX_STORE_BYTES,
)


DEFAULT_EVIDENCE_BYTES = 16 * 1024


@dataclass(frozen=True, slots=True)
class ArtifactEvidence:
    """Selected dependency evidence."""

    reference: ArtifactRef
    content: str


@dataclass(frozen=True, slots=True)
class TaskContext:
    """Bounded evidence available to one workflow task."""

    workflow_id: UUID

    task_id: str

    selected: tuple[
        ArtifactEvidence, ...
    ]

    omitted: tuple[
        ArtifactRef, ...
    ]

    used_evidence_bytes: int

    max_evidence_bytes: int


def validate_evidence_budget(
    budget: int,
) -> None:

    if (
        type(budget) is not int
        or not 0 <= budget <= MAX_STORE_BYTES
    ):

        raise ValueError(
            "invalid task evidence budget"
        )


def build_task_context(
    store: ArtifactStore,
    task_id: str,
    references: tuple[ArtifactRef, ...],
    *,
    max_evidence_bytes: int = (
        DEFAULT_EVIDENCE_BYTES
    ),
) -> TaskContext:
    """Select complete artifacts within a byte budget."""

    validate_evidence_budget(
        max_evidence_bytes
    )

    expected = store.dependency_ids(
        task_id
    )

    by_source = {}

    for reference in references:

        if not isinstance(
            reference,
            ArtifactRef,
        ):

            raise ArtifactStoreError(
                "invalid context artifact reference"
            )

        source = reference.producer_task_id

        if source in by_source:

            raise ArtifactStoreError(
                "duplicate dependency artifact"
            )

        by_source[source] = reference

    if set(by_source) != set(expected):

        raise ArtifactStoreError(
            "context dependencies do not match task"
        )

    selected = []
    omitted = []

    used = 0

    # preserve the declared dependency order
    for source in expected:

        reference = by_source[source]

        # validate even artifacts that may be omitted
        content = store.read_for_task(
            reference,
            task_id,
        )

        if (
            used + reference.size_bytes
            > max_evidence_bytes
        ):

            omitted.append(
                reference
            )

            continue

        selected.append(
            ArtifactEvidence(
                reference=reference,
                content=content,
            )
        )

        used += reference.size_bytes

    return TaskContext(
        workflow_id=store.workflow_id,
        task_id=task_id,
        selected=tuple(selected),
        omitted=tuple(omitted),
        used_evidence_bytes=used,
        max_evidence_bytes=max_evidence_bytes,
    )
