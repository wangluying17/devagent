from collections.abc import Iterator


class ProviderResponseError(RuntimeError):
    """A completed provider response cannot be safely interpreted."""


def iter_leaf_errors(
    error: BaseException,
) -> Iterator[BaseException]:

    # recursively unwrap nested exception groups
    if isinstance(
        error,
        BaseExceptionGroup,
    ):

        for child in error.exceptions:

            yield from iter_leaf_errors(
                child
            )

    else:

        yield error
