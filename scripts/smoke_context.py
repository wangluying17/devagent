from devagent.context.indexer import RepositoryIndexer


def main():

    print("=== Step 1: Index Python Workspace ===")

    indexer = RepositoryIndexer(
        workspace="examples/calculator",
        max_files=500,
        max_lines=60,
    )

    index = indexer.build()

    print("Indexed files:", index.file_count)
    print("Generated chunks:", index.chunk_count)
    print("Issues:", len(index.issues))
    print("Truncated:", index.truncated)

    assert index.file_count == 1
    assert index.chunk_count == 4
    assert not index.issues

    print("\n=== Step 2: Inspect Code Chunks ===")

    for chunk in index.chunks:

        print("\nChunk ID:", chunk.chunk_id)
        print("Symbol:", chunk.symbol)
        print("Kind:", chunk.kind)

        print(
            "Lines:",
            chunk.start_line,
            "-",
            chunk.end_line,
        )

        print(chunk.content)

    # verify the original arithmetic defect
    add_chunk = next(
        chunk
        for chunk in index.chunks
        if chunk.symbol == "add"
    )

    assert "return a - b" in add_chunk.content

    print("\n=== Step 3: Index Career Documents ===")

    career_indexer = RepositoryIndexer(
        workspace="examples/career"
    )

    career_index = career_indexer.build()

    print(
        "Indexed files:",
        career_index.indexed_files,
    )

    assert career_index.file_count == 2

    assert all(
        chunk.kind == "document"
        for chunk in career_index.chunks
    )

    print("\nAll context smoke tests passed.")


if __name__ == "__main__":
    main()
