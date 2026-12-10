import pytest

from devagent.context.indexer import RepositoryIndexer


def test_workspace_filtering(tmp_path):

    # create supported source files
    (tmp_path / "main.py").write_text(
        "def main():\n    return 1\n",
        encoding="utf-8",
    )

    package = tmp_path / "pkg"
    package.mkdir()

    (package / "worker.py").write_text(
        "def work():\n    return 2\n",
        encoding="utf-8",
    )

    # create excluded directories
    for name in [
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
    ]:

        folder = tmp_path / name
        folder.mkdir()

        (folder / "ignored.py").write_text(
            "ignored = True",
            encoding="utf-8",
        )

    # create unsupported and hidden files
    (tmp_path / ".hidden.py").write_text(
        "hidden = True",
        encoding="utf-8",
    )

    (tmp_path / "image.png").write_bytes(
        b"fake image"
    )

    # create a symbolic link
    (tmp_path / "linked.py").symlink_to(
        tmp_path / "main.py"
    )

    index = RepositoryIndexer(
        tmp_path
    ).build()

    assert index.indexed_files == (
        "main.py",
        "pkg/worker.py",
    )

    assert index.file_count == 2
    assert index.chunk_count == 2


def test_unreadable_files_are_recorded(tmp_path):

    (tmp_path / "valid.py").write_text(
        "value = 1",
        encoding="utf-8",
    )

    # exceed the existing file read limit
    (tmp_path / "large.py").write_text(
        "a" * 100_000,
        encoding="utf-8",
    )

    # create invalid utf-8 content
    (tmp_path / "invalid.txt").write_bytes(
        b"\xff\xfe\xff"
    )

    index = RepositoryIndexer(
        tmp_path
    ).build()

    assert index.file_count == 1

    assert index.indexed_files == (
        "valid.py",
    )

    assert {
        issue.path
        for issue in index.issues
    } == {
        "large.py",
        "invalid.txt",
    }


def test_index_file_budget(tmp_path):

    for number in range(5):

        (tmp_path / f"file_{number}.py").write_text(
            f"value = {number}",
            encoding="utf-8",
        )

    index = RepositoryIndexer(
        tmp_path,
        max_files=2,
    ).build()

    assert index.file_count == 2
    assert index.truncated is True


def test_deterministic_indexing(tmp_path):

    for name in [
        "z.py",
        "a.py",
        "m.py",
    ]:

        (tmp_path / name).write_text(
            "value = 1",
            encoding="utf-8",
        )

    indexer = RepositoryIndexer(tmp_path)

    first = indexer.build()
    second = indexer.build()

    assert first == second

    assert first.indexed_files == (
        "a.py",
        "m.py",
        "z.py",
    )

    assert not first.truncated


def test_index_more_than_100_files(tmp_path):

    # verify the indexer is independent of list_files limits
    for number in range(105):

        path = tmp_path / f"file_{number:03d}.py"

        path.write_text(
            f"value = {number}",
            encoding="utf-8",
        )

    index = RepositoryIndexer(
        tmp_path,
        max_files=200,
    ).build()

    assert index.file_count == 105
    assert index.chunk_count == 105
    assert not index.truncated


def test_invalid_workspace(tmp_path):

    with pytest.raises(ValueError):

        RepositoryIndexer(
            tmp_path / "missing"
        )
