import difflib
import hashlib
import json
import os
import re
import stat

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4


MAX_BYTES = 128 * 1024
MAX_FILES = 8
MAX_HUNKS = 64


class PatchError(ValueError):
    pass


class PatchApplyError(PatchError):
    def __init__(self, unrestored):
        self.unrestored = tuple(unrestored)

        super().__init__(
            "patch failed; rollback incomplete: " + ", ".join(unrestored)
            if unrestored else
            "patch failed; original content restored"
        )


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _path(value):
    if not isinstance(value, str) or len(value) > 512:
        raise PatchError("invalid patch path")

    parts = value.split("/")

    if any(
        not re.fullmatch(
            r"[A-Za-z0-9_-][A-Za-z0-9_.-]*",
            part,
        )
        or part in {
            "venv",
            "__pycache__",
            "node_modules",
        }
        for part in parts
    ) or not value.endswith(".py"):
        raise PatchError("unsupported patch path")

    return parts


def _lines(text):
    if not isinstance(text, str):
        raise PatchError("expected text")

    try:
        size = len(text.encode("utf-8"))

    except UnicodeError:
        raise PatchError(
            "invalid UTF-8 text"
        ) from None

    if (
        size > MAX_BYTES
        or "\r" in text
        or "\0" in text
    ):
        raise PatchError(
            "unsupported text format or size"
        )

    if text and not text.endswith("\n"):
        raise PatchError(
            "text must end with LF"
        )

    return (
        [
            line + "\n"
            for line in text[:-1].split("\n")
        ]
        if text else []
    )


def generate_diff(path, before, after):
    """generate a unified diff from original and modified text."""

    _path(path)

    old = _lines(before)
    new = _lines(after)

    result = "".join(
        difflib.unified_diff(
            old,
            new,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=3,
        )
    )

    _lines(result)

    if not result:
        raise PatchError("no changes")

    return result


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]


@dataclass(frozen=True)
class FilePatch:
    path: str
    hunks: tuple[Hunk, ...]


_HEADER = re.compile(
    r"@@ -(\d{1,6})(?:,(\d{1,6}))? "
    r"\+(\d{1,6})(?:,(\d{1,6}))? "
    r"@@(?: [^\n]*)?\n"
)


def parse_diff(diff):
    """parse a bounded subset of unified diff."""

    lines = _lines(diff)

    patches = []
    seen = set()

    i = 0
    total_hunks = 0

    while i < len(lines):

        # validate paired file headers
        if (
            i + 1 >= len(lines)
            or not lines[i].startswith("--- a/")
            or not lines[i + 1].startswith("+++ b/")
        ):
            raise PatchError(
                "expected paired file headers"
            )

        path = lines[i][6:-1]

        _path(path)

        if (
            lines[i + 1][6:-1] != path
            or path in seen
        ):
            raise PatchError(
                "rename or duplicate path"
            )

        seen.add(path)

        if len(seen) > MAX_FILES:
            raise PatchError("too many files")

        i += 2
        hunks = []

        while (
            i < len(lines)
            and lines[i].startswith("@@")
        ):
            match = _HEADER.fullmatch(
                lines[i]
            )

            if match is None:
                raise PatchError(
                    "invalid hunk header"
                )

            a, b, c, d = match.groups()

            old_start = int(a)
            old_count = int(b or 1)

            new_start = int(c)
            new_count = int(d or 1)

            if (
                (old_count and not old_start)
                or (new_count and not new_start)
                or not (old_count or new_count)
            ):
                raise PatchError(
                    "invalid hunk coordinates"
                )

            i += 1

            body = []
            old_used = 0
            new_used = 0

            # consume exactly the declared number of lines
            while (
                old_used < old_count
                or new_used < new_count
            ):
                if (
                    i >= len(lines)
                    or lines[i][0] not in " +-"
                ):
                    raise PatchError(
                        "invalid hunk body"
                    )

                line = lines[i]

                old_used += line[0] in " -"
                new_used += line[0] in " +"

                if (
                    old_used > old_count
                    or new_used > new_count
                ):
                    raise PatchError(
                        "hunk count mismatch"
                    )

                body.append(line)

                i += 1

            total_hunks += 1

            if total_hunks > MAX_HUNKS:
                raise PatchError("too many hunks")

            hunks.append(
                Hunk(
                    old_start,
                    old_count,
                    new_start,
                    new_count,
                    tuple(body),
                )
            )

        if not hunks:
            raise PatchError(
                "file patch has no hunks"
            )

        patches.append(
            FilePatch(path, tuple(hunks))
        )

    if not patches:
        raise PatchError("empty patch")

    return tuple(patches)


def apply_to_text(original, patch):
    """apply parsed hunks without fuzzy matching."""

    old = _lines(original)

    out = []
    cursor = 0

    for hunk in patch.hunks:

        start = (
            hunk.old_start
            - bool(hunk.old_count)
        )

        if not cursor <= start <= len(old):
            raise PatchError(
                "overlapping or out-of-range hunk"
            )

        out.extend(old[cursor:start])

        cursor = start

        if (
            hunk.new_start
            != len(out) + bool(hunk.new_count)
        ):
            raise PatchError(
                "new hunk coordinates mismatch"
            )

        for line in hunk.lines:

            # context and removed lines must match exactly
            if line[0] in " -":
                if (
                    cursor >= len(old)
                    or old[cursor] != line[1:]
                ):
                    raise PatchError(
                        "patch context mismatch"
                    )

                cursor += 1

            # context and added lines are retained
            if line[0] in " +":
                out.append(line[1:])

    out.extend(old[cursor:])

    result = "".join(out)

    _lines(result)

    if result == original:
        raise PatchError("no changes")

    return result


@dataclass(frozen=True)
class FileSnapshot:
    identity: tuple[int, int]
    mode: int
    mtime_ns: int
    ctime_ns: int

    data: bytes = field(repr=False)


@dataclass(frozen=True)
class FileChange:
    path: str

    before: FileSnapshot = field(repr=False)
    after: bytes = field(repr=False)

    @property
    def before_sha256(self):
        return _sha(self.before.data)

    @property
    def after_sha256(self):
        return _sha(self.after)


@dataclass(frozen=True)
class PatchPreview:
    workspace: Path
    root_identity: tuple[int, int]

    diff: str = field(repr=False)
    changes: tuple[FileChange, ...] = field(repr=False)

    @property
    def digest(self):
        # bind confirmation to the exact patch and file snapshots
        payload = [
            str(self.workspace),
            self.root_identity,
            _sha(self.diff.encode()),
            [
                [
                    change.path,
                    change.before.identity,
                    change.before.mode,
                    change.before.mtime_ns,
                    change.before.ctime_ns,
                    change.before_sha256,
                    change.after_sha256,
                ]
                for change in self.changes
            ],
        ]

        return _sha(
            json.dumps(
                payload,
                separators=(",", ":"),
            ).encode()
        )


def _identity(info):
    return info.st_dev, info.st_ino


def _metadata(info):
    return (
        _identity(info),
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_nlink,
        info.st_uid,
        info.st_gid,
    )


def _validate_file(info):
    # reject nonregular files, hard links and unsafe permissions
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) & 0o7000
        or info.st_size > MAX_BYTES
    ):
        raise PatchError(
            "unsafe or oversized target file"
        )


@contextmanager
def _parent(root_fd, path):
    parts = _path(path)

    fd = os.dup(root_fd)

    try:
        # traverse directories without following symbolic links
        for part in parts[:-1]:

            child = os.open(
                part,
                os.O_RDONLY
                | os.O_DIRECTORY
                | os.O_NOFOLLOW,
                dir_fd=fd,
            )

            os.close(fd)
            fd = child

        yield fd, parts[-1]

    finally:
        os.close(fd)


def _read_at(parent, name):
    initial = os.stat(
        name,
        dir_fd=parent,
        follow_symlinks=False,
    )

    _validate_file(initial)

    fd = os.open(
        name,
        os.O_RDONLY
        | os.O_NOFOLLOW
        | os.O_NONBLOCK,
        dir_fd=parent,
    )

    with os.fdopen(fd, "rb") as stream:

        opened = os.fstat(
            stream.fileno()
        )

        _validate_file(opened)

        if _metadata(initial) != _metadata(opened):
            raise PatchError(
                "target changed during open"
            )

        data = stream.read(
            MAX_BYTES + 1
        )

        final = os.fstat(
            stream.fileno()
        )

        current = os.stat(
            name,
            dir_fd=parent,
            follow_symlinks=False,
        )

        if (
            _metadata(opened) != _metadata(final)
            or _metadata(final) != _metadata(current)
            or len(data) > MAX_BYTES
            or len(data) != final.st_size
        ):
            raise PatchError(
                "target changed during read"
            )

    return FileSnapshot(
        _identity(final),
        stat.S_IMODE(final.st_mode),
        final.st_mtime_ns,
        final.st_ctime_ns,
        data,
    )


def _read(root_fd, path):
    with _parent(
        root_fd,
        path,
    ) as (parent, name):

        return _read_at(
            parent,
            name,
        )


def _replace(
    root_fd,
    path,
    expected,
    data,
    journal=None,
):
    with _parent(
        root_fd,
        path,
    ) as (parent, name):

        if _read_at(parent, name) != expected:
            raise PatchError(
                "stale file snapshot"
            )

        # create the replacement in the target directory
        temp = (
            ".devagent-patch-"
            + uuid4().hex
        )

        fd = os.open(
            temp,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )

        try:
            with os.fdopen(fd, "wb") as stream:

                stream.write(data)

                stream.flush()

                # preserve ordinary permission bits
                os.fchmod(
                    stream.fileno(),
                    expected.mode,
                )

                os.fsync(
                    stream.fileno()
                )

                new_identity = _identity(
                    os.fstat(
                        stream.fileno()
                    )
                )

            # check the original again immediately before replacement
            if _read_at(parent, name) != expected:
                raise PatchError(
                    "stale file snapshot"
                )

            # record the intended replacement before rename
            if journal is not None:
                journal.append((
                    path,
                    expected,
                    data,
                    new_identity,
                ))

            os.replace(
                temp,
                name,
                src_dir_fd=parent,
                dst_dir_fd=parent,
            )

        finally:
            try:
                os.unlink(
                    temp,
                    dir_fd=parent,
                )

            except FileNotFoundError:
                pass


def _matches(
    snapshot,
    identity,
    data,
    mode,
):
    return (
        snapshot.identity == identity
        and snapshot.data == data
        and snapshot.mode == mode
    )


class PatchEngine:
    """apply reviewed patches in an exclusively controlled workspace."""

    def __init__(self, workspace):
        root = Path(workspace)

        if root.is_symlink():
            raise PatchError(
                "workspace cannot be a symlink"
            )

        self.workspace = root.resolve(
            strict=True
        )

        if not self.workspace.is_dir():
            raise PatchError(
                "workspace must be a directory"
            )

    @contextmanager
    def _root(self):
        fd = os.open(
            self.workspace,
            os.O_RDONLY
            | os.O_DIRECTORY
            | os.O_NOFOLLOW,
        )

        try:
            yield fd

        finally:
            os.close(fd)

    def _preview(self, fd, diff):
        changes = []

        for patch in parse_diff(diff):

            before = _read(
                fd,
                patch.path,
            )

            try:
                original = before.data.decode(
                    "utf-8"
                )

            except UnicodeError:
                raise PatchError(
                    "target is not UTF-8"
                ) from None

            after = apply_to_text(
                original,
                patch,
            ).encode("utf-8")

            changes.append(
                FileChange(
                    patch.path,
                    before,
                    after,
                )
            )

        return PatchPreview(
            self.workspace,
            _identity(os.fstat(fd)),
            diff,
            tuple(changes),
        )

    def preview(self, diff):
        """validate the complete patch without changing files."""

        try:
            with self._root() as fd:
                return self._preview(
                    fd,
                    diff,
                )

        except OSError:
            raise PatchError(
                "unable to read patch targets safely"
            ) from None

    def apply(self, preview, *, confirm):
        """apply exactly the confirmed patch preview."""

        if (
            not isinstance(
                preview,
                PatchPreview,
            )
            or confirm != preview.digest
        ):
            raise PatchError(
                "explicit patch confirmation required"
            )

        with self._root() as fd:

            # revalidate every target before making any change
            try:
                current = self._preview(
                    fd,
                    preview.diff,
                )

            except (OSError, PatchError):
                raise PatchError(
                    "stale or invalid patch preview"
                ) from None

            if current != preview:
                raise PatchError(
                    "stale patch preview"
                )

            journal = []

            try:
                for change in current.changes:

                    _replace(
                        fd,
                        change.path,
                        change.before,
                        change.after,
                        journal,
                    )

                # verify all replacements before reporting success
                for (
                    path,
                    before,
                    after,
                    identity,
                ) in journal:

                    if not _matches(
                        _read(fd, path),
                        identity,
                        after,
                        before.mode,
                    ):
                        raise PatchError(
                            "replacement changed unexpectedly"
                        )

            except BaseException as error:

                unrestored = []

                # roll back attempted replacements in reverse order
                for (
                    path,
                    before,
                    after,
                    identity,
                ) in reversed(journal):

                    try:
                        actual = _read(
                            fd,
                            path,
                        )

                        # replacement may have failed before rename
                        if actual == before:
                            continue

                        # never overwrite unexpected external changes
                        if not _matches(
                            actual,
                            identity,
                            after,
                            before.mode,
                        ):
                            raise PatchError(
                                "rollback target changed"
                            )

                        _replace(
                            fd,
                            path,
                            actual,
                            before.data,
                        )

                    except Exception:
                        unrestored.append(path)

                if not isinstance(error, Exception):
                    error.add_note(
                        "patch rollback unrestored paths: "
                        f"{unrestored}"
                    )

                    raise

                raise PatchApplyError(
                    unrestored
                ) from error

            return tuple(
                change.path
                for change in current.changes
            )