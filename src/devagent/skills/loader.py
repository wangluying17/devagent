import re

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import yaml


MAX_HEADER_BYTES = 8_192
MAX_BODY_BYTES = 32_768

NAME_PATTERN = re.compile(
    r"[a-z0-9]+(?:-[a-z0-9]+)*"
)


@dataclass(frozen=True)
class SkillMetadata:

    name: str
    description: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class Skill:

    metadata: SkillMetadata
    instructions: str


class SkillLoader:

    @staticmethod
    def _check_path(path: Path) -> None:

        # reject symbolic links and invalid files
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError(
                "Symbolic links are not allowed"
            )

        if path.name != "SKILL.md":
            raise ValueError("Invalid skill filename")

        if not path.is_file():
            raise ValueError("Skill file does not exist")

    @staticmethod
    def _read_metadata(
        stream: BinaryIO,
        directory_name: str,
    ) -> SkillMetadata:

        # validate the opening yaml delimiter
        first = stream.readline(MAX_HEADER_BYTES + 1)

        if first.rstrip(b"\r\n") != b"---":
            raise ValueError(
                "Missing YAML frontmatter"
            )

        lines = []
        remaining = MAX_HEADER_BYTES - len(first)

        # read only the yaml header
        while True:

            line = stream.readline(remaining + 1)

            if not line:
                raise ValueError(
                    "Unclosed YAML frontmatter"
                )

            remaining -= len(line)

            if remaining < 0:
                raise ValueError(
                    "Skill metadata is too large"
                )

            if line.rstrip(b"\r\n") == b"---":
                break

            lines.append(line)

        # safely parse yaml metadata
        try:
            raw = yaml.safe_load(
                b"".join(lines).decode("utf-8")
            )
        except (yaml.YAMLError, UnicodeError) as error:
            raise ValueError(
                "Invalid YAML frontmatter"
            ) from error

        if not isinstance(raw, dict):
            raise ValueError(
                "Skill metadata must be an object"
            )

        name = raw.get("name")
        description = raw.get("description")

        # validate the skill name
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 64
            or NAME_PATTERN.fullmatch(name) is None
        ):
            raise ValueError("Invalid skill name")

        if name != directory_name:
            raise ValueError(
                "Skill name must match directory name"
            )

        # validate the skill description
        if (
            not isinstance(description, str)
            or not description.strip()
            or len(description) > 1024
        ):
            raise ValueError(
                "Invalid skill description"
            )

        # parse optional custom metadata
        metadata = raw.get("metadata", {})

        if not isinstance(metadata, dict):
            raise ValueError(
                "Invalid custom metadata"
            )

        if not all(
            isinstance(key, str)
            and isinstance(value, str)
            for key, value in metadata.items()
        ):
            raise ValueError(
                "Custom metadata must contain strings"
            )

        keyword_text = metadata.get(
            "keywords",
            name.replace("-", " "),
        )

        # normalize and deduplicate keywords
        keywords = tuple(dict.fromkeys(
            item.strip().casefold()
            for item in keyword_text.split("|")
            if item.strip()
        ))

        return SkillMetadata(
            name=name,
            description=description.strip(),
            keywords=keywords,
        )

    def read_metadata(
        self,
        path: Path,
    ) -> SkillMetadata:

        self._check_path(path)

        with path.open("rb") as stream:

            return self._read_metadata(
                stream,
                path.parent.name,
            )

    def load(
        self,
        path: Path,
    ) -> Skill:

        self._check_path(path)

        with path.open("rb") as stream:

            metadata = self._read_metadata(
                stream,
                path.parent.name,
            )

            # read the instructions only on activation
            body = stream.read(MAX_BODY_BYTES + 1)

        if len(body) > MAX_BODY_BYTES:
            raise ValueError(
                "Skill instructions are too large"
            )

        instructions = body.decode("utf-8").strip()

        if not instructions:
            raise ValueError(
                "Skill instructions cannot be empty"
            )

        return Skill(
            metadata=metadata,
            instructions=instructions,
        )
