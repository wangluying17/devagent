from pathlib import Path

from devagent.skills.loader import (
    Skill,
    SkillLoader,
    SkillMetadata,
)


class SkillRegistry:

    def __init__(self, root: str | Path):

        root = Path(root)

        if root.is_symlink():
            raise ValueError(
                "Symbolic links are not allowed"
            )

        self.root = root.resolve()

        if not self.root.is_dir():
            raise ValueError(
                "Skills directory does not exist"
            )

        self.loader = SkillLoader()

        self._metadata: dict[
            str, SkillMetadata
        ] = {}

        self._paths: dict[
            str, Path
        ] = {}

    def discover(self) -> list[SkillMetadata]:

        metadata = {}
        paths = {}

        # discover skill directories
        for folder in sorted(self.root.iterdir()):

            if folder.name.startswith("."):
                continue

            if folder.is_symlink():
                raise ValueError(
                    "Symbolic links are not allowed"
                )

            if not folder.is_dir():
                continue

            path = folder / "SKILL.md"

            if not path.exists() and not path.is_symlink():
                continue

            # load metadata without loading instructions
            item = self.loader.read_metadata(path)

            if item.name in metadata:
                raise ValueError(
                    f"Duplicate skill: {item.name}"
                )

            metadata[item.name] = item
            paths[item.name] = path

        # update the registry only after successful discovery
        self._metadata = metadata
        self._paths = paths

        return self.list_skills()

    def list_skills(self) -> list[SkillMetadata]:

        return list(self._metadata.values())

    def activate(self, name: str) -> Skill:

        # activate only previously discovered skills
        path = self._paths.get(name)

        if path is None:
            raise ValueError(
                f"Unknown skill: {name}"
            )

        skill = self.loader.load(path)

        # detect metadata changes after discovery
        if skill.metadata != self._metadata[name]:
            raise ValueError(
                "Skill metadata changed; rediscover skills"
            )

        return skill
