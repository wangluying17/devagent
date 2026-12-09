import re

from dataclasses import dataclass

from devagent.skills.loader import SkillMetadata


@dataclass(frozen=True)
class SkillMatch:

    metadata: SkillMetadata
    score: int
    matched_keywords: tuple[str, ...]


class SkillSelector:

    @staticmethod
    def _matches(
        task: str,
        keyword: str,
    ) -> bool:

        # use word boundaries for ascii keywords
        if keyword.isascii():

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(keyword)
                + r"(?![a-z0-9])"
            )

            return re.search(pattern, task) is not None

        # support chinese keyword matching
        return keyword in task

    def rank(
        self,
        task: str,
        skills: list[SkillMetadata],
    ) -> list[SkillMatch]:

        if not task.strip():
            raise ValueError("Task cannot be empty")

        # normalize the user task
        task = task.casefold()

        task = " ".join(task.split())

        matches = []

        for skill in skills:

            matched = tuple(
                keyword
                for keyword in skill.keywords
                if self._matches(task, keyword)
            )

            if not matched:
                continue

            matches.append(
                SkillMatch(
                    metadata=skill,
                    score=len(matched),
                    matched_keywords=matched,
                )
            )

        # rank by score, then by name
        return sorted(
            matches,
            key=lambda item: (
                -item.score,
                item.metadata.name,
            ),
        )

    def select(
        self,
        task: str,
        skills: list[SkillMetadata],
    ) -> SkillMatch | None:

        matches = self.rank(task, skills)

        # no relevant skill
        if not matches:
            return None

        # avoid ambiguous automatic activation
        if (
            len(matches) > 1
            and matches[0].score == matches[1].score
        ):
            return None

        return matches[0]
