from pathlib import Path

from devagent.skills.registry import SkillRegistry
from devagent.skills.selector import SkillSelector


def main():

    root = Path("skills").resolve()

    registry = SkillRegistry(root)
    selector = SkillSelector()

    print("=== Step 1: Discover Skills ===")

    skills = registry.discover()

    for skill in skills:

        print(f"\nName: {skill.name}")
        print(f"Description: {skill.description}")

    assert len(skills) == 3

    print("\n=== Step 2: Route Tasks ===")

    tasks = [
        (
            "Review code and find bugs",
            "code-reviewer",
        ),
        (
            "修复代码并排查故障",
            "bug-fixer",
        ),
        (
            "分析简历与JD的岗位匹配程度",
            "job-matcher",
        ),
        (
            "Tell me a story",
            None,
        ),
    ]

    for task, expected in tasks:

        match = selector.select(task, skills)

        selected = (
            match.metadata.name
            if match is not None
            else None
        )

        print(f"\nTask: {task}")
        print(f"Selected skill: {selected}")

        assert selected == expected

        if match is not None:

            print(f"Score: {match.score}")

            print(
                "Matched keywords:",
                match.matched_keywords,
            )

    print("\n=== Step 3: Activate Skill ===")

    skill = registry.activate("code-reviewer")

    print("Activated:", skill.metadata.name)

    print("\nInstructions:")
    print(skill.instructions)

    assert "Workflow" in skill.instructions

    print("\n=== Step 4: Security Check ===")

    try:
        registry.activate("../../.env")

    except ValueError:
        print("PASS: Unknown skill blocked")

    else:
        raise AssertionError(
            "Invalid skill activation was allowed"
        )

    print("\nAll skill smoke tests passed.")


if __name__ == "__main__":
    main()
