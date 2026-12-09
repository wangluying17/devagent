import pytest

from devagent.skills.registry import SkillRegistry
from devagent.skills.selector import SkillSelector


def create_skill(
    root,
    name,
    keywords,
    body="# Workflow\nComplete the task.",
):

    folder = root / name
    folder.mkdir(parents=True)

    path = folder / "SKILL.md"

    path.write_text(
        "---\n"
        f"name: {name}\n"
        f"description: Test skill for {name}\n"
        "metadata:\n"
        f'  keywords: "{keywords}"\n'
        "---\n"
        f"{body}\n",
        encoding="utf-8",
    )

    return path


@pytest.fixture
def registry(tmp_path):

    create_skill(
        tmp_path,
        "code-reviewer",
        "code review|find bugs|检查代码",
    )

    create_skill(
        tmp_path,
        "bug-fixer",
        "fix bug|debug|修复错误",
    )

    create_skill(
        tmp_path,
        "job-matcher",
        "job match|resume|jd|岗位匹配",
    )

    registry = SkillRegistry(tmp_path)
    registry.discover()

    return registry


def test_metadata_only_discovery(tmp_path):

    path = create_skill(
        tmp_path,
        "code-reviewer",
        "code review",
    )

    # append invalid utf-8 to the instruction body
    with path.open("ab") as stream:
        stream.write(b"\xff")

    registry = SkillRegistry(tmp_path)

    skills = registry.discover()

    assert len(skills) == 1
    assert skills[0].name == "code-reviewer"

    # discovery succeeds without decoding the body
    with pytest.raises(UnicodeDecodeError):
        registry.activate("code-reviewer")


def test_skill_activation(registry):

    skill = registry.activate("code-reviewer")

    assert skill.metadata.name == "code-reviewer"
    assert "Workflow" in skill.instructions


@pytest.mark.parametrize(
    "task, expected",
    [
        ("Please find bugs", "code-reviewer"),
        ("修复错误", "bug-fixer"),
        ("分析JD和岗位匹配", "job-matcher"),
        ("Tell me a story", None),
    ],
)
def test_skill_selection(registry, task, expected):

    selector = SkillSelector()

    result = selector.select(
        task,
        registry.list_skills(),
    )

    selected = (
        result.metadata.name
        if result is not None
        else None
    )

    assert selected == expected


def test_ambiguous_selection(registry):

    selector = SkillSelector()

    result = selector.select(
        "find bugs and fix bug",
        registry.list_skills(),
    )

    assert result is None


@pytest.mark.parametrize(
    "content",
    [
        (
            "---\n"
            "name: wrong-name\n"
            "description: Test\n"
            "---\n"
            "# Workflow\n"
        ),
        (
            "---\n"
            "name: example\n"
            'description: ""\n'
            "---\n"
            "# Workflow\n"
        ),
        (
            "# No frontmatter\n"
        ),
    ],
)
def test_invalid_metadata(tmp_path, content):

    folder = tmp_path / "example"
    folder.mkdir()

    path = folder / "SKILL.md"

    path.write_text(
        content,
        encoding="utf-8",
    )

    registry = SkillRegistry(tmp_path)

    with pytest.raises(ValueError):
        registry.discover()


def test_symbolic_link_rejected(tmp_path):

    root = tmp_path / "skills"
    root.mkdir()

    target = tmp_path / "outside"

    target.mkdir()

    link = root / "external"

    link.symlink_to(
        target,
        target_is_directory=True,
    )

    registry = SkillRegistry(root)

    with pytest.raises(
        ValueError,
        match="Symbolic links are not allowed",
    ):
        registry.discover()


def test_metadata_change_detected(tmp_path):

    path = create_skill(
        tmp_path,
        "code-reviewer",
        "code review",
    )

    registry = SkillRegistry(tmp_path)
    registry.discover()

    content = path.read_text(
        encoding="utf-8"
    )

    path.write_text(
        content.replace(
            "code review",
            "security review",
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Skill metadata changed",
    ):
        registry.activate("code-reviewer")


def test_oversized_instructions(tmp_path):

    create_skill(
        tmp_path,
        "code-reviewer",
        "code review",
        body="a" * 40_000,
    )

    registry = SkillRegistry(tmp_path)

    registry.discover()

    with pytest.raises(
        ValueError,
        match="Skill instructions are too large",
    ):
        registry.activate("code-reviewer")
