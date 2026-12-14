import shutil

from pathlib import Path
from tempfile import TemporaryDirectory

from devagent.coding.patch import (
    PatchEngine,
    generate_diff,
)


def main():
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        source = workspace / "calculator.py"

        shutil.copyfile(
            "examples/calculator/calculator.py",
            source,
        )

        before = source.read_text(encoding="utf-8")

        # normalize the temporary source file
        if before and not before.endswith("\n"):
            before += "\n"
            source.write_text(
                before,
                encoding="utf-8",
            )

        after = before.replace(
            "return a - b",
            "return a + b",
            1,
        )

        diff = generate_diff(
            "calculator.py",
            before,
            after,
        )

        print("=== Generated Diff ===")
        print(diff)

        engine = PatchEngine(workspace)
        preview = engine.preview(diff)

        print("=== Patch Preview ===")

        for change in preview.changes:
            print("File:", change.path)
            print("Before:", change.before_sha256)
            print("After:", change.after_sha256)

        print("Confirmation:", preview.digest)

        assert source.read_text() == before

        print("\n=== Apply Patch ===")

        modified = engine.apply(
            preview,
            confirm=preview.digest,
        )

        print("Modified files:", modified)

        print("\n=== Modified Content ===")
        print(source.read_text())

        assert source.read_text() == after

        print("PASS: patch applied successfully")

    print("Temporary workspace removed")


if __name__ == "__main__":
    main()