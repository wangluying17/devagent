import shutil

from pathlib import Path
from tempfile import TemporaryDirectory

from devagent.coding.patch import (
    PatchEngine,
    generate_diff,
)

from devagent.coding.sandbox import (
    DockerSandbox,
    SandboxCommand,
    SandboxStatus,
)


TEST_SOURCE = """
import errno
import os
import socket
import unittest

from pathlib import Path

from calculator import (
    add,
    subtract,
    multiply,
    divide,
)


class CalculatorTests(unittest.TestCase):

    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_subtract(self):
        self.assertEqual(subtract(5, 3), 2)

    def test_multiply(self):
        self.assertEqual(multiply(4, 3), 12)

    def test_divide(self):
        self.assertEqual(divide(9, 3), 3)

    def test_divide_by_zero(self):
        with self.assertRaises(ValueError):
            divide(1, 0)

    def test_non_root(self):
        self.assertNotEqual(os.getuid(), 0)

    def test_network_isolation(self):
        # verify loopback availability
        interfaces = {
            name
            for _, name in socket.if_nameindex()
        }

        self.assertIn('lo', interfaces)

        # verify that no usable external route exists
        destinations = [
            (socket.AF_INET, ('192.0.2.1', 443)),
            (socket.AF_INET6, ('2001:db8::1', 443)),
        ]

        allowed_errors = {
            errno.ENETUNREACH,
            errno.EHOSTUNREACH,
            errno.EAFNOSUPPORT,
            errno.EADDRNOTAVAIL,
        }

        for family, address in destinations:
            with self.subTest(address=address):

                with self.assertRaises(OSError) as error:

                    with socket.socket(
                        family,
                        socket.SOCK_DGRAM,
                    ) as sock:

                        sock.settimeout(2)
                        sock.connect(address)

                self.assertIn(
                    error.exception.errno,
                    allowed_errors,
                )

    def test_read_only_workspace(self):
        with self.assertRaises(OSError):
            Path('/workspace/new.py').write_text('x')


if __name__ == '__main__':
    unittest.main()
""".lstrip()


def print_result(result):
    print("Status:", result.status.value)
    print("Exit code:", result.exit_code)

    print(
        "Duration:",
        f"{result.duration_seconds:.3f}s",
    )

    print("Output bytes:", result.output_bytes)
    print("OOM killed:", result.oom_killed)
    print("Container:", result.container_name)
    print("Cleaned up:", result.cleaned_up)
    print("Success:", result.success)

    print("\n--- Container output ---")
    print(result.output)


def main():
    sandbox = DockerSandbox()

    with TemporaryDirectory() as directory:

        workspace = Path(directory)

        source = workspace / "calculator.py"

        shutil.copyfile(
            "examples/calculator/calculator.py",
            source,
        )

        before = source.read_text(
            encoding="utf-8"
        )

        # normalize only the disposable source file
        if before and not before.endswith("\n"):
            before += "\n"

            source.write_text(
                before,
                encoding="utf-8",
            )

        (workspace / "test_calculator.py").write_text(
            TEST_SOURCE,
            encoding="utf-8",
        )

        print("=== Docker Environment ===")

        version = sandbox.run(
            workspace,
            SandboxCommand.VERSION,
        )

        assert version.success, version.output

        print("Python:", version.output.strip())
        print("Image ID:", version.image_id)

        print("\n=== Baseline Test ===")

        baseline = sandbox.run(
            workspace,
            SandboxCommand.UNITTEST,
        )

        print_result(baseline)

        assert (
            baseline.status
            is SandboxStatus.COMPLETED
        )

        assert baseline.exit_code == 1

        assert (
            "AssertionError: -1 != 5"
            in baseline.output
        )

        assert not baseline.success
                # only the known calculator defect may fail
        assert "Ran 8 tests" in baseline.output

        assert (
            "FAILED (failures=1)"
            in baseline.output
        )

        assert (
            "test_network_isolation "
            "(test_calculator.CalculatorTests."
            "test_network_isolation) ... ok"
            in baseline.output
        )

        print(
            "PASS: original calculator bug reproduced"
        )

        print("\n=== Generate and Apply Patch ===")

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

        print(diff)

        engine = PatchEngine(workspace)

        preview = engine.preview(diff)

        modified = engine.apply(
            preview,
            confirm=preview.digest,
        )

        print("Modified files:", modified)

        print("\n=== Regression Test ===")

        repaired = sandbox.run(
            workspace,
            SandboxCommand.UNITTEST,
        )

        print_result(repaired)

        assert repaired.success, repaired.output

        assert (
            baseline.container_name
            != repaired.container_name
        )

        assert (
            source.read_text(encoding="utf-8")
            == after
        )

        print(
            "PASS: all regression tests passed"
        )

    print("\nTemporary workspace removed")
    print("PASS: Docker sandbox smoke test")


if __name__ == "__main__":
    main()