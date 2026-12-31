from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.check_python_size import FileSize, inspect_repository, main, measure_blob


class PythonSizeCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self._git("init", "-q")
        self._git("config", "user.name", "VoiceBridge size test")
        self._git("config", "user.email", "size-test@example.invalid")
        self.write_policy({})
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")
        self._git("commit", "-q", "-m", "base policy")
        self.base_ref = self._git("rev-parse", "HEAD").decode().strip()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _git(self, *args: str) -> bytes:
        result = subprocess.run(
            ["git", *args],
            cwd=self.root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.stdout

    def write_policy(self, baselines: dict[str, FileSize]) -> None:
        lines = [
            "### 既存超過の記録",
            "",
            "| file | physical lines | bytes | note |",
            "| --- | ---: | ---: | --- |",
        ]
        for path, size in sorted(baselines.items()):
            lines.append(
                f"| `{path}` | {size.lines:,} | {size.bytes:,} | baseline |"
            )
        path = self.root / "DEVELOPMENT_CONSTRAINTS.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")

    def write_index_file(self, path: str, blob: bytes) -> None:
        target = self.root / Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
        self._git("add", "--", path)

    def check(self, base_ref: str | None = None) -> tuple[list[str], int]:
        return inspect_repository(self.root, base_ref)

    def test_measure_uses_splitlines_and_raw_bytes_for_crlf(self) -> None:
        measured = measure_blob(b"first\r\nsecond\r\n")
        self.assertEqual(measured, FileSize(lines=2, bytes=15))

    def test_product_limits_are_inclusive(self) -> None:
        self.write_index_file("voicebridge/exact_lines.py", b"x\n" * 600)
        self.write_index_file("voicebridge/exact_bytes.py", b"x" * 40_960)

        errors, count = self.check()

        self.assertEqual(errors, [])
        self.assertEqual(count, 2)

    def test_product_limits_reject_one_over(self) -> None:
        self.write_index_file("voicebridge/too_many_lines.py", b"x\n" * 601)
        self.write_index_file("voicebridge/too_many_bytes.py", b"x" * 40_961)

        errors, _ = self.check()

        self.assertTrue(any("lines=601 exceeds limit=600" in item for item in errors))
        self.assertTrue(any("bytes=40961 exceeds limit=40960" in item for item in errors))

    def test_test_limit_is_800_and_inclusive(self) -> None:
        self.write_index_file("voicebridge/tests/test_exact.py", b"x\n" * 800)
        errors, _ = self.check()
        self.assertEqual(errors, [])

        self.write_index_file("voicebridge/tests/test_too_many.py", b"x\n" * 801)
        errors, _ = self.check()
        self.assertTrue(any("lines=801 exceeds limit=800" in item for item in errors))

    def test_checker_reads_stage_zero_blob_not_working_tree(self) -> None:
        path = self.root / "voicebridge" / "indexed.py"
        self.write_index_file("voicebridge/indexed.py", b"x\n" * 20)
        path.write_bytes(b"x\n" * 601)

        errors, count = self.check()

        self.assertEqual(errors, [])
        self.assertEqual(count, 1)

    def test_untracked_python_is_excluded(self) -> None:
        target = self.root / "voicebridge" / "untracked.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x\n" * 601)

        errors, count = self.check()

        self.assertEqual(errors, [])
        self.assertEqual(count, 0)

    def test_staged_addition_is_checked(self) -> None:
        self.write_index_file("voicebridge/added.py", b"x\n" * 601)

        errors, count = self.check()

        self.assertEqual(count, 1)
        self.assertTrue(any("voicebridge/added.py" in item for item in errors))

    def test_baseline_increase_is_rejected_against_base(self) -> None:
        blob = b"x\n" * 601
        original = measure_blob(blob)
        self.write_policy({"voicebridge/app.py": original})
        self.write_index_file("voicebridge/app.py", blob)
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")
        self._git("commit", "-q", "-m", "add existing baseline")
        base_ref = self._git("rev-parse", "HEAD").decode().strip()

        increased = FileSize(lines=602, bytes=original.bytes + 1)
        self.write_policy({"voicebridge/app.py": increased})
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")
        errors, _ = self.check(base_ref)

        self.assertTrue(any("baseline lines increased" in item for item in errors))
        self.assertTrue(any("baseline bytes increased" in item for item in errors))

    def test_baseline_decrease_is_accepted_when_blob_matches(self) -> None:
        old_blob = b"x\n" * 602
        old_size = measure_blob(old_blob)
        self.write_policy({"voicebridge/app.py": old_size})
        self.write_index_file("voicebridge/app.py", old_blob)
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")
        self._git("commit", "-q", "-m", "add existing baseline")
        base_ref = self._git("rev-parse", "HEAD").decode().strip()

        new_blob = b"x\n" * 601
        self.write_index_file("voicebridge/app.py", new_blob)
        self.write_policy({"voicebridge/app.py": measure_blob(new_blob)})
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")

        errors, _ = self.check(base_ref)

        self.assertEqual(errors, [])

    def test_new_baseline_exception_is_rejected_against_base(self) -> None:
        blob = b"x\n" * 601
        self.write_index_file("voicebridge/new_module.py", blob)
        self.write_policy({"voicebridge/new_module.py": measure_blob(blob)})
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")

        errors, _ = self.check(self.base_ref)

        self.assertTrue(any("new baseline exception" in item for item in errors))

    def test_deleted_baselined_file_and_exception_are_accepted(self) -> None:
        blob = b"x\n" * 601
        size = measure_blob(blob)
        self.write_policy({"voicebridge/app.py": size})
        self.write_index_file("voicebridge/app.py", blob)
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")
        self._git("commit", "-q", "-m", "add existing baseline")
        base_ref = self._git("rev-parse", "HEAD").decode().strip()

        self._git("rm", "-q", "--", "voicebridge/app.py")
        self.write_policy({})
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")

        errors, count = self.check(base_ref)

        self.assertEqual(errors, [])
        self.assertEqual(count, 0)

    def test_baseline_exception_must_be_removed_when_within_limits(self) -> None:
        blob = b"x\n" * 600
        size = measure_blob(blob)
        self.write_policy({"voicebridge/app.py": size})
        self.write_index_file("voicebridge/app.py", blob)
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")

        errors, _ = self.check()

        self.assertTrue(any("within both limits" in item for item in errors))

    def test_main_returns_error_exit_for_invalid_policy(self) -> None:
        (self.root / "DEVELOPMENT_CONSTRAINTS.md").write_text(
            "missing baseline section\n", encoding="utf-8", newline=""
        )
        self._git("add", "DEVELOPMENT_CONSTRAINTS.md")

        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            exit_code = main([], root=self.root)

        self.assertEqual(exit_code, 2)
        self.assertIn("missing baseline section", output.getvalue())


if __name__ == "__main__":
    unittest.main()
