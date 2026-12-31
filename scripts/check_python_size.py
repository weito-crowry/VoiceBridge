"""Check tracked first-party Python sizes from Git's stage-0 index."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = "DEVELOPMENT_CONSTRAINTS.md"
PRODUCT_LINE_LIMIT = 600
PRODUCT_BYTE_LIMIT = 40_960
TEST_LINE_LIMIT = 800
EXCLUDED_DIRECTORY_NAMES = {
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "test_cache",
    "test-cache",
    "coverage",
    "build",
    "dist",
    "vendor",
    "third_party",
    "third-party",
}
BASELINE_SECTION = re.compile(
    r"^### 既存超過の記録\s*$([\s\S]*?)(?=^###\s|^##\s|\Z)", re.MULTILINE
)
BASELINE_ROW = re.compile(
    r"^\|\s*\x60(?P<path>[^\x60]+\.py)\x60\s*\|\s*"
    r"(?P<lines>[\d,]+)\s*\|\s*(?P<bytes>[\d,]+)\s*\|",
    re.MULTILINE,
)


class CheckError(Exception):
    """Raised when the Git index or its size policy cannot be read."""


@dataclass(frozen=True)
class FileSize:
    lines: int
    bytes: int


@dataclass(frozen=True)
class IndexEntry:
    mode: str
    object_id: str
    stage: int


def measure_blob(blob: bytes) -> FileSize:
    """Return physical lines and raw bytes using the documented blob rules."""
    return FileSize(lines=len(blob.splitlines()), bytes=len(blob))


def _git(root: Path, *args: str) -> bytes:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as exc:
        raise CheckError(f"could not run Git: {exc}") from exc
    if completed.returncode != 0:
        command = " ".join(("git", *args))
        raise CheckError(f"{command} failed with exit code {completed.returncode}")
    return completed.stdout


def _index_entries(root: Path) -> dict[str, list[IndexEntry]]:
    raw = _git(root, "ls-files", "--stage", "-z")
    entries: dict[str, list[IndexEntry]] = {}
    for record in raw.split(b"\0"):
        if not record:
            continue
        try:
            metadata, raw_path = record.split(b"\t", 1)
            mode, object_id, stage_text = metadata.decode("ascii").split()
            path = os.fsdecode(raw_path).replace("\\", "/")
            entry = IndexEntry(mode, object_id, int(stage_text))
        except (UnicodeDecodeError, ValueError) as exc:
            raise CheckError("could not parse Git stage-0 index entries") from exc
        entries.setdefault(path, []).append(entry)
    return entries


def _blob_for_entry(root: Path, path: str, entry: IndexEntry) -> bytes:
    if entry.stage != 0:
        raise CheckError(f"{path}: unresolved Git index stage {entry.stage}")
    if entry.mode not in {"100644", "100755"}:
        raise CheckError(f"{path}: expected a regular tracked Python file")
    return _git(root, "cat-file", "blob", entry.object_id)


def _eligible_python_path(path: str) -> bool:
    parts = [part.casefold() for part in path.split("/")]
    if not path.casefold().endswith(".py"):
        return False
    return not any(part in EXCLUDED_DIRECTORY_NAMES for part in parts)


def _is_test_path(path: str) -> bool:
    return "tests" in (part.casefold() for part in path.split("/"))


def _read_policy_from_index(
    root: Path, entries: dict[str, list[IndexEntry]]
) -> str:
    policy_entries = entries.get(POLICY_PATH, [])
    if len(policy_entries) != 1 or policy_entries[0].stage != 0:
        raise CheckError(f"{POLICY_PATH}: expected one stage-0 policy file")
    blob = _blob_for_entry(root, POLICY_PATH, policy_entries[0])
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckError(f"{POLICY_PATH}: policy must be UTF-8") from exc


def _parse_baselines(policy_text: str) -> dict[str, FileSize]:
    section = BASELINE_SECTION.search(policy_text)
    if section is None:
        raise CheckError(f"{POLICY_PATH}: missing baseline section")
    baselines: dict[str, FileSize] = {}
    for row in BASELINE_ROW.finditer(section.group(1)):
        path = row.group("path").replace("\\", "/")
        if path in baselines:
            raise CheckError(f"{POLICY_PATH}: duplicate baseline for {path}")
        baselines[path] = FileSize(
            lines=int(row.group("lines").replace(",", "")),
            bytes=int(row.group("bytes").replace(",", "")),
        )
    return baselines


def _base_policy(root: Path, base_ref: str) -> str:
    resolved = _git(
        root,
        "rev-parse",
        "--verify",
        "--quiet",
        "--end-of-options",
        f"{base_ref}^{{commit}}",
    ).decode("ascii").strip()
    raw = _git(root, "cat-file", "blob", f"{resolved}:{POLICY_PATH}")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckError(f"base {POLICY_PATH}: policy must be UTF-8") from exc


def _check_baseline_changes(
    current: dict[str, FileSize], base: dict[str, FileSize]
) -> list[str]:
    errors: list[str] = []
    for path, size in current.items():
        old = base.get(path)
        if old is None:
            errors.append(
                f"{path}: new baseline exception (lines={size.lines}, bytes={size.bytes})"
            )
            continue
        for metric in ("lines", "bytes"):
            old_value = getattr(old, metric)
            new_value = getattr(size, metric)
            if new_value > old_value:
                errors.append(
                    f"{path}: baseline {metric} increased from {old_value} to {new_value}"
                )
    return errors


def _check_file_sizes(
    blobs: dict[str, bytes], baselines: dict[str, FileSize]
) -> list[str]:
    errors: list[str] = []
    sizes = {path: measure_blob(blob) for path, blob in blobs.items()}

    for path, baseline in baselines.items():
        if path not in sizes:
            errors.append(f"{path}: baseline refers to a file absent from the index")
        elif _is_test_path(path):
            errors.append(f"{path}: test files cannot use a product baseline exception")
        elif baseline.lines <= PRODUCT_LINE_LIMIT and baseline.bytes <= PRODUCT_BYTE_LIMIT:
            errors.append(
                f"{path}: baseline exception is within both limits; remove the exception"
            )

    for path, size in sizes.items():
        if _is_test_path(path):
            if path in baselines:
                continue
            if size.lines > TEST_LINE_LIMIT:
                errors.append(
                    f"{path}: lines={size.lines} exceeds limit={TEST_LINE_LIMIT}"
                )
            continue

        baseline = baselines.get(path)
        if baseline is None:
            if size.lines > PRODUCT_LINE_LIMIT:
                errors.append(
                    f"{path}: lines={size.lines} exceeds limit={PRODUCT_LINE_LIMIT}"
                )
            if size.bytes > PRODUCT_BYTE_LIMIT:
                errors.append(
                    f"{path}: bytes={size.bytes} exceeds limit={PRODUCT_BYTE_LIMIT}"
                )
            continue

        for metric in ("lines", "bytes"):
            measured = getattr(size, metric)
            recorded = getattr(baseline, metric)
            if measured > recorded:
                errors.append(
                    f"{path}: {metric}={measured} exceeds baseline={recorded}"
                )
            elif measured < recorded:
                errors.append(
                    f"{path}: baseline {metric}={recorded} must be lowered to measured={measured}"
                )

    return errors


def inspect_repository(root: Path, base_ref: str | None = None) -> tuple[list[str], int]:
    entries = _index_entries(root)
    blobs: dict[str, bytes] = {}
    for path, path_entries in entries.items():
        if not _eligible_python_path(path):
            continue
        if len(path_entries) != 1 or path_entries[0].stage != 0:
            raise CheckError(f"{path}: expected one stage-0 Git index entry")
        blobs[path] = _blob_for_entry(root, path, path_entries[0])

    current_baselines = _parse_baselines(_read_policy_from_index(root, entries))
    errors = _check_file_sizes(blobs, current_baselines)
    if base_ref is not None:
        base_baselines = _parse_baselines(_base_policy(root, base_ref))
        errors.extend(_check_baseline_changes(current_baselines, base_baselines))
    return errors, len(blobs)


def main(
    argv: Sequence[str] | None = None, *, root: Path = REPOSITORY_ROOT
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-ref",
        help="also reject new or increased baseline entries relative to this Git commit/ref",
    )
    args = parser.parse_args(argv)
    try:
        errors, file_count = inspect_repository(root, args.base_ref)
    except (CheckError, OSError, UnicodeError) as exc:
        print(f"Python size check error: {exc}", file=sys.stderr)
        return 2

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(
        "Python size check passed: "
        f"{file_count} tracked first-party Python files from the stage-0 index"
    )
    if args.base_ref is not None:
        print(f"Baseline increases and new exceptions checked against {args.base_ref}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
