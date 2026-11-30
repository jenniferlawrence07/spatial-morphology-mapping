"""Project path helpers."""

from __future__ import annotations

from pathlib import Path


def resolve_project_path(
    project_root: str | Path,
    value: str | Path,
) -> Path:
    """Resolve a path relative to the project root.

    Absolute paths are returned unchanged. Relative paths are interpreted
    relative to ``project_root``.
    """
    path = Path(value)

    if path.is_absolute():
        return path

    return Path(project_root) / path


def sample_result_dir(
    results_root: str | Path,
    sample_id: str,
) -> Path:
    """Create and return a sample-specific results directory."""
    path = Path(results_root) / str(sample_id)

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path
