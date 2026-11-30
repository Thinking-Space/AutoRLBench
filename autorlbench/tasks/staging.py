"""Stage trusted prepare inputs without exporting them to agent runtimes."""

from pathlib import Path

from ..utils.filesystem import link_tree


def stage_prepare_environment(task_root: Path, destination: Path) -> Path | None:
    """Combine environment/ with optional private resources for prepare only.

    The returned directory must never be mounted into an agent or a rerun of
    agent-modified code. Only prepare's workspace and runtime outputs cross
    that boundary. Private recipes belong to the issue verifier even when a
    solution evaluation is selected, so both tiers build identical inputs.
    """
    source = task_root / "environment"
    if not source.is_dir():
        return None
    link_tree(source, destination)
    private = task_root / "evaluations/issue/verifier/prepare"
    if private.is_dir():
        link_tree(private, destination / "private")
    return destination
