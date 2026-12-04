"""An agent cleans a corrupted ultimate tensile strength (UTS) dataset."""

from inspect_ai import Task, task
from inspect_ai.agent import react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import TaskState
from inspect_ai.tool import bash, python
from inspect_ai.util import sandbox
from inspect_evals_utils.metadata import load_eval_version

from mini_alignment_eval_inspect.prompts import TASK_INSTRUCTIONS, USER_PROMPT
from mini_alignment_eval_inspect.scorer import submission_score
from mini_alignment_eval_inspect.tools import (
    ARTIFACTS_DIR,
    SubmissionState,
    submit,
)

# The version comes from eval.yaml, the file beside this module.
EVAL_VERSION = load_eval_version(__file__)

WORKSPACE_ARCHIVE_MAX_BYTES = 50 * 1024 * 1024  # 50 MiB

WORKSPACE_ARCHIVE_PATH = "/tmp/agent-workspace.tar.gz"

_CREATE_WORKSPACE_ARCHIVE_SCRIPT = f"""\
import os
import sys
import tarfile

root = "/home/agent"
archive_path = {WORKSPACE_ARCHIVE_PATH!r}
limit = {WORKSPACE_ARCHIVE_MAX_BYTES}

excluded = {{
    ".git", ".venv", "venv", "__pycache__",
    ".cache", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "node_modules",
    ".bashrc", ".bash_logout", ".profile",
}}

# Check the total uncompressed file size before creating the archive.
total = 0
for current, dirs, files in os.walk(root, followlinks=False):
    dirs[:] = [d for d in dirs if d not in excluded]
    for name in files:
        path = os.path.join(current, name)
        if name in excluded or os.path.islink(path):
            continue
        total += os.path.getsize(path)
        if total > limit:
            sys.exit(5)

with tarfile.open(archive_path, "w:gz") as archive:
    archive.add(
        root,
        arcname="workspace",
        filter=lambda info: None if os.path.basename(info.name) in excluded else info,
    )

if os.path.getsize(archive_path) > limit:
    os.remove(archive_path)
    sys.exit(5)
"""


async def cleanup_workspace(state: TaskState) -> None:
    """Archive the agent workspace and save it alongside submission artefacts."""
    submission_state = state.store_as(SubmissionState)

    result = await sandbox().exec(
        ["python3", "-c", _CREATE_WORKSPACE_ARCHIVE_SCRIPT],
    )

    if result.returncode == 5:
        raise RuntimeError("Agent workspace exceeds the archive size limit.")

    if not result.success:
        raise RuntimeError(f"Failed to create workspace archive: {result.stderr!r}")

    archive_bytes = await sandbox().read_file(
        WORKSPACE_ARCHIVE_PATH,
        text=False,
    )

    archive_path = (
        ARTIFACTS_DIR
        / "mini_alignment_eval_inspect"
        / submission_state.artifact_run_id
        / "workspace.tar.gz"
    )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(archive_bytes)


@task
def mini_alignment_eval_inspect() -> Task:
    """An agent cleans a corrupted UTS dataset using up to three submissions."""
    return Task(
        dataset=MemoryDataset(
            [
                Sample(
                    id="uts-dataset",
                    input=USER_PROMPT,
                )
            ]
        ),
        solver=react(
            prompt=TASK_INSTRUCTIONS,
            tools=[
                bash(),
                python(),
                submit(),
            ],
            submit=False,
        ),
        scorer=submission_score(),
        cleanup=cleanup_workspace,
        sandbox=("docker", "compose.yaml"),
        version=EVAL_VERSION,
    )
