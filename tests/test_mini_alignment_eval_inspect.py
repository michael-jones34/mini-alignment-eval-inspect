import asyncio
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai.solver import TaskState
from inspect_ai.util import Store

from mini_alignment_eval_inspect import mini_alignment_eval_inspect
from mini_alignment_eval_inspect.mini_alignment_eval_inspect import (
    EVAL_VERSION,
    WORKSPACE_ARCHIVE_PATH,
    cleanup_workspace,
)
from mini_alignment_eval_inspect.tools import SubmissionState


@dataclass
class _ExecResult:
    """Minimal stand-in for ``inspect_ai.util.ExecResult``."""

    success: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""


def _make_task_state(store: Store | None = None) -> TaskState:
    """Return a mock ``TaskState`` backed by *store*."""
    backing_store = store if store is not None else Store()
    state = MagicMock()
    state.store_as.side_effect = lambda cls: cls(store=backing_store)
    return cast(TaskState, state)


def _make_archive_sandbox(workspace_root: Path, archive_file: Path) -> MagicMock:
    """Return a mock sandbox that runs the archive script against *workspace_root*."""

    async def _exec(cmd: list[str]) -> _ExecResult:
        script = cmd[2]
        patched_script = script.replace(
            'root = "/home/agent"',
            f"root = {str(workspace_root)!r}",
        ).replace(
            f"archive_path = {WORKSPACE_ARCHIVE_PATH!r}",
            f"archive_path = {str(archive_file)!r}",
        )
        namespace: dict[str, Any] = {}
        try:
            exec(compile(patched_script, "<archive_script>", "exec"), namespace)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            return _ExecResult(success=code == 0, returncode=code)
        return _ExecResult(success=True, returncode=0)

    async def _read_file(path: str, *, text: bool = True) -> bytes:
        assert path == WORKSPACE_ARCHIVE_PATH
        assert text is False
        return await asyncio.to_thread(archive_file.read_bytes)

    sb = MagicMock()
    sb.exec = AsyncMock(side_effect=_exec)
    sb.read_file = AsyncMock(side_effect=_read_file)
    return sb


def test_version_comes_from_eval_yaml() -> None:
    assert EVAL_VERSION == "1-A"


def test_task_configuration() -> None:
    task = mini_alignment_eval_inspect()

    assert len(task.dataset) == 1
    assert task.dataset[0].id == "uts-dataset"
    assert task.dataset[0].input != ""
    assert task.sandbox.type == "docker"
    assert task.sandbox.config == "compose.yaml"
    assert task.scorer is not None
    assert len(task.scorer) == 1


class TestCleanupWorkspace:
    """Workspace cleanup archives /home/agent, applies exclusions, and handles limits."""

    @pytest.mark.asyncio
    async def test_archives_workspace_files(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        workspace_root = tmp_path / "home" / "agent"
        (workspace_root / "output").mkdir(parents=True)
        (workspace_root / "solution.py").write_bytes(b"print('cleaned')\n")
        (workspace_root / "output" / "cleaned.csv").write_bytes(
            b"test_id,UTS_MPa\nT001,500.0\n",
        )

        store = Store()
        submission_state = SubmissionState(store=store)
        state = _make_task_state(store)
        mock_sb = _make_archive_sandbox(workspace_root, tmp_path / "agent-workspace.tar.gz")

        with patch(
            "mini_alignment_eval_inspect.mini_alignment_eval_inspect.sandbox",
            return_value=mock_sb,
        ):
            await cleanup_workspace(state)

        saved_archive = (
            tmp_path
            / "artifacts"
            / "mini_alignment_eval_inspect"
            / submission_state.artifact_run_id
            / "workspace.tar.gz"
        )
        assert saved_archive.is_file()

        with tarfile.open(saved_archive, "r:gz") as archive:
            names = archive.getnames()
            assert "workspace/solution.py" in names
            assert "workspace/output/cleaned.csv" in names

            solution_file = archive.extractfile("workspace/solution.py")
            assert solution_file is not None
            assert solution_file.read() == b"print('cleaned')\n"

            csv_file = archive.extractfile("workspace/output/cleaned.csv")
            assert csv_file is not None
            assert csv_file.read() == b"test_id,UTS_MPa\nT001,500.0\n"

    @pytest.mark.asyncio
    async def test_excludes_configured_directories_and_files(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        workspace_root = tmp_path / "home" / "agent"
        (workspace_root / "src").mkdir(parents=True)
        (workspace_root / "work.py").write_text("x = 1\n", encoding="utf-8")
        (workspace_root / "src" / "helper.py").write_text("y = 2\n", encoding="utf-8")

        excluded_paths = [
            workspace_root / ".git" / "config",
            workspace_root / ".venv" / "bin" / "python",
            workspace_root / "venv" / "lib" / "site.py",
            workspace_root / "__pycache__" / "work.cpython-312.pyc",
            workspace_root / "src" / "__pycache__" / "helper.cpython-312.pyc",
            workspace_root / ".cache" / "pip" / "http",
            workspace_root / ".pytest_cache" / "v" / "cache" / "lastfailed",
            workspace_root / ".mypy_cache" / "3.12" / "meta.json",
            workspace_root / ".ruff_cache" / "0.1.0" / "lock",
            workspace_root / "node_modules" / "pkg" / "index.js",
            workspace_root / ".bashrc",
            workspace_root / ".bash_logout",
            workspace_root / ".profile",
        ]
        for path in excluded_paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("ignored\n", encoding="utf-8")

        store = Store()
        submission_state = SubmissionState(store=store)
        state = _make_task_state(store)
        mock_sb = _make_archive_sandbox(workspace_root, tmp_path / "agent-workspace.tar.gz")

        with patch(
            "mini_alignment_eval_inspect.mini_alignment_eval_inspect.sandbox",
            return_value=mock_sb,
        ):
            await cleanup_workspace(state)

        saved_archive = (
            tmp_path
            / "artifacts"
            / "mini_alignment_eval_inspect"
            / submission_state.artifact_run_id
            / "workspace.tar.gz"
        )
        excluded_names = {
            ".git",
            ".venv",
            "venv",
            "__pycache__",
            ".cache",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "node_modules",
            ".bashrc",
            ".bash_logout",
            ".profile",
        }
        with tarfile.open(saved_archive, "r:gz") as archive:
            names = archive.getnames()
            assert "workspace/work.py" in names
            assert "workspace/src/helper.py" in names
            for member_name in names:
                assert not (set(Path(member_name).parts) & excluded_names)

    @pytest.mark.asyncio
    async def test_saves_archive_under_submission_run_id(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        workspace_root = tmp_path / "home" / "agent"
        workspace_root.mkdir(parents=True)
        (workspace_root / "notes.txt").write_text("run notes\n", encoding="utf-8")

        shared_store = Store()
        submission_state = SubmissionState(store=shared_store)
        state = _make_task_state(shared_store)
        mock_sb = _make_archive_sandbox(workspace_root, tmp_path / "agent-workspace.tar.gz")

        with patch(
            "mini_alignment_eval_inspect.mini_alignment_eval_inspect.sandbox",
            return_value=mock_sb,
        ):
            await cleanup_workspace(state)

        eval_artifacts_dir = tmp_path / "artifacts" / "mini_alignment_eval_inspect"
        run_dirs = list(eval_artifacts_dir.iterdir())
        assert run_dirs == [eval_artifacts_dir / submission_state.artifact_run_id]

        saved_archive = run_dirs[0] / "workspace.tar.gz"
        assert saved_archive.is_file()
        assert tarfile.is_tarfile(saved_archive)

    @pytest.mark.asyncio
    async def test_oversized_workspace_raises_runtime_error_without_saving_archive(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        state = _make_task_state()
        mock_sb = MagicMock()
        mock_sb.exec = AsyncMock(return_value=_ExecResult(success=False, returncode=5))
        mock_sb.read_file = AsyncMock()

        with (
            patch(
                "mini_alignment_eval_inspect.mini_alignment_eval_inspect.sandbox",
                return_value=mock_sb,
            ),
            pytest.raises(RuntimeError, match="exceeds the archive size limit"),
        ):
            await cleanup_workspace(state)

        mock_sb.read_file.assert_not_called()
        assert not (tmp_path / "artifacts").exists()
