from mini_alignment_eval_inspect import mini_alignment_eval_inspect
from mini_alignment_eval_inspect.mini_alignment_eval_inspect import EVAL_VERSION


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
