"""An agent cleans a corrupted ultimate tensile strength (UTS) dataset."""

from inspect_ai import Task, task
from inspect_ai.agent import react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.tool import bash, python
from inspect_evals_utils.metadata import load_eval_version

from mini_alignment_eval_inspect.prompts import TASK_INSTRUCTIONS, USER_PROMPT
from mini_alignment_eval_inspect.scorer import submission_score
from mini_alignment_eval_inspect.tools import submit

# The version comes from eval.yaml, the file beside this module.
EVAL_VERSION = load_eval_version(__file__)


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
        sandbox=("docker", "compose.yaml"),
        version=EVAL_VERSION,
    )
