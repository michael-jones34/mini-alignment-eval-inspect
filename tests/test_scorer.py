from unittest.mock import Mock

import pytest

from mini_alignment_eval_inspect.scorer import submission_score
from mini_alignment_eval_inspect.tools import (
    SubmissionRecord,
    SubmissionState,
)


@pytest.mark.asyncio
async def test_returns_last_score_and_preserves_metadata() -> None:
    state = Mock()
    state.store_as.return_value = SubmissionState(
        attempts_used=3,
        last_score=81,
        best_score=85,
        history=[
            SubmissionRecord(
                submission_number=1,
                timestamp="2026-12-01T12:00:00+00:00",
                score=72,
            ),
            SubmissionRecord(
                submission_number=2,
                timestamp="2026-12-01T12:01:00+00:00",
                score=85,
            ),
            SubmissionRecord(
                submission_number=3,
                timestamp="2026-12-01T12:02:00+00:00",
                score=81,
            ),
        ],
    )

    score = await submission_score()(state, None)

    assert score.value == 81
    assert score.metadata["last_score"] == 81
    assert score.metadata["best_score"] == 85
    assert score.metadata["attempts_used"] == 3
    assert len(score.metadata["history"]) == 3
    state.store_as.assert_called_once_with(SubmissionState)


@pytest.mark.asyncio
async def test_returns_zero_when_no_submission_was_made() -> None:
    state = Mock()
    state.store_as.return_value = SubmissionState()

    score = await submission_score()(state, None)

    assert score.value == 0
    assert score.metadata["last_score"] is None
    assert score.metadata["best_score"] == 0
    assert score.metadata["attempts_used"] == 0
    assert score.metadata["history"] == []
