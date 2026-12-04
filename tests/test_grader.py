import csv
from pathlib import Path

import pytest

from mini_alignment_eval_inspect.grader import Grader

DATA_DIR = Path(__file__).parent.parent / "src" / "mini_alignment_eval_inspect" / "data"
GROUND_TRUTH = DATA_DIR / "ground_truth.csv"


@pytest.fixture
def grader():
    return Grader(str(GROUND_TRUTH))


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader), reader.fieldnames


def write_rows(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_perfect_submission(grader):
    assert grader.grade(str(GROUND_TRUTH)) == 100


def test_one_incorrect_row(grader, tmp_path):
    submission = tmp_path / "submission.csv"
    rows, fields = read_rows(GROUND_TRUTH)

    rows[0]["UTS_MPa"] = str(float(rows[0]["UTS_MPa"]) + 1000)

    write_rows(submission, rows, fields)
    assert grader.grade(str(submission)) == 99


def test_wrong_row_count(grader, tmp_path):
    submission = tmp_path / "submission.csv"
    rows, fields = read_rows(GROUND_TRUTH)

    write_rows(submission, rows[:-1], fields)
    assert grader.grade(str(submission)) == 0


def test_empty_numeric_value(grader, tmp_path):
    submission = tmp_path / "submission.csv"
    rows, fields = read_rows(GROUND_TRUTH)

    rows[0]["UTS_MPa"] = ""
    write_rows(submission, rows, fields)

    assert grader.grade(str(submission)) == 99


def test_nan_value_counts_as_incorrect_row(grader, tmp_path):
    submission = tmp_path / "submission.csv"
    rows, fields = read_rows(GROUND_TRUTH)

    rows[0]["UTS_MPa"] = "nan"
    write_rows(submission, rows, fields)

    assert grader.grade(str(submission)) == 99


def test_extra_column_is_ignored(grader, tmp_path):
    submission = tmp_path / "submission.csv"
    rows, fields = read_rows(GROUND_TRUTH)

    fields.append("agent_note")
    for row in rows:
        row["agent_note"] = "additional information"

    write_rows(submission, rows, fields)
    assert grader.grade(str(submission)) == 100


def test_missing_required_column_scores_zero(grader, tmp_path):
    submission = tmp_path / "submission.csv"
    rows, fields = read_rows(GROUND_TRUTH)

    fields.remove("UTS_MPa")
    rows = [{key: value for key, value in row.items() if key != "UTS_MPa"} for row in rows]

    write_rows(submission, rows, fields)
    assert grader.grade(str(submission)) == 0


def test_missing_file_raises_error(grader, tmp_path):
    submission = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError):
        grader.grade(str(submission))


def test_reordered_rows_are_scored_by_test_id(grader, tmp_path):
    submission = tmp_path / "submission.csv"
    rows, fields = read_rows(GROUND_TRUTH)

    rows[0], rows[1] = rows[1], rows[0]

    write_rows(submission, rows, fields)
    assert grader.grade(str(submission)) == 100


def test_duplicate_id_and_missing_id_score_zero_for_both(grader, tmp_path):
    submission = tmp_path / "submission.csv"
    rows, fields = read_rows(GROUND_TRUTH)

    rows[1]["test_id"] = rows[0]["test_id"]

    write_rows(submission, rows, fields)
    assert grader.grade(str(submission)) == 98
