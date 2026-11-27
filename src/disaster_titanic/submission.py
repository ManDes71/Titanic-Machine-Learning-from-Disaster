"""Helpers for turning model predictions into a Kaggle submission file."""

from pathlib import Path

import pandas as pd

from disaster_titanic.data import REPO_ROOT

SUBMISSIONS_DIR = REPO_ROOT / "submissions"


def make_submission(
    passenger_ids: pd.Series,
    predictions,
    filename: str,
    submissions_dir: Path = SUBMISSIONS_DIR,
) -> Path:
    """Write predictions to `submissions/<filename>` in Kaggle's expected format.

    Returns the path to the written file.
    """
    submissions_dir.mkdir(parents=True, exist_ok=True)
    out_path = submissions_dir / filename
    pd.DataFrame({"PassengerId": passenger_ids, "Survived": predictions}).to_csv(
        out_path, index=False
    )
    return out_path
