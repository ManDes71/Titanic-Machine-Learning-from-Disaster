"""Loading raw Kaggle CSVs into pandas DataFrames.

All paths are resolved relative to the repository root so these helpers
work the same way whether called from a notebook in notebooks/ or a
script anywhere else in the project.
"""

from pathlib import Path

import pandas as pd

# repository_root/src/disaster_titanic/data.py -> repository_root
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def load_train(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the labeled training set (includes the `Survived` column)."""
    return pd.read_csv(data_dir / "train.csv")


def load_test(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the unlabeled test set used to produce Kaggle submissions."""
    return pd.read_csv(data_dir / "test.csv")


def load_gender_submission(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the sample submission file (predicts survival from sex only)."""
    return pd.read_csv(data_dir / "gender_submission.csv")
