"""Fixed cross-validation folds and a CV loop that keeps out-of-fold predictions.

`folds.csv` (repository root) stores, for each training passenger, its fold number in
every repetition of the repeated stratified K-fold. It is generated once and then read
by every notebook and model, so all models are evaluated, and can be blended, on the
same splits.
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold

from disaster_titanic.data import REPO_ROOT

FOLDS_PATH = REPO_ROOT / "folds.csv"
OOF_DIR = REPO_ROOT / "oof"


def make_folds(train: pd.DataFrame, n_splits: int = 5, n_repeats: int = 10, random_state: int = 42) -> pd.DataFrame:
    """Assign each passenger a fold number per repetition (columns `repeat_0` ... `repeat_<n-1>`).

    Uses `RepeatedStratifiedKFold` on `Survived`, so the splits are the same as
    `RepeatedStratifiedKFold(n_splits, n_repeats, random_state)` in the rest of the project.
    """
    folds = pd.DataFrame({"PassengerId": train["PassengerId"].to_numpy()})
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    for i, (_, val_idx) in enumerate(cv.split(train, train["Survived"])):
        repeat, fold = divmod(i, n_splits)
        folds.loc[val_idx, f"repeat_{repeat}"] = fold
    return folds.astype(int)


def load_folds(train: pd.DataFrame, path=FOLDS_PATH, **kwargs) -> pd.DataFrame:
    """Read `folds.csv`, generating it with `make_folds(train, **kwargs)` if it does not exist.

    Checks that the file matches `train` (same passengers in the same order).
    """
    if not path.exists():
        make_folds(train, **kwargs).to_csv(path, index=False)
    folds = pd.read_csv(path)
    if not np.array_equal(folds["PassengerId"].to_numpy(), train["PassengerId"].to_numpy()):
        raise ValueError(f"{path} does not match the training set: delete it to regenerate it")
    return folds


def repeat_columns(folds: pd.DataFrame) -> list[str]:
    """Names of the repetition columns of `folds` (`repeat_0`, `repeat_1`, ...)."""
    return [c for c in folds.columns if c.startswith("repeat_")]


def iter_splits(folds: pd.DataFrame, repeats: list[int] | None = None):
    """Yield (train_idx, val_idx) repetition by repetition, fold by fold (usable as `cv=`).

    `repeats` restricts to some repetitions (e.g. `[0]`), all by default.
    """
    columns = repeat_columns(folds)
    if repeats is not None:
        columns = [columns[r] for r in repeats]
    for column in columns:
        fold_ids = folds[column].to_numpy()
        for fold in np.unique(fold_ids):
            yield np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)


@dataclass
class CVResult:
    """Output of `run_cv`.

    - `scores`: accuracy of each fold, shape (n_repeats, n_splits);
    - `oof`: out-of-fold survival probability, one column per repetition (shape n_train x n_repeats),
      rows in the order of the training set;
    - `test`: survival probability on the test set, averaged over every fold model (shape n_test);
    - `duration`: wall-clock time of the cross-validation, in seconds.
    """

    scores: np.ndarray
    oof: np.ndarray
    test: np.ndarray
    duration: float = 0.0

    @property
    def per_repeat(self) -> np.ndarray:
        """Mean score of each repetition: the unit of paired comparisons (see `compare.py`)."""
        return self.scores.mean(axis=1)

    @property
    def mean(self) -> float:
        return float(self.scores.mean())

    @property
    def std_repetitions(self) -> float:
        """Spread of the per-repetition means (not the spread between folds)."""
        return float(self.per_repeat.std(ddof=1)) if len(self.per_repeat) > 1 else 0.0


def _fit_fold(model, X, y, X_test, train_idx, val_idx):
    model = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
    return model.predict_proba(X.iloc[val_idx])[:, 1], model.predict_proba(X_test)[:, 1]


def run_cv(model, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, folds: pd.DataFrame, n_jobs: int = -1) -> CVResult:
    """Cross-validate `model` on the fixed `folds`, keeping out-of-fold and test probabilities.

    A fold score is the accuracy at the 0.5 threshold (same as `model.predict`). The
    validation fold is only used for the score (no early stopping on it).
    """
    start = time.perf_counter()
    splits = list(iter_splits(folds))
    n_repeats = len(repeat_columns(folds))
    n_splits = len(splits) // n_repeats
    outputs = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(model, X, y, X_test, tr, va) for tr, va in splits)

    oof = np.full((len(X), n_repeats), np.nan)
    scores = np.empty((n_repeats, n_splits))
    for i, ((_, val_idx), (val_proba, _)) in enumerate(zip(splits, outputs)):
        r, k = divmod(i, n_splits)
        oof[val_idx, r] = val_proba
        scores[r, k] = accuracy_score(y.iloc[val_idx], (val_proba > 0.5).astype(int))
    test = np.mean([test_proba for _, test_proba in outputs], axis=0)
    return CVResult(scores=scores, oof=oof, test=test, duration=time.perf_counter() - start)
