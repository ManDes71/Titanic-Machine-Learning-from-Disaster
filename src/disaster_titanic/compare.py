"""Compare variants and read the leaderboard without being fooled by noise.

Adapted from the `references/compare.py` of the kaggle-challenge-procedure skill:
- `compare_paired`: paired difference between two variants evaluated on the same folds;
- `mcnemar_oof`: exact McNemar test on class predictions;
- `lb_noise`, `lb_diff_noise`: noise of a leaderboard score and of a difference of submissions;
- `nested_threshold_scores`: decision threshold chosen without overfitting the OOF.
"""

import numpy as np
import pandas as pd
from scipy import stats

from disaster_titanic.cv import repeat_columns


def _per_repeat(scores) -> np.ndarray:
    if hasattr(scores, "per_repeat"):
        return np.asarray(scores.per_repeat)
    scores = np.asarray(scores, dtype=float)
    return scores.mean(axis=1) if scores.ndim == 2 else scores


def compare_paired(scores_a, scores_b, alpha: float = 0.05) -> dict:
    """Paired gain of B over A, repetition by repetition (higher score is better).

    `scores_x`: `CVResult`, array (n_repeats, n_splits) or vector (n_repeats,), computed on the
    SAME folds. The gain is judged against its own spread between repetitions, with the Student
    quantile at n_repeats - 1 degrees of freedom (about 2.26 for 10 repetitions). This decides;
    `mcnemar_oof` only checks that enough rows disagree.
    """
    a, b = _per_repeat(scores_a), _per_repeat(scores_b)
    if a.shape != b.shape or a.size < 2:
        raise ValueError("A and B need the same number of repetitions, at least 2")
    diff = b - a
    gain = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(diff.size))
    t_crit = float(stats.t.ppf(1 - alpha / 2, diff.size - 1))
    return {
        "gain": gain,
        "se": se,
        "t_crit": t_crit,
        "significant": bool(gain > t_crit * se),
        "share_repetitions_won": float((diff > 0).mean()),
        "n_repetitions": int(diff.size),
    }


def mcnemar_oof(y, pred_a, pred_b) -> tuple[int, int, float]:
    """Exact McNemar test on CLASS predictions (OOF of one repetition).

    b = rows where A is right and B wrong; c = the reverse. The accuracy gap is (c - b) / n.
    Returns (b, c, two-sided p-value). With b + c below about 20, no gain can be shown.
    """
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    ok_a, ok_b = pred_a == y, pred_b == y
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    p = stats.binomtest(c, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, float(p)


def lb_noise(p: float, n_public: int) -> float:
    """Standard deviation of an accuracy p measured on the n_public rows of the public leaderboard."""
    return float(np.sqrt(p * (1 - p) / n_public))


def lb_diff_noise(pred_a, pred_b, n_public: int) -> float:
    """Standard deviation of the accuracy difference between two submissions of classes.

    Only the d rows where they disagree count: about sqrt(d) / n_public. A leaderboard gap
    smaller than about twice this value is noise.
    """
    d = float(np.mean(np.asarray(pred_a) != np.asarray(pred_b))) * n_public
    return float(np.sqrt(d) / n_public)


def nested_threshold_scores(y, oof: np.ndarray, folds: pd.DataFrame, grid=None) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy with a decision threshold chosen WITHOUT seeing the evaluated fold.

    For each fold k of a repetition, the threshold maximizing accuracy on the OOF of the other
    folds is applied to fold k (ties go to the threshold closest to 0.5). Returns
    (tuned_scores, scores_at_0.5), each of shape (n_repeats, n_splits), to compare with
    `compare_paired`. Keep 0.5 unless the gain is significant.
    """
    grid = np.linspace(0.3, 0.7, 41) if grid is None else np.asarray(grid)
    grid = grid[np.argsort(np.abs(grid - 0.5), kind="stable")]  # max() keeps the first tie
    y = np.asarray(y)
    columns = repeat_columns(folds)
    n_splits = folds[columns[0]].nunique()
    tuned = np.empty((len(columns), n_splits))
    base = np.empty((len(columns), n_splits))
    for r, column in enumerate(columns):
        fold_ids = folds[column].to_numpy()
        for k in range(n_splits):
            other, inside = fold_ids != k, fold_ids == k
            best = max(grid, key=lambda t: np.mean(y[other] == (oof[other, r] > t)))
            tuned[r, k] = np.mean(y[inside] == (oof[inside, r] > best))
            base[r, k] = np.mean(y[inside] == (oof[inside, r] > 0.5))
    return tuned, base
