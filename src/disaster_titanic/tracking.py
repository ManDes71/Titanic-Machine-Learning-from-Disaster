"""MLflow experiment tracking: one run per cross-validated model.

Runs are stored in `mlflow.db` (SQLite) and their artifacts in `mlruns/`, both at the
repository root whatever the current directory. Browse them with:

    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

Rule: commit before running an experiment, so that its run points to the exact code.
"""

import subprocess
from pathlib import Path

import mlflow
import numpy as np
from mlflow.tracking import MlflowClient

from disaster_titanic.cv import FOLDS_PATH, OOF_DIR, CVResult
from disaster_titanic.data import REPO_ROOT

TRACKING_URI = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"
ARTIFACTS_DIR = REPO_ROOT / "mlruns"
EXPERIMENT_NAME = "titanic"


def setup_tracking(experiment_name: str = EXPERIMENT_NAME) -> str:
    """Point MLflow to the repository store and select the experiment, creating it if needed.

    Returns the experiment id.
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name, artifact_location=ARTIFACTS_DIR.as_uri())
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)
    return experiment_id


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def log_git_state() -> None:
    """Log the state of the code in the active run.

    - tags `mlflow.source.git.commit` (shown by the MLflow UI) and `git_commit` (short hash);
    - tag `git_dirty`: "true" when `git status --porcelain` is not empty, untracked files
      included (`git diff HEAD` alone misses a new file that was never committed);
    - artifacts `git/git_diff.patch` and `git/git_untracked.txt` when there are changes,
      to rebuild the exact code of the run.
    Outside a git repository, only sets `git_dirty` to "unknown".
    """
    try:
        commit = _git("rev-parse", "HEAD").strip()
        status = _git("status", "--porcelain")
        diff = _git("diff", "HEAD")
        untracked = _git("ls-files", "--others", "--exclude-standard")
    except (OSError, subprocess.CalledProcessError):
        mlflow.set_tag("git_dirty", "unknown")
        return
    mlflow.set_tags({
        "mlflow.source.git.commit": commit,
        "git_commit": commit[:7],
        "git_dirty": str(bool(status.strip())).lower(),
    })
    if diff:
        mlflow.log_text(diff, "git/git_diff.patch")
    if untracked:
        mlflow.log_text(untracked, "git/git_untracked.txt")


def log_cv_run(
    run_name: str,
    result: CVResult,
    params: dict | None = None,
    features: list[str] | None = None,
    tags: dict | None = None,
    metrics: dict | None = None,
) -> str:
    """Log a `CVResult` (see `cv.run_cv`) as one MLflow run and return its run id.

    `metrics` adds extra values, e.g. the paired gain against the reference.

    Logs the git state (`log_git_state`), params, features, `cv_mean`, `cv_std_repetitions`
    (spread of the per-repetition means, the one that matters for paired comparisons),
    `cv_std_folds` (for information only, never decide with it), `duration_s`, one
    `cv_repetition` value per repetition, and the out-of-fold and test predictions, saved as
    `oof/<run_name>_oof.npy` / `oof/<run_name>_test.npy` and attached to the run (artifact
    folder `predictions`). The run id is needed to add the submission and the Kaggle score.
    """
    n_repeats, n_splits = result.scores.shape
    with mlflow.start_run(run_name=run_name) as run:
        log_git_state()
        mlflow.log_params({"n_splits": n_splits, "n_repeats": n_repeats, "folds_file": FOLDS_PATH.name,
                           **(params or {})})
        if features is not None:
            mlflow.log_param("features", ", ".join(features))
            mlflow.log_param("n_features", len(features))
        mlflow.log_metrics({
            "cv_mean": result.mean,
            "cv_std_repetitions": result.std_repetitions,
            "cv_std_folds": float(result.scores.std()),
            "duration_s": float(result.duration),
            **(metrics or {}),
        })
        for step, value in enumerate(result.per_repeat):
            mlflow.log_metric("cv_repetition", float(value), step=step)
        mlflow.set_tags(tags or {})
        OOF_DIR.mkdir(exist_ok=True)
        for suffix, values in (("oof", result.oof), ("test", result.test)):
            path = OOF_DIR / f"{run_name}_{suffix}.npy"
            np.save(path, values)
            mlflow.log_artifact(str(path), artifact_path="predictions")
    return run.info.run_id


def log_submission(run_id: str, path: Path) -> None:
    """Attach a submission file to its run (artifact) and tag the run with the file name."""
    client = MlflowClient(TRACKING_URI)
    client.log_artifact(run_id, str(path), artifact_path="submission")
    client.set_tag(run_id, "submission", Path(path).name)


def log_lb_score(run_id: str, score: float) -> None:
    """Add the public leaderboard score of a submitted run (metric and tag `lb_public`)."""
    client = MlflowClient(TRACKING_URI)
    client.log_metric(run_id, "lb_public", score)
    client.set_tag(run_id, "lb_public", str(score))
