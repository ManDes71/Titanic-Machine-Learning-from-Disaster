"""MLflow experiment tracking: one run per cross-validated model.

Runs are stored in `mlflow.db` (SQLite) and their artifacts in `mlruns/`, both at the
repository root whatever the current directory. Browse them with:

    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import subprocess

import mlflow
import numpy as np
from mlflow.tracking import MlflowClient

from disaster_titanic.cv import FOLDS_PATH, OOF_DIR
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


def git_tags() -> dict:
    """Version of the code: current commit and whether uncommitted changes exist.

    Sets `mlflow.source.git.commit` (shown by the MLflow UI) and `git_dirty` ("true" when
    files differ from the commit, so the run may not be reproducible from the commit alone).
    Returns an empty dict outside a git repository.
    """
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return {}
    return {"mlflow.source.git.commit": commit, "git_commit": commit[:7], "git_dirty": str(dirty).lower()}


def log_cv_run(
    run_name: str,
    scores: np.ndarray,
    n_repeats: int,
    n_splits: int,
    params: dict | None = None,
    features: list[str] | None = None,
    tags: dict | None = None,
    oof: np.ndarray | None = None,
    test_pred: np.ndarray | None = None,
) -> str:
    """Log the fold scores of a repeated cross-validation as one MLflow run.

    `scores` are in the order of `RepeatedStratifiedKFold` (repetition by repetition).
    Logs `cv_mean`, `cv_std_repetitions` (std of the per-repetition means, the one used
    to judge a difference between variants), `cv_std_folds`, and one `cv_repetition`
    value per repetition, plus the git commit of the code (see `git_tags`). `oof` and `test_pred` (see `cv.CVResult`) are saved as
    `oof/<run_name>_oof.npy` and `oof/<run_name>_test.npy` and attached to the run
    (artifact folder `predictions`). Returns the run id, needed to add the Kaggle score later.
    """
    scores = np.asarray(scores)
    per_repetition = scores.reshape(n_repeats, n_splits).mean(axis=1)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({"n_splits": n_splits, "n_repeats": n_repeats, **(params or {})})
        if features is not None:
            mlflow.log_param("features", ", ".join(features))
            mlflow.log_param("n_features", len(features))
        mlflow.log_metrics({
            "cv_mean": float(scores.mean()),
            "cv_std_repetitions": float(per_repetition.std()),
            "cv_std_folds": float(scores.std()),
        })
        for step, value in enumerate(per_repetition):
            mlflow.log_metric("cv_repetition", float(value), step=step)
        mlflow.set_tags({**git_tags(), **(tags or {})})
        mlflow.log_param("folds_file", FOLDS_PATH.name)
        OOF_DIR.mkdir(exist_ok=True)
        for suffix, values in (("oof", oof), ("test", test_pred)):
            if values is not None:
                path = OOF_DIR / f"{run_name}_{suffix}.npy"
                np.save(path, values)
                mlflow.log_artifact(str(path), artifact_path="predictions")
    return run.info.run_id


def log_submission(run_id: str, path) -> None:
    """Attach a submission file to its run (artifact) and tag the run with the file name."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    client.log_artifact(run_id, str(path), artifact_path="submission")
    client.set_tag(run_id, "submission", path.name)


def log_lb_score(run_id: str, score: float) -> None:
    """Add the public leaderboard score of a submitted run (metric and tag `lb_public`)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    client.log_metric(run_id, "lb_public", score)
    client.set_tag(run_id, "lb_public", str(score))
