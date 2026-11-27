"""Reference model: feature lists, preprocessing and pipeline shared by the notebooks.

`02_baseline.ipynb` compares classifiers on this reference; `03_variantes.ipynb` changes one
thing at a time (features, group definitions) and compares to it on the same folds.
"""

from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from disaster_titanic.transformers import GroupSurvival

RANDOM_STATE = 42
N_SPLITS, N_REPEATS = 5, 10

NUMERIC = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "IsAlone", "Pclass", "GroupSize", "GroupSurvival", "GroupCount"]
CATEGORICAL = ["Sex", "Embarked", "Title"]
# Columns created inside the pipeline by GroupSurvival, so absent from the input data
CREATED_IN_PIPELINE = ["GroupSurvival", "GroupCount"]
# Raw columns GroupSurvival needs to build the groups
GROUP_INPUT = ["Surname", "Ticket"]


def input_columns(numeric=NUMERIC, categorical=CATEGORICAL, created=CREATED_IN_PIPELINE, extra=GROUP_INPUT) -> list[str]:
    """Columns to select from the data: model features minus those created in the pipeline, plus group keys."""
    return [c for c in numeric if c not in created] + list(categorical) + [c for c in extra if c not in numeric]


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL) -> ColumnTransformer:
    """Median imputation + scaling for numeric columns, mode imputation + one-hot for categorical ones."""
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, list(numeric)),
        ("cat", categorical_steps, list(categorical)),
    ])


def make_catboost() -> CatBoostClassifier:
    """Reference classifier (best in repeated CV, 0.78947 on the public leaderboard)."""
    return CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, random_seed=RANDOM_STATE,
                              verbose=0, allow_writing_files=False)


def make_pipeline(clf, numeric=NUMERIC, categorical=CATEGORICAL, group_steps=None) -> Pipeline:
    """Target-dependent group steps (default: one `GroupSurvival`), then preprocessing, then `clf`.

    `group_steps` is a list of (name, transformer); pass `[]` for a model without group survival.
    """
    if group_steps is None:
        group_steps = [("group", GroupSurvival())]
    return Pipeline([*group_steps, ("prep", make_preprocessor(numeric, categorical)), ("clf", clf)])
