"""Reference model and CatBoost baseline shared by the notebooks.

The reference is `make_reference()`: a logistic regression on sex, class, title and the two
exceptions of the woman-child-group rule (see `wcg.py`). Since 2026-12-27 the group is the family
(surname, class, ticket) or, when no other member is known, the consecutive-ticket group: +1.16 ± 0.10
points in repeated CV over the family group alone, best public leaderboard score (0.79665). The CatBoost pipeline (`NUMERIC`, `CATEGORICAL`,
`make_pipeline`) stays as the baseline for the feature variants of `03_variantes.ipynb`.
"""

from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from disaster_titanic.features import GROUP_COLUMNS
from disaster_titanic.transformers import GroupSurvival
from disaster_titanic.wcg import FallbackWCGGroupSurvival

RANDOM_STATE = 42
N_SPLITS, N_REPEATS = 5, 10

# GroupSize (taille du groupe sur train + test) a été retiré le 2026-11-28 : sans effet mesurable (+0,01 ± 0,11).
NUMERIC = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "IsAlone", "Pclass", "GroupSurvival", "GroupCount"]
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


# Consecutive-ticket groups (see features.add_ticket_group): a second GroupSurvival on TicketGroup
TICKET_CREATED = ["TicketGroupSurvival", "TicketGroupCount"]
TICKET_NUMERIC = NUMERIC + ["TicketGroupSize"] + TICKET_CREATED


def ticket_group_steps() -> list:
    """Group steps for the consecutive-ticket variant: surname group, then ticket group."""
    return [("group", GroupSurvival()), ("ticket_group", GroupSurvival(columns=("TicketGroup",), prefix="TicketGroup"))]


def ticket_input_columns() -> list[str]:
    """Input columns of the consecutive-ticket variant (requires `add_ticket_group`)."""
    return input_columns(TICKET_NUMERIC, CATEGORICAL, CREATED_IN_PIPELINE + TICKET_CREATED, GROUP_INPUT + ["TicketGroup"])


def make_ticket_logreg() -> Pipeline:
    """Logistic regression with consecutive-ticket groups (`variante_ticket_group_logreg`)."""
    return make_pipeline(LogisticRegression(max_iter=1000), TICKET_NUMERIC, CATEGORICAL, ticket_group_steps())


# Reference model: logistic regression with the restricted WCG exceptions (since 2026-11-28),
# family group then consecutive tickets (since 2026-12-27)
REFERENCE_CATEGORICAL = ["Sex", "Pclass", "Title"]
REFERENCE_FLAGS = ["WCGWomanAllDied", "WCGBoyAllSurvived"]
REFERENCE_FEATURES = REFERENCE_CATEGORICAL + REFERENCE_FLAGS
# Input columns: sex, title and the group keys (surname, class, ticket, then TicketGroup: see features.add_ticket_group)
REFERENCE_INPUT = list(dict.fromkeys(["Sex", "Title"] + GROUP_COLUMNS + ["TicketGroup"]))


def make_reference(group_step=None) -> Pipeline:
    """Reference model: group step (fitted in each fold), one-hot of sex, class and title,
    the two WCG exceptions passed through, then a logistic regression.

    `group_step` defaults to `FallbackWCGGroupSurvival()`; pass `WCGGroupSurvival()` for the
    reference used from 2026-11-28 to 2026-12-27 (family group only).

    `WCGWomanAllDied`: a woman whose group's other women and boys all died; `WCGBoyAllSurvived`:
    a boy whose group's other women and boys all survived. Restricting the flags to women / boys
    matters: an additive model fed the unrestricted `WCGAllSurvived` also saves adult men.
    """
    encode = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), REFERENCE_CATEGORICAL),
        ("wcg", "passthrough", REFERENCE_FLAGS),
    ])
    group_step = FallbackWCGGroupSurvival() if group_step is None else group_step
    return Pipeline([("wcg", group_step), ("prep", encode), ("clf", LogisticRegression(max_iter=1000))])
