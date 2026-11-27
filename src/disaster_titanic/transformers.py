"""scikit-learn transformers that need the target and must be fitted inside CV folds."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from disaster_titanic.features import GROUP_COLUMNS


class GroupSurvival(BaseEstimator, TransformerMixin):
    """Add the survival rate of the other members of a passenger's group.

    A group is defined by `columns` (default `Surname` + `Pclass` + `Ticket`). Adds
    `<prefix>Survival` (mean `Survived` of the *other* group members, the global rate
    when there are none) and `<prefix>Count` (number of other group members seen in `fit`).
    With the defaults these are `GroupSurvival` and `GroupCount`; use another `prefix`
    to chain several instances with different group definitions in one Pipeline.

    `fit_transform` excludes each row from its own group statistics (leave-one-out)
    so the model cannot read its own label; `transform` uses the full statistics
    learned in `fit`. Put it first in a Pipeline so it is refitted on every CV fold.
    """

    def __init__(self, columns=tuple(GROUP_COLUMNS), prefix="Group"):
        self.columns = columns
        self.prefix = prefix

    def _keys(self, X: pd.DataFrame) -> pd.Series:
        return X[list(self.columns)].astype(str).agg("_".join, axis=1)

    def fit(self, X: pd.DataFrame, y) -> "GroupSurvival":
        y = pd.Series(y).reset_index(drop=True)
        stats = y.groupby(self._keys(X).reset_index(drop=True)).agg(["sum", "count"])
        self.sums_ = stats["sum"]
        self.counts_ = stats["count"]
        self.prior_ = y.mean()
        return self

    def _build(self, X: pd.DataFrame, sums: pd.Series, counts: pd.Series) -> pd.DataFrame:
        X = X.copy()
        rate = sums / counts.where(counts > 0)
        X[f"{self.prefix}Survival"] = rate.fillna(self.prior_).to_numpy()
        X[f"{self.prefix}Count"] = counts.to_numpy()
        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        keys = self._keys(X)
        sums = keys.map(self.sums_).fillna(0).reset_index(drop=True)
        counts = keys.map(self.counts_).fillna(0).reset_index(drop=True)
        out = self._build(X.reset_index(drop=True), sums, counts)
        out.index = X.index
        return out

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        self.fit(X, y)
        y = pd.Series(y).reset_index(drop=True)
        keys = self._keys(X).reset_index(drop=True)
        sums = keys.map(self.sums_) - y
        counts = keys.map(self.counts_) - 1
        out = self._build(X.reset_index(drop=True), sums, counts)
        out.index = X.index
        return out
