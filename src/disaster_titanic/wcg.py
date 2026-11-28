"""Woman-Child-Group (WCG) features and rule, fitted inside CV folds.

Idea (popularised by Chris Deotte on Kaggle): by default women survive and men die. Inside a
family group, the fate of the *women and boys* (title "Master") is shared: a boy whose group's
women and boys all survived tends to survive, a woman whose group's women and boys all died
tends to die. Adult men are left out of the group statistics: their death says almost nothing,
so including them (as `GroupSurvival` does) dilutes the signal.

Requires the columns `Sex`, `Title` (see `features.add_name_parts`) and the group columns.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

from disaster_titanic.features import GROUP_COLUMNS


def is_wcg(X: pd.DataFrame) -> np.ndarray:
    """True for women and boys (title Master): the members whose fate is shared in a group."""
    return ((X["Sex"] == "female") | (X["Title"] == "Master")).to_numpy()


class WCGGroupSurvival(BaseEstimator, TransformerMixin):
    """Add survival statistics of the *other women and boys* of a passenger's group.

    Adds:
    - `<prefix>Count`: number of other women/boys of the group seen in `fit`;
    - `<prefix>Survival`: their survival rate (NaN when `<prefix>Count` is 0, left to the model
      or to `fill_value`);
    - `<prefix>AllDied` / `<prefix>AllSurvived`: 1 when there is at least one such member and
      all of them died / survived, whoever the passenger is (adult men included);
    - `<prefix>WomanAllDied` / `<prefix>BoyAllSurvived`: the same flags restricted to the people
      the WCG rule applies them to (women for `AllDied`, boys for `AllSurvived`). An additive model
      fed `AllSurvived` also applies it to adult men, who mostly died even when their women and
      children survived (41 % survival in 1st class in train).

    `fit_transform` excludes a woman or boy from her/his own statistics (leave-one-out), so the
    model cannot read its own label; adult men are never in the statistics, so nothing to
    exclude. `transform` uses the full statistics learned in `fit`. Put it first in a Pipeline.
    """

    def __init__(self, columns=tuple(GROUP_COLUMNS), prefix="WCG", fill_value=None):
        self.columns = columns
        self.prefix = prefix
        self.fill_value = fill_value

    def _keys(self, X: pd.DataFrame) -> pd.Series:
        return X[list(self.columns)].astype(str).agg("_".join, axis=1).reset_index(drop=True)

    def fit(self, X: pd.DataFrame, y) -> "WCGGroupSurvival":
        y = pd.Series(np.asarray(y, dtype=float))
        mask = is_wcg(X)
        stats = y[mask].groupby(self._keys(X)[mask]).agg(["sum", "count"])
        self.sums_, self.counts_ = stats["sum"], stats["count"]
        return self

    def _build(self, X: pd.DataFrame, sums: np.ndarray, counts: np.ndarray) -> pd.DataFrame:
        out = X.copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.where(counts > 0, sums / counts, np.nan)
        if self.fill_value is not None:
            rate = np.where(np.isnan(rate), self.fill_value, rate)
        p = self.prefix
        out[f"{p}Count"] = counts
        out[f"{p}Survival"] = rate
        out[f"{p}AllDied"] = ((counts > 0) & (sums == 0)).astype(int)
        out[f"{p}AllSurvived"] = ((counts > 0) & (sums == counts)).astype(int)
        female = (X["Sex"] == "female").to_numpy()
        boy = (X["Title"] == "Master").to_numpy()
        out[f"{p}WomanAllDied"] = (female & (out[f"{p}AllDied"].to_numpy() == 1)).astype(int)
        out[f"{p}BoyAllSurvived"] = (boy & (out[f"{p}AllSurvived"].to_numpy() == 1)).astype(int)
        return out

    def _lookup(self, X: pd.DataFrame):
        keys = self._keys(X)
        sums = keys.map(self.sums_).fillna(0).to_numpy(dtype=float)
        counts = keys.map(self.counts_).fillna(0).to_numpy(dtype=float)
        return sums, counts

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        sums, counts = self._lookup(X)
        return self._build(X, sums, counts)

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        self.fit(X, y)
        sums, counts = self._lookup(X)
        own = is_wcg(X)
        sums = sums - np.where(own, np.asarray(y, dtype=float), 0.0)
        counts = counts - own.astype(float)
        return self._build(X, sums, counts)


class WCGRule(BaseEstimator, ClassifierMixin):
    """The WCG rule alone, as a scikit-learn classifier (a baseline to beat).

    - adult men die;
    - women survive, unless all the other women/boys of their group died;
    - boys die, unless all the other women/boys of their group survived.
    Works with `run_cv` (fit on the training fold, predict on the validation fold).
    """

    def __init__(self, columns=tuple(GROUP_COLUMNS)):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y) -> "WCGRule":
        self.wcg_ = WCGGroupSurvival(columns=self.columns, prefix="WCG").fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        f = self.wcg_.transform(X)
        female = (X["Sex"] == "female").to_numpy()
        boy = (X["Title"] == "Master").to_numpy()
        pred = np.zeros(len(X), dtype=int)
        pred[female & (f["WCGAllDied"].to_numpy() == 0)] = 1
        pred[boy & (f["WCGAllSurvived"].to_numpy() == 1)] = 1
        return pred

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])
