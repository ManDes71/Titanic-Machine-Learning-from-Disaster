"""Variables et règle Woman-Child-Group (WCG), entraînées à l'intérieur des plis de validation croisée (CV folds).

Idée (popularisée par Chris Deotte sur Kaggle) : par défaut, les femmes survivent et les hommes meurent. 
Au sein d'un groupe familial, le sort des femmes et des garçons (titre « Master ») est partagé : 
un garçon dont toutes les femmes et tous les garçons du groupe ont survécu a tendance à survivre ; 
une femme dont toutes les femmes et tous les garçons du groupe sont morts a tendance à mourir. 
Les hommes adultes sont exclus des statistiques de groupe : leur décès n'apporte quasiment aucune information, 
donc les inclure (comme le fait GroupSurvival) dilue le signal.

Requiert les colonnes Sex, Title (voir features.add_name_parts) ainsi que les colonnes de groupe.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

from disaster_titanic.features import GROUP_COLUMNS
# Exemple de colonnes de groupe : nom de famille, classe et billet
# GROUP_COLUMNS = ["Surname", "Pclass", "Ticket"]

# Renvoie `True` pour les femmes (filles comprises, puisqu'elles sont `female`) et pour les garçons, 
# que l'on reconnaît au titre « Master ». Les hommes adultes (`Mr`, `Dr`, `Rev`…) ne comptent pas.
def is_wcg(X: pd.DataFrame) -> np.ndarray:
    """True for women and boys (title Master): the members whose fate is shared in a group."""
    return ((X["Sex"] == "female") | (X["Title"] == "Master")).to_numpy()


class WCGGroupSurvival(TransformerMixin, BaseEstimator):
    """Ajoute les statistiques de survie des autres femmes et garçons du groupe d'un passager.

Ajoute :

<prefix>Count : nombre d'autres femmes/garçons du groupe vus pendant fit ;

<prefix>Survival : leur taux de survie (NaN lorsque <prefix>Count vaut 0, laissé au modèle ou à fill_value) ;

<prefix>AllDied / <prefix>AllSurvived : 1 lorsqu'il y a au moins un tel membre et que tous sont morts / ont survécu, 
quel que soit le passager (hommes adultes compris) ;

<prefix>WomanAllDied / <prefix>BoyAllSurvived : les mêmes indicateurs restreints aux personnes auxquelles la règle WCG 
les applique (les femmes pour AllDied, les garçons pour AllSurvived). Un modèle additif alimenté par AllSurvived l'applique 
également aux hommes adultes, qui sont pourtant majoritairement morts même lorsque leurs femmes et leurs enfants ont 
survécu (41 % de survie en 1re classe dans le jeu d'entraînement).

fit_transform exclut une femme ou un garçon de ses propres statistiques (leave-one-out), afin que le modèle ne puisse pas 
lire sa propre étiquette (label) ; les hommes adultes ne figurent jamais dans les statistiques, il n'y a donc rien à exclure. transform utilise les statistiques complètes apprises pendant fit. À placer en premier dans un Pipeline.
    """
    def __init__(self, columns=tuple(GROUP_COLUMNS), prefix="WCG", fill_value=None):
        self.columns = columns
        self.prefix = prefix
        self.fill_value = fill_value

# Les colonnes de GROUP_COLUMNS (par exemple nom de famille, classe, billet) sont concaténées en une clé unique, 
# du genre "Andersson_3_347082". Deux passagers avec la même clé appartiennent au même groupe.  
    def _keys(self, X: pd.DataFrame) -> pd.Series:
        return X[list(self.columns)].astype(str).agg("_".join, axis=1).reset_index(drop=True)

#Pour chaque groupe, on ne garde que les femmes et les garçons, et on retient :
# sums_ : le nombre de survivants ;
# counts_ : le nombre de membres femmes et garçons.    
    def fit(self, X: pd.DataFrame, y) -> "WCGGroupSurvival":
        y = pd.Series(np.asarray(y, dtype=float))
        mask = is_wcg(X)
        stats = y[mask].groupby(self._keys(X)[mask]).agg(["sum", "count"])
        self.sums_, self.counts_ = stats["sum"], stats["count"]
        return self

# transform : appliquer les statistiques à de nouveaux passagers
# Après avoir obtenu sums et counts via _lookup, _build ajoute les colonnes suivantes (préfixe WCG par défaut) :

#Colonne	Signification
# WCGCount	nombre d'autres femmes et garçons du groupe vus pendant fit
# WCGSurvival	leur taux de survie (NaN si Count = 0, sauf si fill_value est renseigné)
# WCGAllDied	1 si au moins un tel membre existe et que tous sont morts
# WCGAllSurvived	1 si au moins un tel membre existe et que tous ont survécu
# WCGWomanAllDied	AllDied, mais seulement pour une femme
# WCGBoyAllSurvived	AllSurvived, mais seulement pour un garçon
# AllDied et AllSurvived sont calculés pour tout le monde, hommes adultes compris. 
# Donner AllSurvived tel quel à la régression logistique l'a fait échouer (notebook 09_regle_wcg_2) : elle l'appliquait
# aussi aux hommes adultes. Les deux colonnes restreintes corrigent ce problème (voir le docstring de la classe).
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

# _lookup va chercher sums et counts par clé de groupe. Un groupe absent du train reçoit 0 et 0.
    def _lookup(self, X: pd.DataFrame):
        keys = self._keys(X)
        sums = keys.map(self.sums_).fillna(0).to_numpy(dtype=float)
        counts = keys.map(self.counts_).fillna(0).to_numpy(dtype=float)
        return sums, counts

# transform applique _build sur les sums et counts obtenus via _lookup.
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        sums, counts = self._lookup(X)
        return self._build(X, sums, counts)

# fit_transform applique fit puis ajuste les sums et counts pour exclure l'observation courante avant d'appeler _build.
    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        self.fit(X, y)
        sums, counts = self._lookup(X)
        own = is_wcg(X)
        sums = sums - np.where(own, np.asarray(y, dtype=float), 0.0)
        counts = counts - own.astype(float)
        return self._build(X, sums, counts)


class FallbackWCGGroupSurvival(WCGGroupSurvival):
    """Statistiques du groupe familial ; à défaut, celles du groupe de billets consécutifs.

    Pour chaque passager, si le groupe `columns` contient une autre femme ou un autre garçon vu pendant fit, on utilise
    son sort. Sinon seulement, on utilise celui du groupe `fallback_columns` (par défaut `TicketGroup`, à créer avant
    avec features.add_ticket_group). Une famille connue n'est donc jamais mélangée à des inconnus dont le billet se suit.

    Ajoute les mêmes colonnes que WCGGroupSurvival, avec la même exclusion du passager lui-même dans fit_transform.
    """

    def __init__(self, columns=tuple(GROUP_COLUMNS), fallback_columns=("TicketGroup",), prefix="WCG", fill_value=None):
        super().__init__(columns=columns, prefix=prefix, fill_value=fill_value)
        self.fallback_columns = fallback_columns

    def fit(self, X: pd.DataFrame, y) -> "FallbackWCGGroupSurvival":
        super().fit(X, y)
        self.fallback_ = WCGGroupSurvival(columns=self.fallback_columns).fit(X, y)
        return self

    def _lookup(self, X: pd.DataFrame, own=None):
        # own : survie du passager à retirer de ses propres groupes (None pour de nouveaux passagers)
        sums, counts = super()._lookup(X)
        fallback_sums, fallback_counts = self.fallback_._lookup(X)
        if own is not None:
            mask = is_wcg(X)
            own_sums, own_counts = np.where(mask, own, 0.0), mask.astype(float)
            sums, counts = sums - own_sums, counts - own_counts
            fallback_sums, fallback_counts = fallback_sums - own_sums, fallback_counts - own_counts
        known = counts > 0
        return np.where(known, sums, fallback_sums), np.where(known, counts, fallback_counts)

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        self.fit(X, y)
        return self._build(X, *self._lookup(X, own=np.asarray(y, dtype=float)))


# Vérifie si l'observation correspond à une femme ou à un garçon.
# Renvoie un tableau booléen de la même longueur que `X`.
# En héritant de BaseEstimator et ClassifierMixin, la classe respecte 
# l'API scikit-learn (fit, predict, predict_proba, attribut classes_), ce qui permet de l'évaluer directement dans une boucle de validation croisée (run_cv).
class WCGRule(ClassifierMixin, BaseEstimator):
    """The WCG rule alone, as a scikit-learn classifier (a baseline to beat).

    - adult men die;
    - women survive, unless all the other women/boys of their group died;
    - boys die, unless all the other women/boys of their group survived.
    Works with `run_cv` (fit on the training fold, predict on the validation fold).
    """

# stocke les colonnes servant à identifier un groupe (par exemple nom de famille, classe et numéro de billet, 
# concaténés en clé unique).
    def __init__(self, columns=tuple(GROUP_COLUMNS)):
        self.columns = columns
# Pendant ce fit, la classe ne mémorise que les comptes et sommes de survivants des femmes et des garçons de chaque groupe
    def fit(self, X: pd.DataFrame, y) -> "WCGRule":
        self.wcg_ = WCGGroupSurvival(columns=self.columns, prefix="WCG").fit(X, y)
        self.classes_ = np.array([0, 1])
        return self
    """
appelle self.wcg_.transform(X) pour récupérer les drapeaux de groupe, initialise toutes les prédictions à 0 (décès par défaut),
 puis applique trois règles :

Hommes adultes : non touchés par les masques, ils restent donc à 0 (mort).

Femmes (Sex == "female") : passent à 1 (survie) si WCGAllDied == 0. Autrement dit, une femme survit par défaut — 
y compris si elle voyage seule ou si son groupe est absent du train (WCGCount == 0) — sauf si au moins 
un autre membre femme/garçon de son groupe a été vu dans fit et que tous sont morts.

Garçons (Title == "Master") : passent à 1 (survie) uniquement si WCGAllSurvived == 1. Par défaut un garçon est 
prédit mort (0), sauf si au moins une femme/garçon de son groupe a été vue dans fit et que tous ont survécu.

    """
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        f = self.wcg_.transform(X)
        female = (X["Sex"] == "female").to_numpy()
        boy = (X["Title"] == "Master").to_numpy()
        pred = np.zeros(len(X), dtype=int)
        pred[female & (f["WCGAllDied"].to_numpy() == 0)] = 1
        pred[boy & (f["WCGAllSurvived"].to_numpy() == 1)] = 1
        return pred
#renvoie des probabilités « dures » ([1.0, 0.0] ou [0.0, 1.0]) à partir de predict(X), afin de rester compatible 
# avec les outils ou métriques qui appellent cette méthode.
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])
