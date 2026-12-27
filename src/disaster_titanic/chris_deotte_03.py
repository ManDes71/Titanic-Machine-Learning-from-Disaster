"""Woman-Child-Group (WCG) et variables classiques, XGBoost avec recherche sur grille.

Source de l'idée : Chris Deotte, notebooks Kaggle
- « Titanic using Name only [0.81818] » : https://www.kaggle.com/code/cdeotte/titanic-using-name-only-0-81818
- « Titanic WCG+XGBoost [0.84688] » : https://www.kaggle.com/code/cdeotte/titanic-wcg-xgboost-0-84688

Modifications pour ce dépôt : chemins des fichiers, ordre d'héritage des transformateurs, évaluation sur folds.csv.
  Les listes `n_estimators` et `max_depth` de la grille étaient vides dans le script généré : leurs valeurs ont été
  choisies ici.

Code généré par une IA à partir de cette idée, puis adapté : ce n'est pas le code de Chris Deotte.
Licence : MIT, comme le reste du dépôt (voir LICENSE).
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from disaster_titanic.cv import load_folds, run_cv
from disaster_titanic.data import load_test, load_train
from disaster_titanic.submission import make_submission


class WomanChildGroupTransformer(TransformerMixin, BaseEstimator):
    """
    Branche 1 : Logique Woman-Child-Group (WCG) de Chris Deotte.
    """
    def __init__(self, default_survival=0.5):
        self.default_survival = default_survival

    def _extract_group_id(self, df):
        df = df.copy()
        df['Surname'] = df['Name'].apply(lambda x: x.split(',')[0].strip())
        df['Title'] = df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
        df['IsWomanOrBoy'] = (df['Sex'] == 'female') | (df['Title'] == 'Master')
        
        ticket_prefix = df['Ticket'].apply(lambda x: str(x)[:-1] if len(str(x)) > 1 else str(x))
        fare_str = df['Fare'].fillna(-1).round(2).astype(str)
        
        df['GroupId'] = df['Surname'] + '_' + ticket_prefix + '_' + fare_str
        df.loc[~df['IsWomanOrBoy'], 'GroupId'] = 'noGroup'
        return df

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("La cible 'y' est requise pour calculer la survie des groupes.")
            
        df = self._extract_group_id(X)
        df['Survived'] = y.values if isinstance(y, pd.Series) else y
        
        group_stats = df[df['GroupId'] != 'noGroup'].groupby('GroupId')['Survived'].agg(['count', 'mean'])
        valid_groups = group_stats[group_stats['count'] >= 2]
        self.group_survival_map_ = valid_groups['mean'].to_dict()
        return self

    def transform(self, X):
        df = self._extract_group_id(X)
        df['GroupSurvival'] = df['GroupId'].map(self.group_survival_map_).fillna(self.default_survival)
        df['InWCG'] = df['GroupId'].isin(self.group_survival_map_).astype(int)
        return df[['InWCG', 'GroupSurvival']]


class TitanicFeatureExtractor(TransformerMixin, BaseEstimator):
    """
    Branche 2 : Extraction des variables tabulaires classiques.
    """
    def fit(self, X, y=None):
        self.ticket_counts_ = X['Ticket'].value_counts().to_dict()
        return self

    def transform(self, X):
        df = X.copy()
        
        df['Title'] = df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
        rare_titles = ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
        df['Title'] = df['Title'].replace(rare_titles, 'Rare')
        df['Title'] = df['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
        
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        df['Deck'] = df['Cabin'].fillna('U').apply(lambda x: str(x)[0])
        
        ticket_freq = df['Ticket'].map(self.ticket_counts_).fillna(1)
        df['FarePerPerson'] = df['Fare'] / ticket_freq
        
        cols_to_keep = ['Pclass', 'Sex', 'Age', 'Embarked', 'Title', 'FamilySize', 'IsAlone', 'Deck', 'FarePerPerson']
        return df[cols_to_keep]


def build_xgboost_pipeline():
    """
    Assemble le pipeline complet avec XGBoost comme estimateur final.
    """
    num_features = ['Age', 'FamilySize', 'FarePerPerson']
    cat_features = ['Pclass', 'Sex', 'Embarked', 'Title', 'Deck']
    pass_features = ['IsAlone']

    column_preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), num_features),
            
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), cat_features),
            
            ('pass', 'passthrough', pass_features)
        ]
    )

    standard_branch = Pipeline([
        ('extractor', TitanicFeatureExtractor()),
        ('preprocessor', column_preprocessor)
    ])

    all_features = FeatureUnion([
        ('wcg_branch', WomanChildGroupTransformer()),
        ('standard_branch', standard_branch)
    ])

    full_pipeline = Pipeline([
        ('features', all_features),
        ('classifier', XGBClassifier(
            eval_metric='logloss',
            random_state=42,
            n_jobs=1  # Laisse le parallélisme à GridSearchCV
        ))
    ])

    return full_pipeline


# --- Entraînement et optimisation via GridSearchCV ---
if __name__ == "__main__":
    # Données Kaggle (dossier data/ à la racine du dépôt)
    train_df = load_train()
    test_df = load_test()

    X_train = train_df.drop(columns=["Survived"])
    y_train = train_df["Survived"]

    pipeline = build_xgboost_pipeline()

    # Grille d'hyperparamètres adaptée aux petits datasets comme Titanic (891 lignes)
    # On privilégie une faible profondeur et de la régularisation pour éviter le surapprentissage
    param_grid = {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__max_depth': [2, 3, 4],
        'classifier__learning_rate': [0.03, 0.05, 0.1],
        'classifier__subsample': [0.8, 1.0],
        'classifier__colsample_bytree': [0.8, 1.0],
        'classifier__reg_lambda': [1.0, 5.0]
    }

    # Validation croisée stratifiée pour conserver la même proportion de survivants par pli
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv_strategy,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    print("Recherche des meilleurs hyperparamètres XGBoost en cours...")
    grid_search.fit(X_train, y_train)

    # Score optimiste : c'est le meilleur de toute la grille, sur les plis qui ont servi à le choisir
    print(f"\nMeilleure précision de la grille (optimiste) : {grid_search.best_score_:.4f}")
    print("Meilleurs paramètres :", grid_search.best_params_)

    # Prédiction automatique avec le meilleur modèle ré-entraîné sur tout X_train
    best_model = grid_search.best_estimator_

    # Score comparable aux autres modèles du projet (folds.csv, 5 plis x 10 répétitions)
    result = run_cv(best_model, X_train, y_train, test_df, load_folds(train_df))
    print(f"Précision moyenne (CV 5 x 10) : {result.mean:.4f} (écart-type entre répétitions : {result.std_repetitions:.4f})")

    predictions = best_model.predict(test_df)

    # Fichier de soumission (dossier submissions/ à la racine du dépôt)
    path = make_submission(test_df["PassengerId"], predictions, "chris_deotte_03.csv")
    print(f"Fichier de soumission généré : {path}")
