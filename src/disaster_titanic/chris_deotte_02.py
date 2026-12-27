"""Woman-Child-Group (WCG) et variables classiques, random forest.

Source de l'idée : Chris Deotte, notebooks Kaggle
- « Titanic using Name only [0.81818] » : https://www.kaggle.com/code/cdeotte/titanic-using-name-only-0-81818
- « Titanic WCG+XGBoost [0.84688] » : https://www.kaggle.com/code/cdeotte/titanic-wcg-xgboost-0-84688

Modifications pour ce dépôt : chemins des fichiers, ordre d'héritage des transformateurs, évaluation sur folds.csv.

Code généré par une IA à partir de cette idée, puis adapté : ce n'est pas le code de Chris Deotte.
Licence : MIT, comme le reste du dépôt (voir LICENSE).
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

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
    Branche 2 : Extraction des variables tabulaires classiques (Titres, Famille, Cabine, Tarif).
    """
    def fit(self, X, y=None):
        # Calcul de la fréquence des billets sur le train set pour estimer le tarif par personne
        self.ticket_counts_ = X['Ticket'].value_counts().to_dict()
        return self

    def transform(self, X):
        df = X.copy()
        
        # 1. Extraction et regroupement des titres
        df['Title'] = df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
        rare_titles = ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']
        df['Title'] = df['Title'].replace(rare_titles, 'Rare')
        df['Title'] = df['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
        
        # 2. Taille de la famille et indicateur de voyageur seul
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        
        # 3. Pont de la cabine ('U' pour Unknown si manquant)
        df['Deck'] = df['Cabin'].fillna('U').apply(lambda x: str(x)[0])
        
        # 4. Tarif réel par personne (le tarif Kaggle est souvent le prix total du billet familial)
        ticket_freq = df['Ticket'].map(self.ticket_counts_).fillna(1)
        df['FarePerPerson'] = df['Fare'] / ticket_freq
        
        cols_to_keep = ['Pclass', 'Sex', 'Age', 'Embarked', 'Title', 'FamilySize', 'IsAlone', 'Deck', 'FarePerPerson']
        return df[cols_to_keep]


def build_titanic_pipeline():
    """
    Assemble l'extraction de features, le ColumnTransformer et le modèle final.
    """
    num_features = ['Age', 'FamilySize', 'FarePerPerson']
    cat_features = ['Pclass', 'Sex', 'Embarked', 'Title', 'Deck']
    pass_features = ['IsAlone']

    # Prétraitement standard par type de colonne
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

    # Pipeline complet pour les variables classiques
    standard_branch = Pipeline([
        ('extractor', TitanicFeatureExtractor()),
        ('preprocessor', column_preprocessor)
    ])

    # Fusion en parallèle de la branche WCG et de la branche classique
    all_features = FeatureUnion([
        ('wcg_branch', WomanChildGroupTransformer()),
        ('standard_branch', standard_branch)
    ])

    # Pipeline final avec classifieur
    full_pipeline = Pipeline([
        ('features', all_features),
        ('classifier', RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42))
    ])

    return full_pipeline


# --- Exemple d'exécution ---
if __name__ == "__main__":
    # Données Kaggle (dossier data/ à la racine du dépôt)
    train_df = load_train()
    test_df = load_test()

    X_train = train_df.drop(columns=["Survived"])
    y_train = train_df["Survived"]

    model_pipeline = build_titanic_pipeline()

    # Validation croisée sur les plis du projet (folds.csv, 5 plis x 10 répétitions), comparable aux autres modèles
    result = run_cv(model_pipeline, X_train, y_train, test_df, load_folds(train_df))
    print(f"Précision moyenne (CV 5 x 10) : {result.mean:.4f} (écart-type entre répétitions : {result.std_repetitions:.4f})")

    # Entraînement final et export
    model_pipeline.fit(X_train, y_train)
    predictions = model_pipeline.predict(test_df)

    # Fichier de soumission (dossier submissions/ à la racine du dépôt)
    path = make_submission(test_df["PassengerId"], predictions, "chris_deotte_02.csv")
    print(f"Fichier de soumission généré : {path}")
