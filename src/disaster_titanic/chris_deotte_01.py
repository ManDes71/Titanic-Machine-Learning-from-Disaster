"""Woman-Child-Group (WCG) et random forest.

Source de l'idée : Chris Deotte, notebooks Kaggle
- « Titanic using Name only [0.81818] » : https://www.kaggle.com/code/cdeotte/titanic-using-name-only-0-81818
- « Titanic WCG+XGBoost [0.84688] » : https://www.kaggle.com/code/cdeotte/titanic-wcg-xgboost-0-84688

Modifications pour ce dépôt : chemins des fichiers, ordre d'héritage des transformateurs.

Code généré par une IA à partir de cette idée, puis adapté : ce n'est pas le code de Chris Deotte.
Licence : MIT, comme le reste du dépôt (voir LICENSE).
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from disaster_titanic.data import load_test, load_train
from disaster_titanic.submission import make_submission


class WomanChildGroupTransformer(TransformerMixin, BaseEstimator):
    """
    Implémentation Scikit-Learn de l'ingénierie de caractéristiques 
    Woman-Child-Group (WCG) popularisée par Chris Deotte sur Kaggle.
    """
    def __init__(self, default_survival=0.5):
        self.default_survival = default_survival

    def _extract_group_id(self, df):
        df = df.copy()
        # 1. Extraction du nom de famille
        df['Surname'] = df['Name'].apply(lambda x: x.split(',')[0].strip())
        
        # 2. Extraction du titre pour repérer les garçons ('Master')
        df['Title'] = df['Name'].apply(lambda x: x.split(',')[1].split('.')[0].strip())
        
        # 3. Identification des femmes et des jeunes garçons (Master)
        df['IsWomanOrBoy'] = (df['Sex'] == 'female') | (df['Title'] == 'Master')
        
        # 4. Création d'un identifiant de groupe (Nom + N° de billet sans le dernier chiffre + Tarif)
        ticket_prefix = df['Ticket'].apply(lambda x: str(x)[:-1] if len(str(x)) > 1 else str(x))
        fare_str = df['Fare'].fillna(-1).round(2).astype(str)
        
        df['GroupId'] = df['Surname'] + '_' + ticket_prefix + '_' + fare_str
        
        # Les hommes adultes sont exclus des groupes familiaux (marqués 'noGroup')
        df.loc[~df['IsWomanOrBoy'], 'GroupId'] = 'noGroup'
        return df

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("La cible 'y' (Survived) est requise pour calculer la survie des groupes.")
            
        df = self._extract_group_id(X)
        df['Survived'] = y.values if isinstance(y, pd.Series) else y
        
        # Calcul de la taille et du taux de survie par groupe sur le train set uniquement
        group_stats = df[df['GroupId'] != 'noGroup'].groupby('GroupId')['Survived'].agg(['count', 'mean'])
        
        # On ne conserve que les groupes d'au moins 2 personnes (femmes/enfants)
        valid_groups = group_stats[group_stats['count'] >= 2]
        self.group_survival_map_ = valid_groups['mean'].to_dict()
        
        return self

    def transform(self, X):
        df = self._extract_group_id(X)
        
        # Application des taux de survie connus ; 0.5 (neutre) si inconnu ou homme seul
        df['GroupSurvival'] = df['GroupId'].map(self.group_survival_map_).fillna(self.default_survival)
        
        # Indicateur binaire : le passager appartient-il à un WCG connu ?
        df['InWCG'] = df['GroupId'].isin(self.group_survival_map_).astype(int)
        
        # Encodage simple du sexe en complément
        df['IsFemale'] = (df['Sex'] == 'female').astype(int)
        
        # Retourne uniquement les caractéristiques numériques prêtes pour le modèle
        return df[['IsFemale', 'InWCG', 'GroupSurvival']]


# --- Exemple d'utilisation dans un Pipeline Scikit-Learn ---
if __name__ == "__main__":
    # Chargement des données Kaggle (dossier data/ à la racine du dépôt)
    train_df = load_train()
    test_df = load_test()

    X_train = train_df.drop(columns=["Survived"])
    y_train = train_df["Survived"]

    # Construction du pipeline complet
    pipeline = Pipeline([
        ("wcg_features", WomanChildGroupTransformer()),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42))
    ])

    # Entraînement et prédiction
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(test_df)

    # Création du fichier de soumission (dossier submissions/ à la racine du dépôt)
    path = make_submission(test_df["PassengerId"], predictions, "chris_deotte_01.csv")
    print(f"Fichier de soumission généré : {path}")
