# Disaster Titanic

Solution pour la compétition Kaggle [Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic).

## Structure du projet

- `data/` — fichiers CSV bruts de Kaggle (`train.csv`, `test.csv`, `gender_submission.csv`). En lecture seule, jamais écrasés par le code.
- `notebooks/` — exploration et expérimentations. Les notebooks importent la logique réutilisable depuis `src/disaster_titanic/` plutôt que de la redéfinir.
- `src/disaster_titanic/` — fonctions utilitaires réutilisables (chargement des données, feature engineering, écriture des soumissions) partagées entre les notebooks.
- `submissions/` — fichiers CSV de soumission Kaggle générés (ignorés par git ; le répertoire est conservé via `.gitkeep`).

## Installation

Ce projet utilise [uv](https://docs.astral.sh/uv/) pour la gestion des dépendances.

```bash
uv sync                 # installe les dépendances runtime + dev dans .venv
uv run jupyter lab       # lance Jupyter pour travailler dans notebooks/
```

Exécuter un notebook sans interface (utile pour la CI ou une vérification rapide) :

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output-dir /tmp --output out.ipynb
```

Exécuter un script ponctuel ou un REPL avec l'environnement du projet :

```bash
uv run python -c "from disaster_titanic.data import load_train; print(load_train().head())"
```
