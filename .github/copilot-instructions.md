# Copilot instructions for disaster_titanic

Solution Kaggle « Titanic - Machine Learning from Disaster » : un dépôt orienté
notebooks pour l'exploration, appuyé par un petit package d'utilitaires réutilisables.

## Installation et commandes

La gestion des dépendances se fait avec [uv](https://docs.astral.sh/uv/) (`pyproject.toml` +
`uv.lock`). Aucune suite de lint ou de tests n'est configurée pour l'instant.

```bash
uv sync                                        # installe les dépendances runtime + dev dans .venv
uv run jupyter lab                              # travailler dans notebooks/
uv run python -c "..."                          # exécuter un script ponctuel/REPL avec l'environnement du projet
```

Vérifier un notebook de bout en bout sans ouvrir Jupyter :

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output-dir /tmp --output out.ipynb
```

Après avoir modifié un notebook à la main (hors Jupyter), le normaliser pour ajouter
les IDs de cellules manquants et éviter les avertissements nbformat :

```bash
uv run python -c "
import nbformat
nb = nbformat.read('notebooks/<name>.ipynb', as_version=4)
nbformat.validator.normalize(nb)
nbformat.write(nb, 'notebooks/<name>.ipynb')
"
```

Pour ajouter une dépendance, utiliser `uv add <pkg>` (ou `uv add --group dev <pkg>` pour
les outils nécessaires uniquement aux notebooks/au développement, ex. `jupyter`/`ipykernel`)
plutôt que de modifier `pyproject.toml` à la main, afin que `uv.lock` reste synchronisé.

## Architecture

- `data/` — fichiers CSV bruts de Kaggle (`train.csv`, `test.csv`, `gender_submission.csv`).
  À traiter comme des entrées en lecture seule ; ne jamais les écraser.
- `src/disaster_titanic/` — utilitaires réutilisables, installés en mode éditable sous le
  nom de package `disaster-titanic` (importable via `disaster_titanic` depuis n'importe où,
  notebooks compris, une fois `uv sync`/`uv run` exécuté) :
  - `data.py` — `load_train()`, `load_test()`, `load_gender_submission()`.
    Résout `data/` relativement à la racine du dépôt (`REPO_ROOT` = deux parents au-dessus
    de ce fichier), donc fonctionne quel que soit le répertoire courant de l'appelant.
  - `features.py` — fonctions de feature engineering pures et non mutantes
    (`add_title()`, `add_name_parts()`, `add_family_size()`, ...) qui prennent un DataFrame et en
    retournent un nouveau via `.copy()`.
  - `transformers.py` — transformateurs scikit-learn qui utilisent la cible
    (`GroupSurvival` : survie des autres membres d'un groupe nom de famille + classe + ticket).
    À placer en première étape d'un `Pipeline` pour être recalculés à chaque fold.
  - `submission.py` — `make_submission()` écrit un CSV au format Kaggle dans
    `submissions/`.
- `notebooks/` — exploration et expérimentations (ex. `01_eda.ipynb`). Les notebooks
  importent la logique depuis `disaster_titanic.*` au lieu de redéfinir le code de
  chargement/features en ligne ; ne déplacer du code vers `src/` que lorsqu'il est
  réutilisé entre plusieurs notebooks.
- `submissions/` — CSV de prédictions générés (ignorés par git ; `make_submission()`
  y écrit par défaut via `SUBMISSIONS_DIR`).

## Conventions

- Les fonctions de feature engineering ne modifient jamais leur DataFrame d'entrée
  en place — elles font d'abord un `.copy()` puis retournent le résultat, afin que les
  cellules d'un notebook puissent être relancées/réordonnées sans recharger les données brutes.
- Toute feature calculée à partir de la cible (`Survived`) doit être un transformateur scikit-learn
  dans `transformers.py`, utilisé dans un `Pipeline` passé à la validation croisée, et jamais
  calculée sur tout `train.csv` avant le découpage en folds (fuite de données).
- Les nouveaux utilitaires réutilisables vont dans `src/disaster_titanic/`, sans duplication
  entre notebooks ; les notebooks restent centrés sur l'analyse, la visualisation et
  l'appel au package.
