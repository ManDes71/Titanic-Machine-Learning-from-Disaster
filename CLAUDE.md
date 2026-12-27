# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Solution pour la compétition Kaggle « Titanic - Machine Learning from Disaster ». Le dépôt est orienté notebooks (`notebooks/`), appuyé par un petit package d'utilitaires réutilisables (`src/disaster_titanic/`). La documentation et les notebooks sont rédigés en français.

## Commandes

Dépendances gérées avec [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`, Python 3.11). Aucun lint ni aucune suite de tests n'est configuré.

```bash
uv sync                      # installe runtime + groupe dev (jupyter, ipykernel) dans .venv
uv run jupyter lab           # travailler dans notebooks/
uv run python -c "from disaster_titanic.data import load_train; print(load_train().head())"
uv add <pkg>                 # ajouter une dépendance (uv add --group dev <pkg> pour l'outillage notebook)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # consulter les runs (depuis la racine)
```

Ne pas modifier `pyproject.toml` à la main pour les dépendances : passer par `uv add` pour garder `uv.lock` synchronisé.

Vérifier un notebook de bout en bout sans ouvrir Jupyter (c'est le moyen de « tester » un changement) :

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/02_baseline.ipynb --output-dir /tmp --output out.ipynb
```

Après avoir édité un `.ipynb` hors de Jupyter, le normaliser pour ajouter les IDs de cellules manquants :

```bash
uv run python -c "
import nbformat
nb = nbformat.read('notebooks/<name>.ipynb', as_version=4)
nbformat.validator.normalize(nb)
nbformat.write(nb, 'notebooks/<name>.ipynb')
"
```

## Architecture

Le package `disaster_titanic` est installé en mode éditable, donc importable depuis les notebooks sans manipuler `sys.path`.

- `cv.py` fixe les plis : `load_folds` lit `folds.csv` à la racine (numéro de pli de chaque passager pour chacune des 10 répétitions ; généré une fois avec `RepeatedStratifiedKFold(5, 10, 42)` s'il manque, à versionner, ne pas le régénérer sans raison). `run_cv(pipeline, X, y, X_test, folds)` évalue sur ces plis et renvoie un `CVResult` : `scores` (précision par pli, tableau 10 × 5), `oof` (probabilités hors pli, 891 × 10), `test` (moyenne des 50 modèles de pli), `duration`, et les propriétés `per_repeat`, `mean`, `std_repetitions`. Tout nouveau modèle ou variante doit passer par `run_cv` pour que les prédictions hors pli soient comparables et mélangeables. Pas d'early stopping sur le pli de validation (CV optimiste).
- `compare.py` juge les écarts (procédure du skill kaggle-challenge-procedure, mode bruit dominant) : `compare_paired(a, b)` (gain apparié de B sur A par répétition, erreur type, quantile de Student ; c'est lui qui décide), `mcnemar_oof` (b / c sur une répétition, complément), `lb_noise` / `lb_diff_noise` (bruit du LB), `nested_threshold_scores` (seuil choisi sur les autres plis ; testé, 0,5 gardé). Ne jamais juger un gain à l'écart-type entre plis.
- `tracking.py` gère le suivi MLflow : base `mlflow.db` (SQLite) et artefacts `mlruns/` à la racine, expérience `titanic`. `02_baseline.ipynb` appelle `setup_tracking()`, crée un run par modèle avec `log_cv_run(run_name, cv_result, ...)` (scores de la CV répétée, durée, paramètres, features, tag `experiment` à changer pour chaque variante testée, prédictions hors pli et test jointes au run et copiées dans `oof/<run>_oof.npy` / `oof/<run>_test.npy`, état git via `log_git_state` : commit, `git_dirty` calculé avec `git status --porcelain`, diff et fichiers non suivis en artefacts ; committer avant de lancer une expérience pour qu'elle soit reproductible), attache la soumission au run du meilleur modèle (`log_submission`). Le score Kaggle s'ajoute après coup avec `log_lb_score(run_id, score)`. Chaque expérience a aussi sa ligne dans le journal de `NOTES.md` (colonnes du skill : commit, gain apparié ± erreur type, McNemar b / c, LB public).

- `data.py` résout `data/` depuis `REPO_ROOT` (deux parents au-dessus du fichier). Les chargeurs fonctionnent donc quel que soit le répertoire courant. `submission.py` réutilise `REPO_ROOT` pour écrire dans `submissions/`.
- `features.py` contient des transformations sans cible, appliquées sur train et test avant le découpage (`add_name_parts` appelle `add_title` et produit `Surname`, requis par `GroupSurvival`). `add_group_size` et `add_fare_per_person` prennent train et test ensemble pour compter la taille réelle de chaque groupe ou ticket (`Fare` est le prix du ticket entier, partagé par ses passagers). Le groupe est défini une seule fois par `GROUP_COLUMNS`, que `transformers.py` importe. `add_ticket_group` forme un second type de groupe : tickets identiques ou consécutifs (même préfixe normalisé, même classe), plafonné à 11 passagers.
- `transformers.py` contient les features qui dépendent de la cible, sous forme de transformateurs scikit-learn. `GroupSurvival` calcule la survie des autres membres du groupe `Surname` + `Pclass` + `Ticket`. Son `fit_transform` exclut chaque ligne de ses propres statistiques (leave-one-out), alors que `transform` utilise les statistiques complètes apprises au `fit`. Ses paramètres `columns` et `prefix` permettent d'enchaîner plusieurs instances sur des groupes différents (`TicketGroup*` a été testé ainsi puis écarté du baseline).
- `wcg.py` (écrit par l'utilisateur) : `WCGGroupSurvival` (survie des autres femmes et garçons du groupe, leave-one-out ; colonnes `WCGCount`, `WCGSurvival`, `WCGAllDied`, `WCGAllSurvived` et les versions restreintes `WCGWomanAllDied` / `WCGBoyAllSurvived`) et `WCGRule` (la règle femmes-enfants seule, comme classifieur). `FallbackWCGGroupSurvival` (utilisé par la référence) prend le groupe familial, et les billets consécutifs (`TicketGroup`, à créer avec `add_ticket_group`) seulement si aucun autre membre de la famille n'est connu. Les drapeaux non restreints s'appliquent aussi aux hommes adultes : ne pas les donner à un modèle additif (logreg WCG : 0,76315 sur Kaggle).
- `notebooks/02_baseline.ipynb` montre le flux complet : features de `features.py` → la référence (`make_reference()`) et quatre modèles en repère (`Pipeline([GroupSurvival, ColumnTransformer, classifieur])` : logreg, random forest, XGBoost, CatBoost) avec `run_cv` sur les plis de `folds.csv` (5 plis × 10 répétitions ; un seul découpage est trop bruité pour comparer des variantes) → comparaison appariée avec la référence (`compare_paired`, McNemar) → runs MLflow → test du seuil de décision → réentraînement de la référence sur tout le train → `make_submission()` → export Power BI. Les colonnes d'entrée doivent inclure les clés de groupe (`Surname`, `Ticket`), mais pas les colonnes `*Survival` et `*Count` que `GroupSurvival` crée (liste `CREATED_IN_PIPELINE`, et `input_columns()` pour construire la sélection).
- `modeling.py` définit la référence `make_reference()` (groupe « famille puis billets » depuis le 2026-12-27 ; `make_reference(WCGGroupSurvival())` redonne l'ancienne, famille seule) : régression logistique sur `REFERENCE_FEATURES` (`Sex`, `Pclass`, `Title` en one-hot, `WCGWomanAllDied`, `WCGBoyAllSurvived`), entrée `REFERENCE_INPUT` (sexe, titre, clés de groupe dont `TicketGroup`). Il garde aussi la base CatBoost des variantes : `NUMERIC`, `CATEGORICAL`, `CREATED_IN_PIPELINE`, `GROUP_INPUT`, `RANDOM_STATE`, `N_SPLITS`/`N_REPEATS`, `make_preprocessor`, `make_catboost`, `make_pipeline(clf, numeric, categorical, group_steps)` (`group_steps=[]` pour un modèle sans `GroupSurvival`). Pour la variante groupes de tickets : `TICKET_NUMERIC`, `ticket_group_steps()`, `ticket_input_columns()`, `make_ticket_logreg()`.
- `notebooks/03_variantes.ipynb` rejoue chaque variante de features de CatBoost (une seule modification par rapport à la base CatBoost, ancienne référence) sur les plis de `folds.csv`, la compare à la référence en gain apparié et McNemar, et crée un run MLflow `variante_<nom>` par variante. Une nouvelle idée de feature s'ajoute à son dictionnaire `VARIANTS`, puis au journal de `NOTES.md`.
- `notebooks/04_melange.ipynb` teste les mélanges de modèles : il réévalue les membres avec `run_cv`, moyenne leurs probabilités hors pli avec un poids fixé à l'avance (`blend`), juge le mélange en gain apparié contre chaque membre et crée un run MLflow `melange_<nom>`.
- `notebooks/06_confirmation_plis.ipynb` confirme un gain limite sur un second jeu de plis indépendant (`make_folds` avec une autre graine, en mémoire, sans toucher `folds.csv`), avec une règle de décision écrite avant l'exécution. Un gain juste au-dessus du seuil après plusieurs variantes jugées sur les mêmes plis doit passer par là avant d'être adopté.
- `notebooks/09_regle_wcg_2.ipynb` : règle WCG, logreg WCG puis logreg WCG restreinte (référence du 2026-11-28 au 2026-12-27), avec soumissions ; `log_once` évite de dupliquer les runs quand on relance. `08_regle_wcg.ipynb` : première version de la règle (soumise, 0,79425).
- `notebooks/11_definitions_groupe.ipynb` : cinq définitions du groupe WCG. `notebooks/12_famille_puis_billets.ipynb` : la famille, ou à défaut les billets consécutifs, devenue la référence (CV 0,852, Kaggle 0,79665). Les deux ajoutent un bootstrap par groupes de passagers, car un second jeu de plis ne mesure pas l'incertitude due aux passagers : à reprendre avant d'adopter une variante.
- `notebooks/07_validation_adversariale.ipynb` vérifie que train et test se ressemblent (AUC 0,515, repère au hasard 0,500 : pas de dérive). `05_regression_prix.ipynb` est une exploration hors compétition (prix par personne).

## Conventions

- `data/` est en lecture seule : ne jamais écraser les CSV Kaggle.
- Les fonctions de `features.py` ne mutent jamais leur entrée. Elles font un `.copy()` et retournent un nouveau DataFrame, pour que les cellules restent relançables dans n'importe quel ordre.
- Toute feature calculée à partir de `Survived` doit être un transformateur dans `transformers.py`, placé en tête d'un `Pipeline` passé à la validation croisée. Ne jamais la calculer sur tout `train.csv` avant le découpage en plis (fuite de données).
- Le prétraitement (imputation, standardisation, one-hot) reste dans le pipeline pour être ajusté à chaque pli.
- Les notebooks importent depuis `disaster_titanic.*` au lieu de redéfinir le code. Ne promouvoir du code vers `src/` que lorsqu'il est réutilisé par plusieurs notebooks.
- Fixer les graines avec `RANDOM_STATE = 42`.
- `submissions/*.csv` et `exports/` (données du modèle exportées par la dernière section de `02_baseline.ipynb`, CSV au format français pour Power BI), `mlflow.db`, `mlruns/` et `oof/` sont ignorés par git (`folds.csv`, lui, est versionné). Les dossiers `catboost_info/` sont des artefacts d'entraînement générés par CatBoost.
