# Disaster Titanic

Solution pour la compétition Kaggle [Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic) : prédire quels passagers ont survécu au naufrage. La métrique est l'accuracy, la part de passagers bien classés.

## Résultats

| Modèle | Validation croisée | LB public Kaggle |
| --- | --- | --- |
| Soumission triviale (femmes survivent, hommes meurent) | — | 0,76555 |
| **CatBoost avec features de groupe (référence)** | **0,840** | **0,78947** |

Le jeu de données est petit : 891 passagers pour l'entraînement, 418 pour le test. Un passager pèse 0,24 point sur le classement, et l'incertitude d'un score y est d'environ ± 2 points. Les décisions se prennent donc en validation croisée répétée, pas sur le classement. Le détail de chaque expérience est dans [NOTES.md](NOTES.md).

## Démarche

- **Survie du groupe.** Les familles et les compagnons de voyage partagent souvent le même sort. Un groupe réunit les passagers de même nom de famille, même classe et même ticket. Pour chaque passager, `GroupSurvival` calcule le taux de survie des *autres* membres de son groupe. Comme cette feature utilise la cible, elle est recalculée dans chaque pli de validation croisée. À l'entraînement, chaque passager est exclu de ses propres statistiques (leave-one-out), pour que le modèle ne lise pas sa propre réponse.
- **Validation croisée répétée.** On fait 5 plis × 10 répétitions. Les plis sont fixés une fois pour toutes dans `folds.csv`, ce qui garantit que tous les modèles et toutes les variantes sont évalués sur les mêmes découpages.
- **Comparaisons appariées.** Une variante n'est gardée que si son gain sur la référence, mesuré répétition par répétition sur les mêmes plis, dépasse nettement son erreur type. Un test de McNemar complète l'analyse. Un écart sur le classement Kaggle n'est interprété que s'il dépasse le bruit de différence entre les deux soumissions.
- **Ce qui a été écarté.** Plusieurs idées n'ont montré aucun gain démontrable, ou une perte, et ont été écartées :
  - le prix par personne ;
  - l'indicateur de cabine connue ;
  - les groupes de tickets consécutifs avec CatBoost ;
  - un seuil de décision autre que 0,5.

## Structure du projet

```
├── data/                  # CSV Kaggle (non versionnés, voir Installation), en lecture seule
├── notebooks/
│   ├── 01_eda.ipynb       # exploration : survie par classe, âge, titre, groupe, port, prix
│   ├── 02_baseline.ipynb  # comparaison de modèles, soumission, export pour Power BI
│   └── 03_variantes.ipynb # variantes de features comparées à la référence
├── src/disaster_titanic/
│   ├── data.py            # chargement des CSV, chemins du dépôt
│   ├── features.py        # features sans cible (titre, famille, taille de groupe, tickets…)
│   ├── transformers.py    # GroupSurvival : survie du groupe sans fuite de la cible
│   ├── modeling.py        # features, prétraitement et pipeline de référence
│   ├── cv.py              # plis fixés, validation croisée qui garde les prédictions hors pli
│   ├── compare.py         # comparaison appariée, McNemar, bruit du classement, seuil
│   ├── tracking.py        # suivi MLflow
│   └── submission.py      # écriture des fichiers de soumission
├── folds.csv              # plis de la validation croisée (versionné, ne pas régénérer)
├── NOTES.md               # cadrage et journal d'expériences
├── submissions/  oof/  exports/  mlflow.db  mlruns/   # sorties générées, non versionnées
```

## Installation

Le projet utilise [uv](https://docs.astral.sh/uv/) avec Python 3.11.

```bash
uv sync                  # installe les dépendances dans .venv
```

Les données Kaggle ne sont pas versionnées. Téléchargez `train.csv`, `test.csv` et `gender_submission.csv` depuis [la page de la compétition](https://www.kaggle.com/c/titanic/data), puis placez-les dans `data/`. Vous pouvez aussi utiliser la CLI Kaggle :

```bash
kaggle competitions download -c titanic -p data && unzip data/titanic.zip -d data
```

## Utilisation

```bash
uv run jupyter lab       # travailler dans notebooks/
```

Les notebooks s'exécutent aussi sans interface :

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/02_baseline.ipynb --output-dir /tmp --output out.ipynb
```

`02_baseline.ipynb` produit plusieurs fichiers :
- la soumission, dans `submissions/` ;
- les prédictions hors pli et sur le test, dans `oof/` ;
- un export au format français pour Power BI, dans `exports/donnees_modele.csv`.

### Suivi des expériences

Chaque modèle et chaque variante évalués créent un run MLflow. Un run enregistre :
- les scores ;
- les paramètres et les features ;
- les prédictions ;
- le commit du code, avec le diff s'il y avait des modifications non commitées.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # puis http://127.0.0.1:5000
```

Pour tester une nouvelle idée :

1. Ajoutez-la au dictionnaire `VARIANTS` de `03_variantes.ipynb`.
2. Committez avant de lancer le notebook.
3. Lisez le gain apparié et le résultat de McNemar dans le tableau de comparaison.
4. Ajoutez une ligne au journal de `NOTES.md`.
5. Après une soumission, rattachez le score Kaggle au run avec `log_lb_score(run_id, score)`.
