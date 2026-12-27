# Disaster Titanic

**Prédire la survie des passagers du Titanic en prenant des décisions fiables sur un petit jeu de données, où le classement Kaggle ment plus souvent qu'il n'informe.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/deps-uv-DE5FE9)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)
![Modèle](https://img.shields.io/badge/mod%C3%A8le-r%C3%A9gression%20logistique-FFCC00)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2?logo=mlflow&logoColor=white)
![Statut](https://img.shields.io/badge/statut-en%20cours-yellow)
![Licence](https://img.shields.io/badge/licence-MIT-green)

## Contexte

[Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic) est la compétition d'initiation de Kaggle : prédire quels passagers ont survécu, avec l'accuracy comme métrique. Le vrai défi n'est pas le modèle, mais la **décision** : avec 418 passagers en test, un passager pèse 0,24 point et un score de classement est incertain d'environ ± 2 points. La plupart des « améliorations » vues sur le classement sont du bruit.

Le projet traite donc ce challenge comme un problème produit : **comment savoir si un changement apporte vraiment quelque chose avant de le livrer**, et comment garder une trace vérifiable de chaque décision.

## Ce que fait le projet

- **Exploite les groupes de voyageurs.** Les familles partagent souvent le même sort, surtout les femmes et les enfants. Le modèle de référence est une régression logistique de 5 variables : le sexe, la classe, le titre, et deux exceptions à « les femmes survivent, les hommes non » : une femme dont toutes les autres femmes et tous les enfants du groupe sont morts, un garçon dont ils ont tous survécu. Le groupe est la famille ; si personne de la famille n'est connu, ce sont les passagers aux billets consécutifs. Ces exceptions sont calculées sans laisser le modèle voir sa propre réponse (leave-one-out, recalculé dans chaque pli).
- **Évalue chaque idée sur une base stable.** On fait une validation croisée répétée (5 plis × 10 répétitions), avec des plis fixés dans un fichier : tous les modèles et toutes les variantes sont comparés sur les mêmes découpages.
- **Décide avec des tests statistiques plutôt qu'au score affiché.**
  - Une variante n'est gardée que si son gain sur la référence, mesuré répétition par répétition, dépasse nettement son erreur type. Un test de McNemar complète l'analyse.
  - Un écart sur le classement Kaggle n'est interprété que s'il dépasse le bruit de différence entre les deux soumissions.
- **Trace toutes les expériences.** Un run MLflow par modèle ou variante enregistre les scores, les paramètres, les prédictions hors pli et le commit git du code. Un journal de décisions est tenu dans [NOTES.md](NOTES.md).
- **Ouvre l'analyse des erreurs aux outils métier.** Un export CSV au format français contient les prédictions hors pli, toutes les colonnes d'origine et les features construites, pour une exploration dans Power BI.

## Architecture et stack technique

```
CSV Kaggle ──► features.py (features sans cible, calculées sur train + test)
                 │
                 ▼
     Pipeline scikit-learn, réajusté dans chaque pli :
     référence : FallbackWCGGroupSurvival (sort des femmes et enfants de la famille,
       ou à défaut des billets consécutifs, leave-one-out)
       → one-hot (sexe, classe, titre) + deux exceptions → régression logistique
     repères : GroupSurvival → imputation + standardisation + one-hot
       → CatBoost, XGBoost, random forest
                 │
     run_cv sur folds.csv (5 × 10) ──► prédictions hors pli + test
                 │
     compare.py (gain apparié, McNemar, bruit du classement) ──► décision
                 │
     MLflow (SQLite) + NOTES.md ──► soumission Kaggle, export Power BI
```

| Domaine | Outils |
| --- | --- |
| Langage et environnement | Python 3.11, [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`) |
| Modélisation | scikit-learn (Pipeline, ColumnTransformer, régression logistique) ; CatBoost et XGBoost comme repères |
| Statistiques | SciPy (Student, test binomial exact pour McNemar) |
| Suivi d'expériences | MLflow avec backend SQLite, tags git (commit, état non commité, diff) |
| Exploration | Jupyter, pandas, matplotlib, seaborn |

## Installation

```bash
git clone https://github.com/ManDes71/Titanic-Machine-Learning-from-Disaster.git && cd Titanic-Machine-Learning-from-Disaster
uv sync                  # installe les dépendances dans .venv
```

Les données Kaggle ne sont pas versionnées. Téléchargez `train.csv`, `test.csv` et `gender_submission.csv` depuis [la page de la compétition](https://www.kaggle.com/c/titanic/data) et placez-les dans `data/`. Vous pouvez aussi utiliser la [CLI Kaggle](https://github.com/Kaggle/kaggle-api), si elle est installée et configurée :

```bash
kaggle competitions download -c titanic -p data && unzip data/titanic.zip -d data
```

## Utilisation

| Notebook | Rôle |
| --- | --- |
| [`01_eda.ipynb`](notebooks/01_eda.ipynb) | Exploration : survie par classe, sexe et âge, titre, taille de groupe, port, prix du billet |
| [`02_baseline.ipynb`](notebooks/02_baseline.ipynb) | La référence face à quatre modèles repères, test du seuil de décision, soumission Kaggle, export Power BI |
| [`03_variantes.ipynb`](notebooks/03_variantes.ipynb) | Chaque idée de feature testée sur CatBoost (ancienne référence), avec un run MLflow par variante |
| [`04_melange.ipynb`](notebooks/04_melange.ipynb) | Mélange de modèles à poids fixé, jugé contre chacun de ses membres |
| [`05_regression_prix.ipynb`](notebooks/05_regression_prix.ipynb) | Exploration hors compétition : régression du prix par personne, pour comprendre ce qui fixe `Fare` |
| [`06_confirmation_plis.ipynb`](notebooks/06_confirmation_plis.ipynb) | Confirmation d'un gain limite sur un second jeu de plis indépendant |
| [`07_validation_adversariale.ipynb`](notebooks/07_validation_adversariale.ipynb) | Train et test se ressemblent-ils ? Classifieur train contre test et tests colonne par colonne |
| [`08_regle_wcg.ipynb`](notebooks/08_regle_wcg.ipynb) | Règle « femmes et enfants » sans modèle, comparée à CatBoost et soumise |
| [`09_regle_wcg_2.ipynb`](notebooks/09_regle_wcg_2.ipynb) | De la règle à la régression logistique WCG : versions non restreinte puis restreinte, avec soumissions |
| [`11_definitions_groupe.ipynb`](notebooks/11_definitions_groupe.ipynb) | Cinq autres définitions du groupe femmes-enfants, avec un tirage par groupes de passagers |
| [`12_famille_puis_billets.ipynb`](notebooks/12_famille_puis_billets.ipynb) | La famille d'abord, les billets consécutifs à défaut : la référence actuelle |
| [`13_groupe_deotte.ipynb`](notebooks/13_groupe_deotte.ipynb) | La définition du groupe et la règle de Chris Deotte face à la référence : meilleur score Kaggle, moins bonne en validation croisée |
| [`14_billets_stricts.ipynb`](notebooks/14_billets_stricts.ipynb) | Billets consécutifs au même prix et au même port : testés puis écartés |

```bash
uv run jupyter lab                                           # travailler dans notebooks/
uv run jupyter nbconvert --to notebook --execute notebooks/02_baseline.ipynb --output-dir /tmp --output out.ipynb
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db      # consulter les runs sur http://127.0.0.1:5000
```

Une nouvelle idée suit toujours le même circuit :
1. L'écrire comme **une seule modification** d'un modèle existant : de la référence (`make_reference()` dans `modeling.py`), ou de CatBoost dans le dictionnaire `VARIANTS` de `03_variantes.ipynb`.
2. Committer, puis exécuter le notebook : le run MLflow est rattaché au commit.
3. Lire le gain apparié sur `folds.csv`. Un gain juste au-dessus du seuil se confirme sur un second jeu de plis (`06_confirmation_plis.ipynb`), et un tirage par groupes de passagers vérifie qu'il ne tient pas à quelques familles (`12_famille_puis_billets.ipynb`).
4. Avant une soumission, calculer le seuil au-delà duquel l'écart de score Kaggle sera significatif.
5. Noter la décision dans `NOTES.md`.

## Lexique des colonnes

Toutes les colonnes manipulées par le projet, dans l'ordre de l'export Power BI (`exports/donnees_modele.csv`, écrit par la dernière section de `02_baseline.ipynb`). La colonne « Référence » indique si le modèle de référence (régression logistique WCG) l'utilise ; « CatBoost » signale les colonnes qu'utilise l'ancienne référence CatBoost, gardée comme repère.

### Colonnes d'origine (CSV Kaggle)

| Colonne | Signification | Référence |
| --- | --- | --- |
| `PassengerId` | Identifiant du passager : 1 à 891 pour le train, 892 à 1309 pour le test | Non |
| `Survived` | Cible : 1 = a survécu, 0 = décédé. Absente du test | Cible |
| `Pclass` | Classe du billet : 1, 2 ou 3 | Oui |
| `Name` | Nom complet, au format « Nom, Titre. Prénoms (nom de jeune fille) "surnom" » | Via `Surname` et `Title` |
| `Sex` | Sexe : `male` ou `female` | Oui |
| `Age` | Âge en années, fractionnaire pour les bébés ; manquant pour 20 % des passagers, imputé par la médiane dans le pipeline | Non (CatBoost : oui) |
| `SibSp` | Nombre de frères, sœurs et conjoints à bord | Non (CatBoost : oui) |
| `Parch` | Nombre de parents et d'enfants à bord | Non (CatBoost : oui) |
| `Ticket` | Numéro du billet, parfois avec un préfixe (`PC`, `STON/O2.`…) ; un même billet peut couvrir plusieurs passagers, de noms différents | Via les groupes |
| `Fare` | Prix **du billet entier** en livres sterling (et non de la place), converti en décimal depuis les livres, shillings et pence ; 0 pour quelques invités et employés de compagnies maritimes | Non (CatBoost : oui) |
| `Cabin` | Numéro(s) de cabine, par exemple `C85` ou `C23 C25 C27` ; manquant pour 77 % des passagers du train, surtout connu en 1ʳᵉ classe | Non |
| `Embarked` | Port d'embarquement : `S` = Southampton, `C` = Cherbourg, `Q` = Queenstown | Non (CatBoost : oui) |

### Colonnes construites (`features.py`, `transformers.py`, `wcg.py`)

| Colonne | Signification | Référence |
| --- | --- | --- |
| `Jeu` | `train` ou `test` (export seulement) | Non |
| `Surname` | Nom de famille, la partie de `Name` avant la virgule | Clé de groupe |
| `Title` | Titre extrait de `Name` : `Mr`, `Mrs`, `Miss`, `Master` (garçon), ou `Rare` (Dr, Rev, Col, Lady…) ; `Mlle` et `Ms` deviennent `Miss`, `Mme` devient `Mrs` | Oui |
| `FamilySize` | `SibSp` + `Parch` + 1 | Non (CatBoost : oui) |
| `IsAlone` | 1 si `FamilySize` = 1 | Non (CatBoost : oui) |
| `Group` | Identifiant du groupe : nom de famille, classe et billet (`Surname_Pclass_Ticket`) | Clé de groupe |
| `GroupSize` | Nombre de passagers du groupe, comptés sur train + test | Non (retiré le 2026-11-28 : sans effet mesurable) |
| `GroupSurvival` | Taux de survie des **autres** membres du groupe vus à l'entraînement ; le taux global (0,38) si aucun n'est connu. Calculé dans chaque pli, en excluant le passager lui-même | Non (CatBoost : oui) |
| `GroupCount` | Nombre d'autres membres du groupe vus à l'entraînement, c'est-à-dire le nombre de valeurs sur lequel repose `GroupSurvival` | Non (CatBoost : oui) |
| `WCGCount` | Nombre d'autres **femmes et garçons** (`Master`) du groupe vus à l'entraînement ; les hommes adultes ne comptent pas (`wcg.py`). Le groupe est `Group` ou, si personne d'autre n'y est connu, `TicketGroup` ; de même pour les trois colonnes suivantes | Non |
| `WCGSurvival` | Taux de survie de ces autres femmes et garçons ; vide s'il n'y en a aucun | Non |
| `WCGWomanAllDied` | 1 pour une femme dont toutes les autres femmes et tous les garçons connus du groupe sont morts | Oui |
| `WCGBoyAllSurvived` | 1 pour un garçon dont toutes les autres femmes et tous les garçons connus du groupe ont survécu | Oui |

### Colonnes d'analyse (export seulement, testées ou descriptives)

| Colonne | Signification | Référence |
| --- | --- | --- |
| `TicketCount` | Nombre de passagers sur le même billet, train + test | Non |
| `FarePerPerson` | `Fare` / `TicketCount` : le prix ramené par personne (testé puis écarté) | Non |
| `Deck` | Pont, la lettre de la cabine (A en haut, puis B à G ; T = pont des embarcations) ; vide si la cabine est inconnue | Non |
| `CabinNumber` | Numéro de la première cabine | Non |
| `Side` | Côté du navire selon la parité du numéro : impair = tribord, pair = bâbord ; « les deux » pour des cabines de parités différentes | Non |
| `TicketGroup` | Groupe de billets identiques ou **consécutifs** (même préfixe, même classe), plafonné à 11 passagers ; relie des proches de noms différents. `consec_<n>` pour un groupe formé par numéros, sinon le billet lui-même | Clé de groupe, si la famille est inconnue |
| `TicketGroupSize` | Nombre de passagers du `TicketGroup`, à ne pas confondre avec `TicketCount` | Non |

### Prédictions (export seulement)

| Colonne | Signification |
| --- | --- |
| `Proba_survie` | Probabilité de survie. Train : prédiction hors pli (par des modèles qui n'ont pas vu le passager), moyennée sur les 10 répétitions. Test : modèle final, celui de la soumission |
| `Prediction` | 1 si `Proba_survie` ≥ 0,5 |
| `Correcte` | 1 si `Prediction` = `Survived` ; vide pour le test |

## Résultats clés

| Modèle | Validation croisée (5 × 10) | Classement Kaggle |
| --- | --- | --- |
| Soumission triviale : les femmes survivent, les hommes non | 0,787 | 0,76555 |
| CatBoost avec features de groupe (ancienne référence) | 0,840 | 0,78947 puis 0,78229 sans `GroupSize` |
| Règle « femmes et enfants » seule, sans modèle | 0,837 | 0,79425 |
| Régression logistique WCG, exceptions appliquées à tous | 0,839 | 0,76315 |
| Régression logistique WCG : sexe, classe, titre et deux exceptions (référence précédente) | 0,841 | 0,79425 |
| Même modèle, groupe = billets consécutifs seulement | 0,848 | 0,79425 |
| **Même modèle, groupe = famille, ou à défaut billets consécutifs (référence)** | **0,852** | 0,79665 |
| Règle de [Chris Deotte](https://www.kaggle.com/code/cdeotte/titanic-wcg-xgboost-0-84688), réécrite en Python, sans modèle | 0,839 | **0,81339** |

**Presque tout le signal tient au sexe et au sort du groupe femmes-enfants.** Une règle à deux exceptions (une femme meurt si toutes les femmes et tous les enfants de son groupe sont morts, un garçon survit s'ils ont tous survécu) fait 0,837 en validation croisée. Une régression logistique de 5 variables égale CatBoost (+0,05 ± 0,12 point) : à performance égale, elle l'a remplacé comme référence le 2026-11-28.

**Mieux définir le groupe a rapporté plus que changer de modèle.** Beaucoup de femmes de 3ᵉ classe voyageaient sans famille connue, mais avec des proches dont le billet se suit. Utiliser ces billets seulement quand la famille est inconnue fait gagner 1,16 ± 0,10 point sur `folds.csv` et 1,33 ± 0,07 sur un second jeu de plis. En tirant au hasard des groupes entiers de passagers, le gain reste positif (intervalle à 95 % : +0,24 à +2,42). C'est la référence depuis le 2026-12-27. Sur Kaggle, elle ne gagne qu'un passager net : c'est la validation croisée qui a décidé.

**Kaggle et la validation croisée se contredisent sur un point, et ce n'est pas tranché.** La règle de Chris Deotte, d'où vient l'idée des groupes femmes-enfants, perd 1,34 ± 0,13 point en validation croisée face à la référence, mais gagne 1,67 point sur Kaggle, au-delà du seuil de 1,44 calculé avant la soumission. Aucune des deux mesures n'est neutre : la référence a été choisie sur les passagers du train, et sa règle a été mise au point avec des scores Kaggle. La référence est gardée, car changer pour 9 passagers reviendrait à laisser le classement décider.

**Le classement Kaggle a corrigé la validation croisée une fois.** Une première régression logistique WCG appliquait l'exception « tout le groupe a survécu » à tout le monde, hommes adultes compris. En validation croisée, l'erreur passait presque inaperçue (ces hommes survivent à 41 % en 1ʳᵉ classe dans le train), mais sur Kaggle elle a perdu 3,1 points face à la règle, au-delà du bruit calculé avant la soumission. Restreindre les exceptions aux femmes et aux garçons a corrigé le problème.

**Un gain limite sur les mêmes plis n'est pas un gain.** Une régression logistique avec groupes de tickets battait CatBoost de 0,41 ± 0,17 point, juste au-dessus du seuil, après une dizaine de variantes essayées sur les mêmes plis. Sur un second jeu de plis indépendant, le gain tombe à +0,05 ± 0,21 : c'était un effet de sélection.

**Idées écartées**, faute d'effet démontrable ou parce qu'elles dégradaient le modèle :
- le prix par personne et le remplacement des prix nuls ;
- l'indicateur de cabine connue ;
- les billets consécutifs limités au même prix et au même port ;
- la taille du groupe (`GroupSize`) ;
- les titres d'origine (Dr, Rev, Col…) au lieu de leur regroupement ;
- le mélange de modèles ;
- un seuil de décision autre que 0,5.

**Contrôles :**
- La validation adversariale ne distingue pas le train du test (AUC 0,515, contre 0,500 au hasard) : la validation croisée représente bien le test.
- Les écarts entre soumissions sont jugés contre leur bruit de différence : sur 29 passagers différents, il faut plus de 2,6 points d'écart pour conclure.

## Pour aller plus loin

- [NOTES.md](NOTES.md) contient le cadrage de la compétition, le calcul du bruit et le journal complet des expériences : commit, gain apparié, McNemar, score Kaggle et décision.
- [`09_regle_wcg_2.ipynb`](notebooks/09_regle_wcg_2.ipynb) puis [`12_famille_puis_billets.ipynb`](notebooks/12_famille_puis_billets.ipynb) retracent le passage de la règle WCG à la référence actuelle.
- [`03_variantes.ipynb`](notebooks/03_variantes.ipynb) contient les conclusions variante par variante.

## Roadmap et limites connues

**Prochaines étapes :**
- poursuivre la veille des notebooks publics (celui de Chris Deotte est lu et sa règle testée) : ils se téléchargent à la main ou avec la CLI Kaggle ;
- tester les prochaines idées comme modifications de la référence, par exemple l'âge pour distinguer les enfants de sexe masculin sans le titre `Master`.

**Limites :**
- **Les scores en tête du classement ne sont pas comparables.** Ils viennent souvent des listes de passagers publiées ailleurs, qui contiennent les réponses. Ces données externes sont volontairement exclues.
- **Le classement ne départage pas les variantes proches.** La compétition n'a pas de classement privé révélé, et les gains entre variantes (0,3 à 0,5 point) sont plus petits que le bruit du classement (environ ± 2 points).
- **La validation croisée est un peu optimiste.** Les modèles et les variantes ont été choisis sur les mêmes plis, et la définition du groupe de la référence vient de l'analyse des erreurs sur ces mêmes passagers : son gain réel est sans doute inférieur à celui mesuré.
- **Les scores publiés il y a quelques années ne se comparent pas aux scores actuels.** Ceux du projet sont calculés sur les 418 passagers du test (0,79665 = 333 / 418). Ceux du notebook de Chris Deotte tombent sur des multiples de 1/209, sans doute la moitié du test.
- **Les données Kaggle ne sont pas redistribuées dans le dépôt.**

## Licence et auteur

Code sous licence [MIT](LICENSE). Les données Kaggle n'en font pas partie : elles restent soumises aux règles de la compétition.

Manuel Desplanches, de la data science et du MLOps vers le Data Product Management. Blog : [aventuresdata.com](https://aventuresdata.com).
