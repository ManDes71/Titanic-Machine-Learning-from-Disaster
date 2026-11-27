# NOTES — Titanic : Machine Learning from Disaster

## Phase 0 — Cadrage

| Point | Constat | Statut |
| --- | --- | --- |
| Métrique | Accuracy (part de passagers bien classés). Implication : optimiser le seuil de décision sur les OOF au lieu de 0,5 fixe. | Seuil non optimisé (0,5) |
| Format de soumission | `PassengerId,Survived` (0/1), 418 lignes, ids 892 à 1309, identiques à `data/gender_submission.csv`. Pipeline de soumission validé par 6 soumissions. | OK |
| Soumission triviale | `gender_submission.csv` (femmes survivent, hommes meurent) : **0,76555** sur le LB public, le plancher à battre. Le premier modèle (`baseline_catboost`, 0,76076) était en dessous ; la référence actuelle (0,78947) le dépasse de 2,4 points, soit 10 passagers. | OK |
| Type de compétition et LB public | « Getting Started » : permanente, classement glissant sur 2 mois, pas de LB privé révélé, seul le score public compte. Pas de risque de shake-up, mais le sur-ajustement du LB public reste un piège : le CV guide les choix. Les scores proches de 1,0 en tête viennent des labels publiés ailleurs : se comparer à la zone dense du classement. | OK |
| Nature du split | Aléatoire par passager (i.i.d.) : ids consécutifs, distributions train/test proches (classe, sexe, âge, prix). Seul écart notable : port C 19 % train contre 24 % test. Les groupes ne sont **pas** disjoints : 28 % des passagers du test ont un membre de leur groupe (nom + classe + ticket) dans le train, 36 % un membre de leur ticket. | OK, StratifiedKFold adapté ; les features de groupe exploitent ce recouvrement |
| Données externes | La liste complète des passagers (Encyclopedia Titanica, titanic3) donne la survie du test : l'utiliser revient à tricher. | Exclues |
| Dataset d'origine | Titanic n'est pas une Playground Series ; le dataset d'origine (titanic3) contient les labels du test. | Exclu |
| Notebook-only / limites | Pas de contrainte notebook-only. Soumissions manuelles (client Kaggle non configuré). | Limite de soumissions/jour à vérifier |
| Veille | Top discussions et notebooks publics non relus. | À faire |

### Taille des effets à garder en tête

- Train : 891 passagers, taux de survie 38,4 %. Test : 418 passagers.
- Sur le LB, 1 passager = 0,24 point ; l'incertitude d'un score est d'environ ± 2 points. Un écart LB de moins de 2 points sans gain CV est du bruit.
- Le CV de référence est la validation croisée répétée 5 plis × 10 de `02_baseline.ipynb` (juger les écarts sur `std_repetitions`).

## Journal d'expériences

CV : précision moyenne de CatBoost en 5 plis × 10 répétitions (std entre répétitions), sauf mention contraire.

Depuis le 2026-11-27, chaque exécution de `02_baseline.ipynb` crée un run MLflow par modèle (expérience `titanic`, tag `experiment` = variante testée). Les lignes antérieures n'ont pas de run, sauf la référence. Les plis sont fixés dans `folds.csv` (mêmes découpages que la CV utilisée depuis le 2026-11-26) et chaque run garde ses prédictions hors pli et test (`oof/`). Interface : `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

| Exp | Date | Changement testé | CV moyen | CV std | LB public | Gardé ? |
| --- | --- | --- | --- | --- | --- | --- |
| gender_submission | 2026-11-27 | Femmes survivent, hommes meurent (fichier Kaggle) | — | — | 0,76555 | Plancher |
| baseline_catboost | 2026-11-25 | Prétraitement simple, sans features de groupe | — | — | 0,76076 | Non |
| baseline_group v1 | 2026-11-25 | + `GroupSurvival` / `GroupCount` (survie du groupe dans les plis) | 0,848 (1 découpage) | 0,017 (plis) | 0,78229 | Remplacé |
| GroupSize seul | 2026-11-26 | `GroupSize` (train + test) à la place de `GroupCount` | 0,838 | 0,003 | 0,77751 | Non |
| GroupSize + GroupCount | 2026-11-26 | Les deux colonnes (run MLflow `group_size_count_catboost`) | 0,840 | 0,006 | **0,78947** | **Oui (référence)** |
| FarePerPerson | 2026-11-26 | Prix par personne en plus de `Fare` | 0,843 | 0,006 | 0,77751 | Non |
| HasCabin | 2026-11-26 | Indicateur cabine connue (brut / propagé par ticket) | 0,837 | 0,004 | — | Non |
| TicketGroup (logreg) | 2026-11-26 | Groupes de tickets consécutifs plafonnés à 11 ; logreg devient le meilleur modèle (CV 0,844) | 0,840 (CatBoost) | 0,006 | 0,77751 (logreg) | Non |
