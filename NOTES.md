# NOTES — Titanic : Machine Learning from Disaster

## Phase 0 — Cadrage

| Point | Constat | Statut |
| --- | --- | --- |
| Métrique | Accuracy (part de passagers bien classés). Implication : tester un seuil de décision autre que 0,5, choisi sans voir le pli évalué. | Testé le 2026-11-28 : pas de gain, 0,5 gardé |
| Format de soumission | `PassengerId,Survived` (0/1), 418 lignes, ids 892 à 1309, identiques à `data/gender_submission.csv`. Pipeline de soumission validé par 6 soumissions. | OK |
| Soumission triviale | `gender_submission.csv` (femmes survivent, hommes meurent) : **0,76555** sur le LB public, le plancher à battre. Le premier modèle (`baseline_catboost`, 0,76076) était en dessous ; la référence actuelle (0,78947) le dépasse de 2,4 points, soit 10 passagers. | OK |
| Type de compétition et LB public | « Getting Started » : permanente, classement glissant sur 2 mois, pas de LB privé révélé, seul le score public compte. Pas de risque de shake-up, mais le sur-ajustement du LB public reste un piège : le CV guide les choix. Les scores proches de 1,0 en tête viennent des labels publiés ailleurs : se comparer à la zone dense du classement. | OK |
| Nature du split | Aléatoire par passager (i.i.d.) : ids consécutifs, distributions train/test proches (classe, sexe, âge, prix). Seul écart notable : port C 19 % train contre 24 % test. Les groupes ne sont **pas** disjoints : 28 % des passagers du test ont un membre de leur groupe (nom + classe + ticket) dans le train, 36 % un membre de leur ticket. | OK, StratifiedKFold adapté ; les features de groupe exploitent ce recouvrement |
| Données externes | La liste complète des passagers (Encyclopedia Titanica, titanic3) donne la survie du test : l'utiliser revient à tricher. | Exclues |
| Dataset d'origine | Titanic n'est pas une Playground Series ; le dataset d'origine (titanic3) contient les labels du test. | Exclu |
| Notebook-only / limites | Pas de contrainte notebook-only. Soumissions manuelles (client Kaggle non configuré). | Limite de soumissions/jour à vérifier |
| Veille | Top discussions et notebooks publics non relus. | À faire |

### Bruit et mode bruit dominant

Le mode « bruit dominant » du skill est actif : les gains entre variantes (0,3 à 0,5 point de CV) sont du même ordre que le bruit.

- Train : 891 passagers, taux de survie 38,4 %. Test : 418 passagers. Taille de la partie publique du LB à confirmer (418 au plus).
- **Bruit d'un score LB** : √(p(1−p)/n) ≈ 2,0 points pour p = 0,79 et n = 418 (`lb_noise`) ; un passager pèse 0,24 point.
- **Bruit d'un écart entre deux soumissions** : ≈ √d / n, où d = passagers prédits différemment (`lb_diff_noise`). Un écart inférieur à 2√d / n est du bruit : pour d = 20, environ 2,1 points.
- **CV de référence** : 5 plis × 10 répétitions sur `folds.csv`. Une variante n'est gardée que si son gain apparié dépasse t × erreur type (t ≈ 2,26 pour 10 répétitions, `compare_paired`) ; McNemar (b / c, répétition 0) vérifie qu'assez de passagers changent de classe. À égalité, la variante la plus simple.

## Journal d'expériences

CV : précision moyenne en 5 plis × 10 répétitions. Gain apparié : différence avec la référence répétition par répétition, ± erreur type ; « * » = significatif. McNemar : b = passagers que seule la référence classe bien, c = ceux que seule la variante classe bien.

Depuis le 2026-11-27, chaque exécution de `02_baseline.ipynb` crée un run MLflow par modèle (expérience `titanic`, tag `experiment` = variante testée), avec le commit du code, ses prédictions hors pli et test. Les lignes antérieures au 2026-11-28 n'ont ni commit ni gain apparié enregistrés (variantes testées par scripts, avant git). Interface : `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

| Run | Date | Commit | Changement testé | CV moyen | Gain apparié ± erreur type | McNemar b / c | LB public | Gardé ? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gender_submission | 2026-11-27 | — | Femmes survivent, hommes meurent (fichier Kaggle) | — | — | — | 0,76555 | Plancher |
| baseline_catboost | 2026-11-25 | — | Prétraitement simple, sans features de groupe | — | — | — | 0,76076 | Non |
| baseline_group v1 | 2026-11-25 | — | + `GroupSurvival` / `GroupCount` (survie du groupe dans les plis) | 0,848 (1 découpage) | — | — | 0,78229 | Remplacé |
| GroupSize seul | 2026-11-26 | — | `GroupSize` (train + test) à la place de `GroupCount` | 0,838 | — | — | 0,77751 | Non |
| `group_size_count_catboost` | 2026-11-26 | `58e4ade` (relancé le 2026-11-28) | `GroupSize` + `GroupCount` | 0,840 | référence | référence | **0,78947** | **Oui (référence)** |
| FarePerPerson | 2026-11-26 | — | Prix par personne en plus de `Fare` | 0,843 | — | — | 0,77751 | Non |
| HasCabin | 2026-11-26 | — | Indicateur cabine connue (brut / propagé par ticket) | 0,837 | — | — | — | Non |
| TicketGroup (logreg) | 2026-11-26 | — | Groupes de tickets consécutifs plafonnés à 11 ; logreg devient le meilleur modèle (CV 0,844) | 0,840 (CatBoost) | — | — | 0,77751 (logreg) | Non |
| `group_size_count_logreg` | 2026-11-28 | `58e4ade` | Régression logistique au lieu de CatBoost, mêmes features | 0,835 | −0,53 ± 0,15 * | 40 / 30 | — | Non |
| `seuil_imbrique_catboost` | 2026-11-28 | `58e4ade` | Seuil de décision choisi sur les autres plis (grille 0,30–0,70) au lieu de 0,5 | 0,840 | −0,07 ± 0,14 | — | — | Non (0,5 gardé) |
