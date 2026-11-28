# NOTES — Titanic : Machine Learning from Disaster

## Phase 0 — Cadrage

| Point | Constat | Statut |
| --- | --- | --- |
| Métrique | Accuracy (part de passagers bien classés). Implication : tester un seuil de décision autre que 0,5, choisi sans voir le pli évalué. | Testé le 2026-11-28 : pas de gain, 0,5 gardé |
| Format de soumission | `PassengerId,Survived` (0/1), 418 lignes, ids 892 à 1309, identiques à `data/gender_submission.csv`. Pipeline de soumission validé par 6 soumissions. | OK |
| Soumission triviale | `gender_submission.csv` (femmes survivent, hommes meurent) : **0,76555** sur le LB public, le plancher à battre. Le premier modèle (`baseline_catboost`, 0,76076) était en dessous ; la référence actuelle (0,78947) le dépasse de 2,4 points, soit 10 passagers. | OK |
| Type de compétition et LB public | « Getting Started » : permanente, classement glissant sur 2 mois, pas de LB privé révélé, seul le score public compte. Pas de risque de shake-up, mais le sur-ajustement du LB public reste un piège : le CV guide les choix. Les scores proches de 1,0 en tête viennent des labels publiés ailleurs : se comparer à la zone dense du classement. | OK |
| Nature du split | Aléatoire par passager (i.i.d.) : ids consécutifs, distributions train/test proches (classe, sexe, âge, prix). Seul écart notable : port C 19 % train contre 24 % test. Les groupes ne sont **pas** disjoints : 28 % des passagers du test ont un membre de leur groupe (nom + classe + ticket) dans le train, 36 % un membre de leur ticket. | OK, StratifiedKFold adapté ; les features de groupe exploitent ce recouvrement. Validation adversariale (2026-11-28, `07_validation_adversariale.ipynb`) : AUC 0,515 ± 0,023 contre 0,500 au hasard, aucune colonne en dérive (Embarked la plus proche, p = 0,016 > 0,003) |
| Données externes | La liste complète des passagers (Encyclopedia Titanica, titanic3) donne la survie du test : l'utiliser revient à tricher. | Exclues |
| Dataset d'origine | Titanic n'est pas une Playground Series ; le dataset d'origine (titanic3) contient les labels du test. | Exclu |
| Notebook-only / limites | Pas de contrainte notebook-only. Soumissions manuelles (client Kaggle non configuré). | Limite de soumissions/jour à vérifier |
| Veille | Notebooks Kaggle illisibles sans compte (rendu JavaScript) : seuls les titres sont vérifiés (Chris Deotte « Titanic using Name only » 0,81818 et « WCG+XGBoost » 0,84688 ; Gunes Evitan, Erik Bruin). Idée reprise de mémoire : groupes femmes-enfants (WCG), testée le 2026-11-28. | Partielle : configurer le client Kaggle (`kaggle kernels pull`) pour lire les notebooks |

### Bruit et mode bruit dominant

Le mode « bruit dominant » du skill est actif : les gains entre variantes (0,3 à 0,5 point de CV) sont du même ordre que le bruit.

- Train : 891 passagers, taux de survie 38,4 %. Test : 418 passagers. Taille de la partie publique du LB à confirmer (418 au plus).
- **Bruit d'un score LB** : √(p(1−p)/n) ≈ 2,0 points pour p = 0,79 et n = 418 (`lb_noise`) ; un passager pèse 0,24 point.
- **Bruit d'un écart entre deux soumissions** : ≈ √d / n, où d = passagers prédits différemment (`lb_diff_noise`). Un écart inférieur à 2√d / n est du bruit : pour d = 20, environ 2,1 points.
- **CV de référence** : 5 plis × 10 répétitions sur `folds.csv`. Une variante n'est gardée que si son gain apparié dépasse t × erreur type (t ≈ 2,26 pour 10 répétitions, `compare_paired`) ; McNemar (b / c, répétition 0) vérifie qu'assez de passagers changent de classe. À égalité, la variante la plus simple.

## Journal d'expériences

CV : précision moyenne en 5 plis × 10 répétitions. Gain apparié : différence avec la référence répétition par répétition, ± erreur type ; « * » = significatif. McNemar : b = passagers que seule la référence classe bien, c = ceux que seule la variante classe bien.

Chaque exécution de `02_baseline.ipynb` (modèles) et `03_variantes.ipynb` (variantes de features) crée un run MLflow par modèle ou variante (expérience `titanic`, tag `experiment`), avec le commit du code, ses prédictions hors pli et test. Les variantes testées les 25-26 novembre par des scripts, avant git, ont été rejouées le 2026-11-28 dans `03_variantes.ipynb` (commit `cb4b021`) ; leur date est celle du premier test, leur LB celui de la soumission d'origine. Interface : `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

| Run | Date | Commit | Changement testé | CV moyen | Gain apparié ± erreur type | McNemar b / c | LB public | Gardé ? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gender_submission | 2026-11-27 | — | Femmes survivent, hommes meurent (fichier Kaggle) | — | — | — | 0,76555 | Plancher |
| baseline_catboost | 2026-11-25 | — | Prétraitement simple, sans features de groupe (code non conservé) | — | — | — | 0,76076 | Non |
| `variante_sans_groupe` | 2026-11-25 | `cb4b021` | Référence sans aucune feature de groupe (proche de baseline_catboost) | 0,835 | −0,49 ± 0,17 * | 19 / 16 | — | Non |
| `variante_sans_group_size` | 2026-11-25 | `cb4b021` | `GroupSurvival` + `GroupCount` sans `GroupSize` (comme baseline_group v1, évalué alors sur 1 seul découpage : 0,848) | 0,840 | +0,01 ± 0,11 | 14 / 9 | 0,78229 (v1, code différent) | Oui, adopté le 2026-11-28 (`group_count_catboost`) : `GroupSize` n'apporte rien |
| `variante_group_size_seul` | 2026-11-26 | `cb4b021` | `GroupSize` à la place de `GroupCount` | 0,838 | −0,23 ± 0,10 | 11 / 11 | 0,77751 | Non |
| `group_size_count_catboost` | 2026-11-26 | `98a612b` (relancé le 2026-11-28) | `GroupSize` + `GroupSurvival` + `GroupCount` | 0,840 | référence jusqu'au 2026-11-28 | référence | **0,78947** | Remplacé par `group_count_catboost` |
| `variante_fare_per_person_seul` | 2026-11-26 | `cb4b021` | `FarePerPerson` à la place de `Fare` | 0,835 | −0,49 ± 0,24 | 30 / 17 | — | Non |
| `variante_fare_per_person` | 2026-11-26 | `cb4b021` | `FarePerPerson` en plus de `Fare` | 0,841 | +0,09 ± 0,21 | 17 / 16 | 0,77751 | Non |
| `variante_fare_zero_mediane_classe` | 2026-11-28 | `28bf077` | `Fare` nuls (15 passagers du train) remplacés par la médiane des prix non nuls de la classe | 0,839 | −0,17 ± 0,14 | 14 / 6 | — | Non |
| `variante_has_cabin` | 2026-11-26 | `cb4b021` | Indicateur cabine connue du passager | 0,837 | −0,36 ± 0,16 * | 19 / 9 | — | Non |
| `variante_has_cabin_ticket` | 2026-11-26 | `cb4b021` | Cabine connue pour au moins un passager du ticket | 0,837 | −0,29 ± 0,14 | 17 / 8 | — | Non |
| `variante_ticket_group` | 2026-11-26 | `cb4b021` | Groupes de tickets consécutifs (`TicketGroupSize` + second `GroupSurvival`), CatBoost | 0,840 | −0,04 ± 0,17 | 24 / 19 | — | Non |
| `variante_ticket_group_logreg` | 2026-11-26 | `cb4b021` | Groupes de tickets consécutifs, régression logistique (+0,94 ± 0,14 * sur la logreg sans eux) | 0,844 | +0,41 ± 0,17 * (limite : seuil 0,40) | 34 / 34 | 0,77751 | Non : gain non confirmé sur un second jeu de plis (+0,05 ± 0,21, voir `confirmation_seed2026_ticket_logreg`) |
| `group_size_count_logreg` | 2026-11-28 | `98a612b` | Régression logistique au lieu de CatBoost, mêmes features | 0,835 | −0,53 ± 0,15 * | 40 / 30 | — | Non |
| `seuil_imbrique_catboost` | 2026-11-28 | `98a612b` | Seuil de décision choisi sur les autres plis (grille 0,30–0,70) au lieu de 0,5 | 0,840 | −0,07 ± 0,14 | — | — | Non (0,5 gardé) |
| `melange_catboost_ticket_logreg` | 2026-11-28 | `8dd726b` | Moyenne 50/50 des probabilités de la référence CatBoost et de `variante_ticket_group_logreg` (`04_melange.ipynb`) | 0,841 | +0,11 ± 0,16 (vs logreg tickets : −0,30 ± 0,07 *) | 26 / 22 | — | Non : aucun poids ne bat la logreg tickets seule |
| `confirmation_seed2026_ticket_logreg` | 2026-11-28 | `da5a100` | `variante_ticket_group_logreg` contre CatBoost sur un second jeu de plis indépendant (graine 2026, `06_confirmation_plis.ipynb`) | 0,844 (CatBoost 0,843) | +0,05 ± 0,21 (20 répétitions réunies : +0,23 ± 0,14) | 25 / 35 | — | Non confirmé : CatBoost reste la référence |
| `group_count_catboost` | 2026-11-28 | `63c9955` | Nouvelle référence : `GroupSize` retiré (`GroupSurvival` + `GroupCount`) | 0,840 | identique à `variante_sans_group_size` (+0,01 ± 0,11) | — | 0,78229 (−3 passagers sur les 3 prédictions changées ; bruit de différence ≈ 0,41 pt, seuil 0,83) | Remplacé le 2026-11-28 par `wcg_reference_logreg_wcg` ; reste la base des variantes CatBoost de `03_variantes.ipynb` |
| `variante_titres_bruts` | 2026-11-28 | `8cbeb24` | Titres bruts (Dr, Rev, Col…) à la place de `Title` regroupé ; contre la nouvelle référence sans `GroupSize` | 0,839 | −0,13 ± 0,19 | 6 / 14 | — | Non (passagers `Rare` : 59 % bien classés contre 62 %) |
| `variante_titre_rev` | 2026-11-28 | `96f18a7` | `Rev` (pasteurs) séparé de `Rare` dans `Title` ; contre la référence sans `GroupSize` | 0,840 | −0,09 ± 0,16 | 7 / 12 | — | Non (les 6 pasteurs du train déjà bien classés) |
| `variante_wcg` | 2026-11-28 | `148e482` | Survie du groupe calculée sur les femmes et garçons seulement (woman-child-group), à la place de `GroupSurvival` | 0,842 | +0,17 ± 0,13 | 14 / 14 | — | Non (sous le seuil 0,29) |
| `variante_wcg_en_plus` | 2026-11-28 | `148e482` | Survie du groupe femmes et garçons en plus de `GroupSurvival` | 0,842 | +0,16 ± 0,14 | 7 / 12 | — | Non (sous le seuil 0,31 ; 8 répétitions sur 10) |
| `regle_wcg` | 2026-11-28 | `a183c1e` | Règle sans modèle (`08_regle_wcg.ipynb`) : hommes morts, femmes vivantes, sauf garçons d'un groupe femmes-enfants entièrement sauvé et femmes d'un groupe entièrement mort | 0,837 | −0,33 ± 0,13 * | 41 / 34 | **0,79425** (+1,20 pt sur la référence, soit 5 passagers nets sur les 29 différents ; sous le seuil de 2,6 pts) | Non comme référence (CV inférieure, écart LB dans le bruit) ; meilleur score public à ce jour |
| `logreg_wcg` | 2026-11-28 | `12a9bcc` | Régression logistique sur `Sex`, `Pclass`, `Title`, `WCGAllDied`, `WCGAllSurvived` (`wcg.py`, `09_regle_wcg_2.ipynb`) | 0,839 | −0,10 ± 0,17 | 41 / 35 | 0,76315 (−3,11 pts sur la règle WCG, au-delà du seuil de 2,09 : 19 passagers différents, la règle a raison sur 16) | Non : `WCGAllSurvived` s'applique aussi aux hommes adultes (12 hommes de 1re classe prédits survivants dans le test) ; restreindre les exceptions aux garçons et aux femmes |
| `logreg_wcg_restreinte` | 2026-11-28 | `3d9ce77` | Logreg WCG avec les exceptions restreintes : `WCGBoyAllSurvived` et `WCGWomanAllDied` au lieu de `AllSurvived` / `AllDied` | 0,841 | +0,05 ± 0,12 (vs règle WCG : +0,37 ± 0,06 *) | 39 / 35 | 0,79425 (soumise, identique à `regle_wcg.csv` comme prévu) | Adoptée comme référence (`wcg_reference_logreg_wcg`) |
| `wcg_reference_logreg_wcg` | 2026-11-28 | `c769d54` | **Nouvelle référence** : `make_reference()` (logreg WCG restreinte) dans `02_baseline.ipynb` ; soumission et export Power BI | 0,841 | CatBoost : −0,05 ± 0,12 contre elle | 35 / 39 | 0,79425 (prédictions identiques à `logreg_wcg_restreinte.csv`) | **Oui (référence)** |
