# Ma validation croisée disait que tout allait bien. Kaggle a répondu 0,763.

Vous avez sûrement déjà vécu ce moment. Le score de validation est bon, stable d'un découpage à l'autre, au niveau de votre meilleur modèle. Vous envoyez la soumission, confiant. Et le résultat tombe, bien en dessous.

C'est ce qui m'est arrivé sur le Titanic, la compétition d'initiation de Kaggle : prédire quels passagers ont survécu, et être jugé sur la part de bonnes réponses. Ma nouvelle régression logistique, avec une poignée de variables, faisait jeu égal avec CatBoost en validation croisée : 0,839 contre 0,840. Sur Kaggle, elle a obtenu **0,76315**. C'est moins bien que la soumission la plus naïve qui soit, « les femmes survivent, les hommes non », à 0,76555.

Avec 418 passagers dans le jeu de test, on peut toujours accuser le hasard. Mais j'avais calculé avant d'envoyer à partir de quel écart une différence cesserait d'être du bruit, et cet écart était dépassé.

La cause tenait à une seule question : **à qui s'applique une variable ?** Pour le comprendre, il faut remonter à une règle d'une grande simplicité, puis à la façon dont j'ai séparé, dans le code, celui qui prépare l'information de celui qui décide.

## 1. Une règle qui tient en trois phrases

Sur le Titanic, le sexe fait déjà l'essentiel du travail. Prédire que les femmes survivent et que les hommes meurent donne 0,787 en validation croisée. Toute la question est de savoir qui échappe à cette règle.

La réponse se trouve dans les familles. Les femmes et les enfants d'un même groupe ont souvent partagé le même sort. D'où une règle [popularisée sur Kaggle par Chris Deotte](https://www.kaggle.com/code/cdeotte/titanic-wcg-xgboost-0-84688), dite *woman-child-group* :

1. Par défaut, les femmes survivent et les hommes meurent.
2. Une femme meurt si toutes les autres femmes et tous les garçons de son groupe sont morts.
3. Un garçon survit si toutes les autres femmes et tous les garçons de son groupe ont survécu.

Si l'on ne connaît le sort de personne d'autre dans le groupe, seule la première phrase s'applique.

Un « groupe » réunit ici les passagers qui ont le même nom de famille, la même classe et le même billet. Les garçons se reconnaissent à leur titre, *Master*. Les hommes adultes ne comptent pas dans le sort du groupe : ils sont morts en grande majorité, et leur présence brouillerait le signal.

Cette définition du groupe est la mienne. Celle de Chris Deotte est voisine, mais plus riche : elle ajoute le prix et le port d'embarquement, et accepte des billets qui ne diffèrent que par le dernier caractère.

En code, la décision tient en trois lignes :

```python
pred = np.zeros(len(X), dtype=int)                # par défaut : mort
pred[female & (f["WCGAllDied"] == 0)] = 1         # femmes, sauf groupe perdu
pred[boy & (f["WCGAllSurvived"] == 1)] = 1        # garçons d'un groupe sauvé
```

| Approche | Validation croisée | Kaggle |
| --- | --- | --- |
| Femmes survivent, hommes meurent | 0,787 | 0,76555 |
| Règle femmes et enfants | 0,837 | **0,79425** |
| CatBoost, avec des variables de groupe | 0,840 | 0,78229 |

Les deux exceptions ne changent la prédiction que pour 14 des 418 passagers du test : 8 garçons sauvés et 6 femmes condamnées. Sur ces 14, 13 sont justes.

Sans modèle statistique, la règle arrive à un tiers de point de CatBoost en validation croisée. Au classement, elle passe même devant, mais l'écart reste dans le bruit : je ne conclus pas qu'elle est meilleure. J'en retiens autre chose. Avant d'ajouter un modèle plus puissant, il faut savoir ce qu'une règle lisible obtient déjà, parce que c'est ce que le modèle devra justifier en plus.

Restait à faire mieux qu'elle. Mon idée : garder le signal qu'elle exploite, et laisser une régression logistique le combiner avec la classe et le titre. Encore fallait-il que le code permette de réutiliser ce signal sans le recopier.

## 2. L'analyste et le juge

La règle fait deux choses très différentes. Elle enquête d'abord : qu'est-il arrivé aux autres femmes et aux garçons du groupe de ce passager ? Puis elle tranche. Si les deux vivent dans la même fonction, on ne peut pas donner le résultat de l'enquête à un modèle sans recopier son code.

J'ai donc écrit deux classes. `WCGGroupSurvival` est **l'analyste** : il ajoute des colonnes à chaque passager. `WCGRule` est **le juge** : il lit ces colonnes et rend son verdict. scikit-learn a un vocabulaire pour chacun de ces rôles.

| | L'analyste | Le juge |
| --- | --- | --- |
| Classe | `WCGGroupSurvival` | `WCGRule` |
| Type scikit-learn | transformateur | classifieur |
| Ce qu'il apprend | le sort de chaque groupe | rien de plus : il fait appel à l'analyste |
| Ce qu'il renvoie | un tableau enrichi (`transform`) | des 0 et des 1 (`predict`) |

Le juge ne refait aucun calcul. Il possède son propre analyste et le consulte :

```python
def fit(self, X, y):
    self.wcg_ = WCGGroupSurvival(columns=self.columns).fit(X, y)
    self.classes_ = np.array([0, 1])
    return self

def predict(self, X):
    f = self.wcg_.transform(X)    # le dossier préparé par l'analyste
    ...                           # les trois phrases de la règle
```

Le bénéfice apparaît au moment de changer de juge. Ma régression logistique emploie le même analyste, placé en tête d'un `Pipeline` :

```python
Pipeline([
    ("wcg", WCGGroupSurvival()),                 # l'analyste, inchangé
    ("prep", encode),                            # sexe, classe, titre et deux indicateurs
    ("clf", LogisticRegression(max_iter=1000)),  # le nouveau juge
])
```

La règle et le modèle passent ainsi par la même fonction de validation croisée, sur les mêmes découpages, avec la même définition d'un groupe. Un écart entre leurs scores ne peut pas venir d'une différence cachée dans le calcul des familles.

> **Un piège discret : l'ordre d'héritage.** J'avais d'abord écrit `class WCGRule(BaseEstimator, ClassifierMixin)`. Le code s'exécutait sans erreur, mais `is_classifier(WCGRule())` renvoyait `False` : scikit-learn 1.9 ne voyait pas un classifieur. Le mixin doit précéder `BaseEstimator` : `class WCGRule(ClassifierMixin, BaseEstimator)`. Même règle pour le transformateur.

Ce découpage a pourtant un angle mort. Pendant l'entraînement, l'analyste enquête sur les passagers mêmes dont il a lu le sort. Sans précaution, il glisse la réponse dans le dossier.

## 3. Ne pas laisser une passagère lire sa propre réponse

Prenons une femme qui voyage seule et qui est morte. Si l'analyste compte naïvement les femmes et les garçons de son groupe, il en trouve une : elle. « Tout le groupe est mort », écrit-il dans son dossier. Le modèle n'a plus qu'à lire la réponse.

Sur les données d'entraînement, il brillerait. Sur de nouveaux passagers, dont personne ne connaît le sort, l'indice disparaîtrait, et la performance avec lui. C'est la **fuite de données**, d'autant plus traîtresse qu'elle ne provoque aucune erreur dans le code.

La parade s'appelle *leave-one-out* : pour chaque passager, on retire sa propre réponse des statistiques de son groupe.

```python
def fit_transform(self, X, y=None, **fit_params):   # extrait simplifié
    self.fit(X, y)
    sums, counts = self._lookup(X)          # survivants et effectif du groupe
    own = is_wcg(X)                         # femme ou garçon : compté dans le groupe
    sums = sums - np.where(own, y, 0.0)     # on retire sa réponse
    counts = counts - own                   # et sa place
    return self._build(X, sums, counts)
```

Notre passagère se retrouve avec un groupe vide : aucun indicateur ne s'allume. Les hommes adultes n'ont rien à retirer, puisqu'ils n'ont jamais été comptés.

scikit-learn offre ici deux portes, et c'est ce qui rend la solution propre :

- **pendant l'entraînement**, le `Pipeline` appelle `fit_transform` : chacun est exclu de ses propres statistiques ;
- **pour prédire**, il appelle `transform` : on utilise les statistiques complètes, car le nouveau passager n'en a jamais fait partie.

La validation croisée ajoute une seconde barrière. À chaque découpage, l'analyste repart de zéro sur les seuls passagers d'entraînement.

Le leave-one-out a toutefois sa limite. Imaginez deux sœurs, l'une survivante, l'autre non. Une fois sa propre réponse retirée, la survivante voit un groupe entièrement mort, et la disparue un groupe entièrement sauvé. L'indice pointe à l'opposé de la vérité, et dépend encore de la réponse qu'on voulait cacher. Je n'ai pas mesuré l'effet de ce biais. La validation croisée reste le juge de paix, puisque les passagers évalués ne participent jamais aux statistiques.

Mes passagers ne lisaient donc plus leur propre réponse. Ma validation croisée était satisfaite. Restait un problème qu'elle ne voyait pas.

## 4. À qui s'applique une variable ?

J'avais donné à la régression logistique le sexe, la classe, le titre et deux indicateurs de l'analyste : « tout le groupe est mort » et « tout le groupe a survécu ». Validation croisée : 0,839. Kaggle : **0,76315**, contre 0,79425 pour la règle seule.

Les deux soumissions ne différaient que sur 19 passagers, et la règle avait raison sur 16 d'entre eux. Ce petit nombre est une chance : on peut les regarder un par un. Tous étaient des hommes ou des garçons que le modèle faisait survivre.

**Douze hommes de 1ʳᵉ classe.** Toutes les femmes et tous les garçons connus de leur groupe avaient survécu : l'indicateur « tout le groupe a survécu » était donc allumé. La règle ne l'utilise que pour les garçons. La régression logistique, elle, ignore cette nuance : elle donne à l'indicateur un poids, le même pour tous. Un père en profite autant que son fils.

**Sept garçons de 3ᵉ classe.** Aucun indicateur n'était allumé pour eux. Mais comme « tout le groupe a survécu » mélangeait pères et fils, il prédisait mal et recevait un poids faible (0,73). Le modèle compensait avec le titre *Master* (2,00), jusqu'à sauver des garçons dont il ne savait rien.

La correction consiste à écrire dans les variables ce que la règle disait déjà : à qui chaque indicateur s'applique.

```python
out["WCGWomanAllDied"]   = female & all_died       # schéma de la correction
out["WCGBoyAllSurvived"] = boy & all_survived
```

Le poids de « tout le groupe a survécu » passe alors de 0,73 à 2,03, et celui du titre *Master* retombe de 2,00 à 0,79.

| Régression logistique | Validation croisée | Kaggle |
| --- | --- | --- |
| Indicateurs appliqués à tous | 0,839 | 0,76315 |
| Indicateurs restreints | 0,841 | 0,79425 |

Pourquoi la validation croisée n'avait-elle presque rien vu ? Dans les données d'entraînement, les hommes de 1ʳᵉ classe dont le groupe a survécu s'en sortent à 41 %. Se tromper à leur sujet coûte peu : c'est presque un pile ou face. Dans le jeu de test, le pari s'est retourné.

Une précision compte ici : j'ai trouvé cette erreur **grâce au score Kaggle**, pas avant. La version corrigée prédit exactement comme la règle sur le test. Son 0,79425 confirme la réparation, mais ne prouve pas à lui seul que le modèle généralise mieux.

Un modèle linéaire ne devine pas à qui une variable s'adresse. C'est à nous de le lui dire.

## 5. Quand la famille est inconnue

La régression logistique restreinte est devenue mon modèle de référence. Elle faisait jeu égal avec CatBoost en validation croisée (0,841 contre 0,840), avec cinq variables seulement : à performance égale, je garde le modèle que je peux expliquer.

J'ai ensuite regardé où elle se trompait. Un groupe ressortait : 93 femmes de 3ᵉ classe sans aucune autre femme ni aucun garçon connu dans leur famille. Faute d'indice, le modèle les faisait toutes survivre. 41 % d'entre elles sont mortes.

Mary Mangan en fait partie. Personne d'autre ne porte son nom à bord, dans mes données. Mais son billet, le 364850, suit celui de John et Catherine Bourke (364849) et celui de Mary Bourke (364848). Des numéros qui se suivent suggèrent des billets achetés ensemble. Aucun des quatre n'a survécu.

J'ai donc remplacé la famille par les **billets consécutifs** dans la définition du groupe. Le gain était net en validation croisée. Mais la méthode avait un défaut, qu'une famille suffit à montrer. Les quatre enfants Lefebre des données d'entraînement sont morts. Leur billet, le 4133, précède de peu ceux d'autres voyageuses, dont deux ont survécu. Le groupe n'était plus « entièrement mort », et le modèle sauvait Mme Lefebre, dans le jeu de test. Il oubliait une information sûre au profit d'une information vague.

D'où la version finale : **la famille d'abord, les billets consécutifs seulement si la famille est inconnue**.

```python
known = family_counts > 0                               # quelqu'un d'autre de la famille est connu
sums = np.where(known, family_sums, ticket_sums)
counts = np.where(known, family_counts, ticket_counts)
```

Seul l'analyste change. Le juge et ses cinq variables restent les mêmes.

L'idée de regarder au-delà du nom n'est pas nouvelle. Dans son notebook, Chris Deotte rattache déjà aux familles les nourrices et les proches qui voyagent sous un autre nom, à partir de billets presque identiques. Je ne l'ai lu qu'après avoir construit ma version. Les deux méthodes ne se recouvrent pas tout à fait : sur le test, ses groupes et les miens donnent neuf prédictions différentes.

| Définition du groupe | Validation croisée | Kaggle |
| --- | --- | --- |
| Famille (nom, classe, billet) | 0,841 | 0,79425 |
| Billets consécutifs | 0,848 | 0,79425 |
| **Famille, ou à défaut billets consécutifs** | **0,852** | **0,79665** |

Restait à savoir si ce gain était réel. J'ai d'abord refait la comparaison sur un second jeu de découpages : le gain tenait, +1,3 point contre +1,2 sur le premier. Mais ce contrôle a une limite que j'avais négligée : **redécouper les mêmes passagers ne dit rien de ce qui se passerait avec d'autres passagers**. Un gain peut résister à tous les découpages et ne tenir qu'à quelques familles.

J'ai donc ajouté un second contrôle : tirer au hasard des groupes entiers de passagers, 5 000 fois, et recalculer le gain à chaque tirage. Les billets consécutifs seuls échouent, leur gain allant de −0,6 à +2,2 points. La version finale passe, de +0,2 à +2,4 points. La fourchette est large, mais elle reste au-dessus de zéro.

Et Kaggle ? 0,79665, mon meilleur score à ce stade. Par rapport à la référence précédente, sept prédictions changent : quatre justes, trois fausses. Un seul passager d'écart, donc rien à en conclure. Cette fois, c'est la validation croisée qui a décidé.

## 6. Le score qui me contredit

Restait à me mesurer à l'auteur de la règle. Le notebook de Chris Deotte affiche 0,847 sur Kaggle, grâce à un XGBoost ajouté pour les femmes qui voyagent seules. Pour sa règle seule, il annonce 0,833. J'ai réécrit cette règle en Python et vérifié que je retrouvais ses nombres : 80 groupes, 8 garçons sauvés et 14 femmes condamnées dans le jeu de test. Puis je l'ai évaluée comme mes propres modèles.

| | Validation croisée | Kaggle |
| --- | --- | --- |
| Mon modèle de référence | **0,852** | 0,79665 |
| La règle de Chris Deotte | 0,839 | **0,81339** |

Ma validation croisée la donnait perdante. Kaggle la met devant. Les deux ne diffèrent que sur neuf passagers du test, et sa règle a raison sur huit. L'écart, 1,67 point, dépasse le seuil de 1,44 que j'avais calculé avant l'envoi. Je ne peux donc pas l'écarter d'un revers de main en parlant de bruit.

Qui croire ? Aucune des deux mesures n'est neutre.

- **La validation croisée flatte mon modèle.** Je l'ai choisi après avoir comparé plusieurs définitions du groupe sur les mêmes passagers.
- **Kaggle flatte sa règle.** Il l'a mise au point en regardant ses scores. Ceux-ci tombent tous sur des multiples de 1/209, comme si le classement ne portait alors que sur la moitié du test. Sur les 418 passagers, sa règle passe de 0,833 à 0,813.

Ce score m'a tout de même soufflé une piste : ses groupes exigent le même prix et le même port, pas les miens. J'ai ajouté ces deux conditions à mes billets consécutifs, en fixant la règle de décision avant de lancer. Résultat : 0,65 point de moins en validation croisée, et le même 0,79665 sur Kaggle. La piste ne se confirme pas.

J'ai donc gardé ma référence. Non parce que je suis certain qu'elle est meilleure : je le suis moins qu'avant. À la section 4, Kaggle m'avait signalé une erreur dont j'ai pu trouver la cause. Ici, la seule cause que j'ai testée ne se confirme pas. En changer pour neuf passagers reviendrait à laisser le classement choisir à ma place, ce que tout ce travail cherchait à éviter.

## Ce que j'en retiens

Le modèle final est toujours une régression logistique à cinq variables. Il dépasse CatBoost de 1,2 point en validation croisée. Ce n'est pas un algorithme plus puissant qui a fait la différence, mais une meilleure réponse à la question « qui voyageait avec qui ? ». Le classement le confirme à sa façon : le meilleur score y revient à une règle sans aucun modèle, qui forme les groupes autrement.

Quatre réflexes me resteront.

**Commencer par une règle.** Trois phrases obtenaient 0,837. Ce chiffre fixe le prix d'entrée : tout modèle plus complexe doit justifier ce qu'il ajoute.

**Décider avant de regarder.** Calculer, avant chaque soumission, à partir de quel écart une différence compte. Sans ce seuil, j'aurais pu mettre 0,763 sur le compte de la malchance, ou célébrer un gain qui n'existait pas.

**Se méfier des bonnes nouvelles fragiles.** Plus tôt dans le projet, un autre modèle dépassait CatBoost, de justesse, après une dizaine de variantes essayées sur les mêmes découpages. Sur des découpages neufs, son avance a presque disparu.

**Lire les erreurs avant de changer de modèle.** Le dernier progrès du projet est venu d'une liste de passagères mal prédites, pas d'un réglage.

Tout n'est pas réglé. Ma validation croisée et Kaggle ne sont pas d'accord sur la meilleure façon de former les groupes, et je n'ai pas de troisième jeu de données pour trancher. L'idée des billets est née de l'examen des erreurs sur ces mêmes passagers : le gain réel est sans doute plus petit que celui que je mesure. Et pour les 93 femmes de 3ᵉ classe sans famille connue, l'erreur est passée de 41 % à 30 %, mais 54 d'entre elles n'ont toujours ni famille ni billet voisin auxquels se raccrocher. Rien ne garantit que les données disponibles permettent de les départager.

La prochaine fois qu'un score tombe plus bas que prévu, résistez à l'envie de changer d'algorithme. Regardez d'abord les lignes sur lesquelles deux modèles ne sont pas d'accord. Elles sont souvent moins nombreuses qu'on ne le craint, et elles disent où chercher.

Le code, les notebooks et le journal complet des expériences sont [sur GitHub](https://github.com/ManDes71/Titanic-Machine-Learning-from-Disaster).

J'ai travaillé avec Claude Code pour une partie du code et de la rédaction ; les choix et les vérifications sont les miens.
