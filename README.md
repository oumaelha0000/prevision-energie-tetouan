# Prévision de consommation électrique et détection d'anomalies (Tétouan, 2017)

**En bref** : chaque jour à minuit, on prévoit la consommation électrique des 24 heures suivantes, puis on repère les heures anormales en comparant prévision et réalité. L'ensemble final réduit l'erreur (MAE) de **29 %** par rapport à la persistance (« demain = aujourd'hui ») sur 7 mois.

## Sommaire
1. [Le problème](#1-le-problème) · 2. [Les données](#2-les-données) · 3. [Le protocole](#3-le-protocole) · 4. [Les modèles](#4-les-modèles) · 5. [Les métriques](#5-les-métriques) · 6. [Résultats](#6-résultats) · 7. [De v1 à v3](#7-de-v1-à-v3--lanalyse-derreur) · 8. [Anomalies](#8-détection-danomalies) · 9. [Limites](#9-limites) · 10. [Code](#10-lancer-et-lire-le-code)

## 1. Le problème

Un gestionnaire de réseau doit connaître à l'avance la demande. On veut donc une fonction : *passé connu jusqu'à minuit → 24 valeurs horaires*. La difficulté vient de plusieurs rythmes superposés : le jour, la semaine, la saison, les jours fériés.

La **cible** est unique (la charge totale). Les modèles utilisent aussi la météo passée (température, humidité, vent) et le calendrier, connu à l'avance.

## 2. Les données

[UCI 849](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city) (CC BY 4.0) : une mesure toutes les 10 min en 2017, sans trou ni doublon. On additionne les 3 zones et on moyenne par heure, soit 8 736 heures. Les charges affichées sont les valeurs du fichier divisées par 1000.

Autocorrélation de la charge : 0,98 à 24 h et 0,97 à 168 h. Copier la veille est donc déjà une bonne prévision : c'est la référence à battre.

## 3. Le protocole

**Walk-forward mensuel** : pour chaque mois testé, on entraîne sur tout ce qui précède, puis on avance d'un mois.

```
train |■■■■■■■■|            test juin
train |■■■■■■■■■■|          test juillet
train |■■■■■■■■■■■■|        test août   ... jusqu'à décembre
```

Un découpage aléatoire serait faux ici : il donnerait au modèle des heures voisines de celles à prévoir.

**Anti-fuite** : les tests remplacent toutes les données futures par une valeur absurde et vérifient que la prévision ne change pas. La normalisation est apprise sur le passé seul. Le nombre d'époques des réseaux est choisi sur les 21 jours précédant le mois testé, puis le réseau est réentraîné sur tout le passé.

## 4. Les modèles

| Modèle | Idée |
|---|---|
| Naïf J-1 / S-1 | Copier la veille / la semaine précédente |
| SARIMA(1,0,1)(0,1,1)₂₄ | Modèle statistique linéaire ; la saisonnalité de 24 h est dans le modèle, celle de 168 h passe par des termes de Fourier. Ordre choisi par AIC avant septembre |
| SARIMAX + T° future | Même modèle avec la vraie température future : un **oracle**, irréaliste, pour mesurer le gain maximal possible |
| HistGB | Gradient boosting sur retards, moyennes et calendrier |
| LSTM / GRU | Réseau récurrent qui lit les 168 dernières heures ; une tête produit les 24 heures. Moyenne de 3 graines |
| **Ensemble** | Moyenne simple HistGB + LSTM + GRU |

HistGB, LSTM et GRU prédisent **l'écart à la veille**, pas la charge elle-même : la persistance est acquise, ils n'apprennent que la correction.

## 5. Les métriques

- **MAE** : erreur absolue moyenne. **RMSE** : pénalise davantage les grosses erreurs. **MAPE** : erreur en %.
- **MASE** : MAE divisée par celle du naïf J-1 *sur la période d'entraînement*. Elle dépend de la période de référence : celles des tableaux v1 et v2/v3 (`results/`) ne se comparent pas entre elles.
- **Diebold-Mariano (DM)** : teste si l'écart entre deux modèles dépasse le hasard, en tenant compte de l'autocorrélation des erreurs. p < 0,05 : écart significatif.

## 6. Résultats

### v1, septembre–décembre (121 jours)

| Modèle | MAE | RMSE | MAPE % |
|---|---|---|---|
| Naïf J-1 | 2,194 | 3,276 | 3,45 |
| Naïf S-1 | 2,590 | 4,269 | 3,99 |
| SARIMA | 1,787 | 2,562 | 2,82 |
| SARIMAX + T° future (oracle) | 1,785 | 2,559 | 2,82 |
| HistGB | 1,411 | 2,150 | 2,22 |
| LSTM | 1,386 | 2,100 | 2,17 |
| GRU | 1,411 | 2,142 | 2,20 |

![MAE par modèle (v1)](figures/mae_modeles.png)
![MAE par heure (v1)](figures/mae_par_heure.png)

- LSTM, GRU et HistGB battent SARIMA (p < 1e-5) mais **ne sont pas départagés entre eux** (HistGB vs LSTM p = 0,60 ; GRU vs LSTM p = 0,16). Une seule graine LSTM donne 1,40–1,47.
- Connaître la température future n'aide pas SARIMA.

### Version finale (v3), juin–décembre

| MAE | juin–août | sept.–déc. | 7 mois | 13 jours fériés |
|---|---|---|---|---|
| Naïf J-1 | 2,572 | 2,194 | 2,357 | 4,718 |
| Ensemble v1 | 2,765 | 1,355 | 1,964 | 4,518 |
| GRU v2 | 2,195 | 1,375 | 1,729 | 3,763 |
| HistGB v3 | 2,278 | 1,330 | 1,740 | 3,910 |
| **Ensemble v3** | **2,150** | **1,296** | **1,665** | **3,625** |

- −29 % vs naïf sur 7 mois (p < 1e-10) ; −15 % vs ensemble v1 (p = 0,02). L'été reste plus difficile : −16 % en juin–août, −41 % en sept.–déc.
- **Intervalles à 90 %** (prévision conforme : largeur fixée par les erreurs des 28 jours précédents) : 92 % de couverture réelle sur juil.–déc., de 87 % (août) à 97 % (octobre) ; largeur moyenne 8,5 contre 12,4 pour le naïf.

## 7. De v1 à v3 : l'analyse d'erreur

1. **Constat.** Parmi les pires jours de v1 : Aïd al-Adha (1er sept., MAE 9,2 pour HistGB), Mawlid (1er déc.), Marche Verte (6 nov.). **v2** ajoute jours fériés, lendemains de fête et Ramadan.
2. **Confirmation sur juin–août, jamais évalué jusque-là.** HistGB v1 s'effondre en juillet : MAE **8,44**, contre 2,81 pour le naïf. Septembre–décembre cachait ce défaut ; LSTM et GRU résistent.
3. **Hypothèse.** Un arbre prédit par moyennes de feuilles : il n'extrapole pas à des niveaux d'été absents de l'entraînement.
4. **Correction (v3).** Variables exprimées en écart à la veille plutôt qu'en niveau : juillet passe à **2,27**, ce qui est cohérent avec l'hypothèse.

À retenir : les variables « jours fériés » n'améliorent pas significativement LSTM et GRU sur l'ensemble des jours (p = 0,39 et 0,86 en juin–août) ; le gain se concentre sur 13 jours. La vraie avancée vient du test sur une période nouvelle.

## 8. Détection d'anomalies

*(modèles v1, oct.–déc.)* On calcule le résidu *réel − prévu*, on le normalise par la médiane et la MAD (dispersion robuste) **de chaque heure**, et on alerte au-delà d'un seuil visant 0,5 % de fausses alertes.

Sans labels réels, on **injecte** 40 anomalies (pics et creux de 10–25 %, capteur figé 6 h), 20 fois. Détecteur : HistGB, meilleur modèle de septembre.

| Détecteur | Précision (heures) | Rappel (événements) |
|---|---|---|
| Charge brute, calibration glissante | 0,74 | 0,75 |
| Résidu naïf, calibration glissante | 0,82 | 0,68 |
| Résidu HistGB, seuil fixé sur septembre | 1,00 | 0,59 |
| **Résidu HistGB, calibration glissante 28 j** | **0,88** | **0,88** |

La calibration glissante est causale, mais elle a été ajoutée après avoir vu que le seuil fixe ne levait aucune alerte réelle.

![Alertes réelles](figures/alertes.png)

Sur les données réelles : 13 heures en alerte, dont 8 le 6 novembre et 3 le 1er décembre. Ce sont surtout des **jours fériés inconnus de v1** : des anomalies pour le modèle, pas forcément pour le réseau.

## 9. Limites

- **Plus aucune période vierge** : v2 vient de l'analyse de sept.–déc., v3 de juillet. Une autre année serait nécessaire pour confirmer.
- Une seule année : pas de saisonnalité annuelle apprise.
- La taille des réseaux a été choisie sur une validation en août : léger biais optimiste pour juin–août.
- Anomalies synthétiques ; l'historique servant à prévoir et à calibrer n'est pas contaminé par elles (optimiste).
- Dates religieuses tirées d'un [calendrier annoncé](https://medias24.com/MAROC/SOCIETE/167827-Maroc-le-calendrier-des-jours-feries-2017.html), à ±1 jour.

## 10. Lancer et lire le code

```
pip install -r requirements.txt
python run.py            # v1 : modèles, SARIMA, anomalies (~5 min CPU)
python run_v2.py         # jours fériés, ensemble, intervalles (~11 min)
python run_v3.py         # correction HistGB, ensemble final (après run_v2)
python -m pytest -q      # 13 tests, surtout anti-fuite
```

| Fichier | Rôle |
|---|---|
| `src/data.py` | Chargement, calendrier, jours fériés, plis walk-forward |
| `src/models.py` | Naïfs, SARIMA, HistGB (`tabular` v1/v2, `tabular_rel` v3), LSTM/GRU |
| `src/evaluate.py` | Métriques, test de Diebold-Mariano |
| `src/anomalies.py` | Scores, seuils, injection, évaluation |
| `tests/test_fuites.py` | Preuves d'absence de fuite temporelle |
| `results/`, `figures/` | Sorties des scripts |
