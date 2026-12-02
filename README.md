# Prévoir la fréquentation du métro et du RER

Prévision du nombre de validations par jour sur le réseau ferré d'Île-de-France (métro, RER, Transilien, tram), **de J+1 à J+7**, pour le réseau entier et ses 10 plus grands pôles. Données ouvertes d'Île-de-France Mobilités, de janvier 2015 à juin 2026.

**Test final sur le 1er semestre 2026, jamais regardé pendant la mise au point : 3,8 % d'erreur pour le réseau entier, contre 8,2 % pour la prévision naïve « même jour, semaine dernière » (−53 %).**

**[Voir le dashboard](https://pierreboudraa.github.io/frequentation-idf/web/)**

## Résultats (test : 1er semestre 2026)

Erreur mesurée en WAPE : somme des écarts absolus / somme des validations réelles.

| | Modèle | Naïf J-7 | Naïf 4 semaines |
|---|---|---|---|
| Réseau entier | **3,81 %** | 8,19 % | 9,79 % |
| 10 grands pôles | **6,11 %** | 9,37 % | 10,50 % |
| Réseau, jours fériés et ponts | **14,1 %** | 53,0 % | 53,2 % |
| Réseau, jours ouvrés de vacances | **3,0 %** | 10,2 % | 13,0 % |

- L'erreur augmente peu avec l'horizon : 3,8 % à J+1, 3,9 % à J+7 pour le réseau.
- Les 10 pôles battent tous la prévision naïve, de Saint-Lazare (4,3 %) à Saint-Michel Notre-Dame (9,0 %).
- La fourchette 80 %, calibrée sur 2025, contient la valeur réelle dans 80,4 % des jours testés (réseau) et 79,3 % (pôles).

**Les plus grosses erreurs restantes** sont des journées que le calendrier ne décrit pas (6 et 7 janvier, 23 et 25 juin 2026), et les jours fériés de 2026, plus fréquentés que prévu (+20 à +25 % le 1er mai, le 8 mai, le lundi de Pâques et le pont de l'Ascension) : le comportement des jours fériés semble avoir changé, ce que le modèle ne pouvait apprendre que des années précédentes.

## Démarche

### 1. Données : 11 ans et demi, 8 formats

`data.py` télécharge l'historique annuel d'IDFM (2015-2025) et les trimestres publiés à part pour l'année en cours (2026), puis les harmonise. Le format change presque à chaque fichier :

| Variante | Exemples |
|---|---|
| Séparateur | `;` (2015, 2022, trimestres 2026) ou tabulation |
| Encodage | UTF-8, UTF-8 avec BOM, **UTF-16** (2e semestre 2023) |
| Colonne de l'arrêt | `ID_REFA_LDA`, `lda`, `ID_ZDC`, `ID_ZdC`, `ida` (1er trimestre 2026) |
| Colonne de date | `JOUR` ou `Date` (2e trimestre 2025) |
| Dates | `01/07/2019`, `01/07/24`, `2024-10-01`, dates Excel |
| Nombres | `2 093` avec espace des milliers (été 2024), `251.0`, `Moins de 5` (2015-2017) |
| Fichiers | `.csv`, `.txt`, `.xlsx` (2025), `2023_S1_NB_FER .txt` (espace avant l'extension) |

Deux pièges auraient faussé les résultats sans erreur visible : l'espace des milliers de l'été 2024 faisait rejeter 103 000 comptages (les plus gros, pendant les JO), et le zip 2020 contient aussi les années 2015-2019 (risque de doublons). Résultat : 4 199 jours sans trou, du 1er janvier 2015 au 30 juin 2026.

### 2. Les pôles : des zones d'arrêt qui changent

IDFM a renuméroté des zones d'arrêt au 1er avril 2025 (Montparnasse 74040 → 71139, Bastille, Juvisy, Auber…) et en a redécoupé d'autres, en 2025 (Saint-Lazare) puis au 1er janvier 2026 (Gare du Nord gagne ~90 000 validations par jour prises à des zones voisines). `stations.py` regroupe donc les zones par **pôle**, d'après leur nom, et vérifie la continuité en comparant chaque pôle à la même période un an plus tôt. Le redécoupage de Gare du Nord en 2026 reste visible ; le modèle s'y adapte en une semaine, car il raisonne par rapport au niveau des 7 derniers jours.

### 3. Calendrier

`calendrier.py` calcule les jours fériés français sans bibliothèque (dont Pâques, par l'algorithme de Meeus), les ponts, récupère les vacances scolaires de la zone C (API de l'Éducation nationale, disponibles depuis septembre 2017 : la modélisation commence donc à cette date) et liste les **événements connus à l'avance** : Fête de la musique (21 juin), Jeux olympiques et paralympiques 2024.

### 4. Modèle

`forecast.py` : un `HistGradientBoostingRegressor` (scikit-learn) par quantité prédite.

- **Cible relative.** Un modèle à base d'arbres ne prédit jamais au-delà des valeurs vues à l'entraînement, or 2025 bat tous les records (+11 % sur un an, en hausse dans 89 % des stations). Le modèle prédit donc `log(validations du jour D) − log(niveau moyen des 7 derniers jours)`.
- **Pas de fuite de données.** Pour prévoir D = T+h depuis le jour T, seules les validations jusqu'à T sont utilisées, plus le calendrier (connu à l'avance).
- **Variables :** jour de la semaine, mois, jour de l'année, férié (et lequel), pont, veille et lendemain de férié, vacances scolaires (et lesquelles), événement, même jour 1 et 2 semaines avant (et s'il était férié, en vacances ou un événement), tendance récente, indicateur avant/après Covid (le télétravail a changé les habitudes).
- **Covid exclu** (mars 2020 - juin 2021).
- **Perte absolue** plutôt que quadratique : les journées extrêmes (grèves, JO) ne tirent plus tout le modèle. C'est le réglage qui a le plus compté (2024 : 5,6 % → 4,5 % de MAPE).
- **Pôles :** un seul modèle pour les 10 pôles, le pôle étant une variable catégorielle.
- **Fourchette 80 % :** deux modèles de quantiles (10 % et 90 %) mesurent l'incertitude du jour. Seuls, ils sont trop étroits (67 % de couverture en 2026) et, entraînés séparément, se croisent parfois (13 % des cas pour le réseau). On ne garde donc que leur écart : fourchette = prévision × exp(± k × demi-écart), où k est calibré sur les prévisions hors échantillon de 2025 (principe de la prédiction conforme).

### 5. Évaluation

- **Validation dans l'ordre du temps :** pour chaque mois, le modèle est réentraîné sur tout ce qui précède, comme en production.
- **2024 pour les réglages, 2025 pour calibrer la fourchette, 1er semestre 2026 pour le test final.**
- **WAPE plutôt que MAPE :** le jour où une station est fermée pour grève (69 validations au lieu de 34 000 à Bastille le 18 septembre 2025), l'erreur en pourcentage de ce seul jour dépasse 10 000 % et rend la MAPE absurde. La WAPE pèse chaque jour selon son volume.

### 6. Les événements, et pourquoi le test a changé

La première version, testée sur 2025, faisait 3,55 % d'erreur. L'analyse de ses erreurs a montré l'effet de la Fête de la musique (+26 % le samedi 21 juin 2025). L'ajouter puis mesurer le gain sur 2025 aurait été tricher : on corrige ce qu'on a vu. Le gain a donc été mesuré sur le 1er semestre 2026, publié entre-temps et jamais utilisé :

| Réseau, WAPE | Sans événements | Avec événements |
|---|---|---|
| 1er semestre 2026, ensemble | 3,87 % | **3,81 %** |
| Jour de la Fête de la musique 2026 | 17,1 % | **9,0 %** |
| 7 jours après (même jour de semaine) | 20,4 % | **11,0 %** |

Le gain global est faible (un jour par an), mais l'erreur est divisée par deux sur les jours concernés, et l'amélioration se retrouve sur 2024 et 2025. Il n'y a qu'une Fête de la musique dans le test : la preuve reste mince, d'où la vérification sur les trois années. Le second indicateur, « la semaine précédente était un événement », compte autant que le premier : sans lui, le modèle prend le samedi de fête comme référence normale pour le samedi suivant.

## Lancer

```bash
pip install -r requirements.txt
python data.py                       # télécharge (~420 Mo, une fois) et construit les séries (~10 min la 1re fois)
python stations.py                   # séries des 10 pôles + contrôle de continuité
python forecast.py                   # calibrage 2025 du modèle réseau
python forecast.py --test            # + test 1er semestre 2026, prévision de la semaine suivante, exports
python forecast.py --test --poles    # la même chose pour les pôles (~20 min)
python export_dashboard.py           # web/data.js pour le dashboard
```

Le dashboard (`web/index.html`) s'ouvre directement dans un navigateur, sans serveur.

## Fichiers

| Fichier | Rôle |
|---|---|
| `data.py` | Téléchargement et harmonisation des fichiers IDFM (historique et trimestres) |
| `calendrier.py` | Jours fériés, ponts, vacances scolaires zone C, événements connus à l'avance |
| `stations.py` | Séries des 10 grands pôles, contrôle de continuité |
| `forecast.py` | Variables, modèle, validation dans le temps, fourchette, prévision de la semaine |
| `export_dashboard.py` | Données du dashboard |
| `web/` | Dashboard (HTML, CSS et JavaScript sans dépendance) |

## Limites et pistes

- **Grèves** : annoncées quelques jours avant (préavis), elles restent les plus grosses erreurs. Une liste sourcée des journées de grève permettrait de les ajouter comme événements.
- **Jours fériés 2026** plus fréquentés que prévu : à surveiller sur le 2e semestre.
- **Travaux et fermetures de lignes** (creux d'été à Saint-Michel et Châtelet) : invisibles pour le modèle sans les avis de travaux.
- Les données sont publiées par trimestre : la « prévision de la semaine suivante » porte sur les 7 jours qui suivent la dernière donnée publiée.

## Données et licences

- Validations : Île-de-France Mobilités, « Historique des données de validation sur le réseau ferré » et « Nombre de validations par jour » (trimestres), licence ODbL (version française). Les données dérivées publiées dans `web/data.js` (agrégats et prévisions) sont diffusées sous la même licence.
- Calendrier scolaire : ministère de l'Éducation nationale, Licence Ouverte v2.0 (Etalab).
