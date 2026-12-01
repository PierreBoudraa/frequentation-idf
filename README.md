# Prévoir la fréquentation du métro et du RER

Prévision du nombre de validations par jour sur le réseau ferré d'Île-de-France (métro, RER, Transilien, tram), **de J+1 à J+7**, pour le réseau entier et ses 10 plus grands pôles. Données ouvertes d'Île-de-France Mobilités, 2015-2025.

**Sur l'année 2025, jamais vue pendant la mise au point : 3,6 % d'erreur pour le réseau entier, contre 8,9 % pour la prévision naïve « même jour, semaine dernière » (−60 %).**

**[Voir le dashboard](https://pierreboudraa.github.io/frequentation-idf/web/)**

## Résultats (test 2025)

Erreur mesurée en WAPE : somme des écarts absolus / somme des validations réelles.

| | Modèle | Naïf J-7 | Naïf 4 semaines |
|---|---|---|---|
| Réseau entier | **3,55 %** | 8,90 % | 11,48 % |
| 10 grands pôles | **5,90 %** | 9,92 % | 11,33 % |
| Réseau, jours fériés et ponts | **8,10 %** | 47,90 % | 51,77 % |
| Réseau, jours ouvrés de vacances | **2,64 %** | 10,41 % | 14,51 % |

- L'erreur augmente peu avec l'horizon : 3,5 % à J+1, 3,7 % à J+7 pour le réseau.
- Les 10 pôles battent tous la prévision naïve, de Saint-Lazare (4,7 %) à Saint-Michel Notre-Dame (10,6 %).
- La fourchette 80 %, recalibrée sur 2024, contient la valeur réelle dans 85,4 % des jours de 2025 (réseau) et 83,1 % (pôles).

**Les plus grosses erreurs sont des journées que le calendrier ne peut pas annoncer :** le 18 septembre 2025 (grève interprofessionnelle), le réseau fait 3,6 millions de validations au lieu des 7,8 prévues, et des stations comme Bastille ou République sont quasi fermées (69 et 174 validations). La Fête de la musique (21 juin) fait +26 %. Ajouter ces événements connus à l'avance est la piste d'amélioration la plus directe.

## Démarche

### 1. Données : 11 ans, 7 formats

`data.py` télécharge les fichiers annuels d'IDFM et les harmonise. Le format change presque chaque année :

| Variante | Exemples |
|---|---|
| Séparateur | `;` (2015, 2022) ou tabulation |
| Encodage | UTF-8, UTF-8 avec BOM, **UTF-16** (2e semestre 2023) |
| Colonne de l'arrêt | `ID_REFA_LDA`, `lda`, `ID_ZDC`, `ID_ZdC` |
| Colonne de date | `JOUR` ou `Date` (2e trimestre 2025) |
| Dates | `01/07/2019`, `01/07/24`, `2024-10-01`, dates Excel |
| Nombres | `2 093` avec espace des milliers (été 2024), `Moins de 5` (2015-2017) |
| Fichiers | `.csv`, `.txt`, `.xlsx` (2025), `2023_S1_NB_FER .txt` (espace avant l'extension) |

Deux pièges auraient faussé les résultats sans erreur visible : l'espace des milliers de l'été 2024 faisait rejeter 103 000 comptages (les plus gros, pendant les JO), et le zip 2020 contient aussi les années 2015-2019 (risque de doublons). Résultat : 4 018 jours sans trou, de 2015 à 2025.

### 2. Les pôles : des identifiants qui changent

Au 1er avril 2025, IDFM a renuméroté des zones d'arrêt (Montparnasse 74040 → 71139, Bastille, Juvisy, Auber…) et en a redécoupé d'autres (à Saint-Lazare, ~14 000 validations par jour passent d'une zone à l'autre). `stations.py` regroupe donc les zones par **pôle**, d'après leur nom, et vérifie la continuité : l'évolution de chaque pôle autour du changement est comparée à celle de la même période un an plus tôt.

### 3. Calendrier

`calendrier.py` calcule les jours fériés français sans bibliothèque (dont Pâques, par l'algorithme de Meeus), les ponts, et récupère les vacances scolaires de la zone C (API de l'Éducation nationale, disponibles depuis septembre 2017 : la modélisation commence donc à cette date).

### 4. Modèle

`forecast.py` : un `HistGradientBoostingRegressor` (scikit-learn) par quantité prédite.

- **Cible relative.** Un modèle à base d'arbres ne prédit jamais au-delà des valeurs vues à l'entraînement, or 2025 bat tous les records (+11 % sur un an, en hausse dans 89 % des stations). Le modèle prédit donc `log(validations du jour D) − log(niveau moyen des 7 derniers jours)`.
- **Pas de fuite de données.** Pour prévoir D = T+h depuis le jour T, seules les validations jusqu'à T sont utilisées, plus le calendrier (connu à l'avance).
- **Variables :** jour de la semaine, mois, jour de l'année, férié (et lequel), pont, veille et lendemain de férié, vacances scolaires (et lesquelles), même jour 1 et 2 semaines avant, tendance récente, indicateur avant/après Covid (le télétravail a changé les habitudes).
- **Covid exclu** (mars 2020 - juin 2021).
- **Perte absolue** plutôt que quadratique : les journées extrêmes (grèves, JO) ne tirent plus tout le modèle. C'est le réglage qui a le plus compté (validation 2024 : 5,6 % → 4,5 % de MAPE).
- **Pôles :** un seul modèle pour les 10 pôles, le pôle étant une variable catégorielle.
- **Fourchette 80 % :** deux modèles de quantiles (10 % et 90 %) mesurent l'incertitude du jour. Seuls, ils sont trop étroits (61 % de couverture en 2024) et, entraînés séparément, se croisent parfois (13 % des cas pour le réseau). On ne garde donc que leur écart : fourchette = prévision × exp(± k × demi-écart), où k est calibré sur les prévisions hors échantillon de 2024 (principe de la prédiction conforme), puis appliqué tel quel à 2025.

### 5. Évaluation

- **Validation dans l'ordre du temps :** pour chaque mois, le modèle est réentraîné sur tout ce qui précède, comme en production.
- **2024 pour les réglages, 2025 pour le test**, utilisé une seule fois à la fin. Les idées venues de l'analyse des erreurs de 2025 (Fête de la musique) n'ont pas été ajoutées après coup.
- **WAPE plutôt que MAPE :** le jour où une station est fermée pour grève (69 validations au lieu de 34 000), l'erreur en pourcentage de ce seul jour dépasse 10 000 % et rend la MAPE absurde (162 % pour Bastille). La WAPE pèse chaque jour selon son volume.

## Lancer

```bash
pip install -r requirements.txt
python data.py                       # télécharge (~300 Mo, une fois) et construit les séries (~10 min la 1re fois)
python stations.py                   # séries des 10 pôles + contrôle de continuité
python forecast.py                   # validation 2024 du modèle réseau
python forecast.py --test            # + test 2025, prévision de la semaine suivante, exports
python forecast.py --test --poles    # la même chose pour les pôles (~20 min)
python export_dashboard.py           # web/data.js pour le dashboard
```

Le dashboard (`web/index.html`) s'ouvre directement dans un navigateur, sans serveur.

## Fichiers

| Fichier | Rôle |
|---|---|
| `data.py` | Téléchargement et harmonisation des fichiers IDFM |
| `calendrier.py` | Jours fériés, ponts, vacances scolaires zone C |
| `stations.py` | Séries des 10 grands pôles, contrôle de continuité |
| `forecast.py` | Variables, modèle, validation dans le temps, fourchette, prévision de la semaine |
| `export_dashboard.py` | Données du dashboard |
| `web/` | Dashboard (HTML, CSS et JavaScript sans dépendance) |

## Limites et pistes

- Grèves et événements ponctuels (Fête de la musique, concerts, matchs) : invisibles pour le modèle. Un calendrier d'événements connus à l'avance réduirait les plus grosses erreurs.
- Travaux et fermetures de lignes (creux d'été à Saint-Michel et Châtelet) : idem, avec les avis de travaux.
- Les données sont publiées par trimestre : la « prévision de la semaine suivante » porte sur les 7 jours qui suivent la dernière donnée publiée.

## Données et licences

- Validations : Île-de-France Mobilités, « Historique des données de validation sur le réseau ferré », licence ODbL (version française). Les données dérivées publiées dans `web/data.js` (agrégats et prévisions) sont diffusées sous la même licence.
- Calendrier scolaire : ministère de l'Éducation nationale, Licence Ouverte v2.0 (Etalab).
