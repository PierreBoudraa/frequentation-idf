"""
Prévision de la fréquentation du réseau ferré d'Île-de-France à 1-7 jours.

Principe : à la fin du jour T, on prévoit les jours D = T+1 ... T+7 en n'utilisant que ce
qui est connu au jour T (validations jusqu'à T) et le calendrier (connu à l'avance).

Cible relative : un modèle à base d'arbres ne sait pas prédire au-delà des valeurs vues à
l'entraînement, or la fréquentation 2025 dépasse tous les niveaux passés. On prédit donc
    log(validations du jour D) - log(niveau moyen des 7 jours jusqu'à T)
puis on revient en nombre de validations : prévision = niveau × exp(prédiction).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from calendrier import SCHOOL_DATA_START, build_calendar

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

HORIZONS = range(1, 8)
# Périodes exclues de l'entraînement et de l'évaluation : confinements, couvre-feux et
# jauges du Covid, où la fréquentation ne suit plus aucune régularité habituelle.
EXCLUDED = [(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-30"))]
MODEL_START = SCHOOL_DATA_START  # vacances scolaires connues à partir de septembre 2017

CATEGORICAL = ["jour_semaine", "type_vacances", "nom_ferie", "evenement"]
FEATURES = [
    "h", "jour_semaine", "mois", "jour_annee", "ferie", "pont", "vacances", "type_vacances", "nom_ferie",
    "veille_ferie", "lendemain_ferie",
    "ratio_j7", "ratio_j14", "ratio_j7_ferie", "ratio_j7_vacances",
    "tendance_7j", "vacances_7j", "feries_7j", "post_covid",
]
COVID_END = EXCLUDED[0][1]
# Variante : + événements connus à l'avance (Fête de la musique, JO 2024), voir calendrier.py
EVENT_FEATURES = FEATURES + ["evenement", "evenement_j7"]


def load_series(path="data/processed/validations_reseau.csv"):
    return pd.read_csv(path, parse_dates=["date"]).set_index("date")["validations"].astype(float)


def _excluded(dates):
    mask = np.zeros(len(dates), dtype=bool)
    for a, b in EXCLUDED:
        mask |= (dates >= a) & (dates <= b)
    return mask


def make_samples(y, origins=None, horizons=HORIZONS):
    """Une ligne par (jour d'origine T, horizon h). La cible est NaN si le jour D est inconnu."""
    last = y.index.max()
    cal = build_calendar(pd.date_range(y.index.min(), last + pd.Timedelta(days=max(horizons) + 1)))
    yy = y.reindex(cal.index)
    log_y = np.log(yy)
    level = yy.rolling(7).mean()  # niveau moyen des 7 derniers jours (jusqu'à T inclus)
    vac_7 = cal["vacances"].astype(float).rolling(7).sum()
    fer_7 = cal["ferie"].astype(float).rolling(7).sum()
    type_vac = cal["nom_vacances"].replace({"Pont de l'Ascension": "Pont"}).str.replace("Vacances ", "")
    # Une journée particulière : veille et lendemain de férié
    ferie = cal["ferie"]
    veille = ferie.shift(-1, fill_value=False)
    lendemain = ferie.shift(1, fill_value=False)

    if origins is None:
        origins = y.index[y.index >= MODEL_START + pd.Timedelta(days=28)]
    rows = []
    for h in horizons:
        T = pd.DatetimeIndex(origins)
        D = T + pd.Timedelta(days=h)
        lvl = level.reindex(T).to_numpy()
        frame = pd.DataFrame({
            "origine": T, "date": D, "h": h,
            "niveau": lvl,
            "jour_semaine": cal["jour_semaine"].reindex(D).to_numpy(),
            "mois": D.month, "jour_annee": D.dayofyear,
            "ferie": cal["ferie"].reindex(D).to_numpy().astype(int),
            "pont": cal["pont"].reindex(D).to_numpy().astype(int),
            "vacances": cal["vacances"].reindex(D).to_numpy().astype(int),
            "type_vacances": type_vac.reindex(D).replace("", "Aucune").to_numpy(),
            "nom_ferie": cal["nom_ferie"].reindex(D).replace("", "Aucun").to_numpy(),
            "veille_ferie": veille.reindex(D).to_numpy().astype(int),
            "lendemain_ferie": lendemain.reindex(D).to_numpy().astype(int),
            # Même jour de la semaine, 1 et 2 semaines avant D : toujours connus au jour T (h <= 7)
            "ratio_j7": (log_y.reindex(D - pd.Timedelta(days=7)).to_numpy() - np.log(lvl)),
            "ratio_j14": (log_y.reindex(D - pd.Timedelta(days=14)).to_numpy() - np.log(lvl)),
            "ratio_j7_ferie": cal["ferie"].reindex(D - pd.Timedelta(days=7)).to_numpy().astype(int),
            "ratio_j7_vacances": cal["vacances"].reindex(D - pd.Timedelta(days=7)).to_numpy().astype(int),
            "evenement": cal["evenement"].reindex(D).replace("", "Aucun").to_numpy(),
            # Le même jour la semaine d'avant était-il un événement ? (ratio_j7 serait faussé)
            "evenement_j7": (cal["evenement"].reindex(D - pd.Timedelta(days=7)) != "").to_numpy().astype(int),
            "tendance_7j": np.log(lvl) - np.log(level.reindex(T - pd.Timedelta(days=7)).to_numpy()),
            "vacances_7j": vac_7.reindex(T).to_numpy(),
            "feries_7j": fer_7.reindex(T).to_numpy(),
            # Le télétravail a durablement changé les habitudes (lundi, vendredi, week-end)
            "post_covid": (D > COVID_END).astype(int),
            "reel": yy.reindex(D).to_numpy(),
            # Prévisions naïves de référence
            "naif_j7": yy.reindex(D - pd.Timedelta(days=7)).to_numpy(),
            "naif_4sem": np.nanmean([yy.reindex(D - pd.Timedelta(days=7 * k)).to_numpy() for k in (1, 2, 3, 4)], axis=0),
        })
        rows.append(frame)
    s = pd.concat(rows, ignore_index=True)
    s["cible"] = np.log(s["reel"]) - np.log(s["niveau"])
    # On écarte les échantillons qui touchent une période exclue (fenêtre d'historique comprise)
    touches = _excluded(s["date"]) | _excluded(s["origine"]) | _excluded(s["origine"] - pd.Timedelta(days=28))
    s = s[~touches & s["niveau"].notna()].reset_index(drop=True)
    for c in CATEGORICAL:
        s[c] = s[c].astype("category")
    return s


def new_model(loss="absolute_error", quantile=None, **params):
    """Perte absolue par défaut : robuste aux journées extrêmes (grèves, JO) qui, avec une
    perte quadratique, tirent tout le modèle vers elles. Validation 2024 : MAPE 5,6 % -> 4,5 %."""
    base = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                l2_regularization=1.0, categorical_features="from_dtype", random_state=0)
    base.update(params)
    if quantile is not None:
        return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **base)
    return HistGradientBoostingRegressor(loss=loss, **base)


def _align_categories(train, test):
    test = test.copy()
    for c in [c for c in train.columns if isinstance(train[c].dtype, pd.CategoricalDtype)]:
        cats = train[c].cat.categories.union(test[c].cat.categories)
        train[c] = train[c].cat.set_categories(cats)
        test[c] = test[c].cat.set_categories(cats)
    return train, test


def walk_forward(samples, start, end, features=FEATURES, quantiles=(0.1, 0.9), **params):
    """Évaluation dans l'ordre du temps : pour chaque mois du test, on réentraîne sur tous les
    échantillons dont le jour prévu est antérieur au début du mois (comme en production)."""
    months = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="MS")
    out = []
    for m in months:
        nxt = m + pd.offsets.MonthBegin(1)
        test = samples[(samples["origine"] >= m) & (samples["origine"] < nxt) & samples["reel"].notna()]
        train = samples[(samples["date"] < m) & samples["cible"].notna()].copy()
        if test.empty:
            continue
        train, test = _align_categories(train, test)
        model = new_model(**params).fit(train[features], train["cible"])
        test["prevision"] = test["niveau"] * np.exp(model.predict(test[features]))
        for q in quantiles:
            mq = new_model(quantile=q, **params).fit(train[features], train["cible"])
            test[f"q{int(q * 100)}"] = test["niveau"] * np.exp(mq.predict(test[features]))
        out.append(test)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Fourchette de prévision recalibrée
# ---------------------------------------------------------------------------
# Les modèles de quantiles 10 % et 90 % donnent une fourchette trop étroite (61 % de
# couverture au lieu de 80 % en 2024), et, entraînés séparément, ils peuvent se croiser (le
# « 10 % » au-dessus de la prévision : 13 % des cas pour le réseau). On n'en garde donc que
# l'écart, comme mesure de l'incertitude du jour : fourchette = prévision × exp(± k × largeur),
# avec k choisi sur les prévisions hors échantillon de l'année de validation puis appliqué
# tel quel à l'année de test (principe de la « prédiction conforme »).
def _half_width(pred):
    return np.maximum(np.abs(np.log(pred["q90"]) - np.log(pred["q10"])) / 2, 1e-6)


def calibrate_interval(val, coverage=0.8):
    score = np.abs(np.log(val["reel"]) - np.log(val["prevision"])) / _half_width(val)
    return float(np.quantile(score, coverage))


def apply_interval(pred, k):
    w = _half_width(pred)
    return pred.assign(bas=pred["prevision"] * np.exp(-k * w), haut=pred["prevision"] * np.exp(k * w))


def coverage(pred, lo="bas", hi="haut"):
    return float(((pred["reel"] >= pred[lo]) & (pred["reel"] <= pred[hi])).mean() * 100)


def mape(real, pred):
    return float(np.mean(np.abs(pred - real) / real) * 100)


def wape(real, pred):
    """Erreur absolue pondérée : somme des erreurs / somme des valeurs réelles. Contrairement
    à la MAPE, un jour presque vide (station fermée pour grève : 69 validations au lieu de
    34 000) ne la fait pas exploser. C'est la mesure principale du projet."""
    return float(np.sum(np.abs(pred - real)) / np.sum(real) * 100)


def day_type(df):
    t = np.where(df["jour_semaine"].astype(int) >= 5, "week-end", "jour ouvré")
    t = np.where(df["vacances"] == 1, t + " (vacances)", t)
    t = np.where((df["ferie"] == 1) | (df["pont"] == 1), "férié ou pont", t)
    return t


MODELS = {"modèle": "prevision", "naïf J-7": "naif_j7", "naïf 4 sem.": "naif_4sem"}


def report(pred, title):
    print(f"\n=== {title} : {pred['date'].min():%Y-%m-%d} -> {pred['date'].max():%Y-%m-%d}, "
          f"{len(pred)} prévisions ===")
    rows = {name: [wape(g["reel"], g[c]) for _, g in pred.groupby("h")] + [wape(pred["reel"], pred[c])]
            for name, c in MODELS.items()}
    table = pd.DataFrame(rows, index=[f"J+{h}" for h in HORIZONS] + ["tous"]).T.round(2)
    print("WAPE (%) par horizon :\n" + table.to_string())
    print("MAPE (%) tous horizons : " + ", ".join(f"{n} {mape(pred['reel'], pred[c]):.2f}" for n, c in MODELS.items()))
    pred = pred.assign(type=day_type(pred))
    by_type = pred.groupby("type").apply(
        lambda g: pd.Series({"n": len(g), **{name: wape(g["reel"], g[c]) for name, c in MODELS.items()}}),
        include_groups=False).round(2)
    print("\nWAPE (%) par type de jour :\n" + by_type.to_string())
    if "bas" in pred:
        before = f"{coverage(pred, 'q10', 'q90'):.1f} % avant recalibrage, " if "q10" in pred else ""
        print(f"\nFourchette 80 % : couverture {before}{coverage(pred):.1f} % après (attendu : 80 %)")
    if "pole" in pred:
        by_pole = pred.groupby("pole", observed=True).apply(
            lambda g: pd.Series({name: wape(g["reel"], g[c]) for name, c in MODELS.items()}),
            include_groups=False).round(2).sort_values("modèle")
        print("\nWAPE (%) par pôle :\n" + by_pole.to_string())
    return table


# ---------------------------------------------------------------------------
# Pôles : un seul modèle pour tous, le pôle étant une variable catégorielle
# ---------------------------------------------------------------------------
POLE_FEATURES = EVENT_FEATURES + ["pole"]


def make_pole_samples(path="data/processed/validations_poles.csv"):
    poles = pd.read_csv(path, parse_dates=["date"])
    frames = []
    for pole, g in poles.groupby("pole"):
        s = make_samples(g.set_index("date")["validations"].astype(float))
        s["pole"] = pole
        frames.append(s)
    out = pd.concat(frames, ignore_index=True)
    out["pole"] = out["pole"].astype("category")
    return out


EXPORT_COLUMNS = ["origine", "date", "h", "reel", "prevision", "bas", "haut", "q10", "q90", "naif_j7", "naif_4sem"]


def forecast_next(samples, features, k):
    """Prévision réelle des 7 jours qui suivent la dernière date connue : modèles entraînés
    sur toutes les données disponibles, fourchette élargie du facteur k."""
    last = samples.loc[samples["reel"].notna(), "date"].max()
    future = samples[samples["origine"] == last].copy()
    train = samples[samples["cible"].notna()].copy()
    train, future = _align_categories(train, future)
    future["prevision"] = future["niveau"] * np.exp(new_model().fit(train[features], train["cible"]).predict(future[features]))
    for q in (0.1, 0.9):
        mq = new_model(quantile=q).fit(train[features], train["cible"])
        future[f"q{int(q * 100)}"] = future["niveau"] * np.exp(mq.predict(future[features]))
    return apply_interval(future, k)


# Découpage dans le temps :
#   2024        réglages (perte, variables, hyperparamètres) ;
#   2025        calibrage de la fourchette (et ancien test, avant l'ajout des événements) ;
#   2026 (S1)   test final, jamais regardé pendant la mise au point.
CALIBRATION = ("2025-01-01", "2025-12-01", "calibrage_2025")
TEST = ("2026-01-01", "2026-06-01", "test_2026")


def evaluate(samples, name, features, export=False):
    a, b, cal_label = CALIBRATION
    val = walk_forward(samples, a, b, features=features)
    k = calibrate_interval(val)
    val = apply_interval(val, k)
    report(val, f"{name} : CALIBRAGE 2025 (facteur d'élargissement k = {k:.2f})")
    if "--test" not in sys.argv:
        return
    a, b, test_label = TEST
    test = apply_interval(walk_forward(samples, a, b, features=features), k)
    report(test, f"{name} : TEST 1er SEMESTRE 2026")
    if export:
        os.makedirs(OUT_DIR, exist_ok=True)
        extra = ["pole"] if "pole" in test else []
        slug = name.lower().replace(" ", "_")
        val[EXPORT_COLUMNS + extra].to_csv(os.path.join(OUT_DIR, f"previsions_{slug}_{cal_label}.csv"), index=False)
        test[EXPORT_COLUMNS + extra].to_csv(os.path.join(OUT_DIR, f"previsions_{slug}_{test_label}.csv"), index=False)
        nxt = forecast_next(samples, features, k)
        nxt[["origine", "date", "h", "prevision", "bas", "haut"] + extra].to_csv(
            os.path.join(OUT_DIR, f"prevision_semaine_{slug}.csv"), index=False)
        with open(os.path.join(OUT_DIR, f"calibration_{slug}.json"), "w", encoding="utf-8") as f:
            json.dump({"k": k, "couverture_calibrage": coverage(val), "couverture_test": coverage(test)}, f)
    return k


if __name__ == "__main__":
    # python forecast.py [--test] [--poles]
    #   sans option : calibrage 2025 du modèle réseau ; --test : + test 1er semestre 2026,
    #   prévision de la semaine suivante et exports ; --poles : la même chose pour les 10 pôles
    if "--poles" in sys.argv:
        evaluate(make_pole_samples(), "poles", POLE_FEATURES, export=True)
    else:
        evaluate(make_samples(load_series()), "reseau", EVENT_FEATURES, export=True)
