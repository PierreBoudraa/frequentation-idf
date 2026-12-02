"""
Prépare les données du dashboard : web/data.js (chargé par une balise <script>, la page
fonctionne donc aussi ouverte directement depuis le disque).

    python export_dashboard.py    (après python forecast.py --test et --test --poles)

Toutes les erreurs sont calculées ici ; la page ne fait qu'afficher.
"""
import json
import os

import numpy as np
import pandas as pd

from calendrier import build_calendar
from forecast import HORIZONS, OUT_DIR, day_type, wape

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DATA = os.path.join(ROOT, "web", "data.js")
RESEAU = "Réseau entier"
TEST_FILE = "test_2026"
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]


def period_label(start, end):
    """« 1er semestre 2026 », « année 2025 » ou « de mars à août 2026 »."""
    if start.year == end.year and start.month == 1 and end.month == 12:
        return f"année {start.year}"
    if start.year == end.year and start.month == 1 and end.month == 6:
        return f"1er semestre {start.year}"
    return f"de {MOIS[start.month - 1]} {start.year} à {MOIS[end.month - 1]} {end.year}"


def _load(name, period):
    p = pd.read_csv(os.path.join(OUT_DIR, f"previsions_{name}_{period}.csv"), parse_dates=["origine", "date"])
    if "pole" not in p:
        p["pole"] = RESEAU
    cal = build_calendar(p["date"].drop_duplicates().sort_values())
    p = p.join(cal[["jour_semaine", "vacances", "ferie", "pont"]].astype(int), on="date")
    p["type"] = day_type(p)
    return p


def _r(x, nd=2):
    return None if pd.isna(x) else round(float(x), nd)


def scope_metrics(p):
    by_h = {int(h): {"modele": _r(wape(g.reel, g.prevision)), "naif": _r(wape(g.reel, g.naif_j7)),
                     "naif4": _r(wape(g.reel, g.naif_4sem))} for h, g in p.groupby("h")}
    by_type = {}
    for h in [None, *HORIZONS]:
        q = p if h is None else p[p.h == h]
        by_type["tous" if h is None else str(h)] = [
            {"type": t, "n": int(len(g)), "modele": _r(wape(g.reel, g.prevision)), "naif": _r(wape(g.reel, g.naif_j7))}
            for t, g in q.groupby("type")]
    cover = float(((p.reel >= p.bas) & (p.reel <= p.haut)).mean() * 100)
    return {"global": {"modele": _r(wape(p.reel, p.prevision)), "naif": _r(wape(p.reel, p.naif_j7)),
                       "naif4": _r(wape(p.reel, p.naif_4sem)), "couverture": _r(cover, 1)},
            "par_horizon": by_h, "par_type": by_type}


def scope_series(p):
    """Séries quotidiennes 2025 pour le graphique : réel + (prévision, bas, haut) par horizon."""
    dates = pd.date_range(p.date.min(), p.date.max(), freq="D")
    real = p.drop_duplicates("date").set_index("date")["reel"].reindex(dates)
    out = {"reel": [None if pd.isna(v) else int(round(v)) for v in real]}
    for h, g in p.groupby("h"):
        g = g.set_index("date").reindex(dates)
        out[str(int(h))] = {c: [None if pd.isna(v) else int(round(v)) for v in g[c]] for c in ("prevision", "bas", "haut")}
    return dates, out


def main():
    test = pd.concat([_load("reseau", TEST_FILE), _load("poles", TEST_FILE)], ignore_index=True)
    scopes = [RESEAU] + sorted(test.loc[test.pole != RESEAU, "pole"].unique(),
                               key=lambda s: -test.loc[test.pole == s, "reel"].sum())
    dates, _ = scope_series(test[test.pole == RESEAU])

    data = {"scopes": scopes, "dates": [d.strftime("%Y-%m-%d") for d in dates], "par_perimetre": {},
            "periode_test": period_label(dates.min(), dates.max())}
    for s in scopes:
        p = test[test.pole == s]
        _, series = scope_series(p)
        data["par_perimetre"][s] = {"metriques": scope_metrics(p), "series": series}

    # Synthèse : réseau, ensemble des pôles
    poles = test[test.pole != RESEAU]
    data["synthese"] = {
        "reseau": scope_metrics(test[test.pole == RESEAU])["global"],
        "poles": scope_metrics(poles)["global"],
        "feries_reseau": next(r for r in scope_metrics(test[test.pole == RESEAU])["par_type"]["tous"]
                              if r["type"] == "férié ou pont"),
        "par_horizon_reseau": scope_metrics(test[test.pole == RESEAU])["par_horizon"],
        "par_horizon_poles": scope_metrics(poles)["par_horizon"],
        "n_previsions": int(len(test)),
    }

    # Historique : moyenne glissante sur 7 jours du réseau entier, en milliers
    raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "validations_reseau.csv"), parse_dates=["date"])
    raw = raw.set_index("date")["validations"]
    hist = raw.rolling(7, center=True).mean().dropna()
    data["historique"] = {"dates": [d.strftime("%Y-%m-%d") for d in hist.index],
                          "valeurs": [int(round(v / 1000)) for v in hist]}

    # Plus grosses erreurs du réseau à J+1
    r1 = test[(test.pole == RESEAU) & (test.h == 1)].copy()
    r1["ecart"] = (r1.reel - r1.prevision) / r1.prevision * 100  # réel par rapport au prévu
    r1["ampleur"] = np.abs(np.log(r1.reel / r1.prevision))     # symétrique : ×2 et ÷2 pèsent pareil
    worst = r1.sort_values("ampleur", ascending=False).head(8)
    cal = build_calendar(worst.date.sort_values())
    data["plus_grosses_erreurs"] = [{
        "date": d.strftime("%Y-%m-%d"), "reel": int(round(re)), "prevision": int(round(pr)), "ecart": _r(e, 1),
        # Ce que le calendrier du modèle savait de ce jour (rien = journée imprévisible pour lui)
        "calendrier": cal.loc[d, "evenement"]
        or (f"Férié : {cal.loc[d, 'nom_ferie']}" if cal.loc[d, "nom_ferie"] else "")
        or ("Pont" if cal.loc[d, "pont"] else ""),
    } for d, re, pr, e in zip(worst.date, worst.reel, worst.prevision, worst.ecart)]

    # Prévision réelle de la semaine qui suit les dernières données
    nxt = []
    for name in ("reseau", "poles"):
        f = pd.read_csv(os.path.join(OUT_DIR, f"prevision_semaine_{name}.csv"), parse_dates=["origine", "date"])
        if "pole" not in f:
            f["pole"] = RESEAU
        nxt.append(f)
    nxt = pd.concat(nxt)
    data["semaine_suivante"] = {
        "origine": nxt.origine.max().strftime("%Y-%m-%d"),
        "par_perimetre": {s: [{"date": d.strftime("%Y-%m-%d"), "prevision": int(round(pv)),
                               "bas": int(round(b)), "haut": int(round(hi))}
                              for d, pv, b, hi in zip(g.date, g.prevision, g.bas, g.haut)]
                          for s, g in nxt.sort_values("date").groupby("pole")},
    }
    with open(os.path.join(OUT_DIR, "calibration_reseau.json"), encoding="utf-8") as f:
        data["calibration_reseau"] = json.load(f)
    data["derniere_donnee"] = raw.index.max().strftime("%Y-%m-%d")  # pas hist : la moyenne centrée perd 3 jours

    os.makedirs(os.path.dirname(WEB_DATA), exist_ok=True)
    with open(WEB_DATA, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Fichier généré par export_dashboard.py : ne pas modifier à la main.\n")
        f.write("const DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"{os.path.relpath(WEB_DATA, ROOT)} écrit ({os.path.getsize(WEB_DATA) / 1024:.0f} Ko)")


if __name__ == "__main__":
    main()
