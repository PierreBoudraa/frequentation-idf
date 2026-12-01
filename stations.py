"""
Séries de fréquentation des grands pôles (une gare = une ou plusieurs zones d'arrêt).

Pourquoi des pôles plutôt que des identifiants : au 1er avril 2025, IDFM a renuméroté des
zones d'arrêt (Montparnasse 74040 -> 71139, Bastille 71743 -> 463564...) et en a redécoupé
d'autres (à Saint-Lazare, ~14 000 validations par jour passent d'une zone à l'autre).
En additionnant toutes les zones d'un même pôle, identifiées par leur nom, la série reste
continue. check_continuity() vérifie qu'aucun pôle ne fait de saut à cette date.

    python stations.py   ->   data/processed/validations_poles.csv
"""
import os
import re
import unicodedata

import pandas as pd

from data import OUT_DIR

# Pôle -> expression régulière sur le libellé normalisé (majuscules, sans accents ni ponctuation)
POLES = {
    "Saint-Lazare": r"LAZARE",
    "La Défense": r"^(?:LA DEFENSE GRANDE ARCHE|ESPLANADE DE LA DEFENSE)$",
    "Châtelet - Les Halles": r"^CHATELET",
    "Gare de Lyon": r"^GARE DE LYON$",
    "Montparnasse": r"^MONTPARNASSE",
    "Gare du Nord": r"^GARE DU NORD$",
    "Gare de l'Est": r"^GARE DE L EST$",
    "Saint-Michel Notre-Dame": r"^SAINT MICHEL NOTRE DAME$",
    "République": r"^REPUBLIQUE$",
    "Bastille": r"^BASTILLE$",
}
ID_CHANGE = pd.Timestamp("2025-04-01")


def normalize(name):
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().upper()
    return re.sub(r"[^A-Z0-9]+", " ", name).strip()


def pole_zones():
    noms = pd.read_csv(os.path.join(OUT_DIR, "stations.csv"))
    noms["cle"] = noms["nom"].map(normalize)
    zones = {}
    for pole, rx in POLES.items():
        ids = noms.loc[noms["cle"].str.contains(rx), "id_zdc"].tolist()
        if not ids:
            raise ValueError(f"aucune zone d'arrêt pour le pôle {pole}")
        zones[pole] = ids
    return zones


def build_poles():
    s = pd.read_csv(os.path.join(OUT_DIR, "validations_stations.csv.gz"), parse_dates=["date"])
    frames = []
    for pole, ids in pole_zones().items():
        y = s[s["id_zdc"].isin(ids)].groupby("date")["validations"].sum()
        y = y.reindex(pd.date_range(s["date"].min(), s["date"].max(), freq="D"))
        frames.append(pd.DataFrame({"date": y.index, "pole": pole, "validations": y.to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def check_continuity(poles, reseau):
    """Pour chaque pôle, évolution des jours ouvrés entre les 8 semaines avant et après le
    changement d'identifiants, comparée à la même évolution un an plus tôt (pour neutraliser
    la saison : avril-mai est touristique). Une zone oubliée ou en double donnerait un écart
    de plusieurs dizaines de points."""
    def ratio(y, cut):
        wd = y[y.index.dayofweek < 5]
        before = wd[cut - pd.Timedelta(weeks=8):cut - pd.Timedelta(days=1)].median()
        after = wd[cut:cut + pd.Timedelta(weeks=8)].median()
        return after / before
    year_before = ID_CHANGE - pd.DateOffset(years=1)
    rows = []
    for pole, y in [("(réseau)", reseau)] + [(p, g.set_index("date")["validations"]) for p, g in poles.groupby("pole")]:
        r25, r24 = ratio(y, ID_CHANGE), ratio(y, year_before)
        rows.append({"pole": pole, "evolution_2025_%": round((r25 - 1) * 100, 1),
                     "meme_periode_2024_%": round((r24 - 1) * 100, 1),
                     "ecart_pts": round((r25 - r24) * 100, 1)})
    out = pd.DataFrame(rows)
    print(f"jours ouvrés, 8 semaines après / 8 semaines avant le {ID_CHANGE:%d/%m} (2025) et le {year_before:%d/%m} (2024)")
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    zones = pole_zones()
    for pole, ids in zones.items():
        print(f"{pole:26s} zones {ids}")
    poles = build_poles()
    poles.to_csv(os.path.join(OUT_DIR, "validations_poles.csv"), index=False, date_format="%Y-%m-%d")
    reseau = pd.read_csv(os.path.join(OUT_DIR, "validations_reseau.csv"), parse_dates=["date"]).set_index("date")["validations"]
    print()
    check_continuity(poles, reseau)
