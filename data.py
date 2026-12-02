"""
Données de fréquentation du réseau ferré d'Île-de-France (métro, RER, Transilien, tram).

Source : Île-de-France Mobilités, jeu « Historique des données de validation sur le réseau ferré »
(un zip par an, nombre de validations par jour, par arrêt et par catégorie de titre).

    python data.py              # télécharge (une fois) puis construit les séries propres

Sorties dans data/processed/ :
    validations_reseau.csv      date, validations   (total du réseau par jour)
    validations_stations.csv.gz date, id_zdc, validations   (par zone d'arrêt et par jour)
    stations.csv                id_zdc, nom          (libellé le plus fréquent)
"""
import io
import json
import os
import re
import shutil
import ssl
import sys
import urllib.request
import zipfile

import certifi
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "raw")
INTERIM_DIR = os.path.join(ROOT, "data", "interim")
OUT_DIR = os.path.join(ROOT, "data", "processed")
API = ("https://data.iledefrance-mobilites.fr/api/explore/v2.1/catalog/datasets/"
       "histo-validations-reseau-ferre/records?limit=100")

# Pour protéger la vie privée, les petits comptages sont publiés sous la forme « Moins de 5 ».
# On les remplace par 2 : le milieu de l'intervalle 1..4 (arrondi), un choix documenté.
SMALL_COUNT_VALUE = 2


# ---------------------------------------------------------------------------
# Téléchargement
# ---------------------------------------------------------------------------
# Certificats racines de Mozilla (paquet certifi) plutôt que ceux de Windows : certains
# magasins Windows gardent une ancienne racine Let's Encrypt expirée, et Python refuse
# alors des sites pourtant valides. La vérification SSL reste complète.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def fetch(url, timeout=300):
    return urllib.request.urlopen(url, timeout=timeout, context=SSL_CONTEXT)


def list_yearly_files():
    with fetch(API, timeout=60) as r:
        records = json.load(r)["results"]
    files = {int(rec["annee"]): rec["reseau_ferre"]["url"] for rec in records}
    return dict(sorted(files.items()))


def _download(url, path, label):
    if not os.path.exists(path):
        print(f"téléchargement {label}...")
        with fetch(url) as r, open(path + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(path + ".part", path)
    return path


def download_raw():
    os.makedirs(RAW_DIR, exist_ok=True)
    return {year: _download(url, os.path.join(RAW_DIR, f"data-rf-{year}.zip"), str(year))
            for year, url in list_yearly_files().items()}


# L'année en cours n'est pas dans l'historique : IDFM la publie trimestre par trimestre, dans
# quatre jeux de données « 1er trimestre » ... « 4e trimestre » qui contiennent toujours le
# trimestre le plus récent (donc parfois celui de l'année précédente, déjà dans l'historique).
QUARTER_IDS = [f"validations-reseau-ferre-nombre-validations-par-jour-{q}-trimestre"
               for q in ("1er", "2eme", "3eme", "4eme")]


def download_quarters():
    base = API.split("/histo-validations")[0]
    paths = []
    for ds in QUARTER_IDS:
        with fetch(f"{base}/{ds}", timeout=60) as r:
            version = json.load(r)["metas"]["default"]["data_processed"][:10]
        # La date de mise à jour dans le nom : une nouvelle publication est retéléchargée
        path = os.path.join(RAW_DIR, f"{ds}_{version}.csv")
        paths.append(_download(f"{base}/{ds}/exports/csv?delimiter=%3B", path, ds))
    return paths


# ---------------------------------------------------------------------------
# Lecture d'un fichier (les formats changent selon les années)
# ---------------------------------------------------------------------------
# Variantes rencontrées dans les fichiers 2015-2025 :
#   séparateur ";" ou tabulation ; encodage UTF-8, UTF-8 avec BOM ou UTF-16 ;
#   identifiant d'arrêt ID_REFA_LDA, lda ou ID_ZDC ; dates 01/07/2019, 01/07/24 ou 2024-10-01 ;
#   fichiers .csv, .txt ou .xlsx (2025).
# "IDA" (1er trimestre 2026) : mêmes identifiants que ID_ZDC (vérifié : 724 zones communes avec le 2e trimestre)
COLUMN_ALIASES = {"ID_REFA_LDA": "ID_ZDC", "LDA": "ID_ZDC", "IDA": "ID_ZDC", "DATE": "JOUR"}
DATE_FORMATS = ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S")


def _decode(raw_bytes):
    if raw_bytes[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw_bytes.decode("utf-16")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw_bytes.decode("latin-1")


def _parse_dates(jour):
    """Essaie chaque format connu et garde celui qui reconnaît le plus de dates."""
    sample = jour.iloc[:: max(1, len(jour) // 1000)]
    best = max(DATE_FORMATS, key=lambda f: pd.to_datetime(sample, format=f, errors="coerce").notna().mean())
    return pd.to_datetime(jour, format=best, errors="coerce")


def _read_table(raw_bytes, name):
    if name.lower().endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(raw_bytes), dtype=str).fillna("")
    text = _decode(raw_bytes)
    sep = "\t" if text.split("\n", 1)[0].count("\t") >= 3 else ";"
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)


def read_nb_file(raw_bytes, name):
    """Lit un fichier *_NB_FER.* et renvoie un DataFrame normalisé + un diagnostic."""
    df = _read_table(raw_bytes, name)
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.rename(columns=COLUMN_ALIASES)

    date = _parse_dates(df["JOUR"].astype(str).str.strip())

    # Comptages : entiers, ou « Moins de 5 »
    nb_raw = df["NB_VALD"].astype(str).str.strip()
    small = nb_raw.str.lower().str.startswith("moins")
    # 2024 T3 écrit les milliers avec une espace (parfois insécable) : "2 093" -> 2093
    nb = pd.to_numeric(nb_raw.str.replace(r"\s", "", regex=True), errors="coerce")
    nb[small] = SMALL_COUNT_VALUE

    # Zone d'arrêt : "71379", "71379.0" ou vide
    zdc = pd.to_numeric(df["ID_ZDC"].str.strip(), errors="coerce")

    out = pd.DataFrame({
        "date": date,
        "id_zdc": zdc,
        "nom": df["LIBELLE_ARRET"].str.strip(),
        "categorie": df["CATEGORIE_TITRE"].str.strip().str.upper(),
        "validations": nb,
    })
    diag = {
        "fichier": name,
        "lignes": len(out),
        "debut": out["date"].min(),
        "fin": out["date"].max(),
        "dates_invalides": int(out["date"].isna().sum()),
        "moins_de_5": int(small.sum()),
        "comptages_invalides": int((out["validations"].isna() & ~small).sum()),
        "zdc_manquante": int(out["id_zdc"].isna().sum()),
        "exemples_invalides": nb_raw[out["validations"].isna() & ~small].unique()[:3].tolist(),
    }
    return out, diag


def read_all(paths, quarter_paths=()):
    """Lit chaque fichier et l'agrège tout de suite par (jour, zone d'arrêt, libellé) :
    garder les ~20 millions de lignes brutes en mémoire demanderait plusieurs Go.
    Historique annuel d'abord, puis les trimestres récents."""
    sources = []
    for year, path in paths.items():
        with zipfile.ZipFile(path) as z:
            # Le zip 2020 contient aussi les zips 2015-2019 : on ne lit que les fichiers NB_FER
            # posés directement dedans. Attention aux noms du type "2023_S1_NB_FER .txt".
            names = sorted(n for n in z.namelist() if re.search(r"NB_FER\s*\.(txt|csv|xlsx)$", n, re.I))
            sources += [(os.path.basename(n), (lambda p=path, n=n: zipfile.ZipFile(p).read(n))) for n in names]
    for path in quarter_paths:
        sources.append((os.path.basename(path), (lambda p=path: open(p, "rb").read())))

    frames, diags, seen_dates = [], [], set()
    for name, read_bytes in sources:
        agg, diag = _read_aggregated(name, read_bytes)
        # Si deux fichiers couvrent le même jour, on garde le premier lu
        dates = set(agg["date"].unique())
        overlap = dates & seen_dates
        diag["jours_deja_vus"] = len(overlap)
        if overlap:
            agg = agg[~agg["date"].isin(overlap)]
        seen_dates |= dates
        frames.append(agg)
        diags.append(diag)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(diags)


def _read_aggregated(name, read_bytes):
    """Lecture + agrégation d'un fichier, mise en cache dans data/interim/ (les .xlsx de
    2025 prennent plusieurs minutes à lire). Supprimer data/interim/ pour tout relire."""
    cache = os.path.join(INTERIM_DIR, re.sub(r"\W+", "_", name) + f"_v{SMALL_COUNT_VALUE}.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    df, diag = read_nb_file(read_bytes(), name)
    df = df.dropna(subset=["date", "validations"])
    df["id_zdc"] = df["id_zdc"].fillna(-1).astype(np.int64)  # -1 : zone inconnue
    agg = df.groupby(["date", "id_zdc", "nom"], as_index=False)["validations"].sum()
    os.makedirs(INTERIM_DIR, exist_ok=True)
    pd.to_pickle((agg, diag), cache)
    return agg, diag


# ---------------------------------------------------------------------------
# Construction des séries
# ---------------------------------------------------------------------------
def build(agg):
    reseau = agg.groupby("date", as_index=False)["validations"].sum()
    # Jours absents des fichiers : on les rend explicites (NaN) plutôt que de les sauter
    full = pd.DataFrame({"date": pd.date_range(reseau["date"].min(), reseau["date"].max(), freq="D")})
    reseau = full.merge(reseau, on="date", how="left")

    known = agg[agg["id_zdc"] >= 0]
    stations = known.groupby(["date", "id_zdc"], as_index=False)["validations"].sum()
    # Libellé retenu : celui qui porte le plus de validations pour cette zone d'arrêt
    noms = (known.groupby(["id_zdc", "nom"])["validations"].sum().reset_index()
            .sort_values("validations", ascending=False)
            .drop_duplicates("id_zdc")[["id_zdc", "nom"]].sort_values("id_zdc"))
    print(f"validations sans zone d'arrêt (comptées dans le réseau seulement) : "
          f"{agg.loc[agg['id_zdc'] < 0, 'validations'].sum():,.0f}")
    return reseau, stations, noms


def main():
    paths = download_raw()
    agg, diags = read_all(paths, download_quarters())
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(diags.to_string(index=False))
    reseau, stations, noms = build(agg)

    os.makedirs(OUT_DIR, exist_ok=True)
    reseau.to_csv(os.path.join(OUT_DIR, "validations_reseau.csv"), index=False, date_format="%Y-%m-%d")
    stations.to_csv(os.path.join(OUT_DIR, "validations_stations.csv.gz"), index=False, date_format="%Y-%m-%d")
    noms.to_csv(os.path.join(OUT_DIR, "stations.csv"), index=False)

    manquants = reseau[reseau["validations"].isna()]["date"]
    print(f"\nréseau : {reseau['date'].min():%Y-%m-%d} -> {reseau['date'].max():%Y-%m-%d}, "
          f"{len(reseau)} jours dont {len(manquants)} absents des fichiers")
    if len(manquants):
        print("jours absents :", ", ".join(manquants.dt.strftime("%Y-%m-%d").tolist()[:30]))
    print(f"stations : {stations['id_zdc'].nunique()} zones d'arrêt")


if __name__ == "__main__":
    sys.exit(main())
