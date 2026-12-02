"""
Calendrier français : jours fériés (calculés), ponts, vacances scolaires de la zone C (Paris).

Les jours fériés sont calculés ici sans bibliothèque : les dates fixes, plus celles qui
dépendent de Pâques (lundi de Pâques, Ascension, lundi de Pentecôte).
Les vacances scolaires viennent de l'API du ministère de l'Éducation nationale (depuis
l'année scolaire 2017-2018), mises en cache dans data/raw/.
"""
import datetime as dt
import json
import os

import pandas as pd

from data import RAW_DIR, fetch

SCHOOL_API = ("https://data.education.gouv.fr/api/explore/v2.1/catalog/datasets/fr-en-calendrier-scolaire/"
              "records?select=description,start_date,end_date,population,annee_scolaire"
              "&where=zones%3D%22Zone%20C%22%20and%20location%3D%22Paris%22&order_by=start_date&limit=100")
SCHOOL_CACHE = os.path.join(RAW_DIR, "vacances_zone_c.json")
SCHOOL_DATA_START = pd.Timestamp("2017-09-01")  # avant cette date, l'API n'a pas les vacances


def easter(year):
    """Dimanche de Pâques (calendrier grégorien), algorithme de Meeus/Jones/Butcher."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return dt.date(year, month, day)


def public_holidays(year):
    p = easter(year)
    return {
        dt.date(year, 1, 1): "Jour de l'an",
        p + dt.timedelta(days=1): "Lundi de Pâques",
        dt.date(year, 5, 1): "Fête du Travail",
        dt.date(year, 5, 8): "Victoire 1945",
        p + dt.timedelta(days=39): "Ascension",
        p + dt.timedelta(days=50): "Lundi de Pentecôte",
        dt.date(year, 7, 14): "Fête nationale",
        dt.date(year, 8, 15): "Assomption",
        dt.date(year, 11, 1): "Toussaint",
        dt.date(year, 11, 11): "Armistice",
        dt.date(year, 12, 25): "Noël",
    }


def school_holidays():
    """Liste de (premier jour, jour de reprise exclu, nom) en dates locales de Paris."""
    if not os.path.exists(SCHOOL_CACHE):
        with fetch(SCHOOL_API, timeout=60) as r:
            records = json.load(r)["results"]
        os.makedirs(RAW_DIR, exist_ok=True)
        with open(SCHOOL_CACHE, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=1)
    with open(SCHOOL_CACHE, encoding="utf-8") as f:
        records = json.load(f)

    periods = set()
    for rec in records:
        if rec.get("population") not in ("-", "Élèves", None):
            continue  # on ignore les dates propres aux enseignants
        # L'API donne des instants UTC (minuit à Paris = 22h ou 23h UTC la veille)
        start = pd.Timestamp(rec["start_date"]).tz_convert("Europe/Paris").date()
        end = pd.Timestamp(rec["end_date"]).tz_convert("Europe/Paris").date()
        if end > start:  # "Début des vacances d'été" seul n'a pas de fin : ignoré
            periods.add((start, end, rec["description"]))
    return sorted(periods)


def build_calendar(dates):
    """Une ligne par date : jour de semaine, férié, pont, vacances scolaires."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    holidays = {}
    for year in range(dates.min().year - 1, dates.max().year + 2):
        holidays.update(public_holidays(year))

    cal = pd.DataFrame(index=dates)
    days = [d.date() for d in dates]
    cal["jour_semaine"] = dates.dayofweek  # 0 = lundi
    cal["ferie"] = [d in holidays for d in days]
    cal["nom_ferie"] = [holidays.get(d, "") for d in days]
    # Pont : un lundi avant un mardi férié, ou un vendredi après un jeudi férié
    cal["pont"] = [
        (d.weekday() == 0 and d + dt.timedelta(days=1) in holidays)
        or (d.weekday() == 4 and d - dt.timedelta(days=1) in holidays)
        for d in days
    ]

    vac = pd.Series("", index=dates)
    for start, end, name in school_holidays():
        vac[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))] = name
    cal["vacances"] = vac != ""
    cal["nom_vacances"] = vac
    cal["vacances_connues"] = dates >= SCHOOL_DATA_START

    ev = pd.Series("", index=dates)
    for name, start, end in special_events(dates.min().year, dates.max().year):
        ev[(dates >= start) & (dates <= end)] = name
    cal["evenement"] = ev
    return cal


def special_events(first_year, last_year):
    """Événements connus longtemps à l'avance et dont la date est certaine.
    (Les grèves, annoncées quelques jours avant seulement, n'en font pas partie.)"""
    events = [("Fête de la musique", pd.Timestamp(y, 6, 21), pd.Timestamp(y, 6, 21))
              for y in range(first_year, last_year + 1)]
    events += [
        ("Jeux olympiques", pd.Timestamp("2024-07-26"), pd.Timestamp("2024-08-11")),
        ("Jeux paralympiques", pd.Timestamp("2024-08-28"), pd.Timestamp("2024-09-08")),
    ]
    return events


if __name__ == "__main__":
    # Vérifications sur des dates connues
    assert easter(2024) == dt.date(2024, 3, 31) and easter(2025) == dt.date(2025, 4, 20)
    assert easter(2019) == dt.date(2019, 4, 21) and easter(2038) == dt.date(2038, 4, 25)
    cal = build_calendar(pd.date_range("2024-01-01", "2024-12-31"))
    print(cal[cal["ferie"] | cal["pont"]][["nom_ferie", "pont"]].to_string())
    print(cal.groupby("nom_vacances").apply(lambda g: f"{g.index.min():%d/%m} -> {g.index.max():%d/%m}",
                                            include_groups=False).to_string())
