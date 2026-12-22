"""Verbalise data-dz structured records into French text "cards".

Tabular facts (coordinates, stars, water temperature, nearest airport...) are
invisible to a text retriever unless written as sentences. Each generator below
turns rows into :class:`Document` objects with templated, *non-hallucinated*
text: every sentence is a direct rendering of a field, and missing fields are
omitted rather than guessed.

Granularity choices:
* one card per named sight (attraction / historic / park / UNESCO / museum);
* one card per wilaya for long homogeneous lists (lodging, beaches, springs),
  so that "hotels in Djanet" retrieves one dense passage, not 40 tiny ones;
* one overview card per wilaya (climate normals, airports, highlights);
* one card per airport with its routes.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import mean
from typing import Any

from dalil.config import RAW_DIR
from dalil.processing.documents import Document
from dalil.processing.geo import WilayaIndex, haversine_km, wilaya_index

DZ = RAW_DIR / "datadz"
MONTHS_FR = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
             "septembre", "octobre", "novembre", "décembre")
NORMAL_YEARS = range(1991, 2021)  # WMO climate normal period

TYPE_FR: dict[str, str] = {
    "attraction": "attraction touristique", "tourist_attraction": "attraction touristique",
    "artwork": "œuvre d'art / sculpture publique", "museum": "musée", "viewpoint": "point de vue",
    "theme_park": "parc de loisirs", "zoo": "zoo", "cave": "grotte",
    "archaeological_site": "site archéologique", "memorial": "mémorial", "monument": "monument",
    "ruins": "ruines", "castle": "château / citadelle", "tomb": "tombeau / mausolée",
    "city_gate": "porte de ville", "fort": "fort", "national_park": "parc national",
    "nature_reserve": "réserve naturelle", "protected_area": "aire protégée",
    "hotel": "hôtel", "hostel": "auberge de jeunesse", "guest_house": "maison d'hôtes",
    "chalet": "chalet", "apartment": "appartement", "motel": "motel", "alpine_hut": "refuge",
    "camp_site": "camping", "source": "source thermale", "hammam": "hammam (station thermale)",
    "ain": "aïn (source)", "forage": "forage thermal",
    "protected-cultural-property": "bien culturel protégé", "museum-moudjahid": "musée du moudjahid",
    "theatre": "théâtre", "cultural-palace": "palais de la culture",
}
SIGHT_FILES = ("attractions", "historic", "parks")
# Placeholder names in OSM that carry no information.
_GENERIC = re.compile(r"^(musée|museum|monument|stèle|statue|ruines?|tombe?|memorial|"
                      r"plaque|sculpture|fontaine|nan|none)$", re.I)


def _load(rel: str) -> Any:
    return json.loads((DZ / rel).read_text(encoding="utf-8"))


def _licence(slug: str) -> str:
    meta = _load(f"{slug}/_meta.json")
    return f"{meta['licence']} — {meta['source']} via data-dz ({meta['page']})"


def _display_name(r: dict[str, Any]) -> str:
    return (r.get("name_fr") or r.get("name") or "").strip()


def _fmt_coord(lat: float, lon: float) -> str:
    return f"{lat:.4f}, {lon:.4f}"


class _Nearest:
    """Nearest-neighbour lookup over a small set of points (linear scan is fine: <700)."""

    def __init__(self, rows: list[dict[str, Any]], label_fn) -> None:
        self.rows = [r for r in rows if r.get("lat") is not None and r.get("lng") is not None]
        self.label_fn = label_fn

    def __call__(self, lat: float, lon: float) -> tuple[str, float] | None:
        if not self.rows:
            return None
        best = min(self.rows, key=lambda r: haversine_km(lat, lon, r["lat"], r["lng"]))
        return self.label_fn(best), haversine_km(lat, lon, best["lat"], best["lng"])


class CardBuilder:
    def __init__(self, wi: WilayaIndex | None = None) -> None:
        self.wi = wi or wilaya_index()
        self.airports: list[dict[str, Any]] = _load("aviation/airports.json")
        stations = [s for s in _load("ferroviaire/stations.json") if s.get("type") == "rail"]
        self.nearest_airport = _Nearest(
            self.airports, lambda a: f"{a['name']} ({a.get('iata') or a.get('icao') or a['id'].upper()})")
        self.nearest_station = _Nearest(stations, lambda s: f"gare de {s.get('name_fr') or s['name']}")

    # ----------------------------------------------------------------- helpers
    def _wilaya_phrase(self, code: str | None) -> str:
        name = self.wi.name(code)
        return f"wilaya de {name} ({code})" if name else "wilaya inconnue"

    def _access(self, lat: float, lon: float) -> str:
        parts: list[str] = []
        if (ap := self.nearest_airport(lat, lon)) is not None:
            parts.append(f"Aéroport le plus proche : {ap[0]}, à environ {ap[1]:.0f} km à vol d'oiseau.")
        if (st := self.nearest_station(lat, lon)) is not None and st[1] < 60:
            parts.append(f"Gare ferroviaire la plus proche : {st[0]}, à environ {st[1]:.0f} km.")
        return " ".join(parts)

    # ------------------------------------------------------------------ sights
    def sight_cards(self) -> Iterator[Document]:
        lic = _licence("tourisme")
        for fname in SIGHT_FILES:
            for r in _load(f"tourisme/{fname}.json"):
                name = _display_name(r)
                if len(name) < 3 or _GENERIC.match(name):
                    continue
                kind = r.get("type") or r.get("category") or ""
                lat, lon, code = r["lat"], r["lng"], r.get("wilaya_code")
                lines = [f"{name}" + (f" ({r['name_ar']})" if r.get("name_ar") and r["name_ar"] != name else "")
                         + f" est un(e) {TYPE_FR.get(kind, kind.replace('_', ' '))} situé(e) dans la "
                         f"{self._wilaya_phrase(code)}."]
                if r.get("description"):
                    lines.append(str(r["description"]))
                if r.get("heritage_status"):
                    lines.append(f"Statut patrimonial : {r['heritage_status']}.")
                lines.append(f"Coordonnées GPS : {_fmt_coord(lat, lon)}.")
                lines.append(self._access(lat, lon))
                yield Document(
                    doc_id=f"datadz:{r['id']}", source="datadz", lang="fr", title=name,
                    text="\n".join(x for x in lines if x), licence=lic, wilaya_code=code,
                    lat=lat, lon=lon, place_type=kind,
                    url=f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=15/{lat}/{lon}",
                    extra={"qid": (r.get("refs") or {}).get("wikidata")})

    def unesco_cards(self) -> Iterator[Document]:
        lic = _licence("patrimoine-unesco-algerie")
        for r in _load("patrimoine-unesco-algerie/inscriptions-unesco.json"):
            alias = f" ({r['nom_en']})" if r.get("nom_en") and r["nom_en"] != r["nom"] else ""
            lines = [f"{r['nom']}{alias} est inscrit(e) par l'UNESCO en {r['annee']} "
                     f"sur la {r['liste']} (catégorie : {r['categorie']})."]
            if r.get("wilayas"):
                lines.append(f"Localisation : wilaya(s) de {r['wilayas']}"
                             + (f" — {r['region']}." if r.get("region") else "."))
            if r.get("lat") is not None:
                lines.append(f"Coordonnées GPS : {_fmt_coord(r['lat'], r['lon'])}.")
                lines.append(self._access(r["lat"], r["lon"]))
            lines.append(f"Fiche officielle UNESCO : {r['url_unesco']}")
            # Multi-wilaya sites are encoded "01 · 53"; keep the first as primary.
            code = re.split(r"[,·]", r.get("codes_wilaya") or "")[0].strip() or None
            yield Document(
                doc_id=f"datadz:unesco:{r['identifiant_unesco']}", source="datadz", lang="fr",
                title=f"{r['nom']} (UNESCO)", text="\n".join(x for x in lines if x),
                url=r["url_unesco"], licence=lic, wilaya_code=code, lat=r.get("lat"), lon=r.get("lon"),
                place_type="unesco", extra={"qid": r.get("wikidata"), "unesco_type": r["type"]})

    # --------------------------------------------------------- per-wilaya lists
    def lodging_cards(self, max_items: int = 60) -> Iterator[Document]:
        lic = _licence("tourisme")
        by_w: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in _load("tourisme/lodging.json"):
            if _display_name(r):
                by_w[r.get("wilaya_code") or "??"].append(r)
        for code, rows in sorted(by_w.items()):
            # Most informative first: stars, then contact details.
            rows.sort(key=lambda r: (-(int(r["stars"]) if str(r.get("stars", "")).isdigit() else 0),
                                     -bool(r.get("phone")), _display_name(r)))
            counts = defaultdict(int)
            for r in rows:
                counts[TYPE_FR.get(r["type"], r["type"])] += 1
            head = (f"Hébergement dans la {self._wilaya_phrase(code)} : {len(rows)} établissements "
                    f"recensés sur OpenStreetMap ("
                    + ", ".join(f"{n} {t}" for t, n in sorted(counts.items(), key=lambda x: -x[1])) + ").")
            items = []
            for r in rows[:max_items]:
                bits = [_display_name(r), TYPE_FR.get(r["type"], r["type"])]
                if str(r.get("stars", "")).isdigit():
                    bits.append(f"{r['stars']} étoiles")
                for k in ("address", "phone", "website"):
                    if r.get(k):
                        bits.append(str(r[k]))
                items.append("- " + " ; ".join(bits))
            yield Document(
                doc_id=f"datadz:lodging:{code}", source="datadz", lang="fr",
                title=f"Où dormir — {self.wi.name(code) or code}",
                text=head + "\n" + "\n".join(items), licence=lic, wilaya_code=code,
                place_type="lodging-list", url="https://www.data-dz.com/datasets/tourisme")

    def beach_cards(self) -> Iterator[Document]:
        lic = _licence("plages")
        by_w: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in _load("plages/beaches.json"):
            name = r.get("name:fr") or r.get("nom_affiche") or r.get("name")
            if name:
                by_w[r["code_wilaya"]].append({**r, "_name": name})
        for code, rows in sorted(by_w.items()):
            items = []
            for r in sorted(rows, key=lambda r: r["_name"]):
                bits = [r["_name"]]
                if r.get("name:ar"):
                    bits.append(r["name:ar"])
                if r.get("supervised") == "yes" or r.get("lifeguard") == "yes":
                    bits.append("plage surveillée")
                bits.append(f"GPS {_fmt_coord(r['latitude'], r['longitude'])}")
                items.append("- " + " ; ".join(bits))
            yield Document(
                doc_id=f"datadz:beaches:{code}", source="datadz", lang="fr",
                title=f"Plages — {self.wi.name(code) or code}",
                text=f"Plages de la {self._wilaya_phrase(code)} ({len(rows)} plages nommées sur "
                     f"OpenStreetMap) :\n" + "\n".join(items),
                licence=lic, wilaya_code=code, place_type="beach-list",
                url="https://www.data-dz.com/datasets/plages")

    def thermal_cards(self) -> Iterator[Document]:
        lic = _licence("tourisme")
        by_w: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in _load("tourisme/thermal-springs.json"):
            by_w[r.get("wilaya_code") or "??"].append(r)
        for code, rows in sorted(by_w.items()):
            items = []
            for r in sorted(rows, key=lambda r: -(r.get("temperature_c") or 0)):
                bits = [r["name"].title(), TYPE_FR.get(r["type"], r["type"])]
                if r.get("temperature_c") is not None:
                    bits.append(f"eau à {r['temperature_c']} °C")
                if r.get("minerality"):
                    bits.append(f"eau {r['minerality'].lower()}")
                if r.get("commune"):
                    bits.append(f"commune de {r['commune'].title()}")
                items.append("- " + " ; ".join(bits))
            yield Document(
                doc_id=f"datadz:thermal:{code}", source="datadz", lang="fr",
                title=f"Sources thermales et hammams — {self.wi.name(code) or code}",
                text=f"Sources thermales de la {self._wilaya_phrase(code)} (inventaire ASAL, "
                     f"{len(rows)} sources) :\n" + "\n".join(items),
                licence=lic, wilaya_code=code, place_type="thermal-list",
                url="https://www.data-dz.com/datasets/tourisme")

    # ------------------------------------------------------------- airports
    def airport_cards(self) -> Iterator[Document]:
        lic = _licence("aviation")
        by_iata = {a.get("iata"): a for a in self.airports if a.get("iata")}
        routes: dict[str, set[str]] = defaultdict(set)
        for r in _load("aviation/routes.json"):
            if r.get("status") != "cancelled":
                routes[r["from"]].add(r["to"])
                routes[r["to"]].add(r["from"])
        for a in self.airports:
            iata = a.get("iata")
            lines = [f"{a['name']} ({a.get('name_en', '')}) — codes IATA {iata or 'n/d'}, "
                     f"OACI {a.get('icao') or 'n/d'} — {self._wilaya_phrase(a['wilaya_code'])}."]
            for k, label in (("address", "Adresse"), ("phone", "Téléphone"), ("website", "Site web")):
                if a.get(k):
                    lines.append(f"{label} : {a[k]}.")
            if iata and routes.get(iata):
                dom = sorted(by_iata[d]["name"] for d in routes[iata] if d in by_iata)
                intl = sorted(d for d in routes[iata] if d not in by_iata)
                if dom:
                    lines.append("Liaisons intérieures recensées vers : " + ", ".join(dom) + ".")
                if intl:
                    lines.append("Liaisons internationales recensées (codes IATA) : " + ", ".join(intl) + ".")
            yield Document(
                doc_id=f"datadz:airport:{a['id']}", source="datadz", lang="fr", title=a["name"],
                text="\n".join(lines), licence=lic, wilaya_code=a["wilaya_code"],
                lat=a["lat"], lon=a["lng"], place_type="airport",
                url="https://www.data-dz.com/datasets/aviation")

    # -------------------------------------------------------- wilaya overview
    def climate_normals(self) -> dict[str, list[tuple[float, float, float]]]:
        """code -> 12 x (mean Tmax, mean Tmin, mean days >= 35 °C) over 1991-2020."""
        acc: dict[tuple[str, int], list[tuple[float, float, float]]] = defaultdict(list)
        path = DZ / "temperatures-wilayas" / "temperatures-mensuelles.csv"
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if int(row["annee"]) in NORMAL_YEARS and row["tmax_moy"] and row["tmin_moy"]:
                    acc[(row["code_wilaya"], int(row["mois"]))].append(
                        (float(row["tmax_moy"]), float(row["tmin_moy"]), float(row["jours_35"] or 0)))
        out: dict[str, list[tuple[float, float, float]]] = {}
        for code in {c for c, _ in acc}:
            months = [acc.get((code, m)) for m in range(1, 13)]
            if all(months):
                out[code] = [tuple(mean(v[i] for v in ms) for i in range(3)) for ms in months]  # type: ignore[misc]
        return out

    def wilaya_cards(self) -> Iterator[Document]:
        normals = self.climate_normals()
        sights: dict[str, list[str]] = defaultdict(list)
        for fname in ("historic", "parks", "attractions"):
            for r in _load(f"tourisme/{fname}.json"):
                if (r.get("refs") or {}).get("wikidata") and _display_name(r):
                    sights[r.get("wilaya_code") or ""].append(_display_name(r))
        for code, w in sorted(self.wi.wilayas.items()):
            lines = [f"La wilaya de {w.name_fr} ({w.name_ar}, code {code}) est l'une des 69 wilayas d'Algérie."]
            if code in normals:
                n = normals[code]
                temps = "; ".join(f"{MONTHS_FR[i]} : max {n[i][0]:.0f} °C / min {n[i][1]:.0f} °C"
                                  for i in range(12))
                lines.append(f"Climat moyen 1991-2020 (réanalyse NASA POWER, au chef-lieu) — {temps}.")
                pleasant = [MONTHS_FR[i] for i in range(12) if 18 <= n[i][0] <= 30]
                hot = [MONTHS_FR[i] for i in range(12) if n[i][2] >= 10]
                if pleasant:
                    lines.append("Meilleure période pour visiter (mois aux températures les plus agréables, max moyen entre 18 et 30 °C) : "
                                 + ", ".join(pleasant) + ".")
                if hot:
                    lines.append("Mois de forte chaleur (au moins 10 jours à 35 °C ou plus en moyenne) : "
                                 + ", ".join(hot) + ".")
            aps = [a for a in self.airports if a["wilaya_code"] == code]
            if aps:
                lines.append("Aéroport(s) : " + ", ".join(
                    f"{a['name']} ({a.get('iata') or a.get('icao')})" for a in aps) + ".")
            if sights.get(code):
                lines.append("Sites notables recensés : " + ", ".join(sorted(set(sights[code]))[:25]) + ".")
            yield Document(
                doc_id=f"datadz:wilaya:{code}", source="datadz", lang="fr",
                title=f"Wilaya de {w.name_fr} — fiche pratique", text="\n".join(lines),
                licence=_licence("divisions-administratives") + " ; climat : "
                        + _licence("temperatures-wilayas"),
                wilaya_code=code, place_type="wilaya",
                url="https://www.data-dz.com/datasets/divisions-administratives")

    def all(self) -> Iterator[Document]:
        for gen in (self.wilaya_cards, self.unesco_cards, self.sight_cards, self.lodging_cards,
                    self.beach_cards, self.thermal_cards, self.airport_cards):
            yield from gen()


def build_cards(out_path: Path | None = None) -> list[Document]:
    docs = list(CardBuilder().all())
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for d in docs:
                fh.write(json.dumps(d.to_dict(), ensure_ascii=False) + "\n")
    return docs
