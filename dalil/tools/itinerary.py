"""Grounded itinerary planner.

The *structure* of the plan is computed deterministically from the knowledge
base; the LLM only verbalises it. This prevents the classic failure of LLM trip
planners: inventing places or impossible routes.

Algorithm
---------
1. Region = wilayas named in the question; if none, the wilayas of the top
   retrieved passages (majority vote).
2. Candidates = documents with coordinates in that region, scored by
   type prior (UNESCO > encyclopaedic article > curated sight > heritage)
   + notability (log #chunks of the article)
   + relevance (presence in the hybrid retrieval results for the query).
3. Pick ``stops_per_day * days`` stops, removing near-duplicates (< 1 km).
4. Order with a nearest-neighbour tour starting from the wilaya capital
   (the classic TSP construction heuristic; optimal tours are unnecessary for
   <= 30 stops), then cut into consecutive days.

Distances are great-circle ("à vol d'oiseau"): road distances are not in the
data and the plan says so explicitly.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from dalil.processing.geo import haversine_km

TYPE_PRIOR: dict[str, float] = {
    "unesco": 3.0, "article": 2.0, "national_park": 2.0, "archaeological_site": 1.6, "museum": 1.4,
    "castle": 1.3, "viewpoint": 1.3, "cave": 1.3, "ruins": 1.2, "fort": 1.2, "city_gate": 1.0,
    "monument": 0.9, "protected-cultural-property": 1.1, "nature_reserve": 1.4, "protected_area": 1.0,
    "attraction": 0.8, "tomb": 0.8, "zoo": 0.6, "theme_park": 0.5,
}
EXCLUDED = {"memorial", "artwork", "wilaya", "lodging-list", "beach-list", "thermal-list",
            "airport", "weather", "theatre", "library", "cultural-directorate", "cultural-house"}
# Placeholder names that say nothing about the place.
GENERIC_NAME = re.compile(r"^(?:(?:important|ancient|old|grand|petit|ancien)\s+)?(archa?eolog\w* site|site arch[ée]ologique|ruins?|ruines?|rock arch|arch|"
                          r"monument|tomb|tombe|fort|museum|mus[ée]e|viewpoint|point de vue)$", re.I)
# Cultural/geographic regions described by seed articles: destinations, not stops.
REGION_TITLES = frozenset({"kabylie", "aurès", "aures", "sahara algérien", "atlas saharien", "tell",
                           "hauts plateaux", "mzab", "vallée du m'zab"})
MAX_RADIUS_KM = 250.0  # stops farther than this from the start are not day-trippable


@dataclass
class Stop:
    name: str
    lat: float
    lon: float
    wilaya: str | None
    doc_id: str
    chunk: dict[str, Any]
    score: float
    km_from_prev: float = 0.0
    includes: list[str] = field(default_factory=list)  # merged sub-sites (e.g. Timgad's forum)


@dataclass
class Itinerary:
    days: list[list[Stop]]
    start: tuple[str, float, float]
    region: list[str]
    notes: list[str] = field(default_factory=list)

    def to_prompt(self) -> str:
        lines = [f"Départ : {self.start[0]}. Région : {', '.join(self.region)}."]
        for i, day in enumerate(self.days, 1):
            lines.append(f"Jour {i} :")
            for s in day:
                inc = f" [comprend : {', '.join(s.includes[:5])}]" if s.includes else ""
                lines.append(f"  - {s.name} ({s.wilaya}){inc} — ≈{s.km_from_prev:.0f} km à vol d'oiseau "
                             "depuis l'étape précédente")
        lines += self.notes
        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        return {"start": {"name": self.start[0], "lat": self.start[1], "lon": self.start[2]},
                "region": self.region, "notes": self.notes,
                "days": [[{"name": s.name, "lat": s.lat, "lon": s.lon, "wilaya": s.wilaya,
                           "doc_id": s.doc_id, "includes": s.includes, "url": s.chunk.get("url"), "image": s.chunk.get("image"),
                           "km_from_prev": round(s.km_from_prev)} for s in day] for day in self.days]}


def _candidates(chunks: list[dict[str, Any]], region: set[str],
                relevant_docs: set[str], overview_titles: frozenset[str] = frozenset()) -> list[Stop]:
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        if c.get("wilaya_code") in region and c.get("lat") is not None:
            by_doc[c["doc_id"]].append(c)
    out = []
    for doc_id, cs in by_doc.items():
        first = cs[0]
        ptype = first.get("place_type") or ""
        # City / region overview pages are destinations, not stops.
        if ptype in EXCLUDED or first["source"] == "wikivoyage" or first["title"].lower() in overview_titles                 or first["title"].lower() in REGION_TITLES:
            continue
        if GENERIC_NAME.match(first["title"].strip()) or "patrimoine culturel immatériel" in first["text"]:
            continue  # unnamed placeholders and intangible heritage (a ritual is not a stop)
        prior = TYPE_PRIOR.get(ptype, 0.7)
        score = prior + 0.5 * math.log1p(len(cs)) + (0.75 if doc_id in relevant_docs else 0.0)
        out.append(Stop(first["title"].replace(" (UNESCO)", ""), first["lat"], first["lon"],
                        first.get("wilaya"), doc_id, first, score))
    return sorted(out, key=lambda s: -s.score)


def _name_tokens(name: str) -> set[str]:
    from dalil.rag.text import tokenize
    return set(tokenize(name))


def _same_name(a: str, b: str) -> bool:
    """Same place under two spellings ("Parc culturel du Tassili" vs "... du Tassili N'Ajjer")."""
    ta, tb = _name_tokens(a), _name_tokens(b)
    if not ta or not tb:
        return False
    return ta <= tb or tb <= ta or len(ta & tb) / len(ta | tb) >= 0.6


def _dedupe(stops: list[Stop], min_km: float = 3.0) -> list[Stop]:
    """Merge stops closer than ``min_km`` (or same name) into the higher-scored one.

    Archaeological complexes are described by many articles (Timgad: forum,
    theatre, baths...); they form a single visit, listed under ``includes``.
    """
    kept: list[Stop] = []
    for s in stops:  # stops are sorted by score, so the first seen wins
        host = next((k for k in kept if _same_name(s.name, k.name)
                     or haversine_km(s.lat, s.lon, k.lat, k.lon) < min_km), None)
        if host is None:
            kept.append(s)
        elif s.name.lower() != host.name.lower() and s.name not in host.includes:
            host.includes.append(s.name)
    return kept


def _path_km(start: tuple[float, float], tour: list[Stop]) -> float:
    pts = [start, *((s.lat, s.lon) for s in tour)]
    return sum(haversine_km(*pts[i], *pts[i + 1]) for i in range(len(pts) - 1))


def two_opt(start: tuple[float, float], tour: list[Stop], max_rounds: int = 20) -> list[Stop]:
    """2-opt local search (Croes, 1958) on an open path with a fixed start:
    reverse any segment whose reversal shortens the path, until no improvement.
    Removes the self-crossings typical of nearest-neighbour tours. O(n^2) per round."""
    best, best_len = tour[:], _path_km(start, tour)
    for _ in range(max_rounds):
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                cand_len = _path_km(start, cand)
                if cand_len < best_len - 1e-6:
                    best, best_len, improved = cand, cand_len, True
        if not improved:
            break
    return best


def nearest_neighbour_tour(start: tuple[float, float], stops: list[Stop]) -> list[Stop]:
    """Nearest-neighbour construction, refined by 2-opt; sets ``km_from_prev``."""
    tour, left = [], stops[:]
    cur = start
    while left:
        nxt = min(left, key=lambda s: haversine_km(cur[0], cur[1], s.lat, s.lon))
        tour.append(nxt)
        left.remove(nxt)
        cur = (nxt.lat, nxt.lon)
    tour = two_opt(start, tour)
    prev = start
    for s in tour:
        s.km_from_prev = haversine_km(prev[0], prev[1], s.lat, s.lon)
        prev = (s.lat, s.lon)
    return tour


def plan_itinerary(chunks: list[dict[str, Any]], days: int, region: set[str],
                   relevant_hits: list[dict[str, Any]], capital_of, wilaya_name,
                   stops_per_day: int = 3) -> Itinerary | None:
    """Build an itinerary; ``capital_of(code)->(lat,lon)``, ``wilaya_name(code)->str``."""
    if not region:
        votes = Counter(h["wilaya_code"] for h in relevant_hits if h.get("wilaya_code"))
        region = {c for c, _ in votes.most_common(1)}
    if not region:
        return None
    relevant = {h["doc_id"] for h in relevant_hits}
    overview = frozenset(n.lower() for c in region for n in (wilaya_name(c), f"wilaya de {wilaya_name(c)}"))
    cands = _dedupe(_candidates(chunks, region, relevant, overview))
    if not cands:
        return None
    start_code = sorted(region)[0]
    lat, lon = capital_of(start_code)
    reachable = [c for c in cands if haversine_km(lat, lon, c.lat, c.lon) <= MAX_RADIUS_KM]
    n_far = len(cands) - len(reachable)
    chosen = reachable[:days * stops_per_day]
    tour = nearest_neighbour_tour((lat, lon), chosen)
    per_day = max(1, math.ceil(len(tour) / days))
    split = [tour[i:i + per_day] for i in range(0, len(tour), per_day)]
    notes = ["Distances à vol d'oiseau : prévoir davantage par la route."]
    if n_far:
        notes.append(f"{n_far} site(s) à plus de {MAX_RADIUS_KM:.0f} km du point de départ ont été écartés "
                     "(expédition à organiser avec une agence locale).")
    if len(chosen) < days * stops_per_day:
        notes.append(f"Seulement {len(chosen)} étapes trouvées dans la base pour cette région.")
    return Itinerary(split, (f"{wilaya_name(start_code)} (chef-lieu)", lat, lon),
                     [wilaya_name(c) for c in sorted(region)], notes)
