"""Central configuration: paths, network settings and corpus scope.

Everything that controls *what* goes into the knowledge base lives here so that
a run is fully described by this file + the git commit (reproducibility).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

# Wikimedia asks API clients to send a descriptive User-Agent.
USER_AGENT: str = "DalilRAG/0.1 (university NLP coursework; Algerian tourism chatbot)"
HTTP_TIMEOUT_S: float = 60.0
HTTP_MAX_RETRIES: int = 4

DATADZ_API: str = "https://api.data-dz.com/v1"


@dataclass(frozen=True)
class DataDzFile:
    """One file of a data-dz dataset to download."""

    slug: str
    file: str
    fmt: str = "json"  # json | csv | geojson
    purpose: str = ""


# Only what the chatbot actually uses. Daily temperatures (36 MB) are skipped:
# monthly means are enough for "best time to visit" answers.
DATADZ_FILES: tuple[DataDzFile, ...] = (
    DataDzFile("tourisme", "attractions", purpose="POIs: museums, viewpoints, attractions"),
    DataDzFile("tourisme", "historic", purpose="POIs: archaeological / historic sites"),
    DataDzFile("tourisme", "lodging", purpose="POIs: hotels, hostels, campsites"),
    DataDzFile("tourisme", "parks", purpose="POIs: national parks / protected areas"),
    DataDzFile("tourisme", "thermal-springs", purpose="POIs: hammams / thermal springs"),
    DataDzFile("culture", "culture", purpose="Heritage sites, museums, theatres"),
    DataDzFile("patrimoine-unesco-algerie", "inscriptions-unesco", purpose="UNESCO inscriptions"),
    DataDzFile("plages", "beaches", purpose="Beaches"),
    DataDzFile("aviation", "airports", purpose="Airports (getting there)"),
    DataDzFile("aviation", "routes", purpose="Domestic/international air routes"),
    DataDzFile("ferroviaire", "stations", purpose="Rail / tram / metro stations"),
    # gares-routieres is flagged "not_redistributable" by data-dz (HTTP 403): excluded.
    DataDzFile("divisions-administratives", "wilayas", purpose="Wilaya names FR/AR + centroids"),
    DataDzFile("divisions-administratives", "communes", fmt="geojson",
               purpose="Commune points: wilaya capital coordinates for weather"),
    DataDzFile("divisions-administratives", "wilaya-boundaries", fmt="geojson",
               purpose="Wilaya polygons: point-in-polygon tagging of wiki pages"),
    DataDzFile("temperatures-wilayas", "temperatures-mensuelles", fmt="csv",
               purpose="Monthly climate per wilaya (best time to visit)"),
)


@dataclass(frozen=True)
class WikiSource:
    """A Wikimedia wiki to crawl from a root category."""

    host: str
    lang: str
    root_category: str
    max_depth: int = 4


WIKIVOYAGE_SOURCES: tuple[WikiSource, ...] = (
    WikiSource("fr.wikivoyage.org", "fr", "Catégorie:Algérie"),
    WikiSource("en.wikivoyage.org", "en", "Category:Algeria"),
)


@dataclass(frozen=True)
class CorpusScope:
    """Knobs for the Wikipedia part of the corpus."""

    wikipedia_langs: tuple[str, ...] = ("fr", "en", "ar")
    # Hand-picked overview articles that POI linking would not reach.
    seed_titles_fr: tuple[str, ...] = field(default_factory=lambda: (
        "Tourisme en Algérie", "Cuisine algérienne", "Liste du patrimoine mondial en Algérie",
        "Parcs nationaux d'Algérie", "Sahara algérien", "Hoggar", "Tassili n'Ajjer", "Assekrem",
        "Casbah d'Alger", "Timgad", "Djémila", "Tipaza (site archéologique)", "Vallée du M'Zab",
        "Kalâa des Béni Hammad", "Ghardaïa", "Djanet", "Tamanrasset", "Timimoun", "Taghit",
        "Constantine (Algérie)", "Oran", "Tlemcen", "Béjaïa", "Annaba", "Alger",
        "Jijel", "Kabylie", "Aurès", "Parc national du Djurdjura", "Parc national d'El Kala",
        "Musique algérienne", "Raï", "Chaâbi algérien", "Malouf", "Couscous",
        "Transport en Algérie", "Visa algérien", "Dinar algérien", "Fêtes et jours fériés en Algérie",
        "Climat de l'Algérie", "Wilayas d'Algérie",
    ))


SCOPE = CorpusScope()
