"""Common document schema shared by every corpus source."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    """A retrievable unit before chunking.

    ``text`` may contain MediaWiki-style headings (``== Section ==``), which the
    chunker uses as hard boundaries.
    """

    doc_id: str
    source: str  # wikivoyage | wikipedia | heritage | datadz
    lang: str  # fr | en | ar
    title: str
    text: str
    url: str | None = None
    licence: str | None = None
    wilaya_code: str | None = None
    lat: float | None = None
    lon: float | None = None
    image: str | None = None
    place_type: str | None = None  # e.g. archaeological_site, wilaya, lodging-list
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    """A passage that is embedded and indexed. ``text`` starts with a context header."""

    chunk_id: str
    doc_id: str
    source: str
    lang: str
    title: str
    section: str
    text: str
    url: str | None
    licence: str | None
    wilaya_code: str | None
    wilaya: str | None
    lat: float | None
    lon: float | None
    image: str | None
    place_type: str | None
    n_words: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
