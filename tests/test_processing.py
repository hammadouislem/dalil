"""Unit tests for the pure processing functions (no network, no model)."""

from __future__ import annotations

import math

import pytest

from dalil.ingest.heritage_portal import extract_description
from dalil.processing.chunking import ChunkParams, pack, split_sections
from dalil.processing.geo import haversine_km, point_in_ring


# ------------------------------------------------------------------------ geo
def test_haversine_known_distance() -> None:
    # Algiers -> Oran is ~ 355 km great-circle.
    d = haversine_km(36.7538, 3.0588, 35.6971, -0.6308)
    assert 340 < d < 370


def test_haversine_zero_and_symmetry() -> None:
    assert haversine_km(1, 2, 1, 2) == pytest.approx(0.0)
    assert haversine_km(30, 1, 31, 2) == pytest.approx(haversine_km(31, 2, 30, 1))


def test_point_in_ring_square_with_edges() -> None:
    sq = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    assert point_in_ring(5, 5, sq)
    assert not point_in_ring(15, 5, sq)
    assert not point_in_ring(5, -1, sq)


def test_point_in_ring_concave() -> None:
    # "U" shape: the notch (5, 8) is outside.
    u = [(0, 0), (10, 0), (10, 10), (7, 10), (7, 3), (3, 3), (3, 10), (0, 10), (0, 0)]
    assert point_in_ring(1, 8, u)
    assert not point_in_ring(5, 8, u)


# ------------------------------------------------------------------- chunking
WIKI = """Intro paragraph about the city.

== Comprendre ==
Some history.

=== Climat ===
Hot summers.

== Liens externes ==
http://spam.example

== Voir ==
The museum.
"""


def test_split_sections_paths_and_boilerplate() -> None:
    secs = dict(split_sections(WIKI, "X"))
    assert secs[""] == "Intro paragraph about the city."
    assert "Comprendre › Climat" in secs
    assert "Voir" in secs
    assert not any("Liens externes" in k for k in secs)


def test_pack_respects_budget_and_overlap() -> None:
    units = [" ".join(f"w{i}_{j}" for j in range(30)) for i in range(10)]  # 10 x 30 words
    p = ChunkParams(max_words=100, overlap_words=10, min_words=1)
    chunks = pack(units, p)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.split()) <= 100 + p.overlap_words
    # The last 10 words of chunk i open chunk i+1.
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    # No content is lost.
    joined = set(" ".join(chunks).split())
    assert all(w in joined for u in units for w in u.split())


def test_pack_single_small_unit() -> None:
    assert pack(["hello world"], ChunkParams(max_words=50, overlap_words=5)) == ["hello world"]


# ------------------------------------------------------------- heritage parse
def test_extract_description_drupal_body() -> None:
    html_page = (
        "<html><head><title>Casbah de Melouka | Cartes Patrimoine</title></head><body>"
        '<h1>Site banner</h1><div class="field field-name-body field-type-text"><div class="field-items">'
        '<div class="field-item even"><p>Classé en 1999.</p><p>Second &amp; last.</p>'
        "</div></div></div><div>nearby sites</div></body></html>")
    title, body = extract_description(html_page)
    assert title == "Casbah de Melouka"
    assert body.splitlines() == ["Classé en 1999.", "Second & last."]
    assert "nearby" not in body and math.isfinite(len(body))
