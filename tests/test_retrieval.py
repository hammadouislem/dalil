"""Tests for retrieval logic that does not need a model download."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from dalil.rag.retriever import WilayaDetector, rrf
from dalil.rag.text import normalize, tokenize


def test_normalize_latin_accents_and_apostrophes() -> None:
    assert normalize("Béjaïa") == "bejaia"
    assert normalize("Tassili n’Ajjer") == "tassili n'ajjer"


def test_normalize_arabic_variants() -> None:
    # alef with hamza -> bare alef, ta marbuta -> ha, diacritics removed
    assert normalize("أَدْرَار") == "ادرار"
    assert normalize("بجاية") == normalize("بجايه")


def test_tokenize_drops_stopwords_keeps_digits() -> None:
    toks = tokenize("Le musée de Timgad est ouvert en 2024 et le 1")
    assert toks == ["musee", "timgad", "ouvert", "2024", "1"]


def test_rrf_prefers_consensus() -> None:
    a = ["x", "y", "z"]
    b = ["y", "x", "w"]
    s = rrf([a, b], k=60)
    # x and y appear in both lists, so they outrank z and w which appear once.
    assert min(s["x"], s["y"]) > max(s["z"], s["w"])
    assert s["x"] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_single_list_preserves_order() -> None:
    s = rrf([["a", "b", "c"]])
    assert sorted(s, key=lambda k: -s[k]) == ["a", "b", "c"]


@dataclass
class _W:
    name_fr: str
    name_en: str
    name_ar: str


def test_wilaya_detector_multilingual() -> None:
    det = WilayaDetector({
        "06": _W("Béjaïa", "Bejaia", "بجاية"),
        "56": _W("Djanet", "Djanet", "جانت"),
        "16": _W("Alger", "Algiers", "الجزائر"),
    })
    assert det("Que visiter à Bejaia ?") == {"06"}
    assert det("wach kayen f bgayet") == {"06"}  # Darija alias
    assert det("أفضل وقت لزيارة جانت") == {"56"}
    assert det("trip from Algiers to Djanet") == {"16", "56"}
    assert det("best couscous recipe") == set()
