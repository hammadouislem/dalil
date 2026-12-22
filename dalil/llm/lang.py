"""Lightweight language identification for fr / en / ar / Darija (Arabizi).

Generic language-ID models (fastText lid.176, CLD3) have no label for Algerian
Darija written in Latin script ("Arabizi"), and misclassify it as French or
English. We only need four classes, so a transparent heuristic is enough:

* Arabic script ratio > 0.5            -> "ar" (MSA or Darija in Arabic script;
                                           the LLM mirrors the user's register)
* Arabizi cues (digits used as letters: 3=ع, 7=ح, 9=ق; frequent Darija words)
                                        -> "darija"
* French vs English by stop-word votes -> "fr" / "en"
"""

from __future__ import annotations

import re

_AR = re.compile(r"[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-zÀ-ÿ]")
_WORD = re.compile(r"[a-zà-ÿ0-9']+")
_ARABIZI_DIGIT = re.compile(r"[a-z][379][a-z]|^[379][a-z]|[a-z][379]$")

DARIJA_WORDS = frozenset("""
wach wech wesh kifach kifech kifah kach kayen kayn makach mazal win wine wein chkoun chkon
chhal ch7al chehal 3lach 3lah bach bech rani raki rana rahou rahi nheb n7ab n7eb habit nrouh
nroho rouh yaatik y3tik saha sa7a bezaf bzaf chwiya chwia kima ki hna lhih lhna mlih mli7 zin
dork derk drk ghodwa ghedwa elbareh lbare7 sbah lila wlad bled blad blasa blassa trig triq
khouya khoya khti sahbi bark berk yak wahed wa7ed zouj tlata mchit nmchi nemchi ndir dir
dirli ana nta nti ntouma howa hiya lazem lazm 3andi 3andek andek fin fein ida ila wela wla
kho lkhou mlih makla ftour 3cha b7ar bhar lb7ar sahra s7ra jbel jbal
""".split())
FRENCH_WORDS = frozenset("""
le la les des du de un une est et en au aux pour que qui quoi quel quelle quels quelles
dans sur avec comment où ou meilleur meilleure visiter voir faire aller je tu il nous vous
mon ma mes ce cette ces plage plages quand combien prix hôtel
""".split())
ENGLISH_WORDS = frozenset("""
the a an is are and in on to for of what which where when how best visit see do go
i you we my can should there with from get trip things beach beaches hotel
""".split())


def detect_lang(text: str) -> str:
    """Return one of "ar", "darija", "fr", "en" (default "fr")."""
    n_ar, n_lat = len(_AR.findall(text)), len(_LATIN.findall(text))
    if n_ar and n_ar >= n_lat:
        return "ar"
    words = _WORD.findall(text.lower())
    if not words:
        return "fr"
    darija = sum(w in DARIJA_WORDS for w in words) + 2 * sum(bool(_ARABIZI_DIGIT.search(w)) for w in words)
    fr = sum(w in FRENCH_WORDS for w in words)
    en = sum(w in ENGLISH_WORDS for w in words)
    if darija >= 2 or (darija >= 1 and darija >= max(fr, en)):
        return "darija"
    if en > fr:
        return "en"
    return "fr"


LANG_NAMES: dict[str, str] = {
    "fr": "French", "en": "English", "ar": "Arabic",
    "darija": "Algerian Darija written in Latin letters (Arabizi), like the user",
}
