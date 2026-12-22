"""Text normalisation and tokenisation for lexical (BM25) retrieval.

Users type "Bejaia", "Béjaïa", "بجاية" or "bjaya"; documents use all of these.
Normalisation makes the lexical channel robust to the most common variation:

* Latin: Unicode NFKD + strip combining marks (é->e, ï->i), lowercase,
  unify apostrophes (n'Ajjer / n’Ajjer).
* Arabic: strip harakat (diacritics) and tatweel, unify alef forms (أ إ آ -> ا),
  alef maqsura (ى -> ي) and ta marbuta (ة -> ه). This is the light
  normalisation commonly used in Arabic IR (cf. Larkey, Ballesteros & Connell,
  SIGIR 2002, "Improving stemming for Arabic IR: light stemming and co-occurrence
  analysis"); we deliberately do *not* stem, to keep proper nouns intact.
* A small French/English/Arabic stop-word list removes very frequent function words.
"""

from __future__ import annotations

import re
import unicodedata

_AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_AR_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_TOKEN = re.compile(r"[\w]+", re.UNICODE)
STOPWORDS = frozenset("""
le la les l de des du d un une et en a au aux pour par sur dans est sont qui que quoi ce ces cet cette
il elle ils elles on se sa son ses leur leurs ou où plus pas ne y avec comme mais donc
the of and to in is are for on at by an be this that with from as or it its was were
في من على الى إلى عن مع هذا هذه ذلك التي الذي و او أو ما ثم كان هي هو
""".split())


def normalize(text: str) -> str:
    text = _AR_DIACRITICS.sub("", text).translate(_AR_MAP)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.replace("’", "'").replace("`", "'").lower()


def tokenize(text: str) -> list[str]:
    """Normalised word tokens; apostrophes split (n'ajjer -> n, ajjer)."""
    return [t for t in _TOKEN.findall(normalize(text)) if t not in STOPWORDS and len(t) > 1 or t.isdigit()]
