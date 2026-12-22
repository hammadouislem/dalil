"""Geography helpers: wilaya lookup by point, names, and great-circle distance.

Point-in-polygon uses the even-odd ray-casting rule, which is exact for simple
polygons and avoids a heavy GIS dependency (shapely/GEOS) for 69 shapes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dalil.config import RAW_DIR

_ADMIN = RAW_DIR / "datadz" / "divisions-administratives"
EARTH_RADIUS_KM = 6371.0088

Ring = list[tuple[float, float]]  # (lon, lat)


def _fold(s: str) -> str:
    """Accent/case-insensitive key for name matching."""
    import unicodedata
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower().replace("-", " ").strip()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points, in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def point_in_ring(lon: float, lat: float, ring: Ring) -> bool:
    """Even-odd rule: count edge crossings of a ray cast towards +x."""
    inside = False
    j = len(ring) - 1
    for i, (xi, yi) in enumerate(ring):
        xj, yj = ring[j]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


@dataclass(frozen=True)
class Wilaya:
    code: str  # zero-padded "01".."69"
    name_fr: str
    name_ar: str
    name_en: str


@dataclass
class _Shape:
    code: str
    bbox: tuple[float, float, float, float]  # min_lon, min_lat, max_lon, max_lat
    polygons: list[list[Ring]]  # polygon -> [outer, *holes]

    def contains(self, lon: float, lat: float) -> bool:
        x0, y0, x1, y1 = self.bbox
        if not (x0 <= lon <= x1 and y0 <= lat <= y1):
            return False
        for outer, *holes in self.polygons:
            if point_in_ring(lon, lat, outer) and not any(point_in_ring(lon, lat, h) for h in holes):
                return True
        return False


class WilayaIndex:
    """Names and polygons of Algeria's 69 wilayas (data-dz / GeoAlgeria)."""

    def __init__(self, admin_dir: Path = _ADMIN) -> None:
        meta = json.loads((admin_dir / "wilayas.json").read_text(encoding="utf-8"))
        self.wilayas: dict[str, Wilaya] = {
            f"{w['code']:02d}": Wilaya(f"{w['code']:02d}", w["name_fr"], w["name_ar"], w["name_en"])
            for w in meta["wilayas"]
        }
        geo = json.loads((admin_dir / "wilaya-boundaries.geojson").read_text(encoding="utf-8"))
        self._shapes: list[_Shape] = []
        for feat in geo["features"]:
            g = feat["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            rings = [[[(float(x), float(y)) for x, y, *_ in ring] for ring in poly] for poly in polys]
            xs = [p[0] for poly in rings for p in poly[0]]
            ys = [p[1] for poly in rings for p in poly[0]]
            self._shapes.append(_Shape(f"{int(feat['properties']['code']):02d}",
                                       (min(xs), min(ys), max(xs), max(ys)), rings))

        self._capitals = self._load_capitals(admin_dir)

    def _load_capitals(self, admin_dir: Path) -> dict[str, tuple[float, float]]:
        """Chef-lieu coordinates: postal code "XX000" (wilayas 1-48), else the
        commune that bears the wilaya's name (newer wilayas 49-69 kept their
        mother wilaya's postal codes), else the polygon bbox centre."""
        path = admin_dir / "communes.geojson"
        feats = json.loads(path.read_text(encoding="utf-8"))["features"] if path.exists() else []
        out: dict[str, tuple[float, float]] = {}
        by_name: dict[str, tuple[float, float]] = {}
        for f in feats:
            p, (lon, lat) = f["properties"], f["geometry"]["coordinates"][:2]
            code = f"{int(p['wilaya_code']):02d}"
            if p.get("postal_code") == f"{code}000":
                out.setdefault(code, (lat, lon))
            by_name.setdefault(_fold(p.get("name_fr", "")), (lat, lon))
        for code, w in self.wilayas.items():
            if code not in out and _fold(w.name_fr) in by_name:
                out[code] = by_name[_fold(w.name_fr)]
        for s in self._shapes:
            if s.code not in out:
                x0, y0, x1, y1 = s.bbox
                out[s.code] = ((y0 + y1) / 2, (x0 + x1) / 2)
        return out

    def capital(self, code: str) -> tuple[float, float] | None:
        """(lat, lon) of the wilaya's chef-lieu."""
        return self._capitals.get(code)

    def locate(self, lat: float | None, lon: float | None) -> str | None:
        """Wilaya code containing the point, or None (sea / outside Algeria)."""
        if lat is None or lon is None:
            return None
        for shape in self._shapes:
            if shape.contains(lon, lat):
                return shape.code
        return None

    def name(self, code: str | None, lang: str = "fr") -> str | None:
        w = self.wilayas.get(code or "")
        if w is None:
            return None
        return {"fr": w.name_fr, "ar": w.name_ar, "en": w.name_en}.get(lang, w.name_fr)


@lru_cache(maxsize=1)
def wilaya_index() -> WilayaIndex:
    return WilayaIndex()
