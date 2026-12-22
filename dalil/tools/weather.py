"""Live weather via Open-Meteo (https://open-meteo.com, free, no API key, CC BY 4.0).

The forecast is wrapped as a pseudo-chunk so the LLM cites it like any other
source ([n]) and the UI can render it as a source card.
"""

from __future__ import annotations

import logging
from typing import Any

from dalil.config import HTTP_TIMEOUT_S
from dalil.ingest.http import make_session

log = logging.getLogger(__name__)
URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather interpretation codes (Open-Meteo docs) -> French label.
WMO_FR: dict[int, str] = {
    0: "ciel dégagé", 1: "plutôt dégagé", 2: "partiellement nuageux", 3: "couvert",
    45: "brouillard", 48: "brouillard givrant", 51: "bruine légère", 53: "bruine", 55: "bruine dense",
    61: "pluie faible", 63: "pluie", 65: "forte pluie", 71: "neige faible", 73: "neige", 75: "forte neige",
    80: "averses faibles", 81: "averses", 82: "fortes averses", 95: "orage", 96: "orage avec grêle",
    99: "orage violent avec grêle",
}


def forecast(lat: float, lon: float, days: int = 5) -> dict[str, Any]:
    params = {"latitude": round(lat, 4), "longitude": round(lon, 4), "timezone": "auto",
              "forecast_days": days, "current": "temperature_2m,weather_code,wind_speed_10m",
              "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum"}
    resp = make_session().get(URL, params=params, timeout=HTTP_TIMEOUT_S)
    resp.raise_for_status()
    return resp.json()


def forecast_chunk(place: str, lat: float, lon: float, wilaya_code: str | None,
                   days: int = 5) -> dict[str, Any] | None:
    """Return a chunk-shaped dict describing the forecast, or None on failure."""
    try:
        data = forecast(lat, lon, days)
    except Exception as exc:  # noqa: BLE001 — tool failure must not break the chat
        log.warning("open-meteo failed: %s", exc)
        return None
    cur, d = data.get("current", {}), data["daily"]
    lines = [f"Météo en direct pour {place} (Open-Meteo, mise à jour {cur.get('time', '')}) : "
             f"{cur.get('temperature_2m')} °C, {WMO_FR.get(cur.get('weather_code'), 'conditions inconnues')}, "
             f"vent {cur.get('wind_speed_10m')} km/h."]
    for i, day in enumerate(d["time"]):
        lines.append(f"- {day} : {WMO_FR.get(d['weather_code'][i], '?')}, "
                     f"min {d['temperature_2m_min'][i]} °C / max {d['temperature_2m_max'][i]} °C, "
                     f"précipitations {d['precipitation_sum'][i]} mm.")
    return {
        "chunk_id": f"weather:{lat:.2f},{lon:.2f}", "doc_id": "weather", "source": "open-meteo",
        "lang": "fr", "title": f"Météo — {place}", "section": "", "text": "\n".join(lines),
        "url": f"https://open-meteo.com/en/docs#latitude={lat}&longitude={lon}",
        "licence": "CC BY 4.0 — Open-Meteo", "wilaya_code": wilaya_code, "wilaya": place,
        "lat": lat, "lon": lon, "image": None, "place_type": "weather",
        "n_words": sum(len(x.split()) for x in lines),
        "forecast": [{"date": day, "code": d["weather_code"][i], "tmin": d["temperature_2m_min"][i],
                      "tmax": d["temperature_2m_max"][i], "precip": d["precipitation_sum"][i]}
                     for i, day in enumerate(d["time"])],
    }
