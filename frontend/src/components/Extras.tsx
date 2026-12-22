import type { Done, ForecastDay, Itinerary, Meta, Source } from "../types";

// WMO weather codes -> short French label + glyph.
const WMO: Record<number, [string, string]> = {
  0: ["Dégagé", "☀"], 1: ["Plutôt dégagé", "🌤"], 2: ["Nuageux", "⛅"], 3: ["Couvert", "☁"],
  45: ["Brouillard", "🌫"], 48: ["Brouillard", "🌫"], 51: ["Bruine", "🌦"], 53: ["Bruine", "🌦"],
  55: ["Bruine", "🌦"], 61: ["Pluie", "🌧"], 63: ["Pluie", "🌧"], 65: ["Forte pluie", "🌧"],
  71: ["Neige", "🌨"], 73: ["Neige", "🌨"], 75: ["Neige", "🌨"], 80: ["Averses", "🌦"],
  81: ["Averses", "🌦"], 82: ["Averses", "⛈"], 95: ["Orage", "⛈"], 96: ["Orage", "⛈"], 99: ["Orage", "⛈"],
};

export function WeatherStrip({ place, forecast }: { place: string; forecast: ForecastDay[] }) {
  const fmt = new Intl.DateTimeFormat("fr-DZ", { weekday: "short", day: "numeric" });
  return (
    <figure className="weather">
      <figcaption>Prévisions à {place}</figcaption>
      <ul>
        {forecast.map((d) => {
          const [label, glyph] = WMO[d.code] ?? ["—", "·"];
          return (
            <li key={d.date} title={label}>
              <span className="weather-day">{fmt.format(new Date(d.date))}</span>
              <span className="weather-glyph" aria-label={label}>{glyph}</span>
              <span className="weather-t">
                <b>{Math.round(d.tmax)}°</b> {Math.round(d.tmin)}°
              </span>
            </li>
          );
        })}
      </ul>
    </figure>
  );
}

export function ItineraryView({ itinerary }: { itinerary: Itinerary }) {
  return (
    <section className="itinerary" aria-label="Itinéraire">
      <p className="itinerary-start">Départ : {itinerary.start.name}</p>
      <ol className="itinerary-days">
        {itinerary.days.map((day, i) => (
          <li key={i} className="itinerary-day">
            <h3>Jour {i + 1}</h3>
            <ol>
              {day.map((s) => (
                <li key={s.doc_id}>
                  <a href={s.url ?? undefined} target="_blank" rel="noreferrer"><bdi>{s.name}</bdi></a>
                  <span className="itinerary-km">{s.km_from_prev} km</span>
                  {s.includes.length ? (
                    <span className="itinerary-inc">avec <bdi>{s.includes.slice(0, 3).join(", ")}</bdi></span>
                  ) : null}
                </li>
              ))}
            </ol>
          </li>
        ))}
      </ol>
      {itinerary.notes.map((n) => (
        <p key={n} className="itinerary-note">{n}</p>
      ))}
    </section>
  );
}

const STAGES = ["bm25", "dense", "fused"] as const;
const INTENT_FR = { qa: "question", itinerary: "itinéraire", weather: "météo" } as const;

/** "Behind the scenes" panel: what the pipeline did for this answer. */
export function Debug({ meta, sources, done }: { meta?: Meta; sources?: Source[]; done?: Done }) {
  if (!meta) return null;
  return (
    <details className="debug">
      <summary>Comment cette réponse a été construite</summary>
      <dl>
        <dt>Langue détectée</dt><dd>{meta.lang}</dd>
        <dt>Intention</dt><dd>{INTENT_FR[meta.intent]}{meta.days ? `, ${meta.days} jours` : ""}</dd>
        <dt>Requête de recherche</dt><dd dir="auto">{meta.query} <em>({meta.rewrite_method})</em></dd>
        {done ? (
          <>
            <dt>Modèle</dt><dd>{done.model}</dd>
            <dt>Pertinence max.</dt><dd>{done.top_score}{done.abstained ? ", sous le seuil : réponse refusée" : ""}</dd>
            <dt>Temps</dt><dd>{Object.entries(done.timings_ms).map(([k, v]) => `${k} ${v} ms`).join(", ")}</dd>
          </>
        ) : null}
      </dl>
      {sources?.length ? (
        <table>
          <thead>
            <tr><th>#</th><th>Passage</th>{STAGES.map((s) => <th key={s}>{s}</th>)}<th>score</th></tr>
          </thead>
          <tbody>
            {sources.map((s, i) => (
              <tr key={s.chunk_id}>
                <td>{i + 1}</td>
                <td dir="auto">{s.title}</td>
                {STAGES.map((st) => <td key={st}>{s.ranks[st] ?? "–"}</td>)}
                <td>{s.score ?? "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </details>
  );
}
