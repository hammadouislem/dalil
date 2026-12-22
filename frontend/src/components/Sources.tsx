import type { Source } from "../types";

const SOURCE_LABEL: Record<string, string> = {
  wikipedia: "Wikipédia",
  wikivoyage: "Wikivoyage",
  datadz: "data-dz",
  heritage: "Patrimoine culturel",
  "open-meteo": "Open-Meteo",
};

interface Props {
  sources: Source[];
  cited: number[];
  active: number | null;
  onHover: (n: number | null) => void;
}

/** Numbered like the citations: source n is what the answer calls [n]. */
export default function Sources({ sources, cited, active, onHover }: Props) {
  if (!sources.length) return null;
  const citedSet = new Set(cited);
  return (
    <ol className="sources" aria-label="Sources">
      {sources.map((s, i) => {
        const n = i + 1;
        const where = [SOURCE_LABEL[s.source] ?? s.source, s.wilaya].filter(Boolean).join(", ");
        return (
          <li
            key={s.chunk_id}
            className={`source${citedSet.has(n) ? " is-cited" : ""}${active === n ? " is-active" : ""}`}
            onMouseEnter={() => onHover(n)}
            onMouseLeave={() => onHover(null)}
          >
            <span className="source-n">{n}</span>
            {s.image ? <img className="source-img" src={s.image} alt="" loading="lazy" /> : null}
            <div className="source-body">
              <a href={s.url ?? undefined} target="_blank" rel="noreferrer" className="source-title" dir="auto">
                {s.title}
                {s.section ? <span className="source-section"> › {s.section}</span> : null}
              </a>
              <p className="source-where">{where}</p>
              <p className="source-snippet" dir="auto">{s.snippet}</p>
            </div>
          </li>
        );
      })}
    </ol>
  );
}
