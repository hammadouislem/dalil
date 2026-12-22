import { useCallback, useEffect, useRef, useState } from "react";
import { health, streamChat, type Turn } from "./api";
import Answer from "./components/Answer";
import { Debug, ItineraryView, WeatherStrip } from "./components/Extras";
import MapPanel from "./components/MapPanel";
import Sources from "./components/Sources";
import type { ChatEvent, Message } from "./types";

const EXAMPLES = [
  { text: "Quand visiter Djanet et le Tassili ?", lang: "fr" },
  { text: "wach afdal blasa f bejaia lel b7ar ?", lang: "darija" },
  { text: "ما هي المواقع الأثرية في تيمقاد؟", lang: "ar" },
  { text: "Plan me 3 days around Constantine", lang: "en" },
  { text: "kifach ta9s f ghardaia had les jours ?", lang: "darija" },
];

const uid = () => Math.random().toString(36).slice(2);

/** The eight-pointed khatem star of Algerian zellige, drawn as two squares. */
function Khatem({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="-10 -10 20 20" aria-hidden="true" className="khatem">
      <rect x="-6.4" y="-6.4" width="12.8" height="12.8" />
      <rect x="-6.4" y="-6.4" width="12.8" height="12.8" transform="rotate(45)" />
    </svg>
  );
}

function Empty({ onPick }: { onPick: (q: string) => void }) {
  return (
    <div className="empty">
      <div className="empty-mark">
        <Khatem size={64} />
        <h1 className="wordmark">
          <span lang="ar">دليل</span>
          <span>Dalil</span>
        </h1>
      </div>
      <p className="empty-lede">
        Un guide pour voyager en Algérie. Posez votre question en darija, en français, en arabe ou en
        anglais : chaque réponse cite ses sources et les situe sur la carte.
      </p>
      <ul className="examples">
        {EXAMPLES.map((e) => (
          <li key={e.text}>
            <button type="button" onClick={() => onPick(e.text)} dir="auto" lang={e.lang === "ar" ? "ar" : undefined}>
              {e.text}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [active, setActive] = useState<number | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [rerank, setRerank] = useState(true);
  const [showMap, setShowMap] = useState(false);
  const [server, setServer] = useState<{ llm: string; n_chunks: number } | null | undefined>(undefined);
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    health().then(setServer);
  }, []);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  // The map follows the focused answer, defaulting to the latest one with places.
  const mapMsg =
    messages.find((m) => m.id === focusId) ??
    [...messages].reverse().find((m) => m.role === "assistant" && (m.sources?.length || m.itinerary));

  const send = useCallback(
    async (text: string) => {
      const q = text.trim();
      if (!q || busy) return;
      const history: Turn[] = messages
        .filter((m) => !m.error && m.content)
        .map((m) => ({ role: m.role, content: m.content }));
      const user: Message = { id: uid(), role: "user", content: q };
      const bot: Message = { id: uid(), role: "assistant", content: "", pending: true };
      setMessages((ms) => [...ms, user, bot]);
      setInput("");
      setBusy(true);
      setFocusId(null);
      const patch = (f: (m: Message) => Message) =>
        setMessages((ms) => ms.map((m) => (m.id === bot.id ? f(m) : m)));
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      try {
        await streamChat(q, history, { rerank }, (ev: ChatEvent) => {
          switch (ev.type) {
            case "meta": { const { type: _t, ...meta } = ev; patch((m) => ({ ...m, meta })); break; }
            case "sources": patch((m) => ({ ...m, sources: ev.sources })); break;
            case "itinerary": patch((m) => ({ ...m, itinerary: ev.itinerary })); break;
            case "weather": patch((m) => ({ ...m, weather: { place: ev.place, forecast: ev.forecast } })); break;
            case "token": patch((m) => ({ ...m, content: m.content + ev.text })); break;
            case "done": { const { type: _t, ...done } = ev; patch((m) => ({ ...m, content: done.answer, done, pending: false })); break; }
            case "error": patch((m) => ({ ...m, error: ev.message, pending: false })); break;
          }
        }, ctrl.signal);
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          patch((m) => ({ ...m, error: (err as Error).message }));
        }
      } finally {
        patch((m) => ({ ...m, pending: false }));
        setBusy(false);
        inputRef.current?.focus();
      }
    },
    [busy, messages, rerank],
  );

  const stop = () => abortRef.current?.abort();
  const reset = () => {
    stop();
    setMessages([]);
    setFocusId(null);
  };

  return (
    <div className={`app${showMap ? " show-map" : ""}`}>
      <main className="chat">
        <header className="topbar">
          <button type="button" className="brand" onClick={reset} aria-label="Nouvelle conversation">
            <Khatem size={22} />
            <span lang="ar">دليل</span>
          </button>
          <div className="topbar-tools">
            <label className="toggle" title="Réordonne les passages avec un modèle cross-encoder">
              <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
              Reranking
            </label>
            <button type="button" className="map-toggle" onClick={() => setShowMap((v) => !v)}>
              {showMap ? "Conversation" : "Carte"}
            </button>
          </div>
        </header>

        <div className="thread" aria-live="polite">
          {messages.length === 0 ? (
            <Empty onPick={send} />
          ) : (
            messages.map((m) =>
              m.role === "user" ? (
                <p key={m.id} className="msg-user" dir="auto">{m.content}</p>
              ) : (
                <article
                  key={m.id}
                  className={`msg-bot${mapMsg?.id === m.id ? " is-mapped" : ""}`}
                  onMouseEnter={() => (m.sources?.length || m.itinerary) && setFocusId(m.id)}
                >
                  {m.weather ? <WeatherStrip {...m.weather} /> : null}
                  <div className="answer" dir="auto">
                    {m.content ? (
                      <Answer text={m.content} nSources={m.sources?.length ?? 0} onCite={setActive} active={mapMsg?.id === m.id ? active : null} />
                    ) : m.pending ? (
                      <p className="thinking">Recherche dans les sources…</p>
                    ) : null}
                    {m.pending && m.content ? <span className="caret" aria-hidden="true" /> : null}
                  </div>
                  {m.error ? <p className="error">La réponse n'a pas pu être générée : {m.error}</p> : null}
                  {m.itinerary ? <ItineraryView itinerary={m.itinerary} /> : null}
                  {m.sources && !m.done?.abstained ? (
                    <Sources sources={m.sources} cited={m.done?.cited ?? []} active={mapMsg?.id === m.id ? active : null} onHover={setActive} />
                  ) : null}
                  <Debug meta={m.meta} sources={m.sources} done={m.done} />
                </article>
              ),
            )
          )}
          <div ref={endRef} />
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
        >
          <textarea
            ref={inputRef}
            value={input}
            dir="auto"
            rows={1}
            placeholder="Où aller, quoi voir, quel temps fait-il… dans votre langue"
            aria-label="Votre question"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send(input);
              }
            }}
          />
          {busy ? (
            <button type="button" onClick={stop} className="btn-stop">Arrêter</button>
          ) : (
            <button type="submit" disabled={!input.trim()}>Demander</button>
          )}
        </form>
        <p className="status">
          {server === undefined
            ? "Connexion au serveur…"
            : server
              ? `${server.n_chunks.toLocaleString("fr")} passages indexés, modèle ${server.llm}`
              : "Serveur injoignable : lancez l'API (uvicorn backend.app:app) puis rechargez."}
        </p>
      </main>

      <aside className="mappane" aria-label="Carte">
        <MapPanel sources={mapMsg?.sources ?? []} itinerary={mapMsg?.itinerary} active={active} onHover={setActive} />
      </aside>
    </div>
  );
}
