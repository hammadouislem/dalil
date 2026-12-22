// Mirrors the event schema emitted by dalil/chat.py.

export interface Source {
  chunk_id: string;
  doc_id: string;
  source: "wikipedia" | "wikivoyage" | "datadz" | "heritage" | "open-meteo" | string;
  lang: string;
  title: string;
  section: string;
  url: string | null;
  licence: string | null;
  wilaya: string | null;
  wilaya_code: string | null;
  lat: number | null;
  lon: number | null;
  image: string | null;
  place_type: string | null;
  snippet: string;
  score: number | null;
  ranks: Record<string, number>;
}

export interface ItineraryStop {
  name: string;
  lat: number;
  lon: number;
  wilaya: string | null;
  doc_id: string;
  includes: string[];
  url: string | null;
  image: string | null;
  km_from_prev: number;
}

export interface Itinerary {
  start: { name: string; lat: number; lon: number };
  region: string[];
  notes: string[];
  days: ItineraryStop[][];
}

export interface ForecastDay {
  date: string;
  code: number;
  tmin: number;
  tmax: number;
  precip: number;
}

export interface Meta {
  lang: string;
  intent: "qa" | "itinerary" | "weather";
  query: string;
  rewrite_method: string;
  days: number | null;
}

export interface Done {
  answer: string;
  abstained: boolean;
  cited: number[];
  top_score: number;
  model: string;
  timings_ms: Record<string, number>;
}

export type ChatEvent =
  | ({ type: "meta" } & Meta)
  | { type: "sources"; sources: Source[] }
  | { type: "itinerary"; itinerary: Itinerary }
  | { type: "weather"; place: string; forecast: ForecastDay[] }
  | { type: "token"; text: string }
  | ({ type: "done" } & Done)
  | { type: "error"; message: string };

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  meta?: Meta;
  sources?: Source[];
  itinerary?: Itinerary;
  weather?: { place: string; forecast: ForecastDay[] };
  done?: Done;
  error?: string;
  pending?: boolean;
}
