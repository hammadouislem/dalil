import { useEffect, useMemo } from "react";
import L from "leaflet";
import { MapContainer, Marker, Polyline, TileLayer, Tooltip, useMap } from "react-leaflet";
import type { Itinerary, Source } from "../types";

const ALGERIA: L.LatLngBoundsExpression = [[19, -8.7], [37.2, 12]];
const DAY_COLORS = ["#B8742A", "#14325C", "#2F6B4F", "#8A3B5E", "#5B6B2F", "#2D6E8A", "#7A4F1D"];

function pin(label: string, cls: string, color?: string) {
  return L.divIcon({
    className: "",
    html: `<span class="pin ${cls}"${color ? ` style="--pin:${color}"` : ""}>${label}</span>`,
    iconSize: [26, 26],
    iconAnchor: [13, 13],
  });
}

function FitTo({ points }: { points: [number, number][] }) {
  const map = useMap();
  const key = points.map((p) => p.join(",")).join(";");
  useEffect(() => {
    if (points.length === 1) map.flyTo(points[0], 9, { duration: 0.8 });
    else if (points.length > 1) map.flyToBounds(L.latLngBounds(points), { padding: [48, 48], maxZoom: 11, duration: 0.8 });
    else map.flyToBounds(ALGERIA, { duration: 0.8 });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return null;
}

interface Props {
  sources: Source[];
  itinerary?: Itinerary;
  active: number | null;
  onHover: (n: number | null) => void;
}

export default function MapPanel({ sources, itinerary, active, onHover }: Props) {
  const located = useMemo(
    () => sources.map((s, i) => ({ s, n: i + 1 })).filter(({ s }) => s.lat != null && s.lon != null),
    [sources],
  );
  const points: [number, number][] = itinerary
    ? [[itinerary.start.lat, itinerary.start.lon], ...itinerary.days.flat().map((s) => [s.lat, s.lon] as [number, number])]
    : located.map(({ s }) => [s.lat!, s.lon!]);

  return (
    <MapContainer bounds={ALGERIA} className="map" zoomControl={false} attributionControl>
      {/* Esri light-grey canvas: keyless, quiet base so pins and routes carry the colour. */}
      <TileLayer
        url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
        attribution="Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors"
        maxZoom={16}
      />
      <TileLayer
        url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
        maxZoom={16}
      />
      <FitTo points={points} />
      {itinerary ? (
        <>
          <Marker position={[itinerary.start.lat, itinerary.start.lon]} icon={pin("★", "pin-start")}>
            <Tooltip direction="top">{itinerary.start.name}</Tooltip>
          </Marker>
          {itinerary.days.map((day, d) => {
            const prev = d === 0 ? itinerary.start : itinerary.days[d - 1].at(-1)!;
            const line: [number, number][] = [[prev.lat, prev.lon], ...day.map((s) => [s.lat, s.lon] as [number, number])];
            const color = DAY_COLORS[d % DAY_COLORS.length];
            return (
              <Polyline key={`l${d}`} positions={line} pathOptions={{ color, weight: 3, dashArray: "6 6", opacity: 0.9 }} />
            );
          })}
          {itinerary.days.flatMap((day, d) =>
            day.map((s, k) => (
              <Marker key={s.doc_id} position={[s.lat, s.lon]} icon={pin(`${d + 1}`, "pin-day", DAY_COLORS[d % DAY_COLORS.length])}>
                <Tooltip direction="top">
                  Jour {d + 1}, étape {k + 1} : {s.name}
                </Tooltip>
              </Marker>
            )),
          )}
        </>
      ) : (
        located.map(({ s, n }) => (
          <Marker
            key={s.chunk_id}
            position={[s.lat!, s.lon!]}
            icon={pin(String(n), active === n ? "pin-source is-active" : "pin-source")}
            zIndexOffset={active === n ? 1000 : 0}
            eventHandlers={{ mouseover: () => onHover(n), mouseout: () => onHover(null) }}
          >
            <Tooltip direction="top">{s.title}</Tooltip>
          </Marker>
        ))
      )}
    </MapContainer>
  );
}
