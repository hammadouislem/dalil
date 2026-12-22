import { Fragment, type ReactNode } from "react";

interface Props {
  text: string;
  nSources: number;
  onCite: (n: number | null) => void;
  active: number | null;
}

const CITE = /\[(\d{1,2})\]/g;
const BOLD = /\*\*(.+?)\*\*/g;

/** Inline: **bold** and [n] citation chips. Everything else is plain text (no HTML injection). */
function inline(line: string, props: Props, key: string): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  const tokens: { i: number; len: number; node: ReactNode }[] = [];
  for (const m of line.matchAll(CITE)) {
    const n = Number(m[1]);
    if (n < 1 || n > props.nSources) continue;
    tokens.push({
      i: m.index!,
      len: m[0].length,
      node: (
        <button
          key={`${key}c${m.index}`}
          type="button"
          className={`cite${props.active === n ? " is-active" : ""}`}
          onMouseEnter={() => props.onCite(n)}
          onMouseLeave={() => props.onCite(null)}
          onFocus={() => props.onCite(n)}
          onBlur={() => props.onCite(null)}
          aria-label={`Source ${n}`}
        >
          {n}
        </button>
      ),
    });
  }
  for (const m of line.matchAll(BOLD)) {
    tokens.push({ i: m.index!, len: m[0].length, node: <strong key={`${key}b${m.index}`}>{m[1]}</strong> });
  }
  tokens.sort((a, b) => a.i - b.i);
  for (const t of tokens) {
    if (t.i < last) continue;
    if (t.i > last) out.push(line.slice(last, t.i));
    out.push(t.node);
    last = t.i + t.len;
  }
  if (last < line.length) out.push(line.slice(last));
  return out;
}

/** Minimal block renderer: paragraphs and "- " / "* " / "1. " lists. */
export default function Answer(props: Props) {
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = (k: number) => {
    if (!list) return;
    const items = list.items.map((it, i) => <li key={i}>{inline(it, props, `${k}-${i}`)}</li>);
    blocks.push(list.ordered ? <ol key={`l${k}`}>{items}</ol> : <ul key={`l${k}`}>{items}</ul>);
    list = null;
  };
  props.text.split("\n").forEach((raw, k) => {
    const line = raw.trim();
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    const num = line.match(/^\d+[.)]\s+(.*)$/);
    if (bullet || num) {
      const ordered = Boolean(num);
      if (list && list.ordered !== ordered) flush(k);
      list ??= { ordered, items: [] };
      list.items.push((bullet ?? num)![1]);
      return;
    }
    flush(k);
    if (line) blocks.push(<p key={`p${k}`}>{inline(line.replace(/^#+\s*/, ""), props, `p${k}`)}</p>);
  });
  flush(-1);
  return <Fragment>{blocks}</Fragment>;
}
