import type { ChatEvent } from "./types";

export interface Turn {
  role: "user" | "assistant";
  content: string;
}

/**
 * POST /api/chat and parse the text/event-stream body incrementally.
 * (EventSource only supports GET, so we read the fetch stream ourselves.)
 */
export async function streamChat(
  message: string,
  history: Turn[],
  options: { rerank?: boolean },
  onEvent: (ev: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history, options }),
    signal,
  });
  if (!resp.ok || !resp.body) {
    const detail = await resp.text().catch(() => "");
    throw new Error(`Le serveur a répondu ${resp.status}. ${detail.slice(0, 200)}`);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let sep: number;
    while ((sep = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      for (const line of frame.split("\n")) {
        if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)) as ChatEvent);
      }
    }
  }
}

export async function health(): Promise<{ llm: string; n_chunks: number } | null> {
  try {
    const r = await fetch("/api/health");
    return r.ok ? r.json() : null;
  } catch {
    return null;
  }
}
