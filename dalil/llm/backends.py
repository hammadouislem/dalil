"""Text-generation backends behind one streaming interface.

* ``HFGenerator``     — Qwen2.5-Instruct (+ optional LoRA adapter) with
                        transformers; the primary backend, served on a Colab T4.
* ``GeminiGenerator`` — Google Gemini REST API; fallback for the live demo if
                        the GPU runtime is unavailable, and the "teacher" for
                        synthetic data. Key read from ``GEMINI_API_KEY``.
* ``MockGenerator``   — deterministic, no model; for tests and UI development.

Selection via env ``DALIL_LLM`` = hf | gemini | mock (see ``make_generator``).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Iterator, Sequence
from typing import Protocol

log = logging.getLogger(__name__)
Messages = Sequence[dict[str, str]]


class Generator(Protocol):
    name: str

    def stream(self, messages: Messages, max_new_tokens: int = 512,
               temperature: float = 0.3) -> Iterator[str]:
        """Yield text deltas."""
        ...


def complete(gen: Generator, messages: Messages, **kw) -> str:
    return "".join(gen.stream(messages, **kw))


# --------------------------------------------------------------------- HF
class HFGenerator:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", adapter: str | None = None,
                 device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
            self.model = self.model.merge_and_unload()  # no adapter overhead at inference
        self.model.eval()
        self.name = f"hf:{model_id}" + (f"+{os.path.basename(adapter.rstrip('/'))}" if adapter else "")
        log.info("loaded %s on %s", self.name, self.device)

    def stream(self, messages: Messages, max_new_tokens: int = 512,
               temperature: float = 0.3) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        prompt = self.tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=max_new_tokens,
                      do_sample=temperature > 0, repetition_penalty=1.05,
                      pad_token_id=self.tok.eos_token_id)
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=0.9)
        thread = threading.Thread(target=self.model.generate, kwargs=kwargs, daemon=True)
        thread.start()
        yield from streamer
        thread.join()


# ------------------------------------------------------------------ Gemini
class GeminiGenerator:
    """Minimal REST client (no SDK dependency). Streams via server-sent events."""

    BASE = "https://generativelanguage.googleapis.com/v1beta"
    URL = BASE + "/models/{model}:streamGenerateContent"

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        # Model names are retired over time, so never hard-code one: an explicit
        # name wins, otherwise ask the API which models this key can use.
        self.model = model or os.environ.get("GEMINI_MODEL") or self.pick_model()
        self.name = f"gemini:{self.model}"
        # Set to "application/json" to force syntactically valid JSON output (teacher / judge).
        self.response_mime_type: str | None = None
        log.info("Gemini model: %s", self.model)

    def list_models(self) -> list[str]:
        import requests

        names: list[str] = []
        params: dict[str, str] = {"pageSize": "100"}
        while True:
            r = requests.get(f"{self.BASE}/models", params=params,
                             headers={"x-goog-api-key": self.api_key}, timeout=30)
            r.raise_for_status()
            data = r.json()
            names += [m["name"].removeprefix("models/") for m in data.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", [])]
            if not data.get("nextPageToken"):
                return names
            params["pageToken"] = data["nextPageToken"]

    def pick_model(self) -> str:
        """Newest stable text 'flash' model (cheap, high free-tier quota)."""
        import re

        excluded = re.compile(r"preview|exp|image|tts|audio|live|thinking|embedding|learnlm|gemma|robotics")
        cands = [n for n in self.list_models() if "flash" in n and not excluded.search(n)]
        if not cands:
            raise RuntimeError("no usable Gemini 'flash' model for this key; set GEMINI_MODEL")

        def key(n: str) -> tuple:
            ver = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
            # newest version first; full flash before flash-lite; aliases (no -00x suffix) first
            return (float(ver.group(1)) if ver else 0.0, "lite" not in n, not re.search(r"-\d{3}$", n))

        return max(cands, key=key)

    def _payload(self, messages: Messages, max_new_tokens: int, temperature: float) -> dict:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "model" if m["role"] == "assistant" else "user",
                     "parts": [{"text": m["content"]}]} for m in messages if m["role"] != "system"]
        # Recent Gemini models "think" before answering and those tokens count
        # against maxOutputTokens; without headroom the visible answer gets cut
        # off (observed: truncated JSON). The headroom only caps, it costs nothing unused.
        headroom = int(os.environ.get("GEMINI_THINKING_HEADROOM", "8192"))
        body: dict = {"contents": contents,
                      "generationConfig": {"maxOutputTokens": max_new_tokens + headroom,
                                           "temperature": temperature}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if self.response_mime_type:
            body["generationConfig"]["responseMimeType"] = self.response_mime_type
        return body

    def _post(self, payload: dict, max_retries: int = 5):
        """POST with exponential back-off on rate limits / overload (429, 5xx)."""
        import time

        import requests

        for attempt in range(max_retries + 1):
            resp = requests.post(self.URL.format(model=self.model), params={"alt": "sse"},
                                 headers={"x-goog-api-key": self.api_key}, json=payload,
                                 stream=True, timeout=180)
            if resp.status_code not in (429, 500, 502, 503, 504) or attempt == max_retries:
                resp.raise_for_status()
                return resp
            wait = min(60.0, 2.0 * 2 ** attempt)
            log.warning("Gemini %s, retry %d/%d in %.0fs", resp.status_code, attempt + 1, max_retries, wait)
            resp.close()
            time.sleep(wait)
        raise AssertionError("unreachable")

    def stream(self, messages: Messages, max_new_tokens: int = 512,
               temperature: float = 0.3) -> Iterator[str]:
        resp = self._post(self._payload(messages, max_new_tokens, temperature))
        resp.encoding = "utf-8"  # SSE is UTF-8; don't let requests guess (Arabic text)
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = json.loads(line[5:])
            for cand in data.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    if part.get("text") and not part.get("thought"):
                        yield part["text"]
                if cand.get("finishReason") == "MAX_TOKENS":
                    log.warning("Gemini answer truncated (MAX_TOKENS); raise GEMINI_THINKING_HEADROOM")


# -------------------------------------------------------------------- Mock
class MockGenerator:
    """Echoes the first context passage with a citation. No model needed."""

    name = "mock"

    def stream(self, messages: Messages, max_new_tokens: int = 512,
               temperature: float = 0.3) -> Iterator[str]:
        user = messages[-1]["content"]
        if user.lstrip().startswith("Rewrite") or "JSON:" in user[-10:]:
            yield json.dumps({"query": user.rsplit("User's last message:", 1)[-1].split("\n")[0].strip(),
                              "intent": "qa", "days": None})
            return
        ctx = user.split("CONTEXT:\n", 1)[-1].split("\n\n", 1)[0]
        first = ctx.split("\n", 1)[-1][:300] if ctx.startswith("[1]") else "Aucun contexte."
        for word in f"(mock) {first} [1]".split(" "):
            yield word + " "


def make_generator(kind: str | None = None) -> Generator:
    kind = (kind or os.environ.get("DALIL_LLM", "mock")).lower()
    if kind == "hf":
        return HFGenerator(os.environ.get("DALIL_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
                           adapter=os.environ.get("DALIL_ADAPTER") or None)
    if kind == "gemini":
        return GeminiGenerator()
    if kind == "mock":
        return MockGenerator()
    raise ValueError(f"unknown DALIL_LLM={kind!r}")
