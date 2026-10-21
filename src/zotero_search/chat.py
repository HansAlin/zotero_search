"""RAG chat: answer questions grounded in the indexed collections.

Every question is answered ONLY from chunks retrieved with
``search_collection()``; the reply carries the hits so the UI can render
citations. Choose the chat backend with env vars:

  ZS_CHAT_BACKEND   "ollama" (default) or "greenpt"
  ZS_CHAT_MODEL      override the model name
  ZS_OLLAMA_URL      Ollama endpoint (default http://127.0.0.1:11434)

For the "greenpt" backend, set GREENPT_API_KEY (and GREENPT_CHAT_URL if
your endpoint differs). Adjust those env names to match however your
embedding backends are configured in this project.
"""

from pathlib import Path

import json
import os
import urllib.request

from zotero_search.main import search_collection

CHAT_BACKEND = os.environ.get("ZS_CHAT_BACKEND", "ollama").lower()
CHAT_MODEL = os.environ.get("ZS_CHAT_MODEL")
OLLAMA_URL = os.environ.get("ZS_OLLAMA_URL", "http://127.0.0.1:11434")

DEFAULT_MODELS = {
    # qwen2.5:3b-instruct fits an 8 GB GPU at 4-bit; swap freely.
    "ollama": "qwen2.5:3b-instruct",
    "greenpt": "green-chat",  # placeholder — set ZS_CHAT_MODEL
}

MAX_CONTEXT_CHUNKS = 10
HISTORY_TURNS = 6  # previous messages fed back to the model

SYSTEM_PROMPT = (
    "You answer questions about the user's local research corpus: papers "
    "(PDFs), source code, and notes. Answer ONLY from the numbered context "
    "chunks in the user message. Cite the chunk you used inline as [1], [2] "
    "right after each claim. Prefer quoting exact identifiers, function "
    "names and file locations from the chunks. If the chunks do not contain "
    "the answer, say so plainly — never guess."
)


def _model(backend):
    return CHAT_MODEL or DEFAULT_MODELS.get(backend, "green-chat")


def _label(result):
    """One-line identifier for a hit, matching the Search tab's rendering."""
    name = Path(result.get("path") or result.get("paper") or "?").name
    folder = result.get("folder") or "pdfs"
    if folder == "pdfs":
        pages = result.get("pages") or []
        return f"{name} · p.{pages[0]}" if pages else name
    if folder == "code":
        return f"{name} · lines {result.get('lines', '?')}"
    return f"{name} · {result.get('heading') or 'notes'}"


def _dedup(results):
    seen = set()
    out = []
    for r in results:
        key = (
            r.get("paper_id"),
            r.get("lines"),
            r.get("heading"),
            r.get("text", "")[:80],
        )
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _context_block(results):
    parts = []
    for i, r in enumerate(results, start=1):
        parts.append(f"[{i}] {_label(r)}\n{r['text']}")
    return "\n\n".join(parts)


def _post_json(url, payload, headers=None, timeout=180):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_ollama(messages):
    data = _post_json(
        f"{OLLAMA_URL}/api/chat",
        {"model": _model("ollama"), "messages": messages, "stream": False},
    )
    return data["message"]["content"]


def _call_greenpt(messages):
    url = os.environ.get(
        "GREENPT_CHAT_URL",
        "https://api.greenpt.ai/v1/chat/completions",
    )
    data = _post_json(
        url,
        {"model": _model("greenpt"), "messages": messages, "stream": False},
        headers={"Authorization": f"Bearer {os.environ.get('GREENPT_API_KEY', '')}"},
    )
    return data["choices"][0]["message"]["content"]


_CALLERS = {"ollama": _call_ollama, "greenpt": _call_greenpt}


def chat_answer(query, k=8, sources=None, history=None, extra_results=None):
    """Answer ``query`` from the indexed collections.

    Returns ``{"answer": str, "results": [hits used as context]}``.
    ``extra_results`` lets the UI seed context — e.g. the hits the user is
    currently looking at on the Search tab.
    """
    results = _dedup(
        [*(extra_results or []), *search_collection(query, k=k, sources=sources)]
    )[:MAX_CONTEXT_CHUNKS]

    if not results:
        return {
            "answer": (
                "I found no relevant chunks in the indexed collections. "
                "Build the missing source in the Build tab, widen the "
                "search scope, or rephrase the question."
            ),
            "results": [],
        }

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in (history or [])[-HISTORY_TURNS:]:
        if msg.get("role") in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\nContext chunks:\n\n{_context_block(results)}"
            ),
        }
    )

    try:
        answer = _CALLERS[CHAT_BACKEND](messages)
    except KeyError:
        raise RuntimeError(f"Unknown chat backend: {CHAT_BACKEND!r}") from None
    return {"answer": answer, "results": results}
