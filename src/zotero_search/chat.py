"""RAG chat: answer questions grounded in the indexed collections.

Every question is answered ONLY from retrieved chunks; the reply carries the
hits so the UI can render citations. However, the prompt now ALSO carries a
corpus manifest (titles/paths of every indexed file per collection) so the
model is aware of the whole collection / all collections, not just the
retrieved chunks. Choose the chat backend with env vars:

  ZS_CHAT_BACKEND   "ollama" (default) or "greenpt"
  ZS_CHAT_MODEL      override the model name
  ZS_OLLAMA_URL      Ollama endpoint (default http://127.0.0.1:11434)

For the "greenpt" backend, set GREENPT_API_KEY (and GREENPT_CHAT_URL if
your endpoint differs). Adjust those env names to match however your
embedding backends are configured in this project.
"""

import json
import os
import re
from pathlib import Path
import urllib.request

from dotenv import load_dotenv

from zotero_search.main import search_collection, COLLECTION_ROOT, load_json

load_dotenv()  # reads the project .env so call-time env lookups work too

CHAT_BACKEND = os.environ.get("ZS_CHAT_BACKEND", "ollama").lower()
CHAT_MODEL = os.environ.get("ZS_CHAT_MODEL")
OLLAMA_URL = os.environ.get("ZS_OLLAMA_URL", "http://127.0.0.1:11434")

DEFAULT_MODELS = {
    # qwen2.5:3b-instruct fits an 8 GB GPU at 4-bit; swap freely.
    "ollama": "qwen2.5:3b-instruct",
    # Light tier of GLM-5.3: 1M context, vision, ~1/10 the price of glm-5.3.
    "greenpt": "glm-5.3-flash",
}

MAX_CONTEXT_CHUNKS = 10
MAX_MANIFEST_FILES = 200  # one line per file; older files fold into "… and N more"
HISTORY_TURNS = 6  # previous messages fed back to the model

# Deep read: characters inlined whole-collection, by backend (~4 chars/token).
# Overridable per call via ``full_context_chars`` or env ZS_FULL_CONTEXT_CHARS.
# greenpt GLM-5.3 has a 1M-token window: 2M chars ≈ 500k tokens, leaving
# headroom for the answer and history.
FULL_READ_CHAR_BUDGETS = {"ollama": 40_000, "greenpt": 2_000_000}

# Per-model budgets (~4 chars/token) for models listed in the chat UI.
# Falls back to FULL_READ_CHAR_BUDGETS[backend] for unlisted models.
MODEL_CONTEXT_CHARS = {
    "qwen2.5:3b-instruct": 40_000,
    # 1M-token windows ≈ 4M chars at ~4 chars/token. Budget 3M chars
    # (≈750k tokens) so the answer plus chat history still fit with
    # headroom; larger collections fall back to excerpt mode.
    "glm-5.3-flash": 3_000_000,
    "glm-5.3": 3_000_000,
    "deepseek-v4.1-flash-1017": 3_000_000,
    "kimi-k3.1-pro": 3_000_000,
}

SYSTEM_PROMPT = (
    "You answer questions about the list of context chunks: papers "
    "(PDFs), source code, and notes. Answer ONLY from the numbered context "
    "chunks in the user message. Cite the chunk you used inline as [1], [2] "
    "right after each claim. Prefer quoting exact identifiers, function "
    "names and file locations from the chunks. Do not create Markdown links "
    "or URLs; use only the inline chunk citations. If the chunks do not "
    "contain the answer, say so plainly — never guess. A CORPUS OVERVIEW "
    "listing every indexed file (names only, no text) may be included: use "
    "it to know what exists in the collections, but statements about file "
    "content still require a cited chunk or an explicit 'not in the context'."
)


# Chunk-number citations like [1], [2, 3], [4-6] — mirrors app.py's
# CITATION_MARKER. Not followed by "(" so [text](url) links stay intact.
_CITATION_MARKER = re.compile(r"\[(\d{1,2}(?:\s*[,;-]\s*\d{1,2})*)\](?!\()")


def _strip_citations(text):
    """Remove [N] chunk citations from older turns before sending history.

    Context chunks renumber on every message, so a "[3]" from a previous
    turn points at a different chunk in the new context block — stale
    markers in history invite the model to mix up citations.
    """
    return _CITATION_MARKER.sub("", text or "")


def _model(backend):
    return CHAT_MODEL or DEFAULT_MODELS.get(backend, "ollama")


def _label(result):
    """One-line identifier for a hit, matching the Search tab's rendering."""
    name = Path(result.get("path") or result.get("paper") or "?").name
    folder = result.get("folder") or "pdfs"
    if folder == "pdfs":
        papers_json = result.get("pages") or []
        return f"{name} · p.{papers_json[0]}" if papers_json else name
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


# Spans closer than this merge into one; chunk boundaries leave small
# gaps (a few lines) but a far-apart hit stays a separate citation.
_MERGE_LINE_GAP = 10


def _merge_line_span(lines_list):
    """Merge a list of "start-end" / "start" line spans into ranges.

    Overlapping, adjacent or near-adjacent chunks of the same file
    collapse into minimal covering spans, so citations read
    "README.md · lines 2-86" instead of dozens of overlapping fragments.
    Spans separated by more than ``_MERGE_LINE_GAP`` lines stay apart.
    """
    spans = []
    for lines in lines_list or []:
        match = re.match(r"\s*(\d+)(?:\s*[-–]\s*(\d+))?", str(lines or ""))
        if not match:
            continue
        start = int(match.group(1))
        end = int(match.group(2) or match.group(1))
        spans.append((start, end))
    if not spans:
        return None
    spans.sort()
    merged = [list(spans[0])]
    for start, end in spans[1:]:
        if start <= merged[-1][1] + _MERGE_LINE_GAP:  # overlap or small gap
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    if len(merged) == 1:
        start, end = merged[0]
        return str(start) if start == end else f"{start}-{end}"
    return " & ".join(f"{s}-{e}" if s != e else str(s) for s, e in merged)


def _condense_citations(results, limit=None):
    """Collapse results into one entry per (paper, merged span).

    Deep-read results are one per chunk and chunking deliberately
    overlaps, so the citation list otherwise repeats the same file with
    dozens of overlapping line spans. This keeps one representative
    (the longest text, so citations stay informative) per file/span-group
    and records which 1-indexed context chunk numbers each entry covers
    (``chunk_numbers``) so inline [N] citations still resolve.
    """
    grouped = {}
    order = []
    for number, r in enumerate(results, start=1):
        key = (r.get("paper_id"), r.get("folder") or "pdfs")
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append((number, r))
    condensed = []
    for key in order:
        group = grouped[key]
        lines = _merge_line_span([r.get("lines") for _, r in group])
        # Representative: longest chunk text keeps the citation useful.
        best = max((r for _, r in group), key=lambda r: len(r.get("text", "")))
        entry = dict(best)
        if lines:
            entry["lines"] = lines
        # PDFs: merge cited pages into one contiguous label span.
        if (entry.get("folder") or "pdfs") == "pdfs":
            all_pages = sorted({p for _, r in group for p in (r.get("pages") or [])})
            if all_pages:
                entry["pages"] = (
                    [all_pages[0], all_pages[-1]]
                    if all_pages[-1] - all_pages[0] > 1
                    else [all_pages[0]]
                )
        entry["citation_count"] = len(group)
        entry["chunk_numbers"] = [n for n, _ in group]
        condensed.append(entry)
    return condensed[:limit] if limit else condensed


def _context_block(results):
    parts = []
    for i, r in enumerate(results, start=1):
        parts.append(f"[{i}] {_label(r)}\n{r['text']}")
    return "\n\n".join(parts)


# ------------------------------------------------------------------
# Whole-collection awareness: manifest of every indexed file
# ------------------------------------------------------------------


def _collection_manifests(sources=None):
    """Per-collection file inventory (titles only — never chunk text).

    Returns ``[{"name": str, "entries": [str]}]``, one per available
    collection scoped to ``sources`` (None = every collection).
    Chunk text must NEVER enter this block; it is an inventory, not context.
    """
    manifests = []

    # Per-source collections, plus legacy layout (papers.json in the root).
    papers_files = (
        sorted(COLLECTION_ROOT.glob("*/papers.json"))
        if COLLECTION_ROOT.is_dir()
        else []
    )
    legacy = COLLECTION_ROOT / "papers.json"
    if legacy.exists():
        papers_files.append(legacy)

    for papers_path in papers_files:
        collection_id = (
            papers_path.parent.name if papers_path.parent != COLLECTION_ROOT else "pdfs"
        )
        if sources is not None and collection_id not in sources:
            continue
        try:
            papers = load_json(papers_path)
        except (OSError, json.JSONDecodeError):
            continue
        if not papers:
            continue
        entries = sorted(Path(p.get("path", "?")).name for p in papers)
        manifests.append({"name": collection_id, "entries": entries})
    return manifests


def _manifest_block(manifests):
    """Render the corpus manifest: names only, chunk text excluded."""
    if not manifests:
        return ""
    sizes = ", ".join(f"{m['name']} ({len(m['entries'])} files)" for m in manifests)
    lines = [f"CORPUS OVERVIEW — indexed collections: {sizes}"]
    for m in manifests:
        lines.append(f"Collection '{m['name']}':")
        lines.extend(f"- {entry}" for entry in m["entries"][:MAX_MANIFEST_FILES])
        if len(m["entries"]) > MAX_MANIFEST_FILES:
            lines.append(f"- … and {len(m['entries']) - MAX_MANIFEST_FILES} more")
    return "\n".join(lines)


# ------------------------------------------------------------------
# Deep read: inline whole collections (not just similarity hits)
# ------------------------------------------------------------------

FULL_READ_HEADER = (
    "FULL READ — complete text of the scoped collections, no retrieval. "
    "The numbered blocks below contain the full indexed text of these "
    "collections; every file is available, not only similar passages."
)


def _chunk_label_for_full_read(chunk, paper_by_id, source):
    label = Path(paper_by_id[chunk["paper_id"]]["path"]).name
    if chunk.get("lines"):
        label += f" · lines {chunk['lines']}"
    if chunk.get("pages"):
        label += f" · p.{chunk['pages'][0]}"
    return f"[{source}] {label}"


def _load_full_chunks(sources, char_budget):
    """Inlined whole collections the budget allows + report on the rest.

    Returns ``(inlined, skipped)`` where ``inlined`` is a list of
    pseudo-result dicts (chunk text + metadata, ``deep_read=True``) and
    ``skipped`` maps collection names that did not fit to
    ``{"chars": n, "chunks": n}`` so the caller can fall back to excerpts
    and tell the model what it has NOT received in full.

    Collections are packed smallest-first: many small collections never
    block a big one, and collection order in the prompt stays document
    order within each collection. Layout mirrors search_collection:
    ``collection/<source>/`` plus the legacy ``collection/`` fallback.
    """
    from zotero_search.main import source_dir

    inlined = []
    skipped = {}
    spent = 0

    candidates = []
    for s in sources:
        d = source_dir(s)
        chunks_path = d / "chunks.json"
        papers_path = d / "papers.json"
        if not (chunks_path.exists() and papers_path.exists()):
            continue
        chunks = load_json(chunks_path)
        size = sum(len(c.get("text", "")) for c in chunks)
        candidates.append((size, s, chunks, d))

    for size, s, chunks, d in sorted(candidates):
        if size > char_budget - spent:
            skipped[s] = {"chars": size, "chunks": len(chunks)}
            continue  # whole collection does not fit — hybrid excerpts instead
        spent += size
        papers_by_id = {p["paper_id"]: p for p in load_json(d / "papers.json")}
        for chunk in chunks:
            paper = papers_by_id.get(chunk.get("paper_id"))
            if not paper:
                continue
            inlined.append(
                {
                    "score": 0.0,
                    "paper": paper["name"],
                    "paper_id": chunk["paper_id"],
                    "pages": chunk.get("pages"),
                    "text": chunk.get("text", ""),
                    "path": paper.get("path"),
                    "folder": chunk.get("folder", s),
                    "filetype": chunk.get("filetype", ""),
                    "lines": chunk.get("lines"),
                    "heading": chunk.get("heading"),
                    "source": s,
                    "deep_read": True,
                    "label": _chunk_label_for_full_read(chunk, papers_by_id, s),
                }
            )
    return inlined, skipped


def _post_json(url, payload, headers=None, timeout=180):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_ollama(messages, model=None):
    data = _post_json(
        f"{OLLAMA_URL}/api/chat",
        {"model": model or _model("ollama"), "messages": messages, "stream": False},
    )
    return data["message"]["content"]


def _call_greenpt(messages, model=None):
    url = os.environ.get(
        "GREENPT_CHAT_URL",
        "https://api.greenpt.ai/v1/chat/completions",
    )
    data = _post_json(
        url,
        {"model": model or _model("greenpt"), "messages": messages, "stream": False},
        headers={"Authorization": f"Bearer {os.environ.get('GREENPT_API_KEY', '')}"},
    )
    return data["choices"][0]["message"]["content"]


_CALLERS = {"ollama": _call_ollama, "greenpt": _call_greenpt}


def chat_answer(
    query,
    k=8,
    sources=None,
    history=None,
    extra_results=None,
    full_corpus_manifest=False,
    full_context=False,
    full_context_chars=None,
    backend=None,
    model=None,
):
    """Answer ``query`` from the indexed collections.

    Returns ``{"answer": str, "results": [context used, in citation order]}``.

    Default (retrieval) mode: top-k similarity chunks plus a names-only
    CORPUS OVERVIEW manifest.

    ``full_context=True`` (deep read): instead of retrieval, the indexed
    text of every scoped collection is inlined whole, in document order,
    so the model reads entire collections rather than ~10 similarity hits.
    Only collections that fit the char budget are included; the budget
    resolves as ``full_context_chars`` > ``ZS_FULL_CONTEXT_CHARS`` env >
    ``FULL_READ_CHAR_BUDGETS[backend]``. Deep-read results carry
    ``deep_read=True`` and keep ``lines``/``pages`` so citations link.

    ``full_corpus_manifest`` also lists names of OUT-of-scope collections
    in deep-read mode. ``backend``/``model`` override env defaults.
    """
    backend = (backend or os.environ.get("ZS_CHAT_BACKEND", CHAT_BACKEND)).lower()
    model = model or CHAT_MODEL
    deep_read = None

    if full_context:
        source_ids = (
            sources
            if sources is not None
            else [m["name"] for m in _collection_manifests()]
        )
        budget = (
            full_context_chars
            or int(os.environ.get("ZS_FULL_CONTEXT_CHARS", 0))
            or (MODEL_CONTEXT_CHARS.get(model) if model else None)
            or FULL_READ_CHAR_BUDGETS.get(backend, 40_000)
        )
        full_read, skipped = _load_full_chunks(source_ids, budget)

        # Never silently drop oversized collections: add similarity
        # excerpts for them so the model knows the content exists, and
        # label them excerpt-only so it can qualify its answers.
        excerpt_results = []
        for s in skipped:
            for r in _dedup(search_collection(query, k=k, sources=[s])):
                r["deep_read"] = False
                r["excerpt_of"] = s
                excerpt_results.append(r)

        results = full_read + excerpt_results
        deep_read = {
            "inlined": [s for s in source_ids if s not in skipped],
            "excerpted": skipped,
        }

        # The model must KNOW what it received in full vs. partially.
        scope_lines = []
        if deep_read["inlined"]:
            scope_lines.append(
                "FULL READ (complete text inlined, document order): "
                + ", ".join(deep_read["inlined"])
            )
        if skipped:
            too_big = ", ".join(
                f"{s} ({info['chars'] / 1e6:.1f}M chars)" for s, info in skipped.items()
            )
            scope_lines.append(
                f"EXCERPTS ONLY (too large to inline: {too_big}) — the "
                "numbered chunks from these collections are search hits, "
                "not the whole collection; qualify statements about them."
            )
        manifest_text = "\n".join(scope_lines)
        context_header = FULL_READ_HEADER if full_read else None
    else:
        results = _dedup(
            [*(extra_results or []), *search_collection(query, k=k, sources=sources)]
        )[:MAX_CONTEXT_CHUNKS]
        manifest_text = _manifest_block(
            _collection_manifests(None if full_corpus_manifest else sources)
        )

    if not results:
        if full_context:
            return {
                "answer": (
                    "No collection in the current scope fits the deep-read "
                    "char budget. Narrow the scope, raise ZS_FULL_CONTEXT_CHARS, "
                    "or turn full context off."
                ),
                "results": [],
                "deep_read": deep_read,
            }
        # No chunk matched — still tell the user what the corpus contains.
        if manifest_text:
            return {
                "answer": (
                    "No chunks matched, but the corpus overview lists what "
                    "is indexed:\n" + manifest_text
                ),
                "results": [],
                "deep_read": None,
            }
        return {
            "answer": (
                "I found no relevant chunks in the indexed collections. "
                "Build the missing source in the Build tab, widen the "
                "search scope, or rephrase the question."
            ),
            "results": [],
            "deep_read": None,
        }

    if full_context:
        context_block = "\n\n".join(
            f"[{i}] {r['source']} · {_label(r)}\n{r['text']}"
            for i, r in enumerate(results, 1)
        )
    else:
        context_block = _context_block(results)
        context_header = None

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in (history or [])[-HISTORY_TURNS:]:
        if msg.get("role") in ("user", "assistant"):
            content = _strip_citations(msg["content"])
            if content:
                messages.append({"role": msg["role"], "content": content})
    messages.append(
        {
            "role": "user",
            "content": "\n\n".join(
                part
                for part in (
                    manifest_text,
                    context_header,
                    f"Question: {query}\n\nContext chunks:\n\n{context_block}",
                )
                if part
            ),
        }
    )

    try:
        answer = _CALLERS[backend](messages, model=model)
    except KeyError:
        raise RuntimeError(f"Unknown chat backend: {backend!r}") from None

    # Chunk text still backs the answer, but citations collapse to one
    # entry per file: without this, deep reads list every overlapping
    # chunk of the same document, and retrieval mode can surface
    # several overlapping chunks of one file among the top-k hits.
    results = _condense_citations(results)
    return {"answer": answer, "results": results, "deep_read": deep_read}
