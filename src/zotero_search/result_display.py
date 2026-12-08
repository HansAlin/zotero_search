from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import html
from io import BytesIO
import json
import os
import re
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import streamlit as st
from zotero_search.build import SOURCES, build_collection, suggest_collection_name
from zotero_search.collection import Collection
from zotero_search.groups import builtin_groups, delete_group, load_groups, save_group
from zotero_search.main import (
    list_collections,
    resolve_model_and_backend,
    search_collection,
    source_dir,
)
from zotero_search.paper_files import (
    PaperPDFHandler,
    paper_url,
    source_open_url,
    start_pdf_server,
)

# app.py defines PDF_BASE_URL too by calling start_pdf_server() —
# @st.cache_resource makes that idempotent, so both calls share one
# server and get the same URL, whichever module runs first.
PDF_BASE_URL = start_pdf_server()


# Chunk-number citations like [1], [2, 3], [4-6]. Not followed by "(" so
# [text](url) links stay intact.
CITATION_MARKER = re.compile(r"\[(\d{1,2}(?:\s*[,;-]\s*\d{1,2})*)\](?!\()")

def render_citations(results, available_sources):
    """Compact clickable citation chips below a chat message."""
    citations = []
    for result in results:
        paper_id = result.get("paper_id")
        folder = result.get("folder") or "pdfs"
        name = Path(result.get("path") or result.get("paper") or "?").name
        linkable = paper_id in available_sources
        if folder == "pdfs":
            pages = result.get("pages") or [1]
            label = f"{name} · p.{pages[0]}"
            url = (
                paper_url(PDF_BASE_URL, paper_id, pages[0])
                if linkable and PDF_BASE_URL
                else None
            )
            citations.append(
                f'<a href="{html.escape(url, quote=True)}" target="_blank">'
                f"{html.escape(label)}</a>"
                if url
                else f"<code>{html.escape(label)}</code>"
            )
        else:
            lines = result.get("lines", "?")
            label = f"{name} · lines {lines}"
            if linkable:
                url = html.escape(
                    source_open_url(PDF_BASE_URL, paper_id, lines), quote=True
                )
                citations.append(
                    f'<a href="{url}" data-source-open>{html.escape(label)}</a>'
                )
            else:
                citations.append(f"<code>{html.escape(label)}</code>")
    st.html(
        "<div style='display:flex;flex-wrap:wrap;gap:8px'>"
        + " ".join(citations)
        + "</div>",
        unsafe_allow_javascript=True,
    )



def render_chat_reply(reply, available_sources):
    """Render one assistant reply: answer, citations, deep-read caption."""
    if reply["results"]:
        answer = resolve_answer_links(
            html.escape(reply["answer"], quote=False), reply["results"]
        )
        answer = resolve_inline_citations(answer, reply["results"])
        st.markdown(answer, unsafe_allow_html=True)
    else:
        st.markdown(reply["answer"])
    if reply["results"]:
        render_citations(reply["results"], available_sources)
    if reply.get("deep_read"):
        dr = reply["deep_read"]
        parts = []
        if dr.get("inlined"):
            parts.append("📖 read in full: " + ", ".join(dr["inlined"]))
        if dr.get("excerpted"):
            parts.append(
                "✂️ excerpts only (too large to inline): "
                + ", ".join(dr["excerpted"])
            )
        if parts:
            st.caption(" · ".join(parts))


def resolve_inline_citations(answer, results):
    """Turn [1]-style chunk citations into links to the cited source.

    ``[1]``, ``[2, 3]`` and ``[4-6]`` markers map to the 1-indexed context
    chunks the model received. Results may be condensed (one entry per
    file, carrying ``chunk_numbers`` listing the context indices it
    covers) — those markers resolve through that mapping. Markers pointing
    outside the result set, or to sources that cannot be linked, are left
    as plain text.
    """
    number_to_result = {}
    for index, result in enumerate(results, start=1):
        covered = result.get("chunk_numbers")
        if covered:
            for n in covered:
                number_to_result.setdefault(n, result)
        else:
            number_to_result.setdefault(index, result)

    def replace_marker(match):
        for number in (int(n) for n in re.findall(r"\d{1,2}", match.group(1))):
            result = number_to_result.get(number)
            if not result:
                continue
            url = citation_target(result)
            if not url:
                continue
            safe_url = html.escape(url, quote=True)
            if (result.get("folder") or "pdfs") == "pdfs":
                attrs = ' target="_blank" rel="noopener noreferrer"'
            else:
                attrs = " data-source-open"
            return f'<a href="{safe_url}"{attrs}>{match.group(0)}</a>'
        return match.group(0)

    return CITATION_MARKER.sub(replace_marker, answer)


def render_result(i, result, available_sources):
    """Render one search hit, switching layout on the source folder."""
    folder = result.get("folder") or "pdfs"
    paper_id = result.get("paper_id")
    pages = result.get("pages") or []

    if folder == "pdfs":
        # --- unchanged original PDF rendering ------------------------
        if PDF_BASE_URL and paper_id in available_sources:
            first_page = pages[0] if pages else 1
            url = paper_url(PDF_BASE_URL, paper_id, first_page)
            title = result["paper"]
            st.markdown(f"[Result {i}: {title}]({url})")

            if pages:
                page_links = " · ".join(
                    f"[p.{page}]({paper_url(PDF_BASE_URL, paper_id, page)})"
                    for page in pages
                )
                st.markdown(page_links)
        else:
            st.markdown(f"### Result {i}: {html.escape(result['paper'])}")
            st.write(f"Paper: {result['paper']}")
            st.write(f"Pages: {pages}")

    elif folder == "code":
        file_name = Path(result.get("path", "?")).name
        lines = result.get("lines", "?")
        filetype = result.get("filetype", "")
        if paper_id in available_sources:
            render_vscode_link(
                f"Result {i}: {file_name} · lines {lines} · {filetype}",
                paper_id,
                lines,
                code_label=True,
            )
        else:
            st.markdown(f"**Result {i}: `{file_name}`** · lines {lines} · `{filetype}`")

    else:  # notes
        file_name = Path(result.get("path", "?")).name
        heading = result.get("heading", "")
        lines = result.get("lines", "?")
        if paper_id in available_sources:
            render_vscode_link(
                f"Result {i}: {file_name} — {heading} · lines {lines}",
                paper_id,
                lines,
            )
        else:
            st.markdown(f"**Result {i}: {file_name} — {heading} · lines {lines}**")

    st.write(f"Similarity: {result['score']:.3f}")
    st.write(result["text"][:2000])
    st.markdown("---")


def render_vscode_link(label, paper_id, lines=None, code_label=False):
    url = html.escape(source_open_url(PDF_BASE_URL, paper_id, lines), quote=True)
    label = html.escape(label)
    if code_label:
        label = f"<code>{label}</code>"
    st.markdown(
        f'<a href="{url}" data-source-open>{label}</a>',
        unsafe_allow_html=True,
    )

def citation_target(result):
    """URL for a retrieved hit, or None when it cannot be linked."""
    paper_id = result.get("paper_id")
    if (
        not PDF_BASE_URL
        or not paper_id
        or paper_id not in PaperPDFHandler.paper_paths()
    ):
        return None
    if (result.get("folder") or "pdfs") == "pdfs":
        pages = result.get("pages") or [1]
        return paper_url(PDF_BASE_URL, paper_id, pages[0])
    return source_open_url(PDF_BASE_URL, paper_id, result.get("lines"))


def resolve_answer_links(answer, results):
    """Replace placeholder Markdown links with matching retrieved sources."""
    link_pattern = re.compile(r"\[([^\]]+)\]\(([^)]*)\)")

    def replace_link(match):
        label, destination = match.groups()
        parsed = urlparse(destination)
        is_placeholder = destination.strip() == "#" or (
            parsed.scheme in ("http", "https")
            and parsed.hostname in ("localhost", "127.0.0.1")
            and parsed.path in ("", "/")
            and not parsed.fragment
        )
        if not is_placeholder:
            return match.group(0)

        label_folded = label.casefold()
        line_match = re.search(
            r"\blines?\s+(\d+)(?:\s*[-–]\s*(\d+))?", label, re.IGNORECASE
        )
        target_start = int(line_match.group(1)) if line_match else None
        target_end = (
            int(line_match.group(2) or line_match.group(1)) if line_match else None
        )
        candidates = []
        for result in results:
            result_path = result.get("path") or result.get("paper") or ""
            file_name = Path(result_path).name
            if not file_name or file_name.casefold() not in label_folded:
                continue
            result_lines = re.match(
                r"\s*(\d+)(?:\s*[-–]\s*(\d+))?", str(result.get("lines", ""))
            )
            if target_start is not None:
                if not result_lines:
                    continue
                result_start = int(result_lines.group(1))
                result_end = int(result_lines.group(2) or result_lines.group(1))
                overlap = max(
                    0, min(target_end, result_end) - max(target_start, result_start) + 1
                )
                distance = max(result_start - target_end, target_start - result_end, 0)
                candidates.append((overlap, -distance, result))
            else:
                candidates.append((0, 0, result))

        if not candidates:
            matching_sources = [
                (source_id, path)
                for source_id, path in PaperPDFHandler.paper_paths().items()
                if Path(path).name.casefold() in label_folded
            ]
            if len(matching_sources) != 1:
                return match.group(0)
            source_id, source_path = matching_sources[0]
            source_path = Path(source_path)
            result = {
                "paper_id": source_id,
                "path": str(source_path),
                "folder": "pdfs"
                if source_path.suffix.casefold() == ".pdf"
                else "notes",
            }
            candidates = [((0, 0), result)]
        else:
            # A link may cite a different line span in the same retrieved file.
            # Prefer an overlapping chunk, otherwise the nearest chunk in that file.
            best_by_paper = {}
            for overlap, negative_distance, result in candidates:
                paper_id = result.get("paper_id")
                rank = (overlap, negative_distance)
                if paper_id not in best_by_paper or rank > best_by_paper[paper_id][0]:
                    best_by_paper[paper_id] = (rank, result)
            candidates = sorted(
                best_by_paper.values(), key=lambda candidate: candidate[0], reverse=True
            )
            if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
                return match.group(0)

        result = candidates[0][1]
        paper_id = result.get("paper_id")
        if not paper_id or paper_id not in PaperPDFHandler.paper_paths():
            return match.group(0)
        if (result.get("folder") or "pdfs") == "pdfs":
            if not PDF_BASE_URL:
                return match.group(0)
            pages = result.get("pages") or [1]
            url = paper_url(PDF_BASE_URL, paper_id, pages[0])
        else:
            url = source_open_url(
                PDF_BASE_URL,
                paper_id,
                target_start if target_start is not None else result.get("lines"),
            )
        safe_url = html.escape(url, quote=True)
        if (result.get("folder") or "pdfs") == "pdfs":
            return (
                f'<a href="{safe_url}" target="_blank" '
                f'rel="noopener noreferrer">{label}</a>'
            )
        return f'<a href="{safe_url}" data-source-open>{label}</a>'

    return link_pattern.sub(replace_link, answer)
