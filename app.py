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
from zotero_search.main import list_collections, search_collection

try:
    from zotero_search.explain import explain_results

    HAS_EXPLAIN = True
except ImportError:
    HAS_EXPLAIN = False

try:
    from zotero_search.chat import chat_answer

    HAS_CHAT = True
except ImportError:
    HAS_CHAT = False


# Per-source collections live in collection/<source>/
def papers_json_path():
    pdfs = ROOT / "collection" / "pdfs" / "papers.json"
    if pdfs.exists():
        return pdfs
    return ROOT / "collection" / "papers.json"  # pre-migration layout


class PaperPDFHandler(SimpleHTTPRequestHandler):
    """Serve only source files explicitly listed in built collections.

    Files are looked up by paper_id so paths never come from request input.
    """

    _cache = {"mtime": None, "by_id": {}}

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    @classmethod
    def paper_paths(cls):
        papers_files = list((ROOT / "collection").glob("*/papers.json"))
        legacy_papers = ROOT / "collection" / "papers.json"
        if legacy_papers.exists():
            papers_files.append(legacy_papers)
        fingerprint = tuple(
            (str(path), path.stat().st_mtime_ns)
            for path in papers_files
            if path.exists()
        )
        if cls._cache["mtime"] != fingerprint:
            by_id = {}
            for papers_json in papers_files:
                try:
                    with open(papers_json, encoding="utf-8") as f:
                        papers = json.load(f)
                except (OSError, json.JSONDecodeError):
                    continue
                for paper in papers:
                    path = Path(paper["path"])
                    if not path.is_absolute():
                        path = ROOT / path
                    if os.path.isfile(path):
                        by_id[paper["paper_id"]] = str(path)
            cls._cache.update(mtime=fingerprint, by_id=by_id)
        return cls._cache["by_id"]

    def send_head(self):
        parsed = urlparse(self.path)
        pdf_match = re.match(r"^/paper/([0-9a-f]+)\.pdf$", parsed.path)
        source_match = re.match(r"^/source/([0-9a-f]+)$", parsed.path)
        match = pdf_match or source_match
        path = match and self.paper_paths().get(match.group(1))
        if not path or not os.path.isfile(path):
            self.send_error(404, "File not found")
            return None
        if source_match:
            source_path = Path(path)
            if source_path.suffix.lower() == ".pdf":
                self.send_error(404, "Text source not found")
                return None
            try:
                content = source_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                self.send_error(404, "File not found")
                return None
            line_number = parse_qs(parsed.query).get("line", ["1"])[0]
            try:
                target_line = max(1, int(line_number))
            except ValueError:
                target_line = 1
            rendered_lines = []
            for number, line in enumerate(content.splitlines(), start=1):
                current = ' class="target"' if number == target_line else ""
                rendered_lines.append(
                    f'<div id="L{number}"{current}>'
                    f'<a href="#L{number}">{number:>5}</a> '
                    f"<code>{html.escape(line)}</code></div>"
                )
            title = html.escape(source_path.name)
            document = (
                '<!doctype html><meta charset="utf-8">'
                f"<title>{title}</title><style>"
                "body{margin:0;background:#f5f5f2;color:#222;font:14px monospace}"
                "header{position:sticky;top:0;padding:12px 20px;background:#fff;"
                "border-bottom:1px solid #ccc}main{padding:12px 0}"
                "div{display:flex;min-height:1.5em;padding:0 16px}"
                "a{width:5em;flex:none;text-align:right;padding-right:1em;"
                "color:#777;text-decoration:none}code{white-space:pre-wrap}"
                ".target{background:#fff2a8}"
                "</style><header>"
                f"<strong>{title}</strong> · line {target_line}</header><main>"
                f"{''.join(rendered_lines)}</main>"
                f"<script>location.hash='L{target_line}'</script>"
            )
            body = document.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return BytesIO(body)
        self.send_response(200)
        self.send_header(
            "Content-Type", "application/pdf" if pdf_match else "text/plain"
        )
        self.send_header("Content-Length", str(os.path.getsize(path)))
        self.end_headers()
        return open(path, "rb")

    def do_GET(self):
        parsed = urlparse(self.path)
        open_match = re.fullmatch(r"/open/([0-9a-f]+)", parsed.path)
        if not open_match:
            return super().do_GET()

        path = self.paper_paths().get(open_match.group(1))
        if not path or not os.path.isfile(path) or Path(path).suffix.lower() == ".pdf":
            self.send_error(404, "Source file not found")
            return

        try:
            target_line = max(1, int(parse_qs(parsed.query).get("line", ["1"])[0]))
        except ValueError:
            target_line = 1

        try:
            subprocess.Popen(
                ["code", "--reuse-window", "--goto", f"{path}:{target_line}"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            message = html.escape(str(exc))
            self._send_html(
                500,
                "Could not open VS Code",
                f"<p>Unable to start the VS Code command-line launcher: {message}</p>",
            )
            return

        self.send_response(204)
        self.end_headers()

    def _send_html(self, status, title, content):
        body = (
            "<!doctype html><meta charset='utf-8'>"
            f"<title>{html.escape(title)}</title>"
            "<body style='font:16px system-ui;max-width:40rem;margin:4rem auto;padding:0 1rem'>"
            f"<h1>{html.escape(title)}</h1>{content}</body>"
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@st.cache_resource
def start_pdf_server():
    """Serve result PDFs on localhost so result links open in the browser."""
    for port in range(8502, 8512):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), PaperPDFHandler)
        except OSError:
            continue
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{port}"
    return None


def paper_url(base_url, paper_id, page=None):
    url = f"{base_url}/paper/{paper_id}.pdf"
    if page:
        url += f"#page={int(page)}"
    return url


def source_url(base_url, paper_id, lines=None):
    try:
        line = int(str(lines).split("-", 1)[0]) if lines else 1
    except ValueError:
        line = 1
    return f"{base_url}/source/{paper_id}?line={max(1, line)}"


def source_open_url(base_url, paper_id, lines=None):
    try:
        line = int(str(lines).split("-", 1)[0]) if lines else 1
    except ValueError:
        line = 1
    return f"{base_url}/open/{paper_id}?line={max(1, line)}"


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


CITATION_MARKER = re.compile(r"\[(\d{1,2}(?:\s*[,;-]\s*\d{1,2})*)\](?!\()")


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


def resolve_inline_citations(answer, results):
    """Turn [1]-style chunk citations into links to the cited source.

    ``[1]``, ``[2, 3]`` and ``[4-6]`` markers map to the 1-indexed context
    chunks the model received. Markers pointing outside the result set, or
    to sources that cannot be linked, are left as plain text.
    """

    def replace_marker(match):
        for number in (int(n) for n in re.findall(r"\d{1,2}", match.group(1))):
            if not 1 <= number <= len(results):
                continue
            result = results[number - 1]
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


def render_vscode_link(label, paper_id, lines=None, code_label=False):
    url = html.escape(source_open_url(PDF_BASE_URL, paper_id, lines), quote=True)
    label = html.escape(label)
    if code_label:
        label = f"<code>{label}</code>"
    st.markdown(
        f'<a href="{url}" data-source-open>{label}</a>',
        unsafe_allow_html=True,
    )


PDF_BASE_URL = start_pdf_server()
st.html(
    "<script>"
    "if (!document.documentElement.dataset.sourceOpenHandler) {"
    "document.documentElement.dataset.sourceOpenHandler = 'installed';"
    "document.addEventListener('click', (event) => {"
    "const link = event.target.closest('a[data-source-open]');"
    "if (!link) return;"
    "event.preventDefault();"
    "event.stopPropagation();"
    "fetch(link.href, {mode: 'no-cors', cache: 'no-store'});"
    "});"
    "}"
    "</script>",
    unsafe_allow_javascript=True,
)

st.title("Zotero Search")

model_options_by_backend = {
    "local": [
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-large-en-v1.5",
        "sentence-transformers/all-MiniLM-L6-v2",
    ],
    "mistral": ["mistral-embed"],
    "nebius": ["BAAI/bge-multilingual-gemma2"],
    "greenpt": [
        "green-embedding",
        "qwen3-embedding-8b",
        "bge-multilingual-gemma2",
    ],
}

location_option = ["local", "mistral", "nebius", "greenpt"]

# Chat provider ("local" = ollama) maps to chat model IDs.
chat_options_by_provider = {
    "local (ollama)": ["qwen2.5:3b-instruct"],
    "greenpt": [
        "glm-5.3-flash",
        "glm-5.3",
        "deepseek-v4.1-flash-1017",
        "kimi-k3.1-pro",
    ],
}

tab1, tab2, tab3 = st.tabs(["Build", "Search", "Chat"])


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


def _group_label(name, members, indexed_collections):
    """Button label like 'ldmx (3/4)' showing live vs stored member count."""
    live = sum(1 for c in members if c in indexed_collections)
    return (
        f"{name} ({live})"
        if live == len(members)
        else f"{name} ({live}/{len(members)})"
    )


def _group_buttons(scope_key, indexed_collections):
    """One-click group quick-picks above a scope multiselect.

    ``scope_key`` is the session-state key of the multiselect to drive
    (e.g. "search_scope"). Reruns are handled by the caller naturally:
    the button writes the session state *before* the multiselect is
    created, so the same run already renders the new selection — no
    st.rerun() needed.
    """
    for group_name, members in load_groups().items():
        if st.button(
            _group_label(group_name, members, indexed_collections),
            key=f"group_{scope_key}_{group_name}",
        ):
            live = [c for c in members if c in indexed_collections]
            if live:
                st.session_state[scope_key] = list(dict.fromkeys(live))
    for prefix, members in builtin_groups(list(indexed_collections)).items():
        if st.button(
            _group_label(f"▸ {prefix}", members, indexed_collections),
            key=f"builtin_{scope_key}_{prefix}",
            help=f"Auto group: every collection starting with '{prefix}-'",
        ):
            st.session_state[scope_key] = list(members)


def _manage_groups_ui(indexed_collections):
    """Save the current search scope as a named group / delete saved groups."""
    saved = load_groups()
    current_scope = st.session_state.get("search_scope", [])
    default_name = "+".join(current_scope[:3]) or ""
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        new_name = st.text_input(
            "Group name",
            value=default_name,
            key="new_group_name",
            placeholder="e.g. ldmx+pflib",
            help="Saves the current Search scope as a reusable group.",
            label_visibility="collapsed",
        )
    with col2:
        if st.button("💾 Save group") and new_name.strip():
            try:
                save_group(new_name.strip(), current_scope)
                st.toast(f"Saved group '{new_name.strip()}'")
            except ValueError as exc:
                st.error(str(exc))
    with col3:
        if saved:
            doomed = st.selectbox(
                "Delete group",
                list(saved),
                key="delete_group_pick",
                label_visibility="collapsed",
            )
            if st.button("🗑 Delete", key="delete_group_btn"):
                delete_group(doomed)
                st.toast(f"Deleted group '{doomed}'")


with tab1:
    source = st.selectbox("Source", list(SOURCES.keys()))
    src_cfg = SOURCES[source]
    default_source_dir = src_cfg["dir"]
    if source == "pdfs":
        zotero_storage = Path.home() / "Zotero" / "storage"
        if (
            zotero_storage.is_dir()
            and Collection(
                zotero_storage, source=source, globs=src_cfg["globs"]
            )._source_files()
        ):
            default_source_dir = str(zotero_storage)

    local_selection = st.selectbox("Location", location_option)
    selected_model = st.selectbox(
        "Embedding model", model_options_by_backend[local_selection]
    )

    folder_key = f"source_folder_{source}"
    if folder_key in st.session_state:
        current_path = Path(st.session_state[folder_key]).expanduser()
        default_path = Path(default_source_dir).expanduser()
        if not default_path.is_absolute():
            default_path = ROOT / default_path
        if (
            current_path.resolve() == ROOT
            and default_path.is_dir()
            and Collection(
                default_path, source=source, globs=src_cfg["globs"]
            )._source_files()
        ):
            st.session_state[folder_key] = str(default_path)

    folder_path = st.text_input(
        "File or folder to index",
        value=default_source_dir,
        key=folder_key,
        help=f"Enter one supported {source} file or a folder of files to index. "
        "Folders are scanned recursively.",
    )

    name_context = (source, folder_path)
    if st.session_state.get("collection_name_context") != name_context:
        st.session_state["collection_name_context"] = name_context
        st.session_state["collection_name"] = suggest_collection_name(
            folder_path, source
        )
    collection_name = st.text_input("Collection name", key="collection_name")

    force_rebuild = st.checkbox(
        "Rebuild collection from source",
        help="Re-extract and re-embed all supported files, replacing the existing index.",
    )

    if st.button("Build / update collection"):
        action = "Rebuilding" if force_rebuild else "Building / updating"
        try:
            with st.spinner(f"{action} {source} index..."):
                result = build_collection(
                    data_dir=folder_path,
                    model_name=selected_model,
                    backend=local_selection,
                    source=source,
                    collection_name=collection_name,
                    force_rebuild=force_rebuild,
                )
        except ValueError as exc:
            st.error(str(exc))
        else:
            if result["papers"] == 0:
                st.warning(
                    f"No supported files were found in '{folder_path}'. Files in folders "
                    "excluded by .gitignore are skipped. Choose the folder containing "
                    "your files directly. Zotero PDFs are usually under ~/Zotero/storage."
                )
            else:
                st.success(
                    f"Indexed {result['papers']} files and {result['chunks']} chunks "
                    f"({result.get('new_chunks', 0)} new) in '{result['collection_name']}'"
                )
                selected_collections = st.session_state.get("search_scope", [])
                st.session_state["search_scope"] = list(
                    dict.fromkeys([*selected_collections, result["collection_id"]])
                )

    st.divider()
    _manage_groups_ui(list_collections())

with tab2:
    indexed_collections = list_collections()
    indexed_sources = list(indexed_collections)
    if not indexed_sources:
        st.info("No searchable collections yet. Build a source in the Build tab first.")

    if "search_scope" not in st.session_state:
        st.session_state["search_scope"] = indexed_sources
    else:
        st.session_state["search_scope"] = [
            collection_id
            for collection_id in st.session_state["search_scope"]
            if collection_id in indexed_collections
        ]

    _group_buttons("search_scope", indexed_collections)

    scope = st.multiselect(
        "Search scope",
        indexed_sources,
        format_func=lambda collection_id: indexed_collections[collection_id],
        key="search_scope",
        help="Choose which indexed sources to search. Leave empty to search all indexed sources.",
    )
    k = st.slider("Results per source", 3, 10, 5)

    show_explanations = (
        st.toggle(
            "Explain results",
            value=HAS_EXPLAIN,
            disabled=not HAS_EXPLAIN,
            help="LLM writes a one-line reason per hit, then answers the question",
        )
        if hasattr(st, "toggle")
        else st.checkbox("Explain results", value=HAS_EXPLAIN, disabled=not HAS_EXPLAIN)
    )

    query = st.text_input("Ask a question", disabled=not indexed_sources)
    if query:
        sources_arg = scope or None
        try:
            results = search_collection(query, k=k, sources=sources_arg)
        except RuntimeError as exc:
            st.error(str(exc))
            results = []

        if not results:
            st.warning(
                "No matching results. Build the collection for the selected "
                "sources in the Build tab first."
            )
        else:
            if show_explanations:
                with st.spinner("Explaining results..."):
                    try:
                        explanation = explain_results(query, results)
                        st.info(explanation)
                    except Exception as exc:
                        st.caption(f"Explanation failed: {exc}")

            available_sources = PaperPDFHandler.paper_paths()
            for i, result in enumerate(results, start=1):
                render_result(i, result, available_sources)

            # --- NEW: hand the result set over to the Chat tab --------
            if HAS_CHAT:
                if st.button("💬 Discuss these results in Chat"):
                    st.session_state["chat_seed"] = {
                        "query": query,
                        "results": results,
                    }
                    st.info(
                        "Results loaded as chat context — open the **Chat** tab "
                        "and ask a follow-up."
                    )

with tab3:
    if not HAS_CHAT:
        st.info(
            "Chat is disabled: `src/zotero_search/chat.py` not found. "
            "Add the module to enable this tab."
        )
    elif not indexed_sources:
        st.info("Nothing to chat about yet — build a source in the Build tab first.")
    else:
        if "chat_scope" not in st.session_state:
            st.session_state["chat_scope"] = [
                collection_id
                for collection_id in st.session_state.get("search_scope", [])
                if collection_id in indexed_collections
            ]
        else:
            st.session_state["chat_scope"] = [
                collection_id
                for collection_id in st.session_state["chat_scope"]
                if collection_id in indexed_collections
            ]

        _group_buttons("chat_scope", indexed_collections)

        chat_scope = st.multiselect(
            "Chat retrieval scope",
            indexed_sources,
            format_func=lambda collection_id: indexed_collections[collection_id],
            key="chat_scope",
            help="Collections searched for context on every message. "
            "Leave empty to search all indexed collections.",
        )
        chat_k = st.slider("Context chunks (k)", 3, 10, 8, key="chat_k")

        # Deep read bypasses retrieval and inlines whole collections.
        # greenpt models (1M ctx) handle full small collections; keep off
        # for ollama unless the collection is tiny.
        chat_provider = st.selectbox(
            "Chat provider",
            list(chat_options_by_provider),
            key="chat_provider",
            help="Local (ollama) runs entirely on your machine. "
            "greenpt calls the GreenPT API — set GREENPT_API_KEY in .env.",
        )
        full_context = st.toggle(
            "Full context (deep read)",
            value=False,
            help="Inline the ENTIRE indexed text of the scoped collections "
            "instead of similarity-ranked chunks. Requires a long-context "
            "model; skipped collections that exceed the budget are skipped "
            "whole. Budget: greenpt ≈800k chars, ollama ≈40k chars — "
            "override with ZS_FULL_CONTEXT_CHARS.",
        )
        default_chat_model = {
            "local (ollama)": os.environ.get("ZS_CHAT_MODEL", "qwen2.5:3b-instruct"),
            "greenpt": os.environ.get("GREENPT_CHAT_MODEL", "glm-5.3-flash"),
        }
        _provider_models = chat_options_by_provider[chat_provider]
        chat_model = st.selectbox(
            "Chat model",
            _provider_models,
            index=(
                _provider_models.index(default_chat_model[chat_provider])
                if default_chat_model[chat_provider] in _provider_models
                else 0
            ),
            key="chat_model",
        )
        backend_name = "ollama" if chat_provider.startswith("local") else chat_provider

        if "chat_messages" not in st.session_state:
            st.session_state["chat_messages"] = []

        # Context seeded from the Search tab's "Discuss these results" button
        seed = st.session_state.pop("chat_seed", None)
        if seed:
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": (
                        f"Loaded {len(seed['results'])} results for "
                        f"“{seed['query']}” from the Search tab as context. "
                        "Ask a follow-up below."
                    ),
                    "results": seed["results"],
                }
            )
            st.session_state["chat_context_results"] = seed["results"]

        available_sources = PaperPDFHandler.paper_paths()
        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                content = msg["content"]
                if msg.get("results"):
                    content = resolve_answer_links(
                        html.escape(content, quote=False), msg["results"]
                    )
                    content = resolve_inline_citations(content, msg["results"])
                    st.markdown(content, unsafe_allow_html=True)
                else:
                    st.markdown(content)
                if msg.get("results"):
                    render_citations(msg["results"], available_sources)

        if prompt := st.chat_input("Ask anything about your indexed sources…"):
            st.session_state["chat_messages"].append(
                {"role": "user", "content": prompt}
            )
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Searching collections and thinking…"):
                    try:
                        reply = chat_answer(
                            prompt,
                            k=chat_k,
                            sources=chat_scope or None,
                            history=st.session_state["chat_messages"][:-1],
                            extra_results=st.session_state.pop(
                                "chat_context_results", None
                            ),
                            full_context=full_context,
                            backend=backend_name,
                            model=chat_model,
                        )
                    except Exception as exc:
                        reply = {"answer": f"Chat backend error: {exc}", "results": []}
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
                        parts.append(
                            "📖 read in full: " + ", ".join(dr["inlined"])
                        )
                    if dr.get("excerpted"):
                        parts.append(
                            "✂️ excerpts only (too large to inline): "
                            + ", ".join(dr["excerpted"])
                        )
                    if parts:
                        st.caption(" · ".join(parts))
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": reply["answer"],
                    "results": reply["results"],
                }
            )
