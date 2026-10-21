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


def render_vscode_link(label, paper_id, lines=None, code_label=False):
    url = html.escape(source_open_url(PDF_BASE_URL, paper_id, lines), quote=True)
    label = html.escape(label)
    if code_label:
        label = f"<code>{label}</code>"
    st.html(
        f'<a href="#" data-vscode-url="{url}">{label}</a>'
        "<script>"
        "const link = document.currentScript.previousElementSibling;"
        "link.addEventListener('click', (event) => {"
        "event.preventDefault();"
        "fetch(link.dataset.vscodeUrl, {mode: 'no-cors', cache: 'no-store'});"
        "});"
        "</script>",
        unsafe_allow_javascript=True,
    )


PDF_BASE_URL = start_pdf_server()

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
        linkable = PDF_BASE_URL and paper_id in available_sources
        if folder == "pdfs":
            pages = result.get("pages") or [1]
            label = f"{name} · p.{pages[0]}"
            url = paper_url(PDF_BASE_URL, paper_id, pages[0]) if linkable else None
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
                    f'<a href="#" data-vscode-url="{url}">{html.escape(label)}</a>'
                )
            else:
                citations.append(f"<code>{html.escape(label)}</code>")
    st.html(
        "<div style='display:flex;flex-wrap:wrap;gap:8px'>"
        + " ".join(citations)
        + "</div><script>"
        "const container = document.currentScript.previousElementSibling;"
        "container.addEventListener('click', (event) => {"
        "const link = event.target.closest('a[data-vscode-url]');"
        "if (!link) return;"
        "event.preventDefault();"
        "fetch(link.dataset.vscodeUrl, {mode: 'no-cors', cache: 'no-store'});"
        "});"
        "</script>",
        unsafe_allow_javascript=True,
    )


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
        with st.spinner(f"{action} {source} index..."):
            result = build_collection(
                data_dir=folder_path,
                model_name=selected_model,
                backend=local_selection,
                source=source,
                collection_name=collection_name,
                force_rebuild=force_rebuild,
            )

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
        chat_scope = st.multiselect(
            "Chat retrieval scope",
            indexed_sources,
            format_func=lambda collection_id: indexed_collections[collection_id],
            default=[
                collection_id
                for collection_id in st.session_state.get("search_scope", [])
                if collection_id in indexed_collections
            ],
            help="Collections searched for context on every message. "
            "Leave empty to search all indexed collections.",
        )
        chat_k = st.slider("Context chunks (k)", 3, 10, 8, key="chat_k")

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
                st.markdown(msg["content"])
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
                        )
                    except Exception as exc:
                        reply = {"answer": f"Chat backend error: {exc}", "results": []}
                st.markdown(reply["answer"])
                if reply["results"]:
                    render_citations(reply["results"], available_sources)
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": reply["answer"],
                    "results": reply["results"],
                }
            )
