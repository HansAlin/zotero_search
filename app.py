from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import html
import json
import os
import re
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import streamlit as st
from zotero_search.build import build_collection
from zotero_search.main import search_collection

PAPERS_JSON = ROOT / "collection" / "papers.json"


class PaperPDFHandler(SimpleHTTPRequestHandler):
    """Serves only the exact PDF files listed in collection/papers.json.

    Files are looked up by paper_id, so papers can live in any folder,
    not just data/. URLs look like /paper/<paper_id>.pdf
    """

    _cache = {"mtime": None, "by_id": {}}

    @classmethod
    def paper_paths(cls):
        try:
            mtime = PAPERS_JSON.stat().st_mtime
        except OSError:
            return {}
        if cls._cache["mtime"] != mtime:
            with open(PAPERS_JSON, encoding="utf-8") as f:
                papers = json.load(f)
            by_id = {}
            for paper in papers:
                path = Path(paper["path"])
                if not path.is_absolute():
                    path = ROOT / path
                by_id[paper["paper_id"]] = str(path)
            cls._cache.update(mtime=mtime, by_id=by_id)
        return cls._cache["by_id"]

    def send_head(self):
        match = re.match(r"^/paper/([0-9a-f]+)\.pdf$", urlparse(self.path).path)
        path = match and self.paper_paths().get(match.group(1))
        if not path or not os.path.isfile(path):
            self.send_error(404, "File not found")
            return None
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Length", str(os.path.getsize(path)))
        self.end_headers()
        return open(path, "rb")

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

location_option = [
    "local",
    "mistral",
    "nebius",
    "greenpt"]

tab1, tab2 = st.tabs(["Build", "Search"])

with tab1:
    local_selection = st.selectbox("Location", location_option)
    selected_model = st.selectbox(
        "Embedding model", model_options_by_backend[local_selection]
    )

    pdf_path = st.text_input(
        "PDF folder", value="data", help="Folder containing the PDF files to index"
    )

    if st.button("Build / update collection"):
        with st.spinner("Building index..."):
            result = build_collection(
                data_dir=pdf_path,
                model_name=selected_model,
                backend=local_selection,
            )

        st.success(f"Indexed {result['papers']} papers and {result['chunks']} chunks")

with tab2:
    query = st.text_input("Ask a question")
    if query:
        try:
            results = search_collection(query, k=5)
        except RuntimeError as exc:
            st.error(str(exc))
            results = []

        if not results:
            st.warning(
                "No collection built yet. Use the Build tab to index your PDFs first."
            )
        else:
            for i, result in enumerate(results, start=1):
                pages = result.get("pages") or []

                if PDF_BASE_URL and result.get("paper_id"):
                    first_page = pages[0] if pages else 1
                    url = paper_url(PDF_BASE_URL, result["paper_id"], first_page)
                    title = html.escape(result["paper"])
                    st.markdown(
                        f'### <a href="{url}" target="_blank">'
                        f"Result {i}: {title}</a>",
                        unsafe_allow_html=True,
                    )
                    page_links = " · ".join(
                        f'<a href="{paper_url(PDF_BASE_URL, result["paper_id"], p)}" '
                        f'target="_blank">p.{p}</a>'
                        for p in pages
                    )
                    st.markdown(f"Pages: {page_links}", unsafe_allow_html=True)
                else:
                    st.markdown(f"### Result {i}")
                    st.write(f"Paper: {result['paper']}")
                    st.write(f"Pages: {pages}")

                st.write(f"Similarity: {result['score']:.3f}")
                st.write(result["text"][:2000])
                st.markdown("---")
