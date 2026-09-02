from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st
from zotero_search.build import build_collection
from zotero_search.main import search_collection

st.title("Zotero Search")

model_options = [
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-large-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
]

tab1, tab2 = st.tabs(["Build", "Search"])

with tab1:
    selected_model = st.selectbox("Embedding model", model_options)
    pdf_path = st.text_input(
        "PDF folder", value="data", help="Folder containing the PDF files to index"
    )

    if st.button("Build / update collection"):
        with st.spinner("Building index..."):
            result = build_collection(
                data_dir=pdf_path,
                model_name=selected_model,
                backend="local",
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
                st.markdown(f"### Result {i}")
                st.write(f"Paper: {result['paper']}")
                st.write(f"Pages: {result['pages']}")
                st.write(f"Similarity: {result['score']:.3f}")
                st.write(result["text"][:2000])
                st.markdown("---")
