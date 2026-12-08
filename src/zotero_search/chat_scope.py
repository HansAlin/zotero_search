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
from zotero_search.paper_files import PaperPDFHandler, start_pdf_server
from zotero_search.result_display import (
    resolve_answer_links,
)


@st.cache_data(ttl=60)
def _collection_chars(collection_id):
    """Runtime char sum of a collection's indexed text (chunks.json)."""
    chunks_path = source_dir(collection_id) / "chunks.json"
    if not chunks_path.exists():
        return 0
    try:
        with open(chunks_path, encoding="utf-8") as f:
            chunks = json.load(f)
    except (OSError, json.JSONDecodeError):
        return 0
    return sum(len(c.get("text", "")) for c in chunks)


def _char_label(n):
    """Human-readable char count: 18.7M, 48.7k, 6 …"""
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}k"
    return str(n)

def _chat_scope_label(collection_id):
    """'name · backend · model · 48.7k' with markers for mismatches."""
    base = indexed_collections[collection_id]
    size = _char_label(budget_annotated[collection_id])
    if not backend_match[collection_id]:
        # e.g. '✗ backend ldmx-papers · local · bge-large · 18.7M'
        return f"✗ backend · {base} · {size}"
    if not fits[collection_id]:
        return f"✗ {base} · {size}"
    return f"{base} · {size}"
