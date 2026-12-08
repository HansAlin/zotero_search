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
    CITATION_MARKER,
    render_citations,
    render_chat_reply,
    render_result,
    resolve_answer_links,
    resolve_inline_citations,
)
from zotero_search.chat_scope import _char_label, _collection_chars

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
    "local (ollama)": ["qwen2.5:3b-instruct",
                       "qwen3:30b-a3b-instruct-2507-q4_K_M",],
    "greenpt": [
        "glm-5.3-flash",
        "glm-5.3",
        "deepseek-v4.1-flash-1017",
        "kimi-k3.1-pro",
    ],
}

# Char budget a model can deep-read in one prompt (~4 chars/token).
# Falls back to FULL_READ_CHAR_BUDGETS[backend] for unlisted models.
MODEL_CONTEXT_CHARS = {
    # qwen2.5:3b-instruct fits an 8 GB GPU at 4-bit — keep deep reads small.
    "qwen2.5:3b-instruct": 40_000,
    "qwen3:30b-a3b-instruct-2507-q4_K_M": 28_000,
    # greenpt long-context tier: 1M-token windows ≈ 4M chars; budget
    # 3M chars (≈750k tokens) leaving room for answer + history.
    "glm-5.3-flash": 3_000_000,
    "glm-5.3": 3_000_000,
    "deepseek-v4.1-flash-1017": 3_000_000,
    "kimi-k3.1-pro": 3_000_000,

}

tab1, tab2, tab3 = st.tabs(["Build", "Search", "Chat"])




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


def _full_read_budget(backend_name):
    """Resolve the deep-read char budget exactly as chat.py does."""
    if not HAS_CHAT:
        return None
    from zotero_search.chat import FULL_READ_CHAR_BUDGETS

    return int(
        os.environ.get("ZS_FULL_CONTEXT_CHARS", 0)
        or FULL_READ_CHAR_BUDGETS.get(backend_name, 40_000)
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
        # value= only seeds the widget the FIRST time; afterwards the
        # session-state key owns it (the auto-detect block above may have
        # already written it), and passing both triggers Streamlit's
        # "default value + Session State API" warning.
        value=default_source_dir if folder_key not in st.session_state else None,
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
    scope = []
    for collection_id in indexed_sources:
        key = f"search_collection_{collection_id}"

        # Start from the current Search selection the first time this
        # checkbox is shown.
        if key not in st.session_state:
            st.session_state[key] = (
                collection_id in st.session_state["search_scope"]
            )

        if st.checkbox(indexed_collections[collection_id], key=key):
            scope.append(collection_id)

    st.session_state["search_scope"] = scope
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


with tab3:
    if not HAS_CHAT:
        st.info(
            "Chat is disabled: `src/zotero_search/chat.py` not found. "
            "Add the module to enable this tab."
        )
    elif not indexed_sources:
        st.info("Nothing to chat about yet — build a source in the Build tab first.")
    else:
        # --- 1. Choose the chat model FIRST --------------------------
        chat_provider = st.selectbox(
            "Chat provider",
            list(chat_options_by_provider),
            key="chat_provider",
            help="Local (ollama) runs entirely on your machine. "
            "greenpt calls the GreenPT API — set GREENPT_API_KEY in .env.",
        )
        backend_name = "ollama" if chat_provider.startswith("local") else chat_provider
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
        # Char budget this model can ingest in one prompt (~4 chars/token).
        model_budget = MODEL_CONTEXT_CHARS.get(
            chat_model, _full_read_budget(backend_name)
        )

        # Deep read bypasses retrieval and inlines whole collections.
        # Only offered when the chosen model can actually hold them.
        full_context = st.toggle(
            "Full context (deep read)",
            value=False,
            help="Inline the ENTIRE indexed text of the scoped collections "
            "instead of similarity-ranked chunks. Long-context models only; "
            f"'{chat_model}' can deep-read ≈{_char_label(model_budget)} of text.",
        )

        # Optionally restrict the collection list further: only
        # collections embedded on the same backend as the chat provider
        # (greenpt chat → greenpt embeddings, ollama chat → local).
        # Retrieval technically works cross-backend since every collection
        # carries its own embedder — this is a preference, not a constraint.
        provider_backend = (
        "local" if chat_provider.startswith("local") else chat_provider
        )
        collection_backends = {
        collection_id: resolve_model_and_backend(collection_id)[1]
        for collection_id in indexed_sources
        }

        budget_annotated = {
            collection_id: _collection_chars(collection_id)
            for collection_id in indexed_sources
        }
        fits = {
            collection_id: budget_annotated[collection_id] <= model_budget
            for collection_id in indexed_sources
        }
        backend_match = {
            collection_id: collection_backends[collection_id] == provider_backend
            for collection_id in indexed_sources
        }

        def _rank(collection_id):
            """Fitting + backend-matching first, then by size."""
            return (
                not (fits[collection_id] and backend_match[collection_id]),
                budget_annotated[collection_id],
            )

        usable_sources = sorted(indexed_sources, key=_rank)
        usable_sources = [
            collection_id for collection_id in usable_sources
            if backend_match[collection_id]
        ]
        unusable = [
            c
            for c in indexed_sources
            if not (fits[c] and backend_match[c])
        ]
        if unusable:
            reasons = []
            for c in unusable:
                why = []
                if not backend_match[c]:
                    why.append(f"{collection_backends[c]}-embedded")
                if not fits[c]:
                    why.append(f"{_char_label(budget_annotated[c])} text")
                reasons.append(f"{indexed_collections[c]} ({'+'.join(why)})")
            st.warning(
                f"Excluded with '{chat_model}' on '{chat_provider}': "
                + ", ".join(reasons)
                + (
                    " — hidden above."
                    if full_context
                    else " — retrieval-only (deep read will excerpt oversized ones)."
                ),
                icon="ℹ️",
            )
        if full_context:
            usable_sources = [
                c for c in usable_sources if fits[c] and backend_match[c]
            ]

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
                if collection_id in usable_sources
            ]

        if "chat_scope" not in st.session_state:
            previous = st.session_state.get("search_scope", [])
            selected = [c for c in previous if c in usable_sources]
            st.session_state["chat_scope"] = selected or list(usable_sources)
        else:
            st.session_state["chat_scope"] = [
                c for c in st.session_state["chat_scope"] if c in usable_sources
            ]

        chat_scope = []
        for collection_id in usable_sources:
            key = f"chat_collection_{collection_id}"

            if key not in st.session_state:
                st.session_state[key] = collection_id in st.session_state["chat_scope"]

            if st.checkbox(_chat_scope_label(collection_id), key=key):
                chat_scope.append(collection_id)

        st.session_state["chat_scope"] = chat_scope

        if not chat_scope:
            st.info("Select at least one collection to ask a question.")
            
        chat_k = st.slider("Context chunks (k)", 3, 10, 8, key="chat_k")

        if "chat_messages" not in st.session_state:
            st.session_state["chat_messages"] = []

        # Explicit topic reset: history is useful for follow-ups, but a new
        # question on a new topic should not carry the old context — the
        # user decides when, via this button (same pattern as ChatGPT).
        if st.button("🗑 New chat", help="Clear the conversation history "
                    "and start a fresh topic."):
            st.session_state["chat_messages"] = []
            st.session_state.pop("chat_context_results", None)
            st.rerun()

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

        # Empty scope default must respect the backend filter too:
        # "use all" means all collections valid for this setup, not
        # literally every indexed collection.
        matching_sources = [
            c for c in indexed_sources if backend_match[c]
        ] or indexed_sources
        default_scope = (
            matching_sources
            if full_context
            else [c for c in matching_sources if fits[c]] or matching_sources
        )

        # --- Escalate the last question to a deep search -------------
        # Default chats are fast (top-k similarity hits, same as the
        # Search tab). When that answer is unsatisfying, re-ask the SAME
        # question in deep-read mode in one click — the full text of the
        # scoped collections is inlined instead of similarity excerpts.
        last_user = next(
            (
                m["content"]
                for m in reversed(st.session_state["chat_messages"])
                if m["role"] == "user"
            ),
            None,
        )
        deep_eligible = [
            c for c in (chat_scope or default_scope) if fits[c] and backend_match[c]
        ]
        if (
            last_user
            and not full_context
            and deep_eligible
            and st.button(
                "🔍 Deep search this question",
                help=f"Re-ask the last question with the ENTIRE text of the "
                f"in-scope collections inlined ({_char_label(sum(_collection_chars(c) for c in deep_eligible))}) "
                "instead of similarity-ranked chunks. Slower, but the model "
                "reads every document end-to-end.",
            )
        ):
            with st.chat_message("user"):
                st.markdown(f"*{last_user}*  \n⬇️ deep search requested")
            with st.chat_message("assistant"):
                with st.spinner("Deep reading the collections and thinking…"):
                    try:
                        reply = chat_answer(
                            last_user,
                            k=chat_k,
                            sources=deep_eligible,
                            history=st.session_state["chat_messages"],
                            full_context=True,
                            backend=backend_name,
                            model=chat_model,
                        )
                    except Exception as exc:
                        reply = {
                            "answer": f"Chat backend error: {exc}",
                            "results": [],
                        }
                render_chat_reply(reply, available_sources)
            st.session_state["chat_messages"].extend(
                [
                    {"role": "user", "content": last_user},
                    {
                        "role": "assistant",
                        "content": reply["answer"],
                        "results": reply["results"],
                        "deep_read": reply.get("deep_read"),
                    },
                ]
            )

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
                            # Empty scope: default to collections matching
                            # the chosen model/provider, not everything.
                            sources=(
                                chat_scope or default_scope
                            ),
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
                render_chat_reply(reply, available_sources)
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": reply["answer"],
                    "results": reply["results"],
                }
            )
