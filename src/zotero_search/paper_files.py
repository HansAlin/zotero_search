from pathlib import Path
import sys
# Project root: src/zotero_search/paper_files.py → up three levels.
# (CWD-relative like main.py would also work when launched from the repo,
# but this stays correct no matter where streamlit is started from.)
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
import os
import json
from urllib.parse import parse_qs, urlparse
import re
import html
import subprocess
import threading
from io import BytesIO
import subprocess
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import streamlit as st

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

# Per-source collections live in collection/<source>/
def papers_json_path():
    pdfs = ROOT / "collection" / "pdfs" / "papers.json"
    if pdfs.exists():
        return pdfs
    return ROOT / "collection" / "papers.json"  # pre-migration layout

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

