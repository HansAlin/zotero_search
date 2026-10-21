from pathlib import Path
import re

# Each source: a folder, its file patterns, chunking style, and a collection name
SOURCES = {
    "pdfs": {"globs": ["*.pdf"], "chunker": "pdf"},
    "code": {"globs": ["*.py", "*.js", "*.ts", "*.java", "*.go"], "chunker": "code"},
    "notes": {"globs": ["*.md", "*.txt"], "chunker": "markdown"},
}


def collection_name(source, model_name):
    slug = re.sub(r"[^a-z0-9]+", "-", model_name.lower())
    return f"{source}--{slug}"
