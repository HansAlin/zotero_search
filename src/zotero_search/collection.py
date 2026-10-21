from pathlib import Path
import hashlib
import fnmatch
import json
import os
from pathspec import GitIgnoreSpec

from zotero_search.pdf import PDF
from zotero_search.chunker import Chunker
from zotero_search.text_chunkers import chunk_code, chunk_markdown

IGNORED_SOURCE_DIRS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".next",
    ".pytest_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "site-packages",
    "venv",
}


class Collection:
    def __init__(self, folder, max_words=400, source="pdfs", globs=None):
        self.folder = Path(folder)
        self.chunker = Chunker(max_words)
        self.source = source
        self.globs = globs or ["*.pdf"]

        self.papers = []  # "papers" kept as name for backward compat
        self.chunks = []

    def create_paper_id(self, path):
        sha1 = hashlib.sha1()
        with open(path, "rb") as f:
            while chunk := f.read(8192):
                sha1.update(chunk)
        return sha1.hexdigest()[:12]

    def load(self, folder):
        folder = Path(folder)
        with open(folder / "papers.json", encoding="utf-8") as f:
            self.papers = json.load(f)
        with open(folder / "chunks.json", encoding="utf-8") as f:
            self.chunks = json.load(f)

    # --------------------------------------------------
    # Remove papers whose PDFs no longer exist
    # --------------------------------------------------

    def prune(self, data_dir=None):

        if data_dir is not None:
            self.folder = Path(data_dir)

        removed_paper_ids = []
        kept_papers = []

        for paper in self.papers:
            path = paper.get("path")

            if path and Path(path).exists():
                kept_papers.append(paper)

            else:
                removed_paper_ids.append(paper["paper_id"])

        if not removed_paper_ids:
            return [], []

        self.papers = kept_papers

        removed_chunk_positions = []
        kept_chunks = []

        for position, chunk in enumerate(self.chunks):
            if chunk["paper_id"] in removed_paper_ids:
                removed_chunk_positions.append(position)

            else:
                kept_chunks.append(chunk)

        self.chunks = kept_chunks
        self._assign_chunk_ids()

        return removed_paper_ids, removed_chunk_positions

    # --------------------------------------------------
    # Build / add new papers
    # --------------------------------------------------

    def build(self):
        new_chunks = []
        existing_paper_ids = {paper["paper_id"] for paper in self.papers}

        files = self._source_files()

        for path in files:
            paper_id = self.create_paper_id(path)

            if paper_id in existing_paper_ids:
                continue  # already indexed

            # --- per-filetype pipeline -----------------
            if path.suffix.lower() == ".pdf":
                pdf = PDF(path)
                document = pdf.reader()
                blocks = pdf.extract_main_text(pdf.text_extractor(document))
                name = PDF(path).title()
                chunks = self.chunker.create_chunks(blocks, paper_id)
            elif path.suffix.lower() in {
                ".py",
                ".js",
                ".ts",
                ".c",
                ".cc",
                ".cpp",
                ".cxx",
                ".h",
                ".hh",
                ".hpp",
                ".hxx",
                ".java",
                ".go",
            }:
                name, chunks = chunk_code(path, paper_id)
            else:  # .md, .txt
                name, chunks = chunk_markdown(path, paper_id)

            # Tag every chunk with source metadata (used for scoping + UI)
            for chunk in chunks:
                chunk["folder"] = self.source
                chunk["filetype"] = path.suffix.lstrip(".").lower()

            self.papers.append({"paper_id": paper_id, "name": name, "path": str(path)})
            self.chunks.extend(chunks)
            new_chunks.extend(chunks)
            existing_paper_ids.add(paper_id)

        self._assign_chunk_ids()
        return new_chunks

    def _source_files(self):
        if self.folder.is_file():
            return [self.folder]

        files = []
        root = self.folder.resolve()
        for directory, subdirectories, filenames in os.walk(root):
            directory_path = Path(directory)
            ignore_specs = []
            ancestors = {
                root,
                directory_path,
                *(
                    parent
                    for parent in directory_path.parents
                    if root in parent.parents
                ),
            }
            for parent in sorted(ancestors, key=lambda item: len(item.parts)):
                ignore_file = parent / ".gitignore"
                if ignore_file.is_file():
                    patterns = ignore_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()
                    ignore_specs.append((parent, GitIgnoreSpec.from_lines(patterns)))

            subdirectories[:] = [
                name
                for name in subdirectories
                if name not in IGNORED_SOURCE_DIRS
                and not self._ignored_by_specs(
                    directory_path / name, is_directory=True, specs=ignore_specs
                )
            ]
            for filename in filenames:
                path = directory_path / filename
                if any(
                    fnmatch.fnmatch(filename, pattern) for pattern in self.globs
                ) and not self._ignored_by_specs(path, specs=ignore_specs):
                    files.append(path)
        return sorted(files)

    @staticmethod
    def _ignored_by_specs(path, is_directory=False, specs=()):
        ignored = False
        for base, spec in specs:
            relative_path = path.relative_to(base).as_posix()
            if is_directory:
                relative_path += "/"
            check = spec.check_file(relative_path)
            if check.include is not None:
                ignored = check.include
        return ignored

    # --------------------------------------------------
    # Assign chunk IDs and neighbours
    # --------------------------------------------------

    def _assign_chunk_ids(self):

        # Global IDs
        for chunk_id, chunk in enumerate(self.chunks):
            chunk["chunk_id"] = chunk_id

        # Neighbours within same paper
        for i, chunk in enumerate(self.chunks):
            # Previous
            if i > 0 and self.chunks[i - 1]["paper_id"] == chunk["paper_id"]:
                chunk["previous_chunk_id"] = self.chunks[i - 1]["chunk_id"]

            else:
                chunk["previous_chunk_id"] = None

            # Next
            if (
                i < len(self.chunks) - 1
                and self.chunks[i + 1]["paper_id"] == chunk["paper_id"]
            ):
                chunk["next_chunk_id"] = self.chunks[i + 1]["chunk_id"]

            else:
                chunk["next_chunk_id"] = None

    # --------------------------------------------------
    # Save collection
    # --------------------------------------------------

    def save(self, folder):

        folder = Path(folder)

        folder.mkdir(parents=True, exist_ok=True)

        with open(folder / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

        with open(folder / "papers.json", "w", encoding="utf-8") as f:
            json.dump(self.papers, f, ensure_ascii=False, indent=2)
