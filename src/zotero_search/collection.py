from pathlib import Path
import hashlib
import json

from zotero_search.pdf import PDF
from zotero_search.chunker import Chunker


class Collection:
    def __init__(self, folder, max_words=400):

        self.folder = Path(folder)
        self.chunker = Chunker(max_words)

        self.papers = []
        self.chunks = []

    def create_paper_id(self, path):

        sha1 = hashlib.sha1()

        with open(path, "rb") as f:
            while chunk := f.read(8192):
                sha1.update(chunk)

        return sha1.hexdigest()[:12]

    # --------------------------------------------------
    # Load existing collection
    # --------------------------------------------------

    def load(self, folder):

        folder = Path(folder)

        with open(folder / "papers.json", "r", encoding="utf-8") as f:
            self.papers = json.load(f)

        with open(folder / "chunks.json", "r", encoding="utf-8") as f:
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

        # IDs of papers already in collection
        existing_paper_ids = {paper["paper_id"] for paper in self.papers}

        pdf_files = sorted(self.folder.rglob("*.pdf"))

        for path in pdf_files:
            paper_id = self.create_paper_id(path)

            # ------------------------------------------
            # Skip papers already indexed
            # ------------------------------------------

            if paper_id in existing_paper_ids:
                print(f"Already indexed: {path.name}")

                continue

            print(f"Processing new paper: {path.name}")

            # ------------------------------------------
            # Read PDF
            # ------------------------------------------

            pdf = PDF(path)

            document = pdf.reader()

            blocks = pdf.text_extractor(document)

            blocks = pdf.extract_main_text(blocks)

            # ------------------------------------------
            # Store paper
            # ------------------------------------------

            pdf_title = PDF(path).title()

            self.papers.append(
                {"paper_id": paper_id, "name": pdf_title, "path": str(path)}
            )

            # ------------------------------------------
            # Create chunks
            # ------------------------------------------

            chunks = self.chunker.create_chunks(blocks, paper_id)

            # ------------------------------------------
            # Add to collection
            # ------------------------------------------

            self.chunks.extend(chunks)

            # Keep track of only NEW chunks
            new_chunks.extend(chunks)

            existing_paper_ids.add(paper_id)

        # ----------------------------------------------
        # Reassign chunk IDs
        # ----------------------------------------------

        self._assign_chunk_ids()

        return new_chunks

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
