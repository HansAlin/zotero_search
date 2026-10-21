import re

import pymupdf


class PDF:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path

    def collect_pdf(self):
        pass

    def title(self):
        doc = self.reader()
        try:
            title = (doc.metadata or {}).get("title")
            if title and title.strip():
                return title.strip()
        finally:
            doc.close()

        return (
            self.pdf_path.stem if hasattr(self.pdf_path, "stem") else str(self.pdf_path)
        )

    def reader(self):
        doc = pymupdf.open(self.pdf_path)

        return doc

    def text_extractor(self, doc):

        text = []

        for page_number, page in enumerate(doc):
            blocks = page.get_text("blocks", sort=True)

            for block in blocks:
                x0, y0, x1, y1, block_text, *_ = block

                if block_text.strip():
                    text.append(
                        {
                            "page": page_number + 1,
                            "text": block_text.strip(),
                            "bbox": (x0, y0, x1, y1),
                        }
                    )

        return text

    def extract_main_text(self, blocks):

        searchable = []
        abstract_heading = re.compile(r"\s*abstract\s*", re.IGNORECASE)
        started = not any(abstract_heading.fullmatch(block["text"]) for block in blocks)
        in_references = False

        for block in blocks:
            text = block["text"].strip()

            # Start at Abstract
            if abstract_heading.fullmatch(text):
                started = True

            # Skip references, but appendices may follow the bibliography.
            if started and re.fullmatch(
                r"\s*(references|bibliography|works cited)\s*", text, re.IGNORECASE
            ):
                in_references = True

            if in_references:
                if re.search(r"(?im)^\s*(appendix|appendices)\b", text):
                    in_references = False
                else:
                    continue

            if started:
                searchable.append(block)

        return searchable


if __name__ == "__main__":
    path = "data/Classification without labels  Learning from mixed samples in high energy physics.pdf"
    pdf = PDF(path)
    document = pdf.reader(path)
    blocks = pdf.text_extractor(document)
    blocks = pdf.extract_main_text(blocks)
    for text_block in blocks:
        print(text_block["text"])
