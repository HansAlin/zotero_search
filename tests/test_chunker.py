from zotero_search.pdf import PDF
from zotero_search.chunker import Chunker


PDF_PATH = (
    "data/"
    "Classification without labels  "
    "Learning from mixed samples in high energy physics.pdf"
)


pdf = PDF(PDF_PATH)

document = pdf.reader()

blocks = pdf.text_extractor(document)

blocks = pdf.extract_main_text(blocks)


chunker = Chunker(
    max_words=400,
    overlap_words=75
)

chunks = chunker.create_chunks(
    blocks,
    paper_id="test"
)


for i, chunk in enumerate(chunks[:5]):

    print("=" * 80)

    print(
        f"Chunk: {i}"
    )

    print(
        f"Pages: {chunk['pages']}"
    )

    print(
        f"Words: "
        f"{len(chunk['text'].split())}"
    )

    print()

    print(chunk["text"])