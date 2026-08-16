class Chunker:

    def __init__(
        self,
        max_words=400,
        overlap_words=75
    ):

        self.max_words = max_words
        self.overlap_words = overlap_words

    def create_chunks(self, blocks, paper_id):

        chunks = []

        current_blocks = []
        current_words = 0

        for block in blocks:

            block_words = len(
                block["text"].split()
            )

            # ------------------------------------------------
            # Would this block make the chunk too large?
            # ------------------------------------------------

            if (
                current_blocks
                and current_words + block_words
                > self.max_words
            ):

                chunks.append(
                    self._make_chunk(
                        current_blocks,
                        paper_id
                    )
                )

                # --------------------------------------------
                # Keep some blocks for overlap
                # --------------------------------------------

                overlap_blocks = []

                overlap_count = 0

                for previous_block in reversed(
                    current_blocks
                ):

                    previous_words = len(
                        previous_block["text"].split()
                    )

                    if (
                        overlap_count
                        + previous_words
                        > self.overlap_words
                    ):
                        break

                    overlap_blocks.insert(
                        0,
                        previous_block
                    )

                    overlap_count += previous_words

                current_blocks = overlap_blocks

                current_words = overlap_count

            # ------------------------------------------------
            # Add current block
            # ------------------------------------------------

            current_blocks.append(block)

            current_words += block_words

        # ----------------------------------------------------
        # Final chunk
        # ----------------------------------------------------

        if current_blocks:

            chunks.append(
                self._make_chunk(
                    current_blocks,
                    paper_id
                )
            )

        return chunks

    def _make_chunk(
        self,
        blocks,
        paper_id
    ):

        return {
            "paper_id": paper_id,

            "pages": sorted({
                block["page"]
                for block in blocks
            }),

            "text": " ".join(
                block["text"]
                for block in blocks
            ),

            "blocks": [
                block.copy()
                for block in blocks
            ]
        }
if __name__ == "__main__":
    from zotero_search.pdf import PDF
    path = "data/Classification without labels  Learning from mixed samples in high energy physics.pdf"
    pdf = PDF()
    document = pdf.reader(path)
    blocks = pdf.text_extractor(document)
    blocks = pdf.extract_main_text(blocks)
    chunker = Chunker(max_words=400)

    chunks = chunker.create_chunks(
        blocks,
        paper_id="a83f29c2d102"
    )

    for i, chunk in enumerate(chunks[:5]):

        print("=" * 80)

        print(
            f"Chunk: {i}\n"
            f"Paper: {chunk['paper_id']}\n"
            f"Pages: {chunk['pages']}"
        )

        print()

        print(chunk["text"])