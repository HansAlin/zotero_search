from pathlib import Path
import re


def _read(path):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def chunk_code(path, paper_id):
    """Chunk by class/function definition lines; fall back to one chunk."""
    text = _read(path)
    lines = text.splitlines(keepends=True)
    starts = [
        i
        for i, line in enumerate(lines)
        if re.match(
            r"^\s{0,8}(class |struct |namespace |def |async def |function |public\b|private\b|protected\b)",
            line,
        )
    ]

    if not starts:  # e.g. a config script — single chunk
        starts = [0]

    chunks = []
    bounds = starts + [len(lines)]
    for s, e in zip(bounds, bounds[1:]):
        # tiny definitions get merged forward
        if s + 1 == e and len(lines[s]) < 40 and s not in starts[:-1]:
            continue
        snippet = "".join(lines[s:e])
        if not snippet.strip():
            continue
        chunks.append(
            {
                "paper_id": paper_id,
                "text": snippet,
                "lines": f"{s + 1}-{e}",  # replaces "pages" for code
            }
        )
    return Path(path).name, chunks


def chunk_markdown(path, paper_id):
    """Chunk Markdown sections while retaining their full heading hierarchy."""
    text = _read(path)
    sections = []
    heading_stack = []
    body_lines = []
    body_start = None
    current_line = 0

    def add_section():
        body = "\n".join(body_lines).strip()
        if body:
            sections.append((tuple(heading_stack), body, body_start, current_line))

    for current_line, line in enumerate(text.splitlines(), start=1):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            add_section()
            body_lines.clear()
            level = len(match.group(1))
            heading_stack[:] = [item for item in heading_stack if item[0] < level]
            heading_stack.append((level, match.group(2).strip()))
            body_start = current_line
        else:
            if body_start is None:
                body_start = current_line
            body_lines.append(line)
    add_section()

    groups = []
    for headings, section, start_line, end_line in sections:
        group_headings = tuple(item for item in headings if item[0] <= 3)
        if not groups or groups[-1][0] != group_headings:
            groups.append((group_headings, []))
        subsection = tuple(item for item in headings if item[0] > 3)
        groups[-1][1].append((subsection, section, start_line, end_line))

    chunks = []
    for headings, subsections in groups:
        heading = " > ".join(title for _, title in headings)
        prefix = f"Heading: {heading}\n\n" if heading else ""
        current_blocks = []
        current_words = 0

        chunk_start = None
        chunk_end = None
        for subsection_headings, section, start_line, end_line in subsections:
            subsection_title = " > ".join(title for _, title in subsection_headings)
            blocks = _markdown_blocks(section, start_line + 1)
            if subsection_title and blocks:
                block, block_start, block_end = blocks[0]
                blocks[0] = (
                    f"#### {subsection_title}\n{block}",
                    min(block_start, start_line),
                    block_end,
                )
            for block, block_start, block_end in blocks:
                block_words = len(block.split())
                if current_blocks and current_words + block_words > 400:
                    chunks.append(
                        _make_markdown_chunk(
                            paper_id,
                            heading,
                            prefix,
                            current_blocks,
                            chunk_start,
                            chunk_end,
                        )
                    )
                    current_blocks = []
                    current_words = 0
                    chunk_start = None
                    chunk_end = None
                current_blocks.append((block, block_start, block_end))
                current_words += block_words
                chunk_start = (
                    block_start
                    if chunk_start is None
                    else min(chunk_start, block_start)
                )
                chunk_end = (
                    block_end if chunk_end is None else max(chunk_end, block_end)
                )

        if current_blocks:
            chunks.append(
                _make_markdown_chunk(
                    paper_id, heading, prefix, current_blocks, chunk_start, chunk_end
                )
            )
    return Path(path).name, chunks


def _markdown_blocks(section, start_line):
    """Split on blank lines without breaking fenced code blocks."""
    blocks = []
    current = []
    fence = None
    block_start = None
    for line_number, line in enumerate(section.splitlines(), start=start_line):
        fence_match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence is None and not line.strip():
            if current:
                blocks.append(
                    ("\n".join(current).strip(), block_start, line_number - 1)
                )
                current = []
                block_start = None
            continue
        if block_start is None:
            block_start = line_number
        current.append(line)
        if fence_match:
            marker = fence_match.group(1)[0]
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
    if current:
        blocks.append(("\n".join(current).strip(), block_start, line_number))
    return [block for block in blocks if block[0]]


def _make_markdown_chunk(paper_id, heading, prefix, blocks, start_line, end_line):
    body = "\n\n".join(block for block, _, _ in blocks)
    return {
        "paper_id": paper_id,
        "text": f"{prefix}{body}",
        "heading": heading,
        "lines": f"{start_line}-{end_line}",
    }
