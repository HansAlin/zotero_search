import tempfile
import unittest
from pathlib import Path

from zotero_search.text_chunkers import chunk_markdown


class MarkdownChunkerTests(unittest.TestCase):
    def test_keeps_heading_hierarchy_and_fenced_example(self):
        markdown = """## 2026-07-06
### bash-hacks
#### bash lists
To create a list in bash:

```bash
my_list=(\"item1\" \"item2\")
for item in \"${my_list[@]}\"; do
    echo \"$item\"
done
```

#### arrays
Count the items in a bash array:

```bash
echo "${#my_list[@]}"
```

### latex
Use a bibliography file with this command:

```latex
\\printbibliography
```
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.md"
            path.write_text(markdown, encoding="utf-8")

            name, chunks = chunk_markdown(path, "paper-id")

        self.assertEqual(name, "log.md")
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["heading"], "2026-07-06 > bash-hacks")
        self.assertIn('my_list=("item1" "item2")', chunks[0]["text"])
        self.assertIn("#### bash lists", chunks[0]["text"])
        self.assertIn("#### arrays", chunks[0]["text"])
        self.assertIn('echo "${#my_list[@]}"', chunks[0]["text"])
        self.assertEqual(chunks[0]["lines"], "3-18")
        self.assertIn("Heading: 2026-07-06 > latex", chunks[1]["text"])


if __name__ == "__main__":
    unittest.main()
