import tempfile
import unittest
from pathlib import Path

from zotero_search.build import SOURCES
from zotero_search.collection import Collection


class SourceDiscoveryTests(unittest.TestCase):
    def test_respects_root_and_nested_gitignore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".gitignore").write_text(
                "ignored.py\ncache/\n*.tmp\n!keep.tmp\n", encoding="utf-8"
            )
            (root / "visible.py").write_text("print('visible')", encoding="utf-8")
            (root / "ignored.py").write_text("print('ignored')", encoding="utf-8")
            (root / "drop.tmp").write_text("ignored", encoding="utf-8")
            (root / "keep.tmp").write_text("not a code glob", encoding="utf-8")
            (root / "cache").mkdir()
            (root / "cache" / "cached.py").write_text(
                "print('cached')", encoding="utf-8"
            )
            (root / "nested").mkdir()
            (root / "nested" / ".gitignore").write_text("local.py\n", encoding="utf-8")
            (root / "nested" / "kept.py").write_text("print('kept')", encoding="utf-8")
            (root / "nested" / "local.py").write_text(
                "print('ignored')", encoding="utf-8"
            )

            collection = Collection(root, source="code", globs=["*.py"])
            paths = {
                path.relative_to(root).as_posix() for path in collection._source_files()
            }

        self.assertEqual(paths, {"visible.py", "nested/kept.py"})

    def test_explicit_file_selection_remains_included(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".gitignore").write_text("selected.py\n", encoding="utf-8")
            selected = root / "selected.py"
            selected.write_text("print('selected')", encoding="utf-8")

            collection = Collection(selected, source="code", globs=["*.py"])
            paths = collection._source_files()

        self.assertEqual(paths, [selected])

    def test_recursively_discovers_cpp_sources_and_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "src" / "module"
            nested.mkdir(parents=True)
            (nested / "Analyzer.cpp").write_text("class Analyzer {};", encoding="utf-8")
            (nested / "Analyzer.hh").write_text("struct Analyzer;", encoding="utf-8")
            (nested / "README.md").write_text("docs", encoding="utf-8")

            collection = Collection(root, source="code", globs=SOURCES["code"]["globs"])
            paths = {path.name for path in collection._source_files()}

        self.assertEqual(paths, {"Analyzer.cpp", "Analyzer.hh"})


if __name__ == "__main__":
    unittest.main()
