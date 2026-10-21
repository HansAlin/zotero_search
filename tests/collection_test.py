import sys

sys.path.insert(0, "src")
from zotero_search.collection import Collection

c = Collection("src", source="code", globs=["*.py"])
new = c.build()
print(len(c.papers), "files ->", len(new), "chunks")
