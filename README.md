# hybrid-search-lite

[![PyPI version](https://img.shields.io/pypi/v/trysac-hybrid-search-lite)](https://pypi.org/project/trysac-hybrid-search-lite/)
[![License: MIT](https://img.shields.io/pypi/l/trysac-hybrid-search-lite)](LICENSE)
[![CI](https://github.com/Trysac/u015-hybrid-search-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/Trysac/u015-hybrid-search-lite/actions/workflows/ci.yml)

In-memory hybrid search fusing BM25 and cosine vector rankings with reciprocal rank fusion, metadata filters and pickle-free SQLite persistence

## Problem

## Problem

Keyword search misses paraphrases and vector search misses exact terms such as identifiers or
error codes, so retrieval for small RAG prototypes, internal tools and tests often needs both.
The usual answer is a search server or a vector database plus a separate BM25 library and
hand-written glue to merge the two result lists. This package is a dependency-free, in-memory
index that scores documents with BM25 and cosine similarity and fuses the two rankings with
reciprocal rank fusion, with metadata filters and a SQLite save/load format. You bring the
embedding model through a small `EmbedderPort`; vector search is brute force and documented for
up to about 50,000 documents, the default tokenizer does no stemming, and mutations are not
thread-safe.

## Install

```sh
pip install trysac-hybrid-search-lite
# or
uv add trysac-hybrid-search-lite
```

Requires Python 3.10 or newer. No runtime dependencies.

## Usage

## Usage

```python
from hybrid_search_lite import Document, HybridIndex, reciprocal_rank_fusion


class ToyEmbedder:
    """Stand-in for a real embedding model: counts animal and code words."""

    model_id = "toy-2d"
    dimension = 2
    _animal = {"cat", "cats", "kittens", "pets"}
    _code = {"python", "code", "json"}

    def embed(self, texts):
        vectors = []
        for text in texts:
            words = text.lower().split()
            vectors.append(
                [
                    float(sum(w in self._animal for w in words)),
                    float(sum(w in self._code for w in words)),
                ]
            )
        return vectors


index = HybridIndex(ToyEmbedder())
index.add(
    [
        Document("d1", "The cat sat on the mat", {"topic": "pets"}),
        Document("d2", "Python code for parsing JSON", {"topic": "code"}),
        Document("d3", "Kittens and cats are popular pets", {"topic": "pets"}),
    ]
)

# BM25 alone only matches the exact token "cat" (no stemming).
print(",".join(hit.doc_id for hit in index.search("cat", mode="keyword")))  # d1

# Hybrid fuses BM25 with cosine similarity, so d3 is found through its embedding.
hits = index.search("cat", k=2)
print(",".join(hit.doc_id for hit in hits))  # d1,d3
print(hits[1].keyword_rank)  # None
print(hits[1].vector_rank)  # 2

# Metadata filters are applied before ranking.
print(",".join(hit.doc_id for hit in index.search("cat", filters={"topic": "code"})))  # d2

# The fusion step is also available on its own.
fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
print(",".join(doc_id for doc_id, _ in fused))  # b,a,c
```

`index.save(path)` writes a SQLite file and `HybridIndex.load(path, embedder)` reads it back;
the embedder's `model_id` and `dimension` must match the stored ones.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) and [decisions](docs/decisions/)
- [Testing](docs/TESTING.md) and [security](docs/SECURITY.md)
- [Project record](docs/PROJECT.md) and [stack](docs/STACK.md)
- [Changelog](CHANGELOG.md) and [contributing guide](CONTRIBUTING.md)

## License

[MIT](LICENSE) (c) 2026 Miguel Gomez
