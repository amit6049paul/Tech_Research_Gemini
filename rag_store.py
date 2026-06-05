"""
rag_store.py — Lightweight in-memory RAG vector store
Uses TF-IDF + cosine similarity (sklearn).
No model downloads, no external API keys, runs anywhere.

Swap this for ChromaDB + sentence-transformers in production
for better semantic quality.
"""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    id:         str
    text:       str
    source_url: str
    title:      str
    doc_id:     str
    chunk_idx:  int
    tags:       str = ""


class RAGStore:
    """
    In-memory TF-IDF vector store.

    API mirrors what the MCP tools expose:
        add(content, source_url, title, tags) → dict
        search(query, n)                       → list[dict]
        stats()                                → dict
    """

    def __init__(self, chunk_size: int = 600, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap    = overlap
        self._chunks:   list[Chunk]  = []
        self._ids:      set[str]     = set()
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix   = None   # sparse TF-IDF matrix

    # ── Internal helpers ──────────────────────────────────────────────────

    def _make_chunks(self, text: str) -> list[str]:
        chunks, start = [], 0
        while start < len(text):
            chunks.append(text[start: start + self.chunk_size])
            start += self.chunk_size - self.overlap
        return chunks

    def _refit(self):
        """Re-fit the TF-IDF vectorizer on the full corpus."""
        if not self._chunks:
            return
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20_000,
            sublinear_tf=True
        )
        self._matrix = self._vectorizer.fit_transform(
            [c.text for c in self._chunks]
        )

    # ── Public API ────────────────────────────────────────────────────────

    def add(
        self,
        content:    str,
        source_url: str,
        title:      str = "",
        tags:       str = ""
    ) -> dict:
        if not content.strip():
            return {"status": "error", "message": "Empty content"}

        doc_id    = hashlib.md5(source_url.encode()).hexdigest()[:12]
        raw_chunks = self._make_chunks(content)
        added = 0

        for i, text in enumerate(raw_chunks[:15]):
            cid = f"{doc_id}_c{i}"
            if cid in self._ids:
                continue
            self._ids.add(cid)
            self._chunks.append(Chunk(
                id=cid, text=text, source_url=source_url,
                title=title, doc_id=doc_id, chunk_idx=i, tags=tags
            ))
            added += 1

        if added:
            self._refit()

        return {
            "status":      "success",
            "doc_id":      doc_id,
            "title":       title,
            "chunks_added": added,
            "kb_size":     len(self._chunks)
        }

    def search(self, query: str, n: int = 5) -> dict:
        if not self._chunks:
            return {
                "status":  "empty",
                "message": "Knowledge base is empty. Add content first.",
                "results": []
            }

        q_vec = self._vectorizer.transform([query])
        sims  = cosine_similarity(q_vec, self._matrix)[0]

        top_idx = np.argsort(sims)[::-1][: min(n, len(self._chunks))]
        results = []
        seen_docs = set()
        for idx in top_idx:
            c = self._chunks[idx]
            results.append({
                "snippet":         c.text.strip(),
                "source_url":      c.source_url,
                "title":           c.title,
                "relevance_score": round(float(sims[idx]), 4),
                "is_new_doc":      c.doc_id not in seen_docs
            })
            seen_docs.add(c.doc_id)

        return {
            "status":           "success",
            "query":            query,
            "results_returned": len(results),
            "results":          results
        }

    def stats(self) -> dict:
        docs: dict[str, dict] = {}
        tags: set[str] = set()
        for c in self._chunks:
            if c.doc_id not in docs:
                docs[c.doc_id] = {"title": c.title, "source_url": c.source_url}
            for t in c.tags.split(","):
                if t.strip():
                    tags.add(t.strip())
        return {
            "total_chunks":     len(self._chunks),
            "unique_documents": len(docs),
            "documents":        list(docs.values()),
            "tags":             sorted(tags)
        }

    def __len__(self):
        return len(self._chunks)
