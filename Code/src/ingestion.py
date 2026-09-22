"""
Medical Knowledge Ingestion Subsystem (MKIS)
============================================
Loads the guideline knowledge base, splits it into retrieval chunks and attaches immutable provenance
metadata to every chunk.

Chunking strategy
  * Section-aware: each guideline contributes one "Summary" chunk (the original one-paragraph summary)
    plus one chunk per structured section (Recommendations / Dosing / Safety and monitoring).
  * Sliding window: a section (or v1-schema document) longer than ``chunk_size`` words is split into
    overlapping windows of ``chunk_size`` words with ``chunk_overlap`` words of overlap.
  * Window sizes are measured in whitespace-delimited WORDS (a cheap, tokenizer-free proxy for tokens).

Backward compatible with the v1 knowledge-base schema (one ``text`` string, no ``sections``).
"""

import json
import os
from typing import List, Dict, Any

DEFAULT_CHUNK_SIZE = 160   # words per window
DEFAULT_CHUNK_OVERLAP = 32  # words shared between consecutive windows


class DocumentChunker:
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _windows(self, text: str) -> List[str]:
        words = text.split()
        if not words:
            return []
        windows, start = [], 0
        step = self.chunk_size - self.chunk_overlap
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            windows.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start += step
        return windows

    def chunk_text(self, text: str, metadata: Dict[str, Any], section: str = "Summary",
                   start_index: int = 1, extra: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Split ``text`` into windows and wrap each with provenance metadata. ``extra`` merges additional
        per-chunk fields (used for fetched-real excerpts: source_name/source_url/fetch_date/text_source)."""
        doc_id = metadata.get("id", metadata.get("doc_id", "DOC"))
        chunks = []
        for offset, window in enumerate(self._windows(text)):
            idx = start_index + offset
            chunk = {
                "chunk_id": f"{doc_id}-CHK-{idx:03d}",
                "doc_id": doc_id,
                "specialty": metadata.get("specialty", "General"),
                "title": metadata.get("title", "Clinical Guideline"),
                "year": metadata.get("year", 2024),
                "issuing_body": metadata.get("issuing_body", ""),
                "url": metadata.get("url", ""),
                "text_source": "paraphrased",  # overridden by ``extra`` for a real fetched excerpt (see below)
                "section": section,
                "text": window,
                "token_count": len(window.split()),
            }
            if extra:
                chunk.update(extra)
            chunks.append(chunk)
        return chunks

    def chunk_document(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        if "chunk_id" in doc and "text" in doc and "sections" not in doc:
            c = dict(doc)
            c.setdefault("token_count", len(c["text"].split()))
            return [c]
        chunks: List[Dict[str, Any]] = []
        summary = doc.get("text", "")
        if summary:
            chunks.extend(self.chunk_text(summary, doc, section="Summary", start_index=1))
        for sec in doc.get("sections", []):
            chunks.extend(self.chunk_text(sec["text"], doc, section=sec.get("heading", "Section"),
                                          start_index=len(chunks) + 1))
        for sec in doc.get("fetched_sections", []):
            chunks.extend(self.chunk_text(
                sec["text"], doc, section=sec.get("heading", "Primary Source Excerpt (fetched)"),
                start_index=len(chunks) + 1,
                extra={"text_source": "fetched-real", "source_name": sec.get("source_name", ""),
                      "source_url": sec.get("source_url", ""), "fetch_date": sec.get("fetch_date", "")}))
        return chunks


class KnowledgeIngestionPipeline:
    def __init__(self, data_path: str = None, chunk_size: int = DEFAULT_CHUNK_SIZE,
                 chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        if data_path is None:
            data_path = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines",
                                     "clinical_knowledge_base.json")
        self.data_path = data_path
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def load_documents(self) -> List[Dict[str, Any]]:
        with open(self.data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("guidelines", [])

    def load_and_chunk_all(self) -> List[Dict[str, Any]]:
        all_chunks: List[Dict[str, Any]] = []
        for doc in self.load_documents():
            all_chunks.extend(self.chunker.chunk_document(doc))
        return all_chunks
