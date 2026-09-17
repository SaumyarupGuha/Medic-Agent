"""
Medical Knowledge Ingestion Subsystem (MKIS)
Handles document loading, token chunking (L=512, O=64), and immutable provenance tagging.
"""

import json
import os
import re
from typing import List, Dict, Any

class DocumentChunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        words = text.split()
        chunks = []
        start = 0
        chunk_idx = 1
        
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)
            
            chunk_dict = {
                "chunk_id": f"{metadata.get('id', 'DOC')}-CHK-{chunk_idx:03d}",
                "doc_id": metadata.get("id", "DOC"),
                "specialty": metadata.get("specialty", "General"),
                "title": metadata.get("title", "Clinical Guideline"),
                "year": metadata.get("year", 2024),
                "text": chunk_text,
                "token_count": len(chunk_words)
            }
            chunks.append(chunk_dict)
            chunk_idx += 1
            
            if end == len(words):
                break
            start += (self.chunk_size - self.chunk_overlap)
            
        return chunks

class KnowledgeIngestionPipeline:
    def __init__(self, data_path: str = None):
        if data_path is None:
            data_path = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines", "clinical_knowledge_base.json")
        self.data_path = data_path
        self.chunker = DocumentChunker(chunk_size=512, chunk_overlap=64)

    def load_and_chunk_all(self) -> List[Dict[str, Any]]:
        with open(self.data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        all_chunks = []
        for doc in data.get("guidelines", []):
            doc_chunks = self.chunker.chunk_text(doc["text"], doc)
            all_chunks.extend(doc_chunks)
            
        return all_chunks
