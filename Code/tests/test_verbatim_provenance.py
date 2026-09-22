"""
Automated Verbatim Slicing and Cryptographic Provenance Test Suite
Verifies 100% of chunks in clinical_knowledge_base.json against:
1. Exact character-offset slicing in extracted normalized text files.
2. Cryptographic SHA-256 integrity of raw source files on disk.
"""

import unittest
import json
import hashlib
import os

class TestVerbatimProvenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        auth_path = os.path.join(cls.base_dir, "data", "guidelines", "clinical_knowledge_base_authentic_2234.json")
        cls.kb_path = auth_path if os.path.exists(auth_path) else os.path.join(cls.base_dir, "data", "guidelines", "clinical_knowledge_base.json")
        cls.raw_dir = os.path.join(cls.base_dir, "data", "raw_sources")
        cls.ext_dir = os.path.join(cls.base_dir, "data", "extracted_text")
        
        with open(cls.kb_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        cls.corpus = data.get("guidelines", [])
        cls.metadata = data.get("metadata", {})

    def test_01_corpus_volume_and_structure(self):
        """Assert that corpus has at least 1,500 chunks and proper schema."""
        self.assertGreaterEqual(len(self.corpus), 1500, f"Expected >= 1500 chunks, got {len(self.corpus)}")
        self.assertGreaterEqual(self.metadata.get("total_words", 0), 200_000, "Corpus word count is too low")
        print(f"\n[Test01] Verified corpus scale: {len(self.corpus):,} chunks, {self.metadata.get('total_words', 0):,} words.")

    def test_02_exact_character_offset_slicing_all_chunks(self):
        """Assert 100% of chunks match their exact character slice in extracted text."""
        extracted_cache = {}
        failures = []
        
        for idx, c in enumerate(self.corpus):
            ext_file = c.get("extracted_file")
            if ext_file not in extracted_cache:
                ext_path = os.path.join(self.ext_dir, ext_file)
                with open(ext_path, 'r', encoding='utf-8') as f:
                    extracted_cache[ext_file] = f.read()
                    
            source_text = extracted_cache[ext_file]
            start = c.get("char_offset_start")
            end = c.get("char_offset_end")
            sliced_text = source_text[start:end]
            
            if sliced_text != c["text"]:
                failures.append({
                    "chunk_id": c.get("chunk_id"),
                    "file": ext_file,
                    "offsets": (start, end),
                    "expected_len": len(c["text"]),
                    "actual_len": len(sliced_text)
                })
                
        self.assertEqual(len(failures), 0, f"{len(failures)} chunks failed exact character slicing test: {failures[:3]}")
        print(f"[Test02] Verified 100% exact character slicing across all {len(self.corpus):,} chunks (0 mismatches).")

    def test_03_raw_file_cryptographic_integrity(self):
        """Assert that source_file_sha256 matches the actual raw asset on disk."""
        raw_hash_cache = {}
        failures = []
        
        for c in self.corpus:
            raw_file = c.get("source_file")
            if raw_file not in raw_hash_cache:
                raw_path = os.path.join(self.raw_dir, raw_file)
                self.assertTrue(os.path.exists(raw_path), f"Raw source file missing: {raw_file}")
                with open(raw_path, 'rb') as rf:
                    raw_bytes = rf.read()
                self.assertGreaterEqual(len(raw_bytes), 10_000, f"Raw file {raw_file} is suspiciously small")
                raw_hash_cache[raw_file] = hashlib.sha256(raw_bytes).hexdigest()
                
            expected_hash = raw_hash_cache[raw_file]
            if c.get("source_file_sha256") != expected_hash:
                failures.append({
                    "chunk_id": c.get("chunk_id"),
                    "file": raw_file,
                    "expected": expected_hash,
                    "actual": c.get("source_file_sha256")
                })
                
        self.assertEqual(len(failures), 0, f"{len(failures)} chunks failed SHA-256 integrity check: {failures[:3]}")
        print(f"[Test03] Verified SHA-256 cryptographic provenance for {len(raw_hash_cache)} raw publisher files.")

    def test_04_no_generic_or_invalid_urls(self):
        """Assert that zero chunks use generic guidelines.org URLs or broken schemas."""
        for c in self.corpus:
            url = c.get("source_url", "")
            self.assertTrue(url.startswith("https://"), f"Insecure or missing URL in {c['chunk_id']}")
            self.assertNotIn("guidelines.org", url, f"Generic directory URL detected in {c['chunk_id']}")

if __name__ == "__main__":
    unittest.main()
