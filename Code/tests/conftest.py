"""
Shared pytest setup.

* Puts Code/ and Code/src on sys.path so tests can import either ``src.x`` or ``x``.
* Forces RAG_OFFLINE=1 so the suite is hermetic and fast: no test ever tries to download an embedding / NLI / reranker
  model or call the Gemini API. Set RAG_TEST_ONLINE=1 to run the suite with the real models instead.
"""

import os
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(CODE_DIR, "src")
for p in (SRC_DIR, CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

if os.environ.get("RAG_TEST_ONLINE") != "1":
    os.environ["RAG_OFFLINE"] = "1"
