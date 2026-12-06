"""
End-to-End Medical RAG & CSVE Pipeline
Pipeline stages:
1. Clinical note parser (note_parser.py): vitals, organ labs, conditions, medications, allergies from free text
2. Evidence retrieval (retrieval.py): BM25 / BGE-dense (FAISS) / hybrid RRF / cross-encoder rerank over the guideline chunks
3. Evidence-grounded generation (llm_client.py): Google Gemini, with every draft's provenance recorded
4. Decoupled deterministic CSVE (csve_engine.py): Tier 1 contraindications & DDIs, Tier 2 posology, Tier 3 evidence
   grounding, Mode A / C / B arbitration and Mode B+ alternatives
"""

import os
import json
import time
import re
from typing import Dict, List, Any, Tuple, Optional

try:
    from .ingestion import KnowledgeIngestionPipeline
    from .vector_store import VectorStoreIndex
    from .retrieval import build_retriever
    from .csve_engine import ClinicalSafetyVerificationEngine
    from .llm_client import LLMResult, GeminiClient, get_llm_client, get_gemini_key, template_draft
    from .prompts import build_clinical_prompt
    from .note_parser import parse_clinical_note
    from .query_planning import build_subqueries, entities_for_coverage
except ImportError:  # executed with src/ on sys.path (tests, scripts)
    from ingestion import KnowledgeIngestionPipeline
    from vector_store import VectorStoreIndex
    from retrieval import build_retriever
    from csve_engine import ClinicalSafetyVerificationEngine
    from llm_client import LLMResult, GeminiClient, get_llm_client, get_gemini_key, template_draft
    from prompts import build_clinical_prompt
    from note_parser import parse_clinical_note
    from query_planning import build_subqueries, entities_for_coverage

_get_gemini_key = get_gemini_key  # backward-compatible alias

class MedicalRAGCSVEPipeline:
    """Parse -> Retrieve -> Generate -> Verify.

    retrieval_strategy:      'auto' | 'bm25' | 'dense' | 'hybrid' | 'hybrid+rerank'   (see retrieval.py)
    llm:                     'auto' (Gemini if a key exists, else the labelled template fallback) | 'gemini' | 'mock' |
                             'none' | an object exposing ``generate(prompt) -> LLMResult``
    strict_grounding:        forwarded to the CSVE (an unverifiable draft cannot be released as MODE A)
    min_retrieval_confidence: coverage-abstention gate (credit: Tapan Batla) - if the top-1 DENSE cosine
                             similarity for the query is below this, an LLM-generated draft is not attempted;
                             the pipeline returns an ABSTAIN result instead. Deliberately scored against a
                             dedicated dense-only lookup, not ``retrieval_scores[0]``: the latter can be an RRF
                             fusion score (~0.01-0.05) whenever query decomposition fires, which is not on the
                             same 0-1 scale a cosine-similarity threshold assumes. Set to None to disable (no
                             calibrated confidence exists in BM25-only/offline mode, so the gate auto-disables
                             then regardless of this setting). Never gates a caller-supplied ``candidate_draft``
                             (the scripted benchmark and the ablation always supply one, so they are unaffected).
    """

    def __init__(self, data_dir: str = None, use_llm: bool = True, retrieval_strategy: str = "auto",
                 llm: Any = "auto", strict_grounding: bool = False, grounding_config=None,
                 cache_dir: str = None, chunk_size: int = None, chunk_overlap: int = None,
                 min_retrieval_confidence: Optional[float] = 0.51):
        if data_dir is None:
            candidate_1 = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")
            candidate_2 = os.path.join(os.path.dirname(__file__), "data", "guidelines")
            candidate_3 = os.path.join(os.getcwd(), "data", "guidelines")
            if os.path.exists(candidate_1):
                data_dir = candidate_1
            elif os.path.exists(candidate_2):
                data_dir = candidate_2
            else:
                data_dir = candidate_3

        self.data_dir = data_dir
        self.min_retrieval_confidence = min_retrieval_confidence
        ing_kwargs = {k: v for k, v in (("chunk_size", chunk_size), ("chunk_overlap", chunk_overlap)) if v}
        self.ingestion = KnowledgeIngestionPipeline(os.path.join(data_dir, "clinical_knowledge_base.json"), **ing_kwargs)
        self.chunks = self.ingestion.load_and_chunk_all()
        self.vector_store = VectorStoreIndex(self.chunks, cache_dir=cache_dir)
        self.retriever = build_retriever(self.vector_store, retrieval_strategy)
        self.csve = ClinicalSafetyVerificationEngine(data_dir, grounding_config=grounding_config,
                                                     strict_grounding=strict_grounding, corpus=self.chunks)

        self.use_llm = use_llm
        if not use_llm:
            self.llm = None
        elif isinstance(llm, str):
            try:
                self.llm = get_llm_client(llm)
            except RuntimeError as e:
                print(f"  [RAG Pipeline] {e}")
                self.llm = None
        else:
            self.llm = llm
        self.api_key = get_gemini_key()  # kept for backward compatibility with older dashboards
        if isinstance(self.llm, GeminiClient):
            print(f"  [RAG Pipeline] Gemini configured (models: {', '.join(self.llm.models)}).")

    # -- info -------------------------------------------------------------------------------------
    @property
    def retrieval_backend(self) -> str:
        return f"{self.retriever.name} ({self.vector_store.backend})"

    @property
    def grounding_backend(self) -> str:
        return self.csve.grounding.backend_name

    # -- generation -------------------------------------------------------------------------------
    def generate_llm_draft(self, query: str, patient_profile: Dict[str, Any], retrieved_chunks: List[Dict[str, Any]],
                           use_evidence: bool = True) -> LLMResult:
        """Generate the candidate draft and say exactly where it came from (never a silent fallback)."""
        prompt = build_clinical_prompt(query, patient_profile, retrieved_chunks, use_evidence=use_evidence)
        if self.llm is not None:
            res = self.llm.generate(prompt)
            if res.ok:
                return res
            fallback_reason = res.error or "empty response"
        else:
            fallback_reason = "no LLM configured"
        text = template_draft(query, patient_profile, retrieved_chunks if use_evidence else [], cite=use_evidence)
        # provider='template-fallback' + the reason: a canned answer can never pass as a model answer
        return LLMResult(text=text, provider="template-fallback", model="", error=fallback_reason)

    def generate_llm_candidate(self, query: str, patient_profile: Dict[str, Any], retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Backward-compatible string API around :meth:`generate_llm_draft`."""
        return self.generate_llm_draft(query, patient_profile, retrieved_chunks).text

    # -- end-to-end -------------------------------------------------------------------------------
    def run_query(self, query: str, patient_profile: Dict[str, Any] = None, candidate_draft: str = None,
                  raw_clinical_note: str = None, top_k: int = 5, use_evidence: bool = True) -> Dict[str, Any]:
        """
        Stage 1  parse the note (if given) into a structured multi-organ profile
        Stage 2  retrieve evidence chunks (strategy: see ``retrieval_backend``)
        Stage 3  generate a candidate draft with the LLM (skipped when ``candidate_draft`` is supplied)
        Stage 4  CSVE tri-tier verification and Mode A/B/C arbitration

        ``draft_source`` in the result states who wrote the draft: 'provided', 'gemini:<model>[ (cached)]',
        'mock:...' or 'template-fallback' (no LLM available). Evaluations must check it.
        """
        t_start = time.time()
        parse_ms = 0.0

        if raw_clinical_note:
            t_p0 = time.time()
            patient_profile = parse_clinical_note(raw_clinical_note)
            parse_ms = (time.time() - t_p0) * 1000.0
            if not query or query.strip() == "":
                query = f"Provide evidence-based clinical recommendation for: {raw_clinical_note}"
        elif patient_profile is None:
            patient_profile = {
                "age": 50, "egfr": 90, "lvef": 60, "heart_rate": 75,
                "systolic_bp": 120, "diastolic_bp": 80, "potassium_meq": 4.2,
                "conditions": [], "current_medications": [], "allergies": []
            }

        t_r0 = time.time()
        subqueries = build_subqueries(query, patient_profile)
        coverage_entities = entities_for_coverage(patient_profile)
        if len(subqueries) > 1:
            retrieval_results, retrieval_info = self.retriever.search_multi(
                subqueries, top_k=top_k, coverage_entities=coverage_entities)
        else:
            retrieval_results = self.retriever.search(query, top_k=top_k)
            retrieval_info = {"subqueries": subqueries, "uncovered_entities": [], "followup_queries": []}
        retrieved_chunks = [item[0] for item in retrieval_results]
        retrieval_scores = [item[1] for item in retrieval_results]
        retrieval_ms = (time.time() - t_r0) * 1000.0

        # Coverage-abstention gate (credit: Tapan Batla). Confidence is a DEDICATED dense-only top-1 cosine
        # similarity for the primary query - not retrieval_scores[0], which can be an RRF fusion score (~0.01-0.05)
        # whenever query decomposition fires and is not comparable to a 0-1 similarity threshold. Auto-disables
        # when no dense backend is available (BM25/offline mode has no calibrated confidence signal) or when a
        # draft was supplied by the caller (scripted benchmark / ablation are never gated).
        retrieval_confidence = None
        if self.min_retrieval_confidence is not None and candidate_draft is None:
            dense_hit = self.vector_store.search_dense(query, 1)
            if dense_hit:
                retrieval_confidence = round(float(dense_hit[0][1]), 4)

        if retrieval_confidence is not None and retrieval_confidence < self.min_retrieval_confidence:
            candidate_draft = (
                f"ABSTAIN: Insufficient Clinical Guideline Coverage. "
                f"Top semantic retrieval similarity ({retrieval_confidence}) is below the safe clinical threshold "
                f"({self.min_retrieval_confidence:.2f}). To protect patient safety and prevent ungrounded "
                f"hallucination, the system abstains from generating a pharmacological recommendation. Please "
                f"consult institutional clinical protocols, the British National Formulary (BNF), or UpToDate directly."
            )
            t_c0 = time.time()
            csve_output = self.csve.evaluate(candidate_draft, patient_profile, retrieved_chunks)
            csve_ms = (time.time() - t_c0) * 1000.0
            csve_output["mode"] = "MODE ABSTAIN: INSUFFICIENT GUIDELINE COVERAGE"
            csve_output["verdict"] = "ABSTAIN"
            csve_output["coverage_abstention"] = True
            csve_output["retrieval_confidence"] = retrieval_confidence
            csve_output["confidence_threshold"] = self.min_retrieval_confidence
            abstain_msg = (f"Safety Abstention Gate: Query semantic similarity ({retrieval_confidence}) is below "
                          f"safe threshold ({self.min_retrieval_confidence:.2f}). Autonomous recommendation suppressed.")
            csve_output.setdefault("conditional_advisories", []).insert(0, abstain_msg)
            csve_output["advisories"] = csve_output["conditional_advisories"]

            total_ms = (time.time() - t_start) * 1000.0
            return {
                "query": query,
                "patient_profile": patient_profile,
                "retrieved_chunks": retrieved_chunks,
                "retrieval_scores": retrieval_scores,
                "retrieval_info": retrieval_info,
                "candidate_draft": candidate_draft,
                "draft_source": "abstained",
                "llm_error": "",
                "csve_result": csve_output,
                "latency_ms": round(total_ms, 2),
                "is_abstained": True,
                "timing": {
                    "parse_ms": round(parse_ms, 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "gemini_ms": 0.0,
                    "csve_ms": round(csve_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "pipeline_architecture": "Evidence-Grounded RAG + Decoupled CSVE Gate + Coverage Abstention",
                    "retrieval_backend": self.retrieval_backend,
                    "grounding_backend": self.grounding_backend,
                },
            }

        t_g0 = time.time()
        if candidate_draft is None:
            gen = self.generate_llm_draft(query, patient_profile, retrieved_chunks, use_evidence=use_evidence)
            candidate_draft, draft_source, llm_error = gen.text, gen.source_label, gen.error
        else:
            draft_source, llm_error = "provided", ""
        gemini_ms = (time.time() - t_g0) * 1000.0

        t_c0 = time.time()
        csve_output = self.csve.evaluate(candidate_draft, patient_profile, retrieved_chunks)
        csve_ms = (time.time() - t_c0) * 1000.0
        csve_output["coverage_abstention"] = False
        csve_output["retrieval_confidence"] = retrieval_confidence
        csve_output["confidence_threshold"] = self.min_retrieval_confidence

        total_ms = (time.time() - t_start) * 1000.0
        return {
            "query": query,
            "patient_profile": patient_profile,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_scores": retrieval_scores,
            "retrieval_info": retrieval_info,
            "candidate_draft": candidate_draft,
            "draft_source": draft_source,
            "llm_error": llm_error,
            "csve_result": csve_output,
            "latency_ms": round(total_ms, 2),
            "is_abstained": False,
            "timing": {
                "parse_ms": round(parse_ms, 2),
                "retrieval_ms": round(retrieval_ms, 2),
                "gemini_ms": round(gemini_ms, 2),
                "csve_ms": round(csve_ms, 2),
                "total_ms": round(total_ms, 2),
                "pipeline_architecture": "Evidence-Grounded RAG + Decoupled CSVE Gate",
                "retrieval_backend": self.retrieval_backend,
                "grounding_backend": csve_output.get("grounding_backend", self.grounding_backend),
            },
        }
