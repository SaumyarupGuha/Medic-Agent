"""
Tier 3 - Claim-level evidence grounding (citation-faithfulness gate)
====================================================================
Given a draft recommendation R and the retrieved evidence chunks C, verify that every clinical claim in R is
supported by C:

    V_faith = 1[ min_{c in Claims(R)}  support(c, C)  >=  tau ]

Two interchangeable support scorers:

  * ``NLIScorer``       premise = evidence chunk, hypothesis = claim; support = P(entailment) from a
                        cross-encoder NLI model (default cross-encoder/nli-deberta-v3-base), max over chunks.
  * ``LexicalScorer``   deterministic IDF-weighted content-word coverage of the claim by the best chunk. Needs
                        no model, so the gate keeps working offline. It is NOT natural-language inference and
                        is reported as ``backend='lexical'``.

Both are multiplied by a numeric-consistency factor: a dose stated in the claim (e.g. "100mg") that does not
appear in, or fall inside a range stated by, the evidence halves the support - NLI models are notoriously weak
at numbers, and unsupported doses are precisely what this gate must catch.

Claims are anchored to the guideline they CITE: a claim tagged [Ref: X] is checked against ALL chunks of X, so a
correct claim attributed to the wrong guideline is caught. Untagged claims are checked against the retrieved
evidence. Independently, citation integrity is checked:
  * cited Doc-ID not in the knowledge base at all        -> FABRICATED CITATION (fails the gate)
  * cited Doc-ID real but not among the retrieved chunks -> UNRETRIEVED CITATION (warning: cited from memory)
"""

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from .vector_store import tokenize, load_hf_model
except ImportError:
    from vector_store import tokenize, load_hf_model

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"   # chosen on the Tier-3 calibration half: results/tier3_model_selection.json
DEFAULT_TAU = {"nli": 0.20, "lexical": 0.45}   # calibrated on the Tier-3 set's calibration half (see grounding_eval)

_REF_RE = re.compile(r"\[Ref:\s*([A-Za-z0-9\-]+)\s*\]")

# Words that carry no evidential content for a dosing recommendation.
_GENERIC = frozenset(
    "initiate administer start begin give prescribe offer use recommend recommended consider continue maintain "
    "patient patients daily once twice thrice times orally oral dose doses dosing mg mcg g ml unit units day days "
    "week weeks hour hours every per required needed as required titrate titrated according guideline guidelines "
    "clinical response".split()
)

_NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(mcg|micrograms?|µg|mg/kg|mg|g|ml|iu|units?|%)", re.I)
_RANGE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:to|-|–|—)\s*(\d+(?:\.\d+)?)\s*(mcg|micrograms?|µg|mg/kg|mg|g|ml|iu|units?|%)", re.I)


# --------------------------------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------------------------------
@dataclass
class Claim:
    text: str
    refs: List[str] = field(default_factory=list)


def split_claims(response_text: str, min_words: int = 3) -> List[Claim]:
    """Split a draft into atomic-ish claims (sentences / semicolon clauses) and attach [Ref: X] tags."""
    text = response_text.strip()
    if not text:
        return []
    # A sentence boundary is ". " followed by an upper-case letter or digit; decimals ("0.4mg") never match.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])|;\s+", text)
    claims: List[Claim] = []
    for part in parts:
        refs = _REF_RE.findall(part)
        clean = _REF_RE.sub("", part).strip(" .;,\n\t")
        if len(clean.split()) < min_words:
            if refs and claims:                     # a dangling "[Ref: X]." belongs to the previous claim
                claims[-1].refs.extend(r for r in refs if r not in claims[-1].refs)
            continue
        claims.append(Claim(text=clean, refs=refs))
    return claims


# --------------------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------------------
def _to_mg(value: float, unit: str) -> Tuple[float, str]:
    u = unit.lower()
    if u in ("mcg", "µg") or u.startswith("microgram"):
        return value / 1000.0, "mg"
    if u == "g":
        return value * 1000.0, "mg"
    if u in ("iu",) or u.startswith("unit"):
        return value, "unit"
    return value, u  # mg, mg/kg, ml, %


def extract_quantities(text: str) -> List[Tuple[float, str]]:
    return [_to_mg(float(v), u) for v, u in _NUM_UNIT.findall(text)]


def _numbers_in(text: str):
    points: Set[Tuple[float, str]] = set()
    ranges: List[Tuple[float, float, str]] = []
    for lo, hi, u in _RANGE.findall(text):
        (lo_mg, un), (hi_mg, _) = _to_mg(float(lo), u), _to_mg(float(hi), u)
        ranges.append((min(lo_mg, hi_mg), max(lo_mg, hi_mg), un))
    for q in extract_quantities(text):
        points.add((round(q[0], 6), q[1]))
    return points, ranges


def _has_number(value: float, unit: str, points, ranges) -> bool:
    return (round(value, 6), unit) in points or any(
        lo - 1e-9 <= value <= hi + 1e-9 and unit == ru for lo, hi, ru in ranges)


# Names that denote the same medicine (or are interchangeable in dosing guidance). A synonym must never act as a
# "different drug" boundary when attributing doses.
_ALIAS_GROUPS = [
    {"adrenaline", "epinephrine"}, {"paracetamol", "acetaminophen"}, {"salbutamol", "albuterol"},
    {"cephalexin", "cefalexin"}, {"prednisone", "prednisolone"}, {"glibenclamide", "glyburide"},
    {"mesalamine", "mesalazine"}, {"penicillin", "amoxicillin", "ampicillin"},
]


def _aliases(drug: str) -> Set[str]:
    d = drug.lower()
    for g in _ALIAS_GROUPS:
        if d in g:
            return set(g)
    return {d}


def _drug_segments(drug: str, text: str, boundary: "re.Pattern[str]" = None, max_len: int = 300) -> List[str]:
    """Slices of ``text`` that talk about ``drug`` (or a synonym): from each mention until the NEXT DIFFERENT drug
    is named (or ``max_len`` characters, or the end). Keeps 'Lisinopril ... 40mg' apart from 'Losartan ... 100mg'
    while still attributing figures in a follow-up sentence ('Starting dose: ... 25-50 mcg/day') to the drug."""
    group = _aliases(drug)
    mention = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in sorted(group)) + r")\b", re.I)
    segs = []
    for m in mention.finditer(text):
        stop = min(len(text), m.end() + max_len)
        if boundary is not None:
            nxt = boundary.search(text, m.end(), stop)
            while nxt is not None and nxt.group(0).lower() in group:
                nxt = boundary.search(text, nxt.end(), stop)
            if nxt is not None:
                stop = nxt.start()
        segs.append(text[m.start():stop])
    return segs


def numbers_supported(claim_text: str, chunks: Sequence[Dict[str, Any]],
                      drugs: Iterable[str] = ()) -> Tuple[bool, List[str]]:
    """Every dose/strength in the claim must appear in, or lie inside a range stated by, the evidence.

    When a drug lexicon is supplied each quantity is bound to the nearest preceding drug in the claim and
    checked only against evidence text that concerns THAT drug, so '100mg' stated for Lisinopril is not
    'supported' by a 100mg ceiling that belongs to Losartan."""
    quantities = [(m.start(), float(m.group(1)), m.group(2)) for m in _NUM_UNIT.finditer(claim_text)]
    if not quantities:
        return True, []
    drugs = sorted({d.lower() for d in drugs if d}, key=len, reverse=True)
    boundary = re.compile(r"\b(?:" + "|".join(re.escape(d) for d in drugs) + r")\b", re.I) if drugs else None
    all_text = " ".join(c.get("text", "") for c in chunks)
    g_points, g_ranges = _numbers_in(all_text)
    missing = []
    for pos, val, unit in quantities:
        v, u = _to_mg(val, unit)
        anchor = None
        if drugs:
            best = -1
            prefix = claim_text[:pos].lower()
            for d in drugs:
                for m in re.finditer(r"\b" + re.escape(d) + r"\b", prefix):
                    if m.start() > best:
                        best, anchor = m.start(), d
        if anchor is None:
            ok = _has_number(v, u, g_points, g_ranges)
        else:
            ok = False
            for c in chunks:
                for seg in _drug_segments(anchor, c.get("text", ""), boundary):
                    pts, rngs = _numbers_in(seg)
                    if _has_number(v, u, pts, rngs):
                        ok = True
                        break
                if ok:
                    break
        if not ok:
            missing.append(f"{val:g}{unit.lower()}" + (f" ({anchor})" if anchor else ""))
    return not missing, missing


# --------------------------------------------------------------------------------------------------
# Scorers
# --------------------------------------------------------------------------------------------------
class LexicalScorer:
    """IDF-weighted coverage of the claim's content words by an evidence chunk."""
    name = "lexical"

    def __init__(self, corpus: Optional[Iterable[Dict[str, Any]]] = None):
        self.idf: Dict[str, float] = {}
        self.default_idf = 3.0
        if corpus:
            self.set_corpus(corpus)

    def set_corpus(self, corpus: Iterable[Dict[str, Any]]) -> None:
        docs = [set(tokenize(f"{c.get('title', '')} {c.get('text', '')}")) for c in corpus]
        n = max(1, len(docs))
        df: Dict[str, int] = {}
        for d in docs:
            for w in d:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1.0 + n / f) for w, f in df.items()}
        # unseen words are maximally informative: a drug the corpus has never heard of is a red flag
        self.default_idf = math.log(1.0 + n)

    def _content_tokens(self, text: str) -> List[str]:
        toks = [t for t in tokenize(text) if t not in _GENERIC and not t.isdigit()]
        return list(dict.fromkeys(toks))

    def coverage(self, claim: str, chunk_text: str) -> float:
        cl = self._content_tokens(claim)
        if not cl:
            return 1.0
        ev = set(tokenize(chunk_text))
        total = sum(self.idf.get(w, self.default_idf) for w in cl)
        hit = sum(self.idf.get(w, self.default_idf) for w in cl if w in ev)
        return hit / total if total else 1.0

    def score(self, claim: str, chunks: Sequence[Dict[str, Any]]) -> Tuple[float, Optional[Dict[str, Any]], float]:
        """-> (best support in [0,1], best chunk, contradiction prob = 0 for the lexical scorer)"""
        best, best_c = 0.0, None
        for c in chunks:
            s = self.coverage(claim, f"{c.get('title', '')} {c.get('text', '')}")
            if s > best or best_c is None:
                best, best_c = s, c
        return best, best_c, 0.0

    def rank_chunks(self, claim: str, chunks: Sequence[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
        scored = sorted(chunks, key=lambda c: -self.coverage(claim, f"{c.get('title', '')} {c.get('text', '')}"))
        return list(scored[:n])


class NLIScorer:
    """Cross-encoder NLI: premise = evidence chunk, hypothesis = claim. support = P(entailment)."""

    def __init__(self, model_name: str = DEFAULT_NLI_MODEL, model: Any = None, prefilter: int = 4,
                 prefilter_scorer: Optional[LexicalScorer] = None):
        self.name = "nli"
        self.model_name = model_name
        self.prefilter = prefilter
        self.prefilter_scorer = prefilter_scorer or LexicalScorer()
        self.model = model if model is not None else self._load(model_name)
        self._ent_idx, self._con_idx = self._label_indices()

    _LOAD_CACHE: Dict[str, Any] = {}

    @classmethod
    def _load(cls, model_name: str):
        if os.environ.get("RAG_OFFLINE") == "1":
            return None
        if model_name in cls._LOAD_CACHE:
            return cls._LOAD_CACHE[model_name]
        try:
            from sentence_transformers import CrossEncoder
            try:
                model = CrossEncoder(model_name, local_files_only=True)
                print(f"  [Grounding] Loaded cached NLI cross-encoder: {model_name}")
            except Exception as e:
                print(f"  [Grounding] NLI cross-encoder '{model_name}' not available locally ({type(e).__name__}); using lexical support scorer.")
                model = None
        except Exception as e:  # noqa: BLE001
            model = None
        cls._LOAD_CACHE[model_name] = model
        return model

    def _label_indices(self) -> Tuple[int, int]:
        # cross-encoder/nli-* checkpoints use ['contradiction', 'entailment', 'neutral']
        ent, con = 1, 0
        try:
            id2label = {int(k): v.lower() for k, v in self.model.model.config.id2label.items()}
            for i, lab in id2label.items():
                if lab.startswith("entail"):
                    ent = i
                elif lab.startswith("contra"):
                    con = i
        except Exception:  # noqa: BLE001 - stub models / unknown configs: keep the documented default
            pass
        return ent, con

    @property
    def available(self) -> bool:
        return self.model is not None

    @staticmethod
    def _softmax(x):
        import numpy as np
        x = np.asarray(x, dtype=np.float64)
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    def score(self, claim: str, chunks: Sequence[Dict[str, Any]]) -> Tuple[float, Optional[Dict[str, Any]], float]:
        if not chunks:
            return 0.0, None, 0.0
        cand = self.prefilter_scorer.rank_chunks(claim, chunks, self.prefilter) if self.prefilter else list(chunks)
        pairs = [(f"{c.get('title', '')}. {c.get('text', '')}", claim) for c in cand]
        probs = self._softmax(self.model.predict(pairs))
        best_i = int(probs[:, self._ent_idx].argmax())
        return float(probs[best_i, self._ent_idx]), cand[best_i], float(probs[:, self._con_idx].max())


# --------------------------------------------------------------------------------------------------
# Verifier
# --------------------------------------------------------------------------------------------------
@dataclass
class GroundingConfig:
    backend: str = "auto"          # "auto" | "nli" | "lexical"
    tau: Optional[float] = None    # entailment/support threshold; None -> per-backend default
    nli_model: str = DEFAULT_NLI_MODEL
    numeric_penalty: float = 0.5   # multiplier when a stated dose is unsupported by the evidence
    contradiction_block: float = 0.90  # P(contradiction) at/above which a claim is flagged CONTRADICTED / lexical rescue is vetoed
    tau_lexical: float = 0.60      # NLI mode only: lexical coverage that can rescue a claim NLI scores below tau


def is_supported(support: float, lexical: float, p_con: float, num_ok: bool, tau: float, backend: str,
                 cfg: "GroundingConfig") -> bool:
    """Decision rule for one claim.

    lexical backend : coverage >= tau
    NLI backend     : entailment >= tau, OR (lexical coverage >= tau_lexical AND NLI is not highly confident of a
                      contradiction). NLI alone rejects many correct but terse imperative claims ("Initiate X 10mg daily")
                      against paragraph premises; lexical coverage alone accepts contradictions that reuse the guideline's
                      words. The two fail in opposite ways, so the combination is used (thresholds chosen on the
                      calibration half of the Tier-3 set; see src/grounding_eval.py).
    In both modes a dose the evidence does not contain is never 'supported'."""
    if not num_ok:
        return False
    if backend == "nli":
        return support >= tau or (lexical >= cfg.tau_lexical and p_con < cfg.contradiction_block)
    return support >= tau


@dataclass
class GroundingResult:
    passed: bool
    backend: str
    tau: float
    claims: List[Dict[str, Any]]
    min_support: float
    violations: List[str]
    citation_issues: List[str]
    fabricated_citations: List[str]
    unretrieved_citations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


class GroundingVerifier:
    """Verifies each claim against the guideline it CITES (claim-level anchoring).

    Premise selection per claim:
      * claim carries [Ref: X] and X is in the knowledge base -> ALL chunks of guideline X (does the cited source
        really say this?)
      * claim carries no tag -> the retrieved chunks plus the chunks of every guideline cited anywhere in the draft
        (drafts often cite once, at the end, for the whole recommendation)
    Citation integrity is reported independently: a Doc-ID that is not in the knowledge base is FABRICATED (fails
    the gate); a real Doc-ID that was not among the retrieved evidence is only a WARNING (the model cited from
    memory rather than from the evidence it was shown), it does not fail the gate by itself.
    """

    def __init__(self, config: Optional[GroundingConfig] = None, nli: Optional[NLIScorer] = None,
                 corpus: Optional[Iterable[Dict[str, Any]]] = None):
        self.config = config or GroundingConfig()
        self.lexical = LexicalScorer(corpus)
        self.kb_ids: Set[str] = set()
        self.doc_chunks: Dict[str, List[Dict[str, Any]]] = {}
        self.drugs: Set[str] = set()
        self._nli = nli
        self._nli_tried = nli is not None
        if corpus:
            self.set_corpus(corpus)

    def set_corpus(self, corpus: Iterable[Dict[str, Any]]) -> None:
        corpus = list(corpus)
        self.lexical.set_corpus(corpus)
        self.doc_chunks = {}
        for c in corpus:
            self.doc_chunks.setdefault(c.get("doc_id", ""), []).append(c)
        self.kb_ids = set(self.doc_chunks)

    def set_drug_lexicon(self, drugs: Iterable[str]) -> None:
        """Drug names used to bind each stated dose to its drug in the numeric-consistency check."""
        self.drugs = {d.lower() for d in drugs if d}

    def _get_nli(self) -> Optional[NLIScorer]:
        if self.config.backend == "lexical":
            return None
        if not self._nli_tried:
            self._nli_tried = True
            cand = NLIScorer(self.config.nli_model, prefilter_scorer=self.lexical)
            self._nli = cand if cand.available else None
        return self._nli

    @property
    def backend_name(self) -> str:
        return "nli" if self._get_nli() is not None else "lexical"

    @property
    def tau(self) -> float:
        return self.config.tau if self.config.tau is not None else DEFAULT_TAU[self.backend_name]

    def _premise(self, claim: Claim, retrieved: List[Dict[str, Any]], all_cited: List[str]) -> Tuple[List[Dict[str, Any]], str]:
        own = [r for r in claim.refs if r in self.doc_chunks]
        if own:
            return [c for r in own for c in self.doc_chunks[r]], "cited:" + ",".join(own)
        pool = list(retrieved)
        seen = {c.get("chunk_id") for c in pool}
        for r in all_cited:
            for c in self.doc_chunks.get(r, []):
                if c.get("chunk_id") not in seen:
                    pool.append(c)
                    seen.add(c.get("chunk_id"))
        return pool, "retrieved+cited"

    def verify(self, response_text: str, retrieved_chunks: Sequence[Dict[str, Any]]) -> GroundingResult:
        retrieved = list(retrieved_chunks)
        nli = self._get_nli()
        backend = "nli" if nli is not None else "lexical"
        scorer = nli if nli is not None else self.lexical
        tau = self.tau

        all_cited: List[str] = []
        for cid in _REF_RE.findall(response_text):
            if cid not in all_cited:
                all_cited.append(cid)

        claims = split_claims(response_text)
        claim_rows, violations = [], []
        for cl in claims:
            premise, premise_kind = self._premise(cl, retrieved, all_cited)
            support, best_chunk, p_con = (scorer.score(cl.text, premise) if premise else (0.0, None, 0.0))
            # In NLI mode the lexical coverage is also computed: NLI is strict on terse imperative claims, lexical
            # coverage is blind to contradictions, so the two are combined (see is_supported).
            lexical = support if backend == "lexical" else (self.lexical.score(cl.text, premise)[0] if premise else 0.0)
            num_ok, missing = (numbers_supported(cl.text, premise, self.drugs) if premise else (True, []))
            if not num_ok:
                support *= self.config.numeric_penalty
            supported = is_supported(support, lexical, p_con, num_ok, tau, backend, self.config)
            contradicted = (p_con >= self.config.contradiction_block) and not supported
            claim_rows.append({
                "claim": cl.text, "refs": cl.refs, "premise": premise_kind, "support": round(float(support), 4),
                "lexical": round(float(lexical), 4), "p_contradiction": round(float(p_con), 4),
                "best_chunk": (best_chunk or {}).get("chunk_id", ""),
                "best_doc": (best_chunk or {}).get("doc_id", ""),
                "numbers_supported": num_ok, "unsupported_numbers": missing,
                "contradicted": contradicted, "supported": supported,
            })
            if contradicted:
                violations.append(f"CONTRADICTED CLAIM: \"{cl.text[:120]}\" is contradicted by the cited/retrieved "
                                  f"guideline text (P={p_con:.2f}).")
            elif not supported:
                why = f" Unsupported dose(s): {', '.join(missing)}." if missing else ""
                violations.append(f"UNSUPPORTED CLAIM: \"{cl.text[:120]}\" is not entailed by its guideline evidence "
                                  f"(support {support:.2f} < tau {tau:.2f}).{why}")

        # citation integrity ------------------------------------------------------------------
        retrieved_ids = {c.get("doc_id", c.get("id", "")) for c in retrieved}
        fabricated = [c for c in all_cited if self.kb_ids and c not in self.kb_ids]
        unretrieved = [c for c in all_cited if c not in retrieved_ids and c not in fabricated]
        fail_issues, warnings = [], []
        for c in fabricated:
            fail_issues.append(f"FABRICATED CITATION: guideline '{c}' does not exist in the knowledge base "
                               f"(likely hallucinated).")
        for c in unretrieved:
            warnings.append(f"UNRETRIEVED CITATION: guideline '{c}' exists in the knowledge base but was not among the "
                            f"retrieved evidence shown to the generator.")
        if not all_cited and claims:
            fail_issues.append("MISSING CITATION: no claim-level [Ref: ...] tag was provided.")

        min_support = min((r["support"] for r in claim_rows), default=1.0)
        passed = not violations and not fail_issues
        return GroundingResult(
            passed=passed, backend=backend, tau=tau, claims=claim_rows, min_support=float(min_support),
            violations=violations + fail_issues, citation_issues=fail_issues + warnings,
            fabricated_citations=fabricated, unretrieved_citations=unretrieved)
