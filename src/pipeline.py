"""Core matching, skill extraction, and scoring pipeline for TALENTMATCH."""

import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BI_ENCODER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

SKILL_PATTERNS: Dict[str, str] = {
    "python": r"\bpython\b",
    "flask": r"\bflask\b",
    "fastapi": r"\bfastapi\b",
    "rest apis": r"\brest\s+apis?\b|\bapi\s+endpoints?\b",
    "sql": r"\bsql\b",
    "postgresql": r"\bpostgresql\b",
    "git": r"\bgit\b",
    "automated testing": r"\bautomated\s+testing\b",
    "software testing": r"\bsoftware\s+testing\b|\bunit\s+testing\b",
    "debugging": r"\bdebugging\b",
    "docker": r"\bdocker\b",
    "pandas": r"\bpandas\b",
    "numpy": r"\bnumpy\b",
    "excel": r"\bexcel\b",
    "power bi": r"\bpower\s+bi\b",
    "exploratory data analysis": r"\bexploratory\s+data\s+analysis\b",
    "data cleaning": r"\bdata\s+cleaning\b",
    "data analysis": r"\bdata\s+analysis\b",
    "reporting": r"\breporting\b|\breports?\b",
    "dashboard creation": r"\bdashboard\s+creation\b|\bdashboards?\b|\bdashboard\s+development\b",
    "scikit-learn": r"\bscikit-learn\b",
    "feature engineering": r"\bfeature\s+engineering\b",
    "model evaluation": r"\bmodel\s+evaluation\b",
    "machine learning": r"\bmachine\s+learning\b|\bml\b",
    "cross-validation": r"\bcross-validation\b",
    "classification": r"\bclassification\b",
    "regression": r"\bregression\b",
    "transformers": r"\btransformers\b",
    "tokenization": r"\btokenization\b",
    "text classification": r"\btext\s+classification\b",
    "sentence embeddings": r"\bsentence\s+embeddings?\b",
    "semantic search": r"\bsemantic\s+search\b",
    "hugging face": r"\bhugging\s+face\b",
    "pytorch": r"\bpytorch\b",
    "nlp": r"\bnlp\b|\bnatural\s+language\s+processing\b",
    "cnns": r"\bcnns?\b|\bconvolutional\s+neural\s+networks?\b",
    "image classification": r"\bimage\s+classification\b",
    "html": r"\bhtml\b",
    "css": r"\bcss\b",
    "javascript": r"\bjavascript\b",
    "react": r"\breact\b",
    "responsive design": r"\bresponsive\s+(?:web\s+)?design\b",
    "linux": r"\blinux\b",
    "ci/cd": r"\bci/cd\b",
    "java": r"\bjava\b",
    "oop": r"\boop\b|\bobject-oriented\s+programming\b",
    "data structures": r"\bdata\s+structures\b",
    "communication": r"\bcommunication\b|\bstakeholder\s+communication\b",
    "application deployment": r"\bapplication\s+deployment\b|\bdeployment\s+automation\b",
}

SKILL_ALIASES: Dict[str, List[str]] = {
    "postgresql": ["sql"],
}


def extract_skill_evidence(text: str) -> Dict[str, List[str]]:
    """Extract matched skill phrases from text using word-boundary regexes."""
    if not text or not isinstance(text, str):
        return {}
    evidence: Dict[str, List[str]] = {}
    for skill, pattern in SKILL_PATTERNS.items():
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            evidence[skill] = list(dict.fromkeys(m.strip() for m in matches if m.strip()))
    return evidence


def get_effective_evidence(evidence: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Expand direct skill evidence with configured domain aliases (e.g., postgresql -> sql)."""
    effective = {k: list(v) for k, v in evidence.items()}
    for source_skill, implied_skills in SKILL_ALIASES.items():
        if source_skill in evidence:
            for implied in implied_skills:
                if implied not in effective:
                    effective[implied] = list(evidence[source_skill])
    return effective


def extract_jd_requirements(jd_text: str) -> Tuple[Set[str], Set[str]]:
    """Extract required and preferred skills from a job description."""
    lower = jd_text.lower()
    req_section, pref_section = jd_text, ""
    if "preferred" in lower:
        idx = lower.index("preferred")
        req_section = jd_text[:idx]
        pref_section = jd_text[idx:]

    req_skills = set(get_effective_evidence(extract_skill_evidence(req_section)).keys())
    pref_skills = set(get_effective_evidence(extract_skill_evidence(pref_section)).keys()) - req_skills
    return req_skills, pref_skills


class TalentMatchPipeline:
    """End-to-end bi-encoder, cross-encoder, and skill-evidence matching pipeline."""

    def __init__(
        self,
        bi_encoder_name: str = BI_ENCODER_MODEL,
        cross_encoder_name: str = CROSS_ENCODER_MODEL,
        load_cross_encoder: bool = False,
    ):
        self.bi_encoder = SentenceTransformer(bi_encoder_name)
        self.cross_encoder: Optional[CrossEncoder] = (
            CrossEncoder(cross_encoder_name) if load_cross_encoder else None
        )
        self.cross_encoder_name = cross_encoder_name

    def _ensure_cross_encoder(self) -> CrossEncoder:
        if self.cross_encoder is None:
            self.cross_encoder = CrossEncoder(self.cross_encoder_name)
        return self.cross_encoder

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.bi_encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def semantic_similarity_matrix(self, resumes: List[str], jobs: List[str]) -> np.ndarray:
        r_emb = self.encode(resumes)
        j_emb = self.encode(jobs)
        return cosine_similarity(r_emb, j_emb)

    def rerank_pairs(self, pairs: List[Tuple[str, str]]) -> np.ndarray:
        ce = self._ensure_cross_encoder()
        return np.asarray(ce.predict(pairs, show_progress_bar=False), dtype=float)

    def match_single(
        self,
        resume_text: str,
        jd_text: str,
        use_cross_encoder: bool = False,
    ) -> Dict[str, object]:
        r_emb = self.encode([resume_text])
        j_emb = self.encode([jd_text])
        semantic_score = float(cosine_similarity(r_emb, j_emb)[0, 0])

        resume_evidence = get_effective_evidence(extract_skill_evidence(resume_text))
        resume_skills = set(resume_evidence.keys())
        req_skills, pref_skills = extract_jd_requirements(jd_text)

        matched_required = sorted(resume_skills & req_skills)
        missing_required = sorted(req_skills - resume_skills)
        matched_preferred = sorted(resume_skills & pref_skills)
        missing_preferred = sorted(pref_skills - resume_skills)

        req_coverage = (
            len(matched_required) / len(req_skills) if req_skills else 1.0
        )
        hybrid_score = 0.5 * semantic_score + 0.5 * req_coverage

        result: Dict[str, object] = {
            "semantic_score": round(semantic_score, 4),
            "required_coverage": round(req_coverage, 4),
            "hybrid_score": round(hybrid_score, 4),
            "matched_required_skills": matched_required,
            "missing_required_skills": missing_required,
            "matched_preferred_skills": matched_preferred,
            "missing_preferred_skills": missing_preferred,
            "skill_evidence": {
                k: resume_evidence[k] for k in sorted(resume_skills & (req_skills | pref_skills))
            },
        }

        if use_cross_encoder:
            ce_score = float(self.rerank_pairs([(resume_text, jd_text)])[0])
            result["cross_encoder_score"] = round(ce_score, 4)

        return result
