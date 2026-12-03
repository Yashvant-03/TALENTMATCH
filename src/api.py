"""FastAPI service for TALENTMATCH resume-to-JD matching."""

from typing import Dict, List, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.pipeline import TalentMatchPipeline

app = FastAPI(
    title="TALENTMATCH API",
    description="Transformer-based resume and job-description matching with skill-evidence extraction.",
    version="1.0.0",
)

_pipeline: Optional[TalentMatchPipeline] = None


def get_pipeline() -> TalentMatchPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = TalentMatchPipeline(load_cross_encoder=True)
    return _pipeline


class MatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=1, description="Candidate resume text")
    job_description: str = Field(..., min_length=1, description="Target job description text")
    use_cross_encoder: bool = Field(
        default=True,
        description="Whether to run two-stage cross-encoder reranking",
    )


class MatchResponse(BaseModel):
    semantic_score: float
    required_coverage: float
    hybrid_score: float
    cross_encoder_score: Optional[float] = None
    matched_required_skills: List[str]
    missing_required_skills: List[str]
    matched_preferred_skills: List[str]
    missing_preferred_skills: List[str]
    skill_evidence: Dict[str, List[str]]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/match", response_model=MatchResponse)
def match_resume_to_jd(payload: MatchRequest) -> MatchResponse:
    pipeline = get_pipeline()
    result = pipeline.match_single(
        resume_text=payload.resume_text,
        jd_text=payload.job_description,
        use_cross_encoder=payload.use_cross_encoder,
    )
    return MatchResponse(**result)
