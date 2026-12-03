import ast
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import TalentMatchPipeline

DATA = ROOT / "data"
RESUME_FILE = DATA / "synthetic" / "resumes.csv"
JOBS_FILE = DATA / "synthetic" / "job_descriptions.csv"
HYBRID_FILE = DATA / "evaluation" / "hybrid_ranking_results.csv"
SEMANTIC_FILE = DATA / "evaluation" / "semantic_ranking_results.csv"
SUMMARY_FILE = DATA / "evaluation" / "final_model_summary.csv"

st.set_page_config(page_title="TALENTMATCH", page_icon="🎯", layout="wide")


@st.cache_resource
def load_pipeline():
    return TalentMatchPipeline(load_cross_encoder=True)


@st.cache_data
def load_data():
    resumes = pd.read_csv(RESUME_FILE)
    jobs = pd.read_csv(JOBS_FILE)
    hybrid = pd.read_csv(HYBRID_FILE)
    semantic = pd.read_csv(SEMANTIC_FILE)
    summary = pd.read_csv(SUMMARY_FILE)
    return resumes, jobs, hybrid, semantic, summary


def extract_text_from_upload(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    return uploaded_file.read().decode("utf-8", errors="ignore").strip()


def parse_list(value):
    if pd.isna(value) or not str(value).strip():
        return []
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        try:
            parsed = ast.literal_eval(value)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, SyntaxError):
            return []


st.title("TALENTMATCH")
st.caption("Transformer-based resume & job-description matching with evidence-backed skill analysis.")

tab_live, tab_explorer = st.tabs(["Live Inference", "Saved Evaluation Explorer"])

with tab_live:
    st.subheader("Live Resume vs. Job Description Matching")
    col1, col2 = st.columns(2)

    with col1:
        uploaded_file = st.file_uploader("Upload Resume (PDF or TXT)", type=["pdf", "txt"])
        resume_text_input = st.text_area(
            "Or paste Resume text",
            height=220,
            placeholder="Paste resume text here...",
        )

    with col2:
        jd_text_input = st.text_area(
            "Paste Job Description",
            height=295,
            placeholder="Paste job description (include Required / Preferred sections if available)...",
        )

    use_reranker = st.checkbox("Enable Cross-Encoder Reranking (Two-Stage)", value=True)

    if st.button("Run Match", type="primary"):
        final_resume = extract_text_from_upload(uploaded_file) if uploaded_file else resume_text_input.strip()
        final_jd = jd_text_input.strip()

        if not final_resume or not final_jd:
            st.warning("Provide both a resume (upload or paste) and a job description.")
        else:
            with st.spinner("Running bi-encoder, skill extraction, and cross-encoder..."):
                pipeline = load_pipeline()
                result = pipeline.match_single(final_resume, final_jd, use_cross_encoder=use_reranker)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Hybrid Score", f"{result['hybrid_score']:.3f}")
            m2.metric("Bi-Encoder Similarity", f"{result['semantic_score']:.3f}")
            m3.metric("Required Skill Coverage", f"{result['required_coverage']:.0%}")
            if "cross_encoder_score" in result:
                m4.metric("Cross-Encoder Score", f"{result['cross_encoder_score']:.3f}")

            c_req, c_miss = st.columns(2)
            with c_req:
                st.markdown("**Matched Required Skills**")
                st.write(result["matched_required_skills"] or "None detected")
                st.markdown("**Matched Preferred Skills**")
                st.write(result["matched_preferred_skills"] or "None detected")
            with c_miss:
                st.markdown("**Missing Required Skills**")
                st.write(result["missing_required_skills"] or "None")
                st.markdown("**Missing Preferred Skills**")
                st.write(result["missing_preferred_skills"] or "None")

            with st.expander("Skill Evidence Phrases"):
                st.json(result["skill_evidence"])

with tab_explorer:
    resumes, jobs, hybrid, semantic, summary = load_data()
    st.subheader("Model Evaluation Summary (40 Reviewed Pairs)")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Explore Saved Rankings")
    selected_resume = st.selectbox("Select Resume", resumes["resume_id"].tolist())
    r_text = resumes.loc[resumes["resume_id"] == selected_resume, "resume_text"].values[0]
    st.text_area("Resume Text", r_text.strip(), height=120, disabled=True)

    r_hybrid = hybrid[hybrid["resume_id"] == selected_resume].sort_values("hybrid_score", ascending=False)
    st.dataframe(
        r_hybrid[["job_id", "hybrid_score", "semantic_score", "required_coverage"]].head(5),
        use_container_width=True,
        hide_index=True,
    )
