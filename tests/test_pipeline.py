from src.pipeline import extract_skill_evidence, get_effective_evidence, extract_jd_requirements


def test_skill_extraction_and_alias():
    evidence = extract_skill_evidence("Built REST APIs using FastAPI, Docker, and PostgreSQL.")
    effective = get_effective_evidence(evidence)
    assert "fastapi" in effective
    assert "docker" in effective
    assert "postgresql" in effective
    assert "sql" in effective  # alias from postgresql


def test_jd_requirement_split():
    jd = "Required: Python, SQL, Git. Preferred: FastAPI, Docker."
    req, pref = extract_jd_requirements(jd)
    assert {"python", "sql", "git"}.issubset(req)
    assert {"fastapi", "docker"}.issubset(pref)
    assert not (req & pref)
