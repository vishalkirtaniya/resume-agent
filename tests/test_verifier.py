"""Adversarial tests: fabrication must be caught."""
from agent.nodes import coverage, rule_checks
from agent.schemas import DraftBullet, DraftResume, JDAnalysis
from agent.tools import chunk_profile, load_profile

JD = JDAnalysis(role="Backend Engineer", must_have_skills=["Python", "Kubernetes"], nice_to_have=["Docker"],
                keywords=["Python", "Kubernetes", "REST APIs"])


def _run(draft, cap=5):
    p = load_profile()
    ids = {c["id"] for c in chunk_profile(p)}
    return rule_checks(draft, p, ids, JD, cap)


def test_faithful_rewrite_passes():
    d = DraftResume(skills={"Languages": ["Python"]}, bullets=[DraftBullet(
        source_id="exp1-b2", text="Reduced PostgreSQL query latency by 40% via indexes and rewritten slow joins.")])
    fab, vio = _run(d)
    assert fab == [] and vio == []


def test_invented_metric_is_caught():
    d = DraftResume(bullets=[DraftBullet(source_id="exp1-b2", text="Cut PostgreSQL latency by 90% with indexes.")])
    fab, _ = _run(d)
    assert any("90" in f for f in fab)


def test_invented_skill_is_caught():
    d = DraftResume(skills={"Tools": ["Kubernetes"]}, bullets=[DraftBullet(source_id="exp1-b1", text="Built FastAPI services.")])
    fab, _ = _run(d)
    assert any("Kubernetes" in f for f in fab)


def test_jd_keyword_stuffing_is_caught():
    d = DraftResume(bullets=[DraftBullet(source_id="exp1-b1", text="Built FastAPI services deployed on Kubernetes.")])
    fab, _ = _run(d)
    assert any("Kubernetes" in f for f in fab)


def test_unknown_source_id_is_caught():
    d = DraftResume(bullets=[DraftBullet(source_id="nope-1", text="Did something great.")])
    fab, _ = _run(d)
    assert any("unknown source_id" in f for f in fab)


def test_summary_fabrication_is_caught():
    d = DraftResume(summary="Led a team of 25 engineers.", bullets=[DraftBullet(source_id="exp1-b1", text="Built FastAPI services.")])
    fab, _ = _run(d)
    assert any("summary" in f for f in fab)


def test_per_employer_cap_and_length():
    bullets = [DraftBullet(source_id=f"exp1-b{i}", text="x") for i in (1, 2, 3)]
    _, vio = _run(DraftResume(bullets=bullets), cap=2)
    assert any("exp1" in v for v in vio)
    long = DraftResume(bullets=[DraftBullet(source_id="exp1-b3", text="a" * 300)])
    _, vio = _run(long)
    assert any("chars" in v for v in vio)


def test_coverage_reports_honest_gaps():
    d = DraftResume(skills={"L": ["Python"]}, bullets=[DraftBullet(source_id="exp1-b1", text="Built Python services.")])
    missing, matched, score = coverage(d, JD)
    assert missing == ["Kubernetes"] and "Python" in matched and score == 50
