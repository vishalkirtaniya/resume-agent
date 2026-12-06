import logging

from langgraph.checkpoint.memory import MemorySaver

from agent.graph import build_graph
from tests.conftest import FakeLLM, faithful_draft
from agent.schemas import DraftBullet, DraftResume

JD_TEXT = "Backend Engineer at Acme. Python, FastAPI, PostgreSQL required."


def _bad(sources):
    return DraftResume(bullets=[DraftBullet(source_id=sources[0]["id"], text="Cut latency by 99% on 7 services.")])


def test_every_step_and_route_is_logged(wired, caplog):
    caplog.set_level(logging.DEBUG, logger="resume")
    wired(FakeLLM(drafts=[_bad, faithful_draft]))
    out = build_graph(MemorySaver()).invoke(
        {"jd_text": JD_TEXT, "company": "Acme", "auto_approve": True}, {"configurable": {"thread_id": "log1"}}
    )
    text = caplog.text
    assert out["status"] == "logged"
    for step in [
        "[1/8] analyze_jd",
        "[2/8] retrieve",
        "[3/8] draft",
        "[4/8] verify",
        "[5/8] render",
        "[6/8] compile",
        "[7/8] approve",
        "[8/8] log",
    ]:
        assert f"{step}  START" in text and f"{step}  DONE" in text
    assert "result: REJECTED" in text and "fabricated:" in text  # the rejected first draft is visible
    assert "-> next: draft" in text and "-> next: render" in text  # routing decisions are visible
    assert "decision: APPROVED (auto-approve)" in text


def test_pause_at_approval_is_not_logged_as_error(wired, caplog):
    caplog.set_level(logging.INFO, logger="resume")
    wired(FakeLLM())
    g = build_graph(MemorySaver())
    g.invoke({"jd_text": JD_TEXT, "company": "Acme"}, {"configurable": {"thread_id": "log2"}})
    assert "PAUSED: waiting for your decision" in caplog.text
    assert "FAILED" not in caplog.text
