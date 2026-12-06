"""End-to-end graph tests with a mocked LLM, embeddings and compiler."""
import os
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from openpyxl import load_workbook

from agent.graph import build_graph
from agent.schemas import DraftBullet, DraftResume
from tests.conftest import FakeLLM, faithful_draft

JD_TEXT = "Backend Engineer at Acme. Python, FastAPI, PostgreSQL required. Docker and Redis a plus."


def _init(**kw):
    return {"jd_text": JD_TEXT, "company": "Acme", "jd_link": "https://x.test/job", **kw}


def _cfg(t):
    return {"configurable": {"thread_id": t}}


def fabricated_then_ok(sources):
    return DraftResume(bullets=[DraftBullet(source_id=sources[0]["id"], text="Cut latency by 99% on 7 services.")])


def test_happy_path_logs_row(wired, tmp_path):
    wired(FakeLLM())
    g = build_graph(MemorySaver())
    out = g.invoke(_init(auto_approve=True), _cfg("t1"))
    assert out["status"] == "logged" and out["version"] == 1
    wb = load_workbook(os.environ["TRACKER_PATH"])
    assert wb["Applications"]["B2"].value == "Acme"
    assert "\\documentclass" in wb["Resume Versions"]["C2"].value
    assert Path(out["pdf_path"]).exists()


def test_fabrication_is_retried_then_fixed(wired):
    fake = wired(FakeLLM(drafts=[fabricated_then_ok, faithful_draft]))
    out = build_graph(MemorySaver()).invoke(_init(auto_approve=True), _cfg("t2"))
    assert out["status"] == "logged"
    assert fake.draft_calls == 2 and out["report"]["ok"] is True


def test_persistent_fabrication_fails_loudly(wired):
    fake = wired(FakeLLM(drafts=[fabricated_then_ok]))
    out = build_graph(MemorySaver()).invoke(_init(auto_approve=True), _cfg("t3"))
    assert out["status"] == "failed" and "Verification failed" in out["error"]
    assert fake.draft_calls == 3                       # retry limit respected, no infinite loop
    assert not Path(os.environ["TRACKER_PATH"]).exists()


def test_critic_flag_blocks_draft(wired):
    wired(FakeLLM(critic_flags=["exp1-b1"]))
    out = build_graph(MemorySaver()).invoke(_init(auto_approve=True), _cfg("t4"))
    assert out["status"] == "failed"


def test_reject_writes_nothing(wired):
    wired(FakeLLM())
    g = build_graph(MemorySaver())
    cfg = _cfg("t5")
    g.invoke(_init(), cfg)
    snap = g.get_state(cfg)
    assert snap.next == ("approve",) and snap.tasks[0].interrupts      # paused at the human gate
    out = g.invoke(Command(resume={"action": "reject"}), cfg)
    assert out["status"] == "rejected"
    assert not Path(os.environ["TRACKER_PATH"]).exists()


def test_revise_then_approve(wired):
    fake = wired(FakeLLM())
    g = build_graph(MemorySaver())
    cfg = _cfg("t6")
    g.invoke(_init(), cfg)
    g.invoke(Command(resume={"action": "revise", "note": "Emphasise APIs"}), cfg)
    assert fake.draft_calls == 2                       # revise went back through Draft
    out = g.invoke(Command(resume={"action": "approve"}), cfg)
    assert out["status"] == "logged" and out["user_notes"] == ["Emphasise APIs"]


def test_overflow_tightens_and_redrafts(wired, monkeypatch):
    from agent import nodes
    fake = wired(FakeLLM())
    pages = iter([2, 1])
    monkeypatch.setattr(nodes, "page_count", lambda pdf: next(pages))
    out = build_graph(MemorySaver()).invoke(_init(auto_approve=True), _cfg("t7"))
    assert out["status"] == "logged" and out["bullet_cap"] == 4 and fake.draft_calls == 2


def test_compile_failure_fails_cleanly(wired, monkeypatch):
    from agent import llm, nodes
    wired(FakeLLM())
    monkeypatch.setattr(nodes, "compile_pdf", lambda tex: (False, "! Undefined control sequence."))
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "not latex")       # repair attempt returns junk
    out = build_graph(MemorySaver()).invoke(_init(auto_approve=True), _cfg("t8"))
    assert out["status"] == "failed" and "Undefined control sequence" in out["error"]
