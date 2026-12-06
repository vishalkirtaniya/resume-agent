import json
import re
from pathlib import Path

import numpy as np
import pytest

from agent import llm, nodes
from agent.schemas import CriticReport, DraftBullet, DraftResume, JDAnalysis

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Isolate every test: sample profile, temp cache/outputs/tracker, no real network."""
    monkeypatch.setenv("PROFILE_PATH", str(ROOT / "profile" / "profile.example.json"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("TRACKER_PATH", str(tmp_path / "tracker.xlsx"))
    monkeypatch.setenv("SKIP_LLM_CRITIC", "0")
    monkeypatch.setenv("AUTO_APPROVE", "0")


def fake_encode(texts):
    """Deterministic bag-of-words embedding, so tests never download a model."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9+#]+", t.lower()):
            out[i, hash(w) % 64] += 1
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


class FakeLLM:
    """Stands in for chat_json. `script` is a list of callables(source_bullets) -> DraftResume for successive drafts."""

    def __init__(self, drafts=None, critic_flags=None):
        self.drafts = list(drafts or [])
        self.critic_flags = critic_flags or []
        self.draft_calls = 0

    def __call__(self, system, user, schema, retries=2):
        if schema is JDAnalysis:
            return JDAnalysis(role="Backend Engineer", company="Acme", seniority="Junior",
                              must_have_skills=["Python", "FastAPI", "PostgreSQL"],
                              nice_to_have=["Docker", "Redis"], keywords=["Python", "FastAPI", "PostgreSQL", "REST APIs"])
        payload = json.loads(user)
        if schema is DraftResume:
            self.draft_calls += 1
            make = self.drafts[min(self.draft_calls - 1, len(self.drafts) - 1)] if self.drafts else faithful_draft
            return make(payload["source_bullets"])
        if schema is CriticReport:
            return CriticReport(unsupported=self.critic_flags, feedback="")
        raise AssertionError(f"unexpected schema {schema}")


def faithful_draft(sources, cap=5):
    return DraftResume(
        summary="Backend engineer who builds reliable APIs.",
        skills={"Backend": ["FastAPI", "PostgreSQL"], "Languages": ["Python"]},
        bullets=[DraftBullet(source_id=s["id"], text=s["text"]) for s in sources[:cap]])


@pytest.fixture
def wired(monkeypatch):
    """Patch embeddings, LLM and compiler. Returns a function to install a FakeLLM."""
    monkeypatch.setattr(nodes, "_encode", fake_encode)

    def fake_compile(tex):
        tex.with_suffix(".pdf").write_bytes(b"%PDF-1.4 fake")
        return True, ""

    monkeypatch.setattr(nodes, "compile_pdf", fake_compile)
    monkeypatch.setattr(nodes, "page_count", lambda pdf: 1)

    def install(fake: FakeLLM):
        monkeypatch.setattr(llm, "chat_json", fake)
        return fake

    return install
