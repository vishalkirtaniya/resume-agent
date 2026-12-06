from typing import TypedDict

from pydantic import BaseModel, Field


class JDAnalysis(BaseModel):
    role: str
    company: str = ""
    seniority: str = ""
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class DraftBullet(BaseModel):
    source_id: str          # id of the profile bullet this rewrites
    text: str


class DraftResume(BaseModel):
    summary: str = ""
    skills: dict[str, list[str]] = Field(default_factory=dict)
    bullets: list[DraftBullet] = Field(default_factory=list)


class CriticReport(BaseModel):
    unsupported: list[str] = Field(default_factory=list)   # source_ids (or "summary") with added claims
    feedback: str = ""


class VerifierReport(BaseModel):
    ok: bool
    fabricated: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)
    keywords_matched: list[str] = Field(default_factory=list)
    match_score: int = 0
    feedback: str = ""


class State(TypedDict, total=False):
    # inputs
    jd_text: str
    company: str
    jd_link: str
    auto_approve: bool
    # pipeline data (plain dicts so checkpoints serialise cleanly)
    jd: dict
    retrieved: list
    draft: dict
    report: dict
    # control
    attempts: int
    bullet_cap: int
    overflow: int
    repaired: bool
    feedback: str
    user_notes: list
    # outputs
    out_dir: str
    tex_path: str
    pdf_path: str
    pages: int
    version: int
    status: str
    error: str
