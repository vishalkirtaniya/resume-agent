"""Graph nodes. Each takes the state dict and returns a partial update. Heavy logic lives in pure functions."""
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from langgraph.types import interrupt

from agent import llm
from agent.schemas import CriticReport, DraftResume, JDAnalysis, VerifierReport
from agent.tools import (
    assemble_resume, cache_dir, chunk_profile, compile_pdf, load_profile, log_to_xlsx, outputs_dir,
    page_count, profile_bullets, profile_corpus, render_tex, slug,
)
from agent.tracing import trace

DEFAULT_CAP = 5            # max bullets per employer/project
MAX_BULLET_CHARS = 220


def _max_attempts() -> int:
    return int(os.getenv("MAX_DRAFT_ATTEMPTS", "3"))


# ═══════════════ 1. Analyze JD ═══════════════
JD_SYSTEM = """You extract structured data from job descriptions.
Return ONLY a JSON object with these keys:
role (string), company (string), seniority (string),
must_have_skills (list of strings), nice_to_have (list of strings),
keywords (list of strings: exact terms an ATS would scan for).
Use the JD's own wording for skills and keywords. Do not invent anything.

Example input:
"Acme is hiring a Junior Backend Engineer. You must know Python and PostgreSQL. Docker is a plus."
Example output:
{"role":"Backend Engineer","company":"Acme","seniority":"Junior",
 "must_have_skills":["Python","PostgreSQL"],"nice_to_have":["Docker"],
 "keywords":["Python","PostgreSQL","Docker","backend"]}"""


def analyze_jd_text(jd_text: str) -> JDAnalysis:
    f = cache_dir() / f"jd_{hashlib.sha256(jd_text.encode()).hexdigest()[:16]}.json"
    if f.exists():
        return JDAnalysis.model_validate_json(f.read_text())
    jd = llm.chat_json(JD_SYSTEM, f"Job description:\n{jd_text}", JDAnalysis)
    f.write_text(jd.model_dump_json())
    return jd


@trace("analyze_jd")
def analyze_jd(state: dict) -> dict:
    jd = analyze_jd_text(state["jd_text"])
    return {"jd": jd.model_dump(), "attempts": 0, "overflow": 0, "repaired": False,
            "bullet_cap": state.get("bullet_cap") or DEFAULT_CAP, "feedback": "",
            "user_notes": state.get("user_notes") or [], "status": "analyzed"}


# ═══════════════ 2. Retrieve (local embeddings + keyword overlap) ═══════════════
_EMB_MODEL = "BAAI/bge-small-en-v1.5"
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_emb = None


def _model():
    global _emb
    if _emb is None:
        from fastembed import TextEmbedding
        _emb = TextEmbedding(_EMB_MODEL, cache_dir=str(Path(__file__).resolve().parent.parent / ".models"))
    return _emb


def _encode(texts: list[str]) -> np.ndarray:
    v = np.array(list(_model().embed(texts)), dtype=np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def embed_chunks(chunks: list[dict]) -> np.ndarray:
    """Embed every chunk once; reuse cached vectors while the profile is unchanged."""
    texts = [c["text"] + " " + " ".join(c["tags"]) for c in chunks]
    key = hashlib.sha256(("|".join(texts) + _EMB_MODEL).encode()).hexdigest()
    cache = cache_dir() / "embeddings.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["key"]) == key:
            return z["vecs"]
    vecs = _encode(texts)
    np.savez(cache, key=key, vecs=vecs)
    return vecs


def retrieve_chunks(jd: JDAnalysis, jd_text: str, chunks: list[dict], k: int = 14, per_parent: int = 5) -> list[dict]:
    vecs = embed_chunks(chunks)
    query = _QUERY_PREFIX + " ".join([jd.role, *jd.must_have_skills, *jd.keywords]) + " " + jd_text[:800]
    q = _encode([query])[0]
    sem = vecs @ q
    sem = (sem - sem.min()) / (np.ptp(sem) + 1e-9)

    terms = {t.lower() for t in [*jd.must_have_skills, *jd.nice_to_have, *jd.keywords]}
    scored = []
    for c, s in zip(chunks, sem):
        hay = (c["text"] + " " + " ".join(c["tags"])).lower()
        hits = sorted(t for t in terms if t in hay)
        kw = len(hits) / max(len(terms), 1)
        scored.append({**c, "score": round(float(0.7 * s + 0.3 * min(kw * 3, 1)), 3), "keywords_hit": hits})
    scored.sort(key=lambda x: x["score"], reverse=True)

    out, count = [], {}                      # diversity: don't let one employer dominate
    for c in scored:
        if count.get(c["parent_id"], 0) < per_parent:
            out.append(c)
            count[c["parent_id"]] = count.get(c["parent_id"], 0) + 1
        if len(out) >= k:
            break
    return out


@trace("retrieve")
def retrieve(state: dict) -> dict:
    chunks = chunk_profile(load_profile())
    jd = JDAnalysis(**state["jd"])
    top = retrieve_chunks(jd, state["jd_text"], chunks, k=int(os.getenv("RETRIEVE_K", "14")))
    return {"retrieved": top, "status": "retrieved"}


# ═══════════════ 3. Draft ═══════════════
DRAFT_SYSTEM = """You tailor a resume to a job description using ONLY the facts provided.
Return ONLY a JSON object: {"summary": str, "skills": {group: [skill, ...]}, "bullets": [{"source_id": str, "text": str}]}

Rules:
- Every bullet MUST rewrite exactly one provided source bullet and carry that bullet's id as source_id.
- Use only facts, numbers and technologies present in that source bullet. NEVER invent metrics, tools, scope or titles.
- Mirror the job description's wording ONLY where it is truthful for that bullet.
- Start with a strong action verb. Keep each bullet to one or two lines (max 200 characters).
- Do not use a stronger verb than the source supports (do not turn "contributed" into "led").
- Pick the most relevant bullets, ordered by relevance. At most CAP bullets per employer or project.
- skills: use ONLY skills from the provided profile_skills. Regroup and reorder, JD-relevant first. Never add new ones.
- summary: one or two sentences using only facts from profile_summary and the bullets. Empty string if unsure.
- Apply feedback_to_fix and reviewer_notes if present."""


def build_draft_prompt(state: dict, profile: dict) -> tuple[str, str]:
    cap = state.get("bullet_cap") or DEFAULT_CAP
    payload = {
        "job_description_analysis": state["jd"],
        "profile_summary": profile.get("summary", ""),
        "profile_skills": profile.get("skills", {}),
        "source_bullets": [{"id": c["id"], "employer_or_project": c["parent"], "text": c["text"]}
                           for c in state["retrieved"]],
        "feedback_to_fix": state.get("feedback", ""),
        "reviewer_notes": state.get("user_notes", []),
    }
    return DRAFT_SYSTEM.replace("CAP", str(cap)), json.dumps(payload, ensure_ascii=False)


@trace("draft")
def draft(state: dict) -> dict:
    system, user = build_draft_prompt(state, load_profile())
    d = llm.chat_json(system, user, DraftResume)
    return {"draft": d.model_dump(), "attempts": state.get("attempts", 0) + 1, "status": "drafted"}


# ═══════════════ 4. Verify (rules first, LLM critic second) ═══════════════
_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _nums(text: str) -> set[str]:
    return {n.rstrip(".,") for n in _NUM.findall(text)}


def _has_term(text: str, term: str) -> bool:
    return re.search(r"(?<![\w+#])" + re.escape(term.lower()) + r"(?![\w+#])", text.lower()) is not None


def rule_checks(draft: DraftResume, profile: dict, retrieved_ids: set[str], jd: JDAnalysis,
                cap: int) -> tuple[list[str], list[str]]:
    """Deterministic fabrication and format checks. Returns (fabricated, violations)."""
    by_id = profile_bullets(profile)
    corpus = profile_corpus(profile)
    allowed_skills = {s.lower() for items in profile.get("skills", {}).values() for s in items}
    jd_terms = {t for t in [*jd.must_have_skills, *jd.nice_to_have, *jd.keywords] if len(t.strip()) >= 2}
    fabricated: list[str] = []
    violations: list[str] = []
    per_parent: dict[str, int] = {}

    for b in draft.bullets:
        if b.source_id not in by_id:
            fabricated.append(f"[{b.source_id}] unknown source_id")
            continue
        if b.source_id not in retrieved_ids:
            violations.append(f"[{b.source_id}] was not in the provided source bullets")
        src = by_id[b.source_id]
        extra = _nums(b.text) - _nums(src["text"])
        if extra:
            fabricated.append(f"[{b.source_id}] number(s) {sorted(extra)} not in the source bullet")
        for t in sorted(jd_terms):
            if _has_term(b.text, t) and not _has_term(corpus, t):
                fabricated.append(f"[{b.source_id}] claims '{t}', which is nowhere in the profile")
        if len(b.text) > MAX_BULLET_CHARS:
            violations.append(f"[{b.source_id}] is {len(b.text)} chars (max {MAX_BULLET_CHARS})")
        per_parent[src["parent_id"]] = per_parent.get(src["parent_id"], 0) + 1

    for pid, n in per_parent.items():
        if n > cap:
            violations.append(f"{pid} has {n} bullets (max {cap})")
    if not draft.bullets:
        violations.append("draft has no bullets")

    for g, items in draft.skills.items():
        for s in items:
            if s.lower() not in allowed_skills:
                fabricated.append(f"skill '{s}' is not in the profile skills")

    if draft.summary:
        extra = _nums(draft.summary) - _nums(corpus)
        if extra:
            fabricated.append(f"summary has number(s) {sorted(extra)} not in the profile")
        for t in sorted(jd_terms):
            if _has_term(draft.summary, t) and not _has_term(corpus, t):
                fabricated.append(f"summary claims '{t}', which is nowhere in the profile")
    return fabricated, violations


CRITIC_SYSTEM = """You are a strict resume fact-checker. For each item you get the ORIGINAL profile text and the REWRITTEN text.
Flag an item as unsupported if the rewrite adds a claim, tool, metric, scope, ownership or seniority not in the original,
or uses a stronger verb than the original supports (e.g. "led" for "contributed"). Rewording alone is fine.
Return ONLY JSON: {"unsupported": [ids], "feedback": "one short sentence per problem"}.
Use the item id, or "summary" for the summary. Return {"unsupported": [], "feedback": ""} if everything is supported."""


def llm_critic(draft: DraftResume, profile: dict) -> CriticReport:
    by_id = profile_bullets(profile)
    items = [{"id": b.source_id, "original": by_id[b.source_id]["text"], "rewritten": b.text}
             for b in draft.bullets if b.source_id in by_id]
    payload = {"items": items}
    if draft.summary:
        payload["summary_check"] = {"id": "summary", "rewritten": draft.summary,
                                    "original_profile_summary": profile.get("summary", ""),
                                    "profile_skills": profile.get("skills", {}),
                                    "profile_bullets": [i["original"] for i in items]}
    return llm.chat_json(CRITIC_SYSTEM, json.dumps(payload, ensure_ascii=False), CriticReport)


def coverage(draft: DraftResume, jd: JDAnalysis) -> tuple[list[str], list[str], int]:
    text = " ".join([draft.summary, *[b.text for b in draft.bullets],
                     *[s for items in draft.skills.values() for s in items]])
    must = [t for t in jd.must_have_skills if t.strip()]
    missing = [t for t in must if not _has_term(text, t)]
    matched = [t for t in dict.fromkeys([*jd.must_have_skills, *jd.nice_to_have, *jd.keywords]) if _has_term(text, t)]
    score = round(100 * (len(must) - len(missing)) / len(must)) if must else 100
    return missing, matched, score


@trace("verify")
def verify(state: dict) -> dict:
    profile = load_profile()
    d = DraftResume(**state["draft"])
    jd = JDAnalysis(**state["jd"])
    cap = state.get("bullet_cap") or DEFAULT_CAP
    fabricated, violations = rule_checks(d, profile, {c["id"] for c in state["retrieved"]}, jd, cap)

    notes = []
    if not fabricated and os.getenv("SKIP_LLM_CRITIC", "0") != "1":
        try:
            critic = llm_critic(d, profile)
            fabricated += [f"[{i}] flagged by critic as unsupported" for i in critic.unsupported]
            if critic.feedback:
                notes.append(critic.feedback)
        except Exception as e:                      # rules still apply if the critic call fails
            notes.append(f"(LLM critic skipped: {e})")

    missing, matched, score = coverage(d, jd)
    ok = not fabricated and not violations
    feedback = ""
    if not ok:
        feedback = "Fix these problems and keep everything else: " + "; ".join(fabricated + violations + notes)
    report = VerifierReport(ok=ok, fabricated=fabricated, violations=violations, missing_keywords=missing,
                            keywords_matched=matched, match_score=score, feedback=feedback)
    return {"report": report.model_dump(), "feedback": feedback if not ok else "",
            "status": "verified" if ok else "rejected"}


# ═══════════════ 5. Render / compile ═══════════════
@trace("render")
def render(state: dict) -> dict:
    profile = load_profile()
    data = assemble_resume(profile, state["draft"])
    company = state.get("company") or state["jd"].get("company") or "company"
    out_dir = Path(state.get("out_dir") or outputs_dir() / f"{slug(company)}_{datetime.now():%Y%m%d_%H%M%S}")
    tex = render_tex(data, out_dir)
    return {"out_dir": str(out_dir), "tex_path": str(tex), "repaired": False, "status": "rendered"}


REPAIR_SYSTEM = """You fix LaTeX compile errors. You receive a .tex file and the compiler error.
Make the SMALLEST change that fixes the error. Do not change wording, numbers or structure.
Return ONLY the full corrected .tex file, nothing else."""


def repair_tex(tex_src: str, log: str) -> str | None:
    out = llm.chat(REPAIR_SYSTEM, f"ERROR LOG:\n{log[-1500:]}\n\nTEX:\n{tex_src}")
    out = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", out.strip())
    return out if out.lstrip().startswith("\\documentclass") else None


@trace("compile")
def compile_node(state: dict) -> dict:
    tex = Path(state["tex_path"])
    ok, log = compile_pdf(tex)
    repaired = state.get("repaired", False)
    if not ok and not repaired:                     # one fix attempt
        try:
            fixed = repair_tex(tex.read_text(encoding="utf-8"), log)
        except Exception:
            fixed = None
        repaired = True
        if fixed:
            tex.write_text(fixed, encoding="utf-8")
            ok, log = compile_pdf(tex)
    if not ok:
        return {"status": "failed", "error": f"LaTeX compile failed:\n{log[-1500:]}", "repaired": repaired}

    pdf = tex.with_suffix(".pdf")
    pages = page_count(pdf)
    limit = int(os.getenv("PAGE_LIMIT", "1"))
    if pages > limit and state.get("overflow", 0) < 2:        # send back to Draft with a tighter cap
        return {"status": "overflow", "overflow": state.get("overflow", 0) + 1, "attempts": 0,
                "bullet_cap": max(2, (state.get("bullet_cap") or DEFAULT_CAP) - 1), "pages": pages,
                "feedback": f"The resume is {pages} pages; the limit is {limit}. Drop the least relevant "
                            f"bullets and shorten wording."}
    return {"pdf_path": str(pdf), "pages": pages, "repaired": repaired, "status": "compiled"}


# ═══════════════ 6. Human approval (propose-then-commit) ═══════════════
def build_diff(draft: dict, profile: dict) -> list[dict]:
    by_id = profile_bullets(profile)
    return [{"id": b["source_id"], "original": by_id[b["source_id"]]["text"], "rewritten": b["text"]}
            for b in draft.get("bullets", []) if b["source_id"] in by_id and by_id[b["source_id"]]["text"] != b["text"]]


@trace("approve")
def approve(state: dict) -> dict:
    # NOTE: interrupt() re-runs this node on resume, so nothing with side effects goes before it.
    if state.get("auto_approve") or os.getenv("AUTO_APPROVE") == "1":
        decision = {"action": "approve"}
    else:
        rep = state["report"]
        decision = interrupt({
            "pdf_path": state["pdf_path"], "tex_path": state["tex_path"], "pages": state.get("pages"),
            "company": state.get("company") or state["jd"].get("company"), "role": state["jd"].get("role"),
            "match_score": rep["match_score"], "missing_keywords": rep["missing_keywords"],
            "diff": build_diff(state["draft"], load_profile()),
        })
    action = (decision or {}).get("action", "reject")
    if action == "approve":
        return {"status": "approved"}
    if action == "revise":
        note = (decision.get("note") or "").strip()
        return {"status": "revise", "attempts": 0, "feedback": note, "user_notes": [*state.get("user_notes", []), note]}
    return {"status": "rejected"}


# ═══════════════ 7. Log ═══════════════
@trace("log")
def log_node(state: dict) -> dict:
    rep, jd = state["report"], state["jd"]
    version = log_to_xlsx({"company": state.get("company") or jd.get("company", ""), "role": jd.get("role", ""),
                           "jd_link": state.get("jd_link", ""), "keywords_matched": rep["keywords_matched"],
                           "match_score": rep["match_score"], "status": "Ready to apply"},
                          Path(state["tex_path"]), Path(state["pdf_path"]))
    return {"version": version, "status": "logged"}


def fail(state: dict) -> dict:
    if state.get("error"):
        return {"status": "failed"}
    rep = state.get("report", {})
    return {"status": "failed", "error": "Verification failed after retries:\n- "
            + "\n- ".join(rep.get("fabricated", []) + rep.get("violations", []))}
