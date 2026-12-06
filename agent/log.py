"""Step-by-step run logging.

Console shows INFO (one block per step, add -v for DEBUG detail).
logs/<thread>.log always keeps everything (DEBUG).
`logged()` wraps a graph node; `routed()` wraps a routing function.
"""

import functools
import logging
import os
import sys
import time
from pathlib import Path

from agent import llm

log = logging.getLogger("resume")

STEPS = ["analyze_jd", "retrieve", "draft", "verify", "render", "compile", "approve", "log"]
INFO, DEBUG, ERROR = logging.INFO, logging.DEBUG, logging.ERROR


def setup(thread: str, verbose: bool = False, log_dir: Path | None = None) -> Path:
    """Console handler (INFO, or DEBUG with verbose) + a full DEBUG file at logs/<thread>.log."""
    log.handlers.clear()
    log.setLevel(logging.DEBUG)
    log.propagate = False
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(DEBUG if verbose else INFO)
    console.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
    log.addHandler(console)
    d = Path(log_dir or Path(__file__).resolve().parent.parent / "logs")
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{thread}.log"
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setLevel(DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s"))
    log.addHandler(fh)
    return path


def _short(s, n: int = 70) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _lst(xs, n: int = 8) -> str:
    xs = list(xs or [])
    if not xs:
        return "none"
    return ", ".join(map(str, xs[:n])) + (f" (+{len(xs) - n} more)" if len(xs) > n else "")


# ───────── per-step summaries: (state_in, update_out) -> [(level, text)] ─────────
def _d_analyze(i, o):
    j = o["jd"]
    return [
        (INFO, f"role: {j.get('role')} | company: {j.get('company') or '-'} | seniority: {j.get('seniority') or '-'}"),
        (INFO, f"must-have: {_lst(j.get('must_have_skills'))}"),
        (INFO, f"nice-to-have: {_lst(j.get('nice_to_have'))}"),
        (INFO, f"keywords: {_lst(j.get('keywords'), 12)}"),
    ]


def _d_retrieve(i, o):
    r = o["retrieved"]
    out = [(INFO, f"selected {len(r)} profile bullets (score = 70% semantic + 30% keyword):")]
    for c in r:
        out.append(
            (INFO, f"  {c['score']:.2f}  {c['id']:<10} {_short(c['text'], 60)}  hits={_lst(c.get('keywords_hit'), 4)}")
        )
    return out


def _d_draft(i, o):
    d = o["draft"]
    n_sk = sum(len(v) for v in d["skills"].values())
    out = [
        (
            INFO,
            f"attempt {o['attempts']}: {len(d['bullets'])} bullets, {n_sk} skills in {len(d['skills'])} groups, "
            f"summary {len(d['summary'])} chars (cap {i.get('bullet_cap')} bullets per employer)",
        )
    ]
    if i.get("feedback"):
        out.append((INFO, "feedback applied: " + _short(i["feedback"], 300)))
    if i.get("user_notes"):
        out.append((INFO, "reviewer notes: " + _short("; ".join(i["user_notes"]), 200)))
    out.append((DEBUG, "summary: " + d["summary"]))
    out += [(DEBUG, f"  [{b['source_id']}] {b['text']}") for b in d["bullets"]]
    return out


def _d_verify(i, o):
    r = o["report"]
    out = [(INFO, f"result: {'PASS' if r['ok'] else 'REJECTED'}")]
    out += [(INFO, f"  fabricated: {f}") for f in r["fabricated"]]
    out += [(INFO, f"  violation: {v}") for v in r["violations"]]
    out.append((INFO, f"match score: {r['match_score']}% | missing must-haves: {_lst(r['missing_keywords'])}"))
    out.append((INFO, f"keywords matched: {_lst(r['keywords_matched'], 12)}"))
    if o.get("feedback"):
        out.append((DEBUG, "feedback for next draft: " + o["feedback"]))
    return out


def _d_render(i, o):
    n = len(Path(o["tex_path"]).read_text(encoding="utf-8").splitlines())
    return [(INFO, f"wrote {o['tex_path']} ({n} lines)")]


def _d_compile(i, o):
    s = o.get("status")
    if s == "compiled":
        warn = ""
        if o.get("pages", 0) > int(os.getenv("PAGE_LIMIT", "1")):
            warn = "  WARNING: still over the page limit, shorten your bullets"
        fixed = " (after 1 LaTeX repair)" if o.get("repaired") else ""
        return [(INFO, f"PDF ok: {o['pdf_path']} - {o['pages']} page(s){fixed}{warn}")]
    if s == "overflow":
        return [
            (
                INFO,
                f"{o['pages']} pages is over the limit: tightening to {o['bullet_cap']} bullets per employer "
                f"and redrafting (overflow retry {o['overflow']}/2)",
            )
        ]
    return [(ERROR, "compile failed: " + _short(o.get("error", ""), 300))]


def _d_approve(i, o):
    s, auto = o.get("status"), " (auto-approve)" if i.get("auto_approve") else ""
    if s == "approved":
        return [(INFO, f"decision: APPROVED{auto}")]
    if s == "revise":
        return [(INFO, "decision: REVISE - " + _short(o.get("feedback", ""), 200))]
    return [(INFO, "decision: REJECTED - nothing will be saved")]


def _d_log(i, o):
    return [(INFO, f"saved as version {o['version']} in tracker.xlsx")]


def _d_fail(i, o):
    err = o.get("error") or i.get("error") or "unknown error"
    return [(ERROR, line) for line in err.splitlines()]


_DESCRIBE = {
    "analyze_jd": _d_analyze,
    "retrieve": _d_retrieve,
    "draft": _d_draft,
    "verify": _d_verify,
    "render": _d_render,
    "compile": _d_compile,
    "approve": _d_approve,
    "log": _d_log,
    "fail": _d_fail,
}


def logged(name: str, fn):
    """Wrap a graph node: log start, duration, LLM usage for the step, and a summary of what it produced."""
    label = f"[{STEPS.index(name) + 1}/{len(STEPS)}] {name}" if name in STEPS else f"[--] {name}"

    @functools.wraps(fn)
    def wrapper(state):
        log.info("%s  START", label)
        before = dict(llm.usage)
        t0 = time.perf_counter()
        try:
            out = fn(state)
        except BaseException as e:
            if type(e).__name__ in ("GraphInterrupt", "GraphBubbleUp"):  # the human-approval pause, not an error
                log.info("%s  PAUSED: waiting for your decision", label)
                raise
            log.error("%s  FAILED after %.1fs: %s: %s", label, time.perf_counter() - t0, type(e).__name__, e)
            raise
        dt = time.perf_counter() - t0
        log.info("%s  DONE in %.1fs", label, dt)
        calls = llm.usage["calls"] - before["calls"]
        tin = llm.usage["prompt_tokens"] - before["prompt_tokens"]
        tout = llm.usage["completion_tokens"] - before["completion_tokens"]
        log.info("    LLM calls: %d%s", calls, f" ({tin} in / {tout} out tokens)" if calls else " (no model call)")
        try:
            for level, text in _DESCRIBE.get(name, lambda i, o: [])(state, out):
                log.log(level, "    %s", text)
        except Exception as e:  # logging must never break the run
            log.debug("    (could not summarise step: %s)", e)
        return out

    return wrapper


def _reason(name: str, s: dict, nxt: str) -> str:
    if name == "verify":
        if s["report"]["ok"]:
            return "verification passed"
        if nxt == "fail":
            return "retry limit reached"
        return f"verification rejected, attempt {s.get('attempts', 0)} of {os.getenv('MAX_DRAFT_ATTEMPTS', '3')}"
    if name == "compile":
        return f"compile status: {s.get('status')}"
    if name == "approve":
        return f"decision: {s.get('status')}"
    return ""


def routed(name: str, fn):
    """Wrap a routing function so every decision is logged."""

    @functools.wraps(fn)
    def wrapper(state):
        nxt = fn(state)
        shown = "END" if nxt in ("__end__", None) else nxt
        log.info("    -> next: %s  (%s)", shown, _reason(name, state, nxt))
        return nxt

    return wrapper
