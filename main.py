"""Resume tailoring agent CLI.

uv run python main.py demo                                  # render profile.json with NO AI
uv run python main.py run --jd jd.txt --company Acme --link https://...
uv run python main.py resume --thread run-20250101-120000   # continue a crashed/paused run
"""

import argparse
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langgraph.types import Command

from agent import llm
from agent import log as runlog
from agent.graph import build_graph, sqlite_checkpointer
from agent.tools import ROOT, assemble_resume, compile_pdf, load_profile, outputs_dir, render_tex


def cmd_demo(_args) -> int:
    p = load_profile()
    draft = {
        "summary": p.get("summary", ""),
        "skills": p["skills"],
        "bullets": [
            {"source_id": b["id"], "text": b["text"]}
            for sec in ("experience", "projects")
            for j in p.get(sec, [])
            for b in j["bullets"]
        ],
    }
    out = outputs_dir() / f"demo_{time.strftime('%Y%m%d_%H%M%S')}"
    tex = render_tex(assemble_resume(p, draft), out)
    ok, log = compile_pdf(tex)
    print(f"PDF: {tex.with_suffix('.pdf')}" if ok else f"Compile failed:\n{log[-1500:]}")
    return 0 if ok else 1


def ask_user(p: dict) -> dict:
    print("\n" + "=" * 70)
    print(f"PROPOSED RESUME  |  {p.get('company')} - {p.get('role')}")
    print(f"PDF: {p['pdf_path']}   (pages: {p.get('pages')})")
    print(f"Match score: {p['match_score']}%   Missing must-haves: {p['missing_keywords'] or 'none'}")
    print("-" * 70)
    for d in p["diff"]:
        print(f"[{d['id']}]\n  - {d['original']}\n  + {d['rewritten']}")
    print("=" * 70)
    while True:
        a = input("[a]pprove  [r]evise  [x] reject > ").strip().lower()
        if a in ("a", "approve"):
            return {"action": "approve"}
        if a in ("r", "revise"):
            return {"action": "revise", "note": input("What should change? > ")}
        if a in ("x", "reject"):
            return {"action": "reject"}


def drive(graph, config, first_input):
    """Run the graph, pausing at each human-approval interrupt until the run finishes."""
    graph.invoke(first_input, config)
    while True:
        snap = graph.get_state(config)
        pending = [i for t in snap.tasks for i in getattr(t, "interrupts", ())]
        if not pending:
            return snap.values
        graph.invoke(Command(resume=ask_user(pending[0].value)), config)


def finish(state: dict) -> int:
    st = state.get("status")
    u = llm.usage
    print(f"\nStatus: {st}   (LLM calls: {u['calls']}, tokens in/out: {u['prompt_tokens']}/{u['completion_tokens']})")
    if st == "logged":
        print(f"Logged as version {state['version']} in tracker.xlsx\nPDF: {state['pdf_path']}")
        return 0
    if st == "rejected":
        print(f"Rejected. Nothing was logged. Files kept in {state.get('out_dir')}")
        return 0
    print(state.get("error") or "Run did not finish.")
    return 1


def cmd_run(a) -> int:
    jd_text = sys.stdin.read() if a.jd == "-" else Path(a.jd).read_text(encoding="utf-8")
    thread = a.thread or f"run-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"Thread id: {thread}   (resume with: uv run python main.py resume --thread {thread})")
    p = load_profile()
    if p["basics"].get("name") == "Your Name" or p["basics"].get("email", "").endswith("@example.com"):
        raise SystemExit("profile/profile.json still contains the sample data. Fill in your real details first.")
    print(f"Profile: {p['basics']['name']}")
    print(f"Log file: {runlog.setup(thread, verbose=a.verbose)}")
    runlog.log.info(
        "run started: company=%s | JD %d characters | auto-approve=%s",
        a.company or "(from JD)",
        len(jd_text),
        a.auto_approve,
    )
    llm.reset_usage()
    graph = build_graph(sqlite_checkpointer(str(ROOT / ".checkpoints.sqlite")))
    init = {"jd_text": jd_text, "company": a.company or "", "jd_link": a.link or "", "auto_approve": a.auto_approve}
    return finish(drive(graph, {"configurable": {"thread_id": thread}}, init))


def cmd_resume(a) -> int:
    print(f"Log file: {runlog.setup(a.thread, verbose=a.verbose)}")
    runlog.log.info("resuming thread %s", a.thread)
    llm.reset_usage()
    graph = build_graph(sqlite_checkpointer(str(ROOT / ".checkpoints.sqlite")))
    return finish(drive(graph, {"configurable": {"thread_id": a.thread}}, None))


def main() -> int:
    ap = argparse.ArgumentParser(description="Resume tailoring agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="render profile.json with no AI").set_defaults(fn=cmd_demo)
    r = sub.add_parser("run", help="tailor a resume to a JD")
    r.add_argument("--jd", default="jd.txt", help="JD file, or - for stdin")
    r.add_argument("--company", default="")
    r.add_argument("--link", default="")
    r.add_argument("--thread", default="")
    r.add_argument("--auto-approve", action="store_true", help="skip the approval prompt (testing only)")
    r.add_argument("-v", "--verbose", action="store_true", help="show full detail (drafted bullets, LLM calls)")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("resume", help="continue a paused or crashed run")
    s.add_argument("--thread", required=True)
    s.add_argument("-v", "--verbose", action="store_true", help="show full detail")
    s.set_defaults(fn=cmd_resume)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
