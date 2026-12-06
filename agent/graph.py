"""LangGraph wiring: analyze -> retrieve -> draft -> verify -> render -> compile -> approve -> log.
Every node and routing decision is wrapped with step logging (agent/log.py)."""

import sqlite3

from langgraph.graph import END, START, StateGraph

from agent import nodes
from agent.log import logged, routed
from agent.schemas import State


def after_verify(s: dict) -> str:
    if s["report"]["ok"]:
        return "render"
    return "draft" if s.get("attempts", 0) < nodes._max_attempts() else "fail"


def after_compile(s: dict) -> str:
    return {"failed": "fail", "overflow": "draft"}.get(s.get("status"), "approve")


def after_approve(s: dict) -> str:
    return {"approved": "log", "revise": "draft"}.get(s.get("status"), END)


def build_graph(checkpointer=None):
    g = StateGraph(State)
    for name, fn in [
        ("analyze_jd", nodes.analyze_jd),
        ("retrieve", nodes.retrieve),
        ("draft", nodes.draft),
        ("verify", nodes.verify),
        ("render", nodes.render),
        ("compile", nodes.compile_node),
        ("approve", nodes.approve),
        ("log", nodes.log_node),
        ("fail", nodes.fail),
    ]:
        g.add_node(name, logged(name, fn))

    g.add_edge(START, "analyze_jd")
    g.add_edge("analyze_jd", "retrieve")
    g.add_edge("retrieve", "draft")
    g.add_edge("draft", "verify")
    g.add_conditional_edges("verify", routed("verify", after_verify), ["render", "draft", "fail"])
    g.add_edge("render", "compile")
    g.add_conditional_edges("compile", routed("compile", after_compile), ["fail", "draft", "approve"])
    g.add_conditional_edges("approve", routed("approve", after_approve), ["log", "draft", END])
    g.add_edge("log", END)
    g.add_edge("fail", END)
    return g.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: str = ".checkpoints.sqlite"):
    from langgraph.checkpoint.sqlite import SqliteSaver

    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))
