"""Optional Langfuse tracing. If keys are not set (or langfuse is missing), `trace` is a no-op."""
import os

from dotenv import load_dotenv

load_dotenv()

_observe = None
if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
    try:
        try:
            from langfuse import observe as _observe
        except ImportError:
            from langfuse.decorators import observe as _observe
    except Exception:
        _observe = None


def trace(name: str | None = None):
    def deco(fn):
        return _observe(name=name or fn.__name__)(fn) if _observe else fn
    return deco
