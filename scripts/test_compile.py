"""Checks the LaTeX backend (texapi or local) can produce a PDF."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.compiler import compile_pdf

tex = Path(tempfile.mkdtemp()) / "hello.tex"
tex.write_text(r"\documentclass{article}\begin{document}Hello PDF!\end{document}")
ok, log = compile_pdf(tex)
print("OK:" if ok else "FAILED:", tex.with_suffix(".pdf") if ok else log)
