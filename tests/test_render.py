from agent.tools import assemble_resume, load_profile, render_tex


def test_template_renders_and_escapes(tmp_path):
    p = load_profile()
    draft = {"summary": "R&D lead, 100% focus", "skills": p["skills"],
             "bullets": [{"source_id": "exp1-b1", "text": "Built C# & C++ tools for 50% faster builds."}]}
    tex = render_tex(assemble_resume(p, draft), tmp_path).read_text()
    assert r"R\&D lead, 100\% focus" in tex
    assert r"C\# \& C++ tools for 50\% faster builds." in tex
    assert "Company A" in tex and "Company B" not in tex       # only entries with chosen bullets appear
    assert r"\begin{document}" in tex and r"\end{document}" in tex
