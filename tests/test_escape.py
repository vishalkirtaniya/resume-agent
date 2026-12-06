from agent.tools import latex_escape, slug


def test_escapes_specials():
    out = latex_escape("R&D 50% #1 a_b $5 {x} ~ ^")
    assert out == r"R\&D 50\% \#1 a\_b \$5 \{x\} \textasciitilde{} \textasciicircum{}"


def test_backslash_not_double_escaped():
    assert latex_escape("a\\b") == r"a\textbackslash{}b"


def test_slug():
    assert slug("Acme Corp, Inc.") == "acme-corp-inc"
    assert slug("") == "company"
