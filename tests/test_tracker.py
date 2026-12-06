from openpyxl import load_workbook

from agent.tools import log_to_xlsx


def test_three_runs_make_three_versions(tmp_path):
    tex, pdf = tmp_path / "r.tex", tmp_path / "r.pdf"
    tex.write_text(r"\documentclass{article}")
    pdf.write_bytes(b"%PDF")
    path = tmp_path / "t.xlsx"
    versions = [log_to_xlsx({"company": f"C{i}", "role": "Eng", "keywords_matched": ["Python"], "match_score": 80},
                            tex, pdf, path) for i in range(3)]
    assert versions == [1, 2, 3]
    wb = load_workbook(path)
    assert wb["Applications"].max_row == 4 and wb["Resume Versions"].max_row == 4
    assert wb["Applications"].cell(2, 8).hyperlink is not None
    assert not (tmp_path / "t.xlsx.tmp").exists()


def test_long_tex_is_truncated(tmp_path):
    tex, pdf = tmp_path / "r.tex", tmp_path / "r.pdf"
    tex.write_text("x" * 40000)
    pdf.write_bytes(b"%PDF")
    path = tmp_path / "t.xlsx"
    log_to_xlsx({"company": "C"}, tex, pdf, path)
    assert len(load_workbook(path)["Resume Versions"].cell(2, 3).value) <= 32767
