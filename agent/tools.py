"""Deterministic helpers: profile loading, chunking, LaTeX rendering, page count, spreadsheet logging."""
import json
import os
import re
from datetime import date
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

from agent.compiler import compile_pdf  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parent.parent
STATUS_OPTIONS = "Ready to apply,Applied,Interview,Rejected,Offer"

_SPECIALS = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
             "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
             "→": r"$\rightarrow$", "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$"}


def latex_escape(s) -> str:
    return "".join(_SPECIALS.get(c, c) for c in str(s))


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "company").lower()).strip("-") or "company"


def cache_dir() -> Path:
    d = Path(os.getenv("CACHE_DIR") or ROOT / ".cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def tracker_path() -> Path:
    return Path(os.getenv("TRACKER_PATH") or ROOT / "tracker.xlsx")


def outputs_dir() -> Path:
    return Path(os.getenv("OUTPUT_DIR") or ROOT / "outputs")


# ───────── profile ─────────
def load_profile(path: str | Path | None = None) -> dict:
    p = Path(path or os.getenv("PROFILE_PATH") or ROOT / "profile" / "profile.json")
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Copy profile/profile.example.json and fill it in.")
    profile = json.loads(p.read_text(encoding="utf-8"))
    validate_profile(profile)
    return profile


def validate_profile(profile: dict) -> None:
    seen: set[str] = set()
    for sec in ("experience", "projects"):
        for item in profile.get(sec, []):
            for k in ("id", "bullets"):
                if k not in item:
                    raise ValueError(f"{sec} entry missing '{k}': {item}")
            for b in item["bullets"]:
                if "id" not in b or "text" not in b:
                    raise ValueError(f"bullet needs id and text: {b}")
                if b["id"] in seen:
                    raise ValueError(f"duplicate bullet id: {b['id']}")
                seen.add(b["id"])


def chunk_profile(profile: dict) -> list[dict]:
    """One atomic chunk per bullet, for embedding and retrieval."""
    chunks = []
    for section in ("experience", "projects"):
        for item in profile.get(section, []):
            title = item.get("company") or item.get("name") or item["id"]
            for b in item["bullets"]:
                chunks.append({"id": b["id"], "section": section, "parent_id": item["id"],
                               "parent": title, "text": b["text"], "tags": b.get("tags", [])})
    return chunks


def profile_bullets(profile: dict) -> dict[str, dict]:
    return {c["id"]: c for c in chunk_profile(profile)}


def profile_corpus(profile: dict) -> str:
    """All profile text, lowercased. Used to check that draft claims exist somewhere in the profile."""
    parts = [profile.get("summary", "")]
    for g, items in profile.get("skills", {}).items():
        parts += [g, *items]
    for sec in ("experience", "projects"):
        for item in profile.get(sec, []):
            parts += [item.get("company", ""), item.get("role", ""), item.get("name", "")]
            for b in item["bullets"]:
                parts += [b["text"], *b.get("tags", [])]
    for e in profile.get("education", []):
        parts += [e.get("school", ""), e.get("degree", "")]
    return " ".join(parts).lower()


def assemble_resume(profile: dict, draft: dict) -> dict:
    """Merge a validated draft with profile facts (company, dates, education) into template data."""
    by_id = profile_bullets(profile)
    chosen: dict[str, list[str]] = {}
    for b in draft.get("bullets", []):
        if b["source_id"] in by_id:
            chosen.setdefault(by_id[b["source_id"]]["parent_id"], []).append(b["text"])

    experience = [{**{k: v for k, v in j.items() if k != "bullets"}, "bullets": chosen[j["id"]]}
                  for j in profile.get("experience", []) if j["id"] in chosen]
    projects = [{**{k: v for k, v in p.items() if k != "bullets"}, "bullets": chosen[p["id"]]}
                for p in profile.get("projects", []) if p["id"] in chosen]
    return {"basics": profile["basics"], "summary": draft.get("summary", ""),
            "skills": draft.get("skills") or profile.get("skills", {}),
            "experience": experience, "projects": projects, "education": profile.get("education", [])}


# ───────── LaTeX ─────────
def render_tex(data: dict, out_dir: Path) -> Path:
    env = Environment(loader=FileSystemLoader(ROOT / "templates"),
                      variable_start_string="<<", variable_end_string=">>",
                      block_start_string="<%", block_end_string="%>",
                      comment_start_string="<#", comment_end_string="#>",
                      trim_blocks=True, lstrip_blocks=True)
    env.filters["tex"] = latex_escape
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex = out_dir / "resume.tex"
    tex.write_text(env.get_template("resume.tex.j2").render(**data), encoding="utf-8")
    return tex


def page_count(pdf: Path) -> int:
    from pypdf import PdfReader
    return len(PdfReader(str(pdf)).pages)


# ───────── spreadsheet ─────────
def log_to_xlsx(row: dict, tex_path: Path, pdf_path: Path, path: Path | None = None) -> int:
    """Append an application row + resume version. Atomic write. Returns the new version number."""
    path = Path(path or tracker_path())
    if path.exists():
        wb = load_workbook(path)
    else:
        wb = Workbook()
        a = wb.active
        a.title = "Applications"
        a.append(["Date", "Company", "Role", "JD link", "Keywords matched", "Match score",
                  "Version", "PDF link", "Status", "Notes"])
        wb.create_sheet("Resume Versions").append(["Version", "Company", "Full LaTeX source", "PDF path"])
        dv = DataValidation(type="list", formula1=f'"{STATUS_OPTIONS}"', allow_blank=True)
        a.add_data_validation(dv)
        dv.add("I2:I1000")
    apps, vers = wb["Applications"], wb["Resume Versions"]
    version = vers.max_row                       # header is row 1, so the first version is 1
    apps.append([str(date.today()), row.get("company", ""), row.get("role", ""), row.get("jd_link", ""),
                 ", ".join(row.get("keywords_matched", [])), row.get("match_score", ""), version, "Open PDF",
                 row.get("status", "Ready to apply"), row.get("notes", "")])
    apps.cell(apps.max_row, 8).hyperlink = Path(pdf_path).resolve().as_uri()
    tex = Path(tex_path).read_text(encoding="utf-8")
    vers.append([version, row.get("company", ""), tex[:32000], str(pdf_path)])   # Excel cell limit: 32,767
    tmp = path.with_name(path.name + ".tmp")
    wb.save(tmp)
    os.replace(tmp, path)
    return version
