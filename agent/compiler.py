"""LaTeX -> PDF. Backends: texapi.ovh REST API (default) or local tectonic/pdflatex."""

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("resume.compile")


def compile_pdf(tex: Path) -> tuple[bool, str]:
    """Compile .tex to a PDF next to it. Returns (ok, log)."""
    backend = os.getenv("LATEX_BACKEND", "texapi")
    log.info("compiling %s with backend=%s", tex.name, backend)
    if backend == "local":
        return _compile_local(tex)
    return _compile_texapi(tex)


def _base() -> str:
    return os.getenv("TEXAPI_BASE", "https://texapi.ovh").rstrip("/")


def _resolve(path: str) -> str:
    """resultPath may be a full URL, an /api/... path, or just a file key."""
    if path.startswith("http"):
        return path
    if path.startswith("/api") or "/files/" in path:
        return f"{_base()}/{path.lstrip('/')}"
    return f"{_base()}/api/latex/files/{path}"


def _request(method: str, url: str, **kw) -> httpx.Response:
    """HTTP call with backoff for the 20 req/min rate limit."""
    r = None
    for attempt in range(4):
        r = httpx.request(method, url, timeout=120, **kw)
        if r.status_code == 429:
            log.warning("texapi rate limit (HTTP 429), waiting %ds", 5 * (attempt + 1))
            time.sleep(5 * (attempt + 1))
            continue
        return r
    return r


def _compile_texapi(tex: Path) -> tuple[bool, str]:
    key = os.getenv("TEXAPI_KEY", "")
    if not key or "REPLACE_ME" in key:
        return False, "Set TEXAPI_KEY in .env"
    headers = {"X-API-KEY": key}
    try:
        t0 = time.perf_counter()
        r = _request(
            "POST", f"{_base()}/api/latex/compile", headers=headers, json={"content": tex.read_text(encoding="utf-8")}
        )
        log.debug("texapi compile call: HTTP %s in %.1fs", r.status_code, time.perf_counter() - t0)
        if r.content.startswith(b"%PDF"):  # server returned the PDF directly
            tex.with_suffix(".pdf").write_bytes(r.content)
            return True, ""
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}\n{r.text[-2000:]}"
        try:
            data = r.json()
        except ValueError:
            return False, f"Unexpected response:\n{r.text[-2000:]}"
        if data.get("status") != "success":  # compile errors arrive as HTTP 200
            errs = data.get("errors") or []
            log.warning("texapi reported a LaTeX error (%d message(s))", len(errs))
            return False, ("\n".join(errs) or r.text)[-3000:]
        path = data.get("resultPath")
        if not path:
            return False, f"Success but no resultPath: {r.text[-1000:]}"
        log.info("texapi compiled the document, downloading the PDF (kept for only 10 minutes)")
        d = _request("GET", _resolve(path), headers=headers)  # PDFs expire after 10 minutes
        if d.status_code == 200 and d.content.startswith(b"%PDF"):
            tex.with_suffix(".pdf").write_bytes(d.content)
            log.debug("PDF saved: %d bytes", len(d.content))
            return True, ""
        return False, f"Download failed (HTTP {d.status_code}) from {_resolve(path)}"
    except httpx.HTTPError as e:
        return False, f"texapi request failed: {e}"


def _compile_local(tex: Path) -> tuple[bool, str]:
    if shutil.which("tectonic"):
        cmd = ["tectonic", str(tex)]
    elif shutil.which("pdflatex"):
        cmd = ["pdflatex", "-interaction=nonstopmode", f"-output-directory={tex.parent}", str(tex)]
    else:
        return False, "No local LaTeX found. Use LATEX_BACKEND=texapi."
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    for ext in (".aux", ".log", ".out"):  # tidy auxiliary files
        tex.with_suffix(ext).unlink(missing_ok=True)
    return tex.with_suffix(".pdf").exists(), r.stdout + r.stderr
