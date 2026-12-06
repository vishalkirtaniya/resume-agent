"""LaTeX -> PDF. Backends: texapi.ovh REST API (default) or local tectonic/pdflatex."""
import os
import shutil
import subprocess
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()


def compile_pdf(tex: Path) -> tuple[bool, str]:
    """Compile .tex to a PDF next to it. Returns (ok, log)."""
    if os.getenv("LATEX_BACKEND", "texapi") == "local":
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
        r = _request("POST", f"{_base()}/api/latex/compile", headers=headers,
                     json={"content": tex.read_text(encoding="utf-8")})
        if r.content.startswith(b"%PDF"):                      # server returned the PDF directly
            tex.with_suffix(".pdf").write_bytes(r.content)
            return True, ""
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}\n{r.text[-2000:]}"
        try:
            data = r.json()
        except ValueError:
            return False, f"Unexpected response:\n{r.text[-2000:]}"
        if data.get("status") != "success":                    # compile errors arrive as HTTP 200
            return False, ("\n".join(data.get("errors") or []) or r.text)[-3000:]
        path = data.get("resultPath")
        if not path:
            return False, f"Success but no resultPath: {r.text[-1000:]}"
        d = _request("GET", _resolve(path), headers=headers)   # PDFs expire after 10 minutes
        if d.status_code == 200 and d.content.startswith(b"%PDF"):
            tex.with_suffix(".pdf").write_bytes(d.content)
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
    for ext in (".aux", ".log", ".out"):                   # tidy auxiliary files
        tex.with_suffix(ext).unlink(missing_ok=True)
    return tex.with_suffix(".pdf").exists(), r.stdout + r.stderr
