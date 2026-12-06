# Resume Tailoring Agent

Give it your **master profile** and a **job description**. It picks your most relevant achievements, rewrites them in the JD's language **without inventing anything**, builds a one-page LaTeX resume, shows it to you for approval, and then logs the application and the resume version to `tracker.xlsx`.

## How it works (HLD)

```mermaid
flowchart TB
    IN[/"Inputs: profile.json + jd.txt"/] --> A1
    A1["1. Analyze JD<br/>LLM returns JSON"] --> A2["2. Retrieve top-k bullets<br/>local embeddings + keywords"]
    A2 --> A3["3. Draft<br/>LLM returns JSON"]
    A3 --> A4{"4. Verify<br/>rules + LLM critic"}
    A4 -- "fabrication found<br/>retry up to 3" --> A3
    A4 -- passes --> A5["5. Render LaTeX<br/>Jinja2 template"]
    A5 --> A6["6. Compile PDF<br/>texapi.ovh"]
    A6 -- "over 1 page" --> A3
    A6 -- "LaTeX error<br/>1 repair" --> A5
    A6 -- ok --> A7{"7. Human approval"}
    A7 -- revise --> A3
    A7 -- reject --> X(["Stop: nothing saved"])
    A7 -- approve --> A8["8. Log to tracker.xlsx<br/>Applications + Resume Versions"]

    classDef llm stroke:#7c3aed,stroke-width:3px
    class A1,A3,A4 llm
```

Purple-outlined steps (1, 3, 4) call the LLM through OpenRouter. Retrieval uses local embeddings, and every run is checkpointed in SQLite.

**Design rules**

- The LLM returns **JSON, never LaTeX**. A template builds the LaTeX, so compile errors are rare.
- Every drafted bullet carries a `source_id`. The verifier rejects invented numbers, skills, and JD keywords that are not in your profile.
- **Nothing is written to the tracker until you approve.**
- Embeddings run locally. Only the JD and the few retrieved bullets go to the LLM.
- The whole run is checkpointed (SQLite), so a crash resumes where it stopped.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/vishalkirtaniya/resume-agent.git
cd resume-agent
```

Edit `.env`:

| Variable                                                                             | Purpose                                                        |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| `OPENROUTER_API_KEY`                                                                 | LLM access (use the paid slug, not `:free`, for personal data) |
| `MODEL`                                                                              | default `nvidia/nemotron-3-super-120b-a12b`                    |
| `TEXAPI_KEY`                                                                         | key from texapi.ovh (LaTeX to PDF)                             |
| `LATEX_BACKEND`                                                                      | `texapi` (default) or `local` (tectonic/pdflatex)              |
| `MAX_DRAFT_ATTEMPTS`, `MAX_LLM_CALLS`, `PAGE_LIMIT`, `RETRIEVE_K`, `SKIP_LLM_CRITIC` | guards and tuning                                              |
| `LANGFUSE_*`                                                                         | optional tracing, leave blank to disable                       |

## Your profile

Put your real data in **`profile/profile.json`** (this is the only file the program reads; it is git-ignored).
`profile.example.json` is just a template, so do not edit it.

Rules for good results: one achievement per bullet, a **unique `id`** per bullet, real numbers where you have them, and optional `tags`.

```json
{
  "id": "exp1-b1",
  "text": "Built FastAPI services handling 2,000 requests per minute.",
  "tags": ["python", "api"]
}
```

## Usage

```bash
uv run python scripts/smoke.py          # LLM key works?
uv run python scripts/test_compile.py   # PDF backend works?
uv run python main.py demo              # render your profile with no AI

# paste the job description into jd.txt, then:
uv run python main.py run --jd jd.txt --company "Acme" --link "https://job-url"
```

At the approval prompt you see the PDF path, match score, missing must-haves, and a diff of every rewritten bullet:

- `a` approve: logs a row and saves the version
- `r` revise: give an instruction, and it redrafts
- `x` reject: stops with nothing saved

Resume an interrupted run: `uv run python main.py resume --thread <thread-id>` (the id is printed at start).

## Output

- `outputs/<company>_<timestamp>/resume.tex` and `resume.pdf`
- `tracker.xlsx`
  - **Applications:** date, company, role, JD link, keywords matched, match score, version, PDF link, status dropdown, notes
  - **Resume Versions:** version, company, full LaTeX source, PDF path

## Project layout

```
agent/  schemas.py  llm.py  compiler.py  tools.py  nodes.py  graph.py  tracing.py
templates/resume.tex.j2     profile/profile.json     tests/     scripts/
main.py (CLI)               tracker.xlsx             .env
```

## Tests

```bash
uv run pytest -q    # 25 offline tests: escaping, verifier, tracker, render, LLM retry, full graph
uv run ruff check .
```

## Troubleshooting

| Symptom                                    | Cause and fix                                                                                        |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| Resume shows "Your Name" or "Company A"    | You edited `profile.example.json`. Edit `profile/profile.json` instead.                              |
| `ModuleNotFoundError: agent` from a script | Run from the project root; the scripts add the root to the path.                                     |
| texapi `HTTP 401 Invalid API key`          | Re-create the key, check `.env` for quotes, spaces, duplicates, or a stale `export TEXAPI_KEY`.      |
| `Verification failed after retries`        | The verifier caught a claim not in your profile. Read the listed reasons and fix the bullet or tags. |
| Resume over one page                       | It auto-tightens up to twice, then flags a warning. Shorten bullets in the profile.                  |
| Junk row in the tracker                    | Delete `tracker.xlsx`; it is recreated on the next approval.                                         |

## Privacy

A hosted LaTeX API receives your resume text. Use the sample profile while testing any new service, keep `.env` and `profile.json` out of git, and never commit `tracker.xlsx` or `outputs/`.

## Status

Implemented: profile, JD analysis, hybrid retrieval, draft, verifier, render, compile with repair, approval, tracker, checkpoints, tracing, offline tests.
Next: eval harness over 10 real JDs (schema-valid rate, fabrication rate, cost), model comparison, demo GIF, `v1.0.0` tag.
# resume-agent
