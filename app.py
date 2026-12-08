from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from agent_backend import TwoAgentRunner
from pdf_pipeline import process_pdf

BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / "data" / "uploads"
RENDER_DIR = BASE / "data" / "rendered"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RENDER_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Two-Agent Syllabus Lens")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")
DOCUMENTS = {}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF syllabus.")
    safe_name = Path(file.filename).name
    local_path = UPLOAD_DIR / safe_name
    with local_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        processed = process_pdf(local_path, RENDER_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {exc}")

    try:
        runner = TwoAgentRunner()
        reactions = runner.run_document(processed.sections)
        mode = "mock" if runner.mock else "live"
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent backend failed: {exc}")

    coverage = dict(processed.coverage)
    coverage["agent_reactions"] = len(reactions) * 2

    payload = {
        "document_id": processed.document_id,
        "filename": processed.filename,
        "page_sizes": processed.page_sizes,
        "page_count": len(processed.rendered_pages),
        "sections": reactions,
        # Compatibility alias for older frontend experiments.
        "topics": reactions,
        "coverage": coverage,
        "agent_mode": mode,
    }
    DOCUMENTS[processed.document_id] = payload
    return JSONResponse(payload)


@app.get("/api/document/{document_id}")
def get_document(document_id: str):
    if document_id not in DOCUMENTS:
        raise HTTPException(status_code=404, detail="Document not found in this prototype session.")
    return DOCUMENTS[document_id]


@app.get("/rendered/{document_id}/{page_number}.png")
def rendered_page(document_id: str, page_number: int):
    path = RENDER_DIR / document_id / f"page_{page_number}.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Rendered page not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/experiments", response_class=HTMLResponse)
def experiment_page(request: Request):
    return templates.TemplateResponse(request, "experiments.html")


@app.get("/api/experiments/office-hours/config")
def experiment_config():
    from barrier_experiments.runner import CONFIG_PATH
    import json
    return JSONResponse(json.loads(CONFIG_PATH.read_text()))


@app.post("/api/experiments/office-hours/run")
def run_office_hours(trials: int = 1, mock: bool = False):
    from barrier_experiments.runner import run_experiment
    try:
        return JSONResponse(run_experiment(trials=trials, mock=mock))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Barrier experiment failed: {exc}")


@app.get("/experiments/authentic",response_class=HTMLResponse)
def authentic_page(request: Request):
    return templates.TemplateResponse(request,"authentic_experiments.html")

@app.get("/api/experiments/authentic/config")
def authentic_config(include_absent: bool = False):
    from barrier_experiments.authentic_runner import load_config
    return JSONResponse(load_config(include_absent))

@app.post("/api/experiments/authentic/run")
def authentic_run(trials: int = 1, mock: bool = False, include_absent: bool = False, base_seed: int = 42):
    from barrier_experiments.authentic_runner import run_experiment
    try:
        return JSONResponse(run_experiment(trials=trials,mock=mock,include_absent=include_absent,base_seed=base_seed))
    except Exception as exc:
        raise HTTPException(status_code=500,detail=f"Authentic experiment failed: {exc}")


@app.get("/experiments/refined", response_class=HTMLResponse)
def refined_page(request: Request):
    return templates.TemplateResponse(request,"refined_experiments.html")

@app.get("/api/experiments/refined/config")
def refined_config(study: str = "authentic", include_absent: bool = False):
    from barrier_experiments.refined_runner import config_for
    try:return JSONResponse(config_for(study,include_absent))
    except ValueError as exc:raise HTTPException(status_code=400,detail=str(exc))

@app.post("/api/experiments/refined/run")
def refined_run(study: str = "authentic",trials: int = 1,mock: bool = False,include_absent: bool = False,base_seed: int = 42):
    from barrier_experiments.refined_runner import run_experiment
    try:return JSONResponse(run_experiment(study,trials,mock,include_absent,base_seed))
    except ValueError as exc:raise HTTPException(status_code=400,detail=str(exc))
    except Exception as exc:raise HTTPException(status_code=500,detail=f"Refined experiment failed: {exc}")


@app.get("/showcase", response_class=HTMLResponse)
def showcase_page(request: Request):
    return templates.TemplateResponse(request, "showcase.html")

@app.get("/api/showcase/summary")
def showcase_summary():
    import json
    return JSONResponse(json.loads((BASE / "showcase" / "summary.json").read_text()))
