"""Локальный FastAPI-сервис для обработки FT-ICR MS.

Запуск:
    humspectra-ms web --root C:\\Users\\Kirill\\Desktop\\Lab --port 8765
"""
from __future__ import annotations

import io
import json
import os
import threading
import traceback
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from ..run import PipelineParams, _default_registry, run_batch

_HERE = Path(__file__).resolve().parent
_TEMPLATES = Jinja2Templates(directory=str(_HERE / "templates"))


class ScanRequest(BaseModel):
    path: str


class JobRequest(BaseModel):
    inputs: List[str] = Field(min_length=1)
    blank: Optional[str] = None
    recipe: str = "classic_2026"
    groups: Optional[Dict[str, str]] = None
    params: Optional[Dict[str, Any]] = None
    out_dir: Optional[str] = None


@dataclass
class Job:
    job_id: str
    inputs: List[str]
    blank: Optional[str]
    recipe: str
    groups: Optional[Dict[str, str]]
    out_dir: str
    params: Dict[str, Any]
    status: str = "queued"       # queued | running | done | error | cancelled
    progress: int = 0
    message: str = ""
    error: Optional[str] = None
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    finished: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"job_id": self.job_id, "inputs": self.inputs, "blank": self.blank,
                "recipe": self.recipe, "groups": self.groups, "out_dir": self.out_dir,
                "params": self.params, "status": self.status, "progress": self.progress,
                "message": self.message, "error": self.error, "created": self.created,
                "finished": self.finished, "summary": self.summary}


def _roots(values: Optional[List[str]]) -> List[Path]:
    env = os.environ.get("HUMSPECTRA_WEB_ROOTS", "")
    vals = list(values or []) + [x for x in env.split(os.pathsep) if x]
    if not vals:
        vals = [str(Path.cwd())]
    out = []
    for v in vals:
        p = Path(v).expanduser().resolve()
        if p.exists():
            out.append(p)
    return out


def _safe(path: str, roots: List[Path], must_exist: bool = True) -> Path:
    p = Path(path).expanduser().resolve()
    if not any(p == r or p.is_relative_to(r) for r in roots):
        raise HTTPException(403, f"path outside allowed roots: {p}")
    if must_exist and not p.exists():
        raise HTTPException(404, f"not found: {p}")
    return p


def _pick_params(raw: Optional[Dict[str, Any]]) -> PipelineParams:
    if not raw:
        return PipelineParams()
    allowed = set(PipelineParams.__dataclass_fields__)
    unknown = set(raw) - allowed
    if unknown:
        raise HTTPException(422, f"unknown params: {sorted(unknown)}")
    try:
        return PipelineParams(**raw)
    except (TypeError, ValueError) as e:
        raise HTTPException(422, f"bad params: {e}")


def _run_job(job: Job, roots: List[Path], work: Path) -> None:
    job.status = "running"
    job.progress = 5
    job.message = "подготовка"
    try:
        params = _pick_params(job.params)
        job.progress = 10
        job.message = "обработка спектров"
        res = run_batch(job.inputs, job.out_dir, params=params, blank=job.blank,
                        groups=job.groups, recipe=job.recipe, jobs=1, provenance=True)
        qc = res.get("qc")
        job.progress = 95
        job.message = "сводка"
        job.summary = {
            "n_spectra": int(len(qc)) if qc is not None else 0,
            "quality": (qc["quality"].value_counts().to_dict()
                        if qc is not None and "quality" in qc else {}),
            "out_dir": job.out_dir,
        }
        job.status = "done"
        job.progress = 100
        job.message = "готово"
    except Exception as e:
        job.status = "error"
        job.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}"
        job.message = "ошибка"
    finally:
        job.finished = datetime.now().isoformat(timespec="seconds")
        (Path(job.out_dir) / "job.json").write_text(
            json.dumps(job.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")


def create_app(allowed_roots: Optional[List[str]] = None,
               work_dir: Optional[str] = None) -> FastAPI:
    roots = _roots(allowed_roots)
    work = Path(work_dir).expanduser().resolve() if work_dir else Path.cwd() / "web_runs"
    work.mkdir(parents=True, exist_ok=True)
    jobs: Dict[str, Job] = {}
    lock = threading.Lock()

    app = FastAPI(title="HumSpectra FT-ICR MS", version="0.1")
    app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return _TEMPLATES.TemplateResponse(request, "index.html")

    @app.get("/api/algorithms")
    def algorithms():
        return _default_registry().describe()

    @app.get("/api/recipes")
    def recipes():
        return [{"id": "classic_2026", "name": "classic_2026 (hough_lowess)"},
                {"id": "recommended_2026", "name": "recommended_2026 (composite + sigma)"}]

    @app.get("/api/config")
    def config():
        return {"roots": [str(r) for r in roots], "work_dir": str(work)}

    @app.post("/api/scan")
    def scan(req: ScanRequest):
        from ..convert import find_inputs
        p = _safe(req.path, roots)
        if p.is_file() or (p.is_dir() and p.suffix.lower() == ".d"):
            inputs = [p]
        else:
            inputs = [Path(x) for x in find_inputs(p)]
        out = []
        for x in inputs:
            if x.suffix.lower() == ".d" or x.is_dir():
                size = sum(f.stat().st_size for f in x.rglob("*") if f.is_file())
            else:
                size = x.stat().st_size if x.exists() else 0
            out.append({"name": x.stem if x.suffix else x.name, "path": str(x),
                        "kind": "directory" if x.is_dir() else "file", "size": size,
                        "blank": any(k in x.name.lower() for k in ("meoh", "blank"))})
        return {"path": str(p), "inputs": out}

    @app.post("/api/jobs")
    def create_job(req: JobRequest):
        if req.recipe not in ("classic_2026", "recommended_2026"):
            raise HTTPException(422, "unknown recipe")
        inputs = [str(_safe(x, roots)) for x in req.inputs]
        blank = str(_safe(req.blank, roots)) if req.blank else None
        params = _pick_params(req.params)
        job_id = uuid.uuid4().hex[:12]
        out_dir = (_safe(req.out_dir, roots, must_exist=False) if req.out_dir
                   else work / job_id / "out")
        out_dir.mkdir(parents=True, exist_ok=True)
        job = Job(job_id=job_id, inputs=inputs, blank=blank, recipe=req.recipe,
                  groups=req.groups, out_dir=str(out_dir),
                  params={k: v for k, v in (req.params or {}).items()})
        with lock:
            jobs[job_id] = job
        threading.Thread(target=_run_job, args=(job, roots, work), daemon=True).start()
        return job.to_dict()

    @app.get("/api/jobs")
    def list_jobs():
        with lock:
            return [j.to_dict() for j in sorted(jobs.values(), key=lambda x: x.created,
                                                reverse=True)]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job.to_dict()

    @app.get("/api/jobs/{job_id}/results")
    def results(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        out = Path(job.out_dir)

        def _read(name):
            p = out / name
            if not p.exists():
                return []
            df = pd.read_csv(p)
            return df.where(pd.notna(df), None).to_dict("records")

        return {"job": job.to_dict(), "qc": _read("summary_qc.csv"),
                "descriptors": _read("summary_descriptors.csv"),
                "statistics": _read("statistics.csv")}

    @app.get("/api/jobs/{job_id}/download")
    def download(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        out = Path(job.out_dir)
        if not out.exists():
            raise HTTPException(404, "output not found")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in out.rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(out))
        buf.seek(0)
        return FileResponse(io.BytesIO(buf.read()), media_type="application/zip",
                            filename=f"humspectra_{job_id}.zip")

    return app
