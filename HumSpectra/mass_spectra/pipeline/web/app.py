"""Локальный FastAPI-сервис для обработки FT-ICR MS.

Запуск:
    humspectra-ms web --root C:\\Users\\Kirill\\Desktop\\Lab --port 8765
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import threading
import traceback
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from .. import settings
from ..convert import RAW_SUFFIXES, find_inputs
from ..core.config import ConfigError, RunConfig, StepConfig, resolve_config
from ..core.registry import RegistryError
from ..nomspectra.run import run_nom_batch
from ..recipes import (
    CLASSIC_NOMCAL_2026, CLASSIC_TMDS_2026, CLASSIC_TMDS_AUTO_2026, NOMSPECTRA_2026,
    NOMSPECTRA_RECAL_2026, NOMSPECTRA_TMDS_2026, PEAKS_TABLE_2026, PEAKS_TABLE_NOM_2026,
    PEAKS_TABLE_NOMCAL_2026, PEAKS_TABLE_TMDS_2026, PEAKS_TABLE_TMDS_AUTO_2026,
)
from ..run import (
    PipelineParams, _config_from_params, _default_registry, run_batch, run_table_batch,
)
from ..tables import TABLE_SUFFIXES, is_table
from ..tools import MsconvertNotFound, describe_msconvert, resolve_msconvert

_HERE = Path(__file__).resolve().parent
_TEMPLATES = Jinja2Templates(directory=str(_HERE / "templates"))

_BROWSE_SKIP = {"__pycache__", "System Volume Information", "$RECYCLE.BIN"}

#: Семейства рецептов: classic — mzML/.d; table — готовые пики; nom — NOMspectra.
_CLASSIC_RECIPES = ("classic_2026", "recommended_2026")
_TABLE_RECIPES = ("peaks_table_2026", "peaks_table_nom_2026")
_NOM_RECIPES = ("nomspectra_2026", "nomspectra_tmds_2026", "nomspectra_recal_2026")
_RECIPE_KIND = {
    **{name: "classic" for name in _CLASSIC_RECIPES},
    **{name: "table" for name in _TABLE_RECIPES},
    **{name: "nom" for name in _NOM_RECIPES},
    "classic_nomcal_2026": "classic",
    "peaks_table_nomcal_2026": "table",
    "classic_tmds_2026": "classic",
    "classic_tmds_auto_2026": "classic",
    "peaks_table_tmds_2026": "table",
    "peaks_table_tmds_auto_2026": "table",
}
_RECIPE_CONFIG = {
    "peaks_table_2026": PEAKS_TABLE_2026,
    "peaks_table_nom_2026": PEAKS_TABLE_NOM_2026,
    "peaks_table_nomcal_2026": PEAKS_TABLE_NOMCAL_2026,
    "classic_nomcal_2026": CLASSIC_NOMCAL_2026,
    "classic_tmds_2026": CLASSIC_TMDS_2026,
    "classic_tmds_auto_2026": CLASSIC_TMDS_AUTO_2026,
    "peaks_table_tmds_2026": PEAKS_TABLE_TMDS_2026,
    "peaks_table_tmds_auto_2026": PEAKS_TABLE_TMDS_AUTO_2026,
    "nomspectra_2026": NOMSPECTRA_2026,
    "nomspectra_tmds_2026": NOMSPECTRA_TMDS_2026,
    "nomspectra_recal_2026": NOMSPECTRA_RECAL_2026,
}
_RECIPE_CATALOG = (
    {"id": "classic_2026", "name": "classic_2026 — mzML/.d, hough_lowess",
     "kind": "classic", "input": "mzML/.d"},
    {"id": "recommended_2026", "name": "recommended_2026 — mzML/.d, composite + sigma(m)",
     "kind": "classic", "input": "mzML/.d"},
    {"id": "classic_nomcal_2026", "name": "classic_nomcal_2026 — mzML/.d + NOM-калибровка",
     "kind": "classic", "input": "mzML/.d"},
    {"id": "classic_tmds_2026", "name": "classic_tmds_2026 — mzML/.d + TMDS (nearest→tmds)",
     "kind": "classic", "input": "mzML/.d"},
    {"id": "classic_tmds_auto_2026", "name": "classic_tmds_auto_2026 — mzML/.d + TMDS одной стадией",
     "kind": "classic", "input": "mzML/.d"},
    {"id": "peaks_table_2026", "name": "peaks_table_2026 — таблица пиков (CSV/TXT/TSV/XLSX)",
     "kind": "table", "input": "table"},
    {"id": "peaks_table_nom_2026",
     "name": "peaks_table_nom_2026 — таблица пиков + NOM-дескрипторы",
     "kind": "table", "input": "table"},
    {"id": "peaks_table_nomcal_2026",
     "name": "peaks_table_nomcal_2026 — таблица пиков + NOM-калибровка",
     "kind": "table", "input": "table"},
    {"id": "peaks_table_tmds_2026",
     "name": "peaks_table_tmds_2026 — таблица + TMDS (nearest→tmds)",
     "kind": "table", "input": "table"},
    {"id": "peaks_table_tmds_auto_2026",
     "name": "peaks_table_tmds_auto_2026 — таблица + TMDS одной стадией",
     "kind": "table", "input": "table"},
    {"id": "nomspectra_2026", "name": "nomspectra_2026 — NOMspectra",
     "kind": "nom", "input": "table"},
    {"id": "nomspectra_tmds_2026", "name": "nomspectra_tmds_2026 — NOMspectra + TMDS",
     "kind": "nom", "input": "table"},
    {"id": "nomspectra_recal_2026", "name": "nomspectra_recal_2026 — NOMspectra + перекалибровка",
     "kind": "nom", "input": "table"},
)


def _recipe_kind(recipe: str) -> Optional[str]:
    return _RECIPE_KIND.get(recipe)


def _recipe_config(recipe: str, raw_params: Optional[Dict[str, Any]] = None):
    """Разрешить рецепт: classic/table — через PipelineParams, nom — как есть."""
    params = _pick_params(raw_params)
    if recipe in _CLASSIC_RECIPES or recipe in _TABLE_RECIPES:
        return _config_from_params(params, recipe=recipe)
    return resolve_config(_RECIPE_CONFIG[recipe], _default_registry())


def _is_table_input(path: str) -> bool:
    return is_table(path)


def _is_classic_input(path: str) -> bool:
    suffix = Path(path).suffix.lower()
    return suffix == ".mzml" or suffix in RAW_SUFFIXES


def _records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Записи таблицы, безопасные для JSON: без NaN/inf и numpy-скаляров."""
    rows: List[Dict[str, Any]] = []
    for row in df.to_dict("records"):
        clean: Dict[str, Any] = {}
        for key, value in row.items():
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                clean[key] = None
                continue
            if isinstance(value, np.generic):
                value = value.item()
                if isinstance(value, float) and not math.isfinite(value):
                    value = None
            elif pd.isna(value):
                value = None
            clean[key] = value
        rows.append(clean)
    return rows


def _read_csv_records(path: Path) -> List[Dict[str, Any]]:
    """Содержимое CSV как JSON-безопасные записи; нет файла — пустой список."""
    if not path.exists():
        return []
    return _records(pd.read_csv(path))


_ARCHIVE_SKIP_DIRS = {"mzml"}
_ARCHIVE_SKIP_SUFFIXES = {".mzml", ".mzxml", ".raw", ".wiff", ".baf"}


def _zip_job(out: Path) -> io.BytesIO:
    """ZIP с результатами: без mzML, .d, .raw и других сырых спектров."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in out.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(out)
            parents = [part.lower() for part in rel.parts[:-1]]
            if any(part in _ARCHIVE_SKIP_DIRS or part.endswith(".d") for part in parents):
                continue
            if rel.suffix.lower() in _ARCHIVE_SKIP_SUFFIXES:
                continue
            archive.write(path, rel.as_posix())
    buf.seek(0)
    return buf


class ScanRequest(BaseModel):
    path: str


class SettingsRequest(BaseModel):
    msconvert: Optional[str] = None


class PipelineStep(BaseModel):
    stage: str
    algorithm: str
    params: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class JobRequest(BaseModel):
    inputs: List[str] = Field(min_length=1)
    blank: Optional[str] = None
    recipe: str = "classic_2026"
    groups: Optional[Dict[str, str]] = None
    params: Optional[Dict[str, Any]] = None
    out_dir: Optional[str] = None
    msconvert: Optional[str] = None
    pipeline: Optional[List[PipelineStep]] = None


class PipelineRequest(BaseModel):
    recipe: str = "classic_2026"
    params: Optional[Dict[str, Any]] = None
    steps: Optional[List[PipelineStep]] = None


_STEP_TITLES = {
    ("convert", "msconvert_profile"): "Конвертация",
    ("read", "mzml_profile"): "Чтение mzML",
    ("noise", "local_robust"): "Шум",
    ("peaks", "local_max_parabola"): "Пики",
    ("library", "brutto_rules"): "Библиотека формул",
    ("calibrate", "hough_lowess"): "Калибровка",
    ("calibrate", "composite"): "Калибровка",
    ("calibrate", "mass_diff"): "Калибровка",
    ("calibrate", "auto"): "Калибровка",
    ("assign", "nearest"): "Приписывание формул",
    ("isotopes", "delta_mass"): "Изотопологи",
    ("cleanup", "contaminants"): "Загрязнители ESI(−)",
    ("cleanup", "polyether"): "Полиэфирные ряды",
    ("cleanup", "blank"): "Формулы бланка",
    ("cleanup", "filters"): "Фильтры H/C и O/C",
    ("calibrate", "reference_offset"): "Смещение к эталону",
    ("assign", "nearest"): "Приписывание (nearest)",
    ("assign", "tmds"): "TMDS-обогащение",
    ("assign", "tmds_auto"): "nearest + TMDS",
    ("calibrate", "nomspectra_error"): "Калибровка NOMspectra",
    ("descriptors", "formula_metrics"): "Дескрипторы",
    ("descriptors", "nomspectra_metrics"): "Дескрипторы + NOMspectra",
    ("load", "peak_table"): "Загрузка таблицы пиков",
    ("load", "nom_table"): "Загрузка NOMspectra",
    ("noise", "nom_noise_filter"): "Шум (NOM)",
    ("assign", "nom_assign"): "Приписывание (NOM)",
    ("cleanup", "nom_drop_unassigned"): "Только приписанные (NOM)",
    ("merge", "nom_merge_duplicates"): "Слияние дубликатов (NOM)",
    ("isotopes", "nom_filter_by_c13"): "¹³C-фильтр (NOM)",
    ("normalize", "nom_normalize"): "Нормировка (NOM)",
    ("elements", "nom_merge_isotopes"): "Слияние изотопов (NOM)",
    ("calc", "nom_calc_mass"): "Расчёт масс (NOM)",
    ("calc", "nom_calc_error"): "Ошибка ppm (NOM)",
    ("calibrate", "nom_error_table"): "Карта ошибок (NOM)",
    ("calibrate", "nom_recalibrate"): "Перекалибровка (NOM)",
    ("descriptors", "nom_calc_all"): "Все дескрипторы (NOM)",
    ("descriptors", "nom_mol_class"): "Классы (NOM)",
    ("metrics", "nom_mol_metrics"): "Средние метрики (NOM)",
    ("metrics", "nom_mol_density"): "Плотность классов (NOM)",
    ("metrics", "nom_vk_squares"): "Квадраты Ван-Кревелена (NOM)",
    ("metrics", "nom_dbe_vs_o"): "DBE vs O (NOM)",
    ("tmds", "nom_tmds_calc"): "TMDS: расчёт (NOM)",
    ("tmds", "nom_tmds_assign"): "TMDS: формулы разностей (NOM)",
    ("tmds", "nom_tmds_brutto"): "TMDS по брутто (NOM)",
    ("tmds", "nom_assign_by_tmds"): "Приписывание по TMDS (NOM)",
    ("compare", "nom_set_op"): "Операция над спектрами (NOM)",
    ("compare", "nom_similarity"): "Сходство спектров (NOM)",
    ("plot", "nom_figures"): "Рисунки (NOM)",
    ("export", "nom_table"): "Сохранение (NOM)",
}

_PIPELINE_REQUIRED_STAGES = {"convert", "read", "noise", "peaks", "library",
                             "calibrate", "assign", "isotopes", "descriptors"}
_PIPELINE_REQUIRED_CLEANUP = {"contaminants", "polyether", "blank", "filters"}


def _step_title(stage: str, algorithm: str) -> str:
    return _STEP_TITLES.get((stage, algorithm), f"{stage}.{algorithm}")


def _is_nom_algorithm(algorithm: str) -> bool:
    """Алгоритмы NOMspectra (``nom_*``) работают с таблицами пиков, не с mzML.

    Они зарегистрированы в общем реестре (``describe`` их показывает), но в
    конструктор mzML-пайплайна и в web-задание не попадают: для них есть
    ``run_nom_spectrum``/``run_nom_batch`` и рецепты ``nomspectra_*``.
    """
    return str(algorithm).startswith("nom_")


def _pipeline_options(card, kind: str = "classic"):
    """Альтернативы алгоритма для шага с учётом семейства рецепта."""
    registry = _default_registry()
    if kind == "nom":
        cards = [c for c in registry.list(card.stage) if _is_nom_algorithm(c.id)]
        if not cards:
            cards = [card]
    elif card.stage in ("calibrate", "descriptors"):
        # [NOM-EXT] в дескрипторах помимо formula_metrics доступен единый
        # nomspectra_metrics (AI_nom/CRAM_nom/Ke/KMD/class_nom/brutto)
        cards = [c for c in registry.list(card.stage)
                 if not _is_nom_algorithm(c.id) and c.id != "reference_offset"]
        if card.id not in {c.id for c in cards}:
            cards.insert(0, card)
    elif card.stage == "assign":
        # tmds — обогащение, его нельзя ставить вместо nearest;
        # в конструкторе доступны nearest и композит tmds_auto
        cards = [c for c in registry.list("assign") if c.id in ("nearest", "tmds_auto")]
        if card.id not in {c.id for c in cards}:
            cards.insert(0, card)
    else:
        cards = [card]
    return [{"id": c.id, "version": c.version, "description": c.description,
             "params_schema": c.params_schema()} for c in cards]


def _validated_pipeline(steps_in: List[PipelineStep],
                        kind: str = "classic") -> List[Dict[str, Any]]:
    """Проверить пользовательский pipeline своего семейства и вернуть полные шаги."""
    if not steps_in:
        raise ValueError("pipeline пуст")
    config_steps = []
    for item in steps_in:
        if not item.enabled:
            raise ValueError(f"pipeline: шаг {item.stage}.{item.algorithm} нельзя отключить")
        if item.stage == "calibrate" and item.algorithm == "reference_offset":
            raise ValueError("pipeline: reference_offset доступен только для бланка")
        if kind == "nom" and not _is_nom_algorithm(item.algorithm):
            raise ValueError(f"pipeline: для NOMspectra-рецепта шаг "
                             f"{item.stage}.{item.algorithm} должен быть nom_*-алгоритмом")
        if kind != "nom" and _is_nom_algorithm(item.algorithm):
            raise ValueError(f"pipeline: алгоритм {item.stage}.{item.algorithm} — NOMspectra; "
                             f"он доступен только в nomspectra_*-рецептах")
        config_steps.append(
            StepConfig(stage=item.stage, algorithm=item.algorithm,
                       params=item.params, enabled=item.enabled)
        )
    stages = {step.stage for step in config_steps}
    present = {(step.stage, step.algorithm) for step in config_steps}
    if kind == "classic":
        missing = _PIPELINE_REQUIRED_STAGES - stages
        if missing:
            raise ValueError(f"pipeline: нет обязательных стадий: {', '.join(sorted(missing))}")
        for algorithm in _PIPELINE_REQUIRED_CLEANUP:
            if ("cleanup", algorithm) not in present:
                raise ValueError(f"pipeline: нет обязательного шага cleanup.{algorithm}")
    elif kind == "table":
        if ("load", "peak_table") not in present:
            raise ValueError("pipeline: table-рецепт должен начинаться с load.peak_table")
        if stages & {"convert", "read", "noise", "peaks"}:
            raise ValueError("pipeline: для табличного входа стадии convert/read/noise/peaks "
                             "не нужны — они заменены load.peak_table")
        for stage in ("library", "assign", "descriptors"):
            if stage not in stages:
                raise ValueError(f"pipeline: нет обязательной стадии {stage}")
    elif kind == "nom":
        if ("load", "nom_table") not in present:
            raise ValueError("pipeline: NOMspectra-рецепт должен содержать load.nom_table")
        if ("assign", "nom_assign") not in present:
            raise ValueError("pipeline: NOMspectra-рецепт должен содержать assign.nom_assign")
    else:
        raise ValueError(f"pipeline: неизвестное семейство {kind!r}")
    resolved = resolve_config(RunConfig(recipe="custom", steps=tuple(config_steps)),
                              _default_registry())
    from ..stages.dependencies import DependencyError, check_pipeline
    try:
        check_pipeline(resolved, kind=kind)
    except DependencyError as exc:
        raise ValueError(str(exc)) from exc
    return [{"stage": step.stage, "algorithm": step.algorithm, "version": step.version,
             "params": step.params, "enabled": step.enabled} for step in resolved.steps]


def _pipeline_view(recipe: str, steps: List[Dict[str, Any]],
                   kind: str = "classic") -> Dict[str, Any]:
    registry = _default_registry()
    items = []
    for step in steps:
        card = registry.get(step["stage"], step["algorithm"], step.get("version"))
        items.append({
            "stage": step["stage"],
            "algorithm": step["algorithm"],
            "title": _step_title(step["stage"], step["algorithm"]),
            "description": card.description,
            "params": step["params"],
            "options": _pipeline_options(card, kind),
        })
    return {"recipe": recipe, "kind": kind, "steps": items}


@dataclass
class Job:
    job_id: str
    inputs: List[str]
    blank: Optional[str]
    recipe: str
    groups: Optional[Dict[str, str]]
    out_dir: str
    params: Dict[str, Any]
    pipeline: Optional[List[Dict[str, Any]]] = None
    msconvert: Optional[str] = None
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
                "params": self.params, "pipeline": self.pipeline, "msconvert": self.msconvert,
                "status": self.status, "progress": self.progress, "message": self.message,
                "error": self.error, "created": self.created, "finished": self.finished,
                "summary": self.summary}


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
        kind = _recipe_kind(job.recipe)
        if kind is None:
            raise ValueError(f"unknown recipe: {job.recipe}")
        params = _pick_params(job.params)
        steps = tuple(StepConfig(**item) for item in job.pipeline) if job.pipeline else None
        config = (resolve_config(RunConfig(recipe="custom", steps=steps), _default_registry())
                  if steps is not None else _recipe_config(job.recipe, job.params))
        job.progress = 10
        job.message = "обработка спектров"
        if kind == "classic":
            res = run_batch(job.inputs, job.out_dir, params=params, blank=job.blank,
                            groups=job.groups, recipe=job.recipe, jobs=1, provenance=True,
                            msconvert=job.msconvert, steps=steps)
        elif kind == "table":
            res = run_table_batch(job.inputs, job.out_dir, params=params, blank=job.blank,
                                  groups=job.groups, provenance=True, config=config)
        else:
            res = run_nom_batch(job.inputs, job.out_dir, config, _default_registry(),
                                provenance=True)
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


def _load_jobs(work: Path) -> Dict[str, Job]:
    """Восстановить завершённые запуски из web_runs/<id>/out/job.json после рестарта."""
    loaded: Dict[str, Job] = {}
    for path in sorted(work.glob("*/out/job.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            job_id = str(data["job_id"])
            if job_id in loaded:
                continue
            job = Job(
                job_id=job_id,
                inputs=list(data.get("inputs") or []),
                blank=data.get("blank"),
                recipe=data.get("recipe") or "classic_2026",
                groups=data.get("groups"),
                out_dir=str(data.get("out_dir") or path.parent),
                params=data.get("params") or {},
                pipeline=data.get("pipeline"),
                msconvert=data.get("msconvert"),
                status=data.get("status") or "done",
                progress=int(data.get("progress") or 0),
                message=data.get("message") or "",
                error=data.get("error"),
                created=data.get("created") or datetime.now().isoformat(timespec="seconds"),
                finished=data.get("finished"),
                summary=data.get("summary"),
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if job.status in ("queued", "running"):
            job.status = "error"
            job.message = "прервано"
            job.error = "сервер был перезапущен во время обработки"
        loaded[job_id] = job
    return loaded


def create_app(allowed_roots: Optional[List[str]] = None,
               work_dir: Optional[str] = None,
               msconvert: Optional[str] = None) -> FastAPI:
    roots = _roots(allowed_roots)
    work = Path(work_dir).expanduser().resolve() if work_dir else Path.cwd() / "web_runs"
    work.mkdir(parents=True, exist_ok=True)
    msconvert = (msconvert or "").strip() or None
    server_msconvert = str(resolve_msconvert(msconvert)) if msconvert else None
    jobs: Dict[str, Job] = _load_jobs(work)
    lock = threading.Lock()

    app = FastAPI(title="HumSpectra FT-ICR MS", version="0.1")
    app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")

    def _page(request: Request):
        # Одна оболочка на все адреса: разделы переключает клиентский роутер,
        # а полная перезагрузка любого адреса отдаёт тот же интерфейс.
        return _TEMPLATES.TemplateResponse(request, "index.html")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return _page(request)

    @app.get("/process", response_class=HTMLResponse)
    def process_page(request: Request):
        return _page(request)

    @app.get("/pipeline", response_class=HTMLResponse)
    def pipeline_page(request: Request):
        return _page(request)

    @app.get("/runs", response_class=HTMLResponse)
    def runs_page(request: Request):
        return _page(request)

    @app.get("/runs/{job_id}", response_class=HTMLResponse)
    def run_page(request: Request, job_id: str):
        return _page(request)

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request):
        return _page(request)

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/api/algorithms")
    def algorithms():
        return _default_registry().describe()

    @app.get("/api/recipes")
    def recipes():
        return list(_RECIPE_CATALOG)

    @app.get("/api/config")
    def config():
        return {"roots": [str(r) for r in roots], "work_dir": str(work),
                "msconvert": server_msconvert}

    @app.get("/api/settings")
    def get_settings():
        return {"settings_path": str(settings.settings_path()),
                "server_default": server_msconvert,
                "msconvert": {**describe_msconvert(), "saved": settings.get_msconvert()}}

    @app.put("/api/settings")
    def put_settings(req: SettingsRequest):
        value = (req.msconvert or "").strip()
        try:
            if value:
                path = resolve_msconvert(value)
                settings.set_msconvert(str(path))
            else:
                settings.set_msconvert(None)
        except MsconvertNotFound as exc:
            raise HTTPException(422, str(exc))
        except OSError as exc:
            raise HTTPException(500, f"не удалось сохранить настройки: {exc}")
        return get_settings()

    @app.get("/api/browse")
    def browse(path: Optional[str] = None):
        """Подпапки внутри разрешённых корней — для окна выбора папки."""
        if not path:
            return {"path": None, "parent": None, "root": None,
                    "roots": [str(r) for r in roots], "dirs": []}
        p = _safe(path, roots)
        if p.is_file():
            p = p.parent
        if not p.is_dir():
            raise HTTPException(400, f"not a directory: {p}")
        root = next((r for r in roots if p == r or p.is_relative_to(r)), None)
        parent = p.parent if root is not None and p != root else None
        if parent is not None and not (parent == root or parent.is_relative_to(root)):
            parent = None
        dirs = []
        try:
            with os.scandir(p) as entries:
                for entry in entries:
                    try:
                        if entry.name.startswith(".") or entry.name in _BROWSE_SKIP:
                            continue
                        if entry.is_symlink() or not entry.is_dir():
                            continue
                    except OSError:
                        continue
                    dirs.append({"name": entry.name, "path": entry.path,
                                 "is_dot_d": entry.name.lower().endswith(".d")})
        except OSError as exc:
            raise HTTPException(403, f"cannot read {p}: {exc}")
        dirs.sort(key=lambda item: item["name"].casefold())
        return {"path": str(p), "parent": str(parent) if parent else None,
                "root": str(root) if root else None,
                "roots": [str(r) for r in roots], "dirs": dirs}

    @app.post("/api/pipeline")
    def pipeline(req: PipelineRequest):
        kind = _recipe_kind(req.recipe)
        if kind is None:
            raise HTTPException(422, "unknown recipe")
        if req.steps is not None:
            try:
                steps = _validated_pipeline(req.steps, kind)
            except (ConfigError, RegistryError, ValueError) as exc:
                raise HTTPException(422, str(exc))
            recipe = "custom"
        else:
            cfg = _recipe_config(req.recipe, req.params)
            steps = [{"stage": step.stage, "algorithm": step.algorithm,
                      "version": step.version, "params": step.params, "enabled": step.enabled}
                     for step in cfg.steps]
            recipe = req.recipe
        return _pipeline_view(recipe, steps, kind)

    @app.post("/api/scan")
    def scan(req: ScanRequest):
        p = _safe(req.path, roots)
        if p.is_file() or (p.is_dir() and p.suffix.lower() == ".d"):
            inputs = [p]
        else:
            inputs = [Path(x) for x in find_inputs(p, include_tables=True)]
        out = []
        for x in inputs:
            if x.suffix.lower() == ".d" or x.is_dir():
                size = sum(f.stat().st_size for f in x.rglob("*") if f.is_file())
            else:
                size = x.stat().st_size if x.exists() else 0
            table = is_table(x)
            kind = ("table" if table else
                    ("directory" if x.is_dir() else "file"))
            out.append({"name": x.stem if x.suffix else x.name, "path": str(x),
                        "kind": kind, "size": size, "is_table": table,
                        "format": x.suffix.lower().lstrip("."),
                        "blank": any(k in x.name.lower() for k in ("meoh", "blank"))})
        return {"path": str(p), "inputs": out}

    @app.post("/api/jobs")
    def create_job(req: JobRequest):
        kind = _recipe_kind(req.recipe)
        if kind is None:
            raise HTTPException(422, "unknown recipe")
        inputs = [str(_safe(x, roots)) for x in req.inputs]
        if kind == "classic":
            bad = [x for x in inputs if not _is_classic_input(x)]
            if bad:
                raise HTTPException(422, (
                    f"рецепт {req.recipe} принимает mzML/.d, а не {bad[0]}. "
                    f"Для CSV/TXT/TSV/XLSX/XLS выберите peaks_table_2026 "
                    f"или nomspectra_*."))
        else:
            bad = [x for x in inputs if not is_table(x)]
            if bad:
                raise HTTPException(422, (
                    f"рецепт {req.recipe} принимает таблицы "
                    f"{', '.join(TABLE_SUFFIXES)}, а не {bad[0]}. "
                    f"Для mzML/.d используйте classic_2026."))
        if req.blank and kind != "classic":
            raise HTTPException(422, "бланк поддерживается только classic-рецептами "
                                     "(mzML/.d); для таблиц используйте отдельный рецепт")
        if req.blank and req.recipe == "classic_nomcal_2026":
            raise HTTPException(422, "classic_nomcal_2026 не поддерживает бланк: "
                                     "NOM-калибровка не использует reference_offset")
        blank = str(_safe(req.blank, roots)) if req.blank else None
        if req.groups:
            # Группы — это regex по имени пробы: проверяем здесь, иначе ошибка
            # всплывёт уже после обработки, на этапе сводки.
            for name, pattern in req.groups.items():
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise HTTPException(422, f"группа {name}: некорректное регулярное "
                                             f"выражение {pattern!r}: {exc}")
        params = _pick_params(req.params)
        pipeline = None
        if req.pipeline is not None:
            try:
                pipeline = _validated_pipeline(req.pipeline, kind)
            except (ConfigError, RegistryError, ValueError) as exc:
                raise HTTPException(422, str(exc))
            for item in pipeline:
                etalon = (item.get("params") or {}).get("etalon")
                if etalon:
                    _safe(str(etalon), roots)  # путь эталона — только внутри разрешённых корней
        job_msconvert = server_msconvert
        value = (req.msconvert or "").strip()
        if value and kind == "classic":
            try:
                job_msconvert = str(resolve_msconvert(value))
            except MsconvertNotFound as exc:
                raise HTTPException(422, str(exc))
        elif kind != "classic":
            job_msconvert = None
        job_id = uuid.uuid4().hex[:12]
        out_dir = (_safe(req.out_dir, roots, must_exist=False) if req.out_dir
                   else work / job_id / "out")
        out_dir.mkdir(parents=True, exist_ok=True)
        job = Job(job_id=job_id, inputs=inputs, blank=blank, recipe=req.recipe,
                  groups=req.groups, out_dir=str(out_dir), msconvert=job_msconvert,
                  pipeline=pipeline, params={k: v for k, v in (req.params or {}).items()})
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

        return {"job": job.to_dict(), "qc": _read_csv_records(out / "summary_qc.csv"),
                "descriptors": _read_csv_records(out / "summary_descriptors.csv"),
                "statistics": _read_csv_records(out / "statistics.csv")}

    @app.get("/api/jobs/{job_id}/download")
    def download(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        out = Path(job.out_dir)
        if not out.exists():
            raise HTTPException(404, "output not found")
        return Response(
            content=_zip_job(out).getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="humspectra_{job_id}.zip"'},
        )

    return app
