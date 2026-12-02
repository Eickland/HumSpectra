"""Запись провенанса: run/spectrum/step/artifact (этап 1.4)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..contracts import CONTRACTS_VERSION
from .hashing import hash_json


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class RunRecord:
    run_id: str
    recipe: str
    config: Dict[str, Any]
    config_hash: str
    project_id: Optional[str] = None
    experiment_id: Optional[str] = None
    package_version: Optional[str] = None
    git_commit: Optional[str] = None
    python: Optional[str] = None
    numpy: Optional[str] = None
    pandas: Optional[str] = None
    pyopenms: Optional[str] = None
    host: Optional[str] = None
    user: Optional[str] = None
    started_at: str = field(default_factory=utcnow)
    finished_at: Optional[str] = None
    status: str = "running"


@dataclass
class SpectrumRecord:
    spectrum_id: str
    run_id: str
    sample: str
    sample_id: Optional[str] = None
    source_path: Optional[str] = None
    source_format: Optional[str] = None
    source_sha256: Optional[str] = None
    converted_path: Optional[str] = None
    converted_sha256: Optional[str] = None
    polarity: Optional[str] = None
    ms_level: Optional[int] = None
    ns: Optional[int] = None
    tic: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ArtifactRecord:
    kind: str
    path: str
    sha256: str
    rows: Optional[int] = None
    schema_version: Optional[str] = CONTRACTS_VERSION


@dataclass
class StepRecord:
    run_id: str
    spectrum_id: Optional[str]
    stage: str
    algorithm: str
    algorithm_version: str
    params: Dict[str, Any]
    input_hash: Optional[str] = None
    output_hash: Optional[str] = None
    status: str = "ok"
    started_at: str = field(default_factory=utcnow)
    duration_s: Optional[float] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    scope: str = "spectrum"
    params_hash: Optional[str] = None
    artifacts: List[ArtifactRecord] = field(default_factory=list)
    step_id: Optional[int] = None

    def __post_init__(self):
        if self.scope not in ("spectrum", "dataset"):
            raise ValueError("scope must be 'spectrum' or 'dataset'")
        if self.params_hash is None:
            self.params_hash = hash_json(self.params)


@dataclass
class Recorder:
    """Буфер записей; пишется в БД одним flush()."""
    run: Optional[RunRecord] = None
    spectra: List[SpectrumRecord] = field(default_factory=list)
    steps: List[StepRecord] = field(default_factory=list)

    def begin_run(self, run_id: str, recipe: str, config: Dict[str, Any], config_hash: str,
                  **env) -> RunRecord:
        if self.run is not None:
            raise RuntimeError("run already started")
        self.run = RunRecord(run_id=run_id, recipe=recipe, config=config,
                             config_hash=config_hash, **env)
        return self.run

    def add_spectrum(self, spectrum_id: str, sample: str, **kwargs) -> SpectrumRecord:
        if self.run is None:
            raise RuntimeError("begin_run first")
        rec = SpectrumRecord(spectrum_id=spectrum_id, run_id=self.run.run_id,
                             sample=sample, **kwargs)
        self.spectra.append(rec)
        return rec

    def add_step(self, stage: str, algorithm: str, algorithm_version: str,
                 params: Dict[str, Any], **kwargs) -> StepRecord:
        if self.run is None:
            raise RuntimeError("begin_run first")
        spectrum_id = kwargs.pop("spectrum_id", None)
        rec = StepRecord(run_id=self.run.run_id, spectrum_id=spectrum_id, stage=stage,
                         algorithm=algorithm, algorithm_version=algorithm_version,
                         params=params, **kwargs)
        self.steps.append(rec)
        return rec

    def flush(self, db) -> "Recorder":
        if self.run is None:
            raise RuntimeError("nothing to flush: no run")
        db.record(self)
        return self

    def provenance_block(self) -> Dict[str, Any]:
        if self.run is None:
            return {}
        return {
            "run_id": self.run.run_id,
            "config_hash": self.run.config_hash,
            "contract_version": CONTRACTS_VERSION,
            "steps": [{"stage": s.stage, "algorithm": s.algorithm,
                       "step_id": s.step_id} for s in self.steps],
        }
