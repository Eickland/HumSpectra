"""Конфигурация запуска: шаги, разрешение параметров, хэши (этап 1.3).

Порядок разрешения:
    defaults (pydantic-модель) < recipe.params < overrides[stage]
    < overrides[stage.algorithm] < sample_overrides[stage] < sample_overrides[stage.algorithm]
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .hashing import hash_json
from .registry import Registry


class ConfigError(Exception):
    pass


class StepConfig(BaseModel):
    """Один шаг в recipe: алгоритм + частичные параметры."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    algorithm: str
    version: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True

    @model_validator(mode="after")
    def _nonempty(self):
        if not self.stage or not self.algorithm:
            raise ValueError("stage and algorithm must be non-empty")
        return self


class RunConfig(BaseModel):
    """Пользовательский конфиг: recipe + overrides."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    recipe: str = "classic_2026"
    steps: Tuple[StepConfig, ...]
    overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    sample_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_steps(self):
        if not self.steps:
            raise ValueError("steps must not be empty")
        keys = [(s.stage, s.algorithm) for s in self.steps]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate (stage, algorithm) in steps")
        return self


class ResolvedStep(BaseModel):
    """Шаг с полностью разрешёнными и провалидированными параметрами."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    algorithm: str
    version: str
    params: Dict[str, Any]
    params_hash: str
    enabled: bool = True


class ResolvedConfig(BaseModel):
    """Эффективный конфиг: используется пайплайном и пишется в провенанс."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    recipe: str
    steps: Tuple[ResolvedStep, ...]
    config_hash: str

    def enabled_steps(self) -> Tuple[ResolvedStep, ...]:
        return tuple(s for s in self.steps if s.enabled)

    def step(self, stage: str, algorithm: str) -> ResolvedStep:
        for s in self.steps:
            if s.stage == stage and s.algorithm == algorithm:
                return s
        raise ConfigError(f"step {stage}.{algorithm} not found")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recipe": self.recipe,
            "config_hash": self.config_hash,
            "steps": [s.model_dump(mode="json") for s in self.steps],
        }


def _validate_override_keys(cfg: RunConfig) -> None:
    known_stage = {s.stage for s in cfg.steps}
    known_step = {(s.stage, s.algorithm) for s in cfg.steps}
    for source_name, source in (("overrides", cfg.overrides), ("sample_overrides", cfg.sample_overrides)):
        for key in source:
            if "." in key:
                stage, alg = key.split(".", 1)
                if (stage, alg) not in known_step:
                    raise ConfigError(f"{source_name}: unknown step {key!r}")
            elif key not in known_stage:
                raise ConfigError(f"{source_name}: unknown stage {key!r}")


def _matched_params(cfg: RunConfig, step: StepConfig) -> Dict[str, Any]:
    """Слить overrides для шага: stage -> stage.algorithm, затем sample_overrides."""
    out: Dict[str, Any] = {}
    for source in (cfg.overrides, cfg.sample_overrides):
        stage_key, step_key = step.stage, f"{step.stage}.{step.algorithm}"
        if stage_key in source:
            out.update(source[stage_key])
        if step_key in source:
            out.update(source[step_key])
    return out


def resolve_config(cfg: RunConfig, registry: Registry) -> ResolvedConfig:
    """Разрешить defaults/recipe/overrides и посчитать хэши."""
    if not isinstance(cfg, RunConfig):
        raise TypeError("cfg must be RunConfig")
    _validate_override_keys(cfg)

    steps: List[ResolvedStep] = []
    for sc in cfg.steps:
        card = registry.get(sc.stage, sc.algorithm, sc.version)
        merged: Dict[str, Any] = dict(sc.params)
        merged.update(_matched_params(cfg, sc))
        try:
            params = card.validate_params(merged)
        except Exception as e:  # pydantic ValidationError
            raise ConfigError(f"{sc.stage}.{sc.algorithm}: invalid params: {e}") from e
        full = params.model_dump(mode="json")
        steps.append(ResolvedStep(
            stage=card.stage, algorithm=card.id, version=card.version,
            params=full, params_hash=card.hash_params(params), enabled=sc.enabled,
        ))

    payload = {
        "recipe": cfg.recipe,
        "steps": [{"stage": s.stage, "algorithm": s.algorithm, "version": s.version,
                   "params": s.params, "enabled": s.enabled} for s in steps],
    }
    return ResolvedConfig(recipe=cfg.recipe, steps=tuple(steps), config_hash=hash_json(payload))
