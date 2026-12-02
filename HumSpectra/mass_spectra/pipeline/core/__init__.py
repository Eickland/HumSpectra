"""Core-контракты пайплайна FT-ICR MS: данные, шаги, артефакты, реестр."""
from .config import (
    ConfigError,
    ResolvedConfig,
    ResolvedStep,
    RunConfig,
    StepConfig,
    resolve_config,
)
from .data import Artifact, CalibrationModel, FormulaTable, PeakTable, Spectrum, StepResult
from .hashing import (
    canonical_json,
    hash_array,
    hash_arrays,
    hash_bytes,
    hash_file,
    hash_frame,
    hash_json,
    hash_obj,
)
from .load_model import LoadModel, fit_load_model
from .registry import (
    AlgorithmCard,
    DuplicateAlgorithm,
    InvalidCard,
    Registry,
    RegistryError,
    UnknownAlgorithm,
    algorithm,
    register_card,
    registry,
)

__all__ = [
    "Artifact", "CalibrationModel", "FormulaTable", "PeakTable", "Spectrum", "StepResult",
    "ConfigError", "ResolvedConfig", "ResolvedStep", "RunConfig", "StepConfig", "resolve_config",
    "canonical_json", "hash_array", "hash_arrays", "hash_bytes", "hash_file", "hash_frame",
    "hash_json", "hash_obj", "LoadModel", "fit_load_model",
    "AlgorithmCard", "DuplicateAlgorithm", "InvalidCard", "Registry", "RegistryError",
    "UnknownAlgorithm", "algorithm", "register_card", "registry",
]
